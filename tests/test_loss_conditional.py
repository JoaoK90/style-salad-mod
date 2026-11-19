"""CPU integration checks; no datasets, CLIP downloads or CUDA required."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest

import torch
from torch import nn
from diffusers import DDIMScheduler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from style_salad.models.style import StyleMLP
from style_salad.models.denoiser import HyperLoRADenoiser, InputProcess, OutputProcess
from style_salad.models.transformer import SkipTransformer
from salad.models.denoiser.embedding import TimestepEmbedding, PositionalEmbedding
from style_salad.models.t2sm import Text2StylizedMotion
from style_salad.models.tradeoff import TradeoffConditioner, load_adaptation_state, masked_latent_mse
from style_salad.losses.losses import loss_conditional_style, loss_conditional_content, loss_style
from style_salad.training.conditional import initialize_conditional_training


class TinyVAE(nn.Module):
    def encode(self, motion):
        z = motion.reshape(motion.shape[0], -1, 4, 32).mean(dim=2)
        return z[:, :, None, :].expand(-1, -1, 7, -1), {}

    def decode(self, latent):
        return latent.mean(dim=2).repeat_interleave(4, dim=1)


class TinyCLIP(nn.Module):
    def encode_text(self, texts):
        words = torch.tensor([0.0 if not text else 1.0 for text in texts])[:, None, None]
        return words.expand(-1, 2, 4), torch.ones(len(texts), 2, dtype=torch.bool), torch.zeros(len(texts), dtype=torch.long)


class TinyDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(32, 32).requires_grad_(False)
        self.lora = nn.Linear(16, 32)
        self.clip_model = TinyCLIP()
        self.word_emb = nn.Identity()
        self.dropout = nn.Dropout(0.75)

    def forward(self, x, timesteps, text, len_mask, style=None, style_mask=None, word_emb=None, **kwargs):
        out = self.base(x)
        text_value = (self.clip_model.encode_text(text)[0] if word_emb is None else word_emb).mean(dim=(1, 2))
        out = out + text_value[:, None, None, None]
        if style is not None:
            delta = self.lora(style)[:, None, None, :]
            if style_mask is not None:
                delta = delta * style_mask[:, None, None, None]
            out = out + delta
        return self.dropout(out), None


def tiny_model(conditional=True, teacher=True):
    # Use the REAL forward, conditioning, scheduler and loss implementations.
    # Only expensive pretrained networks are replaced by small local networks.
    model = Text2StylizedMotion.__new__(Text2StylizedMotion)
    nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.config = {"text_drop": 0.0, "text_weight": 2.0, "style_weight": 1.0,
                    "style_guidance": 0.0}
    model.opt = SimpleNamespace(num_train_timesteps=20)
    model.vae_opt = SimpleNamespace(latent_dim=32)
    model.vae = TinyVAE()
    model.style_encoder = StyleMLP({"style_dim": 16})
    model.denoiser = TinyDenoiser()
    model.scheduler = DDIMScheduler(num_train_timesteps=20, prediction_type="v_prediction", clip_sample=False)
    model.tradeoff_conditioner = TradeoffConditioner(16, {}) if conditional else None
    model.style_teacher = None
    if conditional and teacher:
        model.initialize_style_teacher()
    return model.train()


def batch():
    return ["walk", "run", "walk", "run"], torch.randn(4, 12, 32), torch.tensor([12, 8, 12, 8]), torch.tensor([0, 0, 1, 1])


def trainable_state(model):
    return {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}


def real_transformer_model():
    model = tiny_model()
    denoiser = HyperLoRADenoiser.__new__(HyperLoRADenoiser)
    nn.Module.__init__(denoiser)
    opt = SimpleNamespace(latent_dim=32, n_heads=4, ff_dim=64, dropout=0.1,
                          activation="gelu", n_layers=1)
    lora_cfg = {"class": "HyperLoRA", "style_dim": 16, "hidden_dim": 32,
                "rank": 2, "scale": 1.0, "in_dim": 32, "out_dim": 64}
    config = {"layer": {"film": {"lora": lora_cfg},
                        "attention": {name: {} for name in ("skeletal", "temporal", "cross")}}}
    denoiser.input_process = InputProcess(opt, 32)
    denoiser.output_process = OutputProcess(opt, 32)
    denoiser.timestep_emb = TimestepEmbedding(32)
    denoiser.clip_model = TinyCLIP()
    denoiser.word_emb = nn.Linear(4, 32)
    denoiser.pos_emb = PositionalEmbedding(32, 0.1)
    denoiser.transformer = SkipTransformer(config, opt)
    for name, p in denoiser.named_parameters():
        p.requires_grad_(".lora." in name)
        if name.endswith("lora.head_B.3.weight"):
            # Simulate nonzero trained adapters rather than a new zero-B model.
            nn.init.normal_(p, std=0.02)
    model.denoiser = denoiser
    return model.train()


class LossConditionalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_sampling_range_fixed_validation_and_zero_initial_residual(self):
        conditioner = TradeoffConditioner(16, {"alpha_min": 0.2, "alpha_max": 0.8})
        a = conditioner.resolve(128, "cpu", training=True)
        self.assertTrue(((a >= 0.2) & (a <= 0.8)).all())
        self.assertGreater(torch.unique(a).numel(), 1)
        torch.testing.assert_close(conditioner.resolve(4, "cpu"), torch.full((4,), 0.5))
        style = torch.randn(4, 16)
        torch.testing.assert_close(conditioner(style, torch.rand(4)), style, rtol=0, atol=0)
        for value in (-1, float("nan"), [0.5, 0.5]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                conditioner.resolve(4, "cpu", value=value)

    def test_coefficients_apply_before_reduction_and_calibration_is_unweighted(self):
        out = {"alpha": torch.tensor([0.25, 0.75]),
               "conditional_style_error": torch.tensor([2.0, 6.0]),
               "conditional_content_error": torch.tensor([2.0, 6.0]),
               "content_valid": torch.ones(2, dtype=torch.bool)}
        self.assertEqual(loss_conditional_style({}, None, out).item(), 2.5)
        self.assertEqual(loss_conditional_content({}, None, out).item(), 1.5)
        out["calibrate_tradeoff"] = True
        self.assertEqual(loss_conditional_style({}, None, out).item(), 4.0)
        self.assertEqual(loss_conditional_content({}, None, out).item(), 4.0)

    def test_endpoints_disable_the_corresponding_auxiliary_objective(self):
        model = tiny_model()
        out = model(*batch(), alpha=0.0)
        self.assertEqual(loss_conditional_style({}, model, out).item(), 0.0)
        out["alpha"] = torch.ones(4)
        self.assertEqual(loss_conditional_content({}, model, out).item(), 0.0)
        self.assertGreater(loss_style({}, model, out).item(), 0.0)

    def test_content_mask_and_padding_do_not_bias_errors(self):
        pred = torch.ones(2, 3, 7, 32)
        pred[0, 2] = 1000
        mask = torch.tensor([[True, True, False], [True, True, True]])
        torch.testing.assert_close(masked_latent_mse(pred, torch.zeros_like(pred), mask), torch.ones(2))
        out = {"alpha": torch.zeros(2), "conditional_content_error": torch.tensor([2.0, 999.0]),
               "content_valid": torch.tensor([True, False])}
        self.assertEqual(loss_conditional_content({}, None, out).item(), 2.0)
        out["content_valid"][:] = False
        self.assertEqual(loss_conditional_content({}, None, out).item(), 0.0)

    def test_style_loss_reaches_student_and_conditioner_but_not_teacher(self):
        model = tiny_model()
        teacher_before = deepcopy(model.style_teacher.state_dict())
        base_before = deepcopy(model.denoiser.base.state_dict())
        out = model(*batch(), alpha=torch.tensor([0.2, 0.4, 0.6, 0.8]))
        loss_conditional_style({}, model, out).backward()
        self.assertGreater(model.denoiser.lora.weight.grad.norm().item(), 0)
        self.assertGreater(model.tradeoff_conditioner.net[-1].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.style_teacher.parameters()))
        self.assertTrue(all(p.grad is None for p in model.denoiser.base.parameters()))
        torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.01).step()
        for key, value in teacher_before.items():
            torch.testing.assert_close(model.style_teacher.state_dict()[key], value, rtol=0, atol=0)
        for key, value in base_before.items():
            torch.testing.assert_close(model.denoiser.base.state_dict()[key], value, rtol=0, atol=0)

    def test_content_loss_reaches_student_and_conditioner(self):
        model = tiny_model()
        out = model(*batch(), alpha=0.3)
        loss_conditional_content({}, model, out).backward()
        self.assertGreater(model.denoiser.lora.weight.grad.norm().item(), 0)
        self.assertGreater(model.tradeoff_conditioner.net[-1].weight.grad.norm().item(), 0)

    def test_eval_modes_and_fixed_alpha(self):
        model = tiny_model()
        self.assertTrue(model.training)
        self.assertFalse(model.denoiser.training)
        self.assertFalse(model.vae.training)
        self.assertFalse(model.style_teacher.training)
        model.eval()
        out = model(*batch())
        torch.testing.assert_close(out["alpha"], torch.full((4,), 0.5))

    def test_rejects_uninitialized_teacher_and_unpaired_batches(self):
        with self.assertRaises(RuntimeError):
            tiny_model(teacher=False)(*batch())
        texts, motions, lengths, labels = batch()
        with self.assertRaises(ValueError):
            tiny_model()(texts[:3], motions[:3], lengths[:3], labels[:3])
        with self.assertRaises(ValueError):
            tiny_model()(texts, motions, lengths, torch.tensor([0, 1, 0, 1]))

    def test_checkpoint_requires_learned_control_and_warm_start_requires_baseline(self):
        old = tiny_model(conditional=False)
        new = tiny_model(teacher=False)
        baseline = trainable_state(old)
        with self.assertRaises(ValueError):
            load_adaptation_state(new, baseline)
        load_adaptation_state(new, baseline, allow_new_conditioner=True)
        saved = trainable_state(new)
        self.assertTrue(any(key.startswith("tradeoff_conditioner.") for key in saved))
        self.assertFalse(any(key.startswith("style_teacher.") for key in saved))
        load_adaptation_state(new, saved)
        with self.assertRaises(ValueError):
            load_adaptation_state(old, saved)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "baseline.ckpt"
            torch.save(baseline, path)
            config = {"init_checkpoint": str(path), "steps": 1,
                      "loss": {name: {"weight": 1} for name in
                               ("style", "conditional_style", "conditional_content")}}
            initialize_conditional_training(new, config)
            self.assertIsNotNone(new.style_teacher)
            torch.save(saved, path)
            with self.assertRaises(ValueError):
                initialize_conditional_training(new, config)

    def test_generation_uses_conditioned_style_and_preserves_style_target(self):
        model = tiny_model().eval()
        with torch.no_grad():
            model.tradeoff_conditioner.net[-1].weight[:, 0] = torch.linspace(-0.5, 0.5, 16)
        texts, motion, lengths, labels = batch()
        ctx0 = model._prepare_sampling_context(motion, texts, lengths, lengths, 4, alpha=0.0)
        ctx1 = model._prepare_sampling_context(motion, texts, lengths, lengths, 4, alpha=1.0)
        torch.testing.assert_close(ctx0["style"], ctx1["style"])
        z = torch.randn(ctx0["z_shape"])
        timestep = ctx0["timesteps"][0]
        with torch.no_grad():
            p0 = model._predict_v(z, timestep, ctx0)
            p1 = model._predict_v(z, timestep, ctx1)
            self.assertFalse(torch.allclose(p0, p1))
            # alpha changes the style branch only; text/unconditional CFG is fixed.
            t0 = model._predict_v_with_scales(z, timestep, ctx0, style_weight=0)
            t1 = model._predict_v_with_scales(z, timestep, ctx1, style_weight=0)
            torch.testing.assert_close(t0, t1)

    def test_disabled_mode_keeps_legacy_forward_and_rejects_alpha(self):
        model = tiny_model(conditional=False)
        self.assertTrue(model.denoiser.training)
        out = model(*batch())
        self.assertNotIn("alpha", out)
        self.assertNotIn("conditional_style_error", out)
        with self.assertRaises(ValueError):
            model(*batch(), alpha=0.5)

    def test_cpu_bfloat16_forward_and_backward(self):
        model = tiny_model()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(*batch(), alpha=0.4)
            loss = loss_style({}, model, out) + loss_conditional_style({}, model, out) + loss_conditional_content({}, model, out)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(model.tradeoff_conditioner.net[-1].weight.grad).all())

    def test_actual_transformer_backward_and_full_reverse_diffusion(self):
        model = real_transformer_model()
        data = batch()
        out = model(*data, alpha=0.7)
        (loss_style({}, model, out) + loss_conditional_style({}, model, out)
         + loss_conditional_content({}, model, out)).backward()
        self.assertGreater(model.tradeoff_conditioner.net[-1].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for name, p in model.denoiser.named_parameters()
                            if ".lora." not in name))
        model.eval()
        with torch.no_grad():
            model.tradeoff_conditioner.net[-1].weight[:, 0] = torch.linspace(-0.5, 0.5, 16)
            torch.manual_seed(30)
            a, _ = model.generate(data[1], data[0], data[2], data[2],
                                  guidance={"num_inference_steps": 4, "alpha": 0.2})
            torch.manual_seed(30)
            b, _ = model.generate(data[1], data[0], data[2], data[2],
                                  guidance={"num_inference_steps": 4, "alpha": 0.8})
        self.assertEqual(a.shape, torch.Size([4, 12, 32]))
        self.assertTrue(torch.isfinite(a).all())
        self.assertFalse(torch.allclose(a, b))
        torch.testing.assert_close(a[1, 8:], torch.zeros_like(a[1, 8:]))


if __name__ == "__main__":
    unittest.main()
