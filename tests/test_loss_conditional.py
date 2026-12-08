"""CPU checks of the loss-conditional (alpha) model; no datasets, CLIP downloads or CUDA required.

Only the expensive pretrained networks (VAE, CLIP, SALAD denoiser) are replaced by tiny local
modules; the forward pass, conditioning, scheduler and losses are the real implementations.
"""
import sys
import unittest
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from diffusers import DDIMScheduler
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from salad.models.denoiser.embedding import PositionalEmbedding, TimestepEmbedding  # noqa: E402
from style_salad.models.checkpoints import load_adaptation_state, trainable_state_dict  # noqa: E402
from style_salad.models.denoiser import HyperLoRADenoiser, InputProcess, OutputProcess  # noqa: E402
from style_salad.models.style_encoder import StyleMLP  # noqa: E402
from style_salad.models.t2sm import Text2StylizedMotion, TradeoffTerms  # noqa: E402
from style_salad.models.tradeoff import TradeoffConditioner, masked_latent_mse  # noqa: E402
from style_salad.models.transformer import SkipTransformer  # noqa: E402
from style_salad.training.conditional import initialize_conditional_training  # noqa: E402
from style_salad.training.objective import Objective, tradeoff_loss, velocity_loss  # noqa: E402


class TinyVAE(nn.Module):
    """Motion [B, F, 32] -> latent [B, F/4, 7, 32] and back."""

    def encode(self, motion):
        z = motion.reshape(motion.shape[0], -1, 4, 32).mean(dim=2)
        return z[:, :, None, :].expand(-1, -1, 7, -1), {}

    def decode(self, latent):
        return latent.mean(dim=2).repeat_interleave(4, dim=1)


class TinyCLIP(nn.Module):
    def encode_text(self, texts):
        words = torch.tensor([0.0 if not text else 1.0 for text in texts])[:, None, None]
        return words.expand(-1, 2, 4), torch.ones(len(texts), 2, dtype=torch.bool), torch.zeros(len(texts))


class TinyDenoiser(nn.Module):
    """Frozen base + trainable "lora"; the heavy dropout exposes any teacher left in training mode."""

    def __init__(self):
        super().__init__()
        self.base = nn.Linear(32, 32).requires_grad_(False)
        self.lora = nn.Linear(16, 32)
        self.clip_model = TinyCLIP()
        self.dropout = nn.Dropout(0.75)

    def encode_text(self, texts):
        return self.clip_model.encode_text(texts)[:2]

    def forward(self, x, timesteps, word_emb, token_mask, len_mask, style=None, style_mask=None):
        out = self.base(x) + word_emb.mean(dim=(1, 2))[:, None, None, None]
        if style is not None:
            delta = self.lora(style)[:, None, None, :]
            if style_mask is not None:
                delta = delta * style_mask[:, None, None, None]
            out = out + delta
        return self.dropout(out)


MODEL_CONFIG = {"text_drop": 0.0, "text_weight": 2.0, "style_weight": 1.0, "style_guidance": 0.0}


def tiny_model(conditional=True, teacher=True, denoiser=None):
    scheduler = DDIMScheduler(num_train_timesteps=20, prediction_type="v_prediction", clip_sample=False)
    model = Text2StylizedMotion(MODEL_CONFIG, TinyVAE(), StyleMLP({"style_dim": 16}), denoiser or TinyDenoiser(),
                                scheduler, TradeoffConditioner(16, {}) if conditional else None)
    if conditional and teacher:
        model.initialize_style_teacher()
    return model.train()


def real_transformer_model():
    """The real HyperLoRA denoiser (one layer), without loading SALAD weights or CLIP."""
    opt = SimpleNamespace(latent_dim=32, n_heads=4, ff_dim=64, dropout=0.1, activation="gelu", n_layers=1)
    lora_config = {"style_dim": 16, "hidden_dim": 32, "rank": 2, "scale": 1.0, "in_dim": 32, "out_dim": 64}
    denoiser = HyperLoRADenoiser.__new__(HyperLoRADenoiser)
    nn.Module.__init__(denoiser)
    denoiser.input_process = InputProcess(32, 32)
    denoiser.output_process = OutputProcess(32, 32)
    denoiser.timestep_emb = TimestepEmbedding(32)
    denoiser.clip_model = TinyCLIP()
    denoiser.word_emb = nn.Linear(4, 32)
    denoiser.pos_emb = PositionalEmbedding(32, 0.1)
    denoiser.transformer = SkipTransformer(lora_config, opt)
    for name, p in denoiser.named_parameters():
        p.requires_grad_(".lora." in name)
        if name.endswith("lora.head_B.3.weight"):
            nn.init.normal_(p, std=0.02)  # simulate trained adapters rather than a new zero-B model
    return tiny_model(denoiser=denoiser)


def batch():
    """(captions, motions [4, 12, 32], lengths, style labels): two styles, adjacent pairs."""
    captions = ["walk", "run", "walk", "run"]
    return captions, torch.randn(4, 12, 32), torch.tensor([12, 8, 12, 8]), torch.tensor([0, 0, 1, 1])


def all_tradeoff_losses(model, outputs):
    return (velocity_loss(model, outputs) + tradeoff_loss(outputs.tradeoff, True, False)
            + tradeoff_loss(outputs.tradeoff, False, False))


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
        terms = TradeoffTerms(alpha=torch.tensor([0.25, 0.75]), style_error=torch.tensor([2.0, 6.0]),
                              content_error=torch.tensor([2.0, 6.0]), content_valid=torch.ones(2, dtype=torch.bool))
        self.assertEqual(tradeoff_loss(terms, style_objective=True, calibrating=False).item(), 2.5)
        self.assertEqual(tradeoff_loss(terms, style_objective=False, calibrating=False).item(), 1.5)
        self.assertEqual(tradeoff_loss(terms, style_objective=True, calibrating=True).item(), 4.0)
        self.assertEqual(tradeoff_loss(terms, style_objective=False, calibrating=True).item(), 4.0)

    def test_objective_freezes_rms_scales_and_sums_weighted_terms(self):
        loss_config = {"style": {"weight": 1.0}, "conditional_style": {"weight": 2.0},
                       "conditional_content": {"weight": 0.5, "normalize": False}}
        with self.assertRaises(ValueError):
            Objective({"bogus": {"weight": 1.0}}, tau=1e-3)
        model = tiny_model().eval()
        objective = Objective(loss_config, tau=1e-3)
        scales = objective.calibrate(model, [batch(), batch(), batch()], 2, "cpu", nullcontext)
        self.assertEqual(scales["conditional_content"], 1.0)
        self.assertTrue(all(scales[name] >= 1e-3 for name in ("style", "conditional_style")))
        total, values = objective(model.train(), model(*batch(), alpha=0.5))
        self.assertEqual(list(values), list(loss_config))
        for name, (scaled, norm, raw) in values.items():
            torch.testing.assert_close(norm, raw / scales[name])
            torch.testing.assert_close(scaled, loss_config[name]["weight"] * norm)
        torch.testing.assert_close(total, sum(scaled for scaled, _, _ in values.values()))

    def test_endpoints_disable_the_corresponding_auxiliary_objective(self):
        model = tiny_model()
        outputs = model(*batch(), alpha=0.0)
        self.assertEqual(tradeoff_loss(outputs.tradeoff, True, False).item(), 0.0)
        outputs.tradeoff.alpha = torch.ones(4)
        self.assertEqual(tradeoff_loss(outputs.tradeoff, False, False).item(), 0.0)
        self.assertGreater(velocity_loss(model, outputs).item(), 0.0)

    def test_content_mask_and_padding_do_not_bias_errors(self):
        pred = torch.ones(2, 3, 7, 32)
        pred[0, 2] = 1000
        mask = torch.tensor([[True, True, False], [True, True, True]])
        torch.testing.assert_close(masked_latent_mse(pred, torch.zeros_like(pred), mask), torch.ones(2))
        terms = TradeoffTerms(alpha=torch.zeros(2), style_error=torch.zeros(2),
                              content_error=torch.tensor([2.0, 999.0]), content_valid=torch.tensor([True, False]))
        self.assertEqual(tradeoff_loss(terms, False, False).item(), 2.0)
        terms.content_valid[:] = False
        self.assertEqual(tradeoff_loss(terms, False, False).item(), 0.0)

    def test_style_loss_reaches_student_and_conditioner_but_not_teacher(self):
        model = tiny_model()
        teacher_before = deepcopy(model.style_teacher.state_dict())
        base_before = deepcopy(model.denoiser.base.state_dict())
        outputs = model(*batch(), alpha=torch.tensor([0.2, 0.4, 0.6, 0.8]))
        tradeoff_loss(outputs.tradeoff, True, False).backward()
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
        outputs = model(*batch(), alpha=0.3)
        tradeoff_loss(outputs.tradeoff, False, False).backward()
        self.assertGreater(model.denoiser.lora.weight.grad.norm().item(), 0)
        self.assertGreater(model.tradeoff_conditioner.net[-1].weight.grad.norm().item(), 0)

    def test_eval_modes_and_fixed_alpha(self):
        model = tiny_model()
        self.assertTrue(model.training)
        self.assertFalse(model.denoiser.training)
        self.assertFalse(model.vae.training)
        self.assertFalse(model.style_teacher.training)
        model.eval()
        torch.testing.assert_close(model(*batch()).tradeoff.alpha, torch.full((4,), 0.5))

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
        baseline = trainable_state_dict(old)
        with self.assertRaises(ValueError):
            load_adaptation_state(new, baseline)
        load_adaptation_state(new, baseline, allow_new_conditioner=True)
        saved = trainable_state_dict(new)
        self.assertTrue(any(key.startswith("tradeoff_conditioner.") for key in saved))
        self.assertFalse(any(key.startswith("style_teacher.") for key in saved))
        load_adaptation_state(new, saved)
        with self.assertRaises(ValueError):
            load_adaptation_state(old, saved)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "baseline.ckpt"
            torch.save(baseline, path)
            config = {"init_checkpoint": str(path), "steps": 1,
                      "loss": {name: {"weight": 1} for name in ("style", "conditional_style", "conditional_content")}}
            initialize_conditional_training(new, config)
            self.assertIsNotNone(new.style_teacher)
            torch.save(saved, path)
            with self.assertRaises(ValueError):
                initialize_conditional_training(new, config)

    def test_generation_uses_conditioned_style_and_preserves_style_target(self):
        model = tiny_model().eval()
        with torch.no_grad():
            model.tradeoff_conditioner.net[-1].weight[:, 0] = torch.linspace(-0.5, 0.5, 16)
        texts, motion, lengths, _ = batch()
        ctx0 = model.prepare_sampling(motion, texts, lengths, lengths, 4, alpha=0.0)
        ctx1 = model.prepare_sampling(motion, texts, lengths, lengths, 4, alpha=1.0)
        torch.testing.assert_close(ctx0.style, ctx1.style)
        z = torch.randn(ctx0.z_shape)
        timestep = ctx0.timesteps[0]
        self.assertFalse(torch.allclose(model.predict_v(z, timestep, ctx0), model.predict_v(z, timestep, ctx1)))
        # alpha changes the style branch only; the text/unconditional guidance is unchanged.
        torch.testing.assert_close(model.predict_v(z, timestep, ctx0, style_weight=0),
                                   model.predict_v(z, timestep, ctx1, style_weight=0))

    def test_disabled_mode_keeps_legacy_forward_and_rejects_alpha(self):
        model = tiny_model(conditional=False)
        self.assertTrue(model.denoiser.training)
        self.assertIsNone(model(*batch()).tradeoff)
        with self.assertRaises(ValueError):
            model(*batch(), alpha=0.5)

    def test_cpu_bfloat16_forward_and_backward(self):
        model = tiny_model()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = all_tradeoff_losses(model, model(*batch(), alpha=0.4))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(model.tradeoff_conditioner.net[-1].weight.grad).all())

    def test_actual_transformer_backward_and_full_reverse_diffusion(self):
        model = real_transformer_model()
        texts, motion, lengths, labels = batch()
        all_tradeoff_losses(model, model(texts, motion, lengths, labels, alpha=0.7)).backward()
        self.assertGreater(model.tradeoff_conditioner.net[-1].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for name, p in model.denoiser.named_parameters() if ".lora." not in name))
        model.eval()
        with torch.no_grad():
            model.tradeoff_conditioner.net[-1].weight[:, 0] = torch.linspace(-0.5, 0.5, 16)
            torch.manual_seed(30)
            a = model.generate(motion, texts, lengths, lengths, num_inference_steps=4, alpha=0.2)
            torch.manual_seed(30)
            b = model.generate(motion, texts, lengths, lengths, num_inference_steps=4, alpha=0.8)
        self.assertEqual(a.shape, torch.Size([4, 12, 32]))
        self.assertTrue(torch.isfinite(a).all())
        self.assertFalse(torch.allclose(a, b))
        torch.testing.assert_close(a[1, 8:], torch.zeros_like(a[1, 8:]))


if __name__ == "__main__":
    unittest.main()
