"""CPU checks of gradient style guidance (loss scale, step size and per-step schedule)."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(Path(__file__).resolve().parent)]

from style_salad.models.t2sm import GuidanceSchedule  # noqa: E402
from test_loss_conditional import batch, tiny_model  # noqa: E402


def sampling_inputs(model):
    captions, motions, lengths, _ = batch()
    ctx = model.prepare_sampling(motions, captions, lengths, lengths, num_inference_steps=5)
    z = torch.randn(ctx.z_shape)
    v = model.predict_v(z, ctx.timesteps[2], ctx)
    return ctx, z, v


class StyleGuidanceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = tiny_model(conditional=False).eval()

    def test_loss_ignores_the_norm_of_the_raw_style(self):
        ctx, z, _ = sampling_inputs(self.model)
        x0 = torch.randn(ctx.z_shape)
        loss = self.model.style_guidance_loss(x0, ctx.len_mask, ctx.style)
        with torch.no_grad():
            last = self.model.style_encoder.mlp[-1]
            last.weight.mul_(5.0)
            last.bias.mul_(5.0)
        torch.testing.assert_close(self.model.style_guidance_loss(x0, ctx.len_mask, ctx.style), loss)
        self.assertTrue(torch.all((loss >= 0) & (loss <= 2)))

    def test_gradient_is_per_sample_and_not_normalized(self):
        ctx, z, v = sampling_inputs(self.model)
        t = ctx.timesteps[2]
        grad = self.model.style_guidance_gradient(z, v, t, ctx)
        # Scaling the loss by 3 would leave a normalized gradient unchanged; the raw one scales.
        norms = grad.flatten(1).norm(dim=1)
        self.assertFalse(torch.allclose(norms, torch.ones_like(norms)))
        # Sample 0 alone gives the same gradient as inside the batch.
        sub = type(ctx)(**{**ctx.__dict__, "len_mask": ctx.len_mask[:1], "style": ctx.style[:1]})
        torch.testing.assert_close(self.model.style_guidance_gradient(z[:1], v[:1], t, sub), grad[:1])

    def test_style_guidance_value_changes_the_result(self):
        ctx, z, _ = sampling_inputs(self.model)
        outputs = []
        for weight in (0.0, 1.0, 2.0):
            self.model.style_guidance = weight
            outputs.append(self.model.sample(z.clone(), ctx))
        self.assertFalse(torch.allclose(outputs[0], outputs[1]))
        self.assertFalse(torch.allclose(outputs[1], outputs[2]))

    def test_schedule_shapes_and_window(self):
        constant = GuidanceSchedule()
        self.assertEqual([constant(i, 5) for i in range(5)], [1.0] * 5)
        window = GuidanceSchedule(start_frac=0.25, end_frac=0.75)
        self.assertEqual([window(i, 5) for i in range(5)], [0.0, 1.0, 1.0, 1.0, 0.0])
        ramp = GuidanceSchedule(schedule="linear_ramp")
        self.assertEqual([ramp(i, 5) for i in range(5)], [0.0, 0.25, 0.5, 0.75, 1.0])
        decay = GuidanceSchedule(schedule="linear_decay")
        self.assertEqual([decay(i, 5) for i in range(5)], [1.0, 0.75, 0.5, 0.25, 0.0])
        bell = GuidanceSchedule(schedule="bell")
        self.assertAlmostEqual(bell(2, 5), 1.0)
        self.assertAlmostEqual(bell(0, 5), 0.0)
        with self.assertRaises(ValueError):
            GuidanceSchedule.from_config({"start": 0.2})
        with self.assertRaises(ValueError):
            GuidanceSchedule(start_frac=0.8, end_frac=0.2)

    def test_schedule_window_turns_guidance_off_outside(self):
        ctx, z, _ = sampling_inputs(self.model)
        self.model.style_guidance = 0.0
        unguided = self.model.sample(z.clone(), ctx)
        self.model.style_guidance = 5.0
        self.model.style_guidance_schedule = GuidanceSchedule(start_frac=1.0, end_frac=1.0)
        last_only = self.model.sample(z.clone(), ctx)
        self.model.style_guidance_schedule = GuidanceSchedule(start_frac=0.0, end_frac=0.0)
        first_only = self.model.sample(z.clone(), ctx)
        self.assertFalse(torch.allclose(unguided, last_only))
        self.assertFalse(torch.allclose(last_only, first_only))


if __name__ == "__main__":
    unittest.main()
