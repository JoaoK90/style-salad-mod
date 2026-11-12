"""CPU tests; no external model weights or motion datasets are required."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import yaml

import epoch_eval as runtime
from install_epoch_eval import install, patch_trainer, MARKER

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch import nn


class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.source = (Path(__file__).parent / "fixtures/train_with_validation.py").read_text()

    def test_patch_preserves_epoch_body_and_adds_finally(self):
        result = patch_trainer(self.source)
        tree = ast.parse(result)
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        wrapped = next(n for n in main.body if isinstance(n, ast.Try))
        loop = wrapped.body[0]
        old_main = next(n for n in ast.parse(self.source).body
                        if isinstance(n, ast.FunctionDef) and n.name == "main")
        old_loop = next(n for n in old_main.body if isinstance(n, ast.For) and n.target.id == "epoch")
        self.assertEqual(ast.dump(old_loop), ast.dump(ast.For(
            target=loop.target, iter=loop.iter, body=loop.body[:-1], orelse=loop.orelse)))
        self.assertIn("epoch_evaluator.run_epoch(model, epoch, writer)", result)
        self.assertTrue(wrapped.finalbody)
        self.assertEqual(patch_trainer(result), result)
        self.assertEqual(result.count(MARKER), 1)

    def test_unknown_trainer_fails(self):
        with self.assertRaises(ValueError):
            patch_trainer("def main():\n    pass\n")

    def test_install_backup_config_and_idempotence(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            trainer = project / "src/style_salad/training/train.py"
            trainer.parent.mkdir(parents=True)
            trainer.write_text(self.source)
            config_path = project / "configs/hti_train_val.yaml"
            config_path.parent.mkdir()
            original = {"result_dir": "outputs", "checkpoint_dir": "checkpoints/t2sm",
                        "random_seed": 42, "model": {}, "validation": {"enabled": True},
                        "dataset": {"class": "Dataset100STYLE"}}
            config_path.write_text(yaml.safe_dump(original))
            install(project, "configs/hti_train_val.yaml", dry_run=True)
            self.assertEqual(trainer.read_text(), self.source)
            install(project, "configs/hti_train_val.yaml")
            self.assertEqual(yaml.safe_load(config_path.read_text()), original)
            generated = config_path.with_name("hti_train_val_eval.yaml")
            config = yaml.safe_load(generated.read_text())
            self.assertEqual(config["epoch_eval"]["max_samples"], 256)
            self.assertEqual(config["result_dir"], "outputs")
            self.assertEqual(len(list(trainer.parent.glob("*.bak"))), 1)
            config["epoch_eval"]["batch_size"] = 4
            generated.write_text(yaml.safe_dump(config))
            install(project, "configs/hti_train_val.yaml")
            self.assertEqual(yaml.safe_load(generated.read_text())["epoch_eval"]["batch_size"], 4)


class SelectionTests(unittest.TestCase):
    def test_mapping_determinism_balance_and_rng(self):
        items = [{"motion_id": str(i), "style_idx": 100 + i} for i in range(13)]
        labels = {str(i): i % 3 for i in range(12)}
        state = random.getstate()
        chosen, excluded = runtime.select_samples(items, labels, 6, 42)
        self.assertEqual(chosen, runtime.select_samples(items, labels, 6, 42)[0])
        self.assertEqual(random.getstate(), state)
        self.assertEqual(len(set(chosen)), 6)
        self.assertEqual(excluded, ["12"])
        self.assertEqual(sorted(labels[items[i]["motion_id"]] for i in chosen), [0, 0, 1, 1, 2, 2])
        with self.assertRaises(ValueError):
            runtime.select_samples(items, labels, 1, 42)

    def test_dictionary_uses_motion_ids_and_classifier_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "names.txt"
            path.write_text("a Angry_FW_0.bvh 2\nMa Angry_FW_0.bvh 2\nb Happy_FW_0.bvh 0\n")
            self.assertEqual(runtime.classifier_labels(path, 3), {"a": 2, "Ma": 2, "b": 0})
            with self.assertRaises(ValueError):
                runtime.classifier_labels(path, 2)


if HAS_TORCH:
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.01))
            self.frozen = nn.Linear(1, 1).requires_grad_(False)
            self.frozen.eval()
            self.scheduler = types.SimpleNamespace(timesteps=torch.tensor([999, 0]))
            self.last_debug_info = {"before": True}

        def generate(self, motions, captions, lengths, style_lengths, guidance):
            if any(p.requires_grad for p in self.parameters()):
                raise AssertionError("Model parameters should be frozen during sampling.")
            if self.training:
                raise AssertionError("Generation should run in eval mode.")
            self.scheduler.timesteps = torch.tensor([7, 3])
            self.last_debug_info = {"after": True}
            random.random()
            np.random.rand()
            z = torch.rand((), requires_grad=True)
            gradient = torch.autograd.grad((z * self.weight).square(), z)[0]
            return motions + z.detach() * self.weight + gradient, captions

    class TinyStyle(nn.Module):
        def __init__(self, nclasses):
            super().__init__()
            self.nclasses = nclasses

        def forward(self, features, lengths=None):
            if lengths is None or max(lengths) != features.shape[1]:
                raise AssertionError("The classifier needs actual lengths and trimmed padding.")
            predictions = torch.where(features[:, 0, 0] > -0.5, 2, 0)
            return torch.nn.functional.one_hot(predictions, self.nclasses).float()

    class TinyMovement(nn.Module):
        def forward(self, features):
            return features[:, ::4, :3]

    class TinyMotion(nn.Module):
        def forward(self, features, lengths):
            if lengths.tolist() != sorted(lengths.tolist(), reverse=True):
                raise AssertionError("The real BiGRU requires lengths sorted descending.")
            return torch.stack([features[i, :int(n)].mean(0) for i, n in enumerate(lengths)])

    class TinyValidation:
        seed = 23
        mean = np.ones(263, dtype=np.float32) * 5
        std = np.ones(263, dtype=np.float32) * 3
        items = [{"motion_id": str(i), "style_idx": 100 + i} for i in range(5)]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            length = 8 if index % 2 else 12
            raw = torch.ones(12, 263) * (1 if index % 2 else -1)
            raw[:, 1] = index
            features = (raw - torch.tensor(self.mean)) / torch.tensor(self.std)
            features[length:] = 0
            return "a person walks forward", features, length, 100 + index


@unittest.skipUnless(HAS_TORCH, "PyTorch is required")
class RuntimeTests(unittest.TestCase):
    def test_real_classifier_and_motion_encoder_accept_the_feature_handoff(self):
        from style_salad.evaluation.evaluator_wrapper import StyleClassification
        from salad.models.t2m_eval_modules import MovementConvEncoder, MotionEncoderBiGRUCo
        evaluator = runtime.EpochEvaluator.__new__(runtime.EpochEvaluator)
        evaluator.eval_mean = torch.ones(263) * 2
        evaluator.eval_std = torch.ones(263) * 3
        evaluator.movement_enc = MovementConvEncoder(259, 8, 8).eval()
        evaluator.motion_enc = MotionEncoderBiGRUCo(8, 8, 4, torch.device("cpu")).eval()
        classifier = StyleClassification(nclasses=3, latent_dim=[1, 8], ff_size=16,
                                         num_layers=1, num_heads=2, dropout=0).eval()
        features = torch.randn(3, 12, 263)
        with torch.no_grad():
            embedding = evaluator._embedding(features, torch.tensor([8, 12, 4]))
            logits = classifier(features, lengths=[8, 12, 4])
        self.assertEqual(embedding.shape, (3, 4))
        self.assertEqual(logits.shape, (3, 3))
        self.assertTrue(np.isfinite(embedding).all())

    def test_context_restores_rng_flags_scheduler_and_grads_even_on_error(self):
        model = TinyModel()
        model.weight.grad = torch.tensor(7.0)
        state = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        modes = [m.training for m in model.modules()]
        flags = [p.requires_grad for p in model.parameters()]
        scheduler = model.scheduler
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with runtime.evaluation_context(model, 42):
                random.random(); np.random.rand(); torch.rand(1)
                model.scheduler.timesteps[0] = 123
                raise RuntimeError("deliberate")
        self.assertIs(model.scheduler, scheduler)
        self.assertEqual(model.scheduler.timesteps.tolist(), [999, 0])
        self.assertEqual([m.training for m in model.modules()], modes)
        self.assertEqual([p.requires_grad for p in model.parameters()], flags)
        self.assertEqual(random.getstate(), state[0])
        self.assertTrue(np.array_equal(np.random.get_state()[1], state[1][1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), state[2]))
        self.assertEqual(model.weight.grad.item(), 7)

    def test_global_fid_matches_reference_and_sra_is_percent(self):
        samples = np.random.default_rng(1).normal(size=(20, 4))
        values = runtime.summarize_metrics(samples, samples + 2, 7, 20)
        self.assertAlmostEqual(values["FID"], 16, places=6)
        self.assertEqual(values["SRA"], 35)
        self.assertLess(runtime.summarize_metrics(samples, samples, 20, 20)["FID"], 1e-8)

    def test_end_to_end_fixed_subset_last_batch_logs_and_pngs(self):
        from torch.utils.tensorboard import SummaryWriter
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            for name, value in (("style_mean", 1), ("style_std", 2),
                                ("eval_mean", 4), ("eval_std", 5)):
                np.save(path / (name + ".npy"), np.ones(263, dtype=np.float32) * value)
            dictionary = path / "names.txt"
            dictionary.write_text("".join(f"{i} style_FW_0.bvh {2 if i % 2 else 0}\n" for i in range(5)))
            torch.save({}, path / "classifier.pt")
            (path / "split.json").write_text('{"fixed": true}')
            config = {"random_seed": 42, "result_dir": str(path), "model": {},
                      "style_classifier_nclasses": 3, "style_name_dict_path": str(dictionary),
                      "style_classifier_path": str(path / "classifier.pt"),
                      "epoch_eval": {"enabled": True, "seed": 42, "max_samples": None,
                                     "batch_size": 2, "num_inference_steps": 50}}
            for name in ("style_mean", "style_std", "eval_mean", "eval_std"):
                config[name + "_path"] = str(path / (name + ".npy"))
            state = {"loader": types.SimpleNamespace(dataset=TinyValidation()), "directory": path}
            model = TinyModel()
            flags = [p.requires_grad for p in model.parameters()]
            weights = copy.deepcopy(model.state_dict())
            rng = torch.get_rng_state().clone()
            with patch("style_salad.evaluation.evaluator_wrapper.StyleClassification", TinyStyle), \
                 patch("salad.models.t2m_eval_wrapper.build_evaluators",
                       return_value=(nn.Identity(), TinyMotion(), TinyMovement())):
                evaluator = runtime.prepare_epoch_evaluator(config, state, model, "cpu")
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            writer = SummaryWriter(str(path / "tensorboard"))
            first = evaluator.run_epoch(model, 1, writer)
            second = evaluator.run_epoch(model, 2, writer)
            self.assertEqual(first, second)
            self.assertEqual(first["SRA"], 100)
            self.assertEqual(len(evaluator.real_embeddings), 5)
            self.assertEqual([p.requires_grad for p in model.parameters()], flags)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, weights[name]))
            files = evaluator.save_curves(writer)
            self.assertEqual([f.name for f in files], ["SRA.png", "FID.png"])
            for f in files:
                self.assertTrue(f.read_bytes().startswith(b"\x89PNG"))
            writer.close()
            events = EventAccumulator(str(path / "tensorboard")).Reload()
            self.assertEqual([e.step for e in events.Scalars("Eval/SRA")], [1, 2])
            self.assertEqual([e.value for e in events.Scalars("Eval/SRA")], [100, 100])
            self.assertEqual(len(events.Scalars("Eval/FID")), 2)
            self.assertIn("Eval/Curves/SRA", events.Tags()["images"])
            rows = (evaluator.directory / "metrics.csv").read_text().splitlines()
            self.assertEqual(len(rows), 3)
            self.assertEqual(json.loads((evaluator.directory / "protocol.json").read_text())
                             ["samples"][0]["classifier_label"],
                             evaluator.labels[evaluator.dataset.items[evaluator.indices[0]]["motion_id"]])


if __name__ == "__main__":
    unittest.main()
