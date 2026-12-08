"""Evaluate a Style-SALAD checkpoint on the SMooDi style-transfer test set.

    python -m style_salad.evaluation.evaluate --config configs/exp2_baseline.yaml [--checkpoint_path ...]

Appends one row (run, guidance settings, metrics) to ``<evaluation_dir>/<csv_name>``
(default ``./artifacts/evaluation/metrics.csv``; ``metrics_alpha_<alpha>.csv`` for
loss-conditional models). With ``eval_set: training`` in the config, the training-set
protocol of ``training_eval`` runs instead.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from salad.utils.motion_process import recover_from_ric
from salad.utils.word_vectorizer import WordVectorizer
from style_salad.config import (
    add_style_guidance_schedule_arguments, checkpoint_path, load_config, set_alpha, set_style_guidance_schedule,
)
from style_salad.evaluation.evaluators import (
    configured_classifier, configured_normalization, load_t2m_evaluators, renormalize, stats_paths,
)
from style_salad.evaluation.metrics import TestSetMetrics
from style_salad.evaluation.test_set import StyleTransferTestSet, collate
from style_salad.models.checkpoints import load_checkpoint
from style_salad.models.t2sm import Text2StylizedMotion
from style_salad.utils.random_state import set_seed
from style_salad.utils.tables import append_row


class TestSetEvaluation:
    """Generates every test pair and accumulates the metrics.

    The construction order is kept (model, classifier, evaluators, test set): the random numbers
    they consume decide the DataLoader worker seeds, hence the test pairs.
    """

    def __init__(self, config):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = Text2StylizedMotion.from_config(config["model"], self.device)
        load_checkpoint(self.model, checkpoint_path(config))
        self.model.eval().requires_grad_(False)

        self.classifier, self.labels = configured_classifier(config, self.device)
        # Kept from the original protocol: the classifier runs in TRAINING mode (dropout active),
        # so its predictions are noisy. Remove this line to evaluate deterministically.
        self.classifier.train()
        self.metrics = TestSetMetrics()
        self.text_encoder, self.motion_encoder, self.movement_encoder = load_t2m_evaluators(
            self.device, config.get("t2m_evaluator_checkpoint_dir", "./checkpoints"))

        # The generator works in the T2M normalization (the training configs use the same
        # HumanML3D statistics); the classifier and the test clips use the 100STYLE one.
        self.style_stats = configured_normalization(config, "style", self.device)
        self.t2m_stats = configured_normalization(config, "eval", self.device)
        style_mean_path, style_std_path = stats_paths(config, "style")
        test_set = StyleTransferTestSet(
            mean=np.load(style_mean_path),
            std=np.load(style_std_path),
            word_vectorizer=WordVectorizer(config.get("glove_dir", "./glove"), config.get("glove_vocab", "our_vab")),
            labels=self.labels,
            humanml_motion_dir=config.get("humanml_motion_dir", "./dataset/humanml3d/new_joint_vecs"),
            humanml_text_dir=config.get("humanml_text_dir", "./dataset/humanml3d/texts"),
            humanml_ids_file=config.get("eval_humanml_split_file", "./dataset/100style/test_humanml.txt"),
            style_motion_dir=config.get("style_motion_dir", "./dataset/100style/new_joint_vecs"),
            style_text_dir=config.get("style_text_dir", "./dataset/100style/texts"),
            style_ids_file=config.get("eval_style_split_file", "./dataset/100style/test_100STYLE_Filter.txt"),
        )
        self.loader = DataLoader(test_set, batch_size=32, shuffle=False, num_workers=4,
                                 pin_memory=self.device.type == "cuda", drop_last=True, collate_fn=collate)

    def run(self):
        for i, batch in enumerate(tqdm(self.loader, desc="Evaluating")):
            self.evaluate_batch(batch)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if i % 10 == 0 and i > 0:
                print(f"Batch {i}:")
                self.report()
        return self.report()

    def report(self):
        metrics = self.metrics.compute()
        for name, value in metrics.items():
            print(f"{name}: {float(value)}")
        return metrics

    @torch.no_grad()
    def evaluate_batch(self, batch):
        device = self.device
        lengths = torch.as_tensor(batch.lengths, device=device)
        labels = batch.labels.to(device)
        references = renormalize(batch.references.to(device), self.style_stats, self.t2m_stats)
        start = time.time()
        generated = self.model.generate(references, batch.captions, lengths,
                                        torch.as_tensor(batch.reference_lengths, device=device))
        seconds = time.time() - start

        generated = renormalize(generated, self.t2m_stats, self.style_stats)
        logits = self.classifier(generated)
        predicted = logits.argmax(dim=1)
        style_of = self.labels.style_of_label
        print(f"Name: {style_of[int(labels[0])]} -> {style_of[int(predicted[0])]}")
        joints = recover_from_ric(self.style_stats.to_physical(generated), 22)

        # The T2M encoders need decreasing lengths (this numpy ordering decides the R-precision groups).
        order = np.argsort(lengths.tolist())[::-1].copy()
        generated = renormalize(generated, self.style_stats, self.t2m_stats)[order]
        motions = renormalize(batch.motions.to(device), self.style_stats, self.t2m_stats)[order]
        encoder_lengths = torch.div(lengths[order], 4, rounding_mode="floor")
        generated_emb = self.motion_encoder(self.movement_encoder(generated[..., :-4]), encoder_lengths)
        real_emb = self.motion_encoder(self.movement_encoder(motions[..., :-4]), encoder_lengths)
        text_emb = self.text_encoder(batch.word_embs.to(device), batch.pos_ohot.to(device),
                                     batch.text_lengths.to(device))[order]
        self.metrics.update(text_emb.cpu(), generated_emb.cpu(), real_emb.cpu(), logits.cpu(), labels.cpu(),
                            joints.cpu(), seconds)


def write_row(config, metrics):
    model_config = config["model"]
    row = {"run": config["run_name"],
           "style_weight": model_config.get("style_weight"),
           "style_guidance": model_config.get("style_guidance")}
    csv_name = config.get("csv_name", "metrics.csv")
    conditional = model_config.get("loss_conditional", {})
    if conditional.get("enabled", False):
        row["alpha"] = conditional.get("inference_alpha", 0.5)
        if csv_name == "metrics.csv":  # keep the conditional schema out of the default CSV
            csv_name = f"metrics_alpha_{row['alpha']:g}.csv"
    row.update({name: value.item() if isinstance(value, torch.Tensor) else value
                for name, value in metrics.items()})
    append_row(Path(config.get("evaluation_dir", "./artifacts/evaluation")) / csv_name, row)


def parse_config():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="Experiment YAML file")
    parser.add_argument("--alpha", type=float, help="Style/content preference (loss-conditional checkpoints)")
    parser.add_argument("--style_weight", type=float, help="Override model.style_weight")
    parser.add_argument("--style_guidance", type=float, help="Override model.style_guidance")
    add_style_guidance_schedule_arguments(parser)
    parser.add_argument("--recompute_guided_v_pred", action="store_true",
                        help="Recompute the velocity after each style-guidance step (model.recompute_v_guided)")
    parser.add_argument("--csv_name", help="CSV file name in evaluation_dir")
    parser.add_argument("--checkpoint", help="Checkpoint file name in the run's checkpoint_dir")
    parser.add_argument("--checkpoint_path", help="Exact checkpoint path (overrides --checkpoint)")
    parser.add_argument("--style_classifier_path", help="Style classifier weights")
    parser.add_argument("--style_classifier_nclasses", type=int, help="Number of classifier outputs")
    parser.add_argument("--style_name_dict_path", help="Classifier label file")
    args = parser.parse_args()

    config = load_config(args.config)
    set_alpha(config, args.alpha)
    set_style_guidance_schedule(config, args)
    for key, value in (("style_weight", args.style_weight), ("style_guidance", args.style_guidance)):
        if value is not None:
            config["model"][key] = value
    if args.recompute_guided_v_pred:
        config["model"]["recompute_v_guided"] = True
    for key, value in (("csv_name", args.csv_name), ("checkpoint_name", args.checkpoint),
                       ("checkpoint_path", args.checkpoint_path),
                       ("style_classifier_path", args.style_classifier_path),
                       ("style_classifier_nclasses", args.style_classifier_nclasses),
                       ("style_name_dict_path", args.style_name_dict_path)):
        if value is not None:
            config[key] = value
    return config


def main():
    config = parse_config()
    set_seed(config["random_seed"])
    if config.get("eval_set") == "training":
        from style_salad.evaluation.training_eval import evaluate_training_set
        evaluate_training_set(config)
        return
    write_row(config, TestSetEvaluation(config).run())


if __name__ == "__main__":
    main()
