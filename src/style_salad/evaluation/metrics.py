"""Motion generation metrics: FID, style recognition accuracy (SRA), R-precision, foot skating.

``TestSetMetrics`` accumulates the test-set evaluation batch by batch (SMooDi protocol).
"""
import numpy as np
import scipy.linalg
import torch
from scipy.ndimage import uniform_filter1d


def activation_statistics(activations):
    """[N, D] -> (mean [D], covariance [D, D])."""
    return np.mean(activations, axis=0), np.cov(activations, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Frechet distance between N(mu1, sigma1) and N(mu2, sigma2) (stable version by D. Sutherland)."""
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    if mu1.shape != mu2.shape or sigma1.shape != sigma2.shape:
        raise ValueError("The two distributions have different dimensions.")
    diff = mu1 - mu2
    covmean, _ = scipy.linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        print(f"fid calculation produces singular product; adding {eps} to diagonal of cov estimates")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = scipy.linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    # Numerical error might give a slight imaginary component.
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"Imaginary component {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)


def fid(real, generated):
    """FID between two [N, D] embedding sets."""
    return frechet_distance(*activation_statistics(real), *activation_statistics(generated))


def fid_and_sra(real, generated, correct, count):
    """Checked FID over all embeddings and top-1 SRA in percent."""
    real = np.asarray(real, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    if real.ndim != 2 or real.shape != generated.shape or len(real) < 2:
        raise ValueError("Expected matching N x D embedding arrays, with N >= 2.")
    if not np.isfinite(real).all() or not np.isfinite(generated).all():
        raise FloatingPointError("Nonfinite evaluation embeddings.")
    if count != len(real) or not 0 <= correct <= count:
        raise ValueError("SRA and FID sample counts disagree.")
    value = float(fid(real, generated))
    if not np.isfinite(value) or value < -1e-3:
        raise FloatingPointError(f"Invalid FID: {value}")
    return {"SRA": 100.0 * correct / count, "FID": max(0.0, value)}


def topk_accuracy(logits, labels, topk=(1, 3, 5)):
    """Percentages of samples whose label is among the k best logits, one [1] tensor per k."""
    _, predicted = logits.squeeze().topk(max(topk), 1, True, True)
    correct = predicted.t().eq(labels.view(1, -1).expand_as(predicted.t()))
    return [correct[:k].reshape(-1).float().sum(0, keepdim=True).mul_(100.0 / labels.size(0)) for k in topk]


def skating_ratio(joints):
    """joints [B, 22, 3, F] (y up) -> fraction of frames where a grounded foot slides, per sample."""
    fps, height_threshold, velocity_threshold, window = 20.0, 0.05, 0.50, 5
    feet = joints[:, [10, 11], :, :].detach().cpu().numpy()  # left and right foot: [B, 2, 3, F]
    velocity = np.linalg.norm(feet[:, :, [0, 2], 1:] - feet[:, :, [0, 2], :-1], axis=2) * fps
    mean_velocity = uniform_filter1d(velocity, axis=-1, size=window, mode="constant", origin=0)
    height = feet[:, :, 1, :]
    contact = (height[:, :, :-1] < height_threshold) & (height[:, :, 1:] < height_threshold)
    skating = contact & (velocity > velocity_threshold) & (mean_velocity > velocity_threshold)
    skating = skating[:, 0, :] | skating[:, 1, :]  # either foot
    return np.sum(skating, axis=1) / skating.shape[1]


def diversity(activations, times):
    """Mean distance between ``times`` random pairs of embeddings (numpy RNG)."""
    first = np.random.choice(len(activations), times, replace=False)
    second = np.random.choice(len(activations), times, replace=False)
    return scipy.linalg.norm(activations[first] - activations[second], axis=1).mean()


def euclidean_distance_matrix(a, b):
    """[N1, D], [N2, D] -> [N1, N2] Euclidean distances."""
    d1 = -2 * torch.mm(a, b.T)
    d2 = torch.sum(torch.square(a), axis=1, keepdims=True)
    d3 = torch.sum(torch.square(b), axis=1)
    return torch.sqrt(d1 + d2 + d3)


def r_precision(texts, motions, group_size, top_k):
    """Matching score sum and top-k hit counts over consecutive groups of ``group_size`` pairs."""
    score = torch.zeros(())
    hits = torch.zeros((top_k,))
    for start in range(0, len(texts) // group_size * group_size, group_size):
        distances = euclidean_distance_matrix(texts[start:start + group_size],
                                              motions[start:start + group_size]).nan_to_num()
        score += distances.trace()
        ranking = torch.argsort(distances, dim=1)
        matches = ranking == torch.arange(group_size)[:, None]
        hits += torch.cumsum(matches[:, :top_k], dim=1).bool().sum(dim=0)
    return score, hits


# Column order of the evaluation CSV.
METRIC_NAMES = (
    "Matching_score", "gt_Matching_score",
    "R_precision_top_1", "R_precision_top_2", "R_precision_top_3",
    "gt_R_precision_top_1", "gt_R_precision_top_2", "gt_R_precision_top_3",
    "FID", "SRA", "SRA_3", "SRA_5", "skate_ratio", "Inference_time", "Diversity", "gt_Diversity",
)


class TestSetMetrics:
    """Accumulates the per-batch outputs of the test-set evaluation; ``compute`` derives the metrics.

    ``compute`` draws random numbers (R-precision groups with the Torch CPU generator, diversity
    pairs with NumPy), so its result is cached until the next ``update``.
    """

    GROUP_SIZE = 32
    TOP_K = 3
    DIVERSITY_TIMES = 20

    def __init__(self):
        self.text, self.generated, self.real = [], [], []
        self.logits, self.labels, self.joints, self.seconds = [], [], [], []
        self._result = None

    def update(self, text, generated, real, logits, labels, joints, seconds):
        """Embeddings [B, ...] (flattened here), style logits [B, C], labels [B],
        generated joints [B, F, 22, 3] and the generation time of the batch."""
        self.text.append(text.flatten(1))
        self.generated.append(generated.flatten(1))
        self.real.append(real.flatten(1))
        self.logits.append(logits)
        self.labels.append(labels)
        self.joints.append(joints)
        self.seconds.append(seconds)
        self._result = None

    def compute(self):
        if self._result is None:
            self._result = self._compute()
        return self._result

    def _compute(self):
        count = sum(len(batch) for batch in self.text)
        if count <= self.GROUP_SIZE or count <= self.DIVERSITY_TIMES:
            raise ValueError(f"Too few test samples for the metrics: {count}")
        shuffle = torch.randperm(count)
        texts = torch.cat(self.text).cpu()[shuffle]
        generated = torch.cat(self.generated).cpu()[shuffle]
        real = torch.cat(self.real).cpu()[shuffle]
        logits = torch.cat(self.logits).cpu()[shuffle]
        labels = torch.cat(self.labels).cpu()[shuffle]

        metrics = {}
        pairs = count // self.GROUP_SIZE * self.GROUP_SIZE
        for prefix, motions in (("", generated), ("gt_", real)):
            score, hits = r_precision(texts, motions, self.GROUP_SIZE, self.TOP_K)
            metrics[f"{prefix}Matching_score"] = score / pairs
            for k in range(self.TOP_K):
                metrics[f"{prefix}R_precision_top_{k + 1}"] = hits[k] / pairs
        generated, real = generated.numpy(), real.numpy()
        metrics["FID"] = fid(real, generated)
        metrics["SRA"], metrics["SRA_3"], metrics["SRA_5"] = topk_accuracy(logits, labels)
        metrics["skate_ratio"] = sum(skating_ratio(joints.permute(0, 2, 3, 1)).mean()
                                     for joints in self.joints) / len(self.joints)
        total_seconds = sum(self.seconds)
        print("all_time", total_seconds)
        metrics["Inference_time"] = total_seconds / len(self.seconds)
        metrics["Diversity"] = diversity(generated, self.DIVERSITY_TIMES)
        metrics["gt_Diversity"] = diversity(real, self.DIVERSITY_TIMES)
        return {name: metrics[name] for name in METRIC_NAMES}

