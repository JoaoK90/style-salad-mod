"""Style-balanced training batches."""
import random
from collections import defaultdict

from torch.utils.data import BatchSampler


class TrainSampler(BatchSampler):
    """Batches of ``batch_size // samples_per_style`` styles with ``samples_per_style`` clips each.

    Clips of one style are adjacent in a batch, which the loss-conditional model relies on to
    pair every sample with a partner of the same style. The batches are drawn again (with
    Python's ``random``) every time the sampler is iterated, i.e. once per epoch.
    """

    def __init__(self, config, dataset):
        self.dataset = dataset
        self.batch_size = int(config["batch_size"])
        self.samples_per_style = int(config["samples_per_style"])
        self.styles_to_indices = defaultdict(list)
        for index, clip in enumerate(dataset.items):
            self.styles_to_indices[clip.style_idx].append(index)
        self.styles = list(self.styles_to_indices)
        if not self.styles:
            raise ValueError("TrainSampler found no styles with samples in the dataset.")
        self._generate_batches()

    def _generate_batches(self):
        styles_per_batch = max(1, self.batch_size // self.samples_per_style)
        all_indices = [i for style in self.styles for i in self.styles_to_indices[style]]
        self.batches = []
        for _ in range(len(self.dataset) // self.batch_size):
            if styles_per_batch <= len(self.styles):
                chosen_styles = random.sample(self.styles, styles_per_batch)
            else:
                chosen_styles = random.choices(self.styles, k=styles_per_batch)
            batch = []
            for style in chosen_styles:
                pool = self.styles_to_indices[style]
                if len(pool) >= self.samples_per_style:
                    batch.extend(random.sample(pool, self.samples_per_style))
                else:
                    batch.extend(random.choices(pool, k=self.samples_per_style))
            if len(batch) > self.batch_size:
                batch = batch[:self.batch_size]
            elif len(batch) < self.batch_size:
                batch.extend(random.choices(all_indices, k=self.batch_size - len(batch)))
            self.batches.append(batch)

    def __iter__(self):
        self._generate_batches()
        random.shuffle(self.batches)
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)
