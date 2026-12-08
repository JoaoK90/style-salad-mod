"""CPU checks of the leak-free train/validation split and the fixed validation batches."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from style_salad.data.splits import fixed_validation_batches, grouped_split, recording_id  # noqa: E402
from style_salad.data.style100 import StyleClip  # noqa: E402


def clips():
    """3 styles x 10 recordings, each with its mirrored copy ("M" prefix)."""
    return [StyleClip(f"{prefix}{style:02d}{take:04d}", style, f"Style{style}", 0, 100, prefix == "M")
            for style in range(3) for take in range(10) for prefix in ("", "M")]


class SplitTests(unittest.TestCase):
    def test_recording_id_strips_the_mirror_prefix(self):
        self.assertEqual(recording_id("M030001"), "030001")
        self.assertEqual(recording_id("030001"), "030001")

    def test_split_keeps_copies_together_drops_test_recordings_and_is_deterministic(self):
        items = clips()
        train, val, audit = grouped_split(items, 0.2, seed=3, test_ids=["M000003"])
        recordings = lambda indices: {recording_id(items[i].motion_id) for i in indices}  # noqa: E731
        self.assertFalse(recordings(train) & recordings(val))
        self.assertNotIn("000003", recordings(train) | recordings(val))
        self.assertEqual(sorted(train + val), [i for i, c in enumerate(items) if recording_id(c.motion_id) != "000003"])
        self.assertEqual(audit["test_items_excluded"], 2)
        self.assertEqual(grouped_split(items, 0.2, seed=3, test_ids=["M000003"])[:2], (train, val))

    def test_validation_batches_are_full_style_blocks_covering_every_clip(self):
        items = clips()
        batches = fixed_validation_batches(items, batch_size=8, samples_per_style=4, seed=1)
        self.assertEqual({index for b in batches for index, _ in b}, set(range(len(items))))
        pairs = [pair for b in batches for pair in b]
        self.assertEqual(len(pairs), len(set(pairs)), "a repeated clip must get a new view number")
        for b in batches:
            styles = [items[index].style_idx for index, _ in b]
            self.assertEqual(len(b), 8)
            self.assertEqual(styles, [styles[0]] * 4 + [styles[4]] * 4)
            self.assertNotEqual(styles[0], styles[4])


if __name__ == "__main__":
    unittest.main()
