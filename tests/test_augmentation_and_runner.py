import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from common import experiment_runner
from common.augmentation import CIFAR10Dataset, get_cifar_augmentation
from common.data import to_tensor


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
        self.labels = np.array([0, 1], dtype=np.int64)

    def test_no_augmentation_matches_shared_tensor_preprocessing(self):
        image, label = CIFAR10Dataset(self.images, self.labels, augment=False)[0]

        self.assertEqual(label, 0)
        self.assertTrue(torch.equal(image, to_tensor(self.images[:1])[0]))

    def test_supported_policies_preserve_image_shape_and_label(self):
        for policy in ("none", "crop", "flip", "crop_flip", "crop_flip_color"):
            with self.subTest(policy=policy):
                image, label = CIFAR10Dataset(
                    self.images, self.labels, augment=policy
                )[1]
                self.assertEqual(tuple(image.shape), (3, 32, 32))
                self.assertEqual(label, 1)

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            get_cifar_augmentation("unknown")


class ExperimentRunnerTests(unittest.TestCase):
    def test_resume_runs_only_missing_splits_and_writes_summary(self):
        calls = []

        def fake_load_splits(seeds, **kwargs):
            self.assertFalse(kwargs)
            return [{"id": f"s{seed}", "seed": seed} for seed in seeds]

        def fake_evaluate(make_method, method, hparams, splits, results_csv,
                          author, **kwargs):
            self.assertFalse(kwargs)
            self.assertIsNotNone(author)
            self.assertTrue(make_method())
            calls.append([split["id"] for split in splits])
            rows = [
                {
                    "method": method,
                    "hparams": json.dumps(hparams, sort_keys=True),
                    "split_id": split["id"],
                    "device": "cpu",
                    "accuracy": 0.5,
                    "train_time_s": 1.0,
                    "infer_ms_per_img": 2.0,
                }
                for split in splits
            ]
            pd.DataFrame(rows).to_csv(
                results_csv,
                mode="a",
                index=False,
                header=not Path(results_csv).exists(),
            )

        config = [{
            "stage": "screen",
            "name": "baseline",
            "hparams": {"augmentation": "none"},
        }]
        with tempfile.TemporaryDirectory() as directory:
            results_csv = str(Path(directory) / "quinton.csv")
            with patch.object(experiment_runner, "load_splits", fake_load_splits), \
                    patch.object(experiment_runner, "evaluate", fake_evaluate):
                experiment_runner.run_experiments(
                    lambda **hparams: hparams,
                    "c1_vit",
                    config,
                    ["screen"],
                    results_csv,
                    "quinton",
                    seeds=[0, 1],
                )
                experiment_runner.run_experiments(
                    lambda **hparams: hparams,
                    "c1_vit",
                    config,
                    ["screen"],
                    results_csv,
                    "quinton",
                    seeds=[0, 1, 2],
                )

            self.assertEqual(calls, [["s0", "s1"], ["s2"]])
            self.assertEqual(len(pd.read_csv(results_csv)), 3)
            self.assertTrue(Path(directory, "quinton_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
