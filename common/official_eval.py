import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CLASSES, DEFAULT_ROOT, load_cifar10_train
from .evaluate import evaluate, set_seed

TEST_SPLITS_DIR = Path(__file__).resolve().parent.parent / "test_splits"
TEST_INSTANCES = list(range(1, 51))
_TEST_CACHE = {}


def load_cifar10_test(root=DEFAULT_ROOT):
    if root not in _TEST_CACHE:
        from torchvision.datasets import CIFAR10
        ds = CIFAR10(root, train=False, download=True)
        _TEST_CACHE[root] = (np.asarray(ds.data), np.asarray(ds.targets, dtype=np.int64))
    return _TEST_CACHE[root]


def load_test_splits(instances=TEST_INSTANCES, splits_dir=TEST_SPLITS_DIR):
    splits = []
    for i in instances:
        meta = json.loads((Path(splits_dir) / "splits" / f"split-{i:02d}.json").read_text())
        a, b = meta["classes_original"]
        names = [CLASSES[a], CLASSES[b]]
        assert meta["instance"] == i and meta["class_names"] == names
        splits.append({
            "id": f"t{i:02d}_{names[0]}-{names[1]}",
            "instance": i,
            "seed": meta["seed"],
            "classes": [a, b],
            "class_names": names,
            "train_idx": np.asarray(meta["train_indices"], dtype=np.int64),
            "test_idx": np.asarray(meta["test_indices"], dtype=np.int64),
        })
    return splits


def get_test_split(split, root=DEFAULT_ROOT):
    a, b = split["classes"]

    def take(images, labels, idx, per_class):
        y = labels[idx]
        assert (y == a).sum() == per_class and (y == b).sum() == per_class, "indices don't match the split's classes"
        return images[idx], (y == b).astype(np.int64)

    x_tr, y_tr = take(*load_cifar10_train(root), split["train_idx"], 50)
    x_te, y_te = take(*load_cifar10_test(root), split["test_idx"], 1000)
    return x_tr, y_tr, x_te, y_te


def warm_up(model_factory, hparams, split, root=DEFAULT_ROOT):
    x_tr, y_tr, x_te, _ = get_test_split(split, root)
    set_seed(split["seed"])
    model_factory(**hparams).fit(x_tr, y_tr).predict(x_te[:256])


def evaluate_official(model_factory, hparams, method, results_csv, author="", instances=TEST_INSTANCES, root=DEFAULT_ROOT, warmup=True):
    splits = load_test_splits(instances)
    ids = [s["id"] for s in splits]
    hparams_json = json.dumps(dict(hparams), sort_keys=True)
    path = Path(results_csv)

    def recorded():
        if not path.exists():
            return pd.DataFrame(columns=["method", "hparams", "split_id"])
        df = pd.read_csv(path)
        return df[(df.method == method) & (df.hparams == hparams_json) & df.split_id.isin(ids)]

    done = set(recorded().split_id.astype(str))
    pending = [s for s in splits if s["id"] not in done]
    if pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        if warmup:
            print("Warm up run started (not timed or recorded).")
            warm_up(model_factory, hparams, pending[0], root)
            print("Warm up done. Starting timed runs.")
        evaluate(lambda: model_factory(**hparams), method, hparams=dict(hparams), splits=pending,
                 results_csv=str(path), author=author, get_data=get_test_split, root=root)
    else:
        print(f"{method}: all requested instances already exist. Skipping.")

    df = recorded().set_index("split_id").loc[ids].reset_index()
    print(f"\n{method} on test instances {instances[0]}-{instances[-1]} (n={len(df)}): "
          f"accuracy {df.accuracy.mean():.4f} ± {df.accuracy.std():.4f} | "
          f"train {df.train_time_s.mean():.2f} ± {df.train_time_s.std():.2f}s | "
          f"infer {df.infer_ms_per_img.mean():.3f} ± {df.infer_ms_per_img.std():.3f} ms/img")
    return df
