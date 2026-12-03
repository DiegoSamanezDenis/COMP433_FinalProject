import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
DEFAULT_SEEDS = list(range(10))     
EXTRA_SEEDS = list(range(10, 20))   
DEFAULT_ROOT = "/content/data"     
CIFAR_MEAN = (0.4914, 0.4822, 0.4465) 
CIFAR_STD = (0.247, 0.243, 0.261)
_CACHE = {}

def load_cifar10_train(root=DEFAULT_ROOT):
    if root not in _CACHE:
        from torchvision.datasets import CIFAR10
        ds = CIFAR10(root, train=True, download=True)
        _CACHE[root] = (np.asarray(ds.data), np.asarray(ds.targets, dtype=np.int64))
    return _CACHE[root]

def split_indices(targets, seed):
    rng = np.random.RandomState(seed)
    classes = rng.permutation(10)[:2]
    targets = np.asarray(targets)
    train_ids, val_ids = [], []
    for label in classes:
        ids = rng.permutation(np.flatnonzero(targets == label))
        train_ids.extend(ids[:50])
        val_ids.extend(ids[50:400])
    return classes, np.array(train_ids), np.array(val_ids)

def load_splits(seeds=DEFAULT_SEEDS, root=DEFAULT_ROOT, labels=None):
    if labels is None:
        labels = load_cifar10_train(root)[1]
    splits = []
    for seed in seeds:
        classes, tr, va = split_indices(labels, seed)
        assert not set(tr) & set(va)
        a, b = int(classes[0]), int(classes[1])
        splits.append({"id": f"s{seed}_{CLASSES[a]}-{CLASSES[b]}", "seed": seed, "classes": [a, b], "class_names": [CLASSES[a], CLASSES[b]], "train_idx": tr, "val_idx": va})
    return splits

def get_split(split, root=DEFAULT_ROOT, images=None, labels=None):
    if images is None:
        images, labels = load_cifar10_train(root)
    a, b = split["classes"]

    def take(idx):
        y = labels[idx]
        assert set(np.unique(y)) <= {a, b}, "split indices don't match its classes"
        return images[idx], (y == b).astype(np.int64)

    x_tr, y_tr = take(split["train_idx"])
    x_val, y_val = take(split["val_idx"])
    return x_tr, y_tr, x_val, y_val

def to_tensor(x, normalize=True):
    import torch
    t = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
    if normalize:
        mean = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
        t = (t - mean) / std
    return t
