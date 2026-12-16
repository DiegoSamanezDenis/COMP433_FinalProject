import json
import os
import platform
import random
import time
from datetime import datetime
import numpy as np
import pandas as pd
from .data import DEFAULT_SEEDS, get_split, load_splits

try:
    import torch
except ImportError:  
    torch = None

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def _sync():
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()

def device_name():
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"CPU ({platform.processor() or platform.machine()})"


def evaluate(make_method, method, hparams=None, seeds=DEFAULT_SEEDS, splits=None, results_csv=None, author="", verbose=True, get_data=get_split, **data_kwargs):
    if splits is None:
        splits = load_splits(seeds, **{k: v for k, v in data_kwargs.items() if k in ("root", "labels")})
    hparams = hparams or {}
    dev = device_name()
    rows = []

    for s in splits:
        x_tr, y_tr, x_val, y_val = get_data(s, **data_kwargs)
        set_seed(s["seed"])
        model = make_method()

        _sync()
        t0 = time.perf_counter()
        model.fit(x_tr, y_tr)
        _sync()
        train_t = time.perf_counter() - t0
        _sync()
        t0 = time.perf_counter()
        pred = np.asarray(model.predict(x_val)).reshape(-1)
        _sync()
        infer_t = time.perf_counter() - t0

        acc = float((pred == y_val).mean())
        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "author": author, "method": method,
            "hparams": json.dumps(hparams, sort_keys=True),
            "split_id": s["id"], "pair": "-".join(s["class_names"]),
            "seed": s["seed"],
            "accuracy": acc, "train_time_s": train_t,
            "infer_time_s": infer_t,
            "infer_ms_per_img": infer_t / len(y_val) * 1000,
            "device": dev,
        }
        rows.append(row)
        if verbose:
            print(f"{s['id']:<26} acc={acc:.3f}  train={train_t:7.2f}s  infer={row['infer_ms_per_img']:.3f}ms/img")
        if results_csv:  
            os.makedirs(os.path.dirname(results_csv) or ".", exist_ok=True)
            pd.DataFrame([row]).to_csv(results_csv, mode="a", index=False,
                                       header=not os.path.exists(results_csv))
    df = pd.DataFrame(rows)
    if verbose:
        print(f"\n{method}: accuracy {df.accuracy.mean():.4f} ± {df.accuracy.std():.4f} "
              f"over {len(df)} splits | train {df.train_time_s.mean():.2f}s | "
              f"infer {df.infer_ms_per_img.mean():.3f} ms/img | {dev}")
    return df

def summarize(results_csvs):
    if isinstance(results_csvs, str):
        results_csvs = [results_csvs]
    df = pd.concat([pd.read_csv(p) for p in results_csvs], ignore_index=True)
    return (df.groupby(["method", "hparams", "device"])
              .agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                   n_splits=("accuracy", "size"),
                   train_s=("train_time_s", "mean"),
                   infer_ms_img=("infer_ms_per_img", "mean"))
              .sort_values("acc_mean", ascending=False)
              .reset_index())
