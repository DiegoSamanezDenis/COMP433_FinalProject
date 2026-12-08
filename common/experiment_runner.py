import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import pandas as pd

from .data import DEFAULT_SEEDS, load_splits
from .evaluate import evaluate, summarize


def run_experiments(
    model_factory: Callable[..., Any],
    model_name: str,
    experiments: Sequence[Mapping[str, Any]],
    selected_stages: Sequence[str],
    results_csv: str,
    author: str,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    data_kwargs: Optional[Mapping[str, Any]] = None,
) -> pd.DataFrame:
    if not selected_stages:
        raise ValueError("Select at least one experiment stage")
    if not results_csv:
        raise ValueError("results_csv is required so experiment results are persisted")

    data_kwargs = dict(data_kwargs or {})
    split_kwargs = {
        key: value for key, value in data_kwargs.items()
        if key in ("root", "labels")
    }
    selected = [
        experiment
        for stage_name in selected_stages
        for experiment in experiments
        if experiment.get("stage") == stage_name
    ]
    available_stages = {experiment.get("stage") for experiment in experiments}
    unknown_stages = set(selected_stages) - available_stages
    if unknown_stages:
        raise ValueError(f"Unknown experiment stages: {sorted(unknown_stages)}")
    if not selected:
        raise ValueError("No experiment configurations match the selected stages")

    result_path = Path(results_csv)
    os.makedirs(str(result_path.parent), exist_ok=True)

    for experiment in selected:
        stage = experiment.get("stage")
        name = experiment.get("name")
        hparams = experiment.get("hparams")
        if not isinstance(stage, str) or not stage:
            raise ValueError("Each experiment must have a non-empty stage")
        if not isinstance(name, str) or not name:
            raise ValueError("Each experiment must have a non-empty name")
        if not isinstance(hparams, Mapping):
            raise ValueError(f"Experiment '{name}' must provide hparams as a mapping")

        experiment_seeds = experiment.get("seeds", seeds)
        if not experiment_seeds:
            raise ValueError(f"Experiment '{name}' has no seeds to evaluate")
        method = f"{model_name}_{stage}_{name}_{author}"
        hparams_json = json.dumps(dict(hparams), sort_keys=True)
        split_definitions = load_splits(experiment_seeds, **split_kwargs)

        completed_split_ids = set()
        if result_path.exists():
            existing = pd.read_csv(result_path)
            required_columns = {"method", "hparams", "split_id"}
            missing = required_columns - set(existing.columns)
            if missing:
                raise ValueError(
                    f"{result_path} is missing required columns: {sorted(missing)}"
                )
            matching = existing[
                (existing["method"] == method)
                & (existing["hparams"] == hparams_json)
            ]
            completed_split_ids = set(matching["split_id"].astype(str))

        pending_splits = [
            split for split in split_definitions
            if split["id"] not in completed_split_ids
        ]
        if not pending_splits:
            print(f"{method}: all requested splits already exist; skipping")
            continue

        evaluate(
            lambda hp=dict(hparams): model_factory(**hp),
            method,
            hparams=dict(hparams),
            splits=pending_splits,
            results_csv=str(result_path),
            author=author,
            **data_kwargs,
        )

    summary = summarize(str(result_path))
    summary_path = result_path.with_name(f"{result_path.stem}_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"\nSaved per-split results: {result_path}")
    print(f"Saved experiment summary: {summary_path}")
    return summary
