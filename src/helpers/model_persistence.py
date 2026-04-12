from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = _PROJECT_ROOT / "saved_models"

def _slugify(name: str) -> str:
    slug = name.lower().strip()
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"[\s_]+", "_", slug)
    return slug


def _serialize_params(params) -> dict | str:
    if isinstance(params, str):
        return params

    clean = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            clean[k] = float(v)
        elif isinstance(v, np.ndarray):
            clean[k] = v.tolist()
        else:
            clean[k] = v
    return clean



def save_model(
    model,
    model_name: str,
    metrics: dict | None = None,
    hyperparams: dict | None = None,
    comment: str = "",
    preprocessing_pipeline=None,
    feature_names: list[str] | None = None,
    threshold: float | None = None,
    models_dir: str | Path | None = None,
) -> Path:
    models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
    folder = models_dir / _slugify(model_name)
    folder.mkdir(parents=True, exist_ok=True)

    model_path = folder / "model.joblib"
    joblib.dump(model, model_path)

    if hyperparams is None:
        try:
            hyperparams = model.get_params()
        except AttributeError:
            hyperparams = {}

    metadata = {
        "model_name": model_name,
        "model_class": type(model).__name__,
        "hyperparams": _serialize_params(hyperparams),
        "metrics": metrics or {},
        "comment": comment,
        "threshold": threshold,
        "feature_names": feature_names,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "has_preprocessing": preprocessing_pipeline is not None,
    }

    meta_path = folder / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    if preprocessing_pipeline is not None:
        joblib.dump(preprocessing_pipeline, folder / "preprocessing.joblib")

    print(f"Saved '{model_name}' → {folder}")
    return folder


def load_model(
    model_name: str,
    models_dir: str | Path | None = None,
) -> dict:
    models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
    folder = models_dir / _slugify(model_name)

    if not folder.exists():
        raise FileNotFoundError(
            f"No saved model found for '{model_name}' at {folder}"
        )

    model = joblib.load(folder / "model.joblib")

    with open(folder / "metadata.json") as f:
        metadata = json.load(f)

    preprocessing = None
    prep_path = folder / "preprocessing.joblib"
    if prep_path.exists():
        preprocessing = joblib.load(prep_path)

    return {
        "model": model,
        "metadata": metadata,
        "preprocessing": preprocessing,
    }


def list_saved_models(
    models_dir: str | Path | None = None,
) -> pd.DataFrame:
    models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR

    if not models_dir.exists():
        return pd.DataFrame()

    rows = []
    for meta_file in sorted(models_dir.glob("*/metadata.json")):
        with open(meta_file) as f:
            meta = json.load(f)
        metrics = meta.get("metrics", {})
        rows.append({
            "model_name": meta["model_name"],
            "model_class": meta.get("model_class", ""),
            "train_auroc": metrics.get("train_auroc"),
            "val_auroc": metrics.get("val_auroc"),
            "train_f1": metrics.get("train_f1"),
            "val_f1": metrics.get("val_f1"),
            "threshold": meta.get("threshold"),
            "comment": meta.get("comment", ""),
            "saved_at": meta.get("saved_at", ""),
        })

    return pd.DataFrame(rows)


def save_all_models(
    model_map: dict,
    results_dict: dict,
    preprocessing_pipeline=None,
    feature_names: list[str] | None = None,
    models_dir: str | Path | None = None,
) -> list[Path]:
    paths = []
    for name, model in model_map.items():
        result = results_dict.get(name, {})
        metrics = {
            k: result[k]
            for k in ("train_auroc", "val_auroc", "train_f1", "val_f1")
            if k in result
        }
        path = save_model(
            model=model,
            model_name=name,
            metrics=metrics,
            hyperparams=result.get("hyperparams"),
            comment=result.get("comment", ""),
            preprocessing_pipeline=preprocessing_pipeline,
            feature_names=feature_names,
            models_dir=models_dir,
        )
        paths.append(path)
    return paths


def compare_models(
    models_dir: str | Path | None = None,
    sort_by: str = "val_auroc",
) -> pd.io.formats.style.Styler:
    df = list_saved_models(models_dir)
    if df.empty:
        print("No saved models found.")
        return df.style

    df = df.sort_values(sort_by, ascending=False).reset_index(drop=True)

    numeric_cols = ["train_auroc", "val_auroc", "train_f1", "val_f1"]
    present = [c for c in numeric_cols if c in df.columns and df[c].notna().any()]

    styled = (
        df.style
        .format({c: "{:.4f}" for c in present}, na_rep="—")
        .highlight_max(subset=[c for c in present if c.startswith("val_")], color="lightgreen")
        .highlight_min(subset=[c for c in present if c.startswith("val_")], color="lightsalmon")
        .set_properties(**{"text-align": "left"})
    )
    return styled

