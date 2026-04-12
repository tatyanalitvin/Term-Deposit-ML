from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, 
    auc, 
    f1_score, 
    confusion_matrix, 
    classification_report,
    precision_recall_curve
)


def predict_and_plot(
    model,
    inputs: pd.DataFrame,
    targets: pd.Series,
    name: str = "",
    threshold: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """
    Predict, plot ROC curve + confusion matrix side by side, print scores.
    """
    y_pred_proba = model.predict_proba(inputs)[:, 1]

    if threshold is not None:
        y_pred = (y_pred_proba >= threshold).astype(int)
    else:
        y_pred = model.predict(inputs)

    fpr, tpr, _ = roc_curve(targets, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    f1 = f1_score(targets, y_pred)
    cm = confusion_matrix(targets, y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ROC curve
    axes[0].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
    axes[0].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    axes[0].set_xlim([0.0, 1.0])
    axes[0].set_ylim([0.0, 1.05])
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"ROC Curve for {name}")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)

    # Confusion matrix
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1], cbar=True)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title(f"{name} Confusion Matrix")

    plt.tight_layout()
    plt.show()

    print(f"""===== {name} Results =====
    AUROC: {roc_auc:.4f}
    F1 Score: {f1:.4f}
    \n""")

    return y_pred, roc_auc, f1


def build_comparison_table(results_list: list[dict]) -> pd.io.formats.style.Styler:
    """
    Build comparison table from a list of result
    """
    df = pd.DataFrame(results_list)
    df = df.rename(columns={
        "model_name": "Model",
        "hyperparams": "Hyperparameters",
        "train_auroc": "Train AUROC",
        "val_auroc": "Val AUROC",
        "train_f1": "Train F1",
        "val_f1": "Val F1",
        "comment": "Comment",
    })

    styled = (
        df.style
        .format({
            "Train AUROC": "{:.4f}",
            "Val AUROC": "{:.4f}",
            "Train F1": "{:.4f}",
            "Val F1": "{:.4f}",
        })
        .highlight_max(subset=["Val AUROC", "Val F1"], color="lightgreen")
        .highlight_min(subset=["Val AUROC", "Val F1"], color="lightsalmon")
        .set_properties(**{"text-align": "left"})
        .set_table_styles([
            {"selector": "th", "props": [("text-align", "center")]},
        ])
    )
    return styled


def plot_feature_importance(
    model,
    feature_names: list[str] | np.ndarray,
    top_n: int = 20,
    title: str = "Feature Importance",
) -> None:
    """
    Horizontal bar chart of top-N feature importances, 
    it supports tree-based models (.feature_importances_) and linear models (.coef_).
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        raise ValueError("Model has neither .feature_importances_ nor .coef_")
    indices = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))
    ax.barh(range(len(indices)), importances[indices], color="steelblue", alpha=0.8)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel("Importance")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.show()


def plot_hyperparam_search(
    param_values: list,
    scores: list[float],
    xlabel: str = "Parameter",
    ylabel: str = "CV AUROC",
    title: str = "Hyperparameter Search",
) -> None:
    """
    line plot of a single hyperparameter vs cross-validated score
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(param_values), scores, marker="o", markersize=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def find_optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    plot: bool = False,
    title: str = "",
) -> dict:
    """
    Find the classification threshold that maximizes F1 via the precision-recall curve
    """
    prec, rec, thresholds = precision_recall_curve(y_true, y_proba)
    f1_vals = 2 * (prec * rec) / (prec + rec + 1e-8)
    best_idx = np.argmax(f1_vals)
    optimal_thresh = thresholds[best_idx]
    default_f1 = f1_score(y_true, (y_proba >= 0.5).astype(int))

    if plot:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(thresholds, prec[:-1], label="Precision", color="steelblue")
        ax.plot(thresholds, rec[:-1], label="Recall", color="darkorange")
        ax.plot(thresholds, f1_vals[:-1], label="F1", color="green", linewidth=2)
        ax.axvline(x=optimal_thresh, color="red", linestyle="--", alpha=0.7,
                   label=f"Optimal = {optimal_thresh:.3f}")
        ax.axvline(x=0.5, color="gray", linestyle=":", alpha=0.5, label="Default (0.5)")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_title(f"Precision / Recall / F1 vs. Threshold{' — ' + title if title else ''}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    result = {
        "threshold": optimal_thresh,
        "precision": prec[best_idx],
        "recall": rec[best_idx],
        "f1": f1_vals[best_idx],
        "default_f1": default_f1,
        "thresholds": thresholds,
        "precisions": prec,
        "recalls": rec,
        "f1_values": f1_vals,
    }

    print(f"""Optimal threshold: {optimal_thresh:.3f}
  Precision: {prec[best_idx]:.3f}
  Recall:    {rec[best_idx]:.3f}
  F1:        {f1_vals[best_idx]:.3f}
Default (0.5) F1: {default_f1:.3f}
F1 improvement: +{f1_vals[best_idx] - default_f1:.3f}""")

    return result


def build_error_df(
    X: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> pd.DataFrame:
    """
    Build a DataFrame for error analysis.
    Adds columns: y_true, y_pred, y_proba, pred_type (TP/TN/FP/FN).
    """
    df = X.copy()
    df["y_true"] = np.asarray(y_true)
    df["y_pred"] = y_pred
    df["y_proba"] = y_proba

    conditions = [
        (df["y_true"] == 1) & (df["y_pred"] == 1),
        (df["y_true"] == 0) & (df["y_pred"] == 1),
        (df["y_true"] == 1) & (df["y_pred"] == 0),
    ]
    df["pred_type"] = np.select(conditions, ["TP", "FP", "FN"], default="TN")
    return df


def compare_categories(
    error_df: pd.DataFrame,
    columns: list[str],
    group_a: str = "FN",
    group_b: str = "TP",
) -> pd.io.formats.style.Styler:
    """
    Compare categorical feature distributions between two prediction-type groups.
    """
    a_df = error_df[error_df["pred_type"] == group_a]
    b_df = error_df[error_df["pred_type"] == group_b]

    frames = []
    for col in columns:
        if col not in error_df.columns:
            continue
        compare = pd.DataFrame({
            f"{group_a} (%)": a_df[col].value_counts(normalize=True).mul(100).round(1),
            f"{group_b} (%)": b_df[col].value_counts(normalize=True).mul(100).round(1),
        }).fillna(0)
        compare["diff"] = (compare[f"{group_a} (%)"] - compare[f"{group_b} (%)"]).round(1)
        compare = compare.sort_values(f"{group_a} (%)", ascending=False).head(10)
        compare.index = pd.MultiIndex.from_tuples(
            [(col, v) for v in compare.index], names=["feature", "value"]
        )
        frames.append(compare)

    result = pd.concat(frames)
    styled = (
        result.style
        .format("{:.1f}")
        .bar(subset=["diff"], color=["lightsalmon", "lightgreen"], align="zero")
        .set_properties(**{"text-align": "right"})
    )
    return styled


def plot_error_probability_distributions(
    fn_df: pd.DataFrame,
    fp_df: pd.DataFrame,
    optimal_thresh: float,
) -> None:
    """
    Side-by-side histograms of predicted probabilities for false negatives and false positives.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # False Negatives
    axes[0].hist(fn_df["y_proba"], bins=30, color="salmon", alpha=0.7, edgecolor="black")
    axes[0].set_title("False Negatives - Predicted Probability")
    axes[0].set_xlabel("P(subscribe)")
    axes[0].set_ylabel("Count")
    axes[0].axvline(x=0.5, color="navy", linestyle="--", label="default (0.5)")
    axes[0].axvline(x=optimal_thresh, color="red", linestyle="--", alpha=0.7,
                    label=f"optimized ({optimal_thresh:.3f})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # False Positives
    axes[1].hist(fp_df["y_proba"], bins=30, color="steelblue", alpha=0.7, edgecolor="black")
    axes[1].set_title("False Positives - Predicted Probability")
    axes[1].set_xlabel("P(subscribe)")
    axes[1].set_ylabel("Count")
    axes[1].axvline(x=0.5, color="navy", linestyle="--", label="default (0.5)")
    axes[1].axvline(x=optimal_thresh, color="red", linestyle="--", alpha=0.7,
                    label=f"optimized ({optimal_thresh:.3f})")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
