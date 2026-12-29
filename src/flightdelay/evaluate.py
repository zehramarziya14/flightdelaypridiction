"""Score the held-out test months and write metrics, tables and figures."""

import json

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .config import FIGURES, MODELS, PROCESSED, REPORTS, SEED
from .features import CATEGORICAL, FEATURES
from .train import MODEL_COLUMNS, split
from .weather import add_weather

NAMES = {
    "baseline": "Historical-rate baseline",
    "logistic": "Logistic regression",
    "lightgbm": "LightGBM",
}
COLORS = {"baseline": "#00b894", "logistic": "#f47230", "lightgbm": "#257de0"}


def threshold_metrics(label: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(label, score >= threshold).ravel())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "accuracy": (tp + tn) / len(label),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def all_metrics(label: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    return {
        "roc_auc": float(roc_auc_score(label, score)),
        "pr_auc": float(average_precision_score(label, score)),
        "brier": float(brier_score_loss(label, score)),
        "mean_predicted": float(score.mean()),
        **threshold_metrics(label, score, threshold),
    }


def decile_table(label: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """Flights sorted into ten equal groups from lowest to highest predicted risk."""
    order = pd.Series(score).rank(method="first")
    group = pd.qcut(order, 10, labels=range(1, 11))
    frame = pd.DataFrame({"decile": group, "predicted": score, "actual": label})
    table = frame.groupby("decile", observed=True).agg(
        flights=("actual", "size"),
        mean_predicted=("predicted", "mean"),
        actual_delay_rate=("actual", "mean"),
    )
    return table.reset_index()


def thin_curve(x: np.ndarray, y: np.ndarray, points: int = 101) -> list[list[float]]:
    grid = np.linspace(0, 1, points)
    return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(grid, np.interp(grid, x, y))]


def draw_figures(label, scores, deciles, importance) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c2c2c2",
            "axes.grid": True,
            "grid.color": "#e7e7e7",
            "axes.axisbelow": True,
            "figure.dpi": 150,
        }
    )

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2))
    for key, score in scores.items():
        fpr, tpr, _ = roc_curve(label, score)
        left.plot(
            fpr,
            tpr,
            color=COLORS[key],
            lw=2,
            label=f"{NAMES[key]} ({roc_auc_score(label, score):.3f})",
        )
        precision, recall, _ = precision_recall_curve(label, score)
        right.plot(
            recall,
            precision,
            color=COLORS[key],
            lw=2,
            label=f"{NAMES[key]} ({average_precision_score(label, score):.3f})",
        )
    left.plot([0, 1], [0, 1], color="#666666", lw=1.5, ls="--")
    left.set(title="ROC curve (area)", xlabel="False positive rate", ylabel="True positive rate")
    right.axhline(label.mean(), color="#666666", lw=1.5, ls="--")
    right.set(title="Precision-recall curve (area)", xlabel="Recall", ylabel="Precision")
    right.set_ylim(0, 1)
    for axis in (left, right):
        axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(FIGURES / "roc_pr_curves.png")

    figure, axis = plt.subplots(figsize=(6, 4.2))
    axis.bar(
        deciles["decile"].astype(int),
        deciles["actual_delay_rate"],
        width=0.6,
        color="#257de0",
        label="Actual delay rate",
    )
    axis.plot(
        deciles["decile"].astype(int),
        deciles["mean_predicted"],
        "o",
        color="#f47230",
        ms=8,
        mec="white",
        mew=1.5,
        label="Mean predicted risk",
    )
    axis.set(
        title="LightGBM: predicted and actual delay rate by risk group",
        xlabel="Risk group (1 = lowest predicted, 10 = highest)",
        xticks=range(1, 11),
    )
    axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(FIGURES / "risk_deciles.png")

    top = importance.head(15).iloc[::-1]
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.barh(top["feature"], top["mean_abs_shap"], color="#257de0", height=0.6)
    axis.set(title="LightGBM: 15 most influential features", xlabel="Mean |SHAP value| (log-odds)")
    axis.grid(axis="y", visible=False)
    figure.tight_layout()
    figure.savefig(FIGURES / "feature_importance.png")
    plt.close("all")


def main() -> None:
    _, _, test = split(pd.read_parquet(PROCESSED / "features.parquet", columns=MODEL_COLUMNS))
    label = test["delayed"].to_numpy()
    thresholds = json.loads((REPORTS / "training_log.json").read_text())["thresholds"]
    model = lgb.Booster(model_file=MODELS / "lightgbm.txt")
    scores = {
        "baseline": joblib.load(MODELS / "baseline.joblib").predict(test),
        "logistic": joblib.load(MODELS / "logistic.joblib").predict_proba(test)[:, 1],
        "lightgbm": model.predict(test[FEATURES]),
    }
    metrics = {
        "test_rows": len(test),
        "test_first_date": str(test["date"].min().date()),
        "test_last_date": str(test["date"].max().date()),
        "test_delay_rate": float(label.mean()),
        "models": {k: all_metrics(label, s, thresholds[k]) for k, s in scores.items()},
    }
    best = scores["lightgbm"]
    metrics["lightgbm_by_month"] = {
        str(month): {
            "flights": int(mask.sum()),
            "delay_rate": float(label[mask].mean()),
            "roc_auc": float(roc_auc_score(label[mask], best[mask])),
        }
        for month in sorted(test["month"].unique())
        if (mask := (test["month"] == month).to_numpy()).any()
    }

    weather = pd.read_parquet(PROCESSED / "weather.parquet")
    test_w, names = add_weather(test, weather)
    for column in CATEGORICAL:
        test_w[column] = test_w[column].astype(test[column].dtype)
    without = lgb.Booster(model_file=MODELS / "weather_without.txt").predict(test_w[FEATURES])
    with_ = lgb.Booster(model_file=MODELS / "weather_with.txt").predict(test_w[FEATURES + names])
    label_w = test_w["delayed"]
    metrics["weather_experiment"] = {
        "test_rows": len(test_w),
        "without_weather_roc_auc": float(roc_auc_score(label_w, without)),
        "with_weather_roc_auc": float(roc_auc_score(label_w, with_)),
        "without_weather_pr_auc": float(average_precision_score(label_w, without)),
        "with_weather_pr_auc": float(average_precision_score(label_w, with_)),
    }

    deciles = decile_table(label, best)
    deciles.to_csv(REPORTS / "risk_deciles.csv", index=False)
    shap = model.predict(
        test[FEATURES].sample(min(50_000, len(test)), random_state=SEED), pred_contrib=True
    )
    importance = pd.DataFrame(
        {"feature": FEATURES, "mean_abs_shap": np.abs(shap[:, :-1]).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(REPORTS / "feature_importance.csv", index=False)

    curves = {"roc": {}, "pr": {}}
    for key, score in scores.items():
        fpr, tpr, _ = roc_curve(label, score)
        precision, recall, _ = precision_recall_curve(label, score)
        curves["roc"][key] = thin_curve(fpr, tpr)
        curves["pr"][key] = thin_curve(recall[::-1], precision[::-1])
    grid = np.arange(0.05, 0.61, 0.01)
    curves["thresholds"] = [threshold_metrics(label, best, float(t)) for t in grid]
    (REPORTS / "curves.json").write_text(json.dumps(curves))
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    draw_figures(label, scores, deciles, importance)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
