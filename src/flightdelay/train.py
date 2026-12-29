"""Fit the baseline, logistic regression and LightGBM. Only train and validation are used."""

import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import MODELS, PROCESSED, REPORTS, SEED, TRAIN_END, VALID_END, WARMUP_END
from .features import CATEGORICAL, FEATURES, NUMERIC
from .weather import add_weather

BASE_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.08,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "max_cat_to_onehot": 8,
    "cat_smooth": 50,
    "seed": SEED,
    "verbosity": -1,
}
GRID = [
    {"num_leaves": 63, "min_data_in_leaf": 500},
    {"num_leaves": 127, "min_data_in_leaf": 1000},
    {"num_leaves": 255, "min_data_in_leaf": 2000},
    {"num_leaves": 63, "min_data_in_leaf": 2000, "lambda_l2": 20},
]
TUNING_ROWS = 2_500_000
LOGISTIC_ROWS = 1_000_000
MODEL_COLUMNS = [*FEATURES, "date", "dep_hour", "delayed"]


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological train / validation / test frames. Warm-up months are dropped."""
    train = df[(df["date"] > WARMUP_END) & (df["date"] <= TRAIN_END)]
    valid = df[(df["date"] > TRAIN_END) & (df["date"] <= VALID_END)]
    return train, valid, df[df["date"] > VALID_END]


class HistoricalRate:
    """Baseline: average delay rate for the airline, origin and departure hour in training."""

    keys = ["carrier", "origin", "dep_hour"]

    def fit(self, df: pd.DataFrame) -> "HistoricalRate":
        self.overall = df["delayed"].mean()
        stats = df.groupby(self.keys, observed=True)["delayed"].agg(["sum", "size"])
        self.rates = ((stats["sum"] + 50 * self.overall) / (stats["size"] + 50)).rename("rate")
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        rates = df[self.keys].merge(
            self.rates.reset_index(), on=self.keys, how="left", validate="many_to_one"
        )
        return rates["rate"].fillna(self.overall).to_numpy()


def make_logistic():
    columns = ColumnTransformer(
        [
            ("onehot", OneHotEncoder(handle_unknown="ignore"), ["carrier", "month", "dep_hour"]),
            ("scale", StandardScaler(), NUMERIC),
        ]
    )
    return make_pipeline(columns, LogisticRegression(max_iter=500, alpha=10))


def fit_lgbm(train, valid, features, params, rounds=3000):
    train_set = lgb.Dataset(train[features], train["delayed"], free_raw_data=True)
    valid_set = lgb.Dataset(valid[features], valid["delayed"], reference=train_set)
    return lgb.train(
        {**BASE_PARAMS, **params},
        train_set,
        num_boost_round=rounds,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )


def best_f1_threshold(label, score) -> float:
    precision, recall, thresholds = precision_recall_curve(label, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[f1[:-1].argmax()])


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    df = pd.read_parquet(PROCESSED / "features.parquet", columns=MODEL_COLUMNS)
    train, valid, _ = split(df)
    del df
    y_valid = valid["delayed"].to_numpy()
    log = {"train_rows": len(train), "valid_rows": len(valid), "validation_auc": {}}
    scores = {}

    baseline = HistoricalRate().fit(train)
    joblib.dump(baseline, MODELS / "baseline.joblib")
    scores["baseline"] = baseline.predict(valid)

    logistic = make_logistic()
    subset = train.sample(min(LOGISTIC_ROWS, len(train)), random_state=SEED)
    logistic.fit(subset, subset["delayed"])
    joblib.dump(logistic, MODELS / "logistic.joblib")
    scores["logistic"] = logistic.predict_proba(valid)[:, 1]
    print("  baseline and logistic regression fitted", flush=True)

    subset = train.sample(min(TUNING_ROWS, len(train)), random_state=SEED)
    log["tuning"] = []
    for params in GRID:
        model = fit_lgbm(subset, valid, FEATURES, params)
        auc = model.best_score["valid_0"]["auc"]
        log["tuning"].append({**params, "trees": model.best_iteration, "valid_auc": auc})
        print(f"  {params} -> {auc:.4f} ({model.best_iteration} trees)", flush=True)
    best = GRID[int(np.argmax([t["valid_auc"] for t in log["tuning"]]))]
    log["best_params"] = best

    model = fit_lgbm(train, valid, FEATURES, best)
    model.save_model(MODELS / "lightgbm.txt")
    log["trees"] = model.best_iteration
    scores["lightgbm"] = model.predict(valid[FEATURES])

    # Weather experiment: same flights, same settings, with and without observed weather.
    weather = pd.read_parquet(PROCESSED / "weather.parquet")
    train_w, names = add_weather(train, weather)
    valid_w, _ = add_weather(valid, weather)
    for column in CATEGORICAL:
        dtype = train[column].dtype
        train_w[column] = train_w[column].astype(dtype)
        valid_w[column] = valid_w[column].astype(dtype)
    del train
    fit_lgbm(train_w, valid_w, FEATURES, best).save_model(MODELS / "weather_without.txt")
    fit_lgbm(train_w, valid_w, FEATURES + names, best).save_model(MODELS / "weather_with.txt")

    log["validation_auc"] = {k: float(roc_auc_score(y_valid, v)) for k, v in scores.items()}
    log["thresholds"] = {k: best_f1_threshold(y_valid, v) for k, v in scores.items()}
    (REPORTS / "training_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
