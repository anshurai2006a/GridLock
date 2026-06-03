import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
import lightgbm as lgb
import joblib

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "train.csv"
TEST_PATH = ROOT / "test.csv"
SUBMISSION_PATH = ROOT / "submission.csv"
SAMPLE_SUBMISSION_PATH = ROOT / "sample_submission.csv"

BASE32_MAP = {c: i for i, c in enumerate("0123456789bcdefghjkmnpqrstuvwxyz")}


def decode_geohash(hash_str):
    lat_interval = [-90.0, 90.0]
    lon_interval = [-180.0, 180.0]
    is_even = True

    for char in hash_str:
        bits = bin(BASE32_MAP[char])[2:].rjust(5, "0")
        for bit in bits:
            if is_even:
                mid = (lon_interval[0] + lon_interval[1]) / 2
                if bit == "1":
                    lon_interval[0] = mid
                else:
                    lon_interval[1] = mid
            else:
                mid = (lat_interval[0] + lat_interval[1]) / 2
                if bit == "1":
                    lat_interval[0] = mid
                else:
                    lat_interval[1] = mid
            is_even = not is_even

    lat = (lat_interval[0] + lat_interval[1]) / 2
    lon = (lon_interval[0] + lon_interval[1]) / 2
    return lat, lon


def parse_timestamp(value):
    try:
        hour_str, minute_str = value.split(":")
        return int(hour_str), int(minute_str)
    except Exception:
        return 0, 0


def add_time_features(df):
    df["hour"], df["minute"] = zip(*df["timestamp"].map(parse_timestamp))
    df["minute_of_day"] = df["hour"] * 60 + df["minute"]
    df["time_sin"] = np.sin(2 * np.pi * df["minute_of_day"] / 1440)
    df["time_cos"] = np.cos(2 * np.pi * df["minute_of_day"] / 1440)
    df["is_peak"] = ((df["hour"] >= 7) & (df["hour"] <= 10)) | ((df["hour"] >= 17) & (df["hour"] <= 19))
    df["is_peak"] = df["is_peak"].astype(int)
    return df


def add_geohash_features(df):
    df["geohash_prefix2"] = df["geohash"].str[:2]
    df["geohash_prefix3"] = df["geohash"].str[:3]
    coords = df["geohash"].map(decode_geohash)
    df[["geohash_lat", "geohash_lon"]] = pd.DataFrame(coords.tolist(), index=df.index)
    return df


def add_interaction_features(df):
    df["geohash_lat_plus_lon"] = df["geohash_lat"] + df["geohash_lon"]
    df["geohash_lat_minus_lon"] = df["geohash_lat"] - df["geohash_lon"]
    df["geohash_lat_lon_prod"] = df["geohash_lat"] * df["geohash_lon"]
    return df


def fill_missing_values(train, test):
    for col in ["RoadType", "Weather"]:
        train[col] = train[col].fillna("Unknown")
        test[col] = test[col].fillna("Unknown")

    train["Temperature"] = train["Temperature"].fillna(train.groupby("geohash")["Temperature"].transform("median"))
    test["Temperature"] = test["Temperature"].fillna(train.groupby("geohash")["Temperature"].transform("median"))
    global_temp = train["Temperature"].median()
    train["Temperature"] = train["Temperature"].fillna(global_temp)
    test["Temperature"] = test["Temperature"].fillna(global_temp)

    return train, test


def add_count_features(train, test):
    for col in ["geohash", "geohash_prefix2", "geohash_prefix3", "RoadType", "Weather", "geohash_hour"]:
        counts = train[col].value_counts()
        train[f"{col}_count"] = train[col].map(counts).fillna(0).astype(int)
        test[f"{col}_count"] = test[col].map(counts).fillna(0).astype(int)

    train["geohash_day_count"] = train.groupby(["geohash", "day"])["Index"].transform("count")
    day_counts = train.groupby(["geohash", "day"])["Index"].count()
    test["geohash_day_count"] = test.set_index(["geohash", "day"]).index.map(day_counts).fillna(0).astype(int)

    train["geohash_weather_count"] = train.groupby(["geohash", "Weather"])["Index"].transform("count")
    weather_counts = train.groupby(["geohash", "Weather"])["Index"].count()
    test["geohash_weather_count"] = test.set_index(["geohash", "Weather"]).index.map(weather_counts).fillna(0).astype(int)
    return train, test


def add_target_encoding(train, test, col, target="demand"):
    train[f"{col}_te"] = np.nan
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for train_idx, valid_idx in kf.split(train):
        fold_train = train.iloc[train_idx]
        fold_valid = train.iloc[valid_idx]
        mapping = fold_train.groupby(col)[target].mean()
        train.loc[valid_idx, f"{col}_te"] = fold_valid[col].map(mapping)

    train[f"{col}_te"] = train[f"{col}_te"].fillna(train[target].mean())
    full_mapping = train.groupby(col)[target].mean()
    test[f"{col}_te"] = test[col].map(full_mapping).fillna(train[target].mean())
    return train, test


def build_features(train, test):
    train = train.copy()
    test = test.copy()
    train["data_flag"] = "train"
    test["data_flag"] = "test"

    combined = pd.concat([train, test], ignore_index=True, sort=False)
    combined = add_geohash_features(combined)
    combined = add_time_features(combined)
    combined["geohash_hour"] = combined["geohash"] + "_" + combined["hour"].astype(str)
    combined = add_interaction_features(combined)

    train = combined[combined["data_flag"] == "train"].copy()
    test = combined[combined["data_flag"] == "test"].copy()

    train, test = fill_missing_values(train, test)
    train, test = add_count_features(train, test)

    for col in ["geohash", "geohash_prefix2", "geohash_hour", "RoadType", "Weather"]:
        train, test = add_target_encoding(train, test, col)

    train["day"] = train["day"].astype(str)
    test["day"] = test["day"].astype(str)

    categorical_cols = [
        "geohash",
        "geohash_prefix2",
        "geohash_prefix3",
        "geohash_hour",
        "RoadType",
        "Weather",
        "LargeVehicles",
        "Landmarks",
        "day",
    ]

    feature_cols = [
        "geohash_lat",
        "geohash_lon",
        "geohash_lat_plus_lon",
        "geohash_lat_minus_lon",
        "geohash_lat_lon_prod",
        "hour",
        "minute",
        "minute_of_day",
        "time_sin",
        "time_cos",
        "is_peak",
        "Temperature",
        "geohash_prefix2_count",
        "geohash_prefix3_count",
        "geohash_count",
        "geohash_day_count",
        "geohash_hour_count",
        "geohash_weather_count",
        "geohash_te",
        "geohash_prefix2_te",
        "geohash_hour_te",
        "RoadType_count",
        "Weather_count",
        "RoadType_te",
        "Weather_te",
        "LargeVehicles",
        "Landmarks",
        "geohash_prefix2",
        "geohash_prefix3",
        "geohash_hour",
        "day",
    ]

    for col in categorical_cols:
        if col in train.columns:
            train[col] = train[col].astype("category")
            test[col] = test[col].astype("category")

    return train, test, feature_cols, categorical_cols


def prepare_stack_data(train, test, categorical_cols):
    train_stack = train.copy()
    test_stack = test.copy()
    for col in categorical_cols:
        if col in train_stack.columns:
            train_stack[col] = train_stack[col].cat.codes
            test_stack[col] = test_stack[col].cat.codes
    return train_stack, test_stack


def train_lgbm_oof(train, test, feature_cols, categorical_cols):
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_predictions = np.zeros(len(train))
    test_predictions = np.zeros(len(test))
    models = []

    for fold, (train_idx, valid_idx) in enumerate(folds.split(train), start=1):
        train_fold = train.iloc[train_idx]
        valid_fold = train.iloc[valid_idx]

        model = lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            learning_rate=0.03,
            num_leaves=128,
            max_depth=10,
            min_child_samples=30,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=5,
            lambda_l1=0.5,
            lambda_l2=1.0,
            n_estimators=2000,
            verbose=-1,
            random_state=42,
        )

        model.fit(
            train_fold[feature_cols],
            train_fold["demand"],
            eval_set=[(valid_fold[feature_cols], valid_fold["demand"])],
            eval_metric="rmse",
            categorical_feature=[c for c in categorical_cols if c in feature_cols],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100),
                lgb.log_evaluation(period=100),
            ],
        )

        models.append(model)
        oof_predictions[valid_idx] = model.predict(valid_fold[feature_cols], num_iteration=model.best_iteration_)
        test_predictions += model.predict(test[feature_cols], num_iteration=model.best_iteration_) / folds.n_splits

    return oof_predictions, test_predictions, models


def train_hgb_oof(train, test, feature_cols, categorical_cols):
    stack_train, stack_test = prepare_stack_data(train, test, categorical_cols)
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_predictions = np.zeros(len(train))
    test_predictions = np.zeros(len(test))
    models = []

    for fold, (train_idx, valid_idx) in enumerate(folds.split(stack_train), start=1):
        train_fold = stack_train.iloc[train_idx]
        valid_fold = stack_train.iloc[valid_idx]

        model = HistGradientBoostingRegressor(
            max_iter=600,
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            random_state=42,
        )

        model.fit(
            train_fold[feature_cols],
            train_fold["demand"],
        )

        models.append(model)
        oof_predictions[valid_idx] = model.predict(valid_fold[feature_cols])
        test_predictions += model.predict(stack_test[feature_cols]) / folds.n_splits

    return oof_predictions, test_predictions, models


def train_ensemble(train, test, feature_cols, categorical_cols):
    lgb_oof, lgb_test, lgb_models = train_lgbm_oof(train, test, feature_cols, categorical_cols)
    hgb_oof, hgb_test, hgb_models = train_hgb_oof(train, test, feature_cols, categorical_cols)

    stack_oof = np.vstack([lgb_oof, hgb_oof]).T
    stack_test = np.vstack([lgb_test, hgb_test]).T

    meta = Ridge(alpha=1.0)
    meta.fit(stack_oof, train["demand"])
    final_oof = meta.predict(stack_oof)
    final_test = meta.predict(stack_test)

    models = {
        "lgbm": lgb_models,
        "hgb": hgb_models,
        "meta": meta,
    }
    return final_oof, final_test, models


def save_submission(test, predictions):
    submission = pd.DataFrame({"Index": test["Index"].astype(int), "demand": predictions})
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Saved submission to {SUBMISSION_PATH}")


def main():
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError("train.csv and test.csv must be present in the project root.")

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    train, test, feature_cols, categorical_cols = build_features(train, test)
    print("Feature columns:", feature_cols)

    oof_preds, test_preds, models = train_ensemble(train, test, feature_cols, categorical_cols)

    r2 = r2_score(train["demand"], oof_preds)
    rmse = math.sqrt(mean_squared_error(train["demand"], oof_preds))
    print(f"CV R2: {r2:.5f}")
    print(f"CV RMSE: {rmse:.5f}")

    save_submission(test, test_preds)
    joblib.dump(models, ROOT / "gridlock_ensemble_models.pkl")
    print("Trained models saved to gridlock_ensemble_models.pkl")


if __name__ == "__main__":
    main()
