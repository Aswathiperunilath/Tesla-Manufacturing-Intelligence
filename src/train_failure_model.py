
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

HORIZON_MONTHS = 3
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading project datasets...")

downtime = pd.read_csv(DATA_DIR / "downtime_events.csv")
maintenance = pd.read_csv(DATA_DIR / "pm_work_orders.csv")
equipment = pd.read_csv(DATA_DIR / "asset_master.csv")

downtime["event_timestamp"] = pd.to_datetime(
    downtime["event_timestamp"]
)
maintenance["planned_date"] = pd.to_datetime(
    maintenance["planned_date"]
)

downtime["month"] = (
    downtime["event_timestamp"].dt.to_period("M").dt.to_timestamp()
)

maintenance["month"] = (
    maintenance["planned_date"].dt.to_period("M").dt.to_timestamp()
)

print(f"Downtime events: {len(downtime)}")
print(f"Maintenance records: {len(maintenance)}")
print(f"Equipment records: {len(equipment)}")


# --------------------------------------------------
# 3. MONTHLY FAILURE AND MAINTENANCE AGGREGATION
# --------------------------------------------------

monthly_failures = (
    downtime.groupby(["equipment_id", "month"])
    .agg(
        failure_count=("event_id", "count"),
        downtime_hours=("downtime_hours", "sum"),
        repair_hours=("repair_hours", "sum"),
        maintenance_cost=("total_maintenance_cost_eur", "sum"),
    )
    .reset_index()
)

monthly_pm = (
    maintenance.groupby(["equipment_id", "month"])
    .agg(
        pm_count=("work_order_id", "count"),
        pm_hours=("actual_hours", "sum"),
    )
    .reset_index()
)


# --------------------------------------------------
# 4. CREATE COMPLETE EQUIPMENT-MONTH PANEL
# --------------------------------------------------

all_months = pd.date_range(
    start=min(downtime["month"].min(), maintenance["month"].min()),
    end=max(downtime["month"].max(), maintenance["month"].max()),
    freq="MS",
)

equipment_ids = equipment["equipment_id"].unique()

panel = pd.MultiIndex.from_product(
    [equipment_ids, all_months],
    names=["equipment_id", "month"],
).to_frame(index=False)

monthly = (
    panel
    .merge(monthly_failures, on=["equipment_id", "month"], how="left")
    .merge(monthly_pm, on=["equipment_id", "month"], how="left")
    .merge(
        equipment[["equipment_id", "baseline_reliability"]],
        on="equipment_id",
        how="left",
    )
)

numeric_columns = [
    "failure_count",
    "downtime_hours",
    "repair_hours",
    "maintenance_cost",
    "pm_count",
    "pm_hours",
]

monthly[numeric_columns] = monthly[numeric_columns].fillna(0)

monthly = monthly.sort_values(
    ["equipment_id", "month"]
).reset_index(drop=True)


# --------------------------------------------------
# 5. CREATE HISTORICAL FEATURES
#    Only information available before each month
# --------------------------------------------------

feature_columns = [
    "failures_last_3m",
    "downtime_last_3m",
    "repair_hours_last_3m",
    "pm_last_3m",
    "maintenance_cost_last_3m",
    "baseline_reliability",
    "month_number",
]

grouped = monthly.groupby("equipment_id", sort=False)

monthly["failures_last_3m"] = grouped["failure_count"].transform(
    lambda s: s.shift(1).rolling(3, min_periods=1).sum()
)

monthly["downtime_last_3m"] = grouped["downtime_hours"].transform(
    lambda s: s.shift(1).rolling(3, min_periods=1).sum()
)

monthly["repair_hours_last_3m"] = grouped["repair_hours"].transform(
    lambda s: s.shift(1).rolling(3, min_periods=1).sum()
)

monthly["pm_last_3m"] = grouped["pm_count"].transform(
    lambda s: s.shift(1).rolling(3, min_periods=1).sum()
)

monthly["maintenance_cost_last_3m"] = grouped[
    "maintenance_cost"
].transform(
    lambda s: s.shift(1).rolling(3, min_periods=1).sum()
)

monthly["month_number"] = monthly["month"].dt.month


# --------------------------------------------------
# 6. CREATE THREE-MONTH FUTURE FAILURE TARGET
# --------------------------------------------------

future_failure_1 = grouped["failure_count"].shift(-1)
future_failure_2 = grouped["failure_count"].shift(-2)
future_failure_3 = grouped["failure_count"].shift(-3)

future_failure_total = pd.concat(
    [
        future_failure_1,
        future_failure_2,
        future_failure_3,
    ],
    axis=1,
).sum(axis=1, min_count=HORIZON_MONTHS)

monthly["failure_next_3m"] = (
    future_failure_total.gt(0).astype("Int64")
)

monthly = monthly.dropna(
    subset=["failure_next_3m", "baseline_reliability"]
).copy()

monthly["failure_next_3m"] = (
    monthly["failure_next_3m"].astype(int)
)

monthly = monthly.sort_values("month").reset_index(drop=True)

print("\nTarget distribution:")
print(monthly["failure_next_3m"].value_counts().sort_index())


# --------------------------------------------------
# 7. CHRONOLOGICAL TRAIN / TEST SPLIT
#    Purge training observations whose 3-month
#    target window overlaps the test period.
# --------------------------------------------------

months = sorted(monthly["month"].unique())

if len(months) < 8:
    raise ValueError(
        "Not enough monthly observations for a reliable "
        "three-month chronological evaluation."
    )

candidate_splits = []

for fraction in [0.60, 0.50, 0.70, 0.40, 0.80]:
    index = int(len(months) * fraction)

    if index < 3 or index >= len(months):
        continue

    test_start = months[index]

    # Exclude the three months immediately before test_start.
    train_cutoff = test_start - pd.DateOffset(months=HORIZON_MONTHS)

    train_candidate = monthly[
        monthly["month"] < train_cutoff
    ]

    test_candidate = monthly[
        monthly["month"] >= test_start
    ]

    if (
        len(train_candidate) > 0
        and len(test_candidate) > 0
        and train_candidate["failure_next_3m"].nunique() == 2
        and test_candidate["failure_next_3m"].nunique() == 2
    ):
        candidate_splits.append(
            (train_candidate, test_candidate, test_start)
        )

if not candidate_splits:
    raise ValueError(
        "The available synthetic data cannot produce a "
        "chronological train/test split containing both target "
        "classes while preserving the three-month prediction horizon. "
        "The dataset needs more observations or a revised simulation."
    )

train, test, test_start = candidate_splits[0]

X_train = train[feature_columns]
y_train = train["failure_next_3m"]

X_test = test[feature_columns]
y_test = test["failure_next_3m"]

print("\nChronological split:")
print(f"Training observations: {len(train)}")
print(f"Testing observations: {len(test)}")
print(f"Test period starts: {pd.Timestamp(test_start).date()}")

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting target distribution:")
print(y_test.value_counts().sort_index())


# --------------------------------------------------
# 8. TRAIN MODEL
# --------------------------------------------------

print("\nTraining Random Forest model...")

model = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 9. MODEL EVALUATION
# --------------------------------------------------

print("\n" + "=" * 55)
print("MODEL EVALUATION")
print("=" * 55)

print("\nAccuracy:")
print(round(accuracy_score(y_test, predictions), 3))

print("\nClassification report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0,
    )
)

print("\nConfusion matrix:")
print(confusion_matrix(y_test, predictions))

print("\nROC-AUC:")
print(round(roc_auc_score(y_test, probabilities), 3))

print("\nAverage precision:")
print(round(average_precision_score(y_test, probabilities), 3))


# --------------------------------------------------
# 10. SAVE MODEL
# --------------------------------------------------

model_path = MODEL_DIR / "failure_prediction_model.joblib"

joblib.dump(
    {
        "model": model,
        "features": feature_columns,
        "target": "Failure occurrence within the next three months",
        "prediction_horizon_months": HORIZON_MONTHS,
        "training_period_end": str(train["month"].max().date()),
        "testing_period_start": str(pd.Timestamp(test_start).date()),
    },
    model_path,
)

print(f"\nModel saved to: {model_path}")


# --------------------------------------------------
# 11. SAVE TEST PREDICTIONS
# --------------------------------------------------

results = test[
    ["equipment_id", "month", "failure_next_3m"]
].copy()

results["predicted_failure_probability"] = probabilities
results["predicted_failure"] = predictions

results.to_csv(
    PROCESSED_DIR / "model_test_predictions.csv",
    index=False,
)

print(
    "Test predictions saved to: "
    "data/processed/model_test_predictions.csv"
)

print("\nModel training and evaluation completed.")