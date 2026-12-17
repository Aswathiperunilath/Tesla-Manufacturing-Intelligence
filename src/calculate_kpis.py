from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------
# 1. Project paths and configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = pd.Timestamp("2025-01-01")
END_DATE = pd.Timestamp("2026-06-30")

# Synthetic factory operates 20 planned hours per calendar day.
PLANNED_HOURS_PER_DAY = 20


# ---------------------------------------------------------
# 2. Load datasets
# ---------------------------------------------------------

assets = pd.read_csv(RAW_DIR / "asset_master.csv")

downtime = pd.read_csv(
    RAW_DIR / "downtime_events.csv",
    parse_dates=["event_timestamp"]
)

pm = pd.read_csv(
    RAW_DIR / "pm_work_orders.csv",
    parse_dates=["planned_date"]
)

production = pd.read_csv(
    RAW_DIR / "production_daily.csv",
    parse_dates=["production_date"]
)


# ---------------------------------------------------------
# 3. Data quality checks
# ---------------------------------------------------------

print("\nDATA QUALITY VALIDATION")
print("=" * 50)

checks = []

def record_check(name, passed, details=""):
    checks.append({
        "check": name,
        "passed": bool(passed),
        "details": str(details)
    })

# Check required datasets are not empty.
record_check(
    "Asset master is not empty",
    not assets.empty,
    f"{len(assets)} records"
)

record_check(
    "Downtime dataset is not empty",
    not downtime.empty,
    f"{len(downtime)} records"
)

record_check(
    "PM dataset is not empty",
    not pm.empty,
    f"{len(pm)} records"
)

record_check(
    "Production dataset is not empty",
    not production.empty,
    f"{len(production)} records"
)

# Check duplicate identifiers.
record_check(
    "Unique equipment IDs",
    assets["equipment_id"].is_unique,
    f"{assets['equipment_id'].nunique()} unique IDs"
)

record_check(
    "Unique downtime event IDs",
    downtime["event_id"].is_unique,
    f"{downtime['event_id'].nunique()} unique IDs"
)

record_check(
    "Unique PM work order IDs",
    pm["work_order_id"].is_unique,
    f"{pm['work_order_id'].nunique()} unique IDs"
)

# Check missing values in important fields.
critical_columns = [
    "equipment_id",
    "event_timestamp",
    "failure_mode",
    "repair_hours",
    "downtime_hours",
]

missing_count = int(
    downtime[critical_columns].isnull().sum().sum()
)

record_check(
    "No missing critical downtime fields",
    missing_count == 0,
    f"{missing_count} missing values"
)

# Check equipment references.
known_assets = set(assets["equipment_id"])

unknown_downtime_assets = (
    set(downtime["equipment_id"]) - known_assets
)

unknown_pm_assets = set(pm["equipment_id"]) - known_assets

record_check(
    "Downtime equipment references are valid",
    len(unknown_downtime_assets) == 0,
    f"{len(unknown_downtime_assets)} unknown equipment IDs"
)

record_check(
    "PM equipment references are valid",
    len(unknown_pm_assets) == 0,
    f"{len(unknown_pm_assets)} unknown equipment IDs"
)

# Check duration values.
invalid_durations = (
    (downtime["repair_hours"] < 0)
    | (downtime["downtime_hours"] < 0)
    | (downtime["waiting_hours"] < 0)
)

record_check(
    "Downtime durations are non-negative",
    not invalid_durations.any(),
    f"{invalid_durations.sum()} invalid records"
)

# Check event date range.
invalid_dates = (
    (downtime["event_timestamp"] < START_DATE)
    | (downtime["event_timestamp"] >= END_DATE + pd.Timedelta(days=1))
)

record_check(
    "Downtime events are within the study period",
    not invalid_dates.any(),
    f"{invalid_dates.sum()} out-of-range events"
)

quality_report = pd.DataFrame(checks)
quality_report.to_csv(
    PROCESSED_DIR / "data_quality_report.csv",
    index=False
)

print(quality_report.to_string(index=False))

if not quality_report["passed"].all():
    raise ValueError(
        "Data quality checks failed. Review data_quality_report.csv."
    )

print("\nAll data quality checks passed.")


# ---------------------------------------------------------
# 4. Equipment reliability KPIs
# ---------------------------------------------------------

study_days = (END_DATE - START_DATE).days + 1

planned_hours = (
    study_days * PLANNED_HOURS_PER_DAY
)

# Aggregate downtime by equipment.
event_summary = (
    downtime.groupby("equipment_id")
    .agg(
        failure_count=("event_id", "count"),
        total_downtime_hours=("downtime_hours", "sum"),
        total_repair_hours=("repair_hours", "sum"),
        total_waiting_hours=("waiting_hours", "sum"),
        total_labour_cost_eur=("labour_cost_eur", "sum"),
        total_parts_cost_eur=("parts_cost_eur", "sum"),
        total_maintenance_cost_eur=(
            "total_maintenance_cost_eur", "sum"
        ),
        estimated_production_loss_eur=(
            "estimated_production_loss_eur", "sum"
        ),
    )
    .reset_index()
)

equipment_kpis = assets.merge(
    event_summary,
    on="equipment_id",
    how="left"
)

numeric_columns = [
    "failure_count",
    "total_downtime_hours",
    "total_repair_hours",
    "total_waiting_hours",
    "total_labour_cost_eur",
    "total_parts_cost_eur",
    "total_maintenance_cost_eur",
    "estimated_production_loss_eur",
]

equipment_kpis[numeric_columns] = (
    equipment_kpis[numeric_columns].fillna(0)
)

equipment_kpis["planned_operating_hours"] = planned_hours

equipment_kpis["operating_hours"] = (
    equipment_kpis["planned_operating_hours"]
    - equipment_kpis["total_downtime_hours"]
).clip(lower=0)

# Availability = (planned time - downtime) / planned time.
equipment_kpis["availability_pct"] = (
    equipment_kpis["operating_hours"]
    / equipment_kpis["planned_operating_hours"]
    * 100
)

# MTBF = operating hours / number of failures.
equipment_kpis["mtbf_hours"] = np.where(
    equipment_kpis["failure_count"] > 0,
    equipment_kpis["operating_hours"]
    / equipment_kpis["failure_count"],
    np.nan
)

# MTTR = total active repair time / number of failures.
equipment_kpis["mttr_hours"] = np.where(
    equipment_kpis["failure_count"] > 0,
    equipment_kpis["total_repair_hours"]
    / equipment_kpis["failure_count"],
    np.nan
)

equipment_kpis["downtime_pct"] = (
    equipment_kpis["total_downtime_hours"]
    / equipment_kpis["planned_operating_hours"]
    * 100
)

equipment_kpis["cost_per_failure_eur"] = np.where(
    equipment_kpis["failure_count"] > 0,
    equipment_kpis["total_maintenance_cost_eur"]
    / equipment_kpis["failure_count"],
    0
)

equipment_kpis = equipment_kpis.round(2)

equipment_kpis.to_csv(
    PROCESSED_DIR / "equipment_kpis.csv",
    index=False
)


# ---------------------------------------------------------
# 5. Failure mode analysis
# ---------------------------------------------------------

failure_summary = (
    downtime.groupby("failure_mode")
    .agg(
        failure_count=("event_id", "count"),
        downtime_hours=("downtime_hours", "sum"),
        repair_hours=("repair_hours", "sum"),
        maintenance_cost_eur=(
            "total_maintenance_cost_eur", "sum"
        ),
        production_loss_eur=(
            "estimated_production_loss_eur", "sum"
        ),
    )
    .reset_index()
    .sort_values("downtime_hours", ascending=False)
)

failure_summary["downtime_share_pct"] = (
    failure_summary["downtime_hours"]
    / failure_summary["downtime_hours"].sum()
    * 100
)

failure_summary["cumulative_downtime_share_pct"] = (
    failure_summary["downtime_share_pct"].cumsum()
)

failure_summary = failure_summary.round(2)

failure_summary.to_csv(
    PROCESSED_DIR / "failure_mode_summary.csv",
    index=False
)


# ---------------------------------------------------------
# 6. Production area performance
# ---------------------------------------------------------

area_summary = (
    production.groupby("production_area")
    .agg(
        total_target_units=("target_units", "sum"),
        total_actual_units=("actual_units", "sum"),
        total_lost_units=("estimated_lost_units", "sum"),
        total_downtime_hours=("downtime_hours", "sum"),
        planned_production_hours=(
            "planned_production_hours", "sum"
        ),
    )
    .reset_index()
)

area_summary["target_achievement_pct"] = (
    area_summary["total_actual_units"]
    / area_summary["total_target_units"]
    * 100
)

area_summary["production_availability_pct"] = (
    1 - (
        area_summary["total_downtime_hours"]
        / area_summary["planned_production_hours"]
    )
) * 100

area_summary = area_summary.round(2)

area_summary.to_csv(
    PROCESSED_DIR / "production_area_summary.csv",
    index=False
)


# ---------------------------------------------------------
# 7. PM effectiveness overview
# ---------------------------------------------------------

pm_summary = (
    pm.groupby("equipment_id")
    .agg(
        pm_work_orders=("work_order_id", "count"),
        pm_planned_hours=("planned_hours", "sum"),
        pm_actual_hours=("actual_hours", "sum"),
        pm_maintenance_cost_eur=(
            "maintenance_cost_eur", "sum"
        ),
        follow_up_count=("follow_up_required", "sum"),
    )
    .reset_index()
)

pm_summary = assets[["equipment_id", "production_area"]].merge(
    pm_summary,
    on="equipment_id",
    how="left"
)

pm_summary = pm_summary.fillna(0).round(2)

pm_summary.to_csv(
    PROCESSED_DIR / "pm_summary.csv",
    index=False
)


# ---------------------------------------------------------
# 8. Print key results
# ---------------------------------------------------------

print("\nEQUIPMENT RELIABILITY KPIs")
print("=" * 70)

display_columns = [
    "equipment_id",
    "production_area",
    "failure_count",
    "availability_pct",
    "mtbf_hours",
    "mttr_hours",
    "total_downtime_hours",
]

print(
    equipment_kpis[display_columns]
    .sort_values("availability_pct")
    .to_string(index=False)
)

print("\nFAILURE MODE PARETO")
print("=" * 70)
print(failure_summary.to_string(index=False))

print("\nPRODUCTION AREA PERFORMANCE")
print("=" * 70)
print(area_summary.to_string(index=False))

print("\nPM SUMMARY")
print("=" * 70)
print(pm_summary.to_string(index=False))

print("\nKPI CALCULATION COMPLETE")
print(f"Processed files saved to: {PROCESSED_DIR}")