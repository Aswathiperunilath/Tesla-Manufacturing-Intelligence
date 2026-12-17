from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------
# 1. Load processed and raw data
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

equipment = pd.read_csv(PROCESSED / "equipment_kpis.csv")
failures = pd.read_csv(PROCESSED / "failure_mode_summary.csv")
downtime = pd.read_csv(
    RAW / "downtime_events.csv",
    parse_dates=["event_timestamp"]
)
production = pd.read_csv(
    RAW / "production_daily.csv",
    parse_dates=["production_date"]
)

# ---------------------------------------------------------
# 2. Calculate equipment risk scores
# ---------------------------------------------------------

# Normalise each metric to a 0-100 scale.
def normalise(series):
    minimum = series.min()
    maximum = series.max()

    if maximum == minimum:
        return pd.Series(0.0, index=series.index)

    return (series - minimum) / (maximum - minimum) * 100


equipment["availability_risk"] = (
    100 - equipment["availability_pct"]
).clip(lower=0)

equipment["downtime_risk"] = normalise(
    equipment["total_downtime_hours"]
)

equipment["failure_frequency_risk"] = normalise(
    equipment["failure_count"]
)

criticality_weights = {
    "Critical": 1.00,
    "High": 0.80,
    "Medium": 0.60,
    "Low": 0.40,
}

equipment["criticality_weight"] = (
    equipment["criticality"]
    .map(criticality_weights)
    .fillna(0.60)
)

# Weighted risk score:
# 40% availability risk
# 30% downtime burden
# 20% failure frequency
# 10% equipment criticality

equipment["base_risk_score"] = (
    equipment["availability_risk"] * 0.40
    + equipment["downtime_risk"] * 0.30
    + equipment["failure_frequency_risk"] * 0.20
    + equipment["criticality_weight"] * 100 * 0.10
)

equipment["risk_score"] = (
    equipment["base_risk_score"]
    * equipment["criticality_weight"]
).clip(0, 100).round(2)


def classify_risk(score):
    if score >= 65:
        return "High"
    elif score >= 40:
        return "Medium"
    return "Low"


equipment["risk_level"] = (
    equipment["risk_score"].apply(classify_risk)
)

equipment = equipment.sort_values(
    "risk_score",
    ascending=False
).reset_index(drop=True)

equipment.to_csv(
    PROCESSED / "equipment_risk_ranking.csv",
    index=False
)

# ---------------------------------------------------------
# 3. Identify the main failure investigation priorities
# ---------------------------------------------------------

failure_investigation = failures.copy()

failure_investigation["investigation_priority"] = (
    failure_investigation["downtime_hours"]
    / failure_investigation["downtime_hours"].sum()
    * 100
).round(2)

failure_investigation = failure_investigation.sort_values(
    "downtime_hours",
    ascending=False
)

failure_actions = {
    "Motor Overheating":
        "Inspect cooling systems, motor loading and temperature sensors.",
    "Bearing Failure":
        "Investigate lubrication, vibration, alignment and bearing wear.",
    "Sensor Malfunction":
        "Check sensor calibration, wiring and replacement intervals.",
    "Conveyor Jam":
        "Inspect material flow, belt alignment and jam detection.",
    "Hydraulic Pressure Loss":
        "Inspect seals, hoses, valves and pressure monitoring.",
    "Electrical Fault":
        "Investigate connections, power quality and electrical components.",
    "Robot Calibration":
        "Review calibration frequency, positioning accuracy and robot wear.",
    "Software / PLC Fault":
        "Review PLC alarms, software versions and recurring fault codes.",
}

failure_investigation["recommended_investigation"] = (
    failure_investigation["failure_mode"]
    .map(failure_actions)
    .fillna("Perform root cause analysis.")
)

failure_investigation.to_csv(
    PROCESSED / "failure_investigation.csv",
    index=False
)

# ---------------------------------------------------------
# 4. Find the dominant failure mode for each machine
# ---------------------------------------------------------

machine_failure = (
    downtime.groupby(["equipment_id", "failure_mode"])
    .agg(
        failure_count=("event_id", "count"),
        downtime_hours=("downtime_hours", "sum"),
        maintenance_cost_eur=(
            "total_maintenance_cost_eur", "sum"
        ),
        production_loss_eur=(
            "estimated_production_loss_eur", "sum"
        ),
    )
    .reset_index()
)

dominant_failure = (
    machine_failure.sort_values(
        "downtime_hours",
        ascending=False
    )
    .drop_duplicates("equipment_id")
)

equipment = equipment.merge(
    dominant_failure[
        [
            "equipment_id",
            "failure_mode",
            "downtime_hours",
            "production_loss_eur",
        ]
    ].rename(columns={
        "failure_mode": "dominant_failure_mode",
        "downtime_hours": "dominant_failure_downtime_hours",
        "production_loss_eur": "dominant_failure_loss_eur",
    }),
    on="equipment_id",
    how="left"
)

# ---------------------------------------------------------
# 5. Generate machine-level recommendations
# ---------------------------------------------------------

def machine_recommendation(row):
    recommendations = []

    if row["availability_pct"] < 90:
        recommendations.append(
            "Conduct an availability improvement review."
        )

    if row["mttr_hours"] > 4:
        recommendations.append(
            "Investigate repair delays, technician response "
            "and spare-parts availability."
        )

    if row["mtbf_hours"] < 150:
        recommendations.append(
            "Perform root cause analysis on recurring failures."
        )

    if row["criticality"] == "Critical":
        recommendations.append(
            "Prioritise this asset for reliability engineering review."
        )

    if pd.notna(row["dominant_failure_mode"]):
        recommendations.append(
            f"Investigate dominant failure: "
            f"{row['dominant_failure_mode']}."
        )

    if not recommendations:
        recommendations.append(
            "Continue monitoring and maintain the existing PM plan."
        )

    return " ".join(recommendations)


equipment["engineering_recommendation"] = equipment.apply(
    machine_recommendation,
    axis=1
)

equipment.to_csv(
    PROCESSED / "equipment_risk_ranking.csv",
    index=False
)

# ---------------------------------------------------------
# 6. Monthly reliability trends
# ---------------------------------------------------------

downtime["month"] = (
    downtime["event_timestamp"].dt.to_period("M").astype(str)
)

monthly_events = (
    downtime.groupby("month")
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
)

monthly_events["planned_hours"] = (
    len(equipment) * PLANNED_HOURS_PER_DAY
    if False else np.nan
)

# The factory has 12 assets and 20 planned hours per day.
monthly_events["month_start"] = pd.to_datetime(
    monthly_events["month"] + "-01"
)

monthly_events["days_in_month"] = (
    monthly_events["month_start"].dt.days_in_month
)

monthly_events["planned_factory_hours"] = (
    len(equipment)
    * 20
    * monthly_events["days_in_month"]
)

monthly_events["factory_availability_pct"] = (
    1 - (
        monthly_events["downtime_hours"]
        / monthly_events["planned_factory_hours"]
    )
) * 100

monthly_events = monthly_events.round(2)

monthly_events.to_csv(
    PROCESSED / "monthly_reliability_trends.csv",
    index=False
)

# ---------------------------------------------------------
# 7. Production area loss analysis
# ---------------------------------------------------------

area_performance = (
    production.groupby("production_area")
    .agg(
        target_units=("target_units", "sum"),
        actual_units=("actual_units", "sum"),
        estimated_lost_units=("estimated_lost_units", "sum"),
        downtime_hours=("downtime_hours", "sum"),
    )
    .reset_index()
)

area_performance["achievement_pct"] = (
    area_performance["actual_units"]
    / area_performance["target_units"]
    * 100
).round(2)

area_performance.to_csv(
    PROCESSED / "production_impact_analysis.csv",
    index=False
)

# ---------------------------------------------------------
# 8. Generate a concise investigation report
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("MANUFACTURING RELIABILITY INVESTIGATION")
print("=" * 65)

print("\nTOP 5 EQUIPMENT RISKS")
print(
    equipment[
        [
            "equipment_id",
            "production_area",
            "criticality",
            "availability_pct",
            "failure_count",
            "mttr_hours",
            "risk_score",
            "risk_level",
            "dominant_failure_mode",
        ]
    ].head(5).to_string(index=False)
)

print("\nTOP FAILURE MODES BY DOWNTIME")
print(
    failure_investigation[
        [
            "failure_mode",
            "failure_count",
            "downtime_hours",
            "downtime_share_pct",
            "recommended_investigation",
        ]
    ].head(5).to_string(index=False)
)

print("\nPRODUCTION AREA IMPACT")
print(area_performance.to_string(index=False))

print("\nMONTHLY RELIABILITY TRENDS")
print(
    monthly_events[
        [
            "month",
            "failure_count",
            "downtime_hours",
            "factory_availability_pct",
        ]
    ].tail(6).to_string(index=False)
)

print("\nENGINEERING RECOMMENDATIONS")
for _, row in equipment.head(5).iterrows():
    print(
        f"\n{row['equipment_id']} "
        f"({row['risk_level']} risk, "
        f"score {row['risk_score']}):"
    )
    print(row["engineering_recommendation"])

print("\nINVESTIGATION COMPLETE")
print(f"Results saved in: {PROCESSED}")