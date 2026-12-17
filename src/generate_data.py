from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------

SEED = 42
rng = np.random.default_rng(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = pd.Timestamp("2025-01-01")
END_DATE = pd.Timestamp("2026-06-30")
DATES = pd.date_range(START_DATE, END_DATE, freq="D")

# ---------------------------------------------------------
# 2. Equipment master data
# ---------------------------------------------------------

assets = pd.DataFrame([
    ["MTR-001", "Powertrain", "Motor Assembly", "High", 0.90],
    ["MTR-002", "Powertrain", "Motor Assembly", "High", 0.82],
    ["MTR-003", "Powertrain", "Rotor Balancing", "Medium", 0.96],
    ["MTR-004", "Powertrain", "Rotor Balancing", "High", 0.74],
    ["BAT-001", "Powertrain", "Battery Module", "Critical", 0.88],
    ["BAT-002", "Powertrain", "Battery Module", "High", 0.93],
    ["VEH-001", "Vehicle", "Body Shop", "Critical", 0.79],
    ["VEH-002", "Vehicle", "Body Shop", "High", 0.91],
    ["VEH-003", "Vehicle", "Paint Shop", "High", 0.85],
    ["VEH-004", "Vehicle", "Paint Shop", "Medium", 0.97],
    ["VEH-005", "Vehicle", "Final Assembly", "Critical", 0.76],
    ["VEH-006", "Vehicle", "Final Assembly", "High", 0.89],
], columns=[
    "equipment_id",
    "production_area",
    "process",
    "criticality",
    "baseline_reliability"
])

assets["installation_date"] = pd.to_datetime("2022-01-01")
assets["manufacturer"] = [
    "Siemens", "ABB", "KUKA", "FANUC",
    "Bosch", "Siemens", "KUKA", "ABB",
    "Dürr", "FANUC", "Siemens", "Bosch"
]
assets["replacement_cost_eur"] = [
    85000, 78000, 62000, 95000, 120000, 110000,
    180000, 135000, 210000, 160000, 145000, 130000
]

# ---------------------------------------------------------
# 3. Generate downtime events
# ---------------------------------------------------------

failure_modes = [
    "Motor Overheating",
    "Bearing Failure",
    "Sensor Malfunction",
    "Conveyor Jam",
    "Hydraulic Pressure Loss",
    "Electrical Fault",
    "Robot Calibration",
    "Software / PLC Fault",
]

failure_probabilities = [0.13, 0.16, 0.15, 0.14, 0.10, 0.13, 0.10, 0.09]

# Equipment with weaker baseline reliability experiences
# more frequent failures on average.
events = []
event_id = 1

for _, asset in assets.iterrows():
    reliability = asset["baseline_reliability"]

    expected_events = int(round(55 * (1.10 - reliability)))
    expected_events = max(expected_events, 4)

    number_of_events = int(rng.poisson(expected_events))

    event_dates = rng.choice(
        DATES.to_numpy(),
        size=number_of_events,
        replace=True
    )

    for event_date in event_dates:
        event_date = pd.Timestamp(event_date)

        failure_mode = rng.choice(
            failure_modes,
            p=failure_probabilities
        )

        # Some failure modes generally take longer to repair.
        repair_base = {
            "Motor Overheating": 2.5,
            "Bearing Failure": 4.5,
            "Sensor Malfunction": 1.5,
            "Conveyor Jam": 2.0,
            "Hydraulic Pressure Loss": 3.5,
            "Electrical Fault": 3.0,
            "Robot Calibration": 2.5,
            "Software / PLC Fault": 2.0,
        }[failure_mode]

        repair_hours = float(
            rng.lognormal(
                mean=np.log(repair_base),
                sigma=0.45
            )
        )
        repair_hours = round(min(repair_hours, 18), 2)

        waiting_hours = float(
            rng.gamma(shape=1.5, scale=0.65)
        )

        downtime_hours = round(
            repair_hours + waiting_hours, 2
        )

        shift = rng.choice(
            ["Morning", "Evening", "Night"],
            p=[0.40, 0.35, 0.25]
        )

        technician_count = int(rng.integers(1, 4))

        labour_cost = round(
            repair_hours * technician_count * 48, 2
        )

        parts_cost = round(
            rng.lognormal(mean=4.0, sigma=1.0), 2
        )

        estimated_production_loss = round(
            downtime_hours * rng.uniform(900, 2200), 2
        )

        # An event is more likely to have been preceded by
        # preventive maintenance on less reliable assets.
        pm_in_previous_30_days = bool(
            rng.random() < (0.25 + (1 - reliability) * 0.35)
        )

        events.append({
            "event_id": f"DT-{event_id:05d}",
            "equipment_id": asset["equipment_id"],
            "event_timestamp": event_date
                + pd.Timedelta(hours=int(rng.integers(0, 24))),
            "production_area": asset["production_area"],
            "process": asset["process"],
            "failure_mode": failure_mode,
            "shift": shift,
            "repair_hours": repair_hours,
            "waiting_hours": round(waiting_hours, 2),
            "downtime_hours": downtime_hours,
            "technician_count": technician_count,
            "labour_cost_eur": labour_cost,
            "parts_cost_eur": parts_cost,
            "total_maintenance_cost_eur": round(
                labour_cost + parts_cost, 2
            ),
            "estimated_production_loss_eur": estimated_production_loss,
            "pm_in_previous_30_days": pm_in_previous_30_days,
            "baseline_reliability": reliability,
        })

        event_id += 1

downtime = pd.DataFrame(events)
downtime = downtime.sort_values("event_timestamp").reset_index(drop=True)

# ---------------------------------------------------------
# 4. Generate preventive maintenance work orders
# ---------------------------------------------------------

pm_records = []
pm_id = 1

for _, asset in assets.iterrows():
    pm_dates = pd.date_range(
        START_DATE,
        END_DATE,
        freq="30D"
    )

    for pm_date in pm_dates:
        planned_hours = round(float(rng.uniform(1.0, 4.0)), 2)
        actual_hours = round(
            planned_hours * float(rng.uniform(0.85, 1.50)), 2
        )

        finding = rng.choice(
            [
                "No issue found",
                "Lubrication required",
                "Wear detected",
                "Alignment adjustment",
                "Component replacement recommended",
            ],
            p=[0.35, 0.20, 0.18, 0.15, 0.12]
        )

        pm_records.append({
            "work_order_id": f"PM-{pm_id:05d}",
            "equipment_id": asset["equipment_id"],
            "planned_date": pm_date,
            "maintenance_type": "Preventive",
            "planned_hours": planned_hours,
            "actual_hours": actual_hours,
            "finding": finding,
            "follow_up_required": finding in [
                "Wear detected",
                "Component replacement recommended",
            ],
            "maintenance_cost_eur": round(
                actual_hours * 48 + rng.uniform(30, 250), 2
            ),
        })

        pm_id += 1

pm = pd.DataFrame(pm_records)

# ---------------------------------------------------------
# 5. Generate daily production data
# ---------------------------------------------------------

production_records = []

for date in DATES:
    for area in ["Powertrain", "Vehicle"]:
        planned_hours = 20.0

        target_units = (
            900 if area == "Powertrain" else 650
        )

        relevant_events = downtime[
            (downtime["event_timestamp"].dt.date == date.date())
            & (downtime["production_area"] == area)
        ]

        downtime_hours = relevant_events["downtime_hours"].sum()

        # Production is reduced when downtime consumes
        # available production time.
        available_hours = max(
            planned_hours - downtime_hours, 0
        )

        theoretical_output = (
            target_units * available_hours / planned_hours
        )

        actual_units = int(max(
            0,
            theoretical_output * rng.uniform(0.94, 1.02)
        ))

        production_records.append({
            "production_date": date,
            "production_area": area,
            "planned_production_hours": planned_hours,
            "target_units": target_units,
            "actual_units": actual_units,
            "downtime_hours": round(float(downtime_hours), 2),
            "estimated_lost_units": max(
                target_units - actual_units, 0
            ),
            "achievement_pct": round(
                actual_units / target_units * 100, 2
            ),
        })

production = pd.DataFrame(production_records)

# ---------------------------------------------------------
# 6. Export datasets
# ---------------------------------------------------------

assets.to_csv(RAW_DATA_DIR / "asset_master.csv", index=False)
downtime.to_csv(RAW_DATA_DIR / "downtime_events.csv", index=False)
pm.to_csv(RAW_DATA_DIR / "pm_work_orders.csv", index=False)
production.to_csv(RAW_DATA_DIR / "production_daily.csv", index=False)

print("\nDATA GENERATION COMPLETE")
print("-" * 45)
print(f"Equipment records: {len(assets):,}")
print(f"Downtime events:   {len(downtime):,}")
print(f"PM work orders:    {len(pm):,}")
print(f"Production rows:   {len(production):,}")
print(f"\nFiles saved to: {RAW_DATA_DIR}")
print("\nDowntime events by production area:")
print(downtime.groupby("production_area").size())