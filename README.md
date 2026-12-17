# Manufacturing Equipment Reliability & Predictive Intelligence System

## Project Overview

An end-to-end manufacturing analytics project designed to demonstrate how equipment reliability, maintenance, downtime, and production data can be transformed into actionable engineering insights.

The system brings together equipment performance monitoring, reliability KPIs, failure analysis, production impact assessment, preventive maintenance analytics, equipment risk prioritisation, and an experimental machine-learning model.

The project uses a simulated manufacturing environment inspired by common automotive production processes. **All data is synthetic and is not Tesla data or a representation of Tesla's actual manufacturing operations.**

## Project Links

- **GitHub Repository:** [Manufacturing Equipment Reliability & Predictive Intelligence System](https://github.com/Aswathiperunilath/Tesla-Manufacturing-Intelligence)
- **Interactive Dashboard:** Coming soon — Streamlit deployment.

## Dashboard Preview

![Manufacturing Reliability Dashboard](dashboard/dashboard_overview.png)

## Business Objectives

The project addresses practical manufacturing engineering questions:

- Which production assets experience the greatest downtime?
- Which equipment has the lowest availability and MTBF?
- Which failure modes contribute most to maintenance activity?
- How does equipment downtime affect production output?
- Are preventive maintenance activities being completed?
- Which equipment should engineering teams investigate first?
- Can historical equipment information help identify future failure risk?

## Key Capabilities

### 1. Equipment Reliability KPIs

Calculates equipment-level performance indicators:

- **Availability:** Proportion of planned operating time during which equipment is available.
- **MTBF:** Mean operating time between recorded failures.
- **MTTR:** Mean active repair time per failure.
- Total downtime, repair hours, and maintenance costs.
- Failure frequency by equipment and production area.

### 2. Failure Analysis

- Failure frequency by failure mode.
- Equipment-level failure investigation.
- Maintenance and downtime cost analysis.
- Identification of recurring failure patterns.
- Engineering investigation priorities.

### 3. Production Impact Analysis

- Target versus actual production.
- Estimated production units lost.
- Downtime impact across production areas.
- Comparison of operational performance.

### 4. Preventive Maintenance Analytics

- Planned versus actual maintenance hours.
- Preventive maintenance work-order analysis.
- Maintenance costs.
- Follow-up maintenance requirements.

### 5. Equipment Risk Prioritisation

A rule-based equipment risk score combines availability risk, downtime, failure frequency, and equipment criticality.

This is an engineering prioritisation method, not a machine-learning prediction. It helps highlight assets that may warrant further investigation.

### 6. Experimental Failure Prediction

A Random Forest classification model explores whether historical equipment and maintenance information can help identify equipment with recorded failures in the following three months.

The model uses historical features such as:

- Failure count over the previous three months.
- Downtime over the previous three months.
- Repair hours over the previous three months.
- Preventive maintenance activity.
- Maintenance costs.
- Baseline equipment reliability.

The model is evaluated using a chronological train/test split, with a three-month gap to reduce overlap between training target windows and the test period.

**Important model limitation:** The latest held-out evaluation achieved 47.9% accuracy and a ROC-AUC of 0.377. These results do not demonstrate reliable predictive performance. The simulated dataset contains only 12 assets and does not model a genuine deterioration process before equipment failures. The model is therefore included as an experimental analytical component, not as a validated predictive maintenance solution.

## Interactive Dashboard

The Streamlit dashboard contains eight analytical sections:

1. Executive Overview
2. Equipment Reliability
3. Failure Analysis
4. Monthly Reliability Trends
5. Production Impact
6. Preventive Maintenance Overview
7. Predictive Maintenance Intelligence
8. Engineering Investigation Priorities

The dashboard includes interactive filters, KPI summaries, visual analysis, and equipment-level investigation tables.

## Technology Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Statistical analysis | SciPy, Statsmodels |
| Visualisation | Plotly, Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Model persistence | Joblib |
| Development | VS Code, Git, GitHub |

## Project Structure

```text
Tesla_Manufacturing_Intelligence/
│
├── data/
│   ├── raw/
│   │   ├── asset_master.csv
│   │   ├── downtime_events.csv
│   │   ├── pm_work_orders.csv
│   │   └── production_daily.csv
│   │
│   └── processed/
│       ├── data_quality_report.csv
│       ├── equipment_kpis.csv
│       ├── failure_mode_summary.csv
│       ├── production_area_summary.csv
│       ├── pm_summary.csv
│       ├── equipment_risk_ranking.csv
│       ├── failure_investigation.csv
│       ├── monthly_reliability_trends.csv
│       ├── production_impact_analysis.csv
│       └── model_test_predictions.csv
│
├── dashboard/
│   └── app.py
│
├── models/
│   └── failure_prediction_model.joblib
│
├── notebooks/
├── reports/
│   └── figures/
│
├── src/
│   ├── generate_data.py
│   ├── calculate_kpis.py
│   ├── diagnose_reliability.py
│   └── train_failure_model.py
│
├── sql/
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Data and Assumptions

The synthetic dataset represents 12 manufacturing assets across two production areas:

- Powertrain
- Vehicle

The simulated observation period runs from **1 January 2025 to 30 June 2026**.

The dataset includes equipment information, downtime events, preventive maintenance work orders, and daily production records.

Key modelling assumptions:

- Each asset has 20 planned operating hours per day.
- Downtime is separated into active repair time and waiting time.
- Availability is calculated using planned operating time and recorded downtime.
- MTBF uses operating hours divided by recorded failure events.
- MTTR uses active repair hours divided by recorded failure events.
- The equipment risk ranking is rule-based.
- The failure prediction model is experimental and has not been validated on real industrial data.

These assumptions are intended to demonstrate an analytical workflow. Real manufacturing deployment would require validated operational data, agreed KPI definitions, and engineering review.

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Tesla_Manufacturing_Intelligence
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate the synthetic data

```bash
python src/generate_data.py
```

### 5. Calculate reliability KPIs

```bash
python src/calculate_kpis.py
```

### 6. Run reliability diagnostics

```bash
python src/diagnose_reliability.py
```

### 7. Train and evaluate the experimental model

```bash
python src/train_failure_model.py
```

### 8. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser.

## Potential Future Improvements

- Validate the analysis using real equipment sensor and maintenance data.
- Incorporate condition-monitoring variables such as vibration, temperature, and current.
- Develop time-to-failure and survival analysis approaches.
- Improve predictive performance using a larger dataset with realistic failure deterioration patterns.
- Add spare-parts availability and maintenance scheduling optimisation.
- Integrate production bottleneck and cycle-time analysis.
- Introduce automated data pipelines and model monitoring.

## Project Purpose

This project demonstrates practical skills in Python-based analytics, data preparation, KPI development, reliability analysis, machine learning evaluation, visualisation, and translating operational data into engineering insights.

It is an independent portfolio project using synthetic data, intended to demonstrate an approach to manufacturing reliability and maintenance analytics.
