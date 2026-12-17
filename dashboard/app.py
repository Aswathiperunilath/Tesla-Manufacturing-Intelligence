
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Manufacturing Intelligence | Reliability",
    page_icon="⚙️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

st.title("Manufacturing Reliability Intelligence")

st.caption(
    "Equipment availability | Failure analysis | "
    "Maintenance performance | Production impact | "
    "Predictive maintenance"
)

st.info(
    "Portfolio demonstration using simulated manufacturing data. "
    "This is not Tesla production data."
)


# ---------------------------------------------------------
# 2. LOAD DATASETS
# ---------------------------------------------------------

@st.cache_data
def load_data():
    equipment = pd.read_csv(DATA / "equipment_risk_ranking.csv")
    failures = pd.read_csv(DATA / "failure_investigation.csv")
    monthly = pd.read_csv(DATA / "monthly_reliability_trends.csv")
    production = pd.read_csv(DATA / "production_impact_analysis.csv")
    pm = pd.read_csv(DATA / "pm_summary.csv")

    events = pd.read_csv(
        RAW / "downtime_events.csv",
        parse_dates=["event_timestamp"],
    )

    prediction_path = DATA / "model_test_predictions.csv"

    if prediction_path.exists():
        predictions = pd.read_csv(
            prediction_path,
            parse_dates=["month"],
        )
    else:
        predictions = pd.DataFrame()

    return (
        equipment,
        failures,
        monthly,
        production,
        pm,
        events,
        predictions,
    )


try:
    (
        equipment,
        failures,
        monthly,
        production,
        pm,
        events,
        predictions,
    ) = load_data()

except FileNotFoundError as error:
    st.error(
        f"Required data file not found: {error}. "
        "Run the data generation, KPI and reliability scripts first."
    )
    st.stop()


# ---------------------------------------------------------
# 3. SIDEBAR FILTERS
# ---------------------------------------------------------

st.sidebar.header("Dashboard filters")

areas = sorted(equipment["production_area"].dropna().unique())

selected_areas = st.sidebar.multiselect(
    "Production area",
    options=areas,
    default=areas,
)

criticalities = sorted(
    equipment["criticality"].dropna().unique()
)

selected_criticalities = st.sidebar.multiselect(
    "Equipment criticality",
    options=criticalities,
    default=criticalities,
)

filtered_equipment = equipment[
    equipment["production_area"].isin(selected_areas)
    & equipment["criticality"].isin(selected_criticalities)
].copy()

filtered_events = events[
    events["production_area"].isin(selected_areas)
].copy()

filtered_production = production[
    production["production_area"].isin(selected_areas)
].copy()

filtered_pm = pm[
    pm["equipment_id"].isin(filtered_equipment["equipment_id"])
].copy()

filtered_failures = (
    filtered_events.groupby("failure_mode")
    .agg(
        failure_count=("event_id", "count"),
        downtime_hours=("downtime_hours", "sum"),
        maintenance_cost_eur=(
            "total_maintenance_cost_eur",
            "sum",
        ),
        production_loss_eur=(
            "estimated_production_loss_eur",
            "sum",
        ),
    )
    .reset_index()
    .sort_values("downtime_hours", ascending=False)
)

if filtered_equipment.empty:
    st.warning("No equipment matches the selected filters.")
    st.stop()


# ---------------------------------------------------------
# 4. EXECUTIVE OVERVIEW
# ---------------------------------------------------------

st.header("1. Executive overview")

total_failures = int(filtered_equipment["failure_count"].sum())

total_downtime = filtered_equipment[
    "total_downtime_hours"
].sum()

total_maintenance_cost = filtered_equipment[
    "total_maintenance_cost_eur"
].sum()

total_production_loss = filtered_equipment[
    "estimated_production_loss_eur"
].sum()

total_planned_hours = filtered_equipment[
    "planned_operating_hours"
].sum()

total_operating_hours = filtered_equipment[
    "operating_hours"
].sum()

overall_availability = (
    total_operating_hours / total_planned_hours * 100
    if total_planned_hours
    else 0
)

total_lost_units = filtered_production[
    "estimated_lost_units"
].sum()

col1, col2, col3 = st.columns(3)

col1.metric(
    "Equipment availability",
    f"{overall_availability:.2f}%",
)

col2.metric(
    "Total failure events",
    f"{total_failures:,}",
)

col3.metric(
    "Total downtime",
    f"{total_downtime:,.1f} hrs",
)

col4, col5, col6 = st.columns(3)

col4.metric(
    "Maintenance cost",
    f"€{total_maintenance_cost:,.0f}",
)

col5.metric(
    "Estimated production loss",
    f"€{total_production_loss:,.0f}",
)

col6.metric(
    "Estimated lost units",
    f"{total_lost_units:,.0f}",
)

st.caption(
    "Availability is calculated across the selected equipment "
    "using total planned operating hours and recorded downtime."
)

st.divider()


# ---------------------------------------------------------
# 5. EQUIPMENT RELIABILITY
# ---------------------------------------------------------

st.header("2. Equipment reliability")

left, right = st.columns(2)

with left:
    availability_chart = px.bar(
        filtered_equipment.sort_values("availability_pct"),
        x="availability_pct",
        y="equipment_id",
        color="risk_level",
        orientation="h",
        title="Equipment availability by machine",
        labels={
            "availability_pct": "Availability (%)",
            "equipment_id": "Equipment",
            "risk_level": "Risk level",
        },
        hover_data=[
            "failure_count",
            "total_downtime_hours",
            "criticality",
        ],
    )

    availability_chart.add_vline(
        x=90,
        line_dash="dash",
        annotation_text="90% reference",
    )

    st.plotly_chart(
        availability_chart,
        use_container_width=True,
    )

with right:
    risk_chart = px.scatter(
        filtered_equipment,
        x="mtbf_hours",
        y="mttr_hours",
        size="total_downtime_hours",
        color="risk_level",
        hover_name="equipment_id",
        hover_data=[
            "availability_pct",
            "failure_count",
            "criticality",
        ],
        title="MTBF versus MTTR",
        labels={
            "mtbf_hours": "MTBF (hours)",
            "mttr_hours": "MTTR (hours)",
            "risk_level": "Risk level",
        },
    )

    st.plotly_chart(
        risk_chart,
        use_container_width=True,
    )

st.subheader("Equipment risk ranking")

risk_columns = [
    "equipment_id",
    "production_area",
    "criticality",
    "availability_pct",
    "failure_count",
    "mtbf_hours",
    "mttr_hours",
    "risk_score",
    "risk_level",
    "dominant_failure_mode",
]

st.dataframe(
    filtered_equipment[risk_columns].sort_values(
        "risk_score",
        ascending=False,
    ),
    use_container_width=True,
    hide_index=True,
)

st.divider()


# ---------------------------------------------------------
# 6. FAILURE ANALYSIS
# ---------------------------------------------------------

st.header("3. Failure analysis")

left, right = st.columns(2)

with left:
    if not filtered_failures.empty:
        pareto = filtered_failures.copy()

        total_failure_downtime = pareto["downtime_hours"].sum()

        if total_failure_downtime > 0:
            pareto["cumulative_pct"] = (
                pareto["downtime_hours"].cumsum()
                / total_failure_downtime
                * 100
            )

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=pareto["failure_mode"],
                    y=pareto["downtime_hours"],
                    name="Downtime hours",
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=pareto["failure_mode"],
                    y=pareto["cumulative_pct"],
                    name="Cumulative downtime %",
                    yaxis="y2",
                    mode="lines+markers",
                )
            )

            fig.update_layout(
                title="Failure mode downtime Pareto",
                xaxis_title="Failure mode",
                yaxis=dict(title="Downtime hours"),
                yaxis2=dict(
                    title="Cumulative %",
                    overlaying="y",
                    side="right",
                    range=[0, 110],
                ),
                legend=dict(orientation="h"),
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

with right:
    if not filtered_failures.empty:
        cost_chart = px.bar(
            filtered_failures.sort_values(
                "maintenance_cost_eur",
                ascending=True,
            ),
            x="maintenance_cost_eur",
            y="failure_mode",
            orientation="h",
            title="Maintenance cost by failure mode",
            labels={
                "maintenance_cost_eur": "Cost (€)",
                "failure_mode": "Failure mode",
            },
        )

        st.plotly_chart(
            cost_chart,
            use_container_width=True,
        )

st.subheader("Failure mode details")

st.dataframe(
    filtered_failures.round(2),
    use_container_width=True,
    hide_index=True,
)

st.divider()


# ---------------------------------------------------------
# 7. MONTHLY RELIABILITY TRENDS
# ---------------------------------------------------------

st.header("4. Monthly reliability trends")

monthly_filtered = monthly.copy()

if len(selected_areas) != len(areas):
    monthly_filtered = (
        filtered_events.assign(
            month=filtered_events["event_timestamp"]
            .dt.to_period("M")
            .astype(str)
        )
        .groupby("month")
        .agg(
            failure_count=("event_id", "count"),
            downtime_hours=("downtime_hours", "sum"),
        )
        .reset_index()
    )

    monthly_filtered["month_start"] = pd.to_datetime(
        monthly_filtered["month"] + "-01"
    )

    monthly_filtered["days_in_month"] = (
        monthly_filtered["month_start"].dt.days_in_month
    )

    monthly_filtered["planned_factory_hours"] = (
        len(filtered_equipment)
        * 20
        * monthly_filtered["days_in_month"]
    )

    monthly_filtered["factory_availability_pct"] = (
        1
        - (
            monthly_filtered["downtime_hours"]
            / monthly_filtered["planned_factory_hours"]
        )
    ) * 100

left, right = st.columns(2)

with left:
    trend_chart = px.line(
        monthly_filtered,
        x="month",
        y="downtime_hours",
        markers=True,
        title="Monthly downtime trend",
        labels={
            "month": "Month",
            "downtime_hours": "Downtime (hours)",
        },
    )

    st.plotly_chart(
        trend_chart,
        use_container_width=True,
    )

with right:
    availability_trend = px.line(
        monthly_filtered,
        x="month",
        y="factory_availability_pct",
        markers=True,
        title="Monthly factory availability trend",
        labels={
            "month": "Month",
            "factory_availability_pct": "Availability (%)",
        },
    )

    st.plotly_chart(
        availability_trend,
        use_container_width=True,
    )

st.divider()


# ---------------------------------------------------------
# 8. PRODUCTION IMPACT
# ---------------------------------------------------------

st.header("5. Production impact")

left, right = st.columns(2)

with left:
    production_chart = px.bar(
        filtered_production,
        x="production_area",
        y=["target_units", "actual_units"],
        barmode="group",
        title="Target versus actual production",
        labels={
            "value": "Units",
            "production_area": "Production area",
            "variable": "Measure",
        },
    )

    st.plotly_chart(
        production_chart,
        use_container_width=True,
    )

with right:
    loss_chart = px.bar(
        filtered_production,
        x="production_area",
        y="estimated_lost_units",
        title="Estimated production loss by area",
        labels={
            "estimated_lost_units": "Lost units",
            "production_area": "Production area",
        },
    )

    st.plotly_chart(
        loss_chart,
        use_container_width=True,
    )

st.dataframe(
    filtered_production.round(2),
    use_container_width=True,
    hide_index=True,
)

st.divider()


# ---------------------------------------------------------
# 9. PREVENTIVE MAINTENANCE
# ---------------------------------------------------------

st.header("6. Preventive maintenance overview")

pm_columns = [
    "equipment_id",
    "production_area",
    "pm_work_orders",
    "pm_planned_hours",
    "pm_actual_hours",
    "pm_maintenance_cost_eur",
    "follow_up_count",
]

pm_display = filtered_pm[pm_columns].copy()

st.dataframe(
    pm_display,
    use_container_width=True,
    hide_index=True,
)

pm_cost = pm_display["pm_maintenance_cost_eur"].sum()
pm_orders = pm_display["pm_work_orders"].sum()
follow_ups = pm_display["follow_up_count"].sum()

col1, col2, col3 = st.columns(3)

col1.metric("PM work orders", f"{pm_orders:,.0f}")
col2.metric("PM maintenance cost", f"€{pm_cost:,.0f}")
col3.metric("Follow-up findings", f"{follow_ups:,.0f}")

st.divider()


# ---------------------------------------------------------
# 10. PREDICTIVE MAINTENANCE
# ---------------------------------------------------------

st.header("7. Predictive maintenance intelligence")

st.caption(
    "Experimental Random Forest model | "
    "Three-month failure prediction horizon"
)

st.warning(
    "Model limitation: This is an experimental model trained on "
    "simulated data. Its latest held-out evaluation achieved "
    "47.9% accuracy and a ROC-AUC of 0.377. These results do not "
    "demonstrate reliable failure prediction. Predictions below "
    "are historical test-set estimates, not live forecasts."
)

if predictions.empty:
    st.warning(
        "Prediction results are not available. "
        "Run src/train_failure_model.py to generate "
        "model_test_predictions.csv."
    )

else:
    required_prediction_columns = [
        "equipment_id",
        "month",
        "failure_next_3m",
        "predicted_failure_probability",
        "predicted_failure",
    ]

    missing_columns = [
        column
        for column in required_prediction_columns
        if column not in predictions.columns
    ]

    if missing_columns:
        st.error(
            "The prediction file is missing required columns: "
            + ", ".join(missing_columns)
        )

    else:
        filtered_predictions = predictions[
            predictions["equipment_id"].isin(
                filtered_equipment["equipment_id"]
            )
        ].copy()

        if filtered_predictions.empty:
            st.info(
                "No prediction records match the selected equipment."
            )

        else:
            filtered_predictions = (
                filtered_predictions.sort_values("month")
                .groupby("equipment_id", as_index=False)
                .tail(1)
                .merge(
                    filtered_equipment[
                        [
                            "equipment_id",
                            "production_area",
                            "criticality",
                        ]
                    ],
                    on="equipment_id",
                    how="left",
                )
                .sort_values(
                    "predicted_failure_probability",
                    ascending=False,
                )
            )

            st.caption(
                "The table shows the latest available historical "
                "test prediction for each selected equipment item."
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Equipment with predictions",
                f"{len(filtered_predictions)}",
            )

            col2.metric(
                "Average predicted failure score",
                (
                    f"{filtered_predictions['predicted_failure_probability'].mean() * 100:.1f}%"
                ),
            )

            col3.metric(
                "Predicted positive cases",
                f"{int(filtered_predictions['predicted_failure'].sum())}",
            )

            prediction_chart = px.bar(
                filtered_predictions.sort_values(
                    "predicted_failure_probability"
                ),
                x="predicted_failure_probability",
                y="equipment_id",
                orientation="h",
                color="predicted_failure_probability",
                color_continuous_scale="Reds",
                title="Historical predicted failure scores by equipment",
                labels={
                    "predicted_failure_probability": (
                        "Predicted failure score"
                    ),
                    "equipment_id": "Equipment",
                },
                hover_data=[
                    "production_area",
                    "criticality",
                    "month",
                    "predicted_failure",
                ],
            )

            prediction_chart.update_xaxes(
                tickformat=".0%",
                range=[0, 1],
            )

            st.plotly_chart(
                prediction_chart,
                use_container_width=True,
            )

            prediction_display = filtered_predictions[
                [
                    "equipment_id",
                    "production_area",
                    "criticality",
                    "month",
                    "predicted_failure_probability",
                    "predicted_failure",
                    "failure_next_3m",
                ]
            ].copy()

            prediction_display = prediction_display.rename(
                columns={
                    "month": "Prediction month",
                    "predicted_failure_probability": (
                        "Predicted failure score"
                    ),
                    "predicted_failure": "Model prediction",
                    "failure_next_3m": "Actual outcome",
                }
            )

            prediction_display[
                "Predicted failure score"
            ] = (
                prediction_display["Predicted failure score"] * 100
            ).round(1)

            prediction_display["Model prediction"] = (
                prediction_display["Model prediction"]
                .map({0: "No failure predicted", 1: "Failure predicted"})
            )

            prediction_display["Actual outcome"] = (
                prediction_display["Actual outcome"]
                .map({0: "No failure", 1: "Failure"})
            )

            st.subheader("Equipment prediction details")

            st.dataframe(
                prediction_display,
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "Predicted failure scores are model outputs, not "
                "calibrated probabilities. The actual outcome records "
                "whether a failure occurred within the following "
                "three simulated months."
            )

st.divider()


# ---------------------------------------------------------
# 11. ENGINEERING RECOMMENDATIONS
# ---------------------------------------------------------

st.header("8. Engineering investigation priorities")

top_risks = filtered_equipment.sort_values(
    "risk_score",
    ascending=False,
).head(5)

for _, row in top_risks.iterrows():
    with st.expander(
        f"{row['equipment_id']} | "
        f"{row['risk_level']} risk | "
        f"Score: {row['risk_score']:.1f}"
    ):
        st.write(
            f"**Production area:** {row['production_area']}"
        )

        st.write(
            f"**Availability:** {row['availability_pct']:.2f}%"
        )

        st.write(
            f"**Dominant failure:** {row['dominant_failure_mode']}"
        )

        st.write(
            f"**Recommended action:** "
            f"{row['engineering_recommendation']}"
        )


# ---------------------------------------------------------
# 12. FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "Manufacturing Reliability Intelligence | "
    "Synthetic portfolio project | "
    "Predictive outputs are experimental"
)