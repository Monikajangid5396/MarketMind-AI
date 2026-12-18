"""Modular Sales Forecasting dashboard page for MarketMind AI."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.forecasting import (
    SUPPORTED_HORIZONS,
    SUPPORTED_METRICS,
    SUPPORTED_MODELS,
    generate_future_forecast,
    load_and_validate_sales_data,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _calculate_holdout_metrics(actual: pd.Series, predicted: pd.Series) -> tuple[float, float, float]:
    """Compute MAE, RMSE, and MAPE for historical holdout series."""
    errors = actual - predicted
    mae = float(errors.abs().mean())
    rmse = float(np.sqrt((errors ** 2).mean()))
    non_zero = actual != 0
    mape = (
        float((errors[non_zero].abs() / actual[non_zero].abs()).mean() * 100)
        if non_zero.any()
        else float("nan")
    )
    return mae, rmse, mape


def _render_future_forecast_tab(style_chart: Callable) -> None:
    """Render automated CV-driven future forecast generation and export."""
    data_path = PROCESSED_DIR / "monthly_sales.csv"
    cv_path = PROCESSED_DIR / "forecast_cross_validation.csv"

    sales_df, quality = load_and_validate_sales_data(data_path, min_months=3)

    st.markdown(
        '<div class="section-heading">Forecast Configuration</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="panel-note">'
        "Select the cross-validation ranking metric, choose automatic selection "
        "or manual model override, and set the future prediction horizon."
        "</div>",
        unsafe_allow_html=True,
    )

    cfg_col1, cfg_col2, cfg_col3, cfg_col4 = st.columns(4)

    with cfg_col1:
        selection_metric = st.selectbox(
            "CV Selection Metric",
            options=list(SUPPORTED_METRICS),
            index=0,
            key="forecast_selection_metric",
            help="Metric used to rank models across 12 expanding-window CV folds.",
        )

    with cfg_col2:
        model_choice = st.selectbox(
            "Forecasting Model",
            options=["Auto (CV Best)", *SUPPORTED_MODELS],
            index=0,
            key="forecast_model_choice",
            help="Auto uses the top-ranked CV model; select a model name to override manually.",
        )

    with cfg_col3:
        forecast_horizon = st.selectbox(
            "Forecast Horizon",
            options=list(SUPPORTED_HORIZONS),
            index=0,
            format_func=lambda x: f"{x} Months",
            key="forecast_horizon_months",
        )

    with cfg_col4:
        window_size = st.selectbox(
            "Moving Average Window",
            options=[3, 4, 6, 12],
            index=0,
            format_func=lambda x: f"{x} Months",
            key="forecast_ma_window",
            help="Used when Moving Average is active (or recomputed during CV).",
        )

    override_model = None if model_choice == "Auto (CV Best)" else model_choice
    result = generate_future_forecast(
        sales_df=sales_df,
        horizon=int(forecast_horizon),
        selection_metric=selection_metric,
        override_model=override_model,
        cv_csv_path=cv_path if cv_path.exists() else None,
        moving_avg_window=int(window_size),
    )

    # Active model banner clearly distinguishing CV recommendation vs override
    if result.selection_mode == "Auto (CV Best)":
        st.success(
            f"**Automatic Selection Active:** `{result.active_model}` selected from "
            f"expanding-window CV using lowest **{result.selection_metric}** "
            f"(R${result.recommended_metric_value:,.2f})."
        )
    else:
        st.info(
            f"**Manual Override Active:** Using `{result.active_model}` "
            f"(CV MAE: R${result.active_model_cv_mae:,.2f} | "
            f"CV RMSE: R${result.active_model_cv_rmse:,.2f}). "
            f"CV-recommended best by {result.selection_metric} is `{result.recommended_model}`."
        )

    # KPI Summary Cards
    latest_revenue = float(sales_df["monthly_revenue"].iloc[-1])
    next_forecast = float(result.forecast_df["forecast_revenue"].iloc[0])
    average_forecast = float(result.forecast_df["forecast_revenue"].mean())
    total_projected = float(result.forecast_df["forecast_revenue"].sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("LATEST HISTORICAL MONTH", f"R${latest_revenue:,.0f}")
    k2.metric("NEXT MONTH FORECAST", f"R${next_forecast:,.0f}")
    k3.metric(f"AVG {forecast_horizon}-MONTH FORECAST", f"R${average_forecast:,.0f}")
    k4.metric(f"TOTAL {forecast_horizon}-MONTH PROJECTION", f"R${total_projected:,.0f}")

    st.divider()

    # Historical vs Future Chart with explicit visual boundary
    st.markdown(
        '<div class="section-heading">Historical Actuals vs Future Predictions</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="panel-note">'
        f"Historical observed revenue ({quality.start_month:%b %Y} – {quality.end_month:%b %Y}) "
        f"contrasted against future {forecast_horizon}-month projections from {result.active_model}."
        "</div>",
        unsafe_allow_html=True,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sales_df["month"],
            y=sales_df["monthly_revenue"],
            mode="lines+markers",
            name="Historical Observed Revenue",
            line=dict(color="#38D9F5", width=3),
            marker=dict(size=6, color="#38D9F5"),
        )
    )

    # Connect last historical point visually without polluting forecast table
    bridge_x = [sales_df["month"].iloc[-1], *result.forecast_df["month"].tolist()]
    bridge_y = [latest_revenue, *result.forecast_df["forecast_revenue"].tolist()]
    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name=f"Future Forecast ({result.active_model})",
            line=dict(color="#A78BFA", width=3, dash="dash"),
            marker=dict(size=7, color="#A78BFA", symbol="diamond"),
        )
    )

    boundary_x = quality.end_month.strftime("%Y-%m-%d")
    fig.add_vline(
        x=boundary_x,
        line_width=1.5,
        line_dash="dot",
        line_color="#94A3B8",
    )
    fig.add_annotation(
        x=boundary_x,
        y=1.04,
        yref="paper",
        text="Forecast Cutoff",
        showarrow=False,
        font=dict(size=10, color="#94A3B8"),
    )

    fig.update_layout(
        title=f"Monthly Revenue: Historical Actuals vs {forecast_horizon}-Month Future Forecast",
        xaxis_title="Month",
        yaxis_title="Revenue (R$)",
        hovermode="x unified",
    )
    fig = style_chart(fig, 420)
    st.plotly_chart(fig, width="stretch", key="future_forecast_chart")

    # Forecast Details Table & Download
    detail_col, meta_col = st.columns([1.4, 1])

    with detail_col:
        st.markdown(
            '<div class="section-heading">Future Forecast Schedule</div>',
            unsafe_allow_html=True,
        )
        display_forecast = result.forecast_df.copy()
        display_forecast["Month"] = pd.to_datetime(display_forecast["month"]).dt.strftime(
            "%B %Y"
        )
        display_forecast["Predicted Revenue (R$)"] = display_forecast[
            "forecast_revenue"
        ].map(lambda val: f"R${val:,.2f}")
        display_forecast["Model"] = display_forecast["model"]
        display_forecast["Series Type"] = display_forecast["data_type"]

        st.dataframe(
            display_forecast[["Month", "Predicted Revenue (R$)", "Model", "Series Type"]],
            hide_index=True,
            width="stretch",
        )

        export_csv = result.to_export_dataframe().to_csv(index=False).encode("utf-8")
        safe_model_slug = result.active_model.lower().replace(" ", "_")
        st.download_button(
            label="Download Forecast CSV",
            data=export_csv,
            file_name=f"marketmind_forecast_{safe_model_slug}_{forecast_horizon}m.csv",
            mime="text/csv",
            key="download_forecast_csv_btn",
        )

    with meta_col:
        st.markdown(
            '<div class="section-heading">Statistical & Dataset Notes</div>',
            unsafe_allow_html=True,
        )
        st.info(result.interval_note)
        st.warning(result.limitations_note)
        for warning_msg in quality.warnings:
            if "Small historical sample" not in warning_msg:
                st.caption(f"Data check: {warning_msg}")


def _render_cv_and_comparison_tab(style_chart: Callable) -> None:
    """Render expanding-window CV, 5-model holdout comparison, and MA baseline check."""
    st.markdown(
        '<div class="section-heading">Expanding-Window Time Series Cross-Validation</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Historical evaluation across 12 expanding-window 1-month-ahead validation folds. "
        "These error metrics drive automatic model recommendation in the Future Forecast tab."
    )

    cv_path = PROCESSED_DIR / "forecast_cross_validation.csv"
    try:
        cv_data = pd.read_csv(cv_path, parse_dates=["Validation Month"])
        required_cv_columns = [
            "Validation Month",
            "Training Months",
            "Model",
            "Actual Revenue",
            "Predicted Revenue",
            "Absolute Error",
        ]
        if not all(col in cv_data.columns for col in required_cv_columns):
            st.error("Cross-validation file has an invalid structure.")
        elif cv_data.dropna(subset=required_cv_columns).empty:
            st.warning("No valid cross-validation records available.")
        else:
            cv_data = cv_data.dropna(subset=required_cv_columns)
            cv_summary = (
                cv_data.groupby("Model")
                .agg(
                    MAE=("Absolute Error", "mean"),
                    RMSE=("Absolute Error", lambda x: np.sqrt(np.mean(x ** 2))),
                    Validation_Folds=("Validation Month", "nunique"),
                )
                .reset_index()
                .sort_values("MAE")
            )

            selection_metric = st.selectbox(
                "Rank Models by Validation Metric",
                ["MAE", "RMSE"],
                key="cv_tab_ranking_metric",
            )
            ranked = cv_summary.sort_values(selection_metric).reset_index(drop=True)
            best_row = ranked.iloc[0]

            st.success(
                f"Lowest CV {selection_metric}: **{best_row['Model']}** "
                f"(R${best_row[selection_metric]:,.2f} across "
                f"{int(best_row['Validation_Folds'])} folds). "
                "Note: Lowest historical error on 24 months does not guarantee future accuracy."
            )

            cv_col1, cv_col2 = st.columns(2)
            with cv_col1:
                cv_mae_fig = px.bar(
                    cv_summary.sort_values("MAE"),
                    x="MAE",
                    y="Model",
                    orientation="h",
                    title="CV Mean Absolute Error (MAE)",
                    labels={"MAE": "MAE (R$)", "Model": "Forecasting Model"},
                    color="MAE",
                    color_continuous_scale=["#38D9F5", "#648BFF"],
                )
                cv_mae_fig.update_layout(coloraxis_showscale=False)
                st.plotly_chart(style_chart(cv_mae_fig), width="stretch", key="cv_mae_chart")

            with cv_col2:
                cv_rmse_fig = px.bar(
                    cv_summary.sort_values("RMSE"),
                    x="RMSE",
                    y="Model",
                    orientation="h",
                    title="CV Root Mean Squared Error (RMSE)",
                    labels={"RMSE": "RMSE (R$)", "Model": "Forecasting Model"},
                    color="RMSE",
                    color_continuous_scale=["#A78BFA", "#648BFF"],
                )
                cv_rmse_fig.update_layout(coloraxis_showscale=False)
                st.plotly_chart(style_chart(cv_rmse_fig), width="stretch", key="cv_rmse_chart")

            cv_display = ranked.copy()
            cv_display.columns = ["Forecasting Model", "MAE (R$)", "RMSE (R$)", "Validation Folds"]
            st.dataframe(cv_display.round(2), hide_index=True, width="stretch")

            st.markdown("#### Fold-by-Fold Actual vs Predicted Revenue")
            selected_cv_model = st.selectbox(
                "Inspect CV Model Folds",
                cv_data["Model"].unique(),
                key="cv_model_selector",
            )
            selected_cv_data = cv_data[cv_data["Model"] == selected_cv_model]
            cv_month_fig = px.line(
                selected_cv_data,
                x="Validation Month",
                y=["Actual Revenue", "Predicted Revenue"],
                markers=True,
                labels={
                    "value": "Revenue (R$)",
                    "Validation Month": "Month",
                    "variable": "Revenue Type",
                },
            )
            st.plotly_chart(
                style_chart(cv_month_fig),
                width="stretch",
                key="cv_monthly_chart",
            )
    except FileNotFoundError:
        st.warning(
            "Cross-validation file not found. Run scripts/evaluate_holt_winters.py first."
        )
    except Exception as cv_error:
        st.error(f"Unable to load cross-validation results: {cv_error}")

    st.divider()
    st.markdown(
        '<div class="section-heading">6-Month Holdout Model Comparison (Mar–Aug 2018)</div>',
        unsafe_allow_html=True,
    )
    comparison_path = PROCESSED_DIR / "forecast_model_comparison.csv"
    try:
        comparison_data = pd.read_csv(comparison_path)
        required_columns = ["Model", "MAE", "RMSE", "MAPE"]
        if not all(col in comparison_data.columns for col in required_columns):
            st.error("Advanced model comparison file has an invalid structure.")
        else:
            comparison_data = comparison_data.dropna(subset=required_columns)
            if comparison_data.empty:
                st.warning("No valid model comparison records available.")
            else:
                best_holdout = comparison_data.loc[comparison_data["MAPE"].idxmin()]
                c1, c2, c3 = st.columns(3)
                c1.metric("HOLDOUT BEST MAE", f"R${best_holdout['MAE']:,.2f}")
                c2.metric("HOLDOUT BEST RMSE", f"R${best_holdout['RMSE']:,.2f}")
                c3.metric(
                    f"HOLDOUT BEST MAPE ({best_holdout['Model']})",
                    f"{best_holdout['MAPE']:.2f}%",
                )

                comp_fig = px.bar(
                    comparison_data,
                    x="Model",
                    y="MAPE",
                    color="Model",
                    text_auto=".2f",
                    title="6-Month Holdout MAPE Comparison",
                    labels={"Model": "Forecasting Method", "MAPE": "MAPE (%)"},
                )
                st.plotly_chart(
                    style_chart(comp_fig),
                    width="stretch",
                    key="holdout_mape_comparison",
                )

                display_metrics = comparison_data.copy()
                display_metrics.columns = ["Forecasting Model", "MAE (R$)", "RMSE (R$)", "MAPE (%)"]
                st.dataframe(display_metrics.round(2), hide_index=True, width="stretch")
    except FileNotFoundError:
        st.warning(
            "Advanced comparison file not found. Run scripts/evaluate_holt_winters.py first."
        )
    except Exception as comparison_error:
        st.error(f"Unable to load advanced model comparison: {comparison_error}")

    st.divider()
    st.markdown(
        '<div class="section-heading">Moving Average vs Naive Baseline Holdout</div>',
        unsafe_allow_html=True,
    )
    evaluation_path = PROCESSED_DIR / "moving_average_evaluation.csv"
    try:
        eval_data = pd.read_csv(evaluation_path, parse_dates=["month"])
        req_eval = ["month", "actual_revenue", "moving_average", "baseline"]
        if not all(col in eval_data.columns for col in req_eval):
            st.error("Model evaluation CSV has an invalid structure.")
        else:
            eval_data = eval_data.dropna(subset=req_eval)
            if eval_data.empty:
                st.warning("No valid model evaluation records available.")
            else:
                actual = eval_data["actual_revenue"].astype(float)
                ma_preds = eval_data["moving_average"].astype(float)
                base_preds = eval_data["baseline"].astype(float)
                ma_m = _calculate_holdout_metrics(actual, ma_preds)
                base_m = _calculate_holdout_metrics(actual, base_preds)

                metrics_df = pd.DataFrame(
                    {
                        "Model": ["Moving Average", "Naive Baseline"],
                        "MAE (R$)": [ma_m[0], base_m[0]],
                        "RMSE (R$)": [ma_m[1], base_m[1]],
                        "MAPE (%)": [ma_m[2], base_m[2]],
                    }
                )
                pred_plot = eval_data.melt(
                    id_vars=["month"],
                    value_vars=["actual_revenue", "moving_average", "baseline"],
                    var_name="series",
                    value_name="revenue",
                )
                pred_plot["series"] = pred_plot["series"].map(
                    {
                        "actual_revenue": "Actual Revenue",
                        "moving_average": "Moving Average",
                        "baseline": "Naive Baseline",
                    }
                )
                pred_fig = px.line(
                    pred_plot,
                    x="month",
                    y="revenue",
                    color="series",
                    markers=True,
                    title="Holdout Actual Revenue vs Moving Average & Naive Baseline",
                )
                pred_fig.update_layout(
                    xaxis_title="Month",
                    yaxis_title="Revenue (R$)",
                    hovermode="x unified",
                )
                st.plotly_chart(
                    style_chart(pred_fig),
                    width="stretch",
                    key="ma_vs_baseline_chart",
                )
                st.dataframe(metrics_df.round(2), hide_index=True, width="stretch")
    except FileNotFoundError:
        st.warning(
            "Model evaluation file not found. Run scripts/evaluate_moving_average.py first."
        )
    except Exception as eval_error:
        st.error(f"Unable to load model evaluation: {eval_error}")


def _render_residuals_and_acf_tab(style_chart: Callable) -> None:
    """Render residual distribution, model bias comparison, and ACF diagnostics."""
    st.markdown(
        '<div class="section-heading">Forecast Residual & Autocorrelation Diagnostics</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Diagnostic inspection on the 6-month holdout period (Mar–Aug 2018). "
        "Sample size (n = 6) is exploratory only."
    )

    residual_path = PROCESSED_DIR / "forecast_residual_analysis.csv"
    residual_metrics_path = PROCESSED_DIR / "residual_summary_metrics.csv"
    acf_path = PROCESSED_DIR / "forecast_acf_analysis.csv"

    try:
        residual_data = pd.read_csv(residual_path, parse_dates=["month"])
        residual_metrics = pd.read_csv(residual_metrics_path)
        acf_data = pd.read_csv(acf_path)

        pred_comp = residual_data[
            ["month", "actual_revenue", "moving_average_predicted"]
        ].melt(id_vars="month", var_name="Revenue Type", value_name="Revenue")
        pred_comp["Revenue Type"] = pred_comp["Revenue Type"].map(
            {
                "actual_revenue": "Actual Revenue",
                "moving_average_predicted": "Moving Average Prediction",
            }
        )
        pred_fig = px.line(
            pred_comp,
            x="month",
            y="Revenue",
            color="Revenue Type",
            markers=True,
            title="Holdout Actual vs Moving Average Predictions",
        )
        pred_fig.update_layout(xaxis_title="Month", yaxis_title="Revenue (R$)")
        st.plotly_chart(
            style_chart(pred_fig, 380),
            width="stretch",
            key="residual_actual_vs_pred",
        )

        col1, col2 = st.columns(2)
        with col1:
            hist_fig = px.histogram(
                residual_data,
                x="moving_average_residual",
                nbins=6,
                title="Moving Average Residual Distribution",
            )
            hist_fig.update_layout(xaxis_title="Residual (R$)", yaxis_title="Frequency")
            st.plotly_chart(
                style_chart(hist_fig, 350),
                width="stretch",
                key="residual_histogram",
            )

        with col2:
            mean_res_fig = px.bar(
                residual_metrics,
                x="Model",
                y="Mean Residual",
                color="Model",
                title="Mean Residual Bias by Model",
            )
            mean_res_fig.update_layout(
                xaxis_title="Forecasting Model",
                yaxis_title="Mean Residual (R$)",
            )
            st.plotly_chart(
                style_chart(mean_res_fig, 350),
                width="stretch",
                key="residual_mean_bar",
            )

        st.markdown("#### Detailed Residual Metrics")
        st.dataframe(residual_metrics.round(2), hide_index=True, width="stretch")

        st.divider()
        st.markdown("#### Residual Autocorrelation (ACF)")
        acf_fig = px.line(
            acf_data[acf_data["Lag"] > 0],
            x="Lag",
            y="Autocorrelation",
            color="Model",
            markers=True,
            title="Residual Autocorrelation by Forecasting Model",
            labels={
                "Lag": "Time Lag (Months)",
                "Autocorrelation": "Autocorrelation",
                "Model": "Forecasting Model",
            },
        )
        acf_fig.add_hline(y=0, line_dash="dash", line_color="gray")
        acf_fig.update_layout(hovermode="x unified")
        st.plotly_chart(
            style_chart(acf_fig, 420),
            key="forecast_residual_acf_chart",
            width="stretch",
        )
        st.caption(
            "Exploratory diagnostic only: ACF is computed from six monthly test "
            "residuals, which is too small for formal statistical inference."
        )
    except FileNotFoundError:
        st.warning(
            "Residual analysis files not found. Run scripts/evaluate_holt_winters.py first."
        )
    except Exception as residual_error:
        st.error(f"Unable to load residual analysis: {residual_error}")


def render_sales_forecasting_page(style_chart: Callable) -> None:
    """Render the complete Sales Forecasting & Evaluation workspace."""
    st.markdown("## Sales Forecasting & Model Intelligence")
    st.caption(
        "Automated expanding-window cross-validation selection connected directly to "
        "configurable future revenue forecasting, with full historical diagnostics."
    )

    try:
        future_tab, cv_tab, residual_tab = st.tabs(
            [
                "Future Revenue Forecast",
                "Cross-Validation & Model Comparison",
                "Residual & ACF Diagnostics",
            ]
        )

        with future_tab:
            _render_future_forecast_tab(style_chart)

        with cv_tab:
            _render_cv_and_comparison_tab(style_chart)

        with residual_tab:
            _render_residuals_and_acf_tab(style_chart)

    except FileNotFoundError:
        st.error(
            "Monthly sales dataset not found. Run scripts/prepare_sales_data.py first."
        )
    except ValueError as validation_error:
        st.error(f"Forecast data validation failed: {validation_error}")
    except Exception as exc:
        st.error(f"Forecasting module error: {exc}")
