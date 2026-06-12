import streamlit as st
import pandas as pd
import numpy as np
import datetime
import plotly.graph_objects as go
import requests
from io import StringIO
from math import erf, sqrt


BASE_FRED_VARS = {
    "Inflation / CPI": "CPIAUCSL",
    "Fed Funds Rate": "FEDFUNDS",
    "10Y Treasury Yield": "DGS10",
    "Real GDP": "GDPC1",
    "Private Investment": "GPDI",
    "Unemployment Rate": "UNRATE",
    "Recession Indicator": "USREC"
}

TRANSFORM_OPTIONS = [
    "Level",
    "MoM % Change",
    "YoY % Change",
    "Log Difference"
]


@st.cache_data
def fetch_fred_series(series_id, start_date):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    response = requests.get(url, timeout=20)
    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))
    df.columns = ["date", series_id]
    df["date"] = pd.to_datetime(df["date"])
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    df = df[df["date"] >= start_date]
    df = df.set_index("date")
    return df


@st.cache_data
def fetch_fred_data(series_ids, start_date):
    data = pd.DataFrame()

    for name, series_id in series_ids.items():
        try:
            df = fetch_fred_series(series_id, start_date)
            df = df.rename(columns={series_id: name})
            data = df if data.empty else data.join(df, how="outer")
        except Exception:
            pass

    if data.empty:
        return pd.DataFrame()

    data = data.resample("ME").last()
    data = data.ffill()
    return data.dropna()


def apply_transformation(series, transform):
    if transform == "MoM % Change":
        return series.pct_change(1) * 100

    if transform == "YoY % Change":
        return series.pct_change(12) * 100

    if transform == "Log Difference":
        if (series.dropna() > 0).all():
            return np.log(series).diff() * 100
        return pd.Series(index=series.index, dtype=float)

    return series


def transformed_label(variable, transform):
    if transform == "Level":
        return variable
    return f"{variable} ({transform})"


def create_analysis_df(raw_data, selections):
    analysis_df = pd.DataFrame(index=raw_data.index)

    for variable, transform in selections:
        label = transformed_label(variable, transform)
        analysis_df[label] = apply_transformation(raw_data[variable], transform)

    if "Recession Indicator" in raw_data.columns:
        analysis_df["Recession Indicator"] = raw_data["Recession Indicator"]

    return analysis_df.dropna()


def plot_dual_axis(df, y1, y2, shade_recessions=True):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df.index,
        y=df[y1],
        name=y1,
        mode="lines",
        yaxis="y1",
        line=dict(width=3)
    ))

    fig.add_trace(go.Scatter(
        x=df.index,
        y=df[y2],
        name=y2,
        mode="lines",
        yaxis="y2",
        line=dict(width=3)
    ))

    if shade_recessions and "Recession Indicator" in df.columns:
        recession_months = df[df["Recession Indicator"] == 1].index

        for date in recession_months:
            fig.add_vrect(
                x0=date,
                x1=date + pd.DateOffset(months=1),
                fillcolor="gray",
                opacity=0.18,
                line_width=0
            )

    fig.update_layout(
        title=f"{y1} and {y2}",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="#0A1F33"),
        xaxis=dict(title="Date"),
        yaxis=dict(title=y1),
        yaxis2=dict(title=y2, overlaying="y", side="right"),
        legend=dict(orientation="h"),
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig


def plot_scatter_trend(df, x_var, y_var):
    scatter_df = df[[x_var, y_var]].dropna()

    x = scatter_df[x_var].values
    y = scatter_df[y_var].values

    slope, intercept = np.polyfit(x, y, 1)
    trend_y = slope * x + intercept

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode="markers",
        name="Data Points"
    ))

    fig.add_trace(go.Scatter(
        x=x,
        y=trend_y,
        mode="lines",
        name="Trend Line",
        line=dict(width=3)
    ))

    fig.update_layout(
        title=f"Relationship Between {x_var} and {y_var}",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="#0A1F33"),
        xaxis=dict(title=x_var),
        yaxis=dict(title=y_var),
        legend=dict(orientation="h"),
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig


def normal_cdf(x):
    return (1 + erf(x / sqrt(2))) / 2


def run_regression(df, dep_var, indep_vars):
    reg_df = df[[dep_var] + indep_vars].dropna()

    y = reg_df[dep_var].values
    X_raw = reg_df[indep_vars].values

    X = np.column_stack([np.ones(len(X_raw)), X_raw])
    beta = np.linalg.pinv(X.T @ X) @ X.T @ y
    y_hat = X @ beta

    residuals = y - y_hat
    n = len(y)
    k = X.shape[1]
    df_resid = n - k

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)

    sigma_squared = ss_res / df_resid
    cov_beta = sigma_squared * np.linalg.pinv(X.T @ X)

    std_errors = np.sqrt(np.diag(cov_beta))
    t_stats = beta / std_errors
    p_values = [2 * (1 - normal_cdf(abs(t))) for t in t_stats]

    ci_lower = beta - 1.96 * std_errors
    ci_upper = beta + 1.96 * std_errors

    results = pd.DataFrame({
        "Variable": ["Intercept"] + indep_vars,
        "Coefficient": beta,
        "Std. Error": std_errors,
        "t-Statistic": t_stats,
        "p-Value": p_values,
        "95% CI Lower": ci_lower,
        "95% CI Upper": ci_upper
    })

    return r_squared, results, reg_df


def show_empirical_data():
    st.header("Module I: Empirical Data Suite")

    st.write(
        "This module serves as the empirical core of the dashboard, providing an interactive "
        "environment for analyzing real-time U.S. macroeconomic data. Users can dynamically "
        "retrieve FRED series, add custom variables, download datasets, apply transformations, "
        "and explore relationships through dual-axis visualizations, trend analysis, and regression modeling. "
        "The tool supports both basic and advanced statistical outputs, helping users move from intuitive "
        "pattern recognition to more rigorous quantitative interpretation."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Live Data",
        "Visualization",
        "Regression Lab",
        "Summary & Downloads"
    ])

    fred_vars = BASE_FRED_VARS.copy()

    if "custom_series" not in st.session_state:
        st.session_state.custom_series = []

    with tab1:
        st.markdown("### 1. Live Data Retrieval")

        with st.expander("Optional: Add Custom FRED Series", expanded=False):
            col_a, col_b = st.columns(2)

            with col_a:
                custom_name = st.text_input(
                    "Custom variable name",
                    placeholder="Example: Mortgage Rate"
                )

            with col_b:
                custom_id = st.text_input(
                    "FRED Series ID",
                    placeholder="Example: MORTGAGE30US"
                )

            if st.button("Add Series"):
                if custom_name and custom_id:
                    st.session_state.custom_series.append(
                        (custom_name, custom_id.upper())
                    )
                    st.success(f"Added {custom_name}")
                else:
                    st.warning("Enter both a name and a FRED ID.")

            if st.session_state.custom_series:
                st.markdown("**Added Series:**")

                for name, fid in st.session_state.custom_series:
                    st.write(f"- {name} ({fid})")

                if st.button("Clear Custom Series"):
                    st.session_state.custom_series = []

        for name, fid in st.session_state.custom_series:
            fred_vars[name] = fid

        col1, col2 = st.columns(2)

        with col1:
            years = st.slider("Lookback Period", 2, 40, 15)

        with col2:
            shade_recessions = st.checkbox("Shade Recessions", value=True)

        start_date = datetime.datetime.today() - datetime.timedelta(days=365 * years)

        raw_data = fetch_fred_data(fred_vars, start_date)

        if raw_data.empty:
            st.error("No data loaded. Check internet connection or FRED Series ID.")
            return

        st.success("Live FRED data loaded successfully.")

        with st.expander("Preview Raw Data", expanded=False):
            st.dataframe(raw_data.tail(20), width="stretch")

    available_vars = [col for col in raw_data.columns if col != "Recession Indicator"]

    with tab2:
        st.markdown("### 2. Processing & Visualization")

        col_v1, col_v2 = st.columns(2)

        with col_v1:
            y1_var = st.selectbox("Left Axis Variable", available_vars, index=0)
            y1_transform = st.selectbox("Left Axis Transformation", TRANSFORM_OPTIONS, index=0)

        with col_v2:
            y2_var = st.selectbox("Right Axis Variable", available_vars, index=1)
            y2_transform = st.selectbox("Right Axis Transformation", TRANSFORM_OPTIONS, index=0)

        y1 = transformed_label(y1_var, y1_transform)
        y2 = transformed_label(y2_var, y2_transform)

        viz_data = create_analysis_df(
            raw_data,
            [(y1_var, y1_transform), (y2_var, y2_transform)]
        )

        fig = plot_dual_axis(viz_data, y1, y2, shade_recessions)
        st.plotly_chart(fig, width="stretch")

        st.caption("Note: Relationships shown are correlations and do not imply causation.")

        st.markdown("### Relationship Analysis")

        scatter_fig = plot_scatter_trend(viz_data, y2, y1)
        st.plotly_chart(scatter_fig, width="stretch")

        st.caption(
            "This scatterplot adds a trend line to show the general relationship between the selected variables."
        )

    with tab3:
        st.markdown("### 3. Regression Lab")

        col_r1, col_r2 = st.columns(2)

        with col_r1:
            dep_var_raw = st.selectbox(
                "Dependent Variable (Y)",
                available_vars,
                index=0
            )
            dep_transform = st.selectbox(
                "Dependent Variable Transformation",
                TRANSFORM_OPTIONS,
                index=0
            )

        with col_r2:
            indep_raw = st.multiselect(
                "Independent Variable(s) (X)",
                [v for v in available_vars if v != dep_var_raw],
                default=[available_vars[1]] if len(available_vars) > 1 else []
            )
            indep_transform = st.selectbox(
                "Independent Variable Transformation",
                TRANSFORM_OPTIONS,
                index=0
            )

        dep_var = transformed_label(dep_var_raw, dep_transform)
        indep_vars = [transformed_label(v, indep_transform) for v in indep_raw]

        regression_selections = [(dep_var_raw, dep_transform)] + [
            (v, indep_transform) for v in indep_raw
        ]

        reg_data = create_analysis_df(raw_data, regression_selections)

        show_advanced_stats = st.checkbox("Show advanced regression statistics", value=False)

        regression_summary_ready = False

        if indep_vars:
            r_squared, results, reg_df = run_regression(reg_data, dep_var, indep_vars)

            st.subheader("Regression Results")

            if show_advanced_stats:
                st.dataframe(results, width="stretch")
            else:
                basic_results = results[["Variable", "Coefficient"]]
                st.dataframe(basic_results, width="stretch")

            col1, col2, col3 = st.columns(3)
            col1.metric("R-Squared", f"{r_squared:.3f}")
            col2.metric("Observations", f"{len(reg_df)}")
            col3.metric("Independent Variables", f"{len(indep_vars)}")

            st.download_button(
                "Download Regression Results",
                results.to_csv(index=False).encode("utf-8"),
                file_name="regression_results.csv",
                mime="text/csv"
            )

            regression_summary_ready = True

        else:
            st.warning("Select at least one independent variable to run the regression.")

    with tab4:
        st.markdown("### 4. AI Economic Summary & Downloads")

        transformed_download = raw_data.copy()

        for col in available_vars:
            transformed_download[f"{col} MoM % Change"] = apply_transformation(raw_data[col], "MoM % Change")
            transformed_download[f"{col} YoY % Change"] = apply_transformation(raw_data[col], "YoY % Change")
            transformed_download[f"{col} Log Difference"] = apply_transformation(raw_data[col], "Log Difference")

        transformed_download = transformed_download.dropna()

        st.markdown("#### Download Data")

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                "Download Raw FRED Data",
                raw_data.to_csv().encode("utf-8"),
                file_name="raw_macro_data.csv",
                mime="text/csv"
            )

        with col2:
            st.download_button(
                "Download Cleaned + Transformed Data",
                transformed_download.to_csv().encode("utf-8"),
                file_name="cleaned_transformed_macro_data.csv",
                mime="text/csv"
            )

        st.markdown("#### Download Selected Variables Only")

        download_options = [col for col in transformed_download.columns if col != "Recession Indicator"]

        selected_download_vars = st.multiselect(
            "Choose variables to include in selected download",
            download_options,
            default=download_options[:2]
        )

        if selected_download_vars:
            selected_download_data = transformed_download[selected_download_vars]

            st.download_button(
                "Download Selected Variables",
                selected_download_data.to_csv().encode("utf-8"),
                file_name="selected_variables_data.csv",
                mime="text/csv"
            )
        else:
            st.warning("Select at least one variable to download.")

        with st.expander("Preview Cleaned + Transformed Data", expanded=False):
            st.dataframe(transformed_download.tail(20), width="stretch")

        st.markdown("### Economic Interpretation")

        try:
            latest_y = viz_data[y1].dropna().iloc[-1]
            latest_x = viz_data[y2].dropna().iloc[-1]

            st.info(
                f"""
                This empirical module analyzes live macroeconomic data over the selected **{years}-year period**.

                The visualization compares **{y1}** and **{y2}**. The latest value of **{y1}** is approximately 
                **{latest_y:.2f}**, while the latest value of **{y2}** is approximately **{latest_x:.2f}**.

                These variables help users evaluate how major macroeconomic indicators move together over time. 
                Because transformations can be applied, the module supports both level-based comparisons and 
                growth-rate-style analysis.

                Economically, the results should be interpreted as evidence of correlation rather than causation.
                """
            )

        except Exception:
            st.info(
                "Use the Visualization tab first to generate a dynamic economic summary."
            )