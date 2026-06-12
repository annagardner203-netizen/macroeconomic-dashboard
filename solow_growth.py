import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def show_solow_growth():
    st.header("Module II: Long-Run Growth — The Solow Model")

    st.write(
        "This module provides an interactive simulation environment for exploring the Solow Growth Model "
        "and the long-run determinants of economic growth. Users can adjust key macroeconomic parameters — "
        "including the saving rate, depreciation, population growth, technological progress, and capital share — "
        "to examine how economies evolve over time, transition toward steady state, and compare outcomes to the "
        "Golden Rule level of capital accumulation."
    )

    st.sidebar.markdown("### Solow Parameters")

    s = st.sidebar.slider("Saving Rate (s)", 0.01, 0.80, 0.25, 0.01)
    delta = st.sidebar.slider("Depreciation Rate (δ)", 0.01, 0.20, 0.05, 0.01)
    n = st.sidebar.slider("Population Growth Rate (n)", 0.00, 0.08, 0.01, 0.005)
    g = st.sidebar.slider("Technology Growth Rate (g)", 0.00, 0.08, 0.02, 0.005)
    alpha = st.sidebar.slider("Capital Share (α)", 0.10, 0.70, 0.33, 0.01)

    st.sidebar.markdown("---")
    k0 = st.sidebar.slider("Initial Capital per Effective Worker", 0.10, 20.0, 2.0, 0.10)
    periods = st.sidebar.slider("Simulation Periods", 20, 150, 75, 5)

    shock_option = st.sidebar.checkbox("Simulate sudden destruction of capital")
    shock_period = st.sidebar.slider("Shock Period", 5, periods - 5, 25, 1)
    shock_size = st.sidebar.slider("Capital Lost in Shock", 0.10, 0.90, 0.40, 0.05)

    def f(k):
        return k ** alpha

    def simulate_solow(s_val, delta_val, n_val, g_val, alpha_val, k_initial, total_periods):
        k_path_local = [k_initial]

        for t in range(total_periods):
            current_k = k_path_local[-1]

            if shock_option and t == shock_period:
                current_k = current_k * (1 - shock_size)

            next_k = (s_val * (current_k ** alpha_val) + (1 - delta_val) * current_k) / (
                (1 + n_val) * (1 + g_val)
            )
            k_path_local.append(next_k)

        k_path_local = np.array(k_path_local)
        y_path_local = k_path_local ** alpha_val
        c_path_local = (1 - s_val) * y_path_local
        i_path_local = s_val * y_path_local

        return k_path_local, y_path_local, c_path_local, i_path_local

    break_even = n + g + delta

    k_star = (s / break_even) ** (1 / (1 - alpha))
    y_star = f(k_star)
    c_star = (1 - s) * y_star
    i_star = s * y_star

    k_gold = (alpha / break_even) ** (1 / (1 - alpha))
    s_gold = alpha
    y_gold = f(k_gold)
    c_gold = y_gold - break_even * k_gold

    k_path, y_path, c_path, i_path = simulate_solow(
        s, delta, n, g, alpha, k0, periods
    )

    df = pd.DataFrame({
        "Period": np.arange(len(k_path)),
        "Capital per Effective Worker": k_path,
        "Output per Effective Worker": y_path,
        "Consumption per Effective Worker": c_path,
        "Investment per Effective Worker": i_path
    })

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Steady State",
        "Transition Dynamics",
        "Solow Diagram",
        "Scenario Comparison",
        "Summary & Data"
    ])

    with tab1:
        st.markdown("### 1. Steady-State Results")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Steady-State k*", f"{k_star:.2f}")
        col2.metric("Steady-State y*", f"{y_star:.2f}")
        col3.metric("Steady-State c*", f"{c_star:.2f}")
        col4.metric("Golden Rule s", f"{s_gold:.2f}")

        st.markdown("### Parameter Interpretation")

        st.info(
            f"""
            With the current settings, the economy converges to a steady-state capital level of **{k_star:.2f}**
            per effective worker and steady-state output of **{y_star:.2f}**.

            The saving rate is **{s:.2f}**, while the Golden Rule saving rate is **{s_gold:.2f}**.
            The Golden Rule helps identify the saving rate that maximizes long-run consumption.
            """
        )

    with tab2:
        st.markdown("### 2. Transition Dynamics")

        fig_transition = go.Figure()

        fig_transition.add_trace(go.Scatter(
            x=df["Period"],
            y=df["Capital per Effective Worker"],
            mode="lines",
            name="Capital per Effective Worker (k)"
        ))

        fig_transition.add_trace(go.Scatter(
            x=df["Period"],
            y=df["Output per Effective Worker"],
            mode="lines",
            name="Output per Effective Worker (y)"
        ))

        fig_transition.add_trace(go.Scatter(
            x=df["Period"],
            y=df["Consumption per Effective Worker"],
            mode="lines",
            name="Consumption per Effective Worker (c)"
        ))

        if shock_option:
            fig_transition.add_vline(
                x=shock_period,
                line_dash="dash",
                annotation_text="Capital Destruction Shock",
                annotation_position="top"
            )

        fig_transition.update_layout(
            title="Transition Toward the Steady State",
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(color="#0A1F33"),
            xaxis_title="Period",
            yaxis_title="Value per Effective Worker",
            legend=dict(orientation="h"),
            margin=dict(l=40, r=40, t=60, b=40)
        )

        st.plotly_chart(fig_transition, width="stretch")

        st.caption(
            "This chart shows how capital, output, and consumption move over time as the economy approaches its steady state."
        )

    with tab3:
        st.markdown("### 3. The Solow Diagram")

        k_grid = np.linspace(0.01, max(k_star, k_gold, k0) * 2.2, 300)
        investment_curve = s * f(k_grid)
        break_even_curve = break_even * k_grid

        fig_solow = go.Figure()

        fig_solow.add_trace(go.Scatter(
            x=k_grid,
            y=investment_curve,
            mode="lines",
            name="Actual Investment: s f(k)"
        ))

        fig_solow.add_trace(go.Scatter(
            x=k_grid,
            y=break_even_curve,
            mode="lines",
            name="Break-even Investment: (n + g + δ)k"
        ))

        fig_solow.add_vline(
            x=k_star,
            line_dash="dash",
            annotation_text="k*",
            annotation_position="top"
        )

        fig_solow.add_vline(
            x=k_gold,
            line_dash="dot",
            annotation_text="Golden Rule k",
            annotation_position="top"
        )

        fig_solow.update_layout(
            title="Solow Diagram",
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(color="#0A1F33"),
            xaxis_title="Capital per Effective Worker (k)",
            yaxis_title="Investment / Break-even Investment",
            legend=dict(orientation="h"),
            margin=dict(l=40, r=40, t=60, b=40)
        )

        st.plotly_chart(fig_solow, width="stretch")

        st.markdown("### Golden Rule Consumption")

        s_values = np.linspace(0.01, 0.80, 200)
        k_values = (s_values / break_even) ** (1 / (1 - alpha))
        y_values = k_values ** alpha
        c_values = y_values - break_even * k_values

        fig_gold = go.Figure()

        fig_gold.add_trace(go.Scatter(
            x=s_values,
            y=c_values,
            mode="lines",
            name="Steady-State Consumption"
        ))

        fig_gold.add_vline(
            x=s_gold,
            line_dash="dash",
            annotation_text="Golden Rule s",
            annotation_position="top"
        )

        fig_gold.add_vline(
            x=s,
            line_dash="dot",
            annotation_text="Current s",
            annotation_position="bottom"
        )

        fig_gold.update_layout(
            title="Golden Rule Saving Rate",
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(color="#0A1F33"),
            xaxis_title="Saving Rate (s)",
            yaxis_title="Steady-State Consumption",
            legend=dict(orientation="h"),
            margin=dict(l=40, r=40, t=60, b=40)
        )

        st.plotly_chart(fig_gold, width="stretch")

    with tab4:
        st.markdown("### 4. Scenario Comparison")

        st.write(
            "This section compares the baseline Solow economy to an alternative scenario. "
            "Change one parameter below to see how the steady state and transition path respond."
        )

        comparison_parameter = st.selectbox(
            "Choose one parameter to change in the alternative scenario",
            [
                "Saving Rate",
                "Depreciation Rate",
                "Population Growth Rate",
                "Technology Growth Rate",
                "Capital Share"
            ]
        )

        s_alt = s
        delta_alt = delta
        n_alt = n
        g_alt = g
        alpha_alt = alpha

        if comparison_parameter == "Saving Rate":
            s_alt = st.slider("Alternative Saving Rate", 0.01, 0.80, min(s + 0.10, 0.80), 0.01)

        elif comparison_parameter == "Depreciation Rate":
            delta_alt = st.slider("Alternative Depreciation Rate", 0.01, 0.20, min(delta + 0.03, 0.20), 0.01)

        elif comparison_parameter == "Population Growth Rate":
            n_alt = st.slider("Alternative Population Growth Rate", 0.00, 0.08, min(n + 0.01, 0.08), 0.005)

        elif comparison_parameter == "Technology Growth Rate":
            g_alt = st.slider("Alternative Technology Growth Rate", 0.00, 0.08, min(g + 0.01, 0.08), 0.005)

        elif comparison_parameter == "Capital Share":
            alpha_alt = st.slider("Alternative Capital Share", 0.10, 0.70, min(alpha + 0.05, 0.70), 0.01)

        break_even_alt = n_alt + g_alt + delta_alt

        k_star_alt = (s_alt / break_even_alt) ** (1 / (1 - alpha_alt))
        y_star_alt = k_star_alt ** alpha_alt
        c_star_alt = (1 - s_alt) * y_star_alt
        i_star_alt = s_alt * y_star_alt

        k_path_alt, y_path_alt, c_path_alt, i_path_alt = simulate_solow(
            s_alt, delta_alt, n_alt, g_alt, alpha_alt, k0, periods
        )

        comparison_df = pd.DataFrame({
            "Outcome": [
                "Steady-State Capital k*",
                "Steady-State Output y*",
                "Steady-State Consumption c*",
                "Steady-State Investment i*"
            ],
            "Baseline": [
                k_star,
                y_star,
                c_star,
                i_star
            ],
            "Alternative Scenario": [
                k_star_alt,
                y_star_alt,
                c_star_alt,
                i_star_alt
            ],
            "Difference": [
                k_star_alt - k_star,
                y_star_alt - y_star,
                c_star_alt - c_star,
                i_star_alt - i_star
            ]
        })

        col1, col2, col3 = st.columns(3)
        col1.metric("Baseline y*", f"{y_star:.2f}")
        col2.metric("Alternative y*", f"{y_star_alt:.2f}")
        col3.metric("Change in y*", f"{y_star_alt - y_star:.2f}")

        st.markdown("#### Steady-State Comparison Table")
        st.dataframe(comparison_df.round(4), width="stretch")

        fig_compare_bar = go.Figure()

        fig_compare_bar.add_trace(go.Bar(
            x=comparison_df["Outcome"],
            y=comparison_df["Baseline"],
            name="Baseline"
        ))

        fig_compare_bar.add_trace(go.Bar(
            x=comparison_df["Outcome"],
            y=comparison_df["Alternative Scenario"],
            name="Alternative Scenario"
        ))

        fig_compare_bar.update_layout(
            title="Baseline vs Alternative Steady-State Outcomes",
            barmode="group",
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(color="#0A1F33"),
            xaxis_title="Outcome",
            yaxis_title="Value",
            legend=dict(orientation="h"),
            margin=dict(l=40, r=40, t=60, b=80)
        )

        st.plotly_chart(fig_compare_bar, width="stretch")

        fig_compare_path = go.Figure()

        fig_compare_path.add_trace(go.Scatter(
            x=df["Period"],
            y=df["Output per Effective Worker"],
            mode="lines",
            name="Baseline Output Path"
        ))

        fig_compare_path.add_trace(go.Scatter(
            x=df["Period"],
            y=y_path_alt,
            mode="lines",
            name="Alternative Output Path",
            line=dict(dash="dash")
        ))

        fig_compare_path.add_trace(go.Scatter(
            x=df["Period"],
            y=df["Capital per Effective Worker"],
            mode="lines",
            name="Baseline Capital Path"
        ))

        fig_compare_path.add_trace(go.Scatter(
            x=df["Period"],
            y=k_path_alt,
            mode="lines",
            name="Alternative Capital Path",
            line=dict(dash="dash")
        ))

        if shock_option:
            fig_compare_path.add_vline(
                x=shock_period,
                line_dash="dot",
                annotation_text="Shock",
                annotation_position="top"
            )

        fig_compare_path.update_layout(
            title="Baseline vs Alternative Transition Paths",
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(color="#0A1F33"),
            xaxis_title="Period",
            yaxis_title="Value per Effective Worker",
            legend=dict(orientation="h"),
            margin=dict(l=40, r=40, t=60, b=40)
        )

        st.plotly_chart(fig_compare_path, width="stretch")

        if y_star_alt > y_star:
            comparison_direction = "raises"
        elif y_star_alt < y_star:
            comparison_direction = "lowers"
        else:
            comparison_direction = "does not change"

        st.info(
            f"""
            In this comparison, the alternative scenario changes the **{comparison_parameter.lower()}** while holding
            the other parameters constant. Under the baseline calibration, steady-state output is **{y_star:.2f}**.
            Under the alternative scenario, steady-state output is **{y_star_alt:.2f}**.

            This means the selected change **{comparison_direction}** long-run output per effective worker. The comparison
            helps show the central logic of the Solow model: small differences in saving behavior, depreciation,
            population growth, technology growth, or capital intensity can produce different long-run levels of capital,
            output, and consumption.
            """
        )

        comparison_download_df = pd.DataFrame({
            "Period": df["Period"],
            "Baseline Capital": k_path,
            "Alternative Capital": k_path_alt,
            "Baseline Output": y_path,
            "Alternative Output": y_path_alt,
            "Baseline Consumption": c_path,
            "Alternative Consumption": c_path_alt,
            "Baseline Investment": i_path,
            "Alternative Investment": i_path_alt
        })

        st.download_button(
            "Download Scenario Comparison Data",
            comparison_download_df.to_csv(index=False).encode("utf-8"),
            file_name="solow_scenario_comparison.csv",
            mime="text/csv"
        )

    with tab5:
        st.markdown("### 5. Economic Interpretation")

        if k0 < k_star:
            direction = "below"
            movement = "capital, output, and consumption rise over time as the economy catches up to its steady state"
        elif k0 > k_star:
            direction = "above"
            movement = "capital gradually falls toward the steady state because break-even investment exceeds actual investment"
        else:
            direction = "at"
            movement = "the economy begins at its steady state, so per-effective-worker variables remain stable"

        if s < s_gold:
            golden_rule_text = (
                "The current saving rate is below the Golden Rule level, meaning higher saving could raise "
                "long-run steady-state consumption, although it may reduce consumption in the short run."
            )
        elif s > s_gold:
            golden_rule_text = (
                "The current saving rate is above the Golden Rule level, meaning the economy may be saving too much. "
                "Reducing saving could increase consumption."
            )
        else:
            golden_rule_text = (
                "The current saving rate is approximately equal to the Golden Rule level, so steady-state consumption "
                "is close to its maximum."
            )

        shock_text = ""
        if shock_option:
            shock_text = (
                f"\n\nThe capital destruction shock in period {shock_period} temporarily lowers capital. "
                "After the shock, the economy begins catching back up because capital is scarce, so the marginal product "
                "of capital is relatively high."
            )

        st.info(
            f"""
            The economy starts **{direction}** its steady-state level of capital per effective worker.
            Based on the selected parameters, **{movement}**.

            The steady-state level of capital per effective worker is **{k_star:.2f}**, while the Golden Rule level is
            **{k_gold:.2f}**. {golden_rule_text}

            In this version of the Solow model, population growth and technological progress raise the amount of
            investment needed to keep capital per effective worker constant. Long-run growth in output per worker comes
            from technological progress, not from capital accumulation alone.
            {shock_text}
            """
        )

        st.markdown("### 6. Data Table")

        with st.expander("Preview Simulation Data", expanded=False):
            st.dataframe(df.round(4), width="stretch")

        st.download_button(
            "Download Solow Simulation Data",
            df.to_csv(index=False).encode("utf-8"),
            file_name="solow_growth_simulation.csv",
            mime="text/csv"
        )