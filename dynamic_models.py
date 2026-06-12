import streamlit as st
import numpy as np
import plotly.express as px
import pandas as pd

from backend_vfi import (
    solve_model1_vfi, simulate_model1, moments_model1, forecast_model1,
    solve_model2_vfi, simulate_model2, moments_model2, forecast_model2,
    solve_model3_vfi, simulate_model3, moments_model3, forecast_model3,
)


def show_dynamic_models():
    st.header("Module III: Intertemporal Optimization")

    st.write(
        "This module explores intertemporal decision-making in macroeconomics, focusing on how households "
        "and firms allocate resources across time. Through three interactive model environments — "
        "Consumption-Savings, Robinson Crusoe Production, and Endogenous Labor — users can examine how "
        "choices about saving, investment, production, consumption, and labor supply shape economic outcomes "
        "under changing assumptions."
    )

    model_choice = st.radio(
        "Choose an Intertemporal Model",
        [
            "Model 1: Consumption-Savings",
            "Model 2: Robinson Crusoe Production Economy",
            "Model 3: Endogenous Labor Supply"
        ],
        horizontal=True
    )

    T_sim = st.slider("Simulation Horizon", 100, 1000, 200)
    seed = st.number_input("Random Seed", value=42)

    def download_dataframe(df, label, filename):
        st.download_button(
            label=label,
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv"
        )

    def flatten_moments(m):
        rows = []
        for key, value in m.items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    rows.append({"Variable": key, "Statistic": subkey, "Value": subvalue})
            else:
                rows.append({"Variable": key, "Statistic": "value", "Value": value})
        return pd.DataFrame(rows)

    def render_moments(m, model_idx):
        st.subheader("Simulated Moments")

        col1, col2, col3, col4 = st.columns(4)

        if model_idx == 1:
            col1.metric("Mean Consumption", f"{m['c']['mean']:.3f}")
            col2.metric("Consumption Variance", f"{m['c']['var']:.4f}")
            col3.metric("Consumption AC1", f"{m['c']['ac1']:.3f}")
            col4.metric("Corr(C, Y)", f"{m['corr_c_y']:.3f}")

            st.info(
                f"Economic Summary: The simulation produces average consumption of {m['c']['mean']:.3f} "
                f"with consumption variance of {m['c']['var']:.4f}. Consumption autocorrelation is "
                f"{m['c']['ac1']:.3f}, meaning current consumption is linked to past consumption over time. "
                f"The correlation between consumption and income is {m['corr_c_y']:.3f}. Since this is below 1, "
                f"consumption is not moving perfectly one-for-one with income. This supports the consumption smoothing idea: "
                f"the household uses savings as a buffer so income shocks do not fully pass through into consumption."
            )

        elif model_idx == 2:
            col1.metric("Mean Output", f"{m['y']['mean']:.3f}")
            col2.metric("Mean Capital", f"{m['k']['mean']:.3f}")
            col3.metric("Output AC1", f"{m['y']['ac1']:.3f}")
            col4.metric("Corr(C, Y)", f"{m['corr_c_y']:.3f}")

            st.info(
                f"Economic Summary: The model generates average output of {m['y']['mean']:.3f} "
                f"and average capital of {m['k']['mean']:.3f}. Output autocorrelation is {m['y']['ac1']:.3f}, "
                f"showing that production is persistent over time. This happens because capital carries forward across periods, "
                f"so investment decisions today affect future output. The correlation between consumption and output is "
                f"{m['corr_c_y']:.3f}, showing how closely household consumption follows changes in production."
            )

        elif model_idx == 3:
            col1.metric("Mean Labor", f"{m['l']['mean']:.3f}")
            col2.metric("Labor Variance", f"{m['l']['var']:.4f}")
            col3.metric("Labor AC1", f"{m['l']['ac1']:.3f}")
            col4.metric("Corr(L, Income)", f"{m.get('corr_l_income', 0):.3f}")

            st.info(
                f"Economic Summary: The household works an average of {m['l']['mean']:.3f} "
                f"with labor variance of {m['l']['var']:.4f}. Labor autocorrelation is {m['l']['ac1']:.3f}, "
                f"which shows whether work decisions persist over time. The correlation between labor and labor income is "
                f"{m.get('corr_l_income', 0):.3f}. A positive value suggests that higher labor income is associated with more work, "
                f"meaning the substitution effect may dominate. A low or negative value would suggest the wealth effect is stronger, "
                f"meaning households choose more leisure as they become better off."
            )

        moments_df = flatten_moments(m)
        download_dataframe(moments_df, "Download Simulated Moments", "dynamic_simulated_moments.csv")

    if "Model 1" in model_choice:
        st.subheader("Model 1: Consumption-Savings")

        t1, t2, t3 = st.tabs(["Setup & Theory", "Dynamics & Moments", "Scenario Forecast"])

        with t1:
            st.markdown("""
            ### Intuition: Saving Against Uncertainty

            This model shows how a household saves when income is uncertain.  
            The main idea is **consumption smoothing**: people want their spending to stay relatively stable even when income changes.

            If income is low today, savings can help protect consumption.  
            If income is high today, the household may save more to prepare for future low-income periods.
            """)

            c1, c2 = st.columns([1, 2])

            with c1:
                beta = st.slider("β Patience", 0.8, 0.99, 0.95)
                sigma = st.slider("σ Risk Aversion", 1.0, 5.0, 2.0)
                r = st.slider("Interest Rate", 0.0, 0.1, 0.04)
                y_low = st.number_input("Low Income", value=1.0)
                y_high = st.number_input("High Income", value=2.0)
                p00 = st.slider("Low-Income Persistence", 0.1, 0.95, 0.8)

            with c2:
                sol = solve_model1_vfi(beta, r, sigma, y_low, y_high, p00, 0.8, 0, 50, 200, 1e-6)

                df_policy = pd.DataFrame({
                    "Assets": sol["a_grid"],
                    "Low Income State": sol["policy_c"][:, 0],
                    "High Income State": sol["policy_c"][:, 1],
                })

                fig = px.line(
                    df_policy,
                    x="Assets",
                    y=["Low Income State", "High Income State"],
                    title="Consumption Policy Function",
                    template="plotly_white"
                )

                st.plotly_chart(fig, use_container_width=True)
                download_dataframe(df_policy, "Download Policy Function Data", "model1_policy_function.csv")

        with t2:
            sim = simulate_model1(sol, T_sim, 0, 0, seed)
            m = moments_model1(sim)
            render_moments(m, 1)

            df_sim = pd.DataFrame(sim)
            df_sim["Time"] = range(T_sim)

            fig = px.line(
                df_sim,
                x="Time",
                y=["c", "y"],
                title="Consumption and Income Over Time",
                template="plotly_white"
            )

            st.plotly_chart(fig, use_container_width=True)
            download_dataframe(df_sim, "Download Simulation Data", "model1_simulation_data.csv")

        with t3:
            st.subheader("Projected Scenario Path")

            horizon = 10
            cols = st.columns(horizon)

            shocks = [
                0 if cols[j].selectbox(f"t+{j+1}", ["Low", "High"], key=f"m1_{j}") == "Low" else 1
                for j in range(horizon)
            ]

            if st.button("Generate Forecast", key="forecast_m1"):
                sim = simulate_model1(sol, T_sim, 0, 0, seed)
                fc = forecast_model1(sol, sim["a"][-1], int(sim["s"][-1]), np.array(shocks))

                df_fc = pd.DataFrame(fc)
                df_fc["Time"] = range(horizon)

                st.plotly_chart(
                    px.line(df_fc, x="Time", y=list(fc.keys()), template="plotly_white"),
                    use_container_width=True
                )

                download_dataframe(df_fc, "Download Forecast Data", "model1_forecast_data.csv")

    elif "Model 2" in model_choice:
        st.subheader("Model 2: Robinson Crusoe Production Economy")

        t1, t2, t3 = st.tabs(["Setup & Theory", "Dynamics & Moments", "Scenario Forecast"])

        with t1:
            st.markdown("""
            ### Intuition: Production, Investment, and Growth

            This model represents a Robinson Crusoe economy where one decision-maker chooses how much to consume today
            and how much capital to carry into the future.

            The core tradeoff is between **current consumption** and **future production**. Investing more today can raise
            tomorrow's capital stock and output, but it requires giving up some consumption in the present.

            Productivity shocks affect how valuable capital is. When productivity is high, the same amount of capital
            produces more output, which changes the incentive to save and invest.
            """)

            c1, c2 = st.columns([1, 2])

            with c1:
                alpha = st.slider("α Capital Share", 0.1, 0.5, 0.33)
                delta = st.slider("δ Depreciation", 0.01, 0.2, 0.1)
                sigma = st.slider("σ Risk Aversion", 1.0, 5.0, 2.0)
                z_low = st.number_input("Low Productivity", value=0.9)
                z_high = st.number_input("High Productivity", value=1.1)

            with c2:
                sol = solve_model2_vfi(0.95, sigma, alpha, delta, z_low, z_high, 0.8, 0.8, 0.1, 50, 200, 1e-6)

                k_grid = sol["k_grid"]

                df_policy = pd.DataFrame({
                    "Capital": k_grid,
                    "Low Productivity": k_grid[sol["policy_k_next_idx"][:, 0]],
                    "High Productivity": k_grid[sol["policy_k_next_idx"][:, 1]],
                })

                fig = px.line(
                    df_policy,
                    x="Capital",
                    y=["Low Productivity", "High Productivity"],
                    title="Investment Policy Function",
                    template="plotly_white"
                )

                st.plotly_chart(fig, use_container_width=True)
                download_dataframe(df_policy, "Download Policy Function Data", "model2_policy_function.csv")

        with t2:
            sim = simulate_model2(sol, T_sim, 1.0, 0, seed)
            m = moments_model2(sim)
            render_moments(m, 2)

            df_sim = pd.DataFrame(sim)
            df_sim["Time"] = range(T_sim)

            fig = px.line(
                df_sim,
                x="Time",
                y=["y", "c", "k"],
                title="Output, Consumption, and Capital Over Time",
                template="plotly_white"
            )

            st.plotly_chart(fig, use_container_width=True)
            download_dataframe(df_sim, "Download Simulation Data", "model2_simulation_data.csv")

        with t3:
            st.subheader("Projected Scenario Path")

            horizon = 10
            cols = st.columns(horizon)

            shocks = [
                0 if cols[j].selectbox(f"t+{j+1}", ["Low", "High"], key=f"m2_{j}") == "Low" else 1
                for j in range(horizon)
            ]

            if st.button("Generate Forecast", key="forecast_m2"):
                sim = simulate_model2(sol, T_sim, 1.0, 0, seed)
                fc = forecast_model2(sol, sim["k"][-1], np.array(shocks))

                df_fc = pd.DataFrame(fc)
                df_fc["Time"] = range(horizon)

                st.plotly_chart(
                    px.line(df_fc, x="Time", y=list(fc.keys()), template="plotly_white"),
                    use_container_width=True
                )

                download_dataframe(df_fc, "Download Forecast Data", "model2_forecast_data.csv")

    elif "Model 3" in model_choice:
        st.subheader("Model 3: Endogenous Labor Supply")

        t1, t2, t3 = st.tabs(["Setup & Theory", "Dynamics & Moments", "Scenario Forecast"])

        with t1:
            st.markdown("""
            ### Intuition: Labor Supply Over Time

            This model allows households to choose how much labor to supply instead of treating labor as fixed.
            Working more raises income and supports higher consumption, but it also reduces leisure.

            The key economic tension is the tradeoff between **consumption** and **leisure**.

            **Substitution effect:** higher wages make work more rewarding, so households may work more.  
            **Wealth effect:** as households become better off, they may prefer more leisure and work less.
            """)

            c1, c2 = st.columns([1, 2])

            with c1:
                phi = st.slider("φ Leisure Preference", 0.1, 10.0, 2.0)
                eta = st.slider("η Labor Disutility", 0.1, 5.0, 1.0)
                sigma = st.slider("σ Wealth Effect", 1.0, 5.0, 2.0)
                w_low = st.number_input("Low Wage", value=1.0)
                w_high = st.number_input("High Wage", value=2.0)

            with c2:
                sol = solve_model3_vfi(0.95, 0.04, sigma, phi, eta, w_low, w_high, 0.8, 0.8, 0, 50, 200, 21, 1e-6)

                df_policy = pd.DataFrame({
                    "Assets": sol["a_grid"],
                    "Low Wage": sol["l_grid"][sol["policy_l_idx"][:, 0]],
                    "High Wage": sol["l_grid"][sol["policy_l_idx"][:, 1]],
                })

                fig = px.line(
                    df_policy,
                    x="Assets",
                    y=["Low Wage", "High Wage"],
                    title="Labor Supply Policy Function",
                    template="plotly_white"
                )

                st.plotly_chart(fig, use_container_width=True)
                download_dataframe(df_policy, "Download Policy Function Data", "model3_policy_function.csv")

        with t2:
            sim = simulate_model3(sol, T_sim, 0, 0, seed)
            m = moments_model3(sim)
            render_moments(m, 3)

            df_sim = pd.DataFrame(sim)
            df_sim["Time"] = range(T_sim)

            fig = px.line(
                df_sim,
                x="Time",
                y=["l", "c", "labor_income"],
                title="Labor, Consumption, and Labor Income Over Time",
                template="plotly_white"
            )

            st.plotly_chart(fig, use_container_width=True)
            download_dataframe(df_sim, "Download Simulation Data", "model3_simulation_data.csv")

        with t3:
            st.subheader("Projected Scenario Path")

            horizon = 10
            cols = st.columns(horizon)

            shocks = [
                0 if cols[j].selectbox(f"t+{j+1}", ["Low", "High"], key=f"m3_{j}") == "Low" else 1
                for j in range(horizon)
            ]

            if st.button("Generate Forecast", key="forecast_m3"):
                sim = simulate_model3(sol, T_sim, 0, 0, seed)
                fc = forecast_model3(sol, sim["a"][-1], np.array(shocks))

                df_fc = pd.DataFrame(fc)
                df_fc["Time"] = range(horizon)

                st.plotly_chart(
                    px.line(df_fc, x="Time", y=list(fc.keys()), template="plotly_white"),
                    
                    use_container_width=True
                )

                download_dataframe(df_fc, "Download Forecast Data", "model3_forecast_data.csv")