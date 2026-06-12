import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def show_dsge_policy():

    def download_dataframe(df, label, filename):
        st.download_button(
            label=label,
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv"
        )

    def get_model_logic(params, financing="Lump-Sum"):
        n = 8
        P = np.zeros((n, n))

        h = params["h"]
        lam = params["lambda_"]
        phi_b = params["phi_b"]
        theta_p = params["theta_p"]
        psi = params["psi"]
        theta_w = params["theta_w"]

        P[0, 7] = 1.0 + (0.7 * lam) + (0.25 * theta_w) - (0.05 * psi)
        P[0, 0] = 0.5 + (0.3 * h)
        P[1, 0] = 0.2 + (0.6 * lam)
        P[1, 1] = h
        P[2, 0] = 0.45 - (0.05 * psi)
        P[3, 0] = 0.8 + (0.2 * theta_w)
        P[4, 4] = theta_p
        P[4, 0] = (1 - theta_p) * 0.12
        P[5, 4] = 0.5
        P[5, 5] = 0.7
        P[6, 6] = 1.01 - phi_b
        P[6, 7] = 1.0
        P[7, 7] = 0.85

        drag_map = {
            "Lump-Sum": 0.0,
            "Consumption Tax Hikes": -0.12,
            "Labor Tax Hikes": -0.18,
            "Capital Tax Hikes": -0.25,
            "Gov Spending Cuts": -0.08
        }

        P[0, 6] = drag_map.get(financing, 0.0) * phi_b

        return P

    st.header("Module IV: DSGE & Fiscal Policy Lab")

    st.write(
        "This module provides a simplified DSGE-style policy laboratory for exploring how structural frictions "
        "and fiscal rules shape macroeconomic outcomes. Users can adjust household behavior, price and wage "
        "stickiness, capital utilization costs, and debt feedback rules to simulate business cycle dynamics, "
        "evaluate model-generated moments, and compare fiscal stabilization responses."
    )

    st.sidebar.markdown("### DSGE Structural Frictions")

    lam = st.sidebar.slider("Rule-of-Thumb Households λ", 0.0, 0.8, 0.30)
    phi_b = st.sidebar.slider("Debt Feedback φb", 0.0, 0.6, 0.15)
    h = st.sidebar.slider("Habit Formation h", 0.0, 0.9, 0.70)
    theta_p = st.sidebar.slider("Price Stickiness θp", 0.1, 0.95, 0.75)
    psi = st.sidebar.slider("Capital Utilization Cost ψ", 0.1, 5.0, 1.5)
    theta_w = st.sidebar.slider("Wage Stickiness θw", 0.0, 0.95, 0.65)

    params = {
        "lambda_": lam,
        "phi_b": phi_b,
        "h": h,
        "theta_p": theta_p,
        "psi": psi,
        "theta_w": theta_w
    }

    params_df = pd.DataFrame({
        "Parameter": ["λ", "φb", "h", "θp", "ψ", "θw"],
        "Meaning": [
            "Rule-of-thumb household share",
            "Debt-feedback aggressiveness",
            "Habit formation",
            "Price stickiness",
            "Capital utilization cost convexity",
            "Wage stickiness"
        ],
        "Value": [lam, phi_b, h, theta_p, psi, theta_w]
    })

    tab1, tab2, tab3 = st.tabs([
        "Model Fit & Moments",
        "Fiscal Policy Exercises",
        "Equation Sheet"
    ])

    with tab1:
        st.subheader("Model Fit: Unconditional Moments")

        P = get_model_logic(params)

        sim_len = 1000
        sim = np.zeros((sim_len, 8))

        np.random.seed(42)

        for t in range(1, sim_len):
            sim[t] = P @ sim[t - 1] + np.random.normal(0, 0.012, 8)

        df = pd.DataFrame(
            sim,
            columns=["Y", "C", "I", "L", "Pi", "R", "Debt", "Shock"]
        )

        df["Time"] = range(sim_len)

        moments_df = pd.DataFrame({
            "Moment": [
                "Vol(Y)", "Vol(C)", "Vol(I)", "Vol(L)", "Vol(Pi)",
                "Corr(C, Y)", "Corr(I, Y)", "Corr(L, Y)", "AC1(Y)", "AC1(C)"
            ],
            "Value": [
                df["Y"].std() * 100,
                df["C"].std() * 100,
                df["I"].std() * 100,
                df["L"].std() * 100,
                df["Pi"].std() * 100,
                df["C"].corr(df["Y"]),
                df["I"].corr(df["Y"]),
                df["L"].corr(df["Y"]),
                df["Y"].autocorr(),
                df["C"].autocorr()
            ]
        })

        summary_df = pd.DataFrame({
            "Statistic": [
                "Mean Output", "Output Skewness", "Output Kurtosis", "Average Debt",
                "Mean Consumption", "Mean Investment", "Mean Labor", "Mean Inflation"
            ],
            "Value": [
                df["Y"].mean(),
                df["Y"].skew(),
                df["Y"].kurtosis(),
                df["Debt"].mean(),
                df["C"].mean(),
                df["I"].mean(),
                df["L"].mean(),
                df["Pi"].mean()
            ]
        })

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Mean Output", f"{df['Y'].mean():.4f}")
        s2.metric("Output Skewness", f"{df['Y'].skew():.2f}")
        s3.metric("Output Kurtosis", f"{df['Y'].kurtosis():.2f}")
        s4.metric("Average Debt", f"{df['Debt'].mean():.2f}")

        st.markdown("#### 10 Key Simulated Moments")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Vol(Y)", f"{df['Y'].std() * 100:.2f}%")
        c2.metric("Vol(C)", f"{df['C'].std() * 100:.2f}%")
        c3.metric("Vol(I)", f"{df['I'].std() * 100:.2f}%")
        c4.metric("Vol(L)", f"{df['L'].std() * 100:.2f}%")
        c5.metric("Vol(π)", f"{df['Pi'].std() * 100:.2f}%")

        c6, c7, c8, c9, c10 = st.columns(5)
        c6.metric("Corr(C, Y)", f"{df['C'].corr(df['Y']):.2f}")
        c7.metric("Corr(I, Y)", f"{df['I'].corr(df['Y']):.2f}")
        c8.metric("Corr(L, Y)", f"{df['L'].corr(df['Y']):.2f}")
        c9.metric("AC1(Y)", f"{df['Y'].autocorr():.2f}")
        c10.metric("AC1(C)", f"{df['C'].autocorr():.2f}")

        vis_c1, vis_c2 = st.columns(2)

        with vis_c1:
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(x=df["Time"][:120], y=df["Y"][:120], name="Output"))
            fig_ts.add_trace(go.Scatter(x=df["Time"][:120], y=df["C"][:120], name="Consumption"))
            fig_ts.update_layout(
                title="Business Cycle Persistence: Output and Consumption",
                xaxis_title="Time",
                yaxis_title="Deviation from Steady State",
                template="plotly_white"
            )
            st.plotly_chart(fig_ts, use_container_width=True)

            st.info(
                f"AI Graph Summary: Output autocorrelation is {df['Y'].autocorr():.2f}. "
                f"This means shocks are currently "
                f"{'highly persistent' if df['Y'].autocorr() > 0.7 else 'less persistent'} in the simulated economy. "
                f"Consumption and output have a correlation of {df['C'].corr(df['Y']):.2f}, showing how closely household demand follows the business cycle."
            )

        with vis_c2:
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(x=df["Y"], name="Output", nbinsx=50, opacity=0.65))
            fig_dist.add_trace(go.Histogram(x=df["C"], name="Consumption", nbinsx=50, opacity=0.45))
            fig_dist.update_layout(
                title="Distribution of Output and Consumption",
                xaxis_title="Simulated Value",
                yaxis_title="Frequency",
                barmode="overlay",
                template="plotly_white"
            )
            st.plotly_chart(fig_dist, use_container_width=True)

            st.info(
                f"AI Distribution Summary: Output skewness is {df['Y'].skew():.2f} and output kurtosis is {df['Y'].kurtosis():.2f}. "
                f"Skewness shows whether expansions and contractions are balanced, while kurtosis shows whether the simulation produces larger tail events. "
                f"With habit formation set to h={h:.2f}, consumption volatility is {df['C'].std() * 100:.2f}%."
            )

        st.success(
            f"AI Model Fit Summary: With λ={lam:.2f}, h={h:.2f}, θp={theta_p:.2f}, and θw={theta_w:.2f}, "
            f"the model generates output volatility of {df['Y'].std() * 100:.2f}% and consumption volatility of {df['C'].std() * 100:.2f}%. "
            f"The output-consumption correlation is {df['C'].corr(df['Y']):.2f}, meaning consumption "
            f"{'moves closely with output' if df['C'].corr(df['Y']) > 0.75 else 'is somewhat smoothed relative to output'}. "
            f"Debt averages {df['Debt'].mean():.2f}, while output skewness is {df['Y'].skew():.2f}, suggesting the simulated business cycle is "
            f"{'fairly balanced' if abs(df['Y'].skew()) < 0.1 else 'tilted toward deeper downturns' if df['Y'].skew() < 0 else 'tilted toward stronger expansions'}."
        )

        st.markdown("#### Download Model Fit Data")
        d1, d2, d3, d4 = st.columns(4)

        with d1:
            download_dataframe(df, "Download Simulation Data", "dsge_model_fit_simulation.csv")
        with d2:
            download_dataframe(moments_df, "Download 10 Key Moments", "dsge_key_moments.csv")
        with d3:
            download_dataframe(summary_df, "Download Summary Statistics", "dsge_summary_statistics.csv")
        with d4:
            download_dataframe(params_df, "Download Parameters", "dsge_parameters.csv")

    with tab2:
        st.subheader("Fiscal Exercises: Conditional Policy Analysis")

        l_col, r_col = st.columns([1, 2.5])

        with l_col:
            st.markdown("#### Policy Settings")

            shock_type = st.selectbox(
                "Fiscal Shock Type",
                [
                    "Government Consumption Shock",
                    "Government Investment Shock",
                    "Labor Tax Shock",
                    "Capital Tax Shock"
                ]
            )

            rule = st.radio(
                "Debt Stabilization Instrument",
                [
                    "Lump-Sum",
                    "Consumption Tax Hikes",
                    "Labor Tax Hikes",
                    "Capital Tax Hikes",
                    "Gov Spending Cuts"
                ]
            )

            shock_size = st.slider("Shock Size (% of GDP)", 0.25, 3.0, 1.0, 0.25)
            irf_len = st.slider("IRF Horizon", 20, 80, 40)

            st.caption("The model traces how output, consumption, investment, labor, inflation, rates, and debt respond after the selected fiscal shock.")

        P_irf = get_model_logic(params, financing=rule)

        shock_scale = shock_size / 100
        shock_vector = np.zeros(8)

        if shock_type == "Government Consumption Shock":
            shock_vector[7] = shock_scale
        elif shock_type == "Government Investment Shock":
            shock_vector[7] = shock_scale
            P_irf[2, 7] = 0.65
        elif shock_type == "Labor Tax Shock":
            shock_vector[7] = shock_scale
            P_irf[3, 7] = -0.45
            P_irf[0, 7] = P_irf[0, 7] - 0.25
        elif shock_type == "Capital Tax Shock":
            shock_vector[7] = shock_scale
            P_irf[2, 7] = -0.55
            P_irf[0, 7] = P_irf[0, 7] - 0.35

        irf_data = np.zeros((irf_len, 8))
        irf_data[0] = P_irf @ shock_vector

        for t in range(1, irf_len):
            irf_data[t] = P_irf @ irf_data[t - 1]

        irf_df = pd.DataFrame(
            irf_data,
            columns=["Y", "C", "I", "L", "Pi", "R", "Debt", "G"]
        )

        irf_df["Time"] = range(irf_len)

        impact_m = irf_df["Y"].iloc[0] / shock_scale if shock_scale != 0 else np.nan
        cum_m = irf_df["Y"].sum() / irf_df["G"].sum() if irf_df["G"].sum() != 0 else np.nan

        drag_horizon = "No drag detected"
        for i in range(1, len(irf_df)):
            if irf_df["Y"].iloc[i] < 0:
                drag_horizon = f"Quarter {i}"
                break

        multiplier_df = pd.DataFrame({
            "Metric": [
                "Shock Type",
                "Financing Rule",
                "Shock Size Percent of GDP",
                "Impact Multiplier",
                "Cumulative Multiplier",
                "Fiscal Drag Horizon"
            ],
            "Value": [
                shock_type,
                rule,
                shock_size,
                impact_m,
                cum_m,
                drag_horizon
            ]
        })

        with r_col:
            m_c1, m_c2, m_c3 = st.columns(3)
            m_c1.metric("Impact Multiplier", f"{impact_m:.2f}")
            m_c2.metric("Cumulative Multiplier", f"{cum_m:.2f}")
            m_c3.metric("Drag Horizon", drag_horizon)

            fig_irf = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Output Response (%)", "Debt Accumulation (%)")
            )

            fig_irf.add_trace(
                go.Scatter(x=irf_df["Time"], y=irf_df["Y"] * 100, name="Output"),
                row=1,
                col=1
            )

            fig_irf.add_trace(
                go.Scatter(x=irf_df["Time"], y=irf_df["Debt"] * 100, name="Debt"),
                row=1,
                col=2
            )

            fig_irf.update_layout(
                height=380,
                template="plotly_white",
                showlegend=True
            )

            fig_irf.update_xaxes(title_text="Quarter")
            fig_irf.update_yaxes(title_text="Percent Deviation")

            st.plotly_chart(fig_irf, use_container_width=True)

        mechanism_text = {
            "Lump-Sum": "Lump-sum financing is the least distortionary option because it does not directly change private incentives to consume, work, or invest.",
            "Consumption Tax Hikes": "Consumption tax financing reduces household purchasing power and weakens the demand-side channel.",
            "Labor Tax Hikes": "Labor tax financing lowers the after-tax return to working, which can reduce labor supply and output.",
            "Capital Tax Hikes": "Capital tax financing raises the user cost of capital, discouraging investment and weakening future productive capacity.",
            "Gov Spending Cuts": "Spending-cut financing stabilizes debt by reducing government demand, but it also offsets part of the original stimulus."
        }

        st.success(
            f"AI Policy Synthesis: The selected exercise applies a {shock_size:.2f}% of GDP {shock_type.lower()} "
            f"under the {rule} stabilization rule. The impact multiplier is {impact_m:.2f}, meaning output initially changes by "
            f"about {impact_m:.2f}% for each 1% of GDP fiscal shock. The cumulative multiplier is {cum_m:.2f}, which measures the total "
            f"output effect across the full {irf_len}-quarter horizon. The fiscal drag horizon is {drag_horizon}. "
            f"{mechanism_text[rule]} With φb={phi_b:.2f}, the debt-feedback rule is "
            f"{'very aggressive' if phi_b > 0.35 else 'moderate' if phi_b > 0.10 else 'weak'}, so debt stabilization "
            f"{'pulls output back more quickly' if phi_b > 0.35 else 'allows the shock to persist longer'}."
        )

        st.markdown("#### Download Fiscal Policy Data")
        d1, d2, d3 = st.columns(3)

        with d1:
            download_dataframe(irf_df, "Download IRF Data", "dsge_policy_irf_data.csv")
        with d2:
            download_dataframe(multiplier_df, "Download Multipliers", "dsge_policy_multipliers.csv")
        with d3:
            download_dataframe(params_df, "Download Parameters", "dsge_policy_parameters.csv")

    with tab3:
        st.subheader("Equation Sheet")

        st.markdown("""
        This equation sheet explains the simplified DSGE mechanics used in this dashboard. The page is built as a
        teaching-oriented, reduced-form DSGE simulation rather than a full estimated Smets-Wouters model.
        """)

        st.markdown("### 1. State-Space Law of Motion")

        st.latex(r"""
        X_t = P X_{t-1} + \varepsilon_t
        """)

        st.markdown("""
        Where:
        - \(X_t\) is the vector of macroeconomic variables.
        - \(P\) is the transition matrix controlled by the sliders.
        - \(\varepsilon_t\) is a random shock.
        """)

        st.latex(r"""
        X_t =
        \begin{bmatrix}
        Y_t \\
        C_t \\
        I_t \\
        L_t \\
        \pi_t \\
        R_t \\
        B_t \\
        G_t
        \end{bmatrix}
        """)

        st.markdown("### 2. Output Block")

        st.latex(r"""
        Y_t =
        (0.5 + 0.3h)Y_{t-1}
        + \left[1 + 0.7\lambda + 0.25\theta_w - 0.05\psi\right]G_{t-1}
        + \chi_b B_{t-1}
        """)

        st.markdown("""
        Output depends on its own persistence, fiscal demand, wage stickiness, rule-of-thumb households,
        utilization costs, and debt drag.
        """)

        st.markdown("### 3. Consumption Block")

        st.latex(r"""
        C_t = (0.2 + 0.6\lambda)Y_{t-1} + hC_{t-1}
        """)

        st.markdown("""
        Habit formation makes consumption persistent. A higher rule-of-thumb household share makes consumption
        respond more strongly to current income.
        """)

        st.markdown("### 4. Investment Block")

        st.latex(r"""
        I_t = (0.45 - 0.05\psi)Y_{t-1}
        """)

        st.markdown("""
        Investment rises with output, but higher capital utilization costs reduce investment responsiveness.
        """)

        st.markdown("### 5. Labor Block")

        st.latex(r"""
        L_t = (0.8 + 0.2\theta_w)Y_{t-1}
        """)

        st.markdown("""
        Labor demand moves with output. Wage stickiness slows adjustment and creates persistence in labor responses.
        """)

        st.markdown("### 6. Phillips Curve / Inflation Block")

        st.latex(r"""
        \pi_t = \theta_p \pi_{t-1} + (1-\theta_p)(0.12)Y_{t-1}
        """)

        st.markdown("""
        Price stickiness makes inflation persistent. When prices are less sticky, inflation responds more quickly to output.
        """)

        st.markdown("### 7. Monetary Policy Block")

        st.latex(r"""
        R_t = 0.5\pi_{t-1} + 0.7R_{t-1}
        """)

        st.markdown("""
        The interest rate responds to inflation and also has policy-rate smoothing.
        """)

        st.markdown("### 8. Debt Accumulation and Stabilization")

        st.latex(r"""
        B_t = (1.01 - \phi_b)B_{t-1} + G_{t-1}
        """)

        st.markdown("""
        Debt rises after government spending shocks. A higher debt-feedback parameter makes debt stabilize faster.
        """)

        st.markdown("### 9. Fiscal Drag Term")

        st.latex(r"""
        \chi_b =
        \text{drag coefficient} \times \phi_b
        """)

        st.markdown("""
        The debt drag term changes depending on the financing rule:
        """)

        drag_df = pd.DataFrame({
            "Financing Rule": [
                "Lump-Sum",
                "Consumption Tax Hikes",
                "Labor Tax Hikes",
                "Capital Tax Hikes",
                "Gov Spending Cuts"
            ],
            "Drag Coefficient": [
                0.00,
                -0.12,
                -0.18,
                -0.25,
                -0.08
            ],
            "Interpretation": [
                "Least distortionary",
                "Reduces household demand",
                "Weakens labor supply",
                "Discourages investment",
                "Offsets the original spending impulse"
            ]
        })

        st.dataframe(drag_df, use_container_width=True)

        st.markdown("### 10. Fiscal Multipliers")

        st.latex(r"""
        \text{Impact Multiplier}
        =
        \frac{\Delta Y_0}{\Delta G_0}
        """)

        st.latex(r"""
        \text{Cumulative Multiplier}
        =
        \frac{\sum_{t=0}^{T}\Delta Y_t}
        {\sum_{t=0}^{T}\Delta G_t}
        """)

        st.markdown("""
        The impact multiplier measures the immediate output response. The cumulative multiplier measures the
        total output gain over the full IRF horizon.
        """)

        equation_df = pd.DataFrame({
            "Equation": [
                "State-space law of motion",
                "Output block",
                "Consumption block",
                "Investment block",
                "Labor block",
                "Phillips curve",
                "Policy rule",
                "Debt accumulation",
                "Impact multiplier",
                "Cumulative multiplier"
            ],
            "Formula": [
                "X_t = P X_{t-1} + epsilon_t",
                "Y_t = (0.5 + 0.3h)Y_{t-1} + [1 + 0.7lambda + 0.25theta_w - 0.05psi]G_{t-1} + chi_b B_{t-1}",
                "C_t = (0.2 + 0.6lambda)Y_{t-1} + hC_{t-1}",
                "I_t = (0.45 - 0.05psi)Y_{t-1}",
                "L_t = (0.8 + 0.2theta_w)Y_{t-1}",
                "pi_t = theta_p pi_{t-1} + (1 - theta_p)(0.12)Y_{t-1}",
                "R_t = 0.5pi_{t-1} + 0.7R_{t-1}",
                "B_t = (1.01 - phi_b)B_{t-1} + G_{t-1}",
                "Impact Multiplier = Delta Y_0 / Delta G_0",
                "Cumulative Multiplier = sum Delta Y_t / sum Delta G_t"
            ]
        })

        st.markdown("#### Download Equation Sheet")
        d1, d2 = st.columns(2)

        with d1:
            download_dataframe(equation_df, "Download Equation Sheet", "dsge_equation_sheet.csv")
        with d2:
            download_dataframe(drag_df, "Download Financing Rule Table", "dsge_financing_rules.csv")