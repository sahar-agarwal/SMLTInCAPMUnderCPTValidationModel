import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="SMLT in CAPM under Prospect Theory",
    layout="wide"
)

st.title("Security Market Line under Cumulative Prospect Theory")
st.markdown(
    """
This webpage simulates a one‑period CAPM with Brownian-driven returns, then applies a 
Cumulative Prospect Theory (CPT) distortion to show how the **Security Market Line (SML)** 
behaves under Prospect Theory–style preferences.
"""
)

# Sidebar – parameters
st.sidebar.header("Simulation settings")

n_assets = st.sidebar.slider("Number of risky assets", 5, 40, 15, step=1)
n_sims = st.sidebar.slider("Monte Carlo draws", 500, 10000, 4000, step=500)
dt = st.sidebar.slider("Horizon Δt (in years)", 0.05, 1.0, 0.25, step=0.05)

rf_annual = st.sidebar.slider("Risk‑free rate (annual, %)", 0.0, 8.0, 2.0, step=0.25)
market_rp_annual = st.sidebar.slider("Market risk premium (annual, %)", 1.0, 12.0, 6.0, step=0.5)
market_vol_annual = st.sidebar.slider("Market volatility σ_m (annual, %)", 5.0, 40.0, 15.0, step=1.0)

st.sidebar.header("CPT parameters")

lambda_loss = st.sidebar.slider("Loss aversion λ", 1.0, 3.5, 2.25, step=0.05)
alpha_gain = st.sidebar.slider("Curvature α (gains)", 0.4, 1.0, 0.88, step=0.02)
alpha_loss = st.sidebar.slider("Curvature α (losses)", 0.4, 1.0, 0.88, step=0.02)
gamma_w = st.sidebar.slider("Probability weighting γ", 0.3, 1.2, 0.7, step=0.05)

apply_cpt = st.sidebar.checkbox("Apply CPT distortion", value=True)

st.sidebar.caption(
    "Typical experimental estimates: λ≈2.25, α≈0.88, γ≈0.6–0.8 "
    "(Tversky & Kahneman, 1992)."
)

# Helper functions: CAPM + CPT
def simulate_capm_world(
    n_assets: int,
    n_sims: int,
    dt: float,
    rf_annual: float,
    mkt_rp_annual: float,
    mkt_vol_annual: float,
    seed: int = 123
):
    """
    One‑period CAPM world with a single Brownian market factor.
    Returns:
        betas, mu_capm, sigma_capm, R_matrix, Rm
    """
    rng = np.random.default_rng(seed)

    rf = rf_annual / 100.0
    mkt_rp = mkt_rp_annual / 100.0
    mkt_vol = mkt_vol_annual / 100.0

    # Market factor
    Wm = rng.normal(0.0, np.sqrt(dt), size=n_sims)
    Rm = rf * dt + mkt_rp * dt + mkt_vol * Wm

    # Asset betas (spread around 1)
    betas = np.linspace(0.4, 1.8, n_assets)

    # Idiosyncratic volatilities
    idio_vol = np.abs(rng.normal(0.10, 0.03, size=n_assets))  # annualized

    R = np.zeros((n_sims, n_assets))
    for j in range(n_assets):
        eps_j = rng.normal(0.0, np.sqrt(dt), size=n_sims)
        # CAPM mean: rf + beta * market risk premium
        mu_j = (rf + betas[j] * mkt_rp) * dt
        R[:, j] = mu_j + betas[j] * mkt_vol * Wm + idio_vol[j] * eps_j * np.sqrt(dt)

    mu_capm = R.mean(axis=0)
    sigma_capm = R.std(axis=0)

    return betas, mu_capm, sigma_capm, R, Rm, rf, mkt_rp


def value_function(x: np.ndarray, alpha_gain: float, alpha_loss: float, lam: float):
    """
    S‑shaped CPT value function on changes in wealth.
    """
    v = np.empty_like(x)
    gains = x >= 0
    losses = ~gains
    v[gains] = np.power(x[gains], alpha_gain)
    v[losses] = -lam * np.power(-x[losses], alpha_loss)
    return v


def prob_weight(p: np.ndarray, gamma: float):
    """
    Inverse‑S probability weighting:
        w(p) = p^γ / (p^γ + (1−p)^γ)^(1/γ)
    """
    p = np.clip(p, 1e-10, 1 - 1e-10)
    num = np.power(p, gamma)
    den = np.power(np.power(p, gamma) + np.power(1 - p, gamma), 1.0 / gamma)
    return num / den


def cpt_utility(samples: np.ndarray,
                alpha_gain: float,
                alpha_loss: float,
                lam: float,
                gamma: float):
    """
    Approximate CPT utility for a discrete distribution of returns.
    """
    x = np.sort(samples)
    n = len(x)
    # Empirical CDF
    p = np.arange(1, n + 1, dtype=float) / n
    w = prob_weight(p, gamma)

    # Decision weights (finite difference of weighted CDF)
    pi = np.empty_like(w)
    pi[0] = w[0]
    pi[1:] = w[1:] - w[:-1]
    pi = np.maximum(pi, 0.0)
    pi /= pi.sum() + 1e-12

    v = value_function(x, alpha_gain, alpha_loss, lam)
    return float(np.sum(pi * v))


# Run simulation
betas, mu_capm, sigma_capm, R_assets, Rm, rf, mkt_rp = simulate_capm_world(
    n_assets=n_assets,
    n_sims=n_sims,
    dt=dt,
    rf_annual=rf_annual,
    mkt_rp_annual=market_rp_annual,
    mkt_vol_annual=market_vol_annual,
)

# Theoretical CAPM SML (for comparison)
sml_theory = rf * dt + betas * mkt_rp * dt

# CPT “expected return” proxy: normalize CPT utility to same scale as μ
if apply_cpt:
    cpt_vals = np.array([
        cpt_utility(R_assets[:, j], alpha_gain, alpha_loss, lambda_loss, gamma_w)
        for j in range(n_assets)
    ])

    # Affine rescaling so that CPT values lie on a similar numeric scale as μ
    cpt_min, cpt_max = cpt_vals.min(), cpt_vals.max()
    if cpt_max > cpt_min:
        cpt_scaled = rf * dt + (cpt_vals - cpt_min) / (cpt_max - cpt_min) * (mkt_rp * dt)
    else:
        cpt_scaled = np.full_like(cpt_vals, rf * dt)
else:
    cpt_scaled = mu_capm.copy()

# Layout
col_left, col_right = st.columns(2)

# --- Left: SML plot -------------------------------------------------
with col_left:
    st.subheader("Security Market Line: CAPM vs CPT")

    fig, ax = plt.subplots(figsize=(6, 4))

    # Scatter of realized CAPM expected returns
    ax.scatter(betas, mu_capm, color="tab:blue", label="Simulated CAPM returns")

    # CAPM theoretical line
    ax.plot(
        betas,
        sml_theory,
        color="tab:blue",
        linestyle="--",
        label="Theoretical CAPM SML",
    )

    # CPT version
    if apply_cpt:
        ax.scatter(
            betas,
            cpt_scaled,
            color="tab:red",
            label="CPT‑distorted 'returns'",
            alpha=0.8,
        )
        # Linear regression line for CPT
        coef = np.polyfit(betas, cpt_scaled, 1)
        line_cpt = np.polyval(coef, betas)
        ax.plot(
            betas,
            line_cpt,
            color="tab:red",
            linestyle="-",
            label="Empirical CPT SML",
        )

    ax.set_xlabel("Beta (systematic risk)")
    ax.set_ylabel("Expected return over Δt")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)

# --- Right: Risk–return cloud --------------------------------------
with col_right:
    st.subheader("Mean–variance space")

    fig2, ax2 = plt.subplots(figsize=(6, 4))

    ax2.scatter(sigma_capm, mu_capm, color="tab:blue", label="CAPM assets")
    if apply_cpt:
        ax2.scatter(sigma_capm, cpt_scaled, color="tab:red", label="CPT assets")

    ax2.set_xlabel("Volatility σ (over Δt)")
    ax2.set_ylabel("Expected return over Δt")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    fig2.tight_layout()
    st.pyplot(fig2)

# Linearity diagnostics
st.subheader("Linearity diagnostics for the SML")

def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / (ss_tot + 1e-12)

# CAPM regression
coef_capm = np.polyfit(betas, mu_capm, 1)
pred_capm = np.polyval(coef_capm, betas)
r2_capm = r2(mu_capm, pred_capm)

# CPT regression
coef_cpt = np.polyfit(betas, cpt_scaled, 1)
pred_cpt = np.polyval(coef_cpt, betas)
r2_cpt = r2(cpt_scaled, pred_cpt)

col_a, col_b, col_c = st.columns(3)
col_a.metric("CAPM slope", f"{coef_capm[0]:.4f}")
col_b.metric("CAPM intercept", f"{coef_capm[1]:.4f}")
col_c.metric("CAPM R²", f"{r2_capm:.4f}")

if apply_cpt:
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("CPT slope", f"{coef_cpt[0]:.4f}")
    col_b.metric("CPT intercept", f"{coef_cpt[1]:.4f}")
    col_c.metric("CPT R²", f"{r2_cpt:.4f}")
else:
    st.info("Enable CPT in the sidebar to see the distorted SML regression.")

# Table of assets
st.subheader("Asset‑level summary")

df = pd.DataFrame({
    "Asset": [f"Asset {i+1}" for i in range(n_assets)],
    "Beta": betas,
    "Sigma (Δt)": sigma_capm,
    "μ_CAPM (Δt)": mu_capm,
    "μ_CPT_scaled (Δt)": cpt_scaled,
})
st.dataframe(df, use_container_width=True)
