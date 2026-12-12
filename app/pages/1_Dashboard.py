"""Dashboard: bankroll paths, confidence funnel, sample size and risk of ruin for a chosen mu and sigma."""
import pathlib
import sys

import numpy as np
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from sol.engine.adjust import n_required  # noqa: E402

st.title("Dashboard")
c1, c2 = st.columns(2)
mu100 = c1.slider("True win rate μ (bb/100)", -20.0, 30.0, 8.0, 0.5)
sigma = c2.slider("Standard deviation σ (bb per hand)", 2.0, 20.0, 9.0, 0.5)
n = c1.slider("Number of hands", 1_000, 500_000, 100_000, 1_000)
bankroll = c2.slider("Bankroll B (bb)", 10, 5_000, 1_000, 10)
mu = mu100 / 100

m1, m2 = st.columns(2)
if mu > 0:
    m1.metric("Hands for 80% power (α = 0.05, one-sided)", f"{n_required(mu, sigma):,.0f}")
    m2.metric("Risk of ruin, exp(−2μB/σ²)", f"{np.exp(-2 * mu * bankroll / sigma**2):.1%}")
else:
    m1.metric("Hands for 80% power", "∞ (μ ≤ 0)")
    m2.metric("Risk of ruin", "100%")

# (a) 20 bankroll paths with normal increments, sampled at 500 checkpoints (exact for normal steps)
rng = np.random.default_rng(0)
steps = np.linspace(0, n, 501).astype(int)
dt = np.diff(steps)
paths = bankroll + np.concatenate([np.zeros((20, 1)),
                                   np.cumsum(rng.normal(mu * dt, sigma * np.sqrt(dt), (20, len(dt))), axis=1)], axis=1)
fig = go.Figure()
for p in paths:
    fig.add_trace(go.Scatter(x=steps, y=p, mode="lines", line=dict(width=1), opacity=0.6, showlegend=False))
fig.add_trace(go.Scatter(x=steps, y=bankroll + mu * steps, mode="lines", name="expected",
                         line=dict(color="black", dash="dash")))
fig.add_hline(y=0, line_color="red", annotation_text="ruin")
fig.update_layout(title="20 simulated bankrolls", xaxis_title="hands", yaxis_title="bankroll (bb)", height=380)
st.plotly_chart(fig, use_container_width=True)

# (b) 95% confidence funnel for the observed win rate
ns = np.logspace(2, np.log10(max(n, 1_000)), 200)
half = 1.96 * sigma / np.sqrt(ns) * 100
fig = go.Figure([
    go.Scatter(x=ns, y=mu100 + half, mode="lines", line=dict(width=0), showlegend=False),
    go.Scatter(x=ns, y=mu100 - half, mode="lines", fill="tonexty", line=dict(width=0), name="95% range of observed win rate"),
    go.Scatter(x=ns, y=np.full_like(ns, mu100), mode="lines", name="true μ", line=dict(color="black")),
])
fig.add_hline(y=0, line_color="red", line_dash="dot")
fig.update_layout(title="How far the observed win rate can stray from the truth", xaxis_type="log",
                  xaxis_title="hands", yaxis_title="win rate (bb/100)", height=380)
st.plotly_chart(fig, use_container_width=True)
st.caption("Normal increments are used for speed; real poker results have heavier tails.")
