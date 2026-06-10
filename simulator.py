from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional


def fetch_historical_data(ticker: str, years: int = 5) -> pd.Series:
    end = datetime.today()
    start = end - timedelta(days=years * 365)
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data found for ticker '{ticker}'")
    return df["Close"].squeeze()


def compute_params(prices: pd.Series) -> tuple[float, float, float]:
    log_returns = np.log(prices / prices.shift(1)).dropna()
    mu_daily = log_returns.mean()
    sigma_daily = log_returns.std()
    # Annualise
    mu = mu_daily * 252
    sigma = sigma_daily * np.sqrt(252)
    return float(prices.iloc[-1]), mu, sigma


def run_simulations(
    S0: float,
    mu: float,
    sigma: float,
    days: int = 252,
    n_simulations: int = 1000,
    mu_override: float | None = None,
    sigma_override: float | None = None,
) -> np.ndarray:
    if mu_override is not None:
        mu = mu_override
    if sigma_override is not None:
        sigma = sigma_override

    dt = 1 / 252
    # GBM: S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    drift = (mu - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)

    Z = np.random.standard_normal((days, n_simulations))
    log_returns = drift + vol * Z
    # Prepend zeros so path starts at S0
    log_returns = np.vstack([np.zeros(n_simulations), log_returns])
    paths = S0 * np.exp(np.cumsum(log_returns, axis=0))
    return paths  # shape: (days+1, n_simulations)


def compute_probabilities(paths: np.ndarray, S0: float) -> dict:
    final = paths[-1]
    return {
        "mean": float(np.mean(final)),
        "median": float(np.median(final)),
        "p5": float(np.percentile(final, 5)),
        "p25": float(np.percentile(final, 25)),
        "p75": float(np.percentile(final, 75)),
        "p95": float(np.percentile(final, 95)),
        "prob_profit": float(np.mean(final > S0)),
        "prob_up_20": float(np.mean(final > S0 * 1.20)),
        "prob_down_20": float(np.mean(final < S0 * 0.80)),
        "prob_halved": float(np.mean(final < S0 * 0.50)),
        "prob_doubled": float(np.mean(final > S0 * 2.0)),
    }


def plot_results(
    paths: np.ndarray,
    stats: dict,
    ticker: str,
    S0: float,
    days: int,
    mu: float,
    sigma: float,
    historical_prices: pd.Series | None = None,
):
    fig = plt.figure(figsize=(16, 10), facecolor="#0f0f0f")
    fig.suptitle(
        f"Monte Carlo Simulation — {ticker.upper()}",
        color="white", fontsize=18, fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, :])   # full-width: simulation paths
    ax2 = fig.add_subplot(gs[1, 0])   # final price distribution
    ax3 = fig.add_subplot(gs[1, 1])   # probability summary

    _style_ax(ax1)
    _style_ax(ax2)
    ax3.set_facecolor("#1a1a1a")
    ax3.axis("off")

    n_sims = paths.shape[1]
    x = np.arange(paths.shape[0])

    # --- Simulation paths ---
    sample = min(300, n_sims)
    for i in range(sample):
        ax1.plot(x, paths[:, i], alpha=0.06, linewidth=0.6, color="#f59e0b")

    ax1.plot(x, np.percentile(paths, 5, axis=1), color="#ef4444", linewidth=1.5,
             linestyle="--", label="5th / 95th %ile")
    ax1.plot(x, np.percentile(paths, 95, axis=1), color="#ef4444", linewidth=1.5, linestyle="--")
    ax1.plot(x, np.percentile(paths, 50, axis=1), color="white", linewidth=2, label="Median")
    ax1.axhline(S0, color="#6b7280", linewidth=1, linestyle=":", label=f"Start ${S0:.2f}")

    ax1.set_title(f"{n_sims:,} Simulated Paths — {days} Trading Days (~{days//21} months)",
                  color="white", fontsize=12)
    ax1.set_xlabel("Trading Days", color="#9ca3af")
    ax1.set_ylabel("Price (USD)", color="#9ca3af")
    ax1.legend(facecolor="#1a1a1a", edgecolor="#374151", labelcolor="white", fontsize=9)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))

    # --- Final price distribution ---
    final = paths[-1]
    ax2.hist(final, bins=80, color="#f59e0b", alpha=0.8, edgecolor="none")
    ax2.axvline(S0, color="white", linewidth=1.5, linestyle=":", label=f"Start ${S0:.2f}")
    ax2.axvline(stats["median"], color="#34d399", linewidth=1.5, label=f"Median ${stats['median']:.2f}")
    ax2.axvline(stats["p5"], color="#ef4444", linewidth=1, linestyle="--", label=f"5th %ile ${stats['p5']:.2f}")
    ax2.axvline(stats["p95"], color="#ef4444", linewidth=1, linestyle="--", label=f"95th %ile ${stats['p95']:.2f}")

    ax2.set_title("Final Price Distribution", color="white", fontsize=12)
    ax2.set_xlabel("Price (USD)", color="#9ca3af")
    ax2.set_ylabel("Frequency", color="#9ca3af")
    ax2.legend(facecolor="#1a1a1a", edgecolor="#374151", labelcolor="white", fontsize=8)
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))

    # --- Probability table ---
    rows = [
        ("Starting price", f"${S0:.2f}"),
        ("Mean final price", f"${stats['mean']:.2f}"),
        ("Median final price", f"${stats['median']:.2f}"),
        ("5th percentile", f"${stats['p5']:.2f}"),
        ("95th percentile", f"${stats['p95']:.2f}"),
        ("", ""),
        ("Prob. of profit", f"{stats['prob_profit']:.1%}"),
        ("Prob. up >20%", f"{stats['prob_up_20']:.1%}"),
        ("Prob. down >20%", f"{stats['prob_down_20']:.1%}"),
        ("Prob. of doubling", f"{stats['prob_doubled']:.1%}"),
        ("Prob. of halving", f"{stats['prob_halved']:.1%}"),
        ("", ""),
        ("Ann. drift (μ)", f"{mu:.1%}"),
        ("Ann. volatility (σ)", f"{sigma:.1%}"),
    ]

    y_pos = 0.97
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.set_title("Probability Summary", color="white", fontsize=12, pad=12)

    for label, value in rows:
        if not label:
            y_pos -= 0.03
            continue
        color = "#f59e0b" if label.startswith("Prob") else "#e5e7eb"
        ax3.text(0.02, y_pos, label, color="#9ca3af", fontsize=9.5,
                 verticalalignment="top", transform=ax3.transAxes)
        ax3.text(0.98, y_pos, value, color=color, fontsize=9.5, fontweight="bold",
                 verticalalignment="top", horizontalalignment="right", transform=ax3.transAxes)
        y_pos -= 0.065

    plt.savefig(f"{ticker.lower()}_simulation.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
    print(f"\nChart saved to {ticker.lower()}_simulation.png")


def _style_ax(ax):
    ax.set_facecolor("#1a1a1a")
    ax.tick_params(colors="#9ca3af")
    ax.spines[:].set_color("#374151")
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color("#9ca3af")


def simulate(
    ticker: str = "AAPL",
    days: int = 252,
    n_simulations: int = 1000,
    mu_override: float | None = None,
    sigma_override: float | None = None,
    history_years: int = 5,
):
    print(f"\nFetching {history_years}yr history for {ticker.upper()}...")
    prices = fetch_historical_data(ticker, years=history_years)
    S0, mu, sigma = compute_params(prices)

    print(f"  Last price:       ${S0:.2f}")
    print(f"  Ann. drift (μ):   {mu:.2%}")
    print(f"  Ann. volatility:  {sigma:.2%}")
    print(f"\nRunning {n_simulations:,} simulations over {days} trading days...")

    paths = run_simulations(S0, mu, sigma, days, n_simulations, mu_override, sigma_override)
    stats = compute_probabilities(paths, S0)

    print(f"\n{'─'*40}")
    print(f"  Mean final price:   ${stats['mean']:.2f}")
    print(f"  Median final price: ${stats['median']:.2f}")
    print(f"  5th  percentile:    ${stats['p5']:.2f}")
    print(f"  95th percentile:    ${stats['p95']:.2f}")
    print(f"  Prob. of profit:    {stats['prob_profit']:.1%}")
    print(f"  Prob. up >20%:      {stats['prob_up_20']:.1%}")
    print(f"  Prob. down >20%:    {stats['prob_down_20']:.1%}")
    print(f"  Prob. of doubling:  {stats['prob_doubled']:.1%}")
    print(f"{'─'*40}\n")

    plot_results(paths, stats, ticker, S0, days, mu, sigma, prices)
    return paths, stats
