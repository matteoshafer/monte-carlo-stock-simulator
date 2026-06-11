# Monte Carlo Stock Simulator

Simulate thousands of possible future stock price paths using **Geometric Brownian Motion** — the same model used by quantitative analysts on Wall Street. Given a stock ticker, the simulator fetches real historical data, calculates drift and volatility, then runs thousands of randomized simulations to estimate the probability of different outcomes.

![AAPL Simulation](preview.png)

---

## How It Works

Stock prices are modelled using **Geometric Brownian Motion (GBM)**:

```
S(t + dt) = S(t) × exp( (μ - σ²/2)·dt  +  σ·√dt·Z )
```

| Symbol | Meaning |
|--------|---------|
| `S(t)` | Price at time t |
| `μ` | Annual drift (average return) |
| `σ` | Annual volatility |
| `Z` | Random draw from N(0,1) |

The simulator:
1. Pulls 5 years of daily price history from Yahoo Finance
2. Computes annualised drift `μ` and volatility `σ` from log returns
3. Runs `n` independent GBM simulations forward in time
4. Calculates outcome probabilities from the distribution of final prices

---

## Installation

```bash
git clone https://github.com/matteoshafer/monte-carlo-stock-simulator.git
cd monte-carlo-stock-simulator
pip install -r requirements.txt
```

**Requirements:** Python 3.9+

---

## Usage

```bash
# Default: AAPL, 1 year out, 1000 simulations
python3 main.py

# Different ticker
python3 main.py TSLA

# 2 years out with 5000 simulations
python3 main.py NVDA --days 504 --sims 5000

# Override volatility (e.g. stress-test at 60%)
python3 main.py AAPL --vol 0.60

# Override both drift and volatility
python3 main.py MSFT --drift 0.08 --vol 0.35
```

### All options

| Flag | Default | Description |
|------|---------|-------------|
| `ticker` | `AAPL` | Stock ticker symbol |
| `--days` | `252` | Trading days to simulate (252 = 1 year) |
| `--sims` | `1000` | Number of simulation paths |
| `--vol` | historical | Override annual volatility e.g. `0.40` |
| `--drift` | historical | Override annual drift e.g. `0.10` |
| `--history` | `5` | Years of historical data to fit parameters |

---

## Output

Each run produces:

- **Simulation fan** — every path plotted with the 5th/50th/95th percentile bands
- **Final price distribution** — histogram of where the stock ends up across all simulations
- **Probability summary** — key stats at a glance:

```
Starting price:       $295.63
Mean final price:     $348.52
Median final price:   $335.52
5th  percentile:      $212.90
95th percentile:      $524.46

Prob. of profit:       67.2%
Prob. up  >20%:        41.9%
Prob. down >20%:        9.8%
Prob. of doubling:      1.8%
```

The chart is saved automatically as `<ticker>_simulation.png`.

---

## Tech Stack

- **Python** — core language
- **NumPy** — vectorised GBM simulation
- **Pandas** — return calculation from price history
- **Matplotlib** — visualisation
- **yfinance** — Yahoo Finance historical data

---

## Stretch Goals

- [ ] Portfolio-level simulation (correlate multiple assets)
- [ ] Interactive dashboard (Streamlit)
- [ ] Options pricing using simulated paths
- [ ] Adjustable confidence intervals
