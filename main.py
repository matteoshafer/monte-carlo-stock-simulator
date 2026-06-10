"""
Monte Carlo Stock Price Simulator
----------------------------------
Usage:
  python main.py                          # default: AAPL, 1 year, 1000 sims
  python main.py TSLA                     # different ticker
  python main.py TSLA --days 504          # 2 years out
  python main.py TSLA --sims 5000         # more simulations
  python main.py AAPL --vol 0.40          # override volatility to 40%
  python main.py AAPL --drift 0.10        # override annual drift to 10%
"""

import argparse
from simulator import simulate

parser = argparse.ArgumentParser(description="Monte Carlo Stock Price Simulator")
parser.add_argument("ticker", nargs="?", default="AAPL", help="Stock ticker (default: AAPL)")
parser.add_argument("--days", type=int, default=252, help="Trading days to simulate (default: 252 = 1 year)")
parser.add_argument("--sims", type=int, default=1000, help="Number of simulations (default: 1000)")
parser.add_argument("--vol", type=float, default=None, help="Override annual volatility e.g. 0.35 for 35%%")
parser.add_argument("--drift", type=float, default=None, help="Override annual drift/return e.g. 0.10 for 10%%")
parser.add_argument("--history", type=int, default=5, help="Years of historical data to use (default: 5)")

args = parser.parse_args()

simulate(
    ticker=args.ticker,
    days=args.days,
    n_simulations=args.sims,
    mu_override=args.drift,
    sigma_override=args.vol,
    history_years=args.history,
)
