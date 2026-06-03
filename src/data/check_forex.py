"""
Quick check — forex daily data availability via yfinance.

Run from project root:
    python src/data/check_forex.py
"""

import sys
try:
    import yfinance as yf
except ImportError:
    print("ERROR: pip install yfinance --break-system-packages")
    sys.exit(1)

import pandas as pd

# (ticker, display_name, expected_regime)
PAIRS = [
    ("USDRUB=X", "USD/RUB",  "strong_downtrend (ruble)"),
    ("USDTRY=X", "USD/TRY",  "strong_downtrend (lira)"),
    ("USDARS=X", "USD/ARS",  "strong_downtrend (peso)"),
    ("EURUSD=X", "EUR/USD",  "oscillating/stable"),
    ("USDCHF=X", "USD/CHF",  "stable/safe haven"),
    ("USDBRL=X", "USD/BRL",  "mixed/noisy"),
    ("USDZAR=X", "USD/ZAR",  "mixed/noisy"),
    ("GBPUSD=X", "GBP/USD",  "mixed/volatile"),
    ("USDCNY=X", "USD/CNY",  "managed/slow trend"),
    ("USDJPY=X", "USD/JPY",  "carry trade"),
]

START = "2022-01-01"
END   = "2024-12-31"

print(f"Checking daily forex data: {START} → {END}\n")
print(f"  {'Ticker':<12} {'Name':<12} {'Bars':>6}  {'First':>12}  {'Last':>12}  {'Regime'}")
print(f"  {'-'*80}")

available = []
for ticker, name, regime in PAIRS:
    df = yf.download(ticker, start=START, end=END,
                     interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        print(f"  {ticker:<12} {name:<12} {'✗ no data':>6}")
    else:
        bars  = len(df)
        first = str(df.index[0].date())
        last  = str(df.index[-1].date())
        # Simple trend check: end/start ratio
        close = df["Close"].values.flatten()
        ratio = close[-1] / close[0]
        direction = f"×{ratio:.2f}"
        print(f"  {ticker:<12} {name:<12} {bars:>6}  {first:>12}  {last:>12}"
              f"  {direction:>6}  {regime}")
        available.append((ticker, name, regime, bars))

print(f"\n  Available pairs: {len(available)}/10")
print(f"  Date range: {START} → {END}")
print(f"  ~{int(len(available[0][0]) if available else 0)} trading days"
      f" ≈ {int(750)} bars per pair if full range")