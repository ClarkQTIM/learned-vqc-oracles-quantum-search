"""
Quick check — can yfinance fetch hourly data for the Russia/Ukraine window?

Run from project root:
    python src/data/check_hourly.py
"""

import sys
try:
    import yfinance as yf
except ImportError:
    print("ERROR: pip install yfinance --break-system-packages")
    sys.exit(1)

# 2026 Iran War (Operation Epic Fury, Feb 28 2026)
# Winners: energy, defense, gold
# Losers:  airlines, travel, financials
TICKERS = ["XOM", "CVX", "LMT", "RTX", "GLD", "DAL", "UAL", "ABNB", "MAR", "JPM"]
START   = "2026-03-01"
END     = "2026-04-23"

print(f"2026 Iran War event study")
print(f"Checking hourly data availability: {START} → {END}\n")

for ticker in TICKERS:
    df = yf.download(ticker, start=START, end=END,
                     interval="1h", auto_adjust=True, progress=False)
    if df.empty:
        print(f"  {ticker:<6}  ✗  no data returned")
    else:
        print(f"  {ticker:<6}  ✓  {len(df):>4} hourly bars  "
              f"({df.index[0].date()} → {df.index[-1].date()})")