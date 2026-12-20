"""Download the daily data for the Distance to Drift paper.

Stocks          S&P 100 constituents (2025), CRSP daily stock file via WRDS, 2006-2025.
                Prices are a total-return index built from CRSP daily returns (splits and dividends included).
Exchange rates  Federal Reserve H.10 noon buying rates via FRED, 1999-2025.
Crypto          40 crypto-assets traded before 2018, Yahoo Finance, 2018-2025.
Indicators      Eight market indicators from FRED, 2004-2025.

Set WRDS_USERNAME and WRDS_PASSWORD below or as environment variables, then run:
    pip install pandas requests yfinance sqlalchemy psycopg2-binary
    python download_data.py
Output: dd_data/<group>/<name>.csv with columns date, close.
"""
import io
import os

import pandas as pd
import requests
import yfinance as yf
from sqlalchemy import create_engine, text

WRDS_USERNAME = os.getenv("WRDS_USERNAME", "YOUR_WRDS_USERNAME")
WRDS_PASSWORD = os.getenv("WRDS_PASSWORD", "YOUR_WRDS_PASSWORD")

OUT = "dd_data"
WINDOWS = {"stocks": ("2006-01-01", "2025-12-31"), "fx": ("1999-01-01", "2025-12-31"),
           "crypto": ("2018-01-01", "2025-12-31"), "levels": ("2004-01-01", "2025-12-31")}

SP100 = ["AAPL", "ABBV", "ABT", "ACN", "ADBE", "AIG", "AMD", "AMGN", "AMT", "AMZN", "AVGO", "AXP", "BA",
         "BAC", "BK", "BKNG", "BLK", "BMY", "BRK.B", "C", "CAT", "CHTR", "CL", "CMCSA", "COF", "COP", "COST",
         "CRM", "CSCO", "CVS", "CVX", "DE", "DHR", "DIS", "DUK", "EMR", "F", "FDX", "GD", "GE", "GILD", "GM",
         "GOOGL", "GS", "HD", "HON", "IBM", "INTC", "INTU", "ISRG", "JNJ", "JPM", "KHC", "KO", "LIN", "LLY",
         "LMT", "LOW", "MA", "MCD", "MDLZ", "MDT", "MET", "META", "MMM", "MO", "MRK", "MS", "MSFT", "NEE",
         "NFLX", "NKE", "NOW", "NVDA", "ORCL", "PEP", "PFE", "PG", "PLTR", "PM", "PYPL", "QCOM", "RTX",
         "SBUX", "SCHW", "SO", "SPG", "T", "TGT", "TMO", "TMUS", "TSLA", "TXN", "UBER", "UNH", "UNP", "UPS",
         "USB", "V", "VZ", "WFC", "WMT", "XOM"]

FX = {"euro": "DEXUSEU", "japan": "DEXJPUS", "uk": "DEXUSUK", "canada": "DEXCAUS", "switzerland": "DEXSZUS",
      "australia": "DEXUSAL", "new_zealand": "DEXUSNZ", "sweden": "DEXSDUS", "norway": "DEXNOUS",
      "denmark": "DEXDNUS", "mexico": "DEXMXUS", "brazil": "DEXBZUS", "south_korea": "DEXKOUS",
      "india": "DEXINUS", "south_africa": "DEXSFUS", "singapore": "DEXSIUS", "thailand": "DEXTHUS",
      "taiwan": "DEXTAUS", "hong_kong": "DEXHKUS", "china": "DEXCHUS", "malaysia": "DEXMAUS",
      "sri_lanka": "DEXSLUS", "venezuela": "DEXVZUS"}

LEVELS = {"vix": "VIXCLS", "term_10y2y": "T10Y2Y", "term_10y3m": "T10Y3M", "baa_spread": "BAA10Y",
          "aaa_spread": "AAA10Y", "breakeven_5y": "T5YIE", "breakeven_10y": "T10YIE", "real_yield_10y": "DFII10"}

CRYPTO = ["BTC", "ETH", "XRP", "LTC", "BCH", "ADA", "XLM", "XMR", "DASH", "ETC", "ZEC", "DOGE", "TRX",
          "EOS", "NEO", "XTZ", "LINK", "BNB", "BAT", "ZRX", "QTUM", "WAVES", "DCR", "ICX", "XEM", "DGB",
          "SC", "BTG", "KMD", "MANA", "ENJ", "MKR", "IOTA", "LSK", "STEEM", "ZIL", "OMG", "REP", "GNT", "SNT"]


def save(group, name, series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if group != "levels":
        s = s[s > 0]
    if s.empty:
        print(f"  no data for {group}/{name}")
        return
    os.makedirs(os.path.join(OUT, group), exist_ok=True)
    pd.DataFrame({"date": pd.to_datetime(s.index).strftime("%Y-%m-%d"), "close": s.values}).to_csv(
        os.path.join(OUT, group, f"{name}.csv"), index=False)


def crsp_stocks():
    start, end = WINDOWS["stocks"]
    engine = create_engine(f"postgresql://{WRDS_USERNAME}:{WRDS_PASSWORD}"
                           "@wrds-pgdata.wharton.upenn.edu:9737/wrds?sslmode=require")
    names = pd.read_sql(text("SELECT permno, ticker, shrcls, nameenddt FROM crsp.stocknames"), engine)
    for ticker in SP100:
        base, _, cls = ticker.partition(".")
        match = names[(names.ticker == base) & ((names.shrcls == cls) if cls else True)]
        if match.empty:
            print(f"  no CRSP match for {ticker}")
            continue
        permno = int(match.sort_values("nameenddt").permno.iloc[-1])  # most recent holder of the ticker
        ret = pd.read_sql(text("SELECT dlycaldt, dlyret FROM crsp.dsf_v2 WHERE permno = :p "
                               "AND dlycaldt BETWEEN :s AND :e ORDER BY dlycaldt"),
                          engine, params={"p": permno, "s": start, "e": end}, index_col="dlycaldt")["dlyret"]
        save("stocks", ticker.replace(".", "-"), 100 * (1 + ret.dropna()).cumprod())


def yahoo_crypto():
    start, end = WINDOWS["crypto"]
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # yfinance end is exclusive
    close = yf.download([t + "-USD" for t in CRYPTO], start=start, end=end_excl,
                        auto_adjust=True, progress=False)["Close"]
    for t in CRYPTO:
        if t + "-USD" in close:
            save("crypto", t, close[t + "-USD"])
        else:
            print(f"  no data for crypto/{t}")


def fred(group, ids):
    start, end = WINDOWS[group]
    for name, sid in ids.items():
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                         params={"id": sid, "cosd": start, "coed": end}, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        save(group, name, df.set_index(df.columns[0]).iloc[:, 0])


if __name__ == "__main__":
    print("Stocks (CRSP via WRDS)")
    crsp_stocks()
    print("Exchange rates (FRED, H.10)")
    fred("fx", FX)
    print("Crypto-assets (Yahoo Finance)")
    yahoo_crypto()
    print("Market indicators (FRED)")
    fred("levels", LEVELS)
    print("Done.")
