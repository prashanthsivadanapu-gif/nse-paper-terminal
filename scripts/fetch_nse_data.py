#!/usr/bin/env python3
"""
Fetches delayed NSE live quotes, 3-month daily OHLCV histories, and live market-cap
rankings for India's largest NSE-listed stocks, computes quantitative technical
indicators (EMA-20/50, Wilder RSI-14, MACD, ADX-14, ATR-14, Composite Score 0-100),
and writes data/nse_data.json for the GitHub Pages Paper Trading Terminal.
"""
import datetime as dt
import json
import os
import sys
import numpy as np
import pandas as pd
import yfinance as yf

# Top 65 NSE-listed large-cap candidates; ranked live by market cap to select Top 50
CANDIDATES = [
    ("RELIANCE", "Reliance Industries", "Energy"),
    ("HDFCBANK", "HDFC Bank", "Banking"),
    ("JPL", "Jio Platforms", "Telecom"),
    ("BHARTIARTL", "Bharti Airtel", "Telecom"),
    ("ICICIBANK", "ICICI Bank", "Banking"),
    ("SBIN", "State Bank of India", "Banking"),
    ("TCS", "Tata Consultancy Services", "IT"),
    ("BAJFINANCE", "Bajaj Finance", "NBFC"),
    ("LT", "Larsen & Toubro", "Capital Goods"),
    ("LICI", "LIC of India", "Insurance"),
    ("SUNPHARMA", "Sun Pharmaceutical", "Pharma"),
    ("KOTAKBANK", "Kotak Mahindra Bank", "Banking"),
    ("HINDUNILVR", "Hindustan Unilever", "FMCG"),
    ("INFY", "Infosys", "IT"),
    ("AXISBANK", "Axis Bank", "Banking"),
    ("MARUTI", "Maruti Suzuki", "Auto"),
    ("ADANIPORTS", "Adani Ports & SEZ", "Infrastructure"),
    ("M&M", "Mahindra & Mahindra", "Auto"),
    ("TITAN", "Titan Company", "Consumer Durables"),
    ("HCLTECH", "HCL Technologies", "IT"),
    ("ITC", "ITC", "FMCG"),
    ("ETERNAL", "Eternal (Zomato)", "Consumer Tech"),
    ("HAL", "Hindustan Aeronautics", "Defence"),
    ("ADANIPOWER", "Adani Power", "Power"),
    ("ULTRACEMCO", "UltraTech Cement", "Cement"),
    ("DIVISLAB", "Divi's Laboratories", "Pharma"),
    ("JSWSTEEL", "JSW Steel", "Metals"),
    ("ADANIENT", "Adani Enterprises", "Conglomerate"),
    ("NTPC", "NTPC", "Power"),
    ("BEL", "Bharat Electronics", "Defence"),
    ("BAJAJFINSV", "Bajaj Finserv", "Financial Services"),
    ("BAJAJ-AUTO", "Bajaj Auto", "Auto"),
    ("ONGC", "ONGC", "Oil & Gas"),
    ("NESTLEIND", "Nestle India", "FMCG"),
    ("POWERGRID", "Power Grid Corp", "Power"),
    ("ASIANPAINT", "Asian Paints", "Consumer Durables"),
    ("COALINDIA", "Coal India", "Metals & Mining"),
    ("DMART", "Avenue Supermarts", "Retail"),
    ("HINDZINC", "Hindustan Zinc", "Metals & Mining"),
    ("EICHERMOT", "Eicher Motors", "Auto"),
    ("INDIGO", "InterGlobe Aviation", "Aviation"),
    ("GRASIM", "Grasim Industries", "Cement"),
    ("SHRIRAMFIN", "Shriram Finance", "NBFC"),
    ("TVSMOTOR", "TVS Motor", "Auto"),
    ("HINDALCO", "Hindalco Industries", "Metals & Mining"),
    ("TATASTEEL", "Tata Steel", "Metals & Mining"),
    ("TORNTPHARM", "Torrent Pharma", "Pharma"),
    ("IOC", "Indian Oil Corp", "Oil & Gas"),
    ("DLF", "DLF", "Real Estate"),
    ("WIPRO", "Wipro", "IT"),
    ("ADANIGREEN", "Adani Green Energy", "Power"),
    ("TRENT", "Trent", "Retail"),
    ("VEDL", "Vedanta", "Metals & Mining"),
    ("JIOFIN", "Jio Financial Services", "Financial Services"),
    ("SIEMENS", "Siemens India", "Capital Goods"),
    ("PIDILITIND", "Pidilite Industries", "Chemicals"),
    ("VBL", "Varun Beverages", "FMCG"),
    ("SBILIFE", "SBI Life Insurance", "Insurance"),
    ("HDFCLIFE", "HDFC Life Insurance", "Insurance"),
    ("TECHM", "Tech Mahindra", "IT"),
    ("CIPLA", "Cipla", "Pharma"),
    ("DRREDDY", "Dr. Reddy's Labs", "Pharma"),
    ("APOLLOHOSP", "Apollo Hospitals", "Healthcare"),
    ("MAXHEALTH", "Max Healthcare", "Healthcare"),
    ("TATACONSUM", "Tata Consumer Products", "FMCG"),
]


def wilder_rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff().dropna()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not rsi.empty and pd.notna(rsi.iloc[-1]) else 50.0


def calc_atr_adx(df: pd.DataFrame, period: int = 14):
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    up = h.diff()
    down = -l.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return float(atr.iloc[-1]), float(adx.iloc[-1])


def score_stock(ltp, ema20, ema50, rsi14, macd_hist, ret60, adx14, dist52h, vol_ratio, ret5):
    score = 0.0
    if ltp > ema20: score += 10
    if ltp > ema50: score += 10
    if ema20 > ema50: score += 10
    if 55 <= rsi14 <= 70: score += 20
    elif (50 <= rsi14 < 55) or (70 < rsi14 <= 75): score += 14
    elif (45 <= rsi14 < 50) or (rsi14 > 75): score += 8
    elif rsi14 < 30: score += 10
    else: score += 4
    if macd_hist > 0: score += 5
    score += max(0.0, min(20.0, ((ret60 + 15.0) / 40.0) * 20.0))
    if adx14 >= 20: score += 8
    elif adx14 >= 15: score += 4
    if dist52h >= -8: score += 7
    elif dist52h >= -15: score += 4
    if vol_ratio >= 1.3 and ret5 > 0: score += 10
    elif vol_ratio >= 1.0 and ret5 > 0: score += 6
    elif vol_ratio >= 1.2 and ret5 <= 0: score += 4
    else: score += 2
    return round(score, 2)


def classify_regime(ltp, ema20, ema50, rsi14):
    if ltp > ema20 and ema20 > ema50 and rsi14 > 75:
        return "Overbought Breakout"
    if ltp > ema20 and ema20 > ema50 and 55 <= rsi14 <= 75:
        return "Strong Uptrend"
    if ltp > ema50 and 40 <= rsi14 <= 55:
        return "Uptrend Pullback"
    if rsi14 < 35:
        return "Oversold Bounce"
    if ltp < ema20 and ema20 < ema50 and rsi14 < 45:
        return "Downtrend"
    return "Rangebound"


def main():
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    now_ist = dt.datetime.now(ist).strftime("%d-%b-%Y %H:%M IST")

    # Fetch Nifty 50 benchmark
    nifty_info = {"last": 0.0, "chgPct": 0.0}
    try:
        nh = yf.Ticker("^NSEI").history(period="5d", interval="1d")
        if len(nh) >= 2:
            last_n = float(nh["Close"].iloc[-1])
            prev_n = float(nh["Close"].iloc[-2])
            nifty_info = {"last": round(last_n, 2), "chgPct": round((last_n - prev_n) / prev_n * 100, 2)}
    except Exception as exc:
        print(f"Nifty 50 fetch warning: {exc}", file=sys.stderr)

    rows = []
    for idx, (sym, company, sector) in enumerate(CANDIDATES):
        ticker = yf.Ticker(f"{sym}.NS")
        try:
            df = ticker.history(period="6mo", interval="1d", auto_adjust=True)
            if df is None or len(df) < 20:
                continue
            df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
            closes = df["Close"]
            ltp = float(closes.iloc[-1])
            prev_c = float(closes.iloc[-2]) if len(closes) >= 2 else ltp
            chg_pct = ((ltp - prev_c) / prev_c) * 100 if prev_c > 0 else 0.0

            ema20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
            ema50 = float(closes.ewm(span=min(50, len(closes)), adjust=False).mean().iloc[-1])
            rsi14 = wilder_rsi(closes, 14)
            macd_line = closes.ewm(span=12, adjust=False).mean() - closes.ewm(span=26, adjust=False).mean()
            macd_sig = macd_line.ewm(span=9, adjust=False).mean()
            macd_hist = float((macd_line - macd_sig).iloc[-1])
            atr14, adx14 = calc_atr_adx(df, 14)

            c5 = float(closes.iloc[-6]) if len(closes) >= 6 else float(closes.iloc[0])
            c60 = float(closes.iloc[-61]) if len(closes) >= 61 else float(closes.iloc[0])
            ret5 = (ltp - c5) / c5 * 100
            ret60 = (ltp - c60) / c60 * 100

            high_52w = float(df["High"].max())
            dist52h = (ltp - high_52w) / high_52w * 100 if high_52w > 0 else 0.0
            vol_avg20 = float(df["Volume"].tail(20).mean())
            vol_ratio = float(df["Volume"].iloc[-1]) / vol_avg20 if vol_avg20 > 0 else 1.0

            mcap = 0.0
            try:
                mcap = float(ticker.fast_info.get("marketCap") or 0.0)
            except Exception:
                mcap = 0.0

            sc = score_stock(ltp, ema20, ema50, rsi14, macd_hist, ret60, adx14, dist52h, vol_ratio, ret5)
            reg = classify_regime(ltp, ema20, ema50, rsi14)
            rows.append({
                "symbol": sym, "company": company, "sector": sector,
                "mcap": mcap, "fallback_rank": idx + 1,
                "ltp": round(ltp, 2), "chg_pct": round(chg_pct, 2),
                "ret_60d": round(ret60, 2), "rsi14": round(rsi14, 2),
                "adx14": round(adx14, 2), "atr14": round(atr14, 2),
                "atr_pct": round(atr14 / ltp * 100, 2),
                "ema20": round(ema20, 2), "ema50": round(ema50, 2),
                "score": sc, "regime": reg
            })
        except Exception as exc:
            print(f"Skipped {sym}: {exc}", file=sys.stderr)

    if len(rows) < 20:
        print("Too few stocks fetched; keeping previous data/nse_data.json", file=sys.stderr)
        sys.exit(0)

    # Dynamic Top 50 by live market cap (fallback to candidate order if mcap unavailable)
    rows.sort(key=lambda r: (-r["mcap"], r["fallback_rank"]))
    top50 = rows[:50]
    for rank, r in enumerate(top50, 1):
        r["mcap_rank"] = rank
        r.pop("mcap", None)
        r.pop("fallback_rank", None)

    # Sort final output by composite technical score descending
    top50.sort(key=lambda r: (-r["score"], -r["ret_60d"]))

    payload = {
        "updatedAtIST": now_ist,
        "source": "GitHub Actions 30m NSE Refresh (yfinance .NS OHLCV + Market Cap)",
        "nifty50": nifty_info,
        "universe": top50,
    }
    os.makedirs("data", exist_ok=True)
    with open("data/nse_data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote data/nse_data.json with {len(top50)} stocks at {now_ist}")


if __name__ == "__main__":
    main()
