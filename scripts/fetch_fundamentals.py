import json
import os
import sys
from datetime import datetime, timezone, timedelta

import yfinance as yf
import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))

FALLBACK_TOP50 = [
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
    ("NESTLEIND", "Nestlé India", "FMCG"),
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
]


def safe_num(val, scale=1.0, ndigits=2):
    try:
        if val is None or pd.isna(val):
            return None
        return round(float(val) / scale, ndigits)
    except Exception:
        return None


def pick_row(df, candidates):
    if df is None or df.empty:
        return {}
    idx_map = {str(k).strip().lower(): k for k in df.index}
    for name in candidates:
        key = idx_map.get(name.lower())
        if key is not None:
            row = df.loc[key]
            out = {}
            for col in df.columns:
                yr = str(col)[:4]
                v = safe_num(row.get(col), scale=1e7, ndigits=2)  # INR Crores
                if v is not None:
                    out[yr] = v
            if out:
                return out
    return {}


def compute_cf_score(cfo_pat, fcf_margin, roe_pct, debt_eq, fcf_yield, pe, is_fin=False):
    score = 50.0
    # 40% weight on Cash Flows (inordinate importance!)
    if not is_fin:
        if cfo_pat is not None:
            if cfo_pat >= 1.1:
                score += 16
            elif cfo_pat >= 0.85:
                score += 11
            elif cfo_pat >= 0.6:
                score += 4
            else:
                score -= 10
        if fcf_margin is not None:
            if fcf_margin >= 15:
                score += 14
            elif fcf_margin >= 8:
                score += 9
            elif fcf_margin >= 3:
                score += 4
            else:
                score -= 6
        if fcf_yield is not None:
            if fcf_yield >= 4.0:
                score += 10
            elif fcf_yield >= 2.0:
                score += 6
            elif fcf_yield >= 1.0:
                score += 2
            elif fcf_yield < 0:
                score -= 6
    else:
        # Banks/NBFCs/Insurance: CFO is distorted by loan book growth, emphasize ROE & valuation
        if roe_pct is not None:
            score += min(22, max(-8, (roe_pct - 10) * 2.2))

    # 20% Balance Sheet & Returns
    if roe_pct is not None and not is_fin:
        if roe_pct >= 20:
            score += 10
        elif roe_pct >= 14:
            score += 6
        elif roe_pct < 8:
            score -= 6
    if not is_fin and debt_eq is not None:
        if debt_eq <= 0.25:
            score += 8
        elif debt_eq <= 0.8:
            score += 3
        elif debt_eq > 1.5:
            score -= 8

    # 20% Valuation sanity
    if pe is not None and pe > 0:
        if pe <= 18:
            score += 10
        elif pe <= 28:
            score += 5
        elif pe <= 45:
            score += 0
        elif pe > 65:
            score -= 8

    return round(max(10, min(98, score)), 1)


def fetch_one(symbol, company="", sector=""):
    ticker_sym = f"{symbol}.NS"
    tk = yf.Ticker(ticker_sym)
    info = {}
    try:
        info = tk.info or {}
    except Exception:
        info = {}

    fin = pd.DataFrame()
    bs = pd.DataFrame()
    cf = pd.DataFrame()
    try:
        fin = tk.income_stmt
    except Exception:
        pass
    try:
        bs = tk.balance_sheet
    except Exception:
        pass
    try:
        cf = tk.cashflow
    except Exception:
        pass

    years = sorted(
        list({str(c)[:4] for df in (fin, bs, cf) if df is not None and not df.empty for c in df.columns}),
        reverse=True,
    )[:5]

    pnl = {
        "revenue": pick_row(fin, ["Total Revenue", "Operating Revenue"]),
        "ebitda": pick_row(fin, ["EBITDA", "Normalized EBITDA"]),
        "ebit": pick_row(fin, ["EBIT", "Operating Income"]),
        "pat": pick_row(fin, ["Net Income", "Net Income Common Stockholders"]),
    }
    balance = {
        "totalAssets": pick_row(bs, ["Total Assets"]),
        "totalEquity": pick_row(bs, ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"]),
        "totalDebt": pick_row(bs, ["Total Debt", "Long Term Debt"]),
        "cash": pick_row(bs, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"]),
    }
    cashflow = {
        "cfo": pick_row(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]),
        "capex": pick_row(cf, ["Capital Expenditure"]),
        "fcf": pick_row(cf, ["Free Cash Flow"]),
        "dividends": pick_row(cf, ["Cash Dividends Paid"]),
    }

    # Derive FCF if yfinance didn't return it directly
    if not cashflow["fcf"] and cashflow["cfo"]:
        for y, cfo_v in cashflow["cfo"].items():
            cap_v = cashflow["capex"].get(y, 0.0)
            # yfinance CapEx is usually negative
            cashflow["fcf"][y] = round(cfo_v + (cap_v if cap_v < 0 else -cap_v), 2)

    latest_yr = years[0] if years else None
    rev_l = pnl["revenue"].get(latest_yr) if latest_yr else None
    pat_l = pnl["pat"].get(latest_yr) if latest_yr else None
    cfo_l = cashflow["cfo"].get(latest_yr) if latest_yr else None
    fcf_l = cashflow["fcf"].get(latest_yr) if latest_yr else None

    cfo_pat = round(cfo_l / pat_l, 2) if (cfo_l is not None and pat_l and pat_l > 0) else None
    fcf_margin = round(fcf_l / rev_l * 100, 2) if (fcf_l is not None and rev_l and rev_l > 0) else None
    mcap_cr = safe_num(info.get("marketCap"), scale=1e7, ndigits=0)
    fcf_yield = round(fcf_l / mcap_cr * 100, 2) if (fcf_l is not None and mcap_cr and mcap_cr > 0) else None

    ltp = safe_num(info.get("currentPrice") or info.get("regularMarketPrice"))
    pe = safe_num(info.get("trailingPE"))
    pb = safe_num(info.get("priceToBook"))
    ev_ebitda = safe_num(info.get("enterpriseToEbitda"))
    roe = safe_num(info.get("returnOnEquity"), scale=0.01, ndigits=2)
    div_yield = safe_num(info.get("dividendYield"), scale=0.01 if (info.get("dividendYield") or 0) < 0.5 else 1.0, ndigits=2)
    debt_eq = safe_num(info.get("debtToEquity"), scale=100.0, ndigits=2)
    op_margin = safe_num(info.get("operatingMargins"), scale=0.01, ndigits=2)
    rev_growth = safe_num(info.get("revenueGrowth"), scale=0.01, ndigits=2)

    is_fin = any(k in (sector or info.get("sector") or "").lower() for k in ["bank", "nbfc", "financial", "insurance"])
    f_score = compute_cf_score(cfo_pat, fcf_margin, roe, debt_eq, fcf_yield, pe, is_fin=is_fin)

    # Simple transparent Bear/Base/Bull valuation range anchored to live LTP & score
    upside_base = round((f_score - 52) * 0.45 + 6, 1)
    est_base = round(ltp * (1 + upside_base / 100), 1) if ltp else None
    est_bull = round(ltp * (1 + (upside_base + 18) / 100), 1) if ltp else None
    est_bear = round(ltp * (1 + (upside_base - 20) / 100), 1) if ltp else None

    return {
        "symbol": symbol,
        "company": company or info.get("longName") or info.get("shortName") or symbol,
        "sector": sector or info.get("sector") or "Equity",
        "mcapCr": mcap_cr,
        "ltp": ltp,
        "pe": pe,
        "pb": pb,
        "evEbitda": ev_ebitda,
        "roe": roe,
        "debtEq": debt_eq,
        "opMargin": op_margin,
        "revGrowth": rev_growth,
        "divYield": div_yield,
        "cfoPatRatio": cfo_pat,
        "fcfMargin": fcf_margin,
        "fcfYield": fcf_yield,
        "fundamentalScore": f_score,
        "isFinancial": is_fin,
        "estBear": est_bear,
        "estBase": est_base,
        "estBull": est_bull,
        "estUpsidePct": upside_base,
        "years": years,
        "pnl": pnl,
        "balanceSheet": balance,
        "cashFlow": cashflow,
        "synced": bool(years or ltp),
    }


def main():
    custom_sym = (sys.argv[1] if len(sys.argv) > 1 else "").strip().upper()
    now_ist = datetime.now(IST).strftime("%d-%b-%Y %H:%M IST")

    if custom_sym:
        print(f"Fetching custom NSE fundamental profile: {custom_sym}")
        rec = fetch_one(custom_sym)
        os.makedirs("data/fundamentals_custom", exist_ok=True)
        out_path = f"data/fundamentals_custom/{custom_sym}.json"
        payload = {"updatedAtIST": now_ist, "symbol": custom_sym, "data": rec}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote {out_path}")
        return

    # Load dynamic Top 50 universe from data/nse_data.json if present
    universe = FALLBACK_TOP50
    if os.path.exists("data/nse_data.json"):
        try:
            with open("data/nse_data.json", "r", encoding="utf-8") as f:
                nd = json.load(f)
            if isinstance(nd.get("universe"), list) and len(nd["universe"]) >= 20:
                sorted_u = sorted(nd["universe"], key=lambda x: x.get("mcap_rank", 999))
                universe = [(x["symbol"], x.get("company", x["symbol"]), x.get("sector", "Equity")) for x in sorted_u[:50]]
        except Exception as e:
            print(f"Using fallback Top 50 list: {e}", file=sys.stderr)

    records = {}
    for sym, comp, sec in universe:
        try:
            rec = fetch_one(sym, comp, sec)
            records[sym] = rec
            print(f"OK {sym}: score={rec['fundamentalScore']} cfo/pat={rec['cfoPatRatio']} fcfY={rec['fcfYield']}%")
        except Exception as exc:
            print(f"SKIP {sym}: {exc}", file=sys.stderr)

    os.makedirs("data", exist_ok=True)
    payload = {
        "updatedAtIST": now_ist,
        "source": "GitHub Actions Fundamental Refresh (yfinance .NS Multi-Year Statements)",
        "count": len(records),
        "companies": records,
    }
    with open("data/fundamentals_top50.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote data/fundamentals_top50.json ({len(records)} companies) at {now_ist}")


if __name__ == "__main__":
    main()
