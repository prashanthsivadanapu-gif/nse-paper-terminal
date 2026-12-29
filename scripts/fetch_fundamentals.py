import csv
import io
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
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


def pick_row(df, candidates, scale=1e7, ndigits=2):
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
                v = safe_num(row.get(col), scale=scale, ndigits=ndigits)
                if v is not None:
                    out[yr] = v
            if out:
                return out
    return {}


def pct_cagr(series_dict, years_asc):
    if not series_dict or len(years_asc) < 2:
        return None
    vals = [(y, series_dict.get(y)) for y in years_asc if series_dict.get(y) is not None]
    if len(vals) < 2:
        return None
    y0, v0 = vals[0]
    y1, v1 = vals[-1]
    n = max(1, int(y1) - int(y0))
    if v0 <= 0 or v1 <= 0:
        return None
    return round(((v1 / v0) ** (1.0 / n) - 1.0) * 100.0, 2)


def pct_yoy(series_dict, years_asc):
    if not series_dict or len(years_asc) < 2:
        return None
    vals = [series_dict.get(y) for y in years_asc if series_dict.get(y) is not None]
    if len(vals) < 2:
        return None
    prev, curr = vals[-2], vals[-1]
    if prev is None or prev == 0 or curr is None:
        return None
    return round((curr - prev) / abs(prev) * 100.0, 2)


def compute_balanced_score(
    rev_cagr, rev_yoy, pat_cagr, pat_yoy, margin_delta,
    cfo_pat, fcf_margin, fcf_yield,
    roe_pct, debt_eq, pe, forward_pe, div_yield,
    is_fin=False
):
    """
    Balanced Shareholder-Return Score (100 pts max):
      - Growth & Positive Delta:   35 pts  (Rewards real expansion & accelerating momentum)
      - Cash Flow Quality:         25 pts  (Real earnings backing, cannot carry stagnant firms alone)
      - Returns & Balance Sheet:   20 pts  (ROE + leverage sanity)
      - Valuation vs Growth (PEG): 20 pts  (Penalizes high P/E on low growth!)
    """
    # 1. Growth & Positive Delta (0..35)
    g_score = 12.0
    eff_rev_g = rev_yoy if rev_yoy is not None else rev_cagr
    eff_pat_g = pat_yoy if pat_yoy is not None else pat_cagr
    if eff_rev_g is not None:
        if eff_rev_g >= 20:
            g_score += 9
        elif eff_rev_g >= 14:
            g_score += 6.5
        elif eff_rev_g >= 9:
            g_score += 3
        elif eff_rev_g >= 4:
            g_score -= 1
        else:
            g_score -= 6
    if eff_pat_g is not None:
        if eff_pat_g >= 22:
            g_score += 9
        elif eff_pat_g >= 15:
            g_score += 6
        elif eff_pat_g >= 10:
            g_score += 2.5
        elif eff_pat_g >= 4:
            g_score -= 1.5
        else:
            g_score -= 6
    # Positive / negative momentum delta (acceleration vs multi-year trend)
    if rev_yoy is not None and rev_cagr is not None:
        delta = rev_yoy - rev_cagr
        if delta >= 4:
            g_score += 3.5
        elif delta >= 1.5:
            g_score += 1.5
        elif delta <= -4:
            g_score -= 3.5
    if margin_delta is not None:
        if margin_delta >= 1.5:
            g_score += 2.5
        elif margin_delta >= 0.3:
            g_score += 1.0
        elif margin_delta <= -1.5:
            g_score -= 2.5
    g_score = round(max(0.0, min(35.0, g_score)), 1)

    # 2. Cash Flow Quality (0..25)
    cf_score = 12.5
    if not is_fin:
        if cfo_pat is not None:
            if cfo_pat >= 1.05:
                cf_score += 5.5
            elif cfo_pat >= 0.85:
                cf_score += 3.5
            elif cfo_pat >= 0.6:
                cf_score += 0.5
            else:
                cf_score -= 5.0
        if fcf_margin is not None:
            if fcf_margin >= 15:
                cf_score += 4.0
            elif fcf_margin >= 8:
                cf_score += 2.5
            elif fcf_margin >= 2:
                cf_score += 0.5
            else:
                cf_score -= 3.5
        if fcf_yield is not None:
            if fcf_yield >= 4.0:
                cf_score += 3.0
            elif fcf_yield >= 2.0:
                cf_score += 1.5
            elif fcf_yield < 0:
                cf_score -= 2.5
    else:
        # Banks/NBFCs/Insurance: substitute capital-efficiency & ROE stability proxy
        if roe_pct is not None:
            cf_score = 12.5 + min(10.0, max(-6.0, (roe_pct - 12.0) * 1.3))
    cf_score = round(max(0.0, min(25.0, cf_score)), 1)

    # 3. Returns & Balance Sheet (0..20)
    bs_score = 10.0
    if roe_pct is not None:
        if roe_pct >= 20:
            bs_score += 6.0
        elif roe_pct >= 15:
            bs_score += 4.0
        elif roe_pct >= 11:
            bs_score += 1.5
        else:
            bs_score -= 3.5
    if not is_fin and debt_eq is not None:
        if debt_eq <= 0.25:
            bs_score += 4.0
        elif debt_eq <= 0.7:
            bs_score += 1.5
        elif debt_eq > 1.5:
            bs_score -= 4.5
    elif is_fin:
        bs_score += 2.0  # neutral baseline for leverage-model lenders
    bs_score = round(max(0.0, min(20.0, bs_score)), 1)

    # 4. Valuation vs Growth / PEG Sanity (0..20)
    v_score = 10.0
    use_pe = forward_pe if (forward_pe and forward_pe > 0) else pe
    ref_growth = None
    if eff_pat_g is not None and eff_rev_g is not None:
        ref_growth = max(2.0, (eff_pat_g * 0.6 + eff_rev_g * 0.4))
    elif eff_pat_g is not None:
        ref_growth = max(2.0, eff_pat_g)
    elif eff_rev_g is not None:
        ref_growth = max(2.0, eff_rev_g)

    if use_pe is not None and use_pe > 0:
        if ref_growth is not None:
            peg = use_pe / max(3.0, ref_growth)
            if peg <= 1.2:
                v_score += 9.0
            elif peg <= 1.8:
                v_score += 5.5
            elif peg <= 2.5:
                v_score += 1.5
            elif peg <= 3.5:
                v_score -= 3.5
            else:
                v_score -= 7.5
        else:
            if use_pe <= 18:
                v_score += 6.0
            elif use_pe <= 28:
                v_score += 2.0
            elif use_pe > 45:
                v_score -= 4.0
    if div_yield is not None and div_yield >= 2.5:
        v_score += 1.5
    v_score = round(max(0.0, min(20.0, v_score)), 1)

    total = round(max(10.0, min(98.0, g_score + cf_score + bs_score + v_score)), 1)
    breakdown = {
        "growthDelta": g_score,
        "cashFlow": cf_score,
        "balanceSheet": bs_score,
        "valuation": v_score,
    }
    return total, breakdown



def extract_quarterly_financials(ticker):
    """Extract latest 6 quarters of P&L + cashflow metrics with QoQ/YoY deltas."""
    try:
        q_is = ticker.quarterly_income_stmt
        if q_is is None or q_is.empty:
            q_is = ticker.quarterly_financials
    except Exception:
        q_is = None
    if q_is is None or q_is.empty:
        return {"quarters": [], "summary": {}}

    try:
        q_cf = ticker.quarterly_cashflow
    except Exception:
        q_cf = None

    cols = sorted([c for c in q_is.columns], reverse=False)[-6:]
    if not cols:
        return {"quarters": [], "summary": {}}

    def pick_q(df, col, candidates, scale=1e7, ndigits=2):
        if df is None or df.empty or col not in df.columns:
            return None
        idx_map = {str(k).strip().lower(): k for k in df.index}
        for name in candidates:
            key = idx_map.get(name.lower())
            if key is not None:
                v = safe_num(df.loc[key].get(col), scale=scale, ndigits=ndigits)
                if v is not None:
                    return v
        return None

    quarters = []
    for col in cols:
        try:
            label = pd.to_datetime(col).strftime("%b '%y")
        except Exception:
            label = str(col)[:7]
        rev = pick_q(q_is, col, ["Total Revenue", "Operating Revenue"])
        op_inc = pick_q(q_is, col, ["Operating Income", "EBIT", "EBITDA", "Normalized EBITDA"])
        pat = pick_q(q_is, col, ["Net Income", "Net Income Common Stockholders", "Net Income Including Noncontrolling Interests"])
        eps = pick_q(q_is, col, ["Diluted EPS", "Basic EPS"], scale=1.0, ndigits=2)
        cfo = pick_q(q_cf, col, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
        op_margin = round(op_inc / rev * 100.0, 2) if (rev and rev > 0 and op_inc is not None) else None
        net_margin = round(pat / rev * 100.0, 2) if (rev and rev > 0 and pat is not None) else None
        if rev is None and pat is None and op_inc is None:
            continue
        quarters.append({
            "label": label,
            "date": str(col)[:10],
            "revenueCr": rev,
            "opIncomeCr": op_inc,
            "opMarginPct": op_margin,
            "netMarginPct": net_margin,
            "patCr": pat,
            "eps": eps,
            "cfoCr": cfo,
        })

    def chg_pct(cur, prev):
        if cur is None or prev is None or prev == 0:
            return None
        return round((cur - prev) / abs(prev) * 100.0, 2)

    summary = {}
    if quarters:
        lat = quarters[-1]
        prev_q = quarters[-2] if len(quarters) >= 2 else None
        yoy_q = quarters[-5] if len(quarters) >= 5 else None
        summary = {
            "latestLabel": lat["label"],
            "revQoqPct": chg_pct(lat["revenueCr"], prev_q["revenueCr"]) if prev_q else None,
            "revYoyPct": chg_pct(lat["revenueCr"], yoy_q["revenueCr"]) if yoy_q else None,
            "patQoqPct": chg_pct(lat["patCr"], prev_q["patCr"]) if prev_q else None,
            "patYoyPct": chg_pct(lat["patCr"], yoy_q["patCr"]) if yoy_q else None,
            "opMarginPct": lat["opMarginPct"],
            "marginQoqBps": round((lat["opMarginPct"] - prev_q["opMarginPct"]) * 100) if (prev_q and lat["opMarginPct"] is not None and prev_q["opMarginPct"] is not None) else None,
            "eps": lat["eps"],
            "cfoCr": lat["cfoCr"],
        }
    return {"quarters": quarters, "summary": summary}



def _extract_pdf_text(pdf_bytes, max_pages=35):
    """Extract text from a transcript PDF using pypdf (safe page/size cap)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return ""
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        chunks = []
        for page in reader.pages[:max_pages]:
            try:
                t = page.extract_text() or ""
                if t.strip():
                    chunks.append(t)
            except Exception:
                continue
        return "\n".join(chunks)
    except Exception:
        return ""


def fetch_screener_transcript(symbol):
    """Scrape free latest (+ prior) earnings call Transcript PDF links from Screener.in with Referer + diagnostics."""
    import requests as _req
    sess = _req.Session()
    base_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-IN,en;q=0.9",
    }
    urls_to_try = [
        f"https://www.screener.in/company/{urllib.parse.quote(symbol)}/consolidated/",
        f"https://www.screener.in/company/{urllib.parse.quote(symbol)}/",
    ]
    transcript_links = []
    last_status = None
    for page_url in urls_to_try:
        html = ""
        for attempt in range(2):
            try:
                r = sess.get(page_url, headers=base_headers, timeout=14)
                last_status = r.status_code
                if r.status_code == 200 and len(r.text) > 1000:
                    html = r.text
                    break
                if r.status_code in (429, 503):
                    time.sleep(2.0)
            except Exception as e:
                last_status = str(e)[:60]
                if attempt == 0:
                    time.sleep(1.5)
        if not html:
            continue

        # Flexible matcher: any <a> whose inner text (stripping tags) contains "Transcript"
        seen = set()
        for blk in re.findall(r'<li[^>]*>(.*?)</li>', html, flags=re.S | re.I):
            for m_a in re.finditer(r'<a[^>]+href=["\x27]([^"\x27]+)["\x27][^>]*>(.*?)</a>', blk, flags=re.S | re.I):
                href_raw, inner = m_a.group(1).strip(), re.sub(r'<[^>]+>', ' ', m_a.group(2)).strip()
                if re.search(r'\btranscript\b', inner, flags=re.I) or (re.search(r'transcript', href_raw, flags=re.I) and href_raw.lower().endswith('.pdf')):
                    full = urllib.parse.urljoin(page_url, href_raw)
                    if full in seen:
                        continue
                    seen.add(full)
                    m_dt = re.search(r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+20\d{2}\b', blk, flags=re.I)
                    transcript_links.append({"url": full, "period": m_dt.group(0) if m_dt else ("Latest" if not transcript_links else "Prior Quarter")})
                    if len(transcript_links) >= 2:
                        break
            if len(transcript_links) >= 2:
                break

        if not transcript_links:
            for m_a in re.finditer(r'<a[^>]+href=["\x27]([^"\x27]+)["\x27][^>]*>(.*?)</a>', html, flags=re.S | re.I):
                href_raw, inner = m_a.group(1).strip(), re.sub(r'<[^>]+>', ' ', m_a.group(2)).strip()
                if re.search(r'\btranscript\b', inner, flags=re.I):
                    full = urllib.parse.urljoin(page_url, href_raw)
                    if full not in seen:
                        seen.add(full)
                        transcript_links.append({"url": full, "period": "Latest" if not transcript_links else "Prior Quarter"})
                        if len(transcript_links) >= 2:
                            break
        if transcript_links:
            break

    if not transcript_links:
        print(f"  [CONCALL] {symbol}: no Screener transcript links found (status={last_status})", flush=True)
        return None, None, []

    def dl_pdf(link_url):
        pdf_headers = dict(base_headers)
        pdf_headers["Accept"] = "application/pdf,*/*;q=0.8"
        if "bseindia" in link_url.lower():
            pdf_headers["Referer"] = "https://www.bseindia.com/"
        elif "nseindia" in link_url.lower():
            pdf_headers["Referer"] = "https://www.nseindia.com/"
        else:
            pdf_headers["Referer"] = "https://www.screener.in/"
        for attempt in range(2):
            try:
                r = sess.get(link_url, headers=pdf_headers, timeout=20, allow_redirects=True)
                if r.status_code != 200:
                    print(f"  [CONCALL] {symbol}: PDF HTTP {r.status_code} ({link_url[:70]})", flush=True)
                    if attempt == 0 and r.status_code in (429, 503):
                        time.sleep(1.5)
                        continue
                    return ""
                data = r.content
                if len(data) > 15 * 1024 * 1024:
                    print(f"  [CONCALL] {symbol}: PDF too large ({len(data)//1024}KB)", flush=True)
                    return ""
                if b"%PDF" in data[:1024]:
                    txt = _extract_pdf_text(data)
                    print(f"  [CONCALL] {symbol}: PDF {len(data)//1024}KB -> {len(txt)} chars extracted", flush=True)
                    return txt
                print(f"  [CONCALL] {symbol}: non-PDF response ({r.headers.get('content-type', '')[:30]})", flush=True)
                return ""
            except Exception as e:
                if attempt == 1:
                    print(f"  [CONCALL] {symbol}: PDF download error ({str(e)[:60]})", flush=True)
                else:
                    time.sleep(1.0)
        return ""

    latest_txt = dl_pdf(transcript_links[0]["url"])
    prev_txt = dl_pdf(transcript_links[1]["url"]) if len(transcript_links) >= 2 and latest_txt else ""
    return latest_txt, prev_txt, transcript_links


def analyze_transcript_full(symbol, company, transcript_text, source_url="", period_label="Latest Quarter", prev_text=""):
    """Run the structured 10-section Earnings Call Analysis Framework + Standardized Investment Signal."""
    txt = re.sub(r"\s+", " ", str(transcript_text or "")).strip()
    if len(txt) < 300:
        return None

    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', txt) if 35 <= len(s.strip()) <= 360]
    tl = txt.lower()

    # Split Prepared Remarks vs Q&A Session
    qa_match = re.search(r'(question[- ]and[- ]answer|q&a session|moderator\s*:|first question|ladies and gentlemen,? we will now begin)', tl)
    qa_text = txt[qa_match.start():] if qa_match else ""
    qa_sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', qa_text) if 30 <= len(s.strip()) <= 340] if qa_text else []

    def pick_sents(pool, pattern, limit=4):
        rx = re.compile(pattern, re.I)
        out = []
        for s in pool:
            if rx.search(s) and s not in out:
                out.append(s)
                if len(out) >= limit:
                    break
        return out

    def count_hits(pattern, text=tl):
        return len(re.findall(pattern, text, re.I))

    # Tone Assessment
    conf_hits = count_hits(r'\b(will deliver|committed|confident|strong pipeline|record|ahead of|outperform|broad[- ]based|raising guidance|raise our|robust demand|well positioned|accelerating|healthy margin)\b')
    caut_hits = count_hits(r'\b(may|might|could|uncertain|macro headwind|cautious|softness|delayed|muted|challenging|slowdown|pressure|volatile|subdued|elongated)\b')
    red_hits = count_hits(r'\b(restatement|resign|attrition spike|write[- ]off|impairment|regulatory notice|penalty|audit|delay in|missed guidance|margin contraction|guidance cut|lowered our|withdrawn|litigation|one[- ]time charge)\b')

    conf_level = "HIGH" if conf_hits >= max(6, caut_hits * 1.15) else ("LOW" if caut_hits >= max(8, conf_hits * 1.4) or red_hits >= 5 else "MEDIUM")
    transp = "EXCELLENT" if len(qa_sents) >= 20 and count_hits(r'\b(\d+\.?\d*%|bps|crore|billion|million)\b') >= 25 else (
             "GOOD" if len(qa_sents) >= 8 and count_hits(r'\b(\d+\.?\d*%|bps|crore|billion|million)\b') >= 10 else (
             "FAIR" if len(sents) >= 25 else "POOR"))

    # Guidance direction
    raised = count_hits(r'\b(rais(?:ed|ing|e)\s+(?:our\s+)?guidance|upgrad(?:ed|ing)\s+(?:our\s+)?(?:guidance|outlook)|revised upward|narrowed upward|higher than earlier)\b')
    lowered = count_hits(r'\b(cut\s+(?:our\s+)?guidance|lower(?:ed|ing)\s+(?:our\s+)?(?:guidance|outlook)|revised downward|moderated our|scaled back)\b')
    withdrawn = count_hits(r'\b(withdrew|withdrawn|suspend(?:ed)?\s+guidance|no longer providing guidance)\b')
    maintained = count_hits(r'\b(maintain(?:ed|ing)?\s+(?:our\s+)?guidance|reiterate(?:d|s)?\s+(?:our\s+)?guidance|in line with (?:our )?guidance|unchanged)\b')
    if withdrawn > 0:
        guid_chg = "Withdrawn"
    elif lowered > raised:
        guid_chg = "Lowered"
    elif raised > lowered:
        guid_chg = "Raised"
    elif maintained > 0:
        guid_chg = "Maintained"
    else:
        guid_chg = "Not Explicitly Quantified"

    # Key Themes
    themes = [
        {"name": "Strategic Initiatives", "items": pick_sents(sents, r'\b(launch|expansion|acquisit|m&a|ai |generative|digital|transform|cost optim|efficiency|r&d|innovation|capacity addition|commission)\b', 3)},
        {"name": "Operational Performance", "items": pick_sents(sents, r'\b(revenue|growth|margin|ebitda|ebit|bps|volume|pricing|utilization|supply chain|demand|client|segment|order book)\b', 4)},
        {"name": "Market Dynamics", "items": pick_sents(sents, r'\b(competi|industry|macro|headwind|tailwind|regulat|policy|tariff|fx|currency|disrupt|market share|geograph)\b', 3)},
        {"name": "Capital Allocation", "items": pick_sents(sents, r'\b(dividend|buyback|capex|debt|free cash flow|fcf|cash conversion|working capital|balance sheet|payout)\b', 3)},
    ]

    guidance_lines = pick_sents(sents, r'\b(guid|outlook|expect|target|forecast|fy2[6789]|next quarter|full year|margin range|revenue growth|eps|h2)\b', 5)
    qa_questions = [s for s in qa_sents if s.endswith("?")][:5]
    if not qa_questions:
        qa_questions = pick_sents(qa_sents, r'\b(question|ask|clarify|concern|why|could you|can you|outlook|margin|guidance|deal)\b', 5)

    red_flags = pick_sents(sents, r'\b(missed|cut guidance|lowered|margin contraction|pressure|delay|attrition|impairment|write[- ]off|litigation|regulatory|one[- ]time|slowdown|weakness|decline|headwind|working capital|loss of|risk)\b', 5)

    # Prior quarter comparison (if available)
    qoq_summary = "No prior-quarter free transcript available on Screener.in for direct comparison."
    if prev_text and len(prev_text) >= 300:
        pl = prev_text.lower()
        prev_conf = len(re.findall(r'\b(will deliver|committed|confident|strong pipeline|record|robust demand|raising guidance|accelerating)\b', pl))
        prev_caut = len(re.findall(r'\b(may|might|could|uncertain|headwind|cautious|softness|muted|challenging|slowdown|pressure)\b', pl))
        prev_ratio = (prev_conf + 1.0) / (prev_caut + 1.0)
        cur_ratio = (conf_hits + 1.0) / (caut_hits + 1.0)
        if cur_ratio > prev_ratio * 1.15:
            qoq_summary = f"Tone shifted MORE confident vs prior quarter (confidence/caution ratio {prev_ratio:.2f} → {cur_ratio:.2f})."
        elif cur_ratio < prev_ratio * 0.85:
            qoq_summary = f"Tone shifted MORE cautious vs prior quarter (confidence/caution ratio {prev_ratio:.2f} → {cur_ratio:.2f})."
        else:
            qoq_summary = f"Tone broadly consistent vs prior quarter (confidence/caution ratio {prev_ratio:.2f} → {cur_ratio:.2f})."

    # Notable Quotes (prefer sentences with numbers or decisive forward verbs)
    scored_quotes = []
    for s in sents:
        sc_q = (2 if re.search(r'\d+\.?\d*%|bps|crore|billion|million|fy2[6789]', s, re.I) else 0) + (
                2 if re.search(r'\b(confident|committed|record|guidance|margin|pipeline|deal win|order book|headwind|cautious)\b', s, re.I) else 0)
        if sc_q >= 2 and 55 <= len(s) <= 280:
            scored_quotes.append((sc_q, s))
    scored_quotes.sort(key=lambda x: (-x[0], abs(len(x[1]) - 150)))
    notable_quotes = []
    for _, q in scored_quotes:
        if q not in notable_quotes:
            notable_quotes.append(q)
            if len(notable_quotes) >= 7:
                break

    # Compute Standardized Score (0.0 .. 10.0)
    ratio = (conf_hits + 2.0) / (caut_hits + 2.0)
    raw_score = 5.0 + max(-2.2, min(2.5, (ratio - 1.0) * 1.9))
    if guid_chg == "Raised": raw_score += 1.4
    elif guid_chg == "Maintained": raw_score += 0.4
    elif guid_chg == "Lowered": raw_score -= 1.8
    elif guid_chg == "Withdrawn": raw_score -= 2.3
    raw_score -= min(1.8, red_hits * 0.25)
    sig_score = round(max(0.5, min(9.8, raw_score)), 1)

    if sig_score >= 6.0:
        signal, action = "BULLISH", "BUY"
    elif sig_score <= 4.2:
        signal, action = "BEARISH", "SELL"
    else:
        signal, action = "NEUTRAL", "HOLD"

    conviction = "STRONG" if (sig_score >= 8.0 or sig_score <= 2.4) else ("MODERATE" if (sig_score >= 6.0 or sig_score <= 4.2) else "WEAK")
    horizon = "LONG-TERM" if count_hits(r'\b(fy28|fy29|multi[- ]year|structural|long[- ]term|3[- ]year|5[- ]year)\b') >= 3 else (
              "SHORT-TERM" if guid_chg in ("Raised", "Lowered", "Withdrawn") else "MEDIUM-TERM")

    takeaways = (guidance_lines[:2] + themes[1]["items"][:2] + themes[0]["items"][:1])[:5]

    return {
        "source": "Screener.in Free Transcript PDF",
        "sourceUrl": source_url,
        "period": period_label,
        "wordCount": len(txt.split()),
        "hasQA": bool(qa_match),
        "hasPriorQuarter": bool(prev_text and len(prev_text) >= 300),
        "executiveSummary": {
            "sentiment": signal.title(),
            "guidanceChange": guid_chg,
            "takeaways": takeaways,
        },
        "tone": {
            "confidence": conf_level,
            "transparency": transp,
            "confidenceHits": conf_hits,
            "cautionHits": caut_hits,
            "redFlagHits": red_hits,
        },
        "themes": themes,
        "guidance": guidance_lines,
        "qa": {
            "topQuestions": qa_questions,
            "qaSentencesAnalyzed": len(qa_sents),
        },
        "redFlags": red_flags,
        "qoqComparison": qoq_summary,
        "notableQuotes": notable_quotes,
        "signalBox": {
            "signal": signal,
            "confidence": conf_level,
            "horizon": horizon,
            "score": sig_score,
            "action": action,
            "conviction": conviction,
        },
    }


def fetch_concall_intel(symbol, company, fetch_transcript=True):
    """Fetch recent earnings-call, guidance, margin, and deal-win coverage via Google News RSS with retry + fallback."""
    clean_comp = re.sub(r"\s*\([^)]*\)", "", company or symbol).strip()
    queries = [
        f"{clean_comp} earnings call guidance margins results",
        f"{clean_comp} quarterly results earnings",
    ]
    headers = {"User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"}
    items = []
    seen = set()

    for q in queries:
        if len(items) >= 4:
            break
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=en-IN&gl=IN&ceid=IN:en"
        xml_bytes = None
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=8) as resp:
                    xml_bytes = resp.read()
                break
            except Exception:
                if attempt == 0:
                    time.sleep(1.5)
        if not xml_bytes:
            continue
        try:
            root = ET.fromstring(xml_bytes)
            for el in root.findall("./channel/item")[:14]:
                title = (el.findtext("title") or "").strip()
                link = (el.findtext("link") or "").strip()
                pub = (el.findtext("pubDate") or "").strip()[:16]
                if not title or title in seen:
                    continue
                seen.add(title)
                tl = title.lower()
                if any(k in tl for k in ["guidance", "outlook", "forecast", "target", "fy26", "fy27", "fy28"]):
                    tag = "Guidance"
                elif any(k in tl for k in ["deal win", "order book", "contract", "tcv", "order win", "bagged"]):
                    tag = "Deal Wins"
                elif any(k in tl for k in ["margin", "ebitda", "ebit", "cost", "pricing", "inflation"]):
                    tag = "Margins"
                elif any(k in tl for k in ["revenue", "growth", "profit", "pat", "q1", "q2", "q3", "q4", "earnings", "results"]):
                    tag = "Growth & Results"
                else:
                    tag = "Update"
                tone = "Positive" if any(w in tl for w in ["beat", "surge", "jump", "raises", "strong", "record", "wins", "bagged", "expands", "growth", "up "]) else (
                       "Cautious" if any(w in tl for w in ["miss", "cuts", "slump", "fall", "drop", "weak", "warning", "pressure", "decline", "lower"]) else "Neutral")
                items.append({
                    "title": title,
                    "link": link,
                    "pubDate": pub,
                    "tag": tag,
                    "tone": tone,
                })
                if len(items) >= 8:
                    break
        except Exception:
            continue

    # Primary source: official free Earnings Call Transcript PDF from Screener.in
    t_analysis = None
    t_links = []
    if fetch_transcript:
      try:
        latest_txt, prev_txt, t_links = fetch_screener_transcript(symbol)
        if latest_txt:
            t_analysis = analyze_transcript_full(
                symbol, company, latest_txt,
                source_url=t_links[0]["url"],
                period_label=t_links[0]["period"],
                prev_text=prev_txt or "",
            )
      except Exception:
        t_analysis = None

    return {
        "updatedAtIST": datetime.now(IST).strftime("%d-%b-%Y %H:%M IST"),
        "screenerDocsUrl": f"https://www.screener.in/company/{urllib.parse.quote(symbol)}/consolidated/#documents",
        "nseAnnouncementsUrl": f"https://www.nseindia.com/get-quotes/equity?symbol={urllib.parse.quote(symbol)}",
        "transcriptLinks": t_links,
        "transcriptAnalysis": t_analysis,
        "highlights": items,  # kept as supplementary media reference only when transcriptAnalysis exists
    }


def score_qtr_and_concall(q_summary, concall_items, transcript_analysis=None):
    """Score fresh quarterly momentum (-8..+8) and concall/guidance tone (-6..+6)."""
    q_pts = 0.0
    sm = q_summary or {}
    ry = sm.get("revYoyPct")
    rq = sm.get("revQoqPct")
    py = sm.get("patYoyPct")
    pq = sm.get("patQoqPct")
    mb = sm.get("marginQoqBps")

    if ry is not None:
        if ry >= 15: q_pts += 2.5
        elif ry >= 8: q_pts += 1.0
        elif ry < 0: q_pts -= 2.5
    if rq is not None:
        if rq >= 4: q_pts += 1.5
        elif rq >= 1: q_pts += 0.5
        elif rq <= -3: q_pts -= 1.5
    if py is not None:
        if py >= 15: q_pts += 2.0
        elif py >= 5: q_pts += 0.8
        elif py <= -10: q_pts -= 2.0
    elif pq is not None:
        if pq >= 10: q_pts += 1.5
        elif pq >= 2: q_pts += 0.5
        elif pq <= -10: q_pts -= 1.5
    if mb is not None:
        if mb >= 100: q_pts += 2.0
        elif mb >= 25: q_pts += 0.8
        elif mb <= -100: q_pts -= 2.0
    q_pts = round(max(-8.0, min(8.0, q_pts)), 1)

    if transcript_analysis and isinstance(transcript_analysis.get("signalBox"), dict):
        # Primary: score directly from official Screener.in transcript signal (0..10 -> -6..+6)
        sb_sc = float(transcript_analysis["signalBox"].get("score", 5.0))
        c_pts = round(max(-6.0, min(6.0, (sb_sc - 5.0) * 1.25)), 1)
    else:
        c_raw = 0.0
        for it in (concall_items or []):
            tag = it.get("tag", "")
            tone = it.get("tone", "Neutral")
            wt = 1.5 if tag in ("Guidance", "Deal Wins", "Margins") else 1.0
            if tone == "Positive":
                c_raw += wt
            elif tone == "Cautious":
                c_raw -= wt
        c_pts = round(max(-6.0, min(6.0, c_raw * 1.2)), 1)

    upside_adj = round(max(-10.0, min(10.0, q_pts * 0.8 + c_pts * 0.6)), 2)
    return q_pts, c_pts, upside_adj


def fetch_one(symbol, company="", sector="", fetch_transcript=True):
    ticker_sym = f"{symbol}.NS"
    tk = yf.Ticker(ticker_sym)
    info = {}
    try:
        info = tk.info or {}
    except Exception:
        info = {}

    fin, bs, cf = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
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
    years_asc = sorted(years)

    pnl = {
        "revenue": pick_row(fin, ["Total Revenue", "Operating Revenue"]),
        "grossProfit": pick_row(fin, ["Gross Profit"]),
        "ebitda": pick_row(fin, ["EBITDA", "Normalized EBITDA"]),
        "ebit": pick_row(fin, ["EBIT", "Operating Income"]),
        "interestExpense": pick_row(fin, ["Interest Expense", "Interest Expense Non Operating"]),
        "pat": pick_row(fin, ["Net Income", "Net Income Common Stockholders"]),
    }
    balance = {
        "totalAssets": pick_row(bs, ["Total Assets"]),
        "currentAssets": pick_row(bs, ["Current Assets"]),
        "currentLiabilities": pick_row(bs, ["Current Liabilities"]),
        "totalEquity": pick_row(bs, ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"]),
        "totalDebt": pick_row(bs, ["Total Debt", "Long Term Debt"]),
        "cash": pick_row(bs, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"]),
    }
    cashflow = {
        "cfo": pick_row(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]),
        "capex": pick_row(cf, ["Capital Expenditure"]),
        "fcf": pick_row(cf, ["Free Cash Flow"]),
        "dividends": pick_row(cf, ["Cash Dividends Paid"]),
        "buybacks": pick_row(cf, ["Repurchase Of Capital Stock", "Common Stock Payments"]),
    }

    if not cashflow["fcf"] and cashflow["cfo"]:
        for y, cfo_v in cashflow["cfo"].items():
            cap_v = cashflow["capex"].get(y, 0.0)
            cashflow["fcf"][y] = round(cfo_v + (cap_v if cap_v < 0 else -cap_v), 2)

    # Derived margins per year
    ebitda_margins = {}
    net_margins = {}
    for y in years_asc:
        rv = pnl["revenue"].get(y)
        eb = pnl["ebitda"].get(y)
        pt = pnl["pat"].get(y)
        if rv and rv > 0:
            if eb is not None:
                ebitda_margins[y] = round(eb / rv * 100.0, 2)
            if pt is not None:
                net_margins[y] = round(pt / rv * 100.0, 2)
    pnl["ebitdaMargin"] = ebitda_margins
    pnl["netMargin"] = net_margins

    rev_cagr = pct_cagr(pnl["revenue"], years_asc)
    rev_yoy = pct_yoy(pnl["revenue"], years_asc)
    pat_cagr = pct_cagr(pnl["pat"], years_asc)
    pat_yoy = pct_yoy(pnl["pat"], years_asc)

    # Live yfinance quarterly growth fallback if annual is sparse
    yf_rev_g = safe_num(info.get("revenueGrowth"), scale=0.01, ndigits=2)
    yf_earn_g = safe_num(info.get("earningsGrowth"), scale=0.01, ndigits=2)
    if rev_yoy is None and yf_rev_g is not None:
        rev_yoy = yf_rev_g
    if pat_yoy is None and yf_earn_g is not None:
        pat_yoy = yf_earn_g

    margin_delta = None
    if len(years_asc) >= 2:
        m_vals = [ebitda_margins.get(y) for y in years_asc if ebitda_margins.get(y) is not None]
        if len(m_vals) >= 2:
            margin_delta = round(m_vals[-1] - m_vals[-2], 2)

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
    forward_pe = safe_num(info.get("forwardPE"))
    pb = safe_num(info.get("priceToBook"))
    ev_ebitda = safe_num(info.get("enterpriseToEbitda"))
    roe = safe_num(info.get("returnOnEquity"), scale=0.01, ndigits=2)
    div_yield = safe_num(info.get("dividendYield"), scale=0.01 if (info.get("dividendYield") or 0) < 0.5 else 1.0, ndigits=2)
    debt_eq = safe_num(info.get("debtToEquity"), scale=100.0, ndigits=2)
    op_margin = safe_num(info.get("operatingMargins"), scale=0.01, ndigits=2)
    gross_margin = safe_num(info.get("grossMargins"), scale=0.01, ndigits=2)

    is_fin = any(k in (sector or info.get("sector") or "").lower() for k in ["bank", "nbfc", "financial", "insurance"])
    f_score, breakdown = compute_balanced_score(
        rev_cagr, rev_yoy, pat_cagr, pat_yoy, margin_delta,
        cfo_pat, fcf_margin, fcf_yield,
        roe, debt_eq, pe, forward_pe, div_yield,
        is_fin=is_fin,
    )

    # Growth-anchored valuation estimate (avoids fake upside on stagnant cash cows!)
    expected_eps_g = 6.0
    if pat_yoy is not None and rev_yoy is not None:
        expected_eps_g = max(-5.0, min(28.0, 0.55 * pat_yoy + 0.45 * rev_yoy))
    elif rev_yoy is not None:
        expected_eps_g = max(-5.0, min(25.0, rev_yoy))
    dy = div_yield if (div_yield is not None and div_yield >= 0) else 0.0
    val_rerate = (breakdown["valuation"] - 10.0) * 1.1  # -8% to +11% rerating adjustment
    upside_base = round(max(-20.0, min(42.0, expected_eps_g + dy * 0.6 + val_rerate - 2.0)), 1)

    est_base = round(ltp * (1 + upside_base / 100), 1) if ltp else None
    est_bull = round(ltp * (1 + (upside_base + 16) / 100), 1) if ltp else None
    est_bear = round(ltp * (1 + (upside_base - 18) / 100), 1) if ltp else None

    officers = []
    for o in (info.get("companyOfficers") or [])[:5]:
        nm = o.get("name")
        tl = o.get("title")
        if nm and tl:
            officers.append({"name": str(nm), "title": str(tl)})

    gov = {
        "overallRisk": info.get("overallRisk"),
        "auditRisk": info.get("auditRisk"),
        "boardRisk": info.get("boardRisk"),
        "compensationRisk": info.get("compensationRisk"),
        "shareHolderRightsRisk": info.get("shareHolderRightsRisk"),
    }
    gov = {k: v for k, v in gov.items() if v is not None}

    profile = {
        "industry": info.get("industry") or "",
        "businessSummary": info.get("longBusinessSummary") or "",
        "website": info.get("website") or "",
        "employees": info.get("fullTimeEmployees"),
        "officers": officers,
        "governanceRisks": gov,
        "targetMeanPrice": safe_num(info.get("targetMeanPrice")),
        "analystCount": info.get("numberOfAnalystOpinions"),
        "recommendationKey": info.get("recommendationKey") or "",
        "beta": safe_num(info.get("beta")),
    }

    growth_metrics = {
        "revCagr": rev_cagr,
        "revYoY": rev_yoy,
        "patCagr": pat_cagr,
        "patYoY": pat_yoy,
        "marginDelta": margin_delta,
        "yfRevGrowth": yf_rev_g,
        "yfEarnGrowth": yf_earn_g,
        "revAccelDelta": round(rev_yoy - rev_cagr, 2) if (rev_yoy is not None and rev_cagr is not None) else None,
    }

    q_data = extract_quarterly_financials(tk)
    cc_data = fetch_concall_intel(symbol, company or info.get("longName") or symbol, fetch_transcript=fetch_transcript)
    q_pts, c_pts, up_adj = score_qtr_and_concall(q_data.get("summary"), cc_data.get("highlights"), cc_data.get("transcriptAnalysis"))
    adj_score = round(max(10.0, min(98.0, f_score + q_pts + c_pts)), 1)
    adj_upside = round(upside_base + up_adj, 2) if upside_base is not None else None
    adj_base = round(ltp * (1.0 + adj_upside / 100.0), 2) if (ltp and adj_upside is not None) else est_base
    breakdown["quarterlyMomentum"] = q_pts
    breakdown["concallGuidance"] = c_pts

    return {
        "symbol": symbol,
        "company": company or info.get("longName") or info.get("shortName") or symbol,
        "sector": sector or info.get("sector") or "Equity",
        "mcapCr": mcap_cr,
        "ltp": ltp,
        "pe": pe,
        "forwardPe": forward_pe,
        "pb": pb,
        "evEbitda": ev_ebitda,
        "roe": roe,
        "debtEq": debt_eq,
        "grossMargin": gross_margin,
        "opMargin": op_margin,
        "revGrowth": rev_yoy,
        "divYield": div_yield,
        "cfoPatRatio": cfo_pat,
        "fcfMargin": fcf_margin,
        "fcfYield": fcf_yield,
        "fundamentalScore": adj_score,
        "scoreBreakdown": breakdown,
        "growthMetrics": growth_metrics,
        "isFinancial": is_fin,
        "estBear": est_bear,
        "estBase": adj_base,
        "estBull": est_bull,
        "estUpsidePct": adj_upside,
        "profile": profile,
        "years": years,
        "pnl": pnl,
        "balanceSheet": balance,
        "cashFlow": cashflow,
        "quarterly": q_data,
        "concallIntel": cc_data,
        "baseScoreAnnual": f_score,
        "baseUpsidePctAnnual": upside_base,
        "synced": bool(years or ltp),
    }


def update_custom_index(symbol, company, sector, score, now_ist):
    idx_path = "data/fundamentals_custom/index.json"
    entries = []
    if os.path.exists(idx_path):
        try:
            with open(idx_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            entries = data.get("items", []) if isinstance(data, dict) else []
        except Exception:
            entries = []
    entries = [e for e in entries if e.get("symbol") != symbol]
    entries.insert(0, {
        "symbol": symbol,
        "company": company,
        "sector": sector,
        "fundamentalScore": score,
        "updatedAtIST": now_ist,
    })
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump({"updatedAtIST": now_ist, "items": entries[:50]}, f, indent=2)


def fetch_nifty500_universe(limit=500):
    """Fetch official NSE Nifty 500 constituents CSV with clean fallbacks."""
    urls = [
        "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
        "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "text/csv,*/*;q=0.8",
        "Referer": "https://www.nseindia.com/",
    }
    for url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                text = resp.read().decode("utf-8", errors="ignore")
            reader = csv.DictReader(io.StringIO(text))
            out = []
            seen = set()
            for row in reader:
                sym = (row.get("Symbol") or "").strip().upper()
                if not sym or sym in seen or row.get("Series", "EQ").strip().upper() not in ("EQ", "BE", "BZ", ""):
                    continue
                seen.add(sym)
                comp = (row.get("Company Name") or sym).strip()
                sec = (row.get("Industry") or "Equity").strip()
                out.append((sym, comp, sec))
            if len(out) >= 200:
                print(f"Loaded official Nifty 500 universe: {len(out)} stocks from {url}", flush=True)
                return out[:limit]
        except Exception as e:
            print(f"Nifty 500 CSV fetch failed ({url}): {e}", file=sys.stderr, flush=True)
    return None


def _save_payload(path, records, now_ist, compact=True):
    os.makedirs("data", exist_ok=True)
    payload = {
        "updatedAtIST": now_ist,
        "scoringModel": "Growth+Delta 35% | CashFlow 25% | BalanceSheet/ROE 20% | Valuation/PEG 20%",
        "source": "GitHub Actions Fundamental Refresh (Nifty 500 · yfinance .NS + Quarterly + Screener Transcripts)",
        "count": len(records),
        "companies": records,
    }
    with open(path, "w", encoding="utf-8") as f:
        if compact:
            json.dump(payload, f, separators=(",", ":"))
        else:
            json.dump(payload, f, indent=2)


def main():
    args = [a for a in sys.argv[1:] if a.strip()]
    all_transcripts = "--all-transcripts" in args
    limit = 500
    custom_sym = ""
    for a in args:
        if a.startswith("--limit="):
            try:
                limit = max(1, min(500, int(a.split("=", 1)[1])))
            except ValueError:
                pass
        elif not a.startswith("--") and not custom_sym:
            custom_sym = a.strip().upper()

    now_ist = datetime.now(IST).strftime("%d-%b-%Y %H:%M IST")

    if custom_sym:
        print(f"Fetching custom NSE fundamental profile: {custom_sym}", flush=True)
        rec = fetch_one(custom_sym, fetch_transcript=True)
        os.makedirs("data/fundamentals_custom", exist_ok=True)
        out_path = f"data/fundamentals_custom/{custom_sym}.json"
        payload = {"updatedAtIST": now_ist, "symbol": custom_sym, "data": rec}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        update_custom_index(custom_sym, rec["company"], rec["sector"], rec["fundamentalScore"], now_ist)
        print(f"Wrote {out_path} and updated index.json (score={rec['fundamentalScore']})", flush=True)
        return

    # 1) Build ordered universe (Top 50 ranked first from nse_data.json / fallback, then rest of Nifty 500)
    top50_list = FALLBACK_TOP50
    if os.path.exists("data/nse_data.json"):
        try:
            with open("data/nse_data.json", "r", encoding="utf-8") as f:
                nd = json.load(f)
            if isinstance(nd.get("universe"), list) and len(nd["universe"]) >= 20:
                sorted_u = sorted(nd["universe"], key=lambda x: x.get("mcap_rank", 999))
                top50_list = [(x["symbol"], x.get("company", x["symbol"]), x.get("sector", "Equity")) for x in sorted_u[:50]]
        except Exception as e:
            print(f"Using fallback Top 50 list: {e}", file=sys.stderr, flush=True)

    universe = list(top50_list)
    seen_syms = {s for s, _, _ in universe}
    if limit > len(universe):
        n500 = fetch_nifty500_universe(limit=500) or []
        for sym, comp, sec in n500:
            if sym not in seen_syms:
                seen_syms.add(sym)
                universe.append((sym, comp, sec))
                if len(universe) >= limit:
                    break
    universe = universe[:limit]
    print(f"Refreshing {len(universe)} NSE companies (transcripts: {'ALL' if all_transcripts else 'Top 50'})", flush=True)

    records = {}
    out_path = "data/fundamentals_top50.json"

    def _worker(idx, sym, comp, sec):
        do_tx = all_transcripts or (idx < 50)
        rec = fetch_one(sym, comp, sec, fetch_transcript=do_tx)
        rec["universeRank"] = idx + 1
        return sym, rec

    workers = 6 if len(universe) > 60 else 3
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_worker, i, s, c, sec): (i, s) for i, (s, c, sec) in enumerate(universe)}
        for fut in as_completed(futs):
            i, s = futs[fut]
            done += 1
            try:
                sym, rec = fut.result()
                records[sym] = rec
                if done <= 60 or done % 25 == 0 or done == len(universe):
                    print(f"[{done}/{len(universe)}] OK {sym}: score={rec['fundamentalScore']} gY={rec['growthMetrics']['revYoY']}%", flush=True)
            except Exception as exc:
                print(f"[{done}/{len(universe)}] SKIP {s}: {exc}", file=sys.stderr, flush=True)
            if done % 50 == 0:
                _save_payload(out_path, records, now_ist, compact=True)

    _save_payload(out_path, records, now_ist, compact=True)
    print(f"Wrote {out_path} ({len(records)} companies, {os.path.getsize(out_path)//1024}KB) at {now_ist}", flush=True)


if __name__ == "__main__":
    main()
