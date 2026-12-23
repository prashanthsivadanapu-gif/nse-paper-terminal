import json
import os
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta

IST = timezone(timedelta(hours=5, minutes=30))
TIMEOUT = 10

BULLISH_TERMS = {
    "order win": 3.0, "wins order": 3.0, "contract win": 3.0, "bagged": 2.5,
    "usfda approval": 3.5, "fda approval": 3.5, "nod": 2.0, "cleared": 1.8,
    "upgrade": 2.5, "raises target": 2.2, "buy rating": 2.0, "outperform": 2.0,
    "record profit": 3.0, "profit jumps": 2.8, "profit surges": 2.8, "beats estimates": 2.8,
    "margin expansion": 2.5, "revenue jumps": 2.2, "strong growth": 2.0,
    "buyback": 2.5, "dividend": 1.5, "demerger": 2.0, "acquisition": 1.2,
    "rate cut": 2.2, "stimulus": 2.0, "tariff cut": 2.5, "breakthrough": 2.0,
    "rally": 1.5, "surges": 1.8, "soars": 2.0, "record high": 1.8,
    "deleveraging": 2.0, "debt reduction": 2.0, "guidance raised": 3.0,
    "anti-dumping": 2.5, "safeguard duty": 2.5, "export growth": 1.8,
}

BEARISH_TERMS = {
    "import alert": -3.5, "warning letter": -3.5, "form 483": -2.5, "observation": -1.5,
    "downgrade": -2.8, "cuts target": -2.2, "sell rating": -2.5, "underperform": -2.2,
    "profit falls": -2.8, "profit drops": -2.8, "misses estimates": -2.8, "loss widens": -3.0,
    "guidance cut": -3.2, "margin squeeze": -2.5, "margin pressure": -2.2,
    "penalty": -2.5, "fine": -2.0, "fraud": -4.0, "probe": -2.5, "antitrust": -2.5,
    "ban": -2.8, "export curb": -2.8, "tariff hike": -2.8, "windfall tax": -2.8,
    "crude spike": -2.2, "oil surges": -2.2, "inflation spike": -2.0, "rate hike": -2.5,
    "strike": -2.0, "recall": -2.5, "pledge": -2.0, "resigns": -2.0,
    "dumping": -2.2, "price war": -2.5, "slumps": -2.0, "plunges": -2.5, "crashes": -3.0,
    "default": -3.8, "delay": -1.5, "layoff": -1.8, "tax demand": -2.2,
}

GLOBAL_QUERIES = [
    ("US Fed interest rates global markets", "Global Macro"),
    ("Brent crude oil price outlook", "Oil & Gas / Macro"),
    ("USD INR rupee dollar Reserve Bank India", "Macro / FX"),
    ("India stock market Nifty global cues", "India Equity"),
    ("China steel exports tariffs global trade", "Metals / Trade"),
    ("US tariffs pharma IT services India", "Exports / IT & Pharma"),
]

SECTOR_QUERIES = {
    "Banking": "India banking sector RBI credit deposit NIM",
    "NBFC": "India NBFC lending microfinance RBI news",
    "IT": "India IT services sector TCS Infosys AI demand",
    "Pharma": "India pharma sector USFDA approvals specialty drugs",
    "Defence": "India defence sector orders HAL BEL indigenisation",
    "Auto": "India auto sector EV SUV sales volume",
    "FMCG": "India FMCG rural demand consumption inflation",
    "Telecom": "India telecom sector tariff ARPU 5G Jio Airtel",
    "Metals & Mining": "India metals mining zinc steel aluminium LME prices",
    "Metals": "India steel sector prices China exports safeguard duty",
    "Power": "India power sector peak demand thermal solar renewable",
    "Oil & Gas": "India oil gas refining GRM crude price",
    "Capital Goods": "India infrastructure capex EPC order book",
    "Cement": "India cement sector prices UltraTech demand",
    "Consumer Tech": "India quick commerce Blinkit Zomato Swiggy news",
    "Consumer Durables": "India paints jewellery retail Titan Asian Paints",
    "Retail": "India retail grocery DMart quick commerce",
    "Real Estate": "India luxury real estate NCR DLF sales",
    "Aviation": "India aviation IndiGo ATF jet fuel passenger traffic",
}


def fetch_rss(query, max_items=5):
    q = urllib.parse.quote_plus(query)
    url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    items = []
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for item in root.findall(".//item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            source = (item.findtext("source") or "").strip()
            # Remove trailing " - Source" duplicated in Google News titles
            if source and title.endswith(" - " + source):
                title = title[: -(len(source) + 3)].strip()
            if title:
                items.append({"title": title, "link": link, "pubDate": pub, "source": source or "News"})
    except Exception as exc:
        print(f"RSS skip ({query}): {exc}", file=sys.stderr)
    return items


def analyze_headline(title):
    t = title.lower()
    score = 0.0
    hits = []
    for phrase, w in BULLISH_TERMS.items():
        if phrase in t:
            score += w
            hits.append(f"+{phrase}")
    for phrase, w in BEARISH_TERMS.items():
        if phrase in t:
            score += w
            hits.append(phrase)

    score = round(max(-5.0, min(5.0, score)), 2)
    if score >= 1.2:
        sentiment = "Bullish"
    elif score <= -1.2:
        sentiment = "Bearish"
    else:
        sentiment = "Neutral"

    abs_s = abs(score)
    impact = "High" if abs_s >= 2.8 else ("Medium" if abs_s >= 1.5 else "Low")
    if hits:
        reason = f"Key signal(s): {', '.join(hits[:3])}."
    elif sentiment == "Neutral":
        reason = "Informational sector/company update with muted directional catalyst."
    else:
        reason = f"{sentiment} headline tone."
    return {"score": score, "sentiment": sentiment, "impact": impact, "reason": reason}


def enrich(items, tag_key=None, tag_val=None):
    out = []
    seen = set()
    for it in items:
        norm = re.sub(r"\W+", " ", it["title"].lower()).strip()[:80]
        if norm in seen:
            continue
        seen.add(norm)
        meta = analyze_headline(it["title"])
        rec = {**it, **meta}
        if tag_key:
            rec[tag_key] = tag_val
        out.append(rec)
    return out


def main():
    now_ist = datetime.now(IST).strftime("%d-%b-%Y %H:%M IST")

    # 1. Global Macro News
    global_macro = []
    for q, theme in GLOBAL_QUERIES:
        global_macro.extend(enrich(fetch_rss(q, max_items=3), "theme", theme))

    # 2. Sector News
    sectors_out = {}
    for sec, q in SECTOR_QUERIES.items():
        arts = enrich(fetch_rss(q, max_items=5), "sector", sec)
        avg_s = round(sum(a["score"] for a in arts) / len(arts), 2) if arts else 0.0
        bull_c = sum(1 for a in arts if a["sentiment"] == "Bullish")
        bear_c = sum(1 for a in arts if a["sentiment"] == "Bearish")
        lbl = "Bullish" if avg_s >= 0.6 else ("Bearish" if avg_s <= -0.6 else "Neutral")
        sectors_out[sec] = {
            "sector": sec,
            "avgScore": avg_s,
            "sentiment": lbl,
            "bullishCount": bull_c,
            "bearishCount": bear_c,
            "headlines": arts,
        }

    # 3. Stock-specific News (reads current Top 50 from data/nse_data.json)
    universe = []
    if os.path.exists("data/nse_data.json"):
        try:
            with open("data/nse_data.json", "r", encoding="utf-8") as f:
                universe = json.load(f).get("universe", [])[:50]
        except Exception as e:
            print(f"Could not read nse_data.json: {e}", file=sys.stderr)

    stocks_out = {}
    for s in universe:
        sym = s.get("symbol", "")
        comp = s.get("company", sym)
        sec = s.get("sector", "Equity")
        arts = enrich(fetch_rss(f'"{comp}" NSE stock OR shares', max_items=4), "symbol", sym)
        stk_avg = sum(a["score"] for a in arts) / len(arts) if arts else 0.0
        sec_avg = sectors_out.get(sec, {}).get("avgScore", 0.0)
        # Blended delta capped at [-6, +6] fed into Technical Score
        net_delta = round(max(-6.0, min(6.0, stk_avg * 1.4 + sec_avg * 0.6)), 2)
        high_bear = any(a["sentiment"] == "Bearish" and a["impact"] == "High" for a in arts)
        high_bull = any(a["sentiment"] == "Bullish" and a["impact"] == "High" for a in arts)
        sent = "Bullish" if net_delta >= 1.0 else ("Bearish" if net_delta <= -1.0 else "Neutral")
        stocks_out[sym] = {
            "symbol": sym,
            "company": comp,
            "sector": sec,
            "sentiment": sent,
            "netDelta": net_delta,
            "highImpactBearish": high_bear,
            "highImpactBullish": high_bull,
            "headlines": arts,
        }

    payload = {
        "updatedAtIST": now_ist,
        "source": "Real-Time Google News RSS Agent (Global Macro + Sectors + Top 50 Stocks)",
        "globalMacro": global_macro[:18],
        "sectors": sectors_out,
        "stocks": stocks_out,
    }

    os.makedirs("data", exist_ok=True)
    with open("data/news_intel.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote data/news_intel.json: {len(global_macro)} macro, {len(sectors_out)} sectors, {len(stocks_out)} stocks at {now_ist}")


if __name__ == "__main__":
    main()
