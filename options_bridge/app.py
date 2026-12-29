"""
Terminal — Cloud-Ready Read-Only Upstox Index Options Bridge
Zero local Python required on laptop/tablet when deployed on Render (free tier).
Streams real-time index option chains (NIFTY, BANKNIFTY, SENSEX), put-call-parity
synthetic-forward Black-Scholes Greeks, and fast macro/event news alerts.
"""
import math
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse

load_dotenv()

IST = timezone(timedelta(hours=5, minutes=30))
UPSTOX_API_KEY = os.getenv("UPSTOX_API_KEY", "").strip()
UPSTOX_API_SECRET = os.getenv("UPSTOX_API_SECRET", "").strip()
REDIRECT_URI = os.getenv("REDIRECT_URI", "").strip()
BRIDGE_PASSCODE = os.getenv("BRIDGE_PASSCODE", "").strip()
TERMINAL_ORIGIN = os.getenv("TERMINAL_ORIGIN", "*").strip()

# In-memory daily session (resets when server restarts or day rolls over)
SESSION: Dict[str, Any] = {
    "access_token": os.getenv("UPSTOX_ACCESS_TOKEN", "").strip() or None,
    "token_date": None,
    "last_login_ist": None,
}
NEWS_CACHE: Dict[str, Any] = {"ts": 0.0, "data": []}
CHAIN_CACHE: Dict[str, Dict[str, Any]] = {}

INDEX_KEYS = {
    "NIFTY": {"instrument_key": "NSE_INDEX|Nifty 50", "lot_size": 65, "step": 50, "cycle": "Weekly (Tue)"},
    "BANKNIFTY": {"instrument_key": "NSE_INDEX|Nifty Bank", "lot_size": 30, "step": 100, "cycle": "Monthly (Last Tue)"},
    "SENSEX": {"instrument_key": "BSE_INDEX|SENSEX", "lot_size": 20, "step": 100, "cycle": "Weekly (Thu)"},
}

app = FastAPI(title="Terminal Options Bridge (Read-Only)", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[TERMINAL_ORIGIN, "http://localhost:8000", "http://127.0.0.1:8000"] if TERMINAL_ORIGIN != "*" else ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def now_ist_str() -> str:
    return datetime.now(IST).strftime("%d-%b-%Y %H:%M:%S IST")


def check_auth(x_passcode: Optional[str], passcode_q: Optional[str]) -> None:
    if not BRIDGE_PASSCODE:
        return
    supplied = (x_passcode or passcode_q or "").strip()
    if supplied != BRIDGE_PASSCODE:
        raise HTTPException(status_code=401, detail="Invalid bridge passcode")


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_greeks(forward: float, strike: float, t_years: float, iv: float, r: float = 0.065, opt_type: str = "CE") -> Dict[str, float]:
    """Black-76 (forward-anchored) Greeks — avoids raw-spot skew bug."""
    if forward <= 0 or strike <= 0 or t_years <= 1e-6 or iv <= 1e-4:
        intrinsic = max(0.0, forward - strike) if opt_type == "CE" else max(0.0, strike - forward)
        return {
            "delta": 1.0 if (opt_type == "CE" and intrinsic > 0) else (-1.0 if (opt_type == "PE" and intrinsic > 0) else 0.0),
            "gamma": 0.0, "theta": 0.0, "vega": 0.0,
        }
    sqrt_t = math.sqrt(t_years)
    df = math.exp(-r * t_years)
    d1 = (math.log(forward / strike) + 0.5 * iv * iv * t_years) / (iv * sqrt_t)
    d2 = d1 - iv * sqrt_t
    pdf = norm_pdf(d1)
    if opt_type == "CE":
        delta = df * norm_cdf(d1)
        price = df * (forward * norm_cdf(d1) - strike * norm_cdf(d2))
    else:
        delta = -df * norm_cdf(-d1)
        price = df * (strike * norm_cdf(-d2) - forward * norm_cdf(-d1))
    gamma = df * pdf / (forward * iv * sqrt_t)
    vega = df * forward * pdf * sqrt_t / 100.0  # per 1% IV move
    theta = (-(df * forward * pdf * iv) / (2.0 * sqrt_t) + r * price) / 365.0
    return {"delta": round(delta, 4), "gamma": round(gamma, 6), "theta": round(theta, 2), "vega": round(vega, 2)}


EVENT_KEYWORDS = [
    "rbi", "monetary policy", "repo rate", "fed", "fomc", "cpi", "inflation",
    "budget", "gdp", "payroll", "election", "tariff", "war", "geopolitic", "crude oil"
]
BULL_WORDS = ["rally", "surge", "jump", "gain", "inflow", "cut rate", "rate cut", "upgrade", "beat", "strong", "stimulus", "easing"]
BEAR_WORDS = ["crash", "plunge", "fall", "drop", "outflow", "selloff", "hike", "miss", "downgrade", "tension", "sanction", "spike", "deficit"]


def fetch_macro_news(force: bool = False) -> List[Dict[str, Any]]:
    now = time.time()
    if not force and (now - NEWS_CACHE["ts"] < 90) and NEWS_CACHE["data"]:
        return NEWS_CACHE["data"]
    queries = [
        ("India Macro & Nifty", "Nifty 50 OR RBI OR FII flows India stock market"),
        ("Global Fed & CPI", "Federal Reserve OR US CPI OR S&P 500 market today"),
        ("Crude & INR", "Brent crude oil price OR USD INR rupee"),
    ]
    items: List[Dict[str, Any]] = []
    seen = set()
    for theme, q in queries:
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.text)
            for item in root.findall(".//item")[:5]:
                title = (item.findtext("title") or "").strip()
                if not title or title in seen:
                    continue
                seen.add(title)
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                tl = title.lower()
                is_event = any(k in tl for k in EVENT_KEYWORDS)
                bull_hits = sum(1 for w in BULL_WORDS if w in tl)
                bear_hits = sum(1 for w in BEAR_WORDS if w in tl)
                sent = "Bullish" if bull_hits > bear_hits else ("Bearish" if bear_hits > bull_hits else "Neutral")
                score = max(-3, min(3, bull_hits - bear_hits))
                items.append({
                    "theme": theme,
                    "title": title,
                    "link": link,
                    "pubDate": pub,
                    "sentiment": sent,
                    "score": score,
                    "eventRisk": is_event,
                })
        except Exception:
            continue
    NEWS_CACHE["ts"] = now
    NEWS_CACHE["data"] = items[:15]
    return NEWS_CACHE["data"]


def is_token_valid_today() -> bool:
    return bool(SESSION["access_token"])


@app.get("/health")
def health():
    return {
        "ok": True,
        "timeIST": now_ist_str(),
        "upstoxConfigured": bool(UPSTOX_API_KEY and UPSTOX_API_SECRET and REDIRECT_URI),
        "authenticated": is_token_valid_today(),
        "lastLoginIST": SESSION["last_login_ist"],
    }


@app.get("/auth/login")
def auth_login():
    if not (UPSTOX_API_KEY and REDIRECT_URI):
        raise HTTPException(status_code=500, detail="Set UPSTOX_API_KEY, UPSTOX_API_SECRET, and REDIRECT_URI in Render env vars.")
    url = (
        "https://api.upstox.com/v2/login/authorization/dialog"
        f"?response_type=code&client_id={urllib.parse.quote(UPSTOX_API_KEY)}"
        f"&redirect_uri={urllib.parse.quote(REDIRECT_URI)}"
    )
    return RedirectResponse(url=url)


@app.get("/auth/callback", response_class=HTMLResponse)
def auth_callback(code: str = Query(...)):
    resp = requests.post(
        "https://api.upstox.com/v2/login/authorization/token",
        headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
        data={
            "code": code,
            "client_id": UPSTOX_API_KEY,
            "client_secret": UPSTOX_API_SECRET,
            "redirect_uri": REDIRECT_URI,
            "grant_type": "authorization_code",
        },
        timeout=15,
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=400, detail=f"Upstox token exchange failed: {resp.text[:300]}")
    payload = resp.json()
    token = payload.get("access_token")
    if not token:
        raise HTTPException(status_code=400, detail="No access_token returned by Upstox.")
    SESSION["access_token"] = token
    SESSION["token_date"] = datetime.now(IST).strftime("%Y-%m-%d")
    SESSION["last_login_ist"] = now_ist_str()
    return HTMLResponse(
        "<div style='font-family:system-ui;background:#020617;color:#e2e8f0;padding:40px;text-align:center'>"
        "<h2 style='color:#2dd4bf'>Upstox Connected (Read-Only)</h2>"
        f"<p>Session active at {SESSION['last_login_ist']}.</p>"
        "<p>You can close this tab and return to <strong>Terminal → Options Lab</strong> on your laptop or tablet.</p>"
        "</div>"
    )


def upstox_headers() -> Dict[str, str]:
    if not is_token_valid_today():
        raise HTTPException(status_code=401, detail="Not logged in to Upstox today. Click 'Login with Upstox'.")
    return {"Accept": "application/json", "Authorization": f"Bearer {SESSION['access_token']}"}


def parse_expiry_ymd(raw_exp) -> Optional[str]:
    """Normalize Upstox expiry string (YYYY-MM-DD, ISO datetime, or epoch ms) into YYYY-MM-DD."""
    if raw_exp is None:
        return None
    if isinstance(raw_exp, (int, float)) and math.isfinite(raw_exp) and raw_exp > 1e9:
        ts = raw_exp / 1000.0 if raw_exp > 1e12 else raw_exp
        return datetime.fromtimestamp(ts, tz=IST).strftime("%Y-%m-%d")
    s = str(raw_exp).strip()
    if not s:
        return None
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        cand = s[:10]
        try:
            datetime.strptime(cand, "%Y-%m-%d")
            return cand
        except ValueError:
            return None
    return None


def compute_dte_days_ist(exp_ymd: str) -> float:
    """Compute exact fractional days to 15:30 IST expiry (never missing, never NaN)."""
    exp_dt = datetime.strptime(exp_ymd + " 15:30:00", "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
    secs = (exp_dt - datetime.now(IST)).total_seconds()
    return round(max(0.0, secs / 86400.0), 4)


def get_nearest_expiry(symbol: str) -> str:
    meta = INDEX_KEYS[symbol]
    r = requests.get(
        "https://api.upstox.com/v2/option/contract",
        params={"instrument_key": meta["instrument_key"]},
        headers=upstox_headers(),
        timeout=12,
    )
    if r.status_code == 401:
        SESSION["access_token"] = None
        raise HTTPException(status_code=401, detail="Upstox token expired. Log in again.")
    r.raise_for_status()
    rows = r.json().get("data", [])
    now_ist = datetime.now(IST)
    today = now_ist.strftime("%Y-%m-%d")
    valid_exps = sorted({d for x in rows if (d := parse_expiry_ymd(x.get("expiry"))) and d >= today})
    # Skip today's expiry automatically once 15:30 IST close has passed
    active = []
    for d in valid_exps:
        exp_dt = datetime.strptime(d + " 15:30:00", "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
        if exp_dt > now_ist:
            active.append(d)
    if not active:
        raise HTTPException(status_code=404, detail=f"No active expiries found for {symbol}.")
    return active[0]


@app.get("/api/news")
def api_news(force: bool = False, x_passcode: Optional[str] = Header(default=None), passcode: Optional[str] = Query(default=None)):
    check_auth(x_passcode, passcode)
    return {"updatedAtIST": now_ist_str(), "items": fetch_macro_news(force=force)}


@app.get("/api/option-chain")
def api_option_chain(
    symbol: str = Query(default="NIFTY"),
    expiry: Optional[str] = Query(default=None),
    x_passcode: Optional[str] = Header(default=None),
    passcode: Optional[str] = Query(default=None),
):
    check_auth(x_passcode, passcode)
    sym = symbol.upper().strip()
    if sym not in INDEX_KEYS:
        raise HTTPException(status_code=400, detail="Only NIFTY, BANKNIFTY, and SENSEX are supported.")

    cache_key = f"{sym}:{expiry or 'NEAR'}"
    cached = CHAIN_CACHE.get(cache_key)
    if cached and (time.time() - cached["ts"] < 4.0):
        payload_c = dict(cached["payload"])
        if payload_c.get("expiry"):
            payload_c["dteDays"] = compute_dte_days_ist(payload_c["expiry"])
        return payload_c

    meta = INDEX_KEYS[sym]
    exp = parse_expiry_ymd(expiry) if expiry else get_nearest_expiry(sym)
    if not exp:
        raise HTTPException(status_code=400, detail=f"Invalid expiry format for {sym}: {expiry}")
    r = requests.get(
        "https://api.upstox.com/v2/option/chain",
        params={"instrument_key": meta["instrument_key"], "expiry_date": exp},
        headers=upstox_headers(),
        timeout=12,
    )
    if r.status_code == 401:
        SESSION["access_token"] = None
        raise HTTPException(status_code=401, detail="Upstox token expired. Log in again.")
    r.raise_for_status()
    raw_rows = r.json().get("data", [])
    if not raw_rows:
        raise HTTPException(status_code=502, detail="Empty option chain received from Upstox.")

    spot = float(raw_rows[0].get("underlying_spot_price") or 0.0)
    # Exact DTE in IST (15:30:00 close) — validated finite float, never missing
    dte_days = compute_dte_days_ist(exp)
    t_years = max(0.0001, dte_days / 365.0)

    # Derive synthetic forward via Put-Call Parity near ATM (avoids raw-spot Greeks skew!)
    atm_row = min(raw_rows, key=lambda x: abs(float(x.get("strike_price", 0)) - spot))
    k_atm = float(atm_row.get("strike_price", spot))
    ce_atm = float((atm_row.get("call_options") or {}).get("market_data", {}).get("ltp") or 0.0)
    pe_atm = float((atm_row.get("put_options") or {}).get("market_data", {}).get("ltp") or 0.0)
    forward = round(k_atm + (ce_atm - pe_atm) * math.exp(0.065 * t_years), 2) if (ce_atm > 0 and pe_atm > 0) else spot

    # Keep ±12 strikes around ATM for lean, fast tablet streaming
    strikes_sorted = sorted(raw_rows, key=lambda x: float(x.get("strike_price", 0)))
    atm_idx = next((i for i, x in enumerate(strikes_sorted) if float(x.get("strike_price", 0)) == k_atm), len(strikes_sorted) // 2)
    window = strikes_sorted[max(0, atm_idx - 12): atm_idx + 13]

    total_ce_oi = 0
    total_pe_oi = 0
    chain = []
    for row in window:
        k = float(row.get("strike_price", 0))
        ce_md = (row.get("call_options") or {}).get("market_data", {}) or {}
        pe_md = (row.get("put_options") or {}).get("market_data", {}) or {}
        ce_gk = (row.get("call_options") or {}).get("option_greeks", {}) or {}
        pe_gk = (row.get("put_options") or {}).get("option_greeks", {}) or {}
        ce_iv = float(ce_gk.get("iv") or 0.0) / 100.0 if float(ce_gk.get("iv") or 0.0) > 1.5 else float(ce_gk.get("iv") or 0.14)
        pe_iv = float(pe_gk.get("iv") or 0.0) / 100.0 if float(pe_gk.get("iv") or 0.0) > 1.5 else float(pe_gk.get("iv") or 0.14)
        ce_oi = int(ce_md.get("oi") or 0)
        pe_oi = int(pe_md.get("oi") or 0)
        total_ce_oi += ce_oi
        total_pe_oi += pe_oi
        chain.append({
            "strike": k,
            "ce": {
                "ltp": float(ce_md.get("ltp") or 0.0),
                "bid": float(ce_md.get("bid_price") or ce_md.get("ltp") or 0.0),
                "ask": float(ce_md.get("ask_price") or ce_md.get("ltp") or 0.0),
                "oi": ce_oi,
                "oiChg": int(ce_md.get("oi", 0) - ce_md.get("prev_oi", 0)) if ce_md.get("prev_oi") is not None else 0,
                "vol": int(ce_md.get("volume") or 0),
                "iv": round(ce_iv * 100.0, 2),
                "greeks": bs_greeks(forward, k, t_years, ce_iv, 0.065, "CE"),
            },
            "pe": {
                "ltp": float(pe_md.get("ltp") or 0.0),
                "bid": float(pe_md.get("bid_price") or pe_md.get("ltp") or 0.0),
                "ask": float(pe_md.get("ask_price") or pe_md.get("ltp") or 0.0),
                "oi": pe_oi,
                "oiChg": int(pe_md.get("oi", 0) - pe_md.get("prev_oi", 0)) if pe_md.get("prev_oi") is not None else 0,
                "vol": int(pe_md.get("volume") or 0),
                "iv": round(pe_iv * 100.0, 2),
                "greeks": bs_greeks(forward, k, t_years, pe_iv, 0.065, "PE"),
            },
        })

    pcr = round(total_pe_oi / max(1, total_ce_oi), 2)
    atm_iv = round(float(atm_row.get("call_options", {}).get("option_greeks", {}).get("iv") or 14.0), 2)
    if atm_iv < 1.5:
        atm_iv = round(atm_iv * 100.0, 2)

    payload = {
        "symbol": sym,
        "expiry": exp,
        "cycle": meta["cycle"],
        "lotSize": meta["lot_size"],
        "step": meta["step"],
        "spot": spot,
        "forward": forward,
        "dteDays": dte_days,
        "dteSource": "exact_expiry_ist",
        "pcr": pcr,
        "atmIv": atm_iv,
        "source": "Upstox LIVE",
        "fetchedAtEpochMs": int(time.time() * 1000),
        "fetchedAtIST": now_ist_str(),
        "chain": chain,
        "news": fetch_macro_news(force=False),
    }
    CHAIN_CACHE[cache_key] = {"ts": time.time(), "payload": payload}
    return payload
