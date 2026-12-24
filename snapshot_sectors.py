#!/usr/bin/env python3
"""Build the data for the Sectors page: sector and country ETF charts, top holdings and
momentum signals.

Writes (under site/data/sectors/):
  sectors.json      ETF lists, top holdings, signal scores and the risk-on/risk-off read
  <TICKER>.json     price bars: "d" = 10 years daily, "w" = all weekly, "m" = all monthly

Ported from the author's earlier ETF Dashboard (a Flask app), with the same ETF lists and
scoring, but prices come from Yahoo's free chart API instead of a paid feed.
If too many ETFs fail to download the script exits with an error, so the previous
published snapshot stays online.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import requests
import yfinance as yf

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "site", "data", "sectors")
# Same header as the screener engine. Yahoo answers 429 to a full Chrome user agent
# string (checked 2026-12-24), so don't "upgrade" this.
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

SECTOR_ETFS = {
    "XLB": "Materials", "XLC": "Communication Services", "XLE": "Energy",
    "XLF": "Financials", "XLI": "Industrials", "XLK": "Technology",
    "XLP": "Consumer Staples", "XLU": "Utilities", "XLV": "Health Care",
    "XLY": "Consumer Discretionary", "XHB": "Homebuilders",
    "XME": "Metals & Mining", "XOP": "Oil & Gas Exploration", "XRT": "Retail",
    "KBE": "Banks", "KRE": "Regional Banks", "IBB": "Biotech",
    "IYR": "Real Estate", "IYT": "Transportation", "ITA": "Aerospace & Defense",
    "IGV": "Software", "SMH": "Semiconductors", "GDX": "Gold Miners",
    "SLV": "Silver", "GLD": "Gold", "URA": "Uranium", "TAN": "Solar Energy",
    "ARKK": "Innovation (ARK)", "HACK": "Cybersecurity", "JETS": "Airlines",
    "PAVE": "Infrastructure Development", "COPX": "Copper Miners",
    "LIT": "Lithium & Battery Tech", "BITO": "Bitcoin Strategy",
}
COUNTRY_ETFS = {
    "EWJ": "Japan", "KWEB": "China Internet", "MCHI": "China Large-Cap",
    "EWZ": "Brazil", "INDA": "India", "EWT": "Taiwan",
    "EFA": "Developed Markets ex-US", "EEM": "Emerging Markets",
    "EWG": "Germany", "EWY": "South Korea",
}
RISK_ON = ("XLC", "XLY", "XLK", "XHB", "XRT", "IBB", "IGV", "SMH", "ARKK", "HACK", "JETS",
           "LIT", "BITO", "TAN", "XME", "XOP", "COPX", "URA", "KWEB", "EWT", "EWY", "EWZ", "INDA")
RISK_OFF = ("XLP", "XLU", "XLV", "GLD", "SLV", "GDX", "IYR", "EWJ", "EWG")
# Single-asset funds have no stock holdings to list.
SINGLE_ASSET = {
    "GLD": [{"ticker": "Gold", "name": "Physical Gold Bullion", "weight": 100.0}],
    "SLV": [{"ticker": "Silver", "name": "Physical Silver Bullion", "weight": 100.0}],
    "BITO": [{"ticker": "BTC", "name": "Bitcoin Futures (CME)", "weight": 100.0}],
}
MAX_FAILURES = 4


def risk_class(ticker):
    if ticker in RISK_ON:
        return "risk-on"
    if ticker in RISK_OFF:
        return "risk-off"
    return "neutral"


# ── Prices ──────────────────────────────────────────────────────────────────

def fetch_bars(ticker, interval, range_):
    """Dividend- and split-adjusted OHLCV bars from Yahoo's chart API."""
    params = {"interval": interval, "events": "div,splits", "includePrePost": "false"}
    if range_ == "max":
        # range=max quietly turns weekly bars into monthly ones; explicit dates don't.
        params.update(period1=0, period2=int(time.time()))
    else:
        params["range"] = range_
    for attempt in range(3):
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
                         params=params, headers=UA, timeout=20)
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        break
    else:
        raise RuntimeError("Yahoo kept answering 429")
    result = r.json()["chart"]["result"][0]
    if result["meta"]["symbol"].upper() != ticker:
        raise RuntimeError(f"asked for {ticker}, got {result['meta']['symbol']}")
    if result["meta"].get("dataGranularity") != interval:
        raise RuntimeError(f"asked for {interval} bars, got {result['meta'].get('dataGranularity')}")
    quote = result["indicators"]["quote"][0]
    adj = (result["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    bars = {}
    for i, ts in enumerate(result.get("timestamp") or []):
        o, h, l, c = (quote[k][i] for k in ("open", "high", "low", "close"))
        if None in (o, h, l, c):
            continue
        f = adj[i] / c if adj and adj[i] else 1.0
        day = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
        # Yahoo can repeat the current week/month as a second bar; the later one wins.
        bars[day] = {"time": day, "open": round(o * f, 2), "high": round(h * f, 2),
                     "low": round(l * f, 2), "close": round(c * f, 2),
                     "volume": int(quote["volume"][i] or 0)}
    return list(bars.values())


# ── Holdings ────────────────────────────────────────────────────────────────

def fetch_holdings(ticker):
    if ticker in SINGLE_ASSET:
        return SINGLE_ASSET[ticker]
    try:
        df = yf.Ticker(ticker).funds_data.top_holdings
        return [{"ticker": sym, "name": row["Name"], "weight": round(row["Holding Percent"] * 100, 2)}
                for sym, row in df.iterrows()]
    except Exception as exc:
        print(f"  holdings {ticker}: {exc}", flush=True)
        return []


# ── Signals (same scoring as the ETF Dashboard) ─────────────────────────────

def rsi(closes, period=14):
    if len(closes) < period + 1:
        return 50.0
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(d, 0) for d in deltas]
    losses = [abs(min(d, 0)) for d in deltas]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    return 100 - 100 / (1 + avg_gain / avg_loss)


def ema(closes, period):
    k = 2 / (period + 1)
    out = [closes[0]]
    for c in closes[1:]:
        out.append(c * k + out[-1] * (1 - k))
    return out


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


def linear_score(val, lo, hi):
    return clamp(1 + 9 * (val - lo) / (hi - lo), 1, 10)


def signal(ticker, description, daily, group):
    if len(daily) < 50:
        return None
    closes = [b["close"] for b in daily]
    price = closes[-1]
    r = rsi(closes)
    if r < 30:
        rsi_score = clamp(linear_score(r, 0, 30) * 2 / 10, 1, 2)
    elif r < 50:
        rsi_score = 3 + (r - 30) / 20
    elif r < 70:
        rsi_score = 5 + 2 * (r - 50) / 20
    else:
        rsi_score = 7 + 3 * (r - 70) / 30
    rsi_score = clamp(rsi_score, 1, 10)
    ema21 = ema(closes, 21)[-1]
    ema_score = linear_score((price - ema21) / ema21 * 100, -10, 10)
    month_ago = closes[max(0, len(closes) - 22)]
    ret_1m = (price - month_ago) / month_ago * 100
    ret_score = linear_score(ret_1m, -15, 15)
    recent = daily[-10:]
    up_vol = sum(b["volume"] for b in recent if b["close"] >= b["open"])
    total_vol = sum(b["volume"] for b in recent)
    up_ratio = up_vol / total_vol if total_vol else 0.5
    flow = "Accum" if up_ratio > 0.58 else "Distrib" if up_ratio < 0.42 else "Neutral"
    return {"ticker": ticker, "description": description, "group": group,
            "price": round(price, 2), "change_1m": round(ret_1m, 2),
            "risk_class": risk_class(ticker),
            "momentum": round(rsi_score * 0.4 + ema_score * 0.3 + ret_score * 0.3, 1),
            "rs": 5.0, "flow": flow}


def regime(results):
    avg_ret = sum(r["change_1m"] for r in results) / len(results)
    for r in results:
        r["rs"] = round(linear_score(r["change_1m"] - avg_ret, -10, 10), 1)

    def breadth(rows):
        return sum(1 for r in rows if r["momentum"] >= 5.5) / len(rows) * 100 if rows else 0

    def avg_mom(rows):
        return round(sum(r["momentum"] for r in rows) / len(rows), 1) if rows else 0

    on = [r for r in results if r["risk_class"] == "risk-on"]
    off = [r for r in results if r["risk_class"] == "risk-off"]
    on_b, off_b = breadth(on), breadth(off)
    if on_b > 50 and off_b < 50:
        label = "RISK-ON"
    elif off_b > 50 and on_b < 50:
        label = "RISK-OFF"
    elif on_b < 40 and off_b < 40:
        label = "LIQUIDATION"
    else:
        label = "MIXED"
    return {"label": label, "risk_on_avg_mom": avg_mom(on), "risk_off_avg_mom": avg_mom(off),
            "risk_on_breadth": round(on_b, 1), "risk_off_breadth": round(off_b, 1),
            "accum_count": sum(1 for r in results if r["flow"] == "Accum"),
            "distrib_count": sum(1 for r in results if r["flow"] == "Distrib")}


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = [("sector", SECTOR_ETFS), ("intl", COUNTRY_ETFS)]
    failed, signals, holdings = [], [], {}
    for group, registry in groups:
        for ticker, description in registry.items():
            try:
                bars = {"d": fetch_bars(ticker, "1d", "10y"),
                        "w": fetch_bars(ticker, "1wk", "max"),
                        "m": fetch_bars(ticker, "1mo", "max")}
                if not bars["d"]:
                    raise RuntimeError("no daily bars")
            except Exception as exc:
                failed.append(f"{ticker}: {exc}")
                print(f"  FAILED {ticker}: {exc}", flush=True)
                continue
            with open(os.path.join(OUT, f"{ticker}.json"), "w") as f:
                json.dump(bars, f, separators=(",", ":"))
            sig = signal(ticker, description, bars["d"], group)
            if sig:
                signals.append(sig)
            holdings[ticker] = fetch_holdings(ticker)
            print(f"  {ticker}: {len(bars['d'])} daily bars, {len(holdings[ticker])} holdings", flush=True)
            time.sleep(0.2)

    if len(failed) > MAX_FAILURES:
        raise SystemExit(f"{len(failed)} ETFs failed, keeping the previous snapshot: {failed}")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "etfs": [{"ticker": t, "description": d} for t, d in SECTOR_ETFS.items()],
        "intl_etfs": [{"ticker": t, "description": d} for t, d in COUNTRY_ETFS.items()],
        "holdings": holdings,
        "signals": {"regime": regime(signals), "etfs": signals},
        "failed": failed,
    }
    with open(os.path.join(OUT, "sectors.json"), "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"sectors: {len(signals)} ETFs scored, {len(failed)} failed, "
          f"{sum(1 for h in holdings.values() if not h)} without holdings", flush=True)


if __name__ == "__main__":
    sys.exit(main())
