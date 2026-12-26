#!/usr/bin/env python3
"""Run every screen over the S&P 500 and the Nasdaq 100 and save the results as JSON.

Writes (under site/data/):
  screener_spy.json, screener_qqq.json   results of all screens, both bull and bear
  table_spy.json, table_qqq.json         one row per index member: company, sector, market cap,
                                         price stats (returns, EMA distances, ADR, volume)
  charts/<TICKER>.json                   5 years of daily prices for every index member

The static pages in site/ read these files; nothing here runs in the visitor's browser.
If a scan looks incomplete the script exits with an error, so the previous published
snapshot stays online instead of being replaced by a broken one.
"""
import inspect
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(ROOT, "engine")
OUT = os.path.join(ROOT, "site", "data")
sys.path.insert(0, ENGINE)

import combined_screener as cs  # noqa: E402
from tv_scanner import prefilter_universe  # noqa: E402

UNIVERSES = {"spy": "S&P 500", "qqq": "Nasdaq 100"}
TV_MIN_UNIVERSE = 150          # only pre-filter big universes
MIN_COVERAGE = 85.0            # % of tickers that must download, or the scan is rejected
CHART_YEARS = "5y"
# Screens that can't match anything in the S&P 500 / Nasdaq 100: ETF Scan needs an
# ETF list and Low Liq / High ADR needs stocks trading $1-50M a day. They stay in
# the private app, where those universes exist.
SKIP_SCREENS = {"etf_scan", "low_liq_adr"}


def sanitize(obj):
    """Make results JSON-safe: NaN/inf -> 0, numpy types -> plain Python."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return 0.0 if (v != v or v in (float("inf"), float("-inf"))) else v
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def scan_universe(universe):
    started = time.time()
    tickers = cs.FETCH_FUNCTIONS[universe]()
    members = [t for t in tickers if t != "SPY"]
    if len(tickers) < 80:
        raise RuntimeError(f"{universe}: only {len(tickers)} tickers fetched")
    print(f"[{universe}] {len(tickers)} tickers", flush=True)

    screens = {k: v for k, v in cs.discover_screeners().items() if k not in SKIP_SCREENS}
    if len(screens) < 10:
        raise RuntimeError(f"only {len(screens)} screens loaded")

    tv_data = {}
    has_tv_native = any(getattr(s.get("module"), "TV_NATIVE", False) for s in screens.values())
    if has_tv_native or len(tickers) > TV_MIN_UNIVERSE:
        try:
            tickers, tv_data = prefilter_universe(tickers)
            print(f"[{universe}] {len(tickers)} tickers after the TradingView quality filter", flush=True)
        except Exception as exc:
            print(f"[{universe}] TradingView pre-filter failed ({exc}); using the full list", flush=True)

    tv_native = {k for k, s in screens.items()
                 if tv_data and getattr(s.get("module"), "TV_NATIVE", False)}
    groups = defaultdict(list)
    for key, s in screens.items():
        if key not in tv_native:
            groups[(s["data_params"]["period"], s["data_params"]["interval"])].append(key)

    downloaded = cs.download_for_groups(tickers, list(groups.keys()))
    downloaded = {k: v for k, v in downloaded.items() if v is not None}

    wanted = {t for t in tickers if t != "SPY"}
    got = set()
    for frame in downloaded.values():
        if hasattr(frame.columns, "get_level_values"):
            got |= set(frame.columns.get_level_values(0))
    coverage = round(len(got & wanted) / len(wanted) * 100, 1) if wanted else 0.0
    missing = len(wanted) - len(got & wanted)
    print(f"[{universe}] download coverage {coverage}% ({missing} missing)", flush=True)
    if coverage < MIN_COVERAGE:
        raise RuntimeError(f"{universe}: coverage {coverage}% is below {MIN_COVERAGE}%")

    results = {}
    for key, s in screens.items():
        params = s["data_params"]
        if key in tv_native:
            kwargs = {"side": "both", "data": None, "tv_data": tv_data}
        else:
            kwargs = {"side": "both", "data": downloaded.get((params["period"], params["interval"]))}
            if tv_data and "tv_data" in inspect.signature(s["run_scan"]).parameters:
                kwargs["tv_data"] = tv_data
        try:
            found, _chart_data, scanned = s["run_scan"](tickers, **kwargs)
        except Exception as exc:
            print(f"[{universe}] screen {s['name']} failed: {exc}", flush=True)
            found, scanned = [], 0
        # A bull setup with negative relative strength (or a bear with positive) is noise.
        found = [r for r in found
                 if not (r.get("type") == "bullish" and (r.get("rs") or 0) < 0)
                 and not (r.get("type") == "bearish" and (r.get("rs") or 0) > 0)]
        results[key] = {"display_name": s["name"], "results": found, "scanned": scanned}

    total = sum(len(v["results"]) for v in results.values())
    scanned_any = sum(v["scanned"] for v in results.values())
    print(f"[{universe}] {total} setups across {len(results)} screens", flush=True)
    if scanned_any == 0:
        raise RuntimeError(f"{universe}: no screen scanned anything")

    payload = {
        "universe": universe,
        "universe_name": UNIVERSES[universe],
        "side": "both",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed": round(time.time() - started, 1),
        "coverage": coverage,
        "missing": missing,
        "data": sanitize(results),
    }
    with open(os.path.join(OUT, f"screener_{universe}.json"), "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    return {r["ticker"] for v in results.values() for r in v["results"]}, members


def download_charts(tickers):
    """5 years of daily bars per ticker, as compact column arrays (about 20 KB gzipped each)."""
    os.makedirs(os.path.join(OUT, "charts"), exist_ok=True)
    tickers = sorted(tickers)
    saved, missing = 0, []
    for i in range(0, len(tickers), 80):
        batch = tickers[i:i + 80]
        frame = None
        for attempt in range(3):
            try:
                frame = yf.download(batch, period=CHART_YEARS, interval="1d", group_by="ticker",
                                    progress=False, threads=True, auto_adjust=False)
                break
            except Exception as exc:
                print(f"chart batch {i // 80} attempt {attempt + 1} failed: {exc}", flush=True)
                time.sleep(5 * (attempt + 1))
        if frame is None or frame.empty:
            missing += batch
            continue
        for t in batch:
            try:
                d = frame[t] if len(batch) > 1 else frame
                d = d.dropna(subset=["Open", "High", "Low", "Close"])
                d = d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
                if len(d) < 30:
                    missing.append(t)
                    continue
                digits = 2 if float(d["Close"].iloc[-1]) >= 1 else 4
                cols = {
                    "d": [x.strftime("%Y-%m-%d") for x in d.index],
                    "o": [round(float(x), digits) for x in d["Open"]],
                    "h": [round(float(x), digits) for x in d["High"]],
                    "l": [round(float(x), digits) for x in d["Low"]],
                    "c": [round(float(x), digits) for x in d["Close"]],
                    "v": [int(x) if x == x else 0 for x in d["Volume"]],
                }
                with open(os.path.join(OUT, "charts", t.replace("/", "_") + ".json"), "w") as f:
                    json.dump(cols, f, separators=(",", ":"))
                saved += 1
            except Exception:
                missing.append(t)
    print(f"charts: {saved} saved, {len(missing)} missing", flush=True)
    if tickers and saved / len(tickers) < 0.9:
        raise RuntimeError(f"only {saved} of {len(tickers)} charts downloaded")


def fetch_company_info():
    """Company name, sector, industry and market cap for every US listing, in one
    TradingView request. Keys use the dash form (BRK-B) like the universe lists."""
    payload = {"markets": ["america"], "columns": ["name", "description", "sector", "industry", "market_cap_basic"],
               "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
               "range": [0, 20000]}
    try:
        resp = requests.post("https://scanner.tradingview.com/america/scan", json=payload,
                             headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}, timeout=30)
        resp.raise_for_status()
    except Exception as exc:
        print(f"company info lookup failed ({exc}); the table will have no names or sectors", flush=True)
        return {}
    info = {}
    for row in resp.json().get("data", []):
        name, desc, sector, industry, cap = (row.get("d") or [None] * 5)[:5]
        if name and str(name).replace(".", "-") not in info:   # biggest listing wins
            info[str(name).replace(".", "-")] = {"company": desc, "sector": sector, "industry": industry, "mcap": cap}
    print(f"company info: {len(info)} listings", flush=True)
    return info


def _ema(values, span):
    out, k = [], 2 / (span + 1)
    for i, v in enumerate(values):
        out.append(v if i == 0 else v * k + out[-1] * (1 - k))
    return out


def price_stats(c, spy_close_by_date):
    """Finviz-style numbers from one chart file. Returns in %, None when history is short."""
    cl, hi, lo, vol, dates = c["c"], c["h"], c["l"], c["v"], c["d"]
    n = len(cl)
    last = cl[-1]

    def back(k):
        return round((last / cl[-1 - k] - 1) * 100, 2) if n > k and cl[-1 - k] else None

    def sma(k):
        return sum(cl[-k:]) / k if n >= k else None

    def dist(x):
        return round((last / x - 1) * 100, 2) if x else None

    year = dates[-1][:4]
    first = next((i for i, d in enumerate(dates) if d.startswith(year)), None)
    ytd = round((last / cl[first - 1] - 1) * 100, 2) if first else None
    hi52, lo52 = max(hi[-252:]), min(lo[-252:])
    e8, e21 = _ema(cl, 8)[-1], _ema(cl, 21)[-1]
    w = min(20, n)
    adr = sum(hi[i] / lo[i] - 1 for i in range(n - w, n)) / w * 100
    avg_vol = sum(vol[-w:]) / w
    gains = [max(cl[i] - cl[i - 1], 0) for i in range(max(1, n - 14), n)]
    losses = [max(cl[i - 1] - cl[i], 0) for i in range(max(1, n - 14), n)]
    rsi = 100 - 100 / (1 + sum(gains) / sum(losses)) if sum(losses) else 100.0
    m3 = back(63)
    spy_then = spy_close_by_date.get(dates[-64]) if n > 63 else None
    spy_now = spy_close_by_date.get(dates[-1])
    rs3 = round(m3 - (spy_now / spy_then - 1) * 100, 2) if m3 is not None and spy_then and spy_now else None
    return {
        "price": last, "chg": back(1), "w1": back(5), "m1": back(21), "m3": m3, "m6": back(126),
        "y1": back(252), "ytd": ytd, "rs3": rs3,
        "off_high": dist(hi52), "off_low": dist(lo52),
        "ema8": round(e8, 2), "ema21": round(e21, 2), "d8": dist(e8), "d21": dist(e21),
        "d50": dist(sma(50)), "d200": dist(sma(200)), "rsi": round(rsi, 1), "adr": round(adr, 2),
        "avg_vol": round(avg_vol), "rel_vol": round(vol[-1] / avg_vol, 2) if avg_vol else None,
        "dollar_vol": round(avg_vol * last),
    }


def write_table(universe, members, info):
    spy_path = os.path.join(OUT, "charts", "SPY.json")
    spy = json.load(open(spy_path)) if os.path.exists(spy_path) else {"d": [], "c": []}
    spy_close_by_date = dict(zip(spy["d"], spy["c"]))
    rows = []
    for t in sorted(members):
        path = os.path.join(OUT, "charts", t.replace("/", "_") + ".json")
        row = {"ticker": t, **info.get(t, {})}
        if os.path.exists(path):
            row.update(price_stats(json.load(open(path)), spy_close_by_date))
        rows.append(row)
    priced = sum(1 for r in rows if "price" in r)
    print(f"[{universe}] table: {len(rows)} members, {priced} with prices", flush=True)
    with open(os.path.join(OUT, f"table_{universe}.json"), "w") as f:
        json.dump({"universe": universe, "universe_name": UNIVERSES[universe],
                   "timestamp": datetime.now(timezone.utc).isoformat(), "rows": sanitize(rows)}, f, separators=(",", ":"))


def main():
    os.makedirs(OUT, exist_ok=True)
    matched, members = set(), {}
    for universe in UNIVERSES:
        found, members[universe] = scan_universe(universe)
        matched |= found
    everyone = set(matched) | {"SPY"}
    for m in members.values():
        everyone |= set(m)
    download_charts(everyone)
    info = fetch_company_info()
    for universe, m in members.items():
        write_table(universe, m, info)


if __name__ == "__main__":
    main()
