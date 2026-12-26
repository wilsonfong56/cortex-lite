#!/usr/bin/env python3
"""Run Cortex on this Mac: refresh the market data if it is older than the last close,
then serve the site at http://127.0.0.1:8765 and open it in the browser.

    python3 cortex.py              refresh only when stale, then serve
    python3 cortex.py --refresh    always refresh first
    python3 cortex.py --no-refresh serve whatever data is on disk

The server listens on 127.0.0.1 only, so nothing else on the network can reach it.
Stop it with Ctrl+C.
"""
import argparse
import functools
import http.server
import os
import subprocess
import sys
import webbrowser
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(ROOT, "site")
MARKER = os.path.join(SITE, "data", "table_spy.json")
SNAPSHOTS = ["snapshot_fear_greed.py", "snapshot_screener.py", "snapshot_sectors.py"]
ET = ZoneInfo("America/New_York")
PORT = 8765


def last_close():
    """The most recent weekday 4:15pm ET that has already passed (holidays are not skipped)."""
    now = datetime.now(ET)
    day = now.date() if now.time() >= time(16, 15) else now.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return datetime.combine(day, time(16, 15), ET)


def is_stale():
    if not os.path.exists(MARKER):
        return True
    return datetime.fromtimestamp(os.path.getmtime(MARKER), ET) < last_close()


def refresh():
    failed = []
    for script in SNAPSHOTS:
        print(f"\n== {script}", flush=True)
        if subprocess.run([sys.executable, os.path.join(ROOT, script)], cwd=ROOT).returncode != 0:
            failed.append(script)
    if failed:
        print(f"\nThese did not finish, so their pages show the previous data: {', '.join(failed)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="refresh the data even if it is current")
    ap.add_argument("--no-refresh", action="store_true", help="skip the refresh")
    args = ap.parse_args()

    if args.refresh or (not args.no_refresh and is_stale()):
        print("Refreshing market data (about 2-4 minutes)...")
        refresh()
    else:
        print(f"Data is current (newer than the {last_close():%a %b %d} close).")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=SITE)
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    except OSError:
        print(f"Port {PORT} is busy; Cortex may already be running. Opening it.")
        webbrowser.open(f"http://127.0.0.1:{PORT}/")
        return
    url = f"http://127.0.0.1:{PORT}/"
    print(f"\nCortex is running at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
