# Cortex Lite

A free market screener and Fear & Greed index. The numbers are rebuilt every weekday after the
US market closes and published as a static site, so there is no server to keep running, no login,
and nothing for visitors to overload.

- **Screener:** 16 technical screens (base breakouts, EMA flips, high tight flags, relative-strength
  rankings and more) over the S&P 500 and the Nasdaq 100, with a table view and candlestick charts.
- **Sectors:** 34 sector and 10 country ETFs with daily, weekly and monthly candles, each fund's top
  holdings, and a momentum score per ETF that rolls up into a risk-on / risk-off read.
- **Fear & Greed:** ten categories (sentiment, volatility, options positioning, trend, breadth,
  momentum, liquidity, credit, macro, cross-asset) scored 0-100 and blended into one reading.

Informational only, not investment advice.

## Run it

```
python3 cortex.py              # refresh the data if it is older than the last close, then open the site
python3 cortex.py --refresh    # always refresh first (about 3 minutes)
python3 cortex.py --no-refresh # just serve what is on disk
```

The site is served at http://127.0.0.1:8765 from this Mac only. The screener opens on today's setups,
grouped by screen; "All stocks" switches to the full index table with filters and a chart grid.

## How it works

```
cortex.py
  ├─ snapshot_fear_greed.py   → site/data/fear_greed.json
  ├─ snapshot_screener.py     → site/data/screener_{spy,qqq}.json, table_{spy,qqq}.json
  │                             + site/data/charts/<ticker>.json (every index member)
  ├─ snapshot_sectors.py      → site/data/sectors/sectors.json     + site/data/sectors/<etf>.json
  └─ serve site/ on 127.0.0.1:8765
```

The published site is built the same way by `.github/workflows/snapshot.yml` every weekday at
22:20 UTC and deployed to GitHub Pages: https://wilsonfong56.github.io/cortex-lite/

The pages in `site/` are plain HTML and JavaScript that read those JSON files. Weekly and monthly
candles and the chart ranges are worked out in the browser from five years of daily bars.
If a data source fails, the scripts exit with an error and the previous snapshot stays online.

| Data | Source |
|---|---|
| Prices | Yahoo Finance (via `yfinance`) |
| Quality filter, Nasdaq-100 members | TradingView's public screener endpoint |
| S&P 500 members | Wikipedia |
| Options open interest | CBOE delayed quotes |
| Sentiment | CNN Fear & Greed Index, AAII investor survey |

These are free public endpoints meant for personal use. Check each provider's terms before reusing
the data, and don't hammer them: the whole refresh makes a few hundred requests once a day.

## Run it yourself

```bash
pip install -r requirements.txt
SCREENER_OHLCV_CACHE=0 python snapshot_screener.py   # about 2 minutes
python snapshot_fear_greed.py                        # about 20 seconds
python snapshot_sectors.py                           # about 1 minute
python -m http.server 8000 --directory site          # open http://localhost:8000
```

## Layout

```
engine/                 the screens, universe lists and downloader
snapshot_screener.py    runs every screen and saves results + charts
snapshot_fear_greed.py  scores the ten categories
site/                   the static pages (data/ is generated)
.github/workflows/      the daily refresh and deploy
```
