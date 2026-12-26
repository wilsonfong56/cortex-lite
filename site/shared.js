// Shared data + chart helpers for the design alternatives. Reads the same
// snapshot JSON the live site uses (../site/data).
const DATA = 'data';

const SCREENS = {
  deep_base_flag:      { name: 'Deep Base Flag', family: 'pattern', what: 'A deep decline, a base, a big reversal day, then a tight flag into the 8/21 EMAs.' },
  ema_flip:            { name: 'EMA Flip', family: 'pattern', what: 'The 8 EMA just crossed the 21 after a real trend the other way; first pullback to the EMAs.' },
  wedge_pop:           { name: 'Wedge Pop', family: 'pattern', what: 'Stretched far below the 20 EMA, snapped back, coiled, and popped over the coil high.' },
  base_breakout:       { name: 'Base Breakout', family: 'breakout', what: 'Weekly close through the top of a long base.' },
  green_line_breakout: { name: 'Green Line Breakout', family: 'breakout', what: 'Closed above its all-time-high line after a long consolidation.' },
  high_tight_flag:     { name: 'High Tight Flag', family: 'breakout', what: 'Doubled fast, then a shallow flag near the high.' },
  episodic_pivot:      { name: 'Episodic Pivot', family: 'event', what: 'A big gap on heavy volume that is holding its gains.' },
  five_day_gainers:    { name: '5-Day Gainers', family: 'event', what: 'Up 25% or more in five sessions.' },
  volume_accumulation: { name: 'Volume Accumulation', family: 'event', what: 'Months in a row of up-volume beating down-volume.' },
  intraday_momentum:   { name: 'Above Prior High', family: 'momentum', what: 'Closed above yesterday\u2019s high with the EMAs stacked.' },
  strength_1mo:  { name: 'Strength 1M', family: 'strength', what: 'Top 7% by 1-month return.' },
  strength_3mo:  { name: 'Strength 3M', family: 'strength', what: 'Top 7% by 3-month return.' },
  strength_6mo:  { name: 'Strength 6M', family: 'strength', what: 'Top 7% by 6-month return.' },
  strength_1yr:  { name: 'Strength 1Y', family: 'strength', what: 'Top 7% by 1-year return.' },
  strength_18mo: { name: 'Strength 18M', family: 'strength', what: 'Top 7% by 18-month return.' },
  strength_2yr:  { name: 'Strength 2Y', family: 'strength', what: 'Top 7% by 2-year return.' },
};
const SETUP_KEYS = ['deep_base_flag','ema_flip','wedge_pop','base_breakout','green_line_breakout','high_tight_flag','episodic_pivot','five_day_gainers','volume_accumulation'];

async function getJSON(path) {
  const r = await fetch(`${DATA}/${path}`);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

// One row per ticker: every screen that hit it, with that screen's own fields.
async function loadUniverse(u) {
  const snap = await getJSON(`screener_${u}.json`);
  const byTicker = new Map();
  for (const [key, block] of Object.entries(snap.data)) {
    for (const r of block.results) {
      const row = byTicker.get(r.ticker) || { ticker: r.ticker, hits: [], price: r.price, rs: r.rs, type: r.type };
      row.hits.push({ key, ...r });
      if (r.rs != null && (row.rs == null || Math.abs(r.rs) > Math.abs(row.rs))) row.rs = r.rs;
      if (r.pct_from_8ema != null) row.pct8 = r.pct_from_8ema;
      byTicker.set(r.ticker, row);
    }
  }
  const rows = [...byTicker.values()];
  for (const r of rows) {
    r.setups = r.hits.filter(h => SETUP_KEYS.includes(h.key));
    r.strength = r.hits.filter(h => SCREENS[h.key]?.family === 'strength');
    r.bull = r.hits.every(h => h.type !== 'bearish');
  }
  return { snap, rows };
}

const chartCache = new Map();
async function loadChart(t) {
  if (!chartCache.has(t)) chartCache.set(t, getJSON(`charts/${t}.json`).catch(() => null));
  return chartCache.get(t);
}

function ema(xs, p) {
  const k = 2 / (p + 1), out = [xs[0]];
  for (let i = 1; i < xs.length; i++) out.push(xs[i] * k + out[i - 1] * (1 - k));
  return out;
}

// Candles as SVG. opts: width, height, bars, colors {up,down,e8,e21,grid,text}, levels [{y,label,color}], pad
function candleSVG(c, opts) {
  const { width: W, height: H, bars = 90, colors, levels = [], axis = false, volume = false, emas = true } = opts;
  if (!c) return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="No chart data"></svg>`;
  const n = c.c.length, s = Math.max(0, n - bars);
  const e8 = ema(c.c, 8), e21 = ema(c.c, 21);
  const idx = [...Array(n - s).keys()].map(i => i + s);
  let lo = Math.min(...idx.map(i => c.l[i])), hi = Math.max(...idx.map(i => c.h[i]));
  for (const L of levels) { lo = Math.min(lo, L.y); hi = Math.max(hi, L.y); }
  const padR = axis ? 46 : 2, volH = volume ? H * 0.16 : 0, top = 6, bot = H - 6 - volH;
  const x = i => ((i - s) + 0.5) * ((W - padR) / (n - s));
  const y = v => bot - (v - lo) / (hi - lo || 1) * (bot - top);
  const bw = Math.max(1, (W - padR) / (n - s) * 0.62);
  let g = '';
  if (axis) {
    for (let k = 0; k <= 4; k++) {
      const v = lo + (hi - lo) * k / 4, yy = y(v);
      g += `<line x1="0" x2="${W - padR}" y1="${yy}" y2="${yy}" stroke="${colors.grid}" stroke-width="1"/>`;
      g += `<text x="${W - padR + 6}" y="${yy + 4}" font-size="11" fill="${colors.text}" font-variant-numeric="tabular-nums">${v.toFixed(v < 20 ? 2 : 0)}</text>`;
    }
  }
  if (volume) {
    const vmax = Math.max(...idx.map(i => c.v[i]));
    for (const i of idx) {
      const vh = c.v[i] / vmax * volH;
      g += `<rect x="${x(i) - bw / 2}" y="${H - vh}" width="${bw}" height="${vh}" fill="${c.c[i] >= c.o[i] ? colors.up : colors.down}" opacity=".35"/>`;
    }
  }
  for (const i of idx) {
    const up = c.c[i] >= c.o[i], col = up ? colors.up : colors.down;
    const y1 = y(Math.max(c.o[i], c.c[i])), y2 = y(Math.min(c.o[i], c.c[i]));
    g += `<line x1="${x(i)}" x2="${x(i)}" y1="${y(c.h[i])}" y2="${y(c.l[i])}" stroke="${col}" stroke-width="1"/>`;
    g += `<rect x="${x(i) - bw / 2}" y="${y1}" width="${bw}" height="${Math.max(1, y2 - y1)}" fill="${col}"/>`;
  }
  const path = arr => idx.map((i, k) => `${k ? 'L' : 'M'}${x(i).toFixed(1)},${y(arr[i]).toFixed(1)}`).join('');
  if (emas) {
    g += `<path d="${path(e21)}" fill="none" stroke="${colors.e21}" stroke-width="1.4"/>`;
    g += `<path d="${path(e8)}" fill="none" stroke="${colors.e8}" stroke-width="1.4"/>`;
  }
  for (const L of levels) {
    g += `<line x1="0" x2="${W - padR}" y1="${y(L.y)}" y2="${y(L.y)}" stroke="${L.color}" stroke-width="1.2" stroke-dasharray="5 4"/>`;
    if (L.label) g += `<text x="6" y="${y(L.y) < 22 ? y(L.y) + 15 : y(L.y) - 5}" font-size="11" fill="${L.color}">${L.label}</text>`;
  }
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" preserveAspectRatio="none" role="img" aria-label="Daily candles with 8 and 21 EMA">${g}</svg>`;
}

// Plain-language reasons a ticker passed, from each screen's own fields.
function reasons(h) {
  const f = (v, d = 1) => v == null ? '?' : Number(v).toFixed(d);
  switch (h.key) {
    case 'deep_base_flag': return [
      `Fell ${f(h.decline_pct, 0)}% before basing`,
      h.pole_pct ? `Ran ${f(h.pole_pct, 0)}% in ${h.pole_bars} days off the base` : 'Reversal day off the base',
      `Flag ${h.flag_bars} days, ${f(h.flag_depth_pct)}% deep`,
      h.undercut_recover ? 'Undercut an EMA and closed back above it' : 'Holding above the EMAs'];
    case 'ema_flip': return [`8/21 cross ${h.cross_bars_ago} days ago`, `${f(Math.abs(h.pct_from_8ema))}% from the 8 EMA`, 'First pullback since the cross'];
    case 'wedge_pop': return [`Popped over the coil high at ${f(h.breakout_level, 2)}`];
    case 'episodic_pivot': return [`Gapped ${f(h.gap_pct)}% on ${f(h.rvol)}x volume (${h.gap_date})`, h.held_gains ? 'Holding the gap' : 'Gap not held'];
    case 'base_breakout': return [`Through ${f(h.level, 2)} after a ${h.base_weeks}-week base`];
    case 'green_line_breakout': return [`Above the green line at ${f(h.green_line, 2)}`];
    case 'volume_accumulation': return [`${h.consecutive_months} months of up-volume dominance`];
    default: return [SCREENS[h.key]?.what || h.key];
  }
}

function keyLevel(h) {
  return h.flag_high ?? h.breakout_level ?? h.level ?? h.green_line ?? null;
}

function fmtTime(iso) {
  return new Date(iso).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}
