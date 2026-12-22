"""BETAQUANT - Equity Risk and Analytics Platform (Streamlit)."""
import io
from functools import lru_cache
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from xml.sax.saxutils import escape

import certifi
import curl_cffi.requests as curl_requests
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy import stats

Z95 = stats.norm.ppf(0.95)                  # 1.6449: one-tailed 95% z-score (matches Excel NORM.INV)

# --------------------------------------------------------------------------- config
TEMPLATE = Path(__file__).with_name("template.xlsx")
INDIA_SUFFIXES = (".NS", ".BO")              # NSE and BSE tickers on Yahoo Finance
MAX_EXCEL_ROWS = 299                       # template formulas/named ranges stop at row 300
NAVY, DEEP, BLUE, SKY, ORANGE, RED, GREEN, GREY = (
    "#000E4E", "#1F4E78", "#2563EB", "#A9CAE7", "#F6880A", "#B91C1C", "#16A34A", "#64748B")

WEEKLY, MONTHLY = pd.offsets.Week(weekday=4), pd.offsets.MonthEnd()   # week ends Friday
# label: (years, resample rule, freq name, unit, rolling-window options, default window, periods/yr)
HORIZONS = {
    "1-Year Historical (Daily Returns - Short Term)": (1, None, "Daily", "Days", [21, 63, 126], 63, 252),
    "2-Year Historical (Weekly Returns - Standard)": (2, WEEKLY, "Weekly", "Weeks", [13, 26, 52], 26, 52),
    "5-Year Historical (Monthly Returns - Long Term)": (5, MONTHLY, "Monthly", "Months", [12, 24, 36], 24, 12),
}
HORIZON_SPECS = [(1, None, "Daily"), (2, WEEKLY, "Weekly"), (3, WEEKLY, "Weekly"), (5, MONTHLY, "Monthly")]

BENCHMARKS = {
    "Nifty 50 (^NSEI) — Market Index": "^NSEI",
    "BSE Sensex (^BSESN) — Market Index": "^BSESN",
    "Nifty Bank (^NSEBANK) — Banking Sector": "^NSEBANK",
    "Nifty Financial Services (^CNXFIN) — Finance & NBFC": "^CNXFIN",
    "Nifty IT (^CNXIT) — Information Technology": "^CNXIT",
    "Nifty Pharma (^CNXPHARMA) — Healthcare & Pharma": "^CNXPHARMA",
    "Nifty FMCG (^CNXFMCG) — Consumer Staples": "^CNXFMCG",
    "Nifty Auto (^CNXAUTO) — Automobiles": "^CNXAUTO",
    "Nifty Energy (^CNXENERGY) — Oil, Gas & Power": "^CNXENERGY",
    "Nifty Metal (^CNXMETAL) — Metals & Mining": "^CNXMETAL",
    "Nifty Realty (^CNXREALTY) — Real Estate": "^CNXREALTY",
}
LABEL_OF = {v: k for k, v in BENCHMARKS.items()}
MARKET_TICKERS = ("^NSEI", "^BSESN")
SECTOR_TICKERS = tuple(t for t in BENCHMARKS.values() if t not in MARKET_TICKERS)
SECTOR_RULES = [   # first match wins; keywords are matched against "<Yahoo sector> <Yahoo industry>"
    (("bank",), "^NSEBANK"),
    (("financial", "insurance", "credit"), "^CNXFIN"),
    (("technology", "software", "information"), "^CNXIT"),
    (("healthcare", "drug", "pharma", "biotech"), "^CNXPHARMA"),
    (("consumer defensive", "packaged foods", "household"), "^CNXFMCG"),
    (("auto",), "^CNXAUTO"),
    (("energy", "oil", "utilities"), "^CNXENERGY"),
    (("steel", "aluminum", "mining", "metal"), "^CNXMETAL"),
    (("real estate",), "^CNXREALTY"),
]
# --------------------------------------------------------------------------- network
@lru_cache(maxsize=1)
def ca_bundle() -> str:
    """certifi's CA list plus the operating system's trusted CAs. The OS store also holds the certificate
    that college/office Wi-Fi, firewalls and antivirus 'HTTPS scanning' inject, which is the usual cause of
    'curl: (60) unable to get local issuer certificate'. Verification stays ON."""
    import ssl
    import tempfile

    pems = [Path(certifi.where()).read_text()]
    try:
        ctx = ssl.create_default_context()
        ctx.load_default_certs()
        pems += [ssl.DER_cert_to_PEM_cert(c) for c in ctx.get_ca_certs(binary_form=True)]
        if os.name == "nt":  # Windows loads ROOT/CA stores on demand
            for store in ("ROOT", "CA"):
                pems += [ssl.DER_cert_to_PEM_cert(c) for c, enc, _ in ssl.enum_certificates(store) if enc == "x509_asn"]
    except Exception:
        pass
    path = Path(tempfile.gettempdir()) / "betaquant_ca_bundle.pem"
    path.write_text("\n".join(pems))
    return str(path)


def new_session():
    """One session per call (curl_cffi sessions are not thread-safe). Set BETAQUANT_INSECURE_SSL=1
    only if your network injects its own certificate and verification fails."""
    if os.getenv("BETAQUANT_INSECURE_SSL") == "1":
        return curl_requests.Session(impersonate="chrome", verify=False)
    return curl_requests.Session(impersonate="chrome", verify=ca_bundle())


@st.cache_data(ttl=3600, show_spinner=False)
def search_equities(query: str) -> list:
    # Ask for extra results: many hits are foreign listings or funds that get filtered out below
    quotes = yf.Search(query, max_results=25, session=new_session()).quotes
    eq = [q for q in quotes if q.get("quoteType") == "EQUITY" and q.get("symbol", "").endswith(INDIA_SUFFIXES)]
    return sorted(eq, key=lambda q: not q["symbol"].endswith(".NS"))[:8]       # NSE first, then BSE


@st.cache_data(ttl=86400, show_spinner=False)
def _yahoo_profile(sym: str) -> tuple:
    info = yf.Ticker(sym, session=new_session()).info
    return info.get("sector", ""), info.get("industry", "")


def company_profile(sym: str) -> tuple:
    try:
        return _yahoo_profile(sym)      # failures are not cached
    except Exception:
        return "", ""


def suggest_sector_index(sector: str, industry: str):
    """Sector index that best matches Yahoo's sector/industry text, or None if nothing matches."""
    text = f"{sector} {industry}".lower()
    return next((t for words, t in SECTOR_RULES if any(w in text for w in words)), None)


def _download(sym: str, start: str) -> pd.Series:
    df = yf.Ticker(sym, session=new_session()).history(start=start, interval="1d", auto_adjust=True)
    if df.empty:
        return pd.Series(dtype=float)
    s = df["Close"]
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated()]


@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(stock: str, bench: str) -> pd.DataFrame:
    """One ~5Y daily download per ticker (in parallel); every horizon/frequency is derived locally."""
    start = (pd.Timestamp.today() - pd.DateOffset(years=5, months=3)).strftime("%Y-%m-%d")
    with ThreadPoolExecutor(2) as pool:
        s, b = pool.map(lambda t: _download(t, start), (stock, bench))
    px = pd.concat({"Close_y": s, "Close_x": b}, axis=1).dropna()
    if px.empty:
        raise ValueError(f"No overlapping price history for {stock} and {bench}")
    return px


def last_closed_session() -> pd.Timestamp:
    """Latest NSE/BSE session date that has finished (market closes 15:30 IST)."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    day = now.tz_localize(None).normalize()
    return day if (now.hour, now.minute) >= (15, 30) else day - pd.Timedelta(days=1)


def get_returns(px: pd.DataFrame, years: int, rule) -> pd.DataFrame:
    """Close prices + simple returns for the last `years`; row 0 is the base price (no return)."""
    if rule is not None:
        px = px.resample(rule).last().dropna()       # labelled by period end (Friday / month-end)
    px = px[px.index <= last_closed_session()]       # drops unfinished days, weeks and months
    px = px[px.index >= px.index[-1] - pd.DateOffset(years=years)]
    out = px.assign(Return_y=px["Close_y"].pct_change(), Return_x=px["Close_x"].pct_change())
    out.index.name = "Date"
    return out.reset_index()


def beta_by_horizon(px: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for yrs, rule, lbl in HORIZON_SPECS:
        d = get_returns(px, yrs, rule).iloc[1:]
        if len(d) < 5 or d["Return_x"].var() == 0:
            continue
        r = stats.linregress(d["Return_x"], d["Return_y"])
        rows.append({"Horizon": f"{yrs}Y {lbl}", "Raw Beta": r.slope, "Blume Beta": (2 * r.slope + 1) / 3,
                     "R² (%)": r.rvalue ** 2 * 100, "Std Error": r.stderr, "Obs": len(d)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Excel export
# Edits the template's XML directly instead of loading it with openpyxl: openpyxl would drop the
# template's charts/styles and is far slower. Only inputs are written; Excel's own formulas
# (regression, rolling beta, charts) recalculate on open.
def _cell(ref: str, style, value) -> str:
    if isinstance(value, str):
        return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
    return f'<c r="{ref}" s="{style}"><v>{float(value)!r}</v></c>'


def _set(xml: str, ref: str, value) -> str:
    m = re.search(rf'<c r="{ref}"(?: s="(\d+)")?[^>]*?(?:/>|>.*?</c>)', xml, re.S)
    return xml[:m.start()] + _cell(ref, m.group(1) or 0, value) + xml[m.end():]


@st.cache_data(show_spinner=False)
def build_report(meta: dict, prices: pd.DataFrame) -> bytes:
    profile = {"C5": meta["company"], "C6": meta["ticker"], "C7": meta["sector"] or "General",
               "C8": f"{meta['bench_name']} ({meta['bench_ticker']})", "C9": meta["horizon"],
               "C10": meta["window"]}
    rows = dict(enumerate(prices.tail(MAX_EXCEL_ROWS).itertuples(index=False), start=2))

    def fill(m):                                             # B=date, C=stock close, D=benchmark close
        col, r, style = m.group(1), int(m.group(2)), m.group(3)
        row = rows.get(r)
        if row is None:
            return m.group(0)
        return _cell(f"{col}{r}", style, {"B": row.Date.strftime("%Y-%m-%d"), "C": row.Close_y, "D": row.Close_x}[col])

    out = io.BytesIO()
    with zipfile.ZipFile(TEMPLATE) as zin, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet2.xml":       # Company Profile
                xml = data.decode("utf8")
                for ref, val in profile.items():
                    xml = _set(xml, ref, val)
                data = xml.encode("utf8")
            elif item.filename == "xl/worksheets/sheet5.xml":     # Market Data
                data = re.sub(r'<c r="([BCD])(\d+)" s="(\d+)"/>', fill, data.decode("utf8")).encode("utf8")
            zout.writestr(item, data)
    return out.getvalue()


# --------------------------------------------------------------------------- UI helpers
def show(fig, title, y="", x="", h=420, legend_w=190, **layout):
    """Apply the shared chart style (legend below the plot) and render."""
    base = dict(title=dict(text=title, font=dict(size=15, color=DEEP)), xaxis_title=x, yaxis_title=y,
                template="plotly_white", height=h, hovermode="closest", margin=dict(l=20, r=20, t=55, b=95),
                legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.22, yanchor="top",
                            entrywidth=legend_w, entrywidthmode="pixels", itemsizing="constant"))
    fig.update_layout(**{**base, **layout})
    st.plotly_chart(fig, width="stretch")


def fmt(v, spec=".2f", na="N/A"):
    return na if v is None or not np.isfinite(v) else format(v, spec)


def rupees(v):
    return "N/A" if not np.isfinite(v) else f"{'-' if v < 0 else '+'}₹{abs(v):.2f}"


def bar_trace(x, y, name, color, text, **kw):
    return go.Bar(x=x, y=y, name=name, marker_color=color, text=text, textposition="outside",
                  cliponaxis=False, **kw)


NOTES = {
    "scl": "A Security Characteristic Line is a regression line that shows the relationship between an "
           "individual security's returns and the market's returns. The steeper the line, the higher the "
           "stock's β and its sensitivity to market movements.",
    "rolling": "Rolling Beta measures how a security's β changes over time by repeatedly calculating beta over "
               "a fixed observation window. It shows whether a stock's sensitivity to market movements is stable.",
    "horizon": "Multi-period Beta estimates beta over different time windows. Estimates differ across "
               "windows as a stock's risk profile shifts.",
    "updown": "Upside Beta measures sensitivity when the market rises and Downside Beta when it falls. It shows "
              "whether a stock's sensitivity to market movements is symmetrical.",
    "risk": "**Systematic Risk** is the risk of losing money due to market-wide events such as recessions, "
            "inflation or interest-rate changes. It is measured by β.\n\n"
            "**Unsystematic Risk** comes from problems specific to a company or industry. "
            "Diversification helps reduce it.",
}

# --------------------------------------------------------------------------- page
st.set_page_config(page_title="BETAQUANT", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
div[data-testid="stMetricLabel"] p {font-weight: 800 !important; font-style: italic !important;
    font-size: 1.45rem !important; line-height: 1.25 !important; white-space: normal !important;
    overflow: visible !important; text-overflow: unset !important;}
div[data-testid="stMetricValue"] > div {font-size: 1.30rem !important; font-weight: 500 !important;}
div[data-testid="stMetricDelta"] > div {white-space: normal !important; overflow: visible !important;
    text-overflow: unset !important; line-height: 1.2 !important;}
</style>""", unsafe_allow_html=True)

st.title("BETAQUANT 📈")
st.subheader("Equity Risk and Analytics Platform")
st.caption("An interactive financial analytics platform to evaluate equity risk, investigate market behaviour, "
           "analyse statistical relationships and explore portfolio sensitivity through quantitative modelling.")

st.sidebar.header("Analysis Period & Frequency")
horizon_label = st.sidebar.selectbox("Select Analysis Timeframe:", list(HORIZONS), index=1)
years, rule, freq_label, unit, roll_options, default_win, ann = HORIZONS[horizon_label]
roll_win = st.sidebar.select_slider(f"Rolling Window Size ({unit}):", options=roll_options, value=default_win,
                                    help="Lookback window used to calculate Rolling Beta.")
st.sidebar.divider()
st.sidebar.caption(
    "**Data Note:** Prices come from Yahoo Finance via `yfinance` (unofficial, no service guarantee). "
    "Stock prices are adjusted for splits and dividends, but index levels are price-only, so alpha and the "
    "wealth gap are overstated by roughly the stock's dividend yield.")
st.sidebar.divider()

# --------------------------------------------------------------------------- selection
col_search, col_select, col_type, col_bench = st.columns([1.2, 1.3, 1.0, 1.7])
query = col_search.text_input("🔍 Search Company Name or Ticker:", placeholder="e.g., HDFC Bank, TCS, HINDUNILVR")
if not query.strip():
    st.info("Search for a listed company to begin.")
    st.stop()

try:
    matches = search_equities(query.strip())
except Exception as exc:
    st.error(f"Search failed ({exc}). Check your connection and try again.")
    st.stop()
if not matches:
    st.warning(f"No NSE/BSE-listed equity found for '{query}'. Try the company name or its NSE ticker "
               "(mutual funds, ETFs and foreign listings are not supported).")
    st.stop()

options = {f"{m.get('longname') or m.get('shortname')} ({m['symbol']} - {m.get('exchDisp', 'Equity')})": m
           for m in matches}
selected = options[col_select.selectbox("🏢 Select Listed Company:", list(options))]
stock_ticker = selected["symbol"]
company_name = selected.get("longname") or selected.get("shortname") or stock_ticker
clean_ticker = stock_ticker.replace(".NS", "").replace(".BO", "")

sector, industry = company_profile(stock_ticker)
market_ticker = "^BSESN" if stock_ticker.endswith(".BO") else "^NSEI"      # the stock's own exchange index
suggested = suggest_sector_index(sector, industry)
bench_type = col_type.radio("Benchmark type:", ["Market index", "Sector index"])
if bench_type == "Market index":
    tickers = [market_ticker] + [t for t in MARKET_TICKERS if t != market_ticker]
else:
    tickers = list(SECTOR_TICKERS)
bench_label = col_bench.selectbox(f"{bench_type} (Sector: {sector or 'General'}):", [LABEL_OF[t] for t in tickers],
                                  index=tickers.index(suggested) if suggested in tickers else 0)
if bench_type == "Sector index":
    col_bench.caption(f"Suggested for this stock: {LABEL_OF[suggested].split(' (')[0]}" if suggested
                      else "No sector index auto-detected for this stock. Please choose one.")
bench_ticker = BENCHMARKS[bench_label]
bench_name = bench_label.split(" (")[0]

# --------------------------------------------------------------------------- data + statistics
try:
    with st.spinner(f"Fetching price history for {company_name} vs. {bench_name}..."):
        prices = load_prices(stock_ticker, bench_ticker)
except Exception as exc:
    st.error(f"Could not download price data: {exc}")
    st.stop()

merged = get_returns(prices, years, rule)
reg = merged.iloc[1:]                         # row 0 is only the base price
x, y = reg["Return_x"].to_numpy(), reg["Return_y"].to_numpy()
n = len(x)
if n < 5 or np.var(x) == 0:
    st.error("Not enough overlapping observations for a regression.")
    st.stop()

fit = stats.linregress(x, y)                  # OLS: y = alpha + beta * x
slope, intercept = fit.slope, fit.intercept
dof = n - 2
r_sq = fit.rvalue ** 2
adj_r_sq = 1 - (1 - r_sq) * (n - 1) / dof
t_crit = stats.t.ppf(0.975, dof)
t_beta = slope / fit.stderr
t_alpha = intercept / fit.intercept_stderr
p_alpha = 2 * stats.t.sf(abs(t_alpha), dof)
resid_se = np.sqrt(np.sum((y - intercept - slope * x) ** 2) / dof)
var_hist, var_param = np.percentile(y, 5), y.mean() - Z95 * y.std(ddof=1)   # 95% VaR as a return (negative = loss)
blume = (2 * slope + 1) / 3
vol_stock, vol_bench = (np.std(y, ddof=1) * np.sqrt(ann) * 100, np.std(x, ddof=1) * np.sqrt(ann) * 100)


def side_beta(mask):
    """Beta in up (or down) markets only; NaN when fewer than 5 observations."""
    return stats.linregress(x[mask], y[mask]).slope if mask.sum() >= 5 else np.nan


up_mask, down_mask = x > 0, x <= 0
up_beta, down_beta = side_beta(up_mask), side_beta(down_mask)

if fit.pvalue < 0.0001:
    p_main, p_sub = "< 0.0001", f"Highly Significant (t = {t_beta:.2f})"
elif fit.pvalue < 0.05:
    p_main, p_sub = "< 0.05", f"Significant (p = {fit.pvalue:.4f})"
else:
    p_main, p_sub = "≥ 0.05", f"Not Significant (p = {fit.pvalue:.4f})"
beta_tag = "Aggressive (> 1.10)" if slope > 1.10 else "Defensive (< 0.90)" if slope < 0.90 else "Market-Like (0.90 – 1.10)"

# --------------------------------------------------------------------------- KPIs
st.markdown("---")
st.subheader("📊 Beta & Regression Summary")
st.markdown(f"##### {company_name} ({stock_ticker}) vs. {bench_label}")
k = st.columns(5)
k[0].metric("Raw Equity Beta (β)", f"{slope:.2f}", beta_tag, delta_color="normal", delta_arrow="off")
k[1].metric("Blume Adjusted Beta", f"{blume:.2f}", f"Raw β SE: ±{fit.stderr:.3f}", delta_color="normal", delta_arrow="off")
k[2].metric("Market Risk Share (R²)", f"{r_sq * 100:.1f}%", f"{(1 - r_sq) * 100:.1f}% Stock-Specific Risk",
            delta_color="inverse", delta_arrow="off")
k[3].metric("Statistical Significance (p-Value)", p_main, p_sub,
            delta_color="normal" if fit.pvalue < 0.05 else "inverse", delta_arrow="off")
k[4].metric("Annualized Volatility", f"{vol_stock:.1f}%", f"vs. {bench_name}: {vol_bench:.1f}%",
            delta_color="off", delta_arrow="off")

period = f"{merged['Date'].iloc[0]:%d %b %Y} → {merged['Date'].iloc[-1]:%d %b %Y}"
st.caption(f"Source: Yahoo Finance · {period} · n = {n} {freq_label.lower()} returns")
if n < 0.8 * years * ann:
    st.warning(f"Only {n} {freq_label.lower()} returns are available (about {years * ann} expected). "
               "This is likely a recent listing or missing data, so treat the estimates with caution.")

with st.expander("Full regression output (β, α, 95% confidence intervals)"):
    se = [fit.stderr, fit.intercept_stderr]
    est = [slope, intercept]
    st.dataframe(pd.DataFrame({
        "Estimate": est, "Std Error": se, "t-stat": [t_beta, t_alpha], "p-value": [fit.pvalue, p_alpha],
        "95% CI Low": [e - t_crit * s for e, s in zip(est, se)],
        "95% CI High": [e + t_crit * s for e, s in zip(est, se)],
    }, index=["Beta (β)", f"Alpha (α, per {unit[:-1].lower()})"]).round(4),
        width="stretch")
    st.caption(f"R² = {r_sq:.4f} · Adjusted R² = {adj_r_sq:.4f} · Residual SE = {resid_se:.4f} · n = {n}")
    st.caption("Not sure what a term means? Open **ℹ️ Glossary** below.")

# Glossary (data-driven)
cov_xy, var_x = np.cov(y, x, ddof=1)[0, 1], np.var(x, ddof=1)
vol_s, vol_m = vol_stock / 100, vol_bench / 100
glossary = [
    ("Beta (β)", "Sensitivity of the stock's return to changes in the benchmark's return; it measures systematic risk.",
     r"\beta = \frac{\operatorname{Cov}(R_s, R_m)}{\operatorname{Var}(R_m)}",
     f"{cov_xy:.6f} ÷ {var_x:.6f} = {slope:.4f} ({n} {freq_label.lower()})"),
    ("Market (Systematic) Risk", "Risk caused by changes in overall market conditions.",
     r"\sigma_{\text{sys}} = |\beta|\,\sigma_m",
     f"Ann. systematic SD: {abs(slope) * vol_m:.2%}"),
    ("p-value (for β)", "The probability of seeing a beta this extreme if the stock had no real relationship with the "
     "market. A small p-value means the relationship is unlikely to be random.",
     r"p = 2 \times P\left(t_{n-2} \ge |t|\right)",
     f"p = 2 × P(t({dof}) ≥ {abs(t_beta):.2f}) = {fit.pvalue:.4f}"),
    ("Blume Adjusted Beta", "An estimate of future beta, adjusting the historical beta towards 1.",
     r"\beta_{\text{Blume}} = \frac{2}{3}\beta_{\text{raw}} + \frac{1}{3}",
     f"(2/3 × {slope:.4f}) + 1/3 = {blume:.4f}"),
    ("Annualized Volatility", "How much returns fluctuate over a year; a measure of uncertainty.",
     r"\sigma_{\text{ann}} = \sigma_{\text{period}} \times \sqrt{N}",
     f"Stock: {vol_s:.2%} | Benchmark: {vol_m:.2%} (N = {ann})"),
    ("t-Statistic", "How many standard errors the estimate is away from zero. As a rule of thumb, |t| above about 2 "
     "means the estimate is statistically significant.",
     r"t = \frac{\beta - 0}{SE_\beta}", f"β: {slope:.4f} ÷ {fit.stderr:.4f} = {t_beta:.2f} | α: t = {t_alpha:.2f}"),
    ("Alpha (α)", "The return the stock earned beyond what its beta to the benchmark explains (the regression "
     "intercept). A positive α means outperformance, but only trust it if its 95% interval excludes 0.",
     r"R_s = \alpha + \beta R_m + \varepsilon",
     f"α = {intercept:.4%} per {unit[:-1].lower()} (about {intercept * ann:.2%} a year, simple) | p = {p_alpha:.3f}"),
    ("Standard Error (Std Error)", "How precisely the estimate is measured. Smaller means a more reliable estimate; it "
     "falls as you add observations and as the stock fits the benchmark better.",
     r"SE_\beta = \frac{s_e}{\sqrt{\sum (x_i - \bar{x})^2}}",
     f"SE(β) = {fit.stderr:.4f} | SE(α) = {fit.intercept_stderr:.4f}"),
    ("95% Confidence Interval", "The range that would contain the true value in 95 out of 100 repeated samples. If the "
     "β interval includes 1, the stock cannot be statistically told apart from the market; if the α interval "
     "includes 0, there is no clear evidence of out- or under-performance.",
     r"\hat{\beta} \pm t_{0.975,\,n-2} \times SE_\beta",
     f"β: {slope:.3f} ± {t_crit:.2f} × {fit.stderr:.3f} = [{slope - t_crit * fit.stderr:.3f}, "
     f"{slope + t_crit * fit.stderr:.3f}]"),
    ("R² and Adjusted R²", "R² is the share of the stock's return variance explained by the benchmark. Adjusted R² "
     "penalises for sample size, so it is slightly lower.",
     r"R^2 = 1 - \frac{SS_{res}}{SS_{tot}},\;\; \bar{R}^2 = 1 - (1 - R^2)\frac{n-1}{n-2}",
     f"R² = {r_sq:.4f} | Adjusted R² = {adj_r_sq:.4f}"),
    ("Residual Standard Error", "The typical size of the part of each period's return the benchmark does not explain "
     "(company-specific noise), in return units.",
     r"s_e = \sqrt{\frac{SS_{res}}{n-2}}", f"s_e = {resid_se:.4f} ({resid_se:.2%} per {unit[:-1].lower()})"),
]
with st.popover("ℹ️ Glossary"):
    for col, items in zip(st.columns(2), (glossary[:6], glossary[6:])):
        with col:
            for i, (term, text, latex, cap) in enumerate(items):
                st.markdown(f"**{term}:** {text}")
                st.latex(latex)
                st.caption(cap)
                if i < len(items) - 1:
                    st.divider()

corr_word = "strongly" if abs(fit.rvalue) >= 0.6 else "moderately" if abs(fit.rvalue) >= 0.3 else "weakly"
st.info(f"**Bottom Line for {clean_ticker}:** Over the past {years} year{'s' if years > 1 else ''}, {company_name} "
        f"moved **{corr_word}** with **{bench_name}** (**r = {fit.rvalue:.2f}**) and recorded an Equity Beta of "
        f"**{slope:.2f}** (**Blume Adjusted Beta = {blume:.2f}**). **{r_sq * 100:.1f}%** of its return swings were "
        f"driven by the benchmark, while **{(1 - r_sq) * 100:.1f}%** were company-specific.")

# --------------------------------------------------------------------------- views (only the selected one is built)
def view_wealth():
    w_stock = merged["Close_y"] / merged["Close_y"].iloc[0] * 1000
    w_bench = merged["Close_x"] / merged["Close_x"].iloc[0] * 1000
    fig = go.Figure()
    fig.add_scatter(x=merged["Date"], y=w_stock, mode="lines", name=clean_ticker, line=dict(color=NAVY, width=2))
    fig.add_scatter(x=merged["Date"], y=w_bench, mode="lines", name=bench_name, line=dict(color=SKY, width=1.8))
    fig.add_hline(y=1000, line_dash="dash", line_color="gray", opacity=0.5)
    show(fig, f"Cumulative Wealth Trajectory (₹1000 Invested): {clean_ticker} vs. {bench_name}",
         "Portfolio Value (₹)", "Date", 450, hovermode="x unified")
    st.info(f"₹1000 invested at the start of this {years}-year period grew to ₹{w_stock.iloc[-1]:.2f} in "
            f"{clean_ticker} vs. ₹{w_bench.iloc[-1]:.2f} in {bench_name} "
            f"(outperformance: ₹{w_stock.iloc[-1] - w_bench.iloc[-1]:+.2f}, before adjusting for index dividends).")
    for tag, row in (("Start", merged.iloc[0]), ("End", merged.iloc[-1])):
        st.write(f"**{tag}:** {row['Date']:%d/%m/%Y} | {stock_ticker}: {row['Close_y']:.2f} | "
                 f"{bench_ticker}: {row['Close_x']:.2f}")


def view_scl():
    xp, yp = x * 100, y * 100
    xl = np.linspace(xp.min(), xp.max(), 100)
    yl = intercept * 100 + slope * xl
    s_err = np.sqrt(np.sum((yp - intercept * 100 - slope * xp) ** 2) / dof)
    band = t_crit * s_err * np.sqrt(1 / n + (xl - xp.mean()) ** 2 / np.sum((xp - xp.mean()) ** 2))
    fig = go.Figure()
    fig.add_scatter(x=np.r_[xl, xl[::-1]], y=np.r_[yl + band, (yl - band)[::-1]], fill="toself",
                    fillcolor="rgba(31, 78, 120, 0.14)", line=dict(color="rgba(255,255,255,0)"),
                    name="95% Confidence Interval")
    fig.add_scatter(x=xp, y=yp, mode="markers", name="Observed Returns",
                    text=reg["Date"].dt.strftime("%d-%m-%Y"),
                    hovertemplate="Date: %{text}<br>Benchmark: %{x:.2f}%<br>Stock: %{y:.2f}%<extra></extra>",
                    marker=dict(size=8, color=np.where(xp >= 0, "#10B981", "#EF4444"), opacity=0.75))
    fig.add_scatter(x=xl, y=yl, mode="lines", line=dict(color=DEEP, width=1.5),
                    name=f"y = {intercept * 100:.2f}% {'+' if slope >= 0 else '-'} {abs(slope):.2f}x")
    fig.add_scatter(x=xl, y=xl, mode="lines", name="Market Baseline (β = 1.00)", line=dict(color="black", width=1, dash="dash"))
    show(fig, f"Security Characteristic Line: {clean_ticker} vs. {bench_name}", f"{clean_ticker} {freq_label} Return (%)",
         f"{bench_name} {freq_label} Return (%)", 470, margin=dict(l=20, r=20, t=55, b=105))
    st.info(NOTES["scl"])


def view_rolling():
    col_roll, col_hor = st.columns([1.2, 1], gap="large")
    with col_roll:
        roll = (reg["Return_y"].rolling(roll_win).cov(reg["Return_x"]) / reg["Return_x"].rolling(roll_win).var()).dropna()
        mean, sd = roll.mean(), roll.std()
        fig = go.Figure()
        fig.add_scatter(x=reg.loc[roll.index, "Date"], y=roll.values, mode="lines",
                        name=f"Rolling β ({roll_win} {unit})", line=dict(color=DEEP, width=2))
        fig.add_hline(y=slope, line_dash="dash", line_color=ORANGE, annotation_text=f"Static β ({slope:.2f})")
        fig.add_hrect(y0=mean - sd, y1=mean + sd, fillcolor="rgba(31, 78, 120, 0.12)", line_width=0,
                      annotation_text="±1 σ", annotation_position="top left")
        show(fig, f"Rolling Beta ({roll_win}-{unit} Window)", "Rolling Beta (β)", "Date", 430)
        st.info(NOTES["rolling"])
    with col_hor:
        hz = beta_by_horizon(prices)
        if hz.empty:
            st.warning(f"Not enough overlapping history for {stock_ticker} and {bench_ticker}.")
            return
        fig = go.Figure(bar_trace(hz["Horizon"], hz["Raw Beta"], f"{clean_ticker} Raw Beta", NAVY,
                                  [f"{b:.2f}" for b in hz["Raw Beta"]]))
        fig.add_hline(y=1, line_dash="dash", line_color="gray", opacity=0.6, annotation_text="Market (β = 1.00)",
                      annotation_position="top right")
        show(fig, f"Beta Across Estimation Horizons: {clean_ticker} vs. {bench_name}", "Raw Beta (β)", "Estimation Window", 420)
        st.dataframe(hz.round(3), hide_index=True, width="stretch")
        st.info(NOTES["horizon"])


def view_updown():
    col_ud, col_dual = st.columns(2, gap="large")
    with col_ud:
        bars = [("Downside Beta (β⁻)", -abs(down_beta), down_beta, RED), ("Upside Beta (β⁺)", up_beta, up_beta, BLUE),
                ("Traditional Beta (β)", slope, slope, GREEN)]
        fig = go.Figure([bar_trace([clean_ticker], [h], label, c, [fmt(v)], customdata=[fmt(v)],
                                   hovertemplate=f"{label}: %{{customdata}}<extra></extra>") for label, h, v, c in bars])
        fig.add_hline(y=0, line_color=GREY, line_width=1.2)
        show(fig, f"Dual Beta: {clean_ticker}", "Beta (β)", "", 380, legend_w=175, barmode="group",
             margin=dict(l=20, r=20, t=55, b=85), legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.18,
                                                              yanchor="top", entrywidth=175, entrywidthmode="pixels"))
        st.info(NOTES["updown"])
    with col_dual:
        fig = go.Figure()
        for label, mask, c in ((f"Downside (R<sub>m</sub> ≤ 0, β⁻ = {fmt(down_beta)})", down_mask, RED),
                               (f"Upside (R<sub>m</sub> > 0, β⁺ = {fmt(up_beta)})", up_mask, BLUE)):
            fig.add_scatter(x=x[mask] * 100, y=y[mask] * 100, mode="markers", name=label,
                            marker=dict(color=c, size=6, opacity=0.65))
            if mask.sum() >= 5:
                s, i = stats.linregress(x[mask], y[mask])[:2]
                xl = np.linspace(x[mask].min(), x[mask].max(), 30)
                fig.add_scatter(x=xl * 100, y=(i + s * xl) * 100, mode="lines", line=dict(color=c, width=2.4),
                                showlegend=False, hoverinfo="skip")
        fig.add_vline(x=0, line_dash="dash", line_color=GREY, opacity=0.6)
        fig.add_hline(y=0, line_dash="dash", line_color=GREY, opacity=0.6)
        show(fig, f"How {clean_ticker} reacts in Up vs. Down Markets", f"{clean_ticker} {freq_label} Return (%)",
             f"{bench_name} {freq_label} Return (%)", 400, legend_w=230)
        st.info(f"On ₹1,000 invested, a 1% {bench_name} drop corresponds to {rupees(-10 * down_beta)} in {clean_ticker} "
                f"(β⁻ = {fmt(down_beta)}, {int(down_mask.sum())} down periods), while a 1% rise corresponds to "
                f"{rupees(10 * up_beta)} (β⁺ = {fmt(up_beta)}, {int(up_mask.sum())} up periods).")
        if np.isnan(up_beta) or np.isnan(down_beta):
            st.caption("Up/down beta needs at least 5 observations on each side; N/A means too few.")


def view_risk():
    col_risk, col_dist = st.columns([1, 1.5], gap="large")
    with col_risk:
        sys_pct, unsys_pct = r_sq * 100, (1 - r_sq) * 100
        fig = go.Figure([
            go.Bar(x=[clean_ticker], y=[sys_pct], width=0.35, name=f"Systematic / Market (R² = {sys_pct:.1f}%)",
                   marker_color=NAVY, text=[f"{sys_pct:.1f}%"], textposition="inside"),
            go.Bar(x=[clean_ticker], y=[unsys_pct], width=0.35, name=f"Unsystematic / Company (1 − R² = {unsys_pct:.1f}%)",
                   marker_color="#799CBB", text=[f"{unsys_pct:.1f}%"], textposition="inside")])
        show(fig, f"Risk Breakdown: {clean_ticker}", "Share of total variance (%)", "", 380, legend_w=230,
             barmode="stack", yaxis=dict(range=[0, 100], title="Share of total variance (%)"),
             margin=dict(l=20, r=20, t=55, b=85), legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.18,
                                                              yanchor="top", entrywidth=230, entrywidthmode="pixels"))
        st.info(NOTES["risk"])
    with col_dist:
        sp, bp = y * 100, x * 100
        mu, sd = sp.mean(), sp.std(ddof=1)
        hist_var, norm_var = var_hist * 100, var_param * 100
        grid = np.linspace(min(sp.min(), mu - 4 * sd), max(sp.max(), mu + 4 * sd), 250)
        fig = go.Figure(go.Histogram(x=sp, histnorm="probability density", name=f"{clean_ticker} Returns",
                                     marker_color="#1f77b4", opacity=0.55, nbinsx=30))
        fig.add_scatter(x=grid, y=stats.norm.pdf(grid, mu, sd), mode="lines", line=dict(color=NAVY, width=2),
                        name=f"Normal Curve (μ = {mu:.2f}%, σ = {sd:.2f}%)")
        fig.add_vline(x=hist_var, line_dash="dash", line_color="#d62728", annotation_text=f"Hist. 95% VaR: {hist_var:.2f}%",
                      annotation_position="top left")
        fig.add_vline(x=norm_var, line_dash="dot", line_color=GREY, annotation_text=f"Normal 95% VaR: {norm_var:.2f}%",
                      annotation_position="bottom left")
        show(fig, f"Return Distribution and Tail Risk: {clean_ticker}", "Density", "Period Return (%)", 380, legend_w=300)
        st.dataframe(pd.DataFrame({
            "Metric": ["Annualized Volatility", "Skewness", "Excess Kurtosis", "95% Historical VaR", "95% Parametric VaR"],
            clean_ticker: [f"{vol_stock:.2f}%", f"{stats.skew(y):.2f}", f"{stats.kurtosis(y):.2f}",
                           f"{hist_var:.2f}%", f"{norm_var:.2f}%"],
            bench_ticker: [f"{vol_bench:.2f}%", f"{stats.skew(x):.2f}", f"{stats.kurtosis(x):.2f}",
                           f"{np.percentile(bp, 5):.2f}%", f"{bp.mean() - Z95 * bp.std(ddof=1):.2f}%"],
        }), hide_index=True, width="stretch")


def view_scenarios():
    st.markdown("### Market Sensitivity Simulator")
    shock = st.slider(f"Simulate {bench_name} Move (%)", -10.0, 10.0, 2.0, 0.5, format="%+.1f%%")
    side = up_beta if shock >= 0 else down_beta
    side_used = side if np.isfinite(side) else slope        # too few observations: use full-sample beta
    s1, s2, s3 = st.columns(3)
    s1.metric(f"{bench_name} Move", f"{shock:+.2f}%")
    s2.metric("Expected Stock Move (β)", f"{intercept * 100 + slope * shock:+.2f}%")
    s3.metric("Asymmetric Move (β⁺/β⁻)", f"{intercept * 100 + side_used * shock:+.2f}%",
              f"Using {'β⁺' if shock >= 0 else 'β⁻'}: {side_used:.2f}" + ("" if np.isfinite(side) else " (fallback to β)"),
              delta_color="off", delta_arrow="off")


def drawdown_stats(close: pd.Series) -> dict:
    """Largest peak-to-trough fall, when it happened, whether it recovered, and today's drawdown."""
    dd = close / close.cummax() - 1
    trough = dd.idxmin()
    peak = close[:trough].idxmax()
    back = close[trough:][close[trough:] >= close[peak]]
    return {"dd": dd, "max": dd.min(), "peak": peak, "trough": trough,
            "recovered": back.index[0] if len(back) else None, "now": dd.iloc[-1]}


def view_drawdown():
    px = merged.set_index("Date")
    sd, bd = drawdown_stats(px["Close_y"]), drawdown_stats(px["Close_x"])
    down, up = x < 0, x > 0
    up_cap = y[up].mean() / x[up].mean() * 100 if up.any() else np.nan
    down_cap = y[down].mean() / x[down].mean() * 100 if down.any() else np.nan

    def dd_note(d):
        end = f"recovered {d['recovered']:%b %Y}" if d["recovered"] is not None else "not yet recovered"
        return f"{d['peak']:%b %Y} peak → {d['trough']:%b %Y} low, {end}"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"{clean_ticker} Max Drawdown", f"{sd['max']:.1%}", dd_note(sd), delta_color="off", delta_arrow="off")
    k2.metric(f"{bench_name} Max Drawdown", f"{bd['max']:.1%}", dd_note(bd), delta_color="off", delta_arrow="off")
    k3.metric("Up-Capture Ratio", f"{fmt(up_cap, '.0f')}%", "Higher is better" if np.isfinite(up_cap) else "",
              delta_color="off", delta_arrow="off")
    k4.metric("Down-Capture Ratio", f"{fmt(down_cap, '.0f')}%", "Lower is better" if np.isfinite(down_cap) else "",
              delta_color="off", delta_arrow="off")

    col_dd, col_cap = st.columns([1.6, 1], gap="large")
    with col_dd:
        fig = go.Figure()
        fig.add_scatter(x=px.index, y=sd["dd"] * 100, mode="lines", name=clean_ticker, fill="tozeroy",
                        line=dict(color=NAVY, width=1.6), fillcolor="rgba(0, 14, 78, 0.15)")
        fig.add_scatter(x=px.index, y=bd["dd"] * 100, mode="lines", name=bench_name, line=dict(color=ORANGE, width=1.6))
        show(fig, f"Drawdown: how far below its previous peak (%)", "Drawdown (%)", "Date", 420, hovermode="x unified")
    with col_cap:
        vals = [up_cap, down_cap]
        fig = go.Figure(bar_trace(["Up-Capture", "Down-Capture"], vals, clean_ticker, DEEP, [f"{fmt(v, '.0f')}%" for v in vals]))
        fig.add_hline(y=100, line_dash="dash", line_color="gray", annotation_text=f"Same as {bench_name} (100%)",
                      annotation_position="top right")
        show(fig, f"Capture Ratios: {clean_ticker}", "% of benchmark move captured", "", 420)

    if np.isfinite(up_cap) and np.isfinite(down_cap):
        verdict = ("captured more of the gains than the losses" if up_cap > down_cap else
                   "lost proportionally more than it gained")
        st.info(f"In up periods {clean_ticker} captured **{up_cap:.0f}%** of {bench_name}'s average gain; in down periods it "
                f"took **{down_cap:.0f}%** of the average loss. Overall it {verdict}.")
    st.markdown(
        "**How to read this**\n"
        "- **Drawdown** is the fall from the highest price reached so far. *Maximum drawdown* is the worst such fall: "
        "what an investor who bought at the peak and sold at the low would have lost.\n"
        "- **Up-capture** = average stock return ÷ average benchmark return, using only periods when the benchmark rose. "
        "**Down-capture** does the same for periods when it fell. Ideal: up above 100%, down below 100%.\n"
        "- Capture ratios are the performance-measurement version of the up/down beta in the previous view.")
    st.caption(f"Drawdowns use {freq_label.lower()} closing prices, so intra-period falls are not captured.")


VIEWS = {"Cumulative Wealth": view_wealth, "Security Characteristic Line": view_scl,
         "Rolling & Multi-Period Beta": view_rolling, "Up/Down-Market Beta": view_updown,
         "Risk Breakdown & Distribution": view_risk, "Drawdown & Capture": view_drawdown,
         "What-If Simulator": view_scenarios}
VIEWS[st.radio("Analysis view", list(VIEWS), horizontal=True, label_visibility="collapsed")]()

# --------------------------------------------------------------------------- export
st.divider()
try:
    report = build_report({
        "company": company_name, "ticker": stock_ticker, "sector": sector, "bench_name": bench_name,
        "bench_ticker": bench_ticker, "horizon": f"{years} {'Year' if years == 1 else 'Years'} {freq_label}",
        "window": f"{roll_win} {unit.lower()}"
    }, merged[["Date", "Close_y", "Close_x"]])
    st.download_button("📥 Download Excel Risk Report (.xlsx)", report, f"BETAQUANT_{clean_ticker}_Report.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       width="stretch", on_click="ignore")
except Exception as exc:
    st.error(f"Could not generate Excel report: {exc}")
