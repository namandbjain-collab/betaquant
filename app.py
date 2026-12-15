import io 
import re
from datetime import datetime, timedelta

import os 

import certifi 
from curl_cffi import requests as cffi_requests
from urllib.parse import quote_plus

import matplotlib.pyplot as plt # Create charts, graphs, and visual plots
import numpy as np # Performs mathematical functions
import pandas as pd # Work with tabular data and spreadsheets
import plotly.express as px
import plotly.graph_objects as go #Build interactive dashboards
from plotly.subplots import make_subplots
from scipy import stats # Run statistical tests
import streamlit as st # Turns python scripts into interactive web applications
import yfinance as yf  # Fetch financial data
from google import genai

#Network setup
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["CURL_CA_BUNDLE"] = certifi.where()
session = cffi_requests.Session(impersonate="chrome", verify=False)

#Page configuration 
st.set_page_config(page_title = "BETAQUANT", 
                   page_icon = "📈",
                   layout = "wide",
                   initial_sidebar_state="expanded"
                   )

st.markdown(
    """
    <style>
    /* Line 1: KPI Title — Bold, Italic, Bigger, Heavier, and Wrapped */
    div[data-testid="stMetricLabel"] p {
        font-weight: 800 !important;
        font-style: italic !important;
        font-size: 1.45rem !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    /* Line 2: Main KPI Value — Smaller size */
    div[data-testid="stMetricValue"] > div {
        font-size: 1.30rem !important;
        font-weight: 500 !important;
    }
    /* Line 3: Delta Pill — Wrapped without '...' truncation */
    div[data-testid="stMetricDelta"] > div {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        line-height: 1.2 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("BETAQUANT 📈")
st.subheader("Equity Risk and Analytics Platform")
st.caption("An interactive financial analytics platform designed to evaluate equity risk, investigate market behavior, analyse statistical relationships and explore portfolio sensitivity through quantitative modelling")


#Sidebar Parameters
st.sidebar.header("Analysis Period & Frequency")

horizon_presets = {"1-Year Historical (Daily Returns - Short Term)": (1, "1d", "Daily",[21, 63, 126], 63, 252),
                   "2-Year Historical (Weekly Returns - Standard)": (2, "1wk", "Weekly", [13, 26, 52], 26, 52),
                   "5-Year Historical (Monthly Returns - Long Term)": (5, "1mo", "Monthly",[12, 24, 36], 24, 12)}

selected_horizon = st.sidebar.selectbox("Select Analysis Timeframe:",list(horizon_presets.keys()),index=1,)

lookback_yrs, interval, freq_label, roll_options, default_roll_win, ann_factor = horizon_presets[selected_horizon]

unit_suffix = ("Days" if interval == "1d"
               else ("Weeks" if interval == "1wk" else "Months"))

roll_win = st.sidebar.select_slider(f"Rolling Window Size ({unit_suffix}s): ", options = roll_options, value = default_roll_win,
                             help = "Adjust the lookback window used to calculating Rolling Beta")

st.sidebar.divider()


#Sector Benchmarks and Constituents
Benchmark = {"Nifty 50 (^NSEI) — Market Index": "^NSEI",
             "BSE Sensex (^BSESN) — Market Index": "^BSESN",
            "Nifty Bank (^NSEBANK) — Banking Sector": "^NSEBANK",
            "Nifty Financial Services (^CNXFIN) — Finance & NBFC": "^CNXFIN",
            "Nifty IT (^CNXIT) — Information Technology": "^CNXIT",
            "Nifty Pharma (^CNXPHARMA) — Healthcare & Pharma": "^CNXPHARMA",
            "Nifty FMCG (^CNXFMCG) — Consumer Staples": "^CNXFMCG",
            "Nifty Auto (^CNXAUTO) — Automobiles": "^CNXAUTO",
            "Nifty Energy (^CNXENERGY) — Oil, Gas & Power": "^CNXENERGY",
            "Nifty Metal (^CNXMETAL) — Metals & Mining": "^CNXMETAL",
            "Nifty Realty (^CNXREALTY) — Real Estate": "^CNXREALTY" }

sector_constituents = {"Nifty 50 (^NSEI)": ("^NSEI", "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv"),
                        "Nifty Bank (^NSEBANK)": ("^NSEBANK", "https://www.niftyindices.com/IndexConstituent/ind_niftybanklist.csv"),
                        "Nifty Financial Services (^CNXFIN)": ("^CNXFIN", "https://niftyindices.com"),
                        "Nifty IT (^CNXIT)": ("^CNXIT", "https://niftyindices.com"),
                        "Nifty FMCG (^CNXFMCG)": ("^CNXFMCG", "https://niftyindices.com"),
                        "Nifty Auto (^CNXAUTO)": ("^CNXAUTO", "https://niftyindices.com"),
                        "Nifty Pharma (^CNXPHARMA)": ("^CNXPHARMA", "https://niftyindices.com"),
                        "Nifty Metal (^CNXMETAL)": ("^CNXMETAL", "https://niftyindices.com"),
                        "Nifty Energy (^CNXENERGY)": ("^CNXENERGY", "https://niftyindices.com"),
                        "Nifty Realty (^CNXREALTY)": ("^CNXREALTY", "https://niftyindices.com")}


@st.cache_data(ttl = 86400, show_spinner=False)
def fetch_india_10y_gsec() -> tuple[float, str]:
    """Attempts to scrape India's 10Y GSec yields; falls back to 7.25% if unavailable"""
    urls = [ "https://ccilindia.com",
             "https://tradingeconomics.com"]
    for url in urls:
        try:
            resp = session.get(url, timeout = 6)
            if resp.status_code == 200:
                matches = re.findall(r"10/s*(?:Yr|Year).*?([5-8]|.|d{2})",
                resp.text,
                re.IGNORECASE | re.DOTALL
                )
                if matches:
                    val = float(matches[0])
                    if 5.0 <= val <= 9.0:
                        return val, "Live 10Y G-Sec"
        except Exception:
            continue 
        return 7.25, "10Y G-Sec Benchmark"
    #Opens the url and extracts yeild data otherwise returns 7.25

@st.cache_data(ttl=86400, show_spinner = False)
def fetch_nse_constituents(csv_url: str) -> dict:
    """Fetches official constituent symbols and company names from NSE Indices."""
    resp = session.get(csv_url, timeout = 15)
    resp.raise_for_status()
    df_list = pd.read_csv(io.StringIO(resp.text))
    df_list = df_list[df_list["Series"]=="EQ"]
    return dict(zip(df_list["Symbol"].str.strip() + ".NS", df_list["Company Name"].str.strip()))
#Remembers the downloaded NSE Index constituent list for 24 hours

@st.cache_data(ttl=86400, show_spinner = False)
def get_company_sector(sym: str) -> tuple[str, str]:
    """Fetches sector and industry data from Yahoo Finance."""
    try:
        info = yf.Ticker(sym, session = session).info
        return info.get("sector", ""), info.get("industry", "")
    except Exception:
        return "", ""
#Remembers a company's sector/indsutry data for 24 hours

def detect_default(ticker: str, sector: str, industry: str) -> str:
    """Maps a company's sector/industry to the chosen NSE/BSE index"""
    sec_text = f"{sector} {industry}".lower()

    if ticker.endswith(".BO"):
        return "BSE Sensex (^BSESN) - Market Index"
    elif "bank" in sec_text:
         return "Nifty Bank (^NSEBANK) — Banking Sector"
    elif "financial" in sec_text or "insurance" in sec_text or "credit" in sec_text:
        return "Nifty Financial Services (^CNXFIN) — Finance & NBFC"
    elif "technology" in sec_text or "software" in sec_text or "information" in sec_text:
        return "Nifty IT (^CNXIT) — Information Technology"
    elif "healthcare" in sec_text or "drug" in sec_text or "pharma" in sec_text:
        return "Nifty Pharma (^CNXPHARMA) — Healthcare & Pharma"
    elif "consumer defensive" in sec_text or "packaged foods" in sec_text or "household" in sec_text:
        return "Nifty FMCG (^CNXFMCG) — Consumer Staples"
    elif "auto" in sec_text:
        return "Nifty Auto (^CNXAUTO) — Automobiles"
    elif "energy" in sec_text or "oil" in sec_text or "utilities" in sec_text:
        return "Nifty Energy (^CNXENERGY) — Oil, Gas & Power"
    elif "steel" in sec_text or "aluminum" in sec_text or "mining" in sec_text:
        return "Nifty Metal (^CNXMETAL) — Metals & Mining"
    elif "real estate" in sec_text:
        return "Nifty Realty (^CNXREALTY) — Real Estate"
    return "Nifty 50 (^NSEI) — Market Index"


def fetch_aligned_returns(stock_sym: str, bench_sym: str, years: int, inv: str) -> pd.DataFrame:
    start_str = years if isinstance(years, str) else (pd.Timestamp.today() - pd.DateOffset(years=int(years))).strftime("%Y-%m-%d")

    raw = yf.download([stock_sym, bench_sym], start = start_str, interval = inv, auto_adjust=True, progress=False, session=session)
    if raw.empty or "Close" not in raw:
        return pd.DataFrame(columns=["Date", "Date_str", "Close_y", "Return_y", "Close_x", "Return_x"])

    closes = raw["Close"].dropna(how="any").sort_index()
    if stock_sym not in closes.columns or bench_sym not in closes.columns:
        return pd.DataFrame(columns=["Date", "Date_str", "Close_y", "Return_y", "Close_x", "Return_x"])

    merged = pd.DataFrame({"Date":pd.to_datetime(closes.index).tz_localize(None), 
                           "Close_y": closes[stock_sym].values,
                           "Close_x": closes[bench_sym].values})

    merged["Date_str"] = merged["Date"].dt.strftime("%d-%m-%Y")
    merged["Return_y"] = merged["Close_y"].pct_change()
    merged["Return_x"] = merged["Close_x"].pct_change()

    return merged.dropna().reset_index(drop=True)

def style_plotly_mobile(fig, title_text: str, y_title: str = "", x_title: str = ""):
    fig.update_layout(title=dict(text=title_text, font=dict(size=15, color="#1F4E78")), xaxis_title=x_title, yaxis_title=y_title, template="plotly_white", height=390, margin=dict(l=15, r=15, t=65, b=35), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)), hovermode="closest")
    return fig
#Applies consistent, clean styling and interactive hover settings to every Plotly chart

def style_plotly_chart(fig, title_text: str, y_title: str = "", x_title: str = "", height: int = 420):
    fig.update_layout(
        title=dict(text=title_text, font=dict(size=15, color="#1F4E78")),
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=60, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
        hovermode="closest",
    )
    return fig


st.sidebar.caption("**Data Note:** \nPrices are sourced via Yahoo Finance (`auto_adjust = True`)," 
                "meaning historical prices are automatically adjusted for stock splits, bonuses and dividends.")

st.sidebar.divider()


#Search Bar 
col_search, col_select, col_bench = st.columns([1.2, 1.4, 1.4])

with col_search:
    query = st.text_input("🔍 Search Company Name or Ticker:",
            placeholder="e.g., HDFC Bank, TCS, HINDUNILVR")

if query:
    search = yf.Search(query, max_results=10, session=session)
    equities = [q for q in search.quotes if q.get("quoteType") == "EQUITY"]

    # Prioritize NSE (.NS), then BSE (.BO), then international equities
    ind_comp = sorted(equities, key=lambda x: 
                (0 if str(x.get("symbol", "")).endswith(".NS")
                else 1 if str(x.get("symbol", "")).endswith(".BO") else 2
        )
    )

    if not ind_comp:
        st.warning(f"No equity match found for '{query}'. Try another company name.")
        st.stop()

    option_map = {
        f"{item.get('longname') or item.get('shortname')} ({item['symbol']} - {item.get('exchDisp', 'Equity')})": item
        for item in ind_comp[:8]
    }

    with col_select:
        selected_label = st.selectbox("🏢 Select Listed Company:", list(option_map.keys()))
    
    selected = option_map[selected_label]

    stock_ticker = selected["symbol"]
    company_name = selected.get("longname") or selected.get("shortname") or stock_ticker
    clean_ticker = stock_ticker.replace(".NS", "").replace(".BO", "")

    sector, industry = get_company_sector(stock_ticker)
    sector_label = detect_default(stock_ticker, sector, industry)
    stock_index_label = ("BSE Sensex (^BSESN) — Market Index" if stock_ticker.endswith(".BO") else "Nifty 50 (^NSEI) — Market Index")

    filtered_bench_keys = list(dict.fromkeys([stock_index_label, sector_label]))

    with col_bench:
        selected_bench_label = st.selectbox(f"Benchmark (Sector: {sector or "General"}):", 
                                            options = filtered_bench_keys, index = 0)

    benchmark_chosen_ticker = Benchmark[selected_bench_label]
    bench_name = selected_bench_label.split(" (")[0]

    
    if st.button("🚀 Run Beta and Risk Analysis", type="primary"):
        with st.spinner(
            f"Fetching {lookback_yrs}-Year {freq_label.lower()} data for {company_name} vs. {bench_name}..."
        ):
            df_merged = fetch_aligned_returns(
                stock_ticker, benchmark_chosen_ticker, lookback_yrs, interval
            )
            if df_merged.empty or len(df_merged) < 5:
                st.error("Not enough overlapping trading dates for regression.")
            else:
                st.session_state["tab1_data"] = {
                    "merged": df_merged,
                    "stock_ticker": stock_ticker,
                    "clean_ticker": clean_ticker,
                    "company_name": company_name,
                    "benchmark_chosen_ticker": benchmark_chosen_ticker,
                    "bench_name": bench_name,
                    "lookback_yrs": lookback_yrs,
                    "interval": interval,
                    "freq_label": freq_label,
                    "ann_factor": ann_factor,
                }

    if ( "tab1_data" not in st.session_state
        or "benchmark_chosen_ticker" not in st.session_state["tab1_data"]):
        st.caption("Click to run the calculations and load the charts.")
        st.stop()

    saved = st.session_state["tab1_data"]
    merged = saved["merged"]
    stock_ticker = saved["stock_ticker"]
    clean_ticker = saved["clean_ticker"]
    company_name = saved["company_name"]
    benchmark_chosen_ticker = saved["benchmark_chosen_ticker"]
    bench_name = saved["bench_name"]
    lookback_yrs = saved["lookback_yrs"]
    interval = saved["interval"]
    freq_label = saved["freq_label"]
    ann_factor = saved["ann_factor"]


    merged = fetch_aligned_returns(stock_ticker, benchmark_chosen_ticker, lookback_yrs, interval)

    x = merged["Return_x"].values  # Benchmark returns (Independent)
    y = merged["Return_y"].values  # Stock returns (Dependent)
    n = len(x)

    #OLS Regression & Anova Table 
    slope, intercept, r_val, p_val_slope, std_err_slope = stats.linregress(x, y)
    #Runs OLS regression to get the Beta, Alpha, correlation, p-value and standard error

    r_sq = r_val**2
    adj_r_sq = 1 - (1 - r_sq) * (n - 1) / (n - 2) if n > 2 else 0.0

    y_pred = intercept + slope * x
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    ss_reg = ss_tot - ss_res
    #Calculates predicted stock returns and splits it into ESS and RSS

    df_reg, df_res, df_tot = 1, n - 2, n - 1 #Computing degrees of freedom
    ms_reg, ms_res = ss_reg / df_reg, ss_res / df_res #Computing mean squares
    std_err_reg = np.sqrt(ms_res) #Computing overall SE of the regression

    f_stat = ms_reg / ms_res
    sig_f = stats.f.sf(f_stat, df_reg, df_res)
    #Calculate f-statistic and right-tail p-value

    t_stat_slope = slope / std_err_slope #t-statisitc for Beta
    std_err_int = std_err_reg * np.sqrt( #SE of Alpha
        1 / n + (np.mean(x) ** 2) / np.sum((x - np.mean(x)) ** 2)
    )

    t_stat_int = intercept / std_err_int #t-statisitc for Alpha
    p_val_int = 2 * stats.t.sf(np.abs(t_stat_int), df_res) #2-tail p-value for Alpha

    t_crit = stats.t.ppf(0.975, df_res)
    int_low, int_high = (
        intercept - t_crit * std_err_int,
        intercept + t_crit * std_err_int,)
    #Confidence interval for Alpha

    slope_low, slope_high = (
        slope - t_crit * std_err_slope,
        slope + t_crit * std_err_slope)
    #Confidence interval for Beta

    #Volatility and Blume Adjusted Beta 
    vol_stock = np.std(y, ddof = 1)*np.sqrt(ann_factor)*100
    vol_bench = np.std(x, ddof = 1)*np.sqrt(ann_factor)*100
    blume_beta = (2/3)*slope + (1/3)*1

    #Upside Beta vs. Downside Beta 
    up_mask = x>0
    down_mask = x<=0
    up_beta = stats.linregress(x[up_mask], y[up_mask]).slope if up_mask.sum() >= 5 else slope
    down_beta = stats.linregress(x[down_mask], y[down_mask]).slope if down_mask.sum() >= 5 else slope

    #p-Value 
    if p_val_slope < 0.0001:
        p_first_line = "< 0.0001"
        p_sub_line = f"Highly Significant (t = {t_stat_slope:.2f})"
    elif p_val_slope < 0.05:
        p_first_line = "< 0.05"
        p_sub_line = f"Significant ({p_val_slope:.4f})"
    else:
        p_first_line = "> 0.05 \n"
        p_sub_line = f"\nNot Significant" f"({p_val_slope:.4f})"

    beta_tag = (
        "Aggressive (> 1.1)"
        if slope > 1.10
        else ("Defensive (< 0.9)" if slope < 0.90 else "Market-Neutral"))

    #Distribution Shape Metrics 
    stock_skew = stats.skew(y)
    stock_kurt = stats.kurtosis(y)
    bench_skew = stats.skew(x)
    bench_kurt = stats.kurtosis(x)
    var_95_stock = np.percentile(y, 5)
    var_95_bench = np.percentile(x, 5)

    #Generating and Displaying KPIs
    st.markdown("---")
    st.subheader("📊 Beta & Regression Summary: \n"
      f"{company_name} ({stock_ticker}) vs. {selected_bench_label}")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Raw Equity Beta (β)", 
              f"{slope:.2f}", 
              f"{beta_tag}", 
              delta_color = "normal",
              delta_arrow = "off", 
              )
    
    c2.metric("Blume Adjusted Beta: ",
              f"{blume_beta:.2f}", 
              f"SE: ±{std_err_slope:.3f}", 
              delta_color = "normal", 
              delta_arrow = "off"
              )
    
    c3.metric("Market Risk Share (R²)", 
              f"{r_sq*100:.1f}%", 
              f"{(1-r_sq)*100 :.1f}% Stock-Specific Risk",
              delta_color = "inverse", 
              delta_arrow = "off")
    
    c4.metric("Statistical Significance (p-Value): ", 
              f"{p_first_line}",
              f"{p_sub_line}", 
              delta_color = "normal" if p_val_slope< 0.05 else "inverse", 
              delta_arrow = "off")
    
    c5.metric("Annualized Volatility", 
              f"{vol_stock:.1f}%", 
              f"vs. {bench_name}.{vol_bench:.1f}%",
              delta_color = "off",
              delta_arrow = "off")

    cov_xy = np.cov(y, x, ddof=1)[0, 1]
    var_x = np.var(x, ddof=1)
    blume_beta = (2 / 3) * slope + (1 / 3)
    periods_per_year = {"Daily": 252, "Weekly": 52, "Monthly": 12}.get(
        freq_label, 52
    )
    stock_vol = np.std(y, ddof=1) * np.sqrt(periods_per_year)
    mkt_vol = np.std(x, ddof=1) * np.sqrt(periods_per_year)
    sys_var = (slope ** 2) * var_x * periods_per_year

    with st.popover("ℹGlossary", use_container_width=False):
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**Beta (β):** Sensitivity of the stock's return to changes in "
                        "the returns of the benchmark. It measures the systematic risk of the stock.")
            st.latex(r"\beta = \frac{\operatorname{Cov}(R_s, R_m)}{\operatorname{Var}(R_m)}")
            st.caption(f"{cov_xy:.6f} ÷ {var_x:.6f} = {slope:.4f} ({n} {freq_label.lower()})")
            st.divider()

            st.markdown("**Market (Systematic) Risk:** Measures the risk caused due to changes in the overall market conditions.")
            st.latex(r"\sigma_{\text{sys}}^{2} = \beta^{2}\sigma_m^{2}, \;\; "
                     r"\sigma_{\text{sys}} = |\beta|\sigma_m")
            st.caption(f"Ann. var: {sys_var:.4f} | Ann. SD: {abs(slope) * mkt_vol:.2%}")
            st.divider()

            st.markdown("**p-value (for β):** It is the probability of observing extreme results"
                        "In simple words, it tells us whether the stock's movement is statistically related to the market or whether" \
                        "observed relationship could simply be due to random variation. ")
            st.latex(r"p = 2 \times P\left(t_{[df]} \ge |t_{\text{stat}}|\right)")   
            st.caption(f"p = 2 × P(t<sub>{n - 2}</sub> ≥ {abs(t_stat_slope):.2f})",unsafe_allow_html=True)
                        
        st.divider()


        with c2:
            st.markdown("**Blume Adjusted Beta:** It is an estimate of a stock's future beta, calculated by"
                        "adjusting its historical beta towards 1.")
            st.latex(r"\beta_{\text{Blume}} = \frac{2}{3}\beta_{\text{raw}} + \frac{1}{3}")
            st.caption(f"(2/3 × {slope:.4f}) + 1/3 = {blume_beta:.4f}")
            st.divider()

            st.markdown("**Annualized Volatility:** Measures how much an investment's returns fluctuate over a year."
                        "It indicates the degree of uncertainty or risk associated with the investment's returns.")
            st.latex(r"\sigma_{\text{ann}} = \sigma_{\text{period}} \times \sqrt{N}")
            st.caption(f"Stock: {stock_vol:.2%} | Benchmark: {mkt_vol:.2%} (N = {periods_per_year})")
            st.divider()

            st.markdown("**t-Statistic:** Measures how many standard errors is the Beta away from zero. It tells us how strongly the estimated result differs from zero relative to the uncertainty in that estimate.")
            st.latex(rf"t = \frac{{\beta - \mu}}{{SE_\beta}} = {t_stat_slope:.2f}")
            st.caption(f"The observed beta is {abs(t_stat_slope):.2f} SE units away from the null value.")

        st.divider()

    #Analysis and Insights
    direction_word = "more" if slope > 1 else "less"
    corr_word = ("strongly" if abs(r_val) >= 0.6 else ("moderately" if abs(r_val) >= 0.3 else "weakly"))
    pct_diff = abs(slope - 1) * 100

    st.info(
        f"**Bottom Line for {clean_ticker}:** Over the past {lookback_yrs} years, "
        f"{company_name} moved **{corr_word}** with **{bench_name}** "
        f"(**r = {r_val:.2f}**) and recorded an Equity Beta of **{slope:.2f}** "
        f"(**Blume Adjusted Beta = {blume_beta:.2f}**). **{r_sq*100:.1f}%** of its return "
        f"swings were driven by the benchmark, while **{(1 - r_sq)*100:.1f}%** were company-specific."
    )


    #Interactive Visual Chart Selector 
    t1, t2, t3, t4, t5, t6 = st.tabs([
        "Cumulative Wealth", 
        "Security Characteristic Line", 
        "Rolling & Multi-Period Beta", 
        "Up/Down Beta & Confidence Interval",
        "Risk Breakdown & Distribution",
         "What-If Analysis & Cost of Equity" ])

    #Visualisation 1 - Cumulative Wealth Trajectory
    with t1: 
        wealth_stock = (merged["Close_y"]/merged["Close_y"].iloc[0])*1000
        wealth_bench = (merged["Close_x"]/merged["Close_x"].iloc[0])*1000

        fig_wealth = go.Figure()
        fig_wealth.add_trace(go.Scatter(x=merged["Date"], y = wealth_stock, mode = "lines", name = f"{clean_ticker}", line = dict(color = "#000E4E", width = 2.0)))
        fig_wealth.add_trace(go.Scatter(x=merged["Date"], y=wealth_bench, mode="lines", name=f"{bench_name}", line=dict(color="#A9CAE7", width=1.8)))
        fig_wealth.add_hline(y=100, line_dash = "dash", line_color = "gray", opacity = 0.5)
        fig_wealth.update_layout(
            hovermode="x unified",
            legend=dict(
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.22,
                yanchor="top",
                entrywidth=190,
                entrywidthmode="pixels",
                itemsizing="constant",
            ),
            margin=dict(t=55, b=95),
        )
        st.plotly_chart(fig_wealth, use_container_width=True)

        style_plotly_chart(fig_wealth, title_text=f"Cumulative Wealth Trajectory (₹1000 Invested): {clean_ticker} vs. {bench_name}",y_title="Portfolio Value (₹)",x_title="Date",height=450)
        fig_wealth.update_layout(hovermode="x unified")
        spread_rs = wealth_stock.iloc[-1] - wealth_bench.iloc[-1]
        st.info(f"₹1000 invested at the start of this {lookback_yrs}-year period grew to ₹{wealth_stock.iloc[-1]:.2f} "
                    f"in {clean_ticker} vs. ₹{wealth_bench.iloc[-1]:.2f} in {bench_name} "f"(Net Alpha Spread: ₹{spread_rs:+.2f})."
        )


    #Visualisation 2 - Security Characteristic Line (SCL)
    with t2:
        x_pct = x*100
        y_pct = y*100

        x_line = np.linspace(x_pct.min(), x_pct.max(), 100)
        y_line = (intercept*100)+slope*x_line

        residuals_pct = y_pct - ((intercept*100)+slope*x_pct)
        s_err_pct = np.sqrt(np.sum(residuals_pct**2)/df_res)
        ci_band = (t_crit*s_err_pct*np.sqrt(1.0/n+((x_line - np.mean(x_pct))**2/np.sum((x_pct - np.mean(x_pct)) ** 2))))

        fig_scl = go.Figure()

        #Shaded 95% Confidence Interval 
        fig_scl.add_trace(go.Scatter(
                            x=np.concatenate([x_line, x_line[::-1]]),
                            y=np.concatenate([y_line + ci_band, (y_line - ci_band)[::-1]]),
                            fill="toself",
                            fillcolor="rgba(31, 78, 120, 0.14)",
                            line=dict(color="rgba(255,255,255,0)"),
                            name="95% Confidence Interval"))

        #Scattered dots for up-market periods and down-market periods
        fig_scl.add_trace(go.Scatter(
                            x=x_pct,
                            y=y_pct,
                            mode="markers",
                            name="Observed Returns",
                            text=merged["Date_str"],
                            hovertemplate="Date: %{text}<br>Benchmark: %{x:.2f}%<br>Stock: %{y:.2f}%<extra></extra>",
                            marker=dict(size=8, color=np.where(x_pct >= 0, "#10B981", "#EF4444"),opacity=0.75)))

        # OLS Regression Line (Slope = Beta, Intercept = Alpha)
        sign = "+" if slope >= 0 else "-"
        fig_scl.add_trace(go.Scatter(x=x_line,y=y_line,mode="lines",
                                    name = f"y = {intercept * 100:.2f}% {sign} {abs(slope):.2f}x",
                                    line=dict(color="#1F4E78", width=1.5)))

        #Reference 45 degree Market Line 
        fig_scl.add_trace(go.Scatter(x=x_line,y=x_line,mode="lines",name="Market Baseline (β = 1.00)",line=dict(color="black", width=1.0, dash="dash")))

        style_plotly_chart(fig_scl,title_text=f"Security Characteristic Line: {clean_ticker} vs. {bench_name}",y_title=f"{clean_ticker} {freq_label} Return (%)",
                            x_title=f"{bench_name} {freq_label} Return (%)",height=470)
        
        fig_scl.update_layout(legend=dict(
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.22,
                yanchor="top",
                entrywidth=190,
                entrywidthmode="pixels",
                itemsizing="constant",
            ),
            margin=dict(t=55, b=105),
        )
        st.plotly_chart(fig_scl, use_container_width=True)

        st.info("A Security Characterisitc Line is a regression line that shows the relationship" \
                "between an individual security's returns and the market's returns. " \
                "The steeper the SCL, the higher the stock's β and its sensitivity to market movements")

    
    #Visualisation 3 - Rolling Beta  and 4 - Beta Across Estimation Periods
    with t3: 
        col_roll, col_horizon = st.columns([1.2, 1], gap = "large")

        with col_roll: #Rolling Beta 
            # Rolling covariance divided by rolling variance over user-selected window
            rolling_cov = merged["Return_y"].rolling(roll_win).cov(merged["Return_x"])
            rolling_var = merged["Return_x"].rolling(roll_win).var()
            rolling_beta = (rolling_cov / rolling_var).dropna()
            roll_dates = merged.loc[rolling_beta.index, "Date"]
            
            rb_mean = rolling_beta.mean()
            rb_std = rolling_beta.std()
            
            fig_rb = go.Figure()
            fig_rb.add_trace(go.Scatter(x=roll_dates,y=rolling_beta.values,mode="lines",
                            name=f"Rolling β ({roll_win} {unit_suffix})",line=dict(color="#1F4E78", width=2)))
        
            fig_rb.add_hline(y=slope,line_dash="dash",line_color="#F6880A",annotation_text=f"Static β ({slope:.2f})")

            fig_rb.add_hrect(y0=rb_mean - rb_std,y1=rb_mean + rb_std,fillcolor="rgba(31, 78, 120, 0.12)",
                             line_width=0,annotation_text="±1 σ",annotation_position="top left")
            
            style_plotly_chart(fig_rb, f"Rolling Beta ({roll_win}-{unit_suffix} Window)",
                            y_title="Rolling Beta (β)",x_title="Date",height=430)
            
            st.plotly_chart(fig_rb, use_container_width=True)

            st.info("Rolling Beta measures how a security's β changes over time by repeatedly" \
                    "calculating beta using a fixed observation window." \
                    "Rolling Beta helps identify whether a stock's systematic risk and sensitivity" \
                    "to market movements remain stable or change over time.")


        with col_horizon: #Beta across Estimation periods 
            end_d = pd.Timestamp.today().normalize()
            start_d = end_d - pd.DateOffset(years=5, days=14)

            s_raw = yf.Ticker(stock_ticker, session=session).history(
                period="6y", interval=interval, auto_adjust=True
            )
            b_raw = yf.Ticker(benchmark_chosen_ticker, session=session).history(
                period="6y", interval=interval, auto_adjust=True
            )

            s_5y = s_raw[["Close"]].rename_axis("Date").reset_index()
            b_5y = b_raw[["Close"]].rename_axis("Date").reset_index()
            s_5y["Date"] = pd.to_datetime(s_5y["Date"]).dt.tz_localize(None).dt.normalize()
            b_5y["Date"] = pd.to_datetime(b_5y["Date"]).dt.tz_localize(None).dt.normalize()

            full_5y = (
                pd.merge(b_5y, s_5y, on="Date", how="inner")
                .sort_values("Date")
                .reset_index(drop=True)
            )

            if full_5y.empty:
                st.warning(f"No overlapping 5Y history returned for {stock_ticker} and {benchmark_chosen_ticker}.")
            else:
                end_dt = full_5y["Date"].max()
                horizons = [1, 2, 3, 5]
                horizon_labels = []
                horizon_betas = []

                for yrs in horizons:
                    start_dt = end_dt - pd.DateOffset(years=yrs)
                    sub = full_5y.loc[full_5y["Date"] >= start_dt].copy()
                    r_b = sub["Close_x"].pct_change().dropna()
                    r_s = sub["Close_y"].pct_change().dropna()
                    aligned = pd.concat([r_b, r_s], axis=1, keys=["bench", "stock"]).dropna()

                    if len(aligned) >= 5 and aligned["bench"].var(ddof=1) > 0:
                        cov_h = aligned["stock"].cov(aligned["bench"])
                        var_h = aligned["bench"].var(ddof=1)
                        horizon_labels.append(f"{yrs}Y (n={len(aligned)})")
                        horizon_betas.append(cov_h / var_h)

                fig_horizons = go.Figure()
                fig_horizons.add_trace(
                    go.Bar(
                        x=horizon_labels,
                        y=horizon_betas,
                        name=f"{clean_ticker} Raw Beta",
                        marker_color="#000E4E",
                        text=[f"{b:.2f}" for b in horizon_betas],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_horizons.add_hline(
                    y=1.0,
                    line_dash="dash",
                    line_color="gray",
                    opacity=0.6,
                    annotation_text="Market (β = 1.00)",
                    annotation_position="top right",
                )
                style_plotly_chart(
                    fig_horizons,
                    title_text=f"Beta Across Estimation Horizons: {clean_ticker} vs. {bench_name}",
                    y_title="Raw Beta (β)",
                    x_title="Estimation Window",
                    height=420,
                )
                st.plotly_chart(fig_horizons, width="stretch")

                st.info("Multi-period Beta involves calculating a stock's beta using different time periods"
                        "to understand how its sensitivity to market movements changes depending on the period considered"
                        "Beta estimates can differ accross estimation periods because a stock's risk and market" \
                        "sensitivity may change over time.")

    
    #Visualisation 5 - Upside/Downside Beta & 6 - Market Movement
    with t4: 
        col_ud, col_ci = st.columns(2, gap="large")

        with col_ud:
            down_mask = x <= 0
            up_mask = x > 0
            beta_down = (
                np.cov(y[down_mask], x[down_mask], ddof=1)[0, 1]
                / np.var(x[down_mask], ddof=1)
                if down_mask.sum() >= 2
                else np.nan
            )
            beta_up = (
                np.cov(y[up_mask], x[up_mask], ddof=1)[0, 1]
                / np.var(x[up_mask], ddof=1)
                if up_mask.sum() >= 2
                else np.nan
            )

            down_bar = -abs(beta_down) if np.isfinite(beta_down) else np.nan
            down_txt = f"{beta_down:.2f}" if np.isfinite(beta_down) else "N/A"
            up_txt = f"{beta_up:.2f}" if np.isfinite(beta_up) else "N/A"

            fig_updown = go.Figure()
            for label, bar_y, txt, color in [
                ("Downside Beta (β⁻)", down_bar, down_txt, "#B91C1C"),
                ("Upside Beta (β⁺)", beta_up, up_txt, "#2563EB"),
                ("Traditional Beta (β)", slope, f"{slope:.2f}", "#16A34A"),
            ]:
                fig_updown.add_trace(
                    go.Bar(
                        x=[clean_ticker],
                        y=[bar_y],
                        name=label,
                        marker_color=color,
                        text=[txt],
                        customdata=[txt],
                        hovertemplate=f"{label}: %{{customdata}}<extra></extra>",
                        textposition="outside",
                        cliponaxis=False,
                    )
                )

            fig_updown.add_hline(y=0, line_color="#64748B", line_width=1.2)
            style_plotly_chart(
                fig_updown,
                title_text=f"Dual Beta: {clean_ticker}",
                y_title="Beta (β)",
                x_title="",
                height=380,
            )
            fig_updown.update_layout(
                barmode="group",
                legend=dict(
                    orientation="h",
                    x=0.5,
                    xanchor="center",
                    y=-0.18,
                    yanchor="top",
                    entrywidth=175,
                    entrywidthmode="pixels",
                ),
                margin=dict(t=55, b=85),
            )
            st.plotly_chart(fig_updown, width="stretch")

            st.info("Shows how sensitive a stock is to the market, when the market goes up (Upside Beta), " \
                    "or when the market goes down (Downside Beta)."
                    "It helps us assess how a stock behaves under different market conditions and whether" \
                    "its sensitivity to market movements is symmetrical.")



        with col_ci:
            fig_dual_scl = go.Figure()

            for label, mask, color in [
                (f"Downside (R<sub>m</sub> ≤ 0, β⁻ = {beta_down:.2f})", down_mask, "#B91C1C"),
                (f"Upside (R<sub>m</sub> > 0, β⁺ = {beta_up:.2f})", up_mask, "#2563EB"),
            ]:
                x_sub, y_sub = x[mask], y[mask]
                fig_dual_scl.add_trace(
                    go.Scatter(
                        x=x_sub * 100,
                        y=y_sub * 100,
                        mode="markers",
                        name=label,
                        marker=dict(color=color, size=6, opacity=0.65),
                    )
                )
                if len(x_sub) >= 2 and np.var(x_sub, ddof=1) > 0:
                    s_sub, i_sub, _, _, _ = stats.linregress(x_sub, y_sub)
                    x_line = np.linspace(x_sub.min(), x_sub.max(), 30)
                    fig_dual_scl.add_trace(
                        go.Scatter(
                            x=x_line * 100,
                            y=(i_sub + s_sub * x_line) * 100,
                            mode="lines",
                            line=dict(color=color, width=2.4),
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )

            fig_dual_scl.add_vline(x=0, line_dash="dash", line_color="#64748B", opacity=0.6)
            fig_dual_scl.add_hline(y=0, line_dash="dash", line_color="#64748B", opacity=0.6)

            style_plotly_chart(
                fig_dual_scl,
                title_text=f"How {clean_ticker} reacts in Up vs. Down Markets",
                y_title=f"{clean_ticker} {freq_label} Return (%)",
                x_title=f"{bench_name} {freq_label} Return (%)",
                height=400,
            )
            fig_dual_scl.update_layout(
                legend=dict(
                    orientation="h",
                    x=0.5,
                    xanchor="center",
                    y=-0.22,
                    yanchor="top",
                    entrywidth=230,
                    entrywidthmode="pixels",
                    itemsizing="constant",
                ),
                margin=dict(t=55, b=95),
            )
            st.plotly_chart(fig_dual_scl, width="stretch")

            for label, mask, color in [
                (f"Downside: β⁻ = {beta_down:.2f} (n={int(down_mask.sum())})", down_mask, "#B91C1C"),
                (f"Upside: β⁺ = {beta_up:.2f} (n={int(up_mask.sum())})", up_mask, "#2563EB"),]:
                down_rs = -10 * beta_down
                up_rs = 10 * beta_up
            st.info(
                f"On ₹1,000 invested, a 1% {bench_name} drop corresponds to {down_rs:+.2f} ₹ "
                f"in {clean_ticker} (β⁻ = {beta_down:.2f}, {int(down_mask.sum())} down periods), "
                f"while a 1% rise corresponds to {up_rs:+.2f} ₹ "
                f"(β⁺ = {beta_up:.2f}, {int(up_mask.sum())} up periods)."
            )




    #Visualization 7 - Systematic/Unsystematic Risk and 8 - Distribution
    with t5: 
        col_risk, col_dist = st.columns([1, 1.5], gap = "large")

        with col_risk: 
            st.subheader("Systematic vs. Unsystematic Risk")
            sys_risk_pct = r_sq * 100.0
            unsys_risk_pct = (1.0 - r_sq) * 100

            fig_risk = go.Figure()
            fig_risk.add_trace(
                go.Bar(
                x=[clean_ticker],
                y=[sys_risk_pct],
                orientation="v",
                width = 0.35,
                name=f"Systematic / Market (R² = {sys_risk_pct:.1f}%)",
                marker_color="#000E4E",
                text=[f"{sys_risk_pct:.1f}%"],
                textposition="inside",
            )
        )
            fig_risk.add_trace(
                go.Bar(
                    x=[clean_ticker],
                    y=[unsys_risk_pct],
                    width = 0.35,
                    orientation="v",
                    name=f"Unsystematic / Company (1 − R² = {unsys_risk_pct:.1f}%)",
                    marker_color="#799CBB",
                    text=[f"{unsys_risk_pct:.1f}%"],
                    textposition="inside",
                )
            )

            style_plotly_chart(
                fig_risk,
                title_text=f"Risk Breakdown: {clean_ticker}",
                y_title="Variance σ² ",
                x_title="",
                height=380,
            )
            fig_risk.update_layout(
                barmode="stack",
                yaxis=dict(range=[0, 100]),
                legend=dict(
                    orientation="h",
                    x=0.5,
                    xanchor="center",
                    y=-0.18,
                    yanchor="top",
                    entrywidth=230,
                    entrywidthmode="pixels",
                ),
                margin=dict(t=55, b=85),
            )
            st.plotly_chart(fig_risk, width="stretch")

            st.info("**Systematic Risk** is the risk of losing money due to market-wide events that affect most investments," \
                    "such as economic recessions, inflation, or changes in interest rates." \
                    "\n This risk is measured by Beta."
                    "\n **Unsystematic Risk** is the risk of losing money due to problems affecting a particular" \
                    "company or industry rather than the overall market.\n Diversification helps reduce Unsystematic Risk.")

        with col_dist:
            st.subheader("Return Distribution & Tail Risk")
            s_ret_pct = y * 100.0
            b_ret_pct = x * 100.0

            mu_s, sig_s = float(np.mean(s_ret_pct)), float(np.std(s_ret_pct, ddof=1))
            hist_var_95 = var_95_stock * 100.0
            param_var_95 = mu_s - 1.645 * sig_s

            x_min = min(float(s_ret_pct.min()), mu_s - 4 * sig_s)
            x_max = max(float(s_ret_pct.max()), mu_s + 4 * sig_s)
            x_grid = np.linspace(x_min, x_max, 250)

            fig_dist = go.Figure()
            fig_dist.add_trace(
                go.Histogram(
                    x=s_ret_pct,
                    histnorm="probability density",
                    name=f"{clean_ticker} Returns",
                    marker_color="#1f77b4",
                    opacity=0.55,
                    nbinsx=30,
                )
            )
            fig_dist.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=stats.norm.pdf(x_grid, loc=mu_s, scale=sig_s),
                    mode="lines",
                    name=f"Normal Curve (μ = {mu_s:.2f}%, σ = {sig_s:.2f}%)",
                    line=dict(color="#000E4E", width=2.0),
                )
            )

            fig_dist.add_vline(
                x=hist_var_95,
                line_dash="dash",
                line_color="#d62728",
                annotation_text=f"Hist. 95% VaR: {hist_var_95:.2f}%",
                annotation_position="top left",
            )
            fig_dist.add_vline(
                x=param_var_95,
                line_dash="dot",
                line_color="#6b7280",
                annotation_text=f"Normal 95% VaR: {param_var_95:.2f}%",
                annotation_position="bottom left",
            )

            fig_dist.update_layout(
                height=360,
                xaxis_title="Period Return (%)",
                yaxis_title="Density",
                legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.22, yanchor="top"),
                margin=dict(l=20, r=20, t=30, b=95),
            )

            st.plotly_chart(fig_dist, width="stretch")

            dist_summary = pd.DataFrame(
                {
                    "Metric": [
                        "Annualized Volatility",
                        "Skewness",
                        "Excess Kurtosis",
                        "95% Historical VaR",
                        "95% Parametric VaR",
                    ],
                    clean_ticker: [
                        f"{vol_stock:.2f}%",
                        f"{stock_skew:.2f}",
                        f"{stock_kurt:.2f}",
                        f"{hist_var_95:.2f}%",
                        f"{param_var_95:.2f}%",
                    ],
                    benchmark_chosen_ticker: [
                        f"{vol_bench:.2f}%",
                        f"{bench_skew:.2f}",
                        f"{bench_kurt:.2f}",
                        f"{np.percentile(b_ret_pct, 5):.2f}%",
                        f"{float(np.mean(b_ret_pct)) - 1.645 * float(np.std(b_ret_pct, ddof=1)):.2f}%",
                    ],
                }
            )

            st.dataframe(dist_summary, width="stretch", hide_index=True)

    #Interactive Market Sensitivity Simulator & Ke
    
    with t6:
        sim_col, capm_col = st.columns([1.15, 1], gap="large")

        with sim_col:
            st.markdown("Market Sensitivity Simulator")
            shock_pct = st.slider(f"Simulate {bench_name} Move (%)", 
                                min_value = -10.0, max_value = 10.0, 
                                value = 2.0, step = 0.5, 
                                format = "%+.1f%%")
            ols_shock_response = (intercept*100)+slope*shock_pct
            active_asym_beta = up_beta if shock_pct>=0 else down_beta
            asym_shock_response = (intercept*100)+active_asym_beta*shock_pct

            sc1, sc2, sc3 = st.columns(3)
            sc1.metric(f"{bench_name} Move", f"{shock_pct:+.2f}%")
            sc2.metric("Expected Stock Move (β)", f"{ols_shock_response:+.2f}%")
            sc3.metric("Asymmetric Move (β⁺/β⁻)",f"{asym_shock_response:+.2f}%",
                        f"Using {'β⁺' if shock_pct >= 0 else 'β⁻'}: {active_asym_beta:.2f}",delta_color="off", delta_arrow = "off")

        with capm_col:
            st.subheader("CAPM Rate Assumptions")
            live_rfr, rfr_source = fetch_india_10y_gsec()

            rf_col, rm_col = st.columns(2)

            with rf_col:
                rfr_pct = st.number_input(f"Risk-Free Rate Rf (%) [{rfr_source}]", min_value = 0.0, max_value = 20.0, 
                                            value = float(live_rfr), step = 0.05, help = "Extracted from India 10-Year G-Sec yield; editable for scenario testing.")

            with rm_col:
                rm_model = st.selectbox("Expected Market Return:", 
                                            ["Long-Term Nifty TRI (12.75%)", 
                                            "Rf + Indian ERP (Rf + 6.50%)", 
                                            "Sample Period Annualized CAGR", 
                                            "Custom Expected Return (%)"])

            custom_rm_pct = 12.75
            if rm_model == "Custom Expected Return (%)":
                custom_rm_pct = st.number_input("Enter expected market return (%):",
                min_value=1.0,
                max_value=40.0,
                value=12.75,
                step=0.25,)

            st.divider()

            #Expected Market Return based on selected model
            sample_years = max((merged["Date"].iloc[-1] - merged["Date"].iloc[0]).days / 365.25, 0.25)
            sample_bench_cagr = ((merged["Close_x"].iloc[-1] / merged["Close_x"].iloc[0]) ** (1.0 / sample_years) - 1.0) * 100.0
            if rm_model == "Long-Term Nifty 50 TRI (12.75%)":
                rm_pct = 12.75
            elif rm_model == "Rf + Indian ERP (Rf + 6.50%)":
                rm_pct = rfr_pct + 6.50
            elif rm_model == "Sample Period Annualized CAGR":
                rm_pct = float(np.clip(sample_bench_cagr, 1.0, 40.0))
            else:
                rm_pct = custom_rm_pct
            
            erp_pct = rm_pct - rfr_pct
            ke_raw = rfr_pct + slope * erp_pct
            ke_blume = rfr_pct + blume_beta * erp_pct

            st.markdown("CAPM Cost of Equity Calculator")
            st.caption(f"$K_e = R_f +\\beta(R_m- R_f)$")
            st.caption(f"**$R_f$ =** {rfr_pct:.2f}% | **$R_m$ =** {rm_pct:.2f}% | **ERP =** {erp_pct:.2f}%")
            cc1, cc2, cc3 = st.columns(3)
            cc1.metric("$K_e$ (Raw β)", f"{ke_raw:.2f}%")
            cc2.metric("$K_e$ (Blume β)", f"{ke_blume:.2f}%")
            cc3.metric("Stock Risk Premium", f"{slope * erp_pct:.2f}%")






