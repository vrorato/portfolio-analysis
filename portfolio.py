import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, date
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PortfolioLens · Analytics Dashboard",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: #e8e4dc; }
.stApp { background: #0d0f14; }

[data-testid="stSidebar"] { background: #111318 !important; border-right: 1px solid #1e2230; }
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 { font-family: 'Syne', sans-serif; color: #c8f77c; }

h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

.metric-card {
    background: linear-gradient(135deg, #151821 0%, #111318 100%);
    border: 1px solid #1e2230; border-radius: 12px; padding: 20px;
    text-align: center; transition: border-color 0.3s;
}
.metric-card:hover { border-color: #c8f77c44; }
.metric-label {
    font-family: 'DM Mono', monospace; font-size: 10px; letter-spacing: 0.15em;
    color: #5a6070; text-transform: uppercase; margin-bottom: 6px;
}
.metric-value { font-family: 'Syne', sans-serif; font-size: 22px; font-weight: 700; color: #e8e4dc; }
.metric-value.positive { color: #c8f77c; }
.metric-value.negative { color: #ff6b6b; }
.metric-delta { font-family: 'DM Mono', monospace; font-size: 10px; color: #5a6070; margin-top: 4px; }

.section-header {
    font-family: 'Syne', sans-serif; font-size: 13px; font-weight: 700;
    letter-spacing: 0.2em; text-transform: uppercase; color: #5a6070;
    border-bottom: 1px solid #1e2230; padding-bottom: 8px;
    margin-bottom: 16px; margin-top: 24px;
}

.hero-title {
    font-family: 'Syne', sans-serif; font-size: 42px; font-weight: 800;
    letter-spacing: -0.02em; color: #e8e4dc; line-height: 1.1;
}
.hero-accent { color: #c8f77c; }
.hero-sub {
    font-family: 'DM Mono', monospace; font-size: 12px;
    color: #5a6070; letter-spacing: 0.1em; margin-top: 8px;
}

.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSelectbox > div > div > div {
    background: #151821 !important; border: 1px solid #1e2230 !important;
    color: #e8e4dc !important; font-family: 'DM Mono', monospace !important;
    border-radius: 8px !important;
}

.stButton > button {
    font-family: 'Syne', sans-serif; font-weight: 700; font-size: 14px;
    letter-spacing: 0.05em; background: #c8f77c; color: #0d0f14;
    border: none; border-radius: 8px; padding: 12px 28px;
    transition: all 0.2s; width: 100%;
}
.stButton > button:hover {
    background: #d8ff8c; transform: translateY(-1px); box-shadow: 0 4px 20px #c8f77c44;
}

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #0d0f14; }
::-webkit-scrollbar-thumb { background: #1e2230; border-radius: 2px; }
hr { border-color: #1e2230 !important; }
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
/* Do NOT hide header — it contains the sidebar collapse/expand button */
header [data-testid="stToolbar"] {visibility: visible;}
header [data-testid="baseButton-headerNoPadding"] {visibility: visible !important;}
</style>
""", unsafe_allow_html=True)

# ─── HELPERS ────────────────────────────────────────────────────────────────────
def fmt_pct(v, decimals=2):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "N/A"
    return f"{v*100:.{decimals}f}%"

def fmt_num(v, decimals=2):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "N/A"
    return f"{v:.{decimals}f}"

def fmt_val(v, is_pct=True, decimals=2):
    return fmt_pct(v, decimals) if is_pct else fmt_num(v, decimals)

def val_color(v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "#e8e4dc"
    return "#c8f77c" if v > 0 else ("#ff6b6b" if v < 0 else "#e8e4dc")

@st.cache_data(ttl=3600, show_spinner=False)
def download_data(tickers_tuple, start, end):
    tickers = list(tickers_tuple)
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data = data["Close"]
    elif len(tickers) == 1:
        data = data[["Close"]]
        data.columns = tickers
    data = data.dropna(how="all")
    return data

def compute_portfolio_returns(prices, weights):
    returns = prices.pct_change().dropna()
    return (returns * weights).sum(axis=1)

def compute_metrics(returns, rf=0.0, periods=252):
    r = returns.dropna()
    if len(r) < 10:
        return {}
    cum = (1 + r).cumprod()
    total_return = cum.iloc[-1] - 1
    n_years = len(r) / periods
    cagr = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0
    ann_vol = r.std() * np.sqrt(periods)
    excess = r - rf / periods
    sharpe = (excess.mean() / r.std() * np.sqrt(periods)) if r.std() > 0 else 0
    neg = r[r < 0]
    sortino = (excess.mean() * periods / (neg.std() * np.sqrt(periods))) if len(neg) > 0 and neg.std() > 0 else 0
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    max_dd = dd.min()
    max_dd_date = dd.idxmin()
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0
    win_rate = (r > 0).mean()
    avg_win = r[r > 0].mean() if (r > 0).any() else 0
    avg_loss = r[r < 0].mean() if (r < 0).any() else 0
    profit_factor = abs(r[r > 0].sum() / r[r < 0].sum()) if r[r < 0].sum() != 0 else np.inf
    var_95 = r.quantile(0.05)
    cvar_95 = r[r <= var_95].mean()
    skew = r.skew()
    kurt = r.kurtosis()
    threshold = rf / periods
    gains = (r[r > threshold] - threshold).sum()
    losses = (threshold - r[r < threshold]).sum()
    omega = gains / losses if losses > 0 else np.inf
    ulcer = float(np.sqrt((dd ** 2).mean()))

    def period_ret(r, days):
        return (1 + r.iloc[-days:]).prod() - 1 if len(r) >= days else np.nan

    return {
        "Cumulative Return": total_return,
        "CAGR": cagr,
        "Volatility (Ann.)": ann_vol,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "Calmar Ratio": calmar,
        "Max Drawdown": max_dd,
        "Max DD Date": str(max_dd_date.date()) if hasattr(max_dd_date, "date") else str(max_dd_date),
        "Omega Ratio": omega,
        "Win Rate": win_rate,
        "Avg. Win": avg_win,
        "Avg. Loss": avg_loss,
        "Profit Factor": profit_factor,
        "Skewness": skew,
        "Kurtosis": kurt,
        "VaR (95%)": var_95,
        "CVaR (95%)": cvar_95,
        "Ulcer Index": ulcer,
        "MTD": period_ret(r, 21),
        "3M": period_ret(r, 63),
        "6M": period_ret(r, 126),
        "YTD": float((1 + r[r.index.year == r.index[-1].year]).prod() - 1),
        "1Y": period_ret(r, 252),
        "Best Day": float(r.max()),
        "Worst Day": float(r.min()),
    }

def compute_drawdown_series(returns):
    cum = (1 + returns).cumprod()
    return (cum - cum.cummax()) / cum.cummax()

# ─── PLOTLY THEME ────────────────────────────────────────────────────────────────
THEME = dict(
    bg="#0d0f14", paper="#111318", grid="#1e2230", text="#e8e4dc",
    muted="#5a6070", portfolio="#c8f77c", benchmark="#5b8dee",
    negative="#ff6b6b", positive="#c8f77c",
)

def apply_theme(fig, title=""):
    fig.update_layout(
        title=dict(text=title, font=dict(family="Syne", size=14, color=THEME["text"])),
        plot_bgcolor=THEME["bg"], paper_bgcolor=THEME["paper"],
        font=dict(family="DM Mono", color=THEME["muted"], size=11),
        xaxis=dict(gridcolor=THEME["grid"], linecolor=THEME["grid"]),
        yaxis=dict(gridcolor=THEME["grid"], linecolor=THEME["grid"]),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=THEME["text"])),
        margin=dict(l=40, r=20, t=50, b=40),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#151821", font_color="#e8e4dc", font_family="DM Mono"),
    )
    return fig

# ─── SESSION STATE ───────────────────────────────────────────────────────────────
if "assets" not in st.session_state:
    st.session_state.assets = [{"ticker": "AAPL", "weight": 50.0},
                                {"ticker": "MSFT", "weight": 50.0}]
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False
if "_start_date_value" not in st.session_state:
    st.session_state._start_date_value = date(2019, 1, 1)

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:8px 0 20px 0;">
        <div style="font-family:'Syne',sans-serif;font-size:22px;font-weight:800;color:#e8e4dc;">
            ◈ Portfolio<span style="color:#c8f77c;">Lens</span>
        </div>
        <div style="font-family:'DM Mono',monospace;font-size:10px;color:#5a6070;letter-spacing:0.15em;margin-top:4px;">
            PORTFOLIO ANALYTICS ENGINE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Portfolio Composition</div>', unsafe_allow_html=True)

    mode = st.radio("Mode", ["Multi-Asset Portfolio", "Single Asset"], horizontal=True,
                    label_visibility="collapsed")

    if mode == "Single Asset":
        single_ticker = st.text_input("Asset Ticker", value="AAPL",
                                      key="single_ticker").upper().strip()
        st.session_state.assets = [{"ticker": single_ticker, "weight": 100.0}]

    else:
        # ── Add row ──────────────────────────────────────────────────────────────
        ca, cb = st.columns([2, 1])
        with ca:
            new_ticker = st.text_input("", placeholder="Ticker e.g. NVDA",
                                       key="new_ticker_input",
                                       label_visibility="collapsed")
        with cb:
            new_weight = st.number_input("", min_value=1, max_value=100, value=25,
                                         key="new_weight_input",
                                         label_visibility="collapsed")

        add_col, eq_col = st.columns(2)
        with add_col:
            if st.button("＋ Add", key="add_asset"):
                t = new_ticker.upper().strip()
                if t and t not in [a["ticker"] for a in st.session_state.assets]:
                    st.session_state.assets.append({"ticker": t, "weight": float(new_weight)})
                st.rerun()
        with eq_col:
            if st.button("⚖ Equal", key="equalize"):
                n = len(st.session_state.assets)
                eq = round(100.0 / n, 2)
                for a in st.session_state.assets:
                    a["weight"] = eq
                st.rerun()

        # ── Editable table — single controlled widget, no per-row key issues ──
        # st.data_editor owns the full dataframe. We read its output and sync
        # back to session_state. Equalize just updates st.session_state.assets
        # and reruns — data_editor rebuilds from the new dataframe, so weights
        # always display correctly.
        df_assets = pd.DataFrame([
            {"Ticker": a["ticker"], "Weight %": float(a["weight"])}
            for a in st.session_state.assets
        ])

        edited = st.data_editor(
            df_assets,
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker", width="medium"),
                "Weight %": st.column_config.NumberColumn(
                    "Weight %", min_value=0.0, max_value=100.0,
                    step=1.0, format="%.1f"
                ),
            },
            num_rows="fixed",
            use_container_width=True,
            hide_index=True,
            key="assets_editor",
        )

        # Sync edits back — uppercase tickers as user types
        st.session_state.assets = [
            {"ticker": str(row["Ticker"]).upper().strip(),
             "weight": float(row["Weight %"])}
            for _, row in edited.iterrows()
            if str(row["Ticker"]).strip()
        ]

        # Remove buttons
        if len(st.session_state.assets) > 1:
            rm_cols = st.columns(len(st.session_state.assets))
            for i, asset in enumerate(st.session_state.assets):
                if rm_cols[i].button(f"✕ {asset['ticker']}", key=f"rm_{i}"):
                    st.session_state.assets.pop(i)
                    st.rerun()

        # ── Weight total indicator ────────────────────────────────────────────
        total_w = sum(float(a.get("weight", 0)) for a in st.session_state.assets)
        wcolor = "#c8f77c" if abs(total_w - 100) < 1.0 else "#ff6b6b"
        tick = "✓" if abs(total_w - 100) < 1.0 else "⚠"
        st.markdown(
            f"<div style='font-family:DM Mono;font-size:10px;color:{wcolor};"
            f"margin:6px 0 4px 0;'>TOTAL: {total_w:.1f}% {tick}</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-header">Benchmark</div>', unsafe_allow_html=True)
    benchmark = st.text_input("Benchmark Ticker", value="SPY",
                               key="benchmark").upper().strip()

    # ─── Date Range ──────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Date Range</div>', unsafe_allow_html=True)

    # Preset buttons write ONLY to our own backing key, never a widget key
    p1, p2, p3, p4 = st.columns(4)
    for col, label, years in [(p1,"1Y",1),(p2,"3Y",3),(p3,"5Y",5),(p4,"Max",20)]:
        if col.button(label, key=f"preset_{label}"):
            st.session_state._start_date_value = date(
                max(2000, date.today().year - years),
                date.today().month,
                date.today().day,
            )
            st.rerun()

    # No key= on date_inputs — Streamlit will auto-key them.
    # We pass value= from our backing store; user edits sync back after render.
    cd1, cd2 = st.columns(2)
    with cd1:
        start_date = st.date_input("Start", value=st.session_state._start_date_value)
    with cd2:
        end_date = st.date_input("End", value=date.today())

    # Sync whatever the user manually chose back into our backing store
    st.session_state._start_date_value = start_date

    st.markdown('<div class="section-header">Settings</div>', unsafe_allow_html=True)
    rf_rate = st.slider("Risk-Free Rate (%)", 0.0, 10.0, 4.5, 0.1) / 100
    st.selectbox("Rebalancing", ["Buy & Hold", "Monthly", "Quarterly", "Annually"])

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("▶  RUN ANALYSIS", key="run_btn"):
        st.session_state.analyzed = True

# ─── MAIN AREA ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:32px 0 24px 0;border-bottom:1px solid #1e2230;margin-bottom:32px;">
    <div class="hero-title">Portfolio <span class="hero-accent">Analytics</span><br>Dashboard</div>
    <div class="hero-sub">◈ POWERED BY YFINANCE · QUANTITATIVE ANALYSIS ENGINE</div>
</div>
""", unsafe_allow_html=True)

if not st.session_state.analyzed:
    c1, c2, c3 = st.columns(3)
    for col, icon, title, desc in [
        (c1, "◈", "Multi-Asset Portfolio",
         "Build custom portfolios with dynamic weighting and real-time data from Yahoo Finance"),
        (c2, "◇", "Benchmark Comparison",
         "Side-by-side performance and risk metrics against any market benchmark"),
        (c3, "◉", "50+ Risk Metrics",
         "Sharpe, Sortino, Calmar, Max Drawdown, VaR, CVaR, Omega and more"),
    ]:
        col.markdown(f"""
        <div class="metric-card" style="text-align:left;padding:28px;">
            <div style="font-size:24px;color:#c8f77c;margin-bottom:12px;">{icon}</div>
            <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:15px;
                color:#e8e4dc;margin-bottom:8px;">{title}</div>
            <div style="font-size:12px;color:#5a6070;line-height:1.6;">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center;margin-top:60px;">
        <div style="font-family:'Syne',sans-serif;font-size:14px;color:#5a6070;">
            Configure your portfolio in the sidebar, then click
            <span style="color:#c8f77c;">▶ RUN ANALYSIS</span>
        </div>
    </div>""", unsafe_allow_html=True)

else:
    # ─── LOAD DATA ───────────────────────────────────────────────────────────────
    tickers = [a["ticker"] for a in st.session_state.assets]
    weights_raw = [a["weight"] for a in st.session_state.assets]
    total_w = sum(weights_raw)
    weights = [w / total_w for w in weights_raw]

    all_tickers = list(dict.fromkeys(tickers + [benchmark]))

    with st.spinner("Fetching market data from Yahoo Finance…"):
        try:
            prices = download_data(tuple(all_tickers), str(start_date), str(end_date))
            if prices.empty:
                st.error("No data returned. Check your tickers and date range.")
                st.stop()
            if isinstance(prices, pd.Series):
                prices = prices.to_frame(name=all_tickers[0])

            if benchmark not in prices.columns:
                st.error(f"Benchmark '{benchmark}' not found. Check the ticker.")
                st.stop()

            bench_returns = prices[benchmark].pct_change().dropna()

            port_cols = [t for t in tickers if t in prices.columns]
            if not port_cols:
                st.error("None of the portfolio tickers returned data.")
                st.stop()
            port_prices = prices[port_cols].dropna()
            adj_weights = np.array([weights[tickers.index(t)] for t in port_cols])
            adj_weights /= adj_weights.sum()

            port_returns = compute_portfolio_returns(port_prices, adj_weights).dropna()
            common_idx = port_returns.index.intersection(bench_returns.index)
            port_returns = port_returns.loc[common_idx]
            bench_returns = bench_returns.loc[common_idx]

            port_metrics = compute_metrics(port_returns, rf=rf_rate)
            bench_metrics = compute_metrics(bench_returns, rf=rf_rate)
            port_cum = (1 + port_returns).cumprod()
            bench_cum = (1 + bench_returns).cumprod()
            port_dd = compute_drawdown_series(port_returns)
            bench_dd = compute_drawdown_series(bench_returns)
            roll_w = 126
            port_roll_sharpe = (port_returns.rolling(roll_w).mean() /
                                port_returns.rolling(roll_w).std()) * np.sqrt(252)
            bench_roll_sharpe = (bench_returns.rolling(roll_w).mean() /
                                 bench_returns.rolling(roll_w).std()) * np.sqrt(252)

        except Exception as e:
            st.error(f"Data error: {e}")
            st.stop()

    # ─── Header badge ────────────────────────────────────────────────────────────
    port_label = " / ".join(f"{t} ({w*100:.0f}%)" for t, w in zip(tickers, weights))
    date_range = f"{common_idx[0].strftime('%b %d, %Y')} – {common_idx[-1].strftime('%b %d, %Y')}"
    st.markdown(f"""
    <div style="display:flex;gap:12px;align-items:center;margin-bottom:24px;flex-wrap:wrap;">
        <div style="font-family:'DM Mono',monospace;font-size:11px;color:#c8f77c;
            background:#1e2a14;padding:6px 14px;border-radius:20px;border:1px solid #2a3d1a;">
            ◈ {port_label}</div>
        <div style="font-family:'DM Mono',monospace;font-size:11px;color:#5b8dee;
            background:#141a2a;padding:6px 14px;border-radius:20px;border:1px solid #1a2340;">
            ◇ {benchmark}</div>
        <div style="font-family:'DM Mono',monospace;font-size:11px;color:#5a6070;padding:6px 14px;">
            {date_range} · {len(common_idx)} days</div>
    </div>""", unsafe_allow_html=True)

    # ─── KPI row ─────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Key Performance Overview</div>', unsafe_allow_html=True)
    kpis = [
        ("Cumulative Return", True), ("CAGR", True), ("Sharpe Ratio", False),
        ("Max Drawdown", True), ("Volatility (Ann.)", True), ("Sortino Ratio", False),
        ("Calmar Ratio", False), ("Win Rate", True),
    ]
    cols = st.columns(len(kpis))
    for col, (key, is_pct) in zip(cols, kpis):
        pv = port_metrics.get(key, np.nan)
        bv = bench_metrics.get(key, np.nan)
        css = "positive" if isinstance(pv, float) and not np.isnan(pv) and pv > 0 else \
              ("negative" if isinstance(pv, float) and not np.isnan(pv) and pv < 0 else "")
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{key}</div>
            <div class="metric-value {css}">{fmt_val(pv, is_pct)}</div>
            <div class="metric-delta">vs {fmt_val(bv, is_pct)} ({benchmark})</div>
        </div>""", unsafe_allow_html=True)

    # ─── Charts ──────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Performance</div>', unsafe_allow_html=True)
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈  Cumulative Returns", "📉  Drawdown",
        "🔄  Rolling Sharpe", "🎯  Annual Scatter", "📊  Monthly Heatmap"
    ])

    with tab1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=port_cum.index, y=port_cum.values * 100,
            name="Portfolio", line=dict(color=THEME["portfolio"], width=2),
            fill="tozeroy", fillcolor="rgba(200,247,124,0.05)"))
        fig.add_trace(go.Scatter(x=bench_cum.index, y=bench_cum.values * 100,
            name=benchmark, line=dict(color=THEME["benchmark"], width=2, dash="dot")))
        apply_theme(fig, "Cumulative Growth")
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.5, 0.5], vertical_spacing=0.05)
        fig.add_trace(go.Scatter(x=port_dd.index, y=port_dd.values * 100,
            name="Portfolio DD", line=dict(color=THEME["portfolio"], width=1.5),
            fill="tozeroy", fillcolor="rgba(200,247,124,0.08)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=bench_dd.index, y=bench_dd.values * 100,
            name=f"{benchmark} DD", line=dict(color=THEME["benchmark"], width=1.5, dash="dot"),
            fill="tozeroy", fillcolor="rgba(91,141,238,0.05)"), row=2, col=1)
        apply_theme(fig, "Drawdown Analysis")
        fig.update_layout(plot_bgcolor=THEME["bg"], paper_bgcolor=THEME["paper"])
        for r in [1, 2]:
            fig.update_xaxes(gridcolor=THEME["grid"], row=r, col=1)
            fig.update_yaxes(gridcolor=THEME["grid"], ticksuffix="%", row=r, col=1)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=port_roll_sharpe.index, y=port_roll_sharpe.values,
            name="Portfolio", line=dict(color=THEME["portfolio"], width=2)))
        fig.add_trace(go.Scatter(x=bench_roll_sharpe.index, y=bench_roll_sharpe.values,
            name=benchmark, line=dict(color=THEME["benchmark"], width=2, dash="dot")))
        fig.add_hline(y=0, line_color=THEME["muted"], line_width=1)
        fig.add_hline(y=1, line_color=THEME["positive"], line_width=1, line_dash="dash",
                      annotation_text="Sharpe=1", annotation_position="right")
        apply_theme(fig, "Rolling 6-Month Sharpe Ratio")
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        yp = (1 + port_returns).groupby(port_returns.index.year).prod() - 1
        yb = (1 + bench_returns).groupby(bench_returns.index.year).prod() - 1
        cy = yp.index.intersection(yb.index)
        colors = [THEME["positive"] if p > b else THEME["negative"]
                  for p, b in zip(yp.loc[cy], yb.loc[cy])]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=yb.loc[cy].values * 100, y=yp.loc[cy].values * 100,
            mode="markers+text", text=[str(y) for y in cy],
            textposition="top center", textfont=dict(size=9, color=THEME["muted"]),
            marker=dict(size=10, color=colors, line=dict(width=1, color=THEME["grid"])),
            hovertemplate="Year: %{text}<br>Benchmark: %{x:.1f}%<br>Portfolio: %{y:.1f}%<extra></extra>"))
        lims = [min(yb.min(), yp.min()) * 100 - 5, max(yb.max(), yp.max()) * 100 + 5]
        fig.add_trace(go.Scatter(x=lims, y=lims, mode="lines",
            line=dict(color=THEME["muted"], dash="dash", width=1), showlegend=False))
        apply_theme(fig, "Annual Portfolio vs Benchmark")
        fig.update_xaxes(title_text=f"{benchmark} (%)", ticksuffix="%")
        fig.update_yaxes(title_text="Portfolio (%)", ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)

    with tab5:
        monthly = port_returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
        mdf = pd.DataFrame({"Return": monthly})
        mdf["Year"] = mdf.index.year
        mdf["Month"] = mdf.index.month
        pivot = mdf.pivot(index="Year", columns="Month", values="Return")
        pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                         "Jul","Aug","Sep","Oct","Nov","Dec"]
        z = pivot.values * 100
        txt = [[f"{v:.1f}%" if not np.isnan(v) else "" for v in row] for row in z]
        fig = go.Figure(go.Heatmap(
            z=z, x=pivot.columns.tolist(), y=[str(y) for y in pivot.index],
            text=txt, texttemplate="%{text}", textfont=dict(size=10, family="DM Mono"),
            colorscale=[[0,"#ff4444"],[0.5,"#1e2230"],[1,"#c8f77c"]],
            zmid=0, showscale=True, hoverongaps=False))
        apply_theme(fig, "Monthly Returns Heatmap")
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    # ─── Allocation ──────────────────────────────────────────────────────────────
    if len(port_cols) > 1:
        st.markdown('<div class="section-header">Portfolio Allocation</div>', unsafe_allow_html=True)
        pa, pb = st.columns(2)
        pal = ["#c8f77c","#5b8dee","#ff9f5b","#ff6b9d","#a78bfa","#34d399"]
        with pa:
            fig = go.Figure(go.Pie(
                labels=port_cols, values=[adj_weights[i]*100 for i in range(len(port_cols))],
                hole=0.55, marker=dict(colors=pal, line=dict(color=THEME["bg"], width=2)),
                textinfo="label+percent", textfont=dict(family="DM Mono", size=11),
                hovertemplate="%{label}<br>%{value:.1f}%<extra></extra>"))
            apply_theme(fig, "Asset Allocation")
            fig.update_layout(showlegend=False, margin=dict(l=20,r=20,t=50,b=20))
            st.plotly_chart(fig, use_container_width=True)
        with pb:
            fig = go.Figure()
            for i, t in enumerate(port_cols):
                r = port_prices[t].pct_change().dropna()
                cum = (1 + r).cumprod() * 100
                fig.add_trace(go.Scatter(x=cum.index, y=cum.values,
                    name=t, line=dict(color=pal[i % len(pal)], width=1.5)))
            apply_theme(fig, "Individual Asset Performance")
            fig.update_yaxes(ticksuffix="%")
            st.plotly_chart(fig, use_container_width=True)

    # ─── Comprehensive Metrics ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">Comprehensive Metrics</div>', unsafe_allow_html=True)

    SECTIONS = [
        ("Returns", [
            ("Cumulative Return", True), ("CAGR", True), ("MTD", True),
            ("3M", True), ("6M", True), ("YTD", True), ("1Y", True),
            ("Best Day", True), ("Worst Day", True),
        ]),
        ("Risk", [
            ("Volatility (Ann.)", True), ("Max Drawdown", True),
            ("VaR (95%)", True), ("CVaR (95%)", True),
            ("Skewness", False), ("Kurtosis", False), ("Ulcer Index", False),
        ]),
        ("Risk-Adjusted", [
            ("Sharpe Ratio", False), ("Sortino Ratio", False),
            ("Calmar Ratio", False), ("Omega Ratio", False), ("Profit Factor", False),
        ]),
        ("Trade Stats", [
            ("Win Rate", True), ("Avg. Win", True), ("Avg. Loss", True),
        ]),
    ]

    mc1, mc2 = st.columns(2)
    for idx, (section, metrics) in enumerate(SECTIONS):
        col = mc1 if idx % 2 == 0 else mc2
        with col:
            # Build the full HTML for this section as one string — no += loop
            rows_html = "".join(
                "<tr style='border-bottom:1px solid #1a1e26;'>"
                f"<td style='font-family:DM Mono,monospace;font-size:11px;color:#5a6070;"
                f"padding:6px 4px 6px 0;white-space:nowrap;'>{key}</td>"
                f"<td style='font-family:DM Mono,monospace;font-size:11px;"
                f"color:{val_color(port_metrics.get(key, float('nan')))};"
                f"text-align:right;padding:6px 12px;'>"
                f"{fmt_val(port_metrics.get(key, float('nan')), is_pct)}</td>"
                f"<td style='font-family:DM Mono,monospace;font-size:11px;color:#9aaac8;"
                f"text-align:right;padding:6px 0;'>"
                f"{fmt_val(bench_metrics.get(key, float('nan')), is_pct)}</td>"
                "</tr>"
                for key, is_pct in metrics
            )
            table_html = (
                f"<div style='margin-bottom:28px;'>"
                f"<div style='font-family:Syne,sans-serif;font-size:11px;font-weight:700;"
                f"letter-spacing:0.15em;text-transform:uppercase;color:#5a6070;"
                f"border-bottom:1px solid #1e2230;padding-bottom:6px;margin-bottom:8px;'>"
                f"{section}</div>"
                f"<table style='width:100%;border-collapse:collapse;'>"
                f"<thead><tr>"
                f"<th style='font-family:DM Mono,monospace;font-size:9px;color:#3a4050;"
                f"text-align:left;padding:4px 0;letter-spacing:0.1em;text-transform:uppercase;"
                f"border-bottom:1px solid #1e2230;'>Metric</th>"
                f"<th style='font-family:DM Mono,monospace;font-size:9px;color:#c8f77c;"
                f"text-align:right;padding:4px 12px;border-bottom:1px solid #1e2230;'>Portfolio</th>"
                f"<th style='font-family:DM Mono,monospace;font-size:9px;color:#5b8dee;"
                f"text-align:right;padding:4px 0;border-bottom:1px solid #1e2230;'>{benchmark}</th>"
                f"</tr></thead><tbody>{rows_html}</tbody></table></div>"
            )
            st.markdown(table_html, unsafe_allow_html=True)

    # ─── Correlation ─────────────────────────────────────────────────────────────
    if len(port_cols) > 1:
        st.markdown('<div class="section-header">Asset Correlation Matrix</div>', unsafe_allow_html=True)
        corr_df = port_prices.pct_change().dropna().corr()
        fig = px.imshow(corr_df,
            color_continuous_scale=[[0,"#ff6b6b"],[0.5,"#1e2230"],[1,"#c8f77c"]],
            zmin=-1, zmax=1, text_auto=".2f")
        apply_theme(fig, "")
        fig.update_traces(textfont=dict(family="DM Mono", size=12))
        fig.update_layout(
            coloraxis_colorbar=dict(tickfont=dict(family="DM Mono", color=THEME["muted"])),
            margin=dict(l=40,r=40,t=20,b=20), height=350)
        st.plotly_chart(fig, use_container_width=True)

    # ─── Footer ──────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="border-top:1px solid #1e2230;margin-top:40px;padding-top:20px;
        font-family:'DM Mono',monospace;font-size:10px;color:#3a4050;text-align:center;">
        ◈ PortfolioLens · Data via Yahoo Finance · For informational purposes only · Not financial advice
    </div>""", unsafe_allow_html=True)