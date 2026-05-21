"""
Thales Group — Predictive Maintenance Dashboard
6G Smart Manufacturing | Isolation Forest AI
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import run_pipeline

# ── Page setup ────────────────────────────────────────────────
st.set_page_config(
    page_title="Thales — Predictive Maintenance",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Styling ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Rajdhani:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
}
[data-testid="stAppViewContainer"] {
    background: #04080f;
}
[data-testid="stSidebar"] {
    background: #070d1a;
    border-right: 1px solid #0f2a4a;
}
h1, h2, h3, .orbitron {
    font-family: 'Orbitron', monospace !important;
}

/* KPI Cards */
.kpi-card {
    background: linear-gradient(145deg, #0a1628 0%, #071020 100%);
    border: 1px solid #0f2a4a;
    border-radius: 14px;
    padding: 20px 16px;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s;
}
.kpi-card:hover { transform: translateY(-2px); }
.kpi-card::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #1e4a8a, transparent);
}
.kpi-card.red::after   { background: linear-gradient(90deg, transparent, #ef4444, transparent); }
.kpi-card.amber::after { background: linear-gradient(90deg, transparent, #f59e0b, transparent); }
.kpi-card.green::after { background: linear-gradient(90deg, transparent, #22c55e, transparent); }
.kpi-card.blue::after  { background: linear-gradient(90deg, transparent, #3b82f6, transparent); }

.kpi-value {
    font-family: 'Orbitron', monospace;
    font-size: 1.9rem;
    font-weight: 700;
    line-height: 1;
    margin-bottom: 6px;
}
.kpi-label {
    font-size: 0.68rem;
    color: #3d5a80;
    letter-spacing: 2.5px;
    text-transform: uppercase;
}

/* Section headers */
.sec-header {
    font-family: 'Orbitron', monospace;
    font-size: 0.65rem;
    color: #1e6ebf;
    letter-spacing: 3px;
    text-transform: uppercase;
    border-bottom: 1px solid #0f2a4a;
    padding-bottom: 7px;
    margin-bottom: 14px;
}

/* Alert boxes */
.alert-high   { background:#1a0505; border:1px solid #ef4444; border-radius:10px; padding:14px; }
.alert-medium { background:#1a0e00; border:1px solid #f59e0b; border-radius:10px; padding:14px; }
.alert-info   { background:#031228; border:1px solid #3b82f6; border-radius:10px; padding:14px; }

/* Tab styling */
div[data-testid="stTabs"] button {
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 600;
    letter-spacing: 1.5px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────
RISK_COLOR = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#22c55e"}
BG    = "#04080f"
CARD  = "#070d1a"
GRID  = "#080e1c"
FONT  = "#c8d6e8"
LINE  = "#0f2a4a"

# ── Find CSV path ─────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
CSV_PATH  = os.path.join(BASE_DIR, "Thales_Group_Manufacturing.csv")

# ── Load & cache data ─────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_data(path):
    return run_pipeline(path)

with st.spinner("⚡  AI pipeline running — training Isolation Forest on 100,000 records…"):
    df, kpi, _model, _scaler = get_data(CSV_PATH)

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:10px 0 20px'>
      <div style='font-family:Orbitron,monospace;font-size:1.1rem;color:#3b82f6;letter-spacing:2px'>
        THALES GROUP
      </div>
      <div style='font-size:0.7rem;color:#3d5a80;letter-spacing:2px;margin-top:4px'>
        PREDICTIVE MAINTENANCE
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 🎛️ Filters")
    st.markdown("---")

    all_machines = sorted(df["Machine_ID"].unique())
    sel_machines = st.multiselect(
        "🔩 Machines",
        options=all_machines,
        default=all_machines[:20],
        format_func=lambda x: f"M-{x:02d}"
    )
    if not sel_machines:
        sel_machines = all_machines[:20]

    risk_thresh = st.slider(
        "⚠️ High-Risk Threshold", 0.50, 0.95, 0.70, 0.01,
        help="Records above this score = High Risk"
    )

    op_modes = st.multiselect(
        "⚙️ Operation Mode",
        options=df["Operation_Mode"].unique().tolist(),
        default=df["Operation_Mode"].unique().tolist()
    )

    dmin = df["DateTime"].min().date()
    dmax = df["DateTime"].max().date()
    date_rng = st.date_input(
        "📅 Date Range", value=[dmin, dmax],
        min_value=dmin, max_value=dmax
    )

    st.markdown("---")
    st.markdown("**📊 Dataset**")
    st.caption(f"Records : **{len(df):,}**")
    st.caption(f"Machines : **{df['Machine_ID'].nunique()}**")
    st.caption(f"Period : Jan – Mar 2025")
    st.caption(f"Model : Isolation Forest")
    st.caption(f"Features : 11 engineered")

# ─────────────────────────────────────────────────────────────
# APPLY FILTERS
# ─────────────────────────────────────────────────────────────
fdf = df[
    df["Machine_ID"].isin(sel_machines) &
    df["Operation_Mode"].isin(op_modes)
].copy()

if len(date_rng) == 2:
    fdf = fdf[
        (fdf["DateTime"].dt.date >= date_rng[0]) &
        (fdf["DateTime"].dt.date <= date_rng[1])
    ]

# Re-classify with custom threshold
fdf["maintenance_risk"] = pd.cut(
    fdf["anomaly_score"],
    bins=[0, risk_thresh * 0.57, risk_thresh, 1.01],
    labels=["Low", "Medium", "High"],
    right=True
)
fkpi = kpi[kpi["Machine_ID"].isin(sel_machines)]

# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding:22px 0 12px'>
  <div style='font-family:Orbitron,monospace; font-size:1.75rem;
              color:#3b82f6; letter-spacing:3px; font-weight:700'>
    🏭  THALES GROUP — PREDICTIVE MAINTENANCE
  </div>
  <div style='font-size:0.72rem; color:#1e3a5a; letter-spacing:4px; margin-top:6px'>
    6G-INTEGRATED SMART MANUFACTURING  ·  ISOLATION FOREST AI ENGINE  ·  100,000 SENSOR RECORDS
  </div>
</div>
<hr style='border:none; border-top:1px solid #0f2a4a; margin:0 0 20px'>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊  OVERVIEW",
    "🔬  MACHINE ANALYSIS",
    "🚨  MAINTENANCE ALERTS",
    "📈  HISTORICAL TRENDS"
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════
with tab1:

    rc = fdf["maintenance_risk"].value_counts()
    h_rec = int(rc.get("High",   0))
    m_rec = int(rc.get("Medium", 0))
    l_rec = int(rc.get("Low",    0))
    avg_s = float(fdf["anomaly_score"].mean()) if len(fdf) else 0
    h_mac = int((fkpi["risk"] == "High").sum())

    # ── 6 KPI cards ──────────────────────────────────────────
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    def kpi_card(col, val, label, color, style="blue"):
        col.markdown(
            f'<div class="kpi-card {style}">'
            f'<div class="kpi-value" style="color:{color}">{val}</div>'
            f'<div class="kpi-label">{label}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    kpi_card(c1, len(sel_machines),    "MACHINES",       "#3b82f6", "blue")
    kpi_card(c2, f"{len(fdf):,}",      "RECORDS",        "#818cf8", "blue")
    kpi_card(c3, f"{h_rec:,}",         "HIGH RISK",      "#ef4444", "red")
    kpi_card(c4, f"{m_rec:,}",         "MEDIUM RISK",    "#f59e0b", "amber")
    kpi_card(c5, h_mac,                "URGENT MACHINES","#ef4444", "red")
    kpi_card(c6, f"{avg_s:.4f}",       "AVG SCORE",      "#22c55e", "green")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row: Donut + Top-10 bar ───────────────────────────────
    col_l, col_r = st.columns([1, 1.5])

    with col_l:
        st.markdown('<div class="sec-header">⚡ Risk Distribution</div>', unsafe_allow_html=True)
        pie_df = pd.DataFrame({
            "Risk":  ["Low", "Medium", "High"],
            "Count": [l_rec, m_rec, h_rec]
        })
        fig = px.pie(pie_df, names="Risk", values="Count", hole=0.58,
                     color="Risk", color_discrete_map=RISK_COLOR)
        fig.update_traces(textposition="outside", textinfo="percent+label+value",
                          textfont_size=11)
        fig.update_layout(
            paper_bgcolor=BG, font_color=FONT, showlegend=False,
            height=310, margin=dict(t=10,b=30,l=10,r=10)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown('<div class="sec-header">🏆 Top 10 Highest-Risk Machines</div>', unsafe_allow_html=True)
        top10 = fkpi.nlargest(10, "avg_score").copy()
        top10["Machine"] = top10["Machine_ID"].apply(lambda x: f"M-{x:02d}")
        fig = px.bar(
            top10, x="avg_score", y="Machine",
            orientation="h",
            color="risk", color_discrete_map=RISK_COLOR,
            text="avg_score",
            labels={"avg_score": "Avg Anomaly Score", "Machine": ""}
        )
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(
            paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
            height=310, showlegend=False,
            yaxis=dict(autorange="reversed", gridcolor=LINE),
            xaxis=dict(gridcolor=LINE),
            margin=dict(t=10,b=10,l=10,r=70)
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Sensor Heatmap ────────────────────────────────────────
    st.markdown('<div class="sec-header">🌡️ Sensor Deviation Heatmap — Red = Abnormal Behaviour</div>', unsafe_allow_html=True)
    dev_cols = [c for c in df.columns if c.endswith("_dev")]
    heat_df  = fdf.groupby("Machine_ID")[dev_cols].mean()
    heat_df.columns = [
        c.replace("_dev","").replace("_"," ").title()
        for c in heat_df.columns
    ]
    fig = px.imshow(
        heat_df.T,
        color_continuous_scale="RdYlGn_r", aspect="auto",
        labels=dict(x="Machine ID", y="Sensor", color="Deviation (σ)")
    )
    fig.update_layout(
        paper_bgcolor=BG, font_color=FONT,
        height=370, margin=dict(t=10,b=10,l=10,r=10)
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Mode + Efficiency ─────────────────────────────────────
    ca, cb = st.columns(2)
    with ca:
        st.markdown('<div class="sec-header">⚙️ Anomaly Score by Operation Mode</div>', unsafe_allow_html=True)
        md = fdf.groupby("Operation_Mode")["anomaly_score"].mean().reset_index()
        fig = px.bar(md, x="Operation_Mode", y="anomaly_score",
                     color="anomaly_score", color_continuous_scale="Blues",
                     labels={"anomaly_score":"Avg Score","Operation_Mode":"Mode"})
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
                          height=260, margin=dict(t=10,b=10,l=10,r=10),
                          xaxis=dict(gridcolor=LINE), yaxis=dict(gridcolor=LINE))
        st.plotly_chart(fig, use_container_width=True)

    with cb:
        st.markdown('<div class="sec-header">🎯 Anomaly Score by Efficiency Status</div>', unsafe_allow_html=True)
        ed = fdf.groupby("Efficiency_Status")["anomaly_score"].mean().reset_index()
        fig = px.bar(ed, x="Efficiency_Status", y="anomaly_score",
                     color="Efficiency_Status",
                     color_discrete_map={"High":"#22c55e","Medium":"#f59e0b","Low":"#ef4444"},
                     labels={"anomaly_score":"Avg Score"})
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
                          height=260, showlegend=False,
                          margin=dict(t=10,b=10,l=10,r=10),
                          xaxis=dict(gridcolor=LINE), yaxis=dict(gridcolor=LINE))
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — MACHINE ANALYSIS
# ══════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 🔬 Individual Machine Deep-Dive")

    chosen = st.selectbox(
        "Select Machine to Analyse",
        options=sel_machines,
        format_func=lambda x: f"Machine  M-{x:02d}"
    )

    mdf  = fdf[fdf["Machine_ID"] == chosen].copy()
    rows = fkpi[fkpi["Machine_ID"] == chosen]

    if not rows.empty:
        mk = rows.iloc[0]
        c1,c2,c3,c4,c5 = st.columns(5)
        kpi_card(c1, f"{mk['avg_score']:.4f}",  "AVG SCORE",    "#3b82f6", "blue")
        kpi_card(c2, f"{mk['max_score']:.4f}",  "PEAK SCORE",   "#ef4444", "red")
        kpi_card(c3, f"{mk['pct_high']:.2f}%",  "% HIGH RISK",  "#f59e0b", "amber")
        kpi_card(c4, f"{mk['avg_err']:.2f}%",   "AVG ERROR",    "#a78bfa", "blue")
        kpi_card(c5, mk["risk"],                 "RISK LEVEL",   RISK_COLOR.get(mk["risk"],"white"))

    st.markdown("<br>", unsafe_allow_html=True)

    cl, cr = st.columns([1.5, 1])
    with cl:
        st.markdown(f'<div class="sec-header">📈 Anomaly Score Timeline — M-{chosen:02d}</div>', unsafe_allow_html=True)
        mh = mdf.set_index("DateTime").resample("1h")["anomaly_score"].mean().reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=mh["DateTime"], y=mh["anomaly_score"],
            mode="lines", name="Score",
            line=dict(color="#3b82f6", width=2),
            fill="tozeroy", fillcolor="rgba(59,130,246,0.06)"
        ))
        fig.add_hline(y=risk_thresh, line_dash="dash", line_color="#ef4444",
                      annotation_text="🔴 High Risk", annotation_font_color="#ef4444")
        fig.add_hline(y=risk_thresh * 0.57, line_dash="dot", line_color="#f59e0b",
                      annotation_text="🟠 Medium", annotation_font_color="#f59e0b")
        fig.update_layout(
            paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
            height=330, showlegend=False,
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor=LINE),
            margin=dict(t=20,b=10,l=10,r=10)
        )
        st.plotly_chart(fig, use_container_width=True)

    with cr:
        st.markdown('<div class="sec-header">🎯 Sensor Deviation Radar</div>', unsafe_allow_html=True)
        dev_map = {
            "Temperature_C_dev":              "Temp",
            "Vibration_Hz_dev":               "Vibration",
            "Power_Consumption_kW_dev":       "Power",
            "Network_Latency_ms_dev":         "Network",
            "Packet_Loss_%_dev":              "Packet Loss",
            "Quality_Control_Defect_Rate_%_dev": "Defect Rate",
            "Error_Rate_%_dev":               "Error Rate",
        }
        means  = mdf[[c for c in dev_map.keys() if c in mdf.columns]].mean()
        labels = list(dev_map.values()) + [list(dev_map.values())[0]]
        values = np.abs(means.values).tolist() + [np.abs(means.values[0])]
        fig = go.Figure(go.Scatterpolar(
            r=values, theta=labels, fill="toself",
            line_color="#3b82f6", fillcolor="rgba(59,130,246,0.12)"
        ))
        fig.update_layout(
            polar=dict(
                bgcolor=CARD,
                angularaxis=dict(color=FONT, gridcolor=LINE),
                radialaxis=dict(color="#3d5a80", gridcolor=LINE)
            ),
            paper_bgcolor=BG, font_color=FONT,
            height=330, margin=dict(t=20,b=20,l=20,r=20)
        )
        st.plotly_chart(fig, use_container_width=True)

    ca2, cb2 = st.columns(2)
    with ca2:
        st.markdown('<div class="sec-header">📊 Sensor Trend (Daily Average)</div>', unsafe_allow_html=True)
        sensor = st.selectbox("Choose Sensor", [
            "Temperature_C","Vibration_Hz","Power_Consumption_kW",
            "Error_Rate_%","Predictive_Maintenance_Score","Network_Latency_ms"
        ])
        ms = mdf.set_index("DateTime").resample("1D")[sensor].mean().reset_index()
        fig = px.line(ms, x="DateTime", y=sensor, color_discrete_sequence=["#f87166"])
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
                          height=260, xaxis=dict(showgrid=False),
                          yaxis=dict(gridcolor=LINE), margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)

    with cb2:
        st.markdown('<div class="sec-header">📊 Anomaly Score Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(mdf, x="anomaly_score", nbins=60,
                           color="maintenance_risk",
                           color_discrete_map=RISK_COLOR,
                           barmode="overlay", opacity=0.75)
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
                          height=260, showlegend=False,
                          margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 3 — MAINTENANCE ALERTS
# ══════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 🚨 Maintenance Alert Panel")

    rc2   = fdf["maintenance_risk"].value_counts()
    h_cnt = rc2.get("High", 0)
    m_cnt = rc2.get("Medium", 0)
    urg   = int((fkpi["risk"] == "High").sum())

    b1, b2, b3 = st.columns(3)
    b1.markdown(
        f'<div class="alert-high"><b style="color:#ef4444;font-size:1.4rem">{h_cnt:,}</b>'
        f'<br><span style="color:#fca5a5;font-size:0.8rem">🔴 HIGH RISK RECORDS</span></div>',
        unsafe_allow_html=True
    )
    b2.markdown(
        f'<div class="alert-medium"><b style="color:#f59e0b;font-size:1.4rem">{m_cnt:,}</b>'
        f'<br><span style="color:#fcd34d;font-size:0.8rem">🟠 MEDIUM RISK RECORDS</span></div>',
        unsafe_allow_html=True
    )
    b3.markdown(
        f'<div class="alert-info"><b style="color:#3b82f6;font-size:1.4rem">{urg}</b>'
        f'<br><span style="color:#93c5fd;font-size:0.8rem">⚠️ MACHINES NEED ATTENTION</span></div>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sec-header">🚨 Priority Maintenance Schedule</div>', unsafe_allow_html=True)

    adf = fkpi.copy()
    adf["Machine"] = adf["Machine_ID"].apply(lambda x: f"M-{x:02d}")
    adf = adf.sort_values("urgency", ascending=False)

    def risk_style(v):
        return f"color:{RISK_COLOR.get(v,'white')};font-weight:bold"

    disp = adf[["Machine","avg_score","max_score","pct_high",
                "avg_err","avg_temp","risk","urgency"]].rename(columns={
        "avg_score": "Avg Score", "max_score": "Peak Score",
        "pct_high":  "% High",   "avg_err":   "Error %",
        "avg_temp":  "Temp °C",  "risk":      "Risk Level",
        "urgency":   "Urgency"
    }).round(3)

    st.dataframe(
        disp.style
            .applymap(risk_style, subset=["Risk Level"])
            .background_gradient(subset=["Avg Score"], cmap="Reds")
            .background_gradient(subset=["Urgency"],   cmap="Oranges"),
        use_container_width=True, height=420
    )

    cl3, cr3 = st.columns(2)
    with cl3:
        st.markdown('<div class="sec-header">🎯 Inspection Priority Matrix</div>', unsafe_allow_html=True)
        fig = px.scatter(adf, x="avg_score", y="pct_high",
                         size="avg_err", color="risk",
                         color_discrete_map=RISK_COLOR, hover_name="Machine",
                         labels={"avg_score":"Avg Anomaly Score","pct_high":"% High Risk"})
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
                          height=340, margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)

    with cr3:
        st.markdown('<div class="sec-header">📋 Top 10 Inspection Order</div>', unsafe_allow_html=True)
        for rank, (_, row) in enumerate(adf.head(10).iterrows(), 1):
            color  = RISK_COLOR.get(row["risk"], "white")
            action = {
                "High":   "🔴 Inspect within 24 hours",
                "Medium": "🟠 Schedule this week",
                "Low":    "🟢 Monitor normally"
            }.get(row["risk"], "")
            st.markdown(
                f"**#{rank}** &nbsp; `{row['Machine']}` &nbsp;—&nbsp; "
                f"<span style='color:{color};font-weight:700'>{row['risk']} Risk</span> "
                f"&nbsp;|&nbsp; Score: `{row['avg_score']:.4f}` "
                f"&nbsp;|&nbsp; {action}",
                unsafe_allow_html=True
            )

# ══════════════════════════════════════════════════════════════
# TAB 4 — HISTORICAL TRENDS
# ══════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 📈 Historical Risk Escalation Analysis")

    # Multi-machine daily trend
    top5ids = fkpi.nlargest(5, "avg_score")["Machine_ID"].tolist()
    tdf = fdf[fdf["Machine_ID"].isin(top5ids)].copy()
    tdf["date"] = tdf["DateTime"].dt.date
    daily = tdf.groupby(["date","Machine_ID"])["anomaly_score"].mean().reset_index()
    daily["Machine"] = daily["Machine_ID"].apply(lambda x: f"M-{x:02d}")

    st.markdown('<div class="sec-header">📈 Daily Anomaly Score — Top 5 Machines</div>', unsafe_allow_html=True)
    fig = px.line(daily, x="date", y="anomaly_score", color="Machine",
                  labels={"anomaly_score":"Avg Anomaly Score","date":"Date"})
    fig.add_hline(y=risk_thresh, line_dash="dash", line_color="#ef4444",
                  annotation_text="High Risk Threshold")
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
                      height=360, xaxis=dict(showgrid=False),
                      yaxis=dict(gridcolor=LINE), margin=dict(t=10,b=10,l=10,r=10))
    st.plotly_chart(fig, use_container_width=True)

    ca4, cb4 = st.columns(2)
    with ca4:
        st.markdown('<div class="sec-header">📊 Risk Record Counts Over Time</div>', unsafe_allow_html=True)
        fdf2 = fdf.copy()
        fdf2["date"] = fdf2["DateTime"].dt.date
        rday = fdf2.groupby(["date","maintenance_risk"]).size().reset_index(name="count")
        fig  = px.area(rday, x="date", y="count", color="maintenance_risk",
                       color_discrete_map=RISK_COLOR,
                       labels={"count":"Records","date":"Date"})
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
                          height=300, xaxis=dict(showgrid=False),
                          yaxis=dict(gridcolor=LINE), margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)

    with cb4:
        st.markdown('<div class="sec-header">🚀 Risk Escalation Velocity</div>', unsafe_allow_html=True)
        def esc_slope(s):
            n    = max(int(len(s) * 0.3), 5)
            tail = s.iloc[-n:]
            x    = np.arange(len(tail))
            return np.polyfit(x, tail.values, 1)[0] if len(x) >= 2 else 0

        slopes = (fdf.groupby("Machine_ID")["anomaly_score"]
                  .apply(esc_slope)
                  .reset_index(name="slope")
                  .nlargest(12, "slope"))
        slopes["Machine"] = slopes["Machine_ID"].apply(lambda x: f"M-{x:02d}")
        fig = px.bar(slopes, x="slope", y="Machine", orientation="h",
                     color="slope", color_continuous_scale="RdYlGn_r",
                     labels={"slope":"Escalation Rate"})
        fig.add_vline(x=0, line_dash="dash", line_color="#3d5a80")
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
                          height=300, yaxis=dict(autorange="reversed"),
                          margin=dict(t=10,b=10,l=10,r=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="sec-header">🔗 Error Rate vs Anomaly Score Correlation</div>', unsafe_allow_html=True)
    samp = fdf.sample(min(6000, len(fdf)), random_state=42)
    fig  = px.scatter(samp, x="Error_Rate_%", y="anomaly_score",
                      color="maintenance_risk", color_discrete_map=RISK_COLOR,
                      opacity=0.35, trendline="ols",
                      labels={"Error_Rate_%":"Error Rate (%)","anomaly_score":"Anomaly Score"})
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=GRID, font_color=FONT,
                      height=360, margin=dict(t=10,b=10,l=10,r=10))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="sec-header">📋 Complete Machine KPI Table</div>', unsafe_allow_html=True)
    kd = fkpi.copy()
    kd["Machine"] = kd["Machine_ID"].apply(lambda x: f"M-{x:02d}")
    kd2 = kd[["Machine","avg_score","max_score","pct_high","pct_med",
               "avg_err","avg_temp","avg_vib","avg_maint","risk","urgency"]].rename(columns={
        "avg_score":"Avg Score","max_score":"Peak","pct_high":"% High","pct_med":"% Med",
        "avg_err":"Error%","avg_temp":"Temp°C","avg_vib":"Vib Hz",
        "avg_maint":"Maint Score","risk":"Risk Level","urgency":"Urgency"
    }).round(3)
    st.dataframe(
        kd2.style
           .applymap(risk_style, subset=["Risk Level"])
           .background_gradient(subset=["Avg Score"], cmap="Reds")
           .background_gradient(subset=["Urgency"],   cmap="Oranges"),
        use_container_width=True, height=420
    )

# ─────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<hr style='border:none;border-top:1px solid #0f2a4a;margin:30px 0 10px'>
<div style='text-align:center;font-size:0.7rem;color:#1e3a5a;letter-spacing:2px'>
  THALES GROUP · PREDICTIVE MAINTENANCE SYSTEM ·
  ISOLATION FOREST AI · 6G SMART MANUFACTURING
</div>
""", unsafe_allow_html=True)
