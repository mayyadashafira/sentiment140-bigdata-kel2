"""app.py - Dasbor pemantauan kinerja Spark dan analisis sentimen (Sentiment140).
Membaca hasil asli benchmark_job.py (results/*.jsonl). Jalankan: streamlit run app.py"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import model_service as ms
from model_service import fmt_id

st.set_page_config(page_title="Dasbor Pemantauan Kinerja & Sentimen - Sentiment140",
                   layout="wide", initial_sidebar_state="expanded")

# --------------------------------------------------------------------------
# Palet dan token desain
# --------------------------------------------------------------------------
FONT = "Inter"
FONT_STACK = f"'{FONT}', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

INK, MUTED, LINE, GRID = "#0F172A", "#64748B", "#E2E8F0", "#F1F5F9"
INDIGO, INDIGO_SOFT, INDIGO_PALE = "#4F46E5", "#C7D2FE", "#A5B4FC"
EMERALD, ROSE = "#10B981", "#F43F5E"
SLATE, SLATE_SOFT, CYAN = "#94A3B8", "#CBD5E1", "#06B6D4"

STAGE_COLORS = ["#C7D2FE", "#A5B4FC", "#818CF8", "#4F46E5", "#3730A3"]   # monokromatik indigo, 5 tahap
SENT_COLORS = {"Positif": EMERALD, "Negatif": ROSE}
NODE_COLORS = {"Driver": "#475569", "Worker 1": INDIGO, "Worker 2": CYAN, "Worker 3": "#8B5CF6", "Worker 4": "#F59E0B"}
PLOT_CFG = {"displayModeBar": False}

CSS_TOKENS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family={FONT}:wght@400;500;600;700&display=swap');
:root {{
    --font: {FONT_STACK};
    --ink: {INK}; --muted: {MUTED}; --line: {LINE}; --grid: {GRID};
    --bg: #F8FAFC; --surface: #FFFFFF; --accent: {INDIGO};
}}
</style>
"""

CSS = """
<style>
/* ---------- Pembersihan UI bawaan Streamlit ---------- */
#Decoration, #stDecoration, [data-testid="stDecoration"],
#MainMenu, [data-testid="stMainMenu"],
.stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stToolbarActions"],
footer { display: none !important; visibility: hidden !important; }
[data-testid="stHeader"] { background: transparent !important; height: 2.75rem; }

/* ---------- Tipografi (ikon Material tidak ikut diubah) ---------- */
html, body, .stApp, .stApp *:not([data-testid="stIconMaterial"]):not([class*="material-symbols"]):not(code):not(pre) {
    font-family: var(--font) !important; }
.stApp { background: var(--bg); color: var(--ink); -webkit-font-smoothing: antialiased; }
[data-testid="stIconMaterial"] { font-family: "Material Symbols Rounded" !important; }

/* ---------- Kanvas utama ---------- */
[data-testid="stMainBlockContainer"], .block-container {
    padding: 3.25rem 2.5rem 3rem 2.5rem !important; max-width: 1600px !important; margin: 0 auto; }

/* ---------- Judul halaman ---------- */
.page-head { margin: 0 0 1.5rem 0; }
.page-eyebrow { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--accent); margin: 0 0 0.5rem 0; }
.page-title { font-size: 2rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1.15; color: var(--ink); margin: 0; }
.page-sub { font-size: 0.875rem; line-height: 1.6; color: var(--muted); margin: 0.65rem 0 0 0; max-width: 62rem; }
.page-sub b { color: var(--ink); font-weight: 600; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: #FFFFFF !important; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] > div:first-child { background: #FFFFFF; }
[data-testid="stSidebarContent"] { padding-top: 0.5rem; }
.brand { display: flex; align-items: center; gap: 0.65rem; margin: 0.25rem 0 1.4rem 0; }
.brand-mark { width: 30px; height: 30px; border-radius: 8px; flex: none;
    background: linear-gradient(135deg, #6366F1 0%, #4338CA 100%);
    box-shadow: 0 1px 2px rgba(79, 70, 229, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.25); }
.brand-name { font-size: 0.92rem; font-weight: 650; letter-spacing: -0.01em; color: var(--ink); line-height: 1.2; }
.brand-sub { font-size: 0.72rem; color: var(--muted); line-height: 1.2; }
.sidebar-title { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase;
    color: #94A3B8; margin: 0 0 0.4rem 0; padding-top: 1rem; border-top: 1px solid var(--grid); }
[data-testid="stSidebar"] label p { font-size: 0.78rem; font-weight: 500; color: #334155; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.9rem; }

/* ---------- Input dan tombol ---------- */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"] {
    border-radius: 8px !important; border-color: var(--line) !important; background: #FFFFFF !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03); transition: border-color .15s, box-shadow .15s; }
[data-baseweb="select"] > div:hover, [data-baseweb="input"] > div:hover { border-color: #CBD5E1 !important; }
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"] > div:focus-within {
    border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.14) !important; }
.stButton > button { border-radius: 8px; font-weight: 550; font-size: 0.85rem; box-shadow: none; transition: all .15s; }
.stButton > button[kind="primary"] { background: var(--accent); border: 1px solid var(--accent); color: #FFFFFF;
    box-shadow: 0 1px 2px rgba(79, 70, 229, 0.3); }
.stButton > button[kind="primary"]:hover { background: #4338CA; border-color: #4338CA; color: #FFFFFF; }
.stButton > button[kind="secondary"] { background: #FFFFFF; border: 1px solid var(--line); color: var(--ink); }
.stButton > button[kind="secondary"]:hover { border-color: #CBD5E1; background: #F8FAFC; color: var(--ink); }

/* ---------- Pill tabs (segmented control) ---------- */
[role="tablist"] { background: #F1F5F9 !important; border-radius: 10px; padding: 4px !important; gap: 2px;
    width: fit-content; max-width: 100%; border: 1px solid #E8EDF3 !important; box-shadow: none !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], .react-aria-SelectionIndicator { display: none !important; }
[role="tab"] { height: 2.1rem; padding: 0 1rem !important; border-radius: 7px !important; background: transparent;
    border: none !important; transition: background .15s, box-shadow .15s; cursor: pointer; }
[role="tab"] p { font-size: 0.83rem; font-weight: 500; color: var(--muted); margin: 0; }
[role="tab"]:hover p { color: var(--ink); }
[role="tab"][aria-selected="true"] { background: #FFFFFF !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.10), 0 0 0 1px rgba(15, 23, 42, 0.04) !important; }
[role="tab"][aria-selected="true"] p { color: var(--ink); font-weight: 600; }
[role="tabpanel"] { padding-top: 1.25rem; }

/* ---------- Kartu KPI ---------- */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 1rem; }
.kpi-card { background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px; padding: 1rem 1.1rem 0.9rem 1.1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04); display: flex; flex-direction: column; min-width: 0;
    transition: border-color .15s, box-shadow .15s; }
.kpi-card:hover { border-color: #CBD5E1; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06); }
.kpi-label { font-size: 0.78rem; font-weight: 500; color: var(--muted); margin: 0; }
.kpi-value { display: flex; align-items: baseline; flex-wrap: wrap; column-gap: 0.4rem; margin-top: 0.4rem;
    font-size: 1.7rem; font-weight: 650; letter-spacing: -0.03em; color: var(--ink); line-height: 1.25;
    font-variant-numeric: tabular-nums; font-feature-settings: "tnum" 1, "cv11" 1; }
.kpi-unit { font-size: 0.78rem; font-weight: 500; letter-spacing: 0; color: var(--muted); white-space: nowrap; }
.kpi-foot { margin-top: auto; padding-top: 0.7rem; display: flex; align-items: center; gap: 0.5rem; min-height: 1.9rem;
    font-size: 0.76rem; color: var(--muted); font-variant-numeric: tabular-nums; }
.pill { display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.18rem 0.6rem; border-radius: 999px;
    font-size: 0.72rem; font-weight: 600; line-height: 1.35; white-space: nowrap; }
.pill::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; opacity: .75; }
.pill-good { background: #DCFCE7; color: #166534; }
.pill-neutral { background: #F1F5F9; color: #475569; }
.pill-warn { background: #FEF3C7; color: #92400E; }

/* ---------- Kartu grafik ---------- */
[class*="st-key-card-"] { background: #FFFFFF; border: 1px solid var(--line) !important; border-radius: 12px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important; padding: 1rem 1.1rem 0.5rem 1.1rem; }
.card-title { font-size: 0.875rem; font-weight: 600; letter-spacing: -0.005em; color: var(--ink); margin: 0 0 0.25rem 0; }

/* ---------- Komponen lain ---------- */
.footer-note { font-size: 0.75rem; color: var(--muted); margin-top: 0.75rem; border-top: 1px solid var(--line);
    padding-top: 0.85rem; line-height: 1.6; }
.pred-box { border: 1px solid var(--line); border-radius: 10px; padding: 0.75rem 1rem; background: #F8FAFC;
    font-variant-numeric: tabular-nums; }
.pred-box .lbl { font-size: 0.76rem; color: var(--muted); }
.pred-box .val { font-size: 1.4rem; font-weight: 650; letter-spacing: -0.02em; }
[data-testid="stCaptionContainer"] { color: var(--muted); }
[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
.note-box { border: 1px solid var(--line); border-left: 3px solid var(--accent); border-radius: 8px; background: #FFFFFF;
    padding: 0.7rem 1rem; font-size: 0.82rem; color: #334155; line-height: 1.55; margin-bottom: 0.9rem; }
.note-box.warn { border-left-color: #F59E0B; background: #FFFBEB; }
</style>
"""
st.markdown(CSS_TOKENS + CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Helper UI dan grafik
# --------------------------------------------------------------------------
def style(fig: go.Figure, height: int = 280, legend: bool = True, xtitle: str | None = None,
          ytitle: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=8, r=8, t=8, b=8),
        colorway=[INDIGO, INDIGO_PALE, SLATE, CYAN],
        font=dict(family=FONT_STACK, size=12, color=INK),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", separators=",.",
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                                       font=dict(size=11, color=MUTED), title=None),
        bargap=0.35, bargroupgap=0.08,
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(family=FONT_STACK, size=12, color="#FFFFFF")),
    )
    fig.update_xaxes(showgrid=False, linecolor=LINE, zeroline=False, ticks="",
                     tickfont=dict(size=11, color=MUTED), title_text=xtitle, title_font=dict(size=11, color=MUTED))
    fig.update_yaxes(gridcolor=GRID, gridwidth=1, showline=False, zeroline=False, ticks="",
                     tickfont=dict(size=11, color=MUTED), title_text=ytitle, title_font=dict(size=11, color=MUTED))
    if fig.layout.barmode != "stack":       # bar bertumpuk tidak dibulatkan agar sambungan antar segmen rapi
        try:
            fig.update_traces(marker_cornerradius=6, selector=dict(type="bar"))
        except (ValueError, AttributeError):    # plotly lama tanpa dukungan cornerradius
            pass
    return fig


def with_subtitles(fig: go.Figure) -> go.Figure:
    fig.update_layout(margin=dict(l=8, r=8, t=30, b=8))
    fig.update_annotations(font=dict(size=11, color=MUTED))
    return fig


def stretch(fn, *args, **kw):
    """Panggil widget dengan lebar penuh, kompatibel dengan versi Streamlit lama dan baru."""
    try:
        return fn(*args, width="stretch", **kw)
    except TypeError:
        return fn(*args, use_container_width=True, **kw)


def show(fig: go.Figure, key: str) -> None:
    try:
        st.plotly_chart(fig, width="stretch", config=PLOT_CFG, theme=None, key=key)
    except TypeError:   # Streamlit versi lama
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG, theme=None, key=key)


def card(key: str, title: str):
    box = st.container(border=True, key=f"card-{key}")
    box.markdown(f'<div class="card-title">{title}</div>', unsafe_allow_html=True)
    return box


def chart_card(key: str, title: str, fig: go.Figure) -> None:
    with card(key, title):
        show(fig, f"plot-{key}")


def kpi(label: str, value: str, unit: str = "", sub: str = "", badge: str = "", tone: str = "good") -> str:
    """Kartu KPI kustom (HTML/CSS). `badge` tampil sebagai pill; `sub` sebagai teks pendukung."""
    unit_html = f'<span class="kpi-unit">{unit}</span>' if unit else ""
    badge_html = f'<span class="pill pill-{tone}">{badge}</span>' if badge else ""
    sub_html = f"<span>{sub}</span>" if sub else ""
    return (f'<div class="kpi-card"><p class="kpi-label">{label}</p>'
            f'<div class="kpi-value"><span>{value}</span>{unit_html}</div>'
            f'<div class="kpi-foot">{badge_html}{sub_html}</div></div>')


def kpi_grid(*cards: str) -> None:
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def bar_colors(categories, selected) -> list[str]:
    return [INDIGO if str(c) == str(selected) else INDIGO_SOFT for c in categories]



# --------------------------------------------------------------------------
# Helper tambahan untuk data nyata (status kosong, subplot)
# --------------------------------------------------------------------------
def has(df, *cols) -> bool:
    return df is not None and len(df) > 0 and all(c in df and df[c].notna().any() for c in cols)


def empty_fig(msg: str, height: int = 280) -> go.Figure:
    f = go.Figure()
    f.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                     font=dict(size=12, color=MUTED), align="center")
    style(f, height, legend=False)
    f.update_xaxes(visible=False)
    f.update_yaxes(visible=False)
    return f


def note_in_subplot(f: go.Figure, col: int, msg: str) -> None:
    sfx = "" if col == 1 else str(col)
    f.add_annotation(text=msg, x=0.5, y=0.5, xref=f"x{sfx} domain", yref=f"y{sfx} domain", showarrow=False,
                     font=dict(size=11, color=MUTED))


def note(msg: str, warn: bool = False) -> None:
    st.markdown(f'<div class="note-box{" warn" if warn else ""}">{msg}</div>', unsafe_allow_html=True)


def num(row, col, digits=0, default="—") -> str:
    if row is None or col not in row or pd.isna(row[col]):
        return default
    return fmt_id(float(row[col]), digits)


# --------------------------------------------------------------------------
# Sidebar: sumber data dan filter
# --------------------------------------------------------------------------
def _refresh() -> None:
    st.cache_data.clear()
    st.cache_resource.clear()


with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark"></div><div>'
                '<div class="brand-name">Sentiment140</div><div class="brand-sub">Pemantauan kinerja Spark</div>'
                '</div></div>', unsafe_allow_html=True)
    filter_box = st.container()
    source_box = st.container()

# Sumber data diproses lebih dulu agar opsi filter berasal dari data yang ada
with source_box:
    st.markdown('<div class="sidebar-title">Sumber data</div>', unsafe_allow_html=True)
    ups = st.file_uploader("Unggah benchmark_runs.jsonl (opsional)", type=["jsonl", "json", "txt"],
                           accept_multiple_files=True,
                           help="Bila diisi, dasbor memakai berkas ini, bukan results/*.jsonl di repositori.")
    stretch(st.button, "Muat ulang data", type="primary", on_click=_refresh)

if ups:
    raw, bad_lines, src_names = ms.load_uploaded_runs(ups)
    src_kind = "unggahan"
else:
    raw, bad_lines, src_names = ms.load_local_runs()
    src_kind = "results/"
runs, runs_note = ms.prepare_runs(raw)
agg_all = ms.aggregate_runs(runs)
HAS_DATA = not agg_all.empty


def _sorted(col, key=None):
    return sorted(agg_all[col].unique(), key=key) if HAS_DATA else []


def _idx(options, preferred, fallback=-1) -> int:
    return options.index(preferred) if preferred in options else (fallback if options else 0)


with filter_box:
    st.markdown('<div class="sidebar-title">Filter</div>', unsafe_allow_html=True)
    scenario = st.selectbox("Skenario (S1–S5)", list(ms.SCENARIOS), index=0,
                            format_func=lambda k: f"{k} – {ms.SCENARIOS[k][0]}")
    envs = _sorted("env")
    env = st.selectbox("Lingkungan", envs, index=0) if len(envs) > 1 else (envs[0] if envs else "—")
    agg = agg_all[agg_all["env"] == env] if HAS_DATA else agg_all

    def _opts(col, key=None):
        return sorted(agg[col].unique(), key=key) if HAS_DATA and len(agg) else []

    w_opts = _opts("workers") or [1]
    p_opts = _opts("partitions") or [32]
    d_opts = _opts("data_label", key=lambda s: float(agg.loc[agg.data_label == s, "data_rank"].iloc[0])) or ["100%"]
    a_opts = [a for a in ms.ALGO_OPTIONS if a in _opts("algo")] or list(ms.ALGO_OPTIONS)
    f_opts = [f for f in ms.FEATURE_OPTIONS if f in _opts("feature")] or ["hashing"]
    s_opts = [s for s in ("off", "on") if s in _opts("security")] or ["off"]

    workers = st.selectbox("Jumlah worker", w_opts, index=len(w_opts) - 1)
    partitions = st.selectbox("Partisi", p_opts, index=_idx(p_opts, 32))
    data_label = st.selectbox("Ukuran data", d_opts, index=_idx(d_opts, "100%"))
    algo = st.selectbox("Algoritma", a_opts, index=_idx(a_opts, "lr", 0), format_func=ms.ALGO_OPTIONS.get)
    feature = st.selectbox("Fitur teks", f_opts, index=_idx(f_opts, "hashing", 0), format_func=ms.FEATURE_OPTIONS.get)
    security = st.selectbox("Mode keamanan", s_opts, index=_idx(s_opts, "off", 0), format_func=ms.SEC_LABEL.get)

sel = dict(env=env, workers=workers, partitions=partitions, data_label=data_label, algo=algo,
           feature=feature, security=security)
D = ms.build_dashboard_data(agg, sel)
cur = D["cur"]
algo_name = ms.ALGO_OPTIONS[algo]
nama, variabel, dim = ms.SCENARIOS[scenario]
dim_df = D["dims"][dim]
dim_sel = ms.sel_label(dim, sel)
x_title = ms.DIM_TITLE[dim]

# --------------------------------------------------------------------------
# Judul halaman
# --------------------------------------------------------------------------
rows_txt = fmt_id(cur["rows"]) if cur is not None and pd.notna(cur["rows"]) else "—"
cfg_txt = (f"{workers} worker, {partitions} partisi, data {data_label} ({rows_txt} baris), {algo_name} + "
           f"{ms.FEATURE_OPTIONS[feature]}, keamanan {'aktif' if security == 'on' else 'nonaktif'}")
st.markdown(
    '<div class="page-head"><p class="page-eyebrow">Sentiment140 · Apache Spark</p>'
    '<h1 class="page-title">Dasbor Pemantauan Kinerja &amp; Sentimen</h1>'
    f'<p class="page-sub">Skenario aktif: <b>{scenario} – {nama}</b>. Variabel utama: {variabel}. '
    f'Konfigurasi terpilih: {cfg_txt}.</p></div>', unsafe_allow_html=True)

if not HAS_DATA:
    note("<b>Belum ada hasil benchmark.</b> Jalankan <code>benchmark_job.py</code> untuk tiap konfigurasi (keluarannya "
         "<code>results/benchmark_runs.jsonl</code>), commit berkasnya ke folder <code>results/</code>, atau unggah lewat sidebar. "
         "Semua grafik akan terisi otomatis dari berkas itu; dasbor ini tidak menampilkan angka simulasi.", warn=True)
else:
    if cur is None:
        note("Kombinasi filter ini <b>belum pernah dijalankan</b>. Kartu ringkasan kosong; grafik tetap menampilkan "
             "konfigurasi lain yang tersedia dengan filter lain dipertahankan.", warn=True)
    if runs_note:
        note(runs_note, warn=True)

tab_ring, tab_kinerja, tab_sd, tab_sent, tab_aman = st.tabs(
    ["Ringkasan", "Kinerja Sistem", "Sumber Daya", "Hasil Sentimen", "Keamanan & Audit"])


# ---- builder grafik yang dipakai di lebih dari satu tab ---------------------
def fig_speedup() -> go.Figure:
    s = D["scaling"]
    if not has(s, "speedup"):
        return empty_fig("Perlu run dengan minimal dua jumlah worker\n(filter lain sama)", 260)
    f = go.Figure()
    f.add_scatter(x=s.workers, y=s.ideal, name="Ideal", mode="lines", line=dict(color=SLATE, dash="dash", width=1.8))
    f.add_scatter(x=s.workers, y=s.speedup, name="Aktual", mode="lines+markers", line=dict(color=INDIGO, width=2.6),
                  marker=dict(size=8, color=INDIGO, line=dict(color="#FFFFFF", width=2)),
                  hovertemplate="%{x} worker: %{y:.2f}x<extra></extra>")
    style(f, 260, xtitle="Jumlah worker", ytitle=f"Speedup (x, acuan {int(s.w0.iloc[0])} worker)")
    f.update_xaxes(tickmode="array", tickvals=list(s.workers))
    return f


def fig_stage_stack(df, xtitle: str, height: int = 260) -> go.Figure:
    if not has(df, "t_total"):
        return empty_fig("Belum ada run untuk variabel ini\n(filter lain sama)", height)
    f = go.Figure()
    for st_name, color in zip(ms.STAGES, STAGE_COLORS):
        f.add_bar(x=df["x"], y=df[st_name], name=st_name, marker_color=color,
                  marker_line=dict(color="#FFFFFF", width=1),
                  hovertemplate="%{x}, " + st_name + ": %{y:.1f} dtk<extra></extra>")
    f.update_layout(barmode="stack")
    style(f, height, xtitle=xtitle, ytitle="Waktu (detik)")
    f.update_layout(legend_traceorder="normal")
    return f


def fig_simple_bar(df, col: str, selected: str, ytitle: str, xtitle: str, height: int = 260, fmt: str = ".1f",
                   unit: str = "") -> go.Figure:
    if not has(df, col):
        return empty_fig("Belum ada data untuk variabel ini\n(filter lain sama)", height)
    f = go.Figure(go.Bar(x=df["x"], y=df[col], marker_color=bar_colors(df["x"], selected),
                         hovertemplate="%{x}: %{y:" + fmt + "}" + unit + "<extra></extra>"))
    return style(f, height, legend=False, xtitle=xtitle, ytitle=ytitle)


def fig_group(df, cols_names_colors, ytitle: str, xtitle: str, height: int = 320, fmt: str = ",.0f",
              unit: str = "") -> go.Figure:
    first = cols_names_colors[0][0]
    if not has(df, first):
        return empty_fig("Metrik ini belum tercatat pada run yang tersedia\n(filter lain sama)", height)
    f = go.Figure()
    for col, name, color in cols_names_colors:
        f.add_bar(x=df["x"], y=df[col], name=name, marker_color=color,
                  hovertemplate="%{x}: %{y:" + fmt + "}" + unit + "<extra>" + name + "</extra>")
    f.update_layout(barmode="group")
    return style(f, height, xtitle=xtitle, ytitle=ytitle)


# =========================== Tab 1: Ringkasan ==============================
with tab_ring:
    sc = D["scaling"]
    sp_cards = ((kpi(f"Speedup ({int(sc.workers.iloc[-1])} worker)", fmt_id(float(sc.speedup.iloc[-1]), 2), "x",
                     badge=f"Efisiensi {fmt_id(float(sc.efisiensi.iloc[-1]), 1)}%")) if has(sc, "speedup") else
                kpi("Speedup", "—", "", "Perlu run ≥2 jumlah worker"))
    best = D["best"]
    f1_sub = (f"AUC {num(cur, 'auc', 3)} · {algo_name}" if cur is not None and pd.notna(cur["f1"])
              else "Data replikasi: metrik kualitas tidak dipakai" if cur is not None else "")
    oh = D["overhead_pct"]
    kpi_grid(
        kpi("Tweet diproses", num(cur, "rows"), "baris", f"Data uji: {num(cur, 'n_test')} baris"),
        kpi("Waktu total (rerata run)", num(cur, "t_total", 1), "dtk",
            f"SD {num(cur, 't_total_std', 1)}, n = {num(cur, 'n_runs')} run"),
        kpi("Throughput terbaik", num(best, "throughput"), "baris/dtk",
            f"Pada {int(best['workers'])} worker, {int(best['partitions'])} partisi" if best is not None else ""),
        sp_cards,
        kpi("F1-score model", num(cur, "f1", 3), "", f1_sub),
        kpi("Overhead keamanan", f"{'+' if oh is not None and oh >= 0 else ''}{fmt_id(oh, 1)}" if oh is not None else "—", "%" if oh is not None else "",
            badge="vs mode dasar" if oh is not None else "", tone="neutral",
            sub="" if oh is not None else "Perlu run mode dasar dan aman"),
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        chart_card("r-speedup", "Speedup vs jumlah worker (ideal vs aktual)", fig_speedup())
    with c2:
        chart_card("r-stage", f"Waktu per tahap vs {variabel}", fig_stage_stack(dim_df, x_title))
    with c3:
        if cur is not None and cur["quality_valid"] and all(pd.notna(cur[k]) for k in ("tp", "tn", "fp", "fn")):
            sp_ = {"Positif": cur["tp"] + cur["fp"], "Negatif": cur["tn"] + cur["fn"]}
            f = go.Figure(go.Pie(labels=list(sp_), values=list(sp_.values()), hole=0.68, sort=False,
                                 marker=dict(colors=[SENT_COLORS[k] for k in sp_], line=dict(color="#FFFFFF", width=3)),
                                 textinfo="percent", textfont=dict(color="#FFFFFF", size=12),
                                 hovertemplate="%{label}: %{value:,.0f} tweet (%{percent})<extra></extra>"))
            style(f, 260)
            f.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5))
            f.add_annotation(text=f"<b>{fmt_id(sum(sp_.values()))}</b>", x=0.5, y=0.55, xref="paper", yref="paper",
                             showarrow=False, font=dict(size=24, color=INK))
            f.add_annotation(text="tweet uji", x=0.5, y=0.43, xref="paper", yref="paper",
                             showarrow=False, font=dict(size=12, color=MUTED))
        else:
            f = empty_fig("Tidak tersedia: data replikasi (5x, 10x)\natau konfigurasi belum dijalankan", 260)
        chart_card("r-donut", "Sentimen (prediksi pada data uji)", f)

    c4, c5 = st.columns(2)
    with c4:
        if has(dim_df, "cpu_avg"):
            f = make_subplots(rows=1, cols=2, subplot_titles=("CPU VM driver (%)", "Memori puncak (GB)"),
                              horizontal_spacing=0.14)
            f.add_bar(x=dim_df.x, y=dim_df.cpu_avg, name="CPU rerata", marker_color=INDIGO, row=1, col=1,
                      hovertemplate="%{x}: %{y:.0f}%<extra>rerata</extra>")
            f.add_bar(x=dim_df.x, y=dim_df.cpu_peak, name="CPU puncak", marker_color=INDIGO_PALE, row=1, col=1,
                      hovertemplate="%{x}: %{y:.0f}%<extra>puncak</extra>")
            f.add_bar(x=dim_df.x, y=dim_df.mem_peak_gb, name="Memori puncak", marker_color=SLATE, row=1, col=2,
                      hovertemplate="%{x}: %{y:.2f} GB<extra></extra>")
            style(f, 280)
            f.update_layout(barmode="group")
            f.update_yaxes(range=[0, 100], ticksuffix="%", row=1, col=1)
            with_subtitles(f)
        else:
            f = empty_fig("Belum ada data CPU/memori untuk variabel ini", 280)
        chart_card("r-res", f"CPU & memori puncak vs {variabel}", f)
    with c5:
        d, p = D["dims"]["data"], D["dims"]["partitions"]
        f = make_subplots(rows=1, cols=2, subplot_titles=("Ukuran data", "Jumlah partisi"), horizontal_spacing=0.12)
        if has(d, "t_total"):
            f.add_bar(x=d.x, y=d.t_total, marker_color=bar_colors(d.x, data_label), row=1, col=1,
                      hovertemplate="%{x}: %{y:.0f} dtk<extra></extra>")
        else:
            note_in_subplot(f, 1, "belum ada data")
        if has(p, "t_total"):
            f.add_bar(x=p.x, y=p.t_total, marker_color=bar_colors(p.x, partitions), row=1, col=2,
                      hovertemplate="%{x} partisi: %{y:.0f} dtk<extra></extra>")
        else:
            note_in_subplot(f, 2, "belum ada data")
        style(f, 280, legend=False)
        f.update_yaxes(title_text="Waktu (detik)", row=1, col=1)
        with_subtitles(f)
        chart_card("r-time", "Waktu eksekusi vs ukuran data / partisi", f)

    src = ", ".join(src_names) if src_names else "belum ada berkas"
    st.markdown(
        f'<div class="footer-note">Sumber data: {src} ({src_kind}); {fmt_id(len(runs))} run di luar warm-up, '
        f'{fmt_id(len(agg_all))} konfigurasi{f", {bad_lines} baris rusak diabaikan" if bad_lines else ""}. '
        f'Setiap angka adalah rerata antar-run per konfigurasi. Hanya agregat, tanpa kolom user. '
        f'Dimuat: {ms.now_wib()}.</div>', unsafe_allow_html=True)

# ========================== Tab 2: Kinerja Sistem ==========================
with tab_kinerja:
    a, b = st.columns(2)
    with a:
        chart_card("k-focus", f"Fokus {scenario}: waktu per tahap vs {variabel}", fig_stage_stack(dim_df, x_title, 320))
    with b:
        chart_card("k-focus-thr", f"Fokus {scenario}: throughput vs {variabel}",
                   fig_simple_bar(dim_df, "throughput", dim_sel, "Throughput (baris/detik)", x_title, 320, ",.0f", " baris/dtk"))
    a, b = st.columns(2)
    with a:
        s = D["scaling"]
        if has(s, "efisiensi"):
            f = go.Figure()
            f.add_scatter(x=s.workers, y=[100] * len(s), name="Ideal (100%)", mode="lines", line=dict(color=SLATE, dash="dash", width=1.8))
            f.add_scatter(x=s.workers, y=s.efisiensi, name="Strong scaling", mode="lines+markers", line=dict(color=INDIGO, width=2.6),
                          marker=dict(size=8, color=INDIGO, line=dict(color="#FFFFFF", width=2)),
                          hovertemplate="%{x} worker: %{y:.1f}%<extra></extra>")
            style(f, 320, xtitle="Jumlah worker", ytitle="Efisiensi (%)")
            f.update_xaxes(tickmode="array", tickvals=list(s.workers))
            f.update_yaxes(range=[0, max(110, float(s.efisiensi.max()) + 8)])
        else:
            f = empty_fig("Perlu run dengan minimal dua jumlah worker\n(filter lain sama)", 320)
        chart_card("k-eff", "Efisiensi strong scaling vs worker", f)
    with b:
        chart_card("k-part", "Waktu vs partisi",
                   fig_simple_bar(D["dims"]["partitions"], "t_total", str(partitions), "Waktu eksekusi (detik)",
                                  "Jumlah partisi", 320, ".1f", " dtk"))
    c, d_ = st.columns(2)
    with c:
        dd = D["dims"]["data"]
        f = make_subplots(rows=1, cols=2, subplot_titles=("Waktu (detik)", "Throughput (baris/detik)"), horizontal_spacing=0.14)
        if has(dd, "t_total"):
            f.add_bar(x=dd.x, y=dd.t_total, marker_color=bar_colors(dd.x, data_label), row=1, col=1,
                      hovertemplate="%{x}: %{y:.0f} dtk<extra></extra>")
            f.add_bar(x=dd.x, y=dd.throughput, marker_color=bar_colors(dd.x, data_label), row=1, col=2,
                      hovertemplate="%{x}: %{y:,.0f} baris/dtk<extra></extra>")
        else:
            note_in_subplot(f, 1, "belum ada data")
            note_in_subplot(f, 2, "belum ada data")
        style(f, 320, legend=False)
        with_subtitles(f)
        chart_card("k-data", "Waktu & throughput vs ukuran data", f)
    with d_:
        chart_card("k-stage", "Waktu per tahap vs beban kerja (algoritma dan fitur)",
                   fig_stage_stack(D["dims"]["beban"], "Beban kerja", 320))

    if HAS_DATA:
        with st.expander("Tabel hasil agregat semua konfigurasi"):
            tbl = agg.assign(Keamanan=agg.security.map({"off": "Nonaktif", "on": "Aktif"}),
                             Algoritma=agg.algo.map(ms.ALGO_SHORT), Fitur=agg.feature.map(ms.FEATURE_OPTIONS))
            tbl = tbl.sort_values(["data_rank", "workers", "partitions"])[
                ["env", "workers", "partitions", "data_label", "Algoritma", "Fitur", "Keamanan", "n_runs",
                 "t_total", "t_total_std", "throughput", "f1", "auc"]].rename(columns={
                "env": "Lingkungan", "workers": "Worker", "partitions": "Partisi", "data_label": "Data",
                "n_runs": "n run", "t_total": "Waktu total (dtk)", "t_total_std": "SD (dtk)",
                "throughput": "Throughput (baris/dtk)", "f1": "F1", "auc": "AUC"})
            stretch(st.dataframe, tbl.round(3), hide_index=True)
            st.download_button("Unduh agregat (CSV)", agg.to_csv(index=False).encode("utf-8"),
                               file_name="benchmark_agregat.csv", mime="text/csv")

# =========================== Tab 3: Sumber Daya ============================
with tab_sd:
    note("CPU diukur <code>psutil</code> pada VM yang menjalankan driver (seluruh VM), memori adalah RSS pohon proses "
         "driver + JVM, bukan per node. Shuffle dan durasi task diambil dari Spark REST API (agregat semua tahap pada satu "
         "run); P95 adalah rerata P95 per stage berbobot jumlah task. Semua nilai direratakan antar-run di luar warm-up.")
    a, b = st.columns(2)
    with a:
        chart_card("s-cpu", f"CPU VM driver vs {variabel}",
                   fig_group(dim_df, [("cpu_avg", "Rerata", INDIGO), ("cpu_peak", "Puncak", INDIGO_PALE)],
                             "CPU (%)", x_title, 320, ".0f", "%").update_yaxes(range=[0, 100], ticksuffix="%"))
    with b:
        chart_card("s-mem", f"Memori puncak vs {variabel}",
                   fig_simple_bar(dim_df, "mem_peak_gb", dim_sel, "Memori puncak (GB)", x_title, 320, ".2f", " GB"))
    c, d_ = st.columns(2)
    with c:
        chart_card("s-shuffle", f"Shuffle read/write vs {variabel}",
                   fig_group(dim_df, [("shuffle_read_mb", "Shuffle read", INDIGO), ("shuffle_write_mb", "Shuffle write", INDIGO_PALE)],
                             "Volume (MB)", x_title, 320, ",.0f", " MB"))
    with d_:
        chart_card("s-task", f"Durasi task (rerata, P95) vs {variabel}",
                   fig_group(dim_df, [("task_mean_ms", "Rerata", INDIGO), ("task_p95_ms", "P95", INDIGO_PALE)],
                             "Durasi task (ms)", x_title, 320, ",.0f", " ms"))

# =========================== Tab 4: Hasil Sentimen =========================
with tab_sent:
    if cur is not None and not cur["quality_valid"]:
        note("Run dengan data replikasi (5x, 10x) hanya dipakai untuk uji kinerja. Karena baris yang sama muncul di data latih "
             "dan uji (kebocoran), metrik kualitas tidak dihitung dan tidak ditampilkan di sini.", warn=True)
    a, b = st.columns(2)
    with a:
        mc = D["model_compare"]
        metrics = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("auc", "AUC")]
        if len(mc):
            f = go.Figure()
            colors = {"lr": INDIGO, "nb": INDIGO_PALE}
            for _, r in mc.iterrows():
                vals = [r[m] for m, _ in metrics]
                f.add_bar(x=[n for _, n in metrics], y=vals, name=ms.ALGO_OPTIONS[r["algo"]], marker_color=colors[r["algo"]],
                          text=[fmt_id(v, 3) for v in vals], textposition="outside", textfont=dict(size=11, color=MUTED),
                          hovertemplate="%{x}: %{y:.4f}<extra>" + ms.ALGO_OPTIONS[r["algo"]] + "</extra>")
            f.update_layout(barmode="group")
            lo = float(mc[[m for m, _ in metrics]].min().min())
            lo = max(0.0, math.floor((lo - 0.05) * 20) / 20)
            style(f, 320, ytitle=f"Skor (sumbu mulai {fmt_id(lo, 2)})")
            f.update_yaxes(range=[lo, min(1.0, float(mc[[m for m, _ in metrics]].max().max()) + 0.06)])
        else:
            f = empty_fig("Perlu run LR dan/atau NB dengan data 25–100%\n(bukan replikasi) pada filter lain yang sama", 320)
        chart_card("t-metrics", "Metrik model (LR vs NB, data uji)", f)
    with b:
        if cur is not None and cur["quality_valid"] and all(pd.notna(cur[k]) for k in ("tp", "tn", "fp", "fn")):
            cm = np.array([[cur["tn"], cur["fp"]], [cur["fn"], cur["tp"]]], dtype=float)
            zmax = cm.max()
            f = go.Figure(go.Heatmap(z=cm, x=["Prediksi negatif", "Prediksi positif"], y=["Aktual negatif", "Aktual positif"],
                                     colorscale=[[0, "#EEF2FF"], [1, INDIGO]], showscale=False, xgap=3, ygap=3,
                                     hovertemplate="%{y}, %{x}: %{z:,.0f}<extra></extra>"))
            for i in range(2):
                for j in range(2):
                    f.add_annotation(x=j, y=i, text=f"<b>{fmt_id(cm[i, j])}</b>", showarrow=False,
                                     font=dict(size=15, color="#FFFFFF" if cm[i, j] > zmax * 0.55 else INK))
            style(f, 320, legend=False)
            f.update_yaxes(autorange="reversed", showgrid=False)
            f.update_xaxes(showgrid=False, side="bottom")
        else:
            f = empty_fig("Matriks konfusi tidak tersedia\n(konfigurasi belum dijalankan atau data replikasi)", 320)
        chart_card("t-cm", f"Matriks konfusi ({algo_name}, rerata antar-run)", f)

    summ = ms.load_sentiment_summary()
    c, d_ = st.columns(2)
    with c:
        if summ and summ.get("top_words"):
            f = make_subplots(rows=1, cols=2, subplot_titles=("Kelas positif", "Kelas negatif"), horizontal_spacing=0.16)
            for col, kelas in enumerate(("Positif", "Negatif"), start=1):
                items = summ["top_words"].get(kelas, [])[:10][::-1]
                f.add_bar(y=[w for w, _ in items], x=[n for _, n in items], orientation="h", marker_color=SENT_COLORS[kelas],
                          row=1, col=col, hovertemplate="%{y}: %{x:,.0f}<extra></extra>")
            style(f, 320, legend=False)
            f.update_xaxes(title_text="Frekuensi", showgrid=True, gridcolor=GRID, row=1, col=1)
            f.update_xaxes(title_text="Frekuensi", showgrid=True, gridcolor=GRID, row=1, col=2)
            f.update_yaxes(showgrid=False)
            with_subtitles(f)
        else:
            f = empty_fig("Belum ada results/sentiment_summary.json\n(jalankan train_export_model.py)", 320)
        chart_card("t-words", "Kata teratas per kelas (seluruh data)", f)
    with d_:
        if summ and summ.get("trend"):
            tr = pd.DataFrame(summ["trend"])
            tr["tanggal"] = pd.to_datetime(tr["tanggal"])
            f = go.Figure()
            for kelas in ("Positif", "Negatif"):
                f.add_scatter(x=tr["tanggal"], y=tr[kelas], name=kelas, mode="lines",
                              line=dict(color=SENT_COLORS[kelas], width=2.2),
                              hovertemplate="%{x|%d %b}: %{y:,.0f} tweet<extra>" + kelas + "</extra>")
            style(f, 320, ytitle="Tweet per hari")
        else:
            f = empty_fig("Belum ada results/sentiment_summary.json\n(jalankan train_export_model.py)", 320)
        chart_card("t-trend", "Tren sentimen per hari (label asli dataset)", f)

    with card("t-predict", "Uji prediksi model langsung"):
        i1, i2 = st.columns([4, 1], vertical_alignment="bottom")
        text = i1.text_input("Teks tweet (bahasa Inggris)", value="", placeholder="Contoh: I love this new phone, the battery is great",
                             key="predict_text")
        go_pred = stretch(i2.button, "Prediksi", key="predict_btn")
        if go_pred:
            if not text.strip():
                st.caption("Masukkan teks terlebih dahulu.")
            else:
                res = ms.predict_sentiment(text, algo)
                if not res["available"]:
                    st.warning(res["reason"])
                elif res["label"] is None:
                    st.caption(res["reason"])
                else:
                    color = "#059669" if res["label"] == "Positif" else "#E11D48"
                    note_txt = "Mendekati batas keputusan, hasil kurang meyakinkan." if res["uncertain"] else ""
                    st.markdown(
                        f'<div class="pred-box"><span class="lbl">Prediksi ({res["model"]})</span><br>'
                        f'<span class="val" style="color:{color}">{res["label"]}</span>'
                        f'<span class="lbl" style="margin-left:1rem">P(positif) {fmt_id(res["p_pos"] * 100, 1)}%, '
                        f'keyakinan {fmt_id(res["confidence"] * 100, 1)}%, {res["tokens"]} token</span>'
                        f'{"<br><span class=lbl>" + note_txt + "</span>" if note_txt else ""}</div>', unsafe_allow_html=True)
                    m = res.get("meta")
                    if m:
                        st.caption(f"Skor uji model ini (scikit-learn, split 80:20): akurasi {fmt_id(m['accuracy'], 3)}, "
                                   f"F1 {fmt_id(m['f1'], 3)}. Model dilatih dengan praproses yang sama dengan benchmark_job.py.")
                    if res.get("version_warn"):
                        st.caption(res["version_warn"])

# ========================= Tab 5: Keamanan & Audit =========================
with tab_aman:
    a, b = st.columns(2)
    with a:
        ck = ms.security_checklist(cur, sel)
        warna = {"LULUS": "#059669", "GAGAL": "#E11D48", "BELUM DIUJI": MUTED, "NONAKTIF": MUTED}
        styled = ck.style.map(lambda v: f"color: {warna.get(v, INK)}; font-weight: 600", subset=["Status"]).hide(axis="index")
        with card("a-check", "Checklist keamanan (8 item)"):
            stretch(st.dataframe, styled, hide_index=True, height=316,
                    column_config={"No": st.column_config.NumberColumn("No", width=44),
                                   "Item": st.column_config.TextColumn("Item", width=280),
                                   "Status": st.column_config.TextColumn("Status", width=110),
                                   "Bukti": st.column_config.TextColumn("Bukti", width=260)})
            n = ck["Status"].value_counts()
            st.caption(f"{n.get('LULUS', 0)} lulus, {n.get('GAGAL', 0)} gagal, {n.get('BELUM DIUJI', 0)} belum diuji. "
                       "Item 4 dihitung otomatis dari parameter Spark pada hasil benchmark; item lain diisi di "
                       "results/security_checklist.csv.")
    with b:
        ov = D["dims"]["mode"]
        if len(ov) == 2 and set(ov.security) == {"off", "on"}:
            base_r, sec_r = ov[ov.security == "off"].iloc[0], ov[ov.security == "on"].iloc[0]
            f = go.Figure()
            f.add_bar(x=ms.STAGES, y=[base_r[s] for s in ms.STAGES], name="Dasar", marker_color=SLATE_SOFT,
                      hovertemplate="%{x}: %{y:.1f} dtk<extra>Dasar</extra>")
            f.add_bar(x=ms.STAGES, y=[sec_r[s] for s in ms.STAGES], name="Aman", marker_color=INDIGO,
                      hovertemplate="%{x}: %{y:.1f} dtk<extra>Aman</extra>")
            f.update_layout(barmode="group")
            style(f, 320, ytitle="Waktu (detik)")
            f.add_annotation(xref="paper", yref="paper", x=0.0, y=0.9, showarrow=False, xanchor="left", align="left",
                             text=f"Total: {fmt_id(base_r.t_total, 1)} dtk (dasar), {fmt_id(sec_r.t_total, 1)} dtk (aman), "
                                  f"{'+' if D['overhead_pct'] >= 0 else ''}{fmt_id(D['overhead_pct'], 1)}%",
                         font=dict(size=11, color=MUTED))
        else:
            f = empty_fig("Perlu run mode dasar dan aman\ndengan filter lain yang sama (S5)", 320)
        chart_card("a-ovh", "Overhead dasar vs aman", f)
    c, d_ = st.columns(2)
    with c:
        src_row = cur if cur is not None else (agg.iloc[0] if HAS_DATA and len(agg) else None)
        if src_row is not None:
            vals = [str(src_row.get(k)).lower() == "true" for k in ms.CONF_COLS]
            names = [ms.CONF_NAMES[k] for k in ms.CONF_COLS]
            f = go.Figure(go.Bar(y=names, x=[1] * len(names), orientation="h",
                                 marker_color=[INDIGO if v else SLATE_SOFT for v in vals],
                                 text=["Aktif" if v else "Nonaktif" for v in vals], textposition="inside",
                                 insidetextanchor="middle",
                                 textfont=dict(color=["#FFFFFF" if v else "#475569" for v in vals], size=12),
                                 hovertemplate="%{y}: %{text}<extra></extra>"))
            style(f, 320, legend=False)
            f.update_xaxes(visible=False, range=[0, 1])
            f.update_yaxes(autorange="reversed", showgrid=False)
            f.update_layout(bargap=0.3)
        else:
            f = empty_fig("Belum ada run yang mencatat konfigurasi Spark", 320)
        chart_card("a-conf", "Status konfigurasi Spark (tercatat pada run)", f)
    with d_:
        ac = ms.load_csv("audit_access.csv")
        if ac is not None and {"peran", "berhasil", "ditolak"} <= set(ac.columns):
            f = go.Figure()
            f.add_bar(x=ac.peran, y=ac.berhasil, name="Berhasil", marker_color=INDIGO, hovertemplate="%{x}: %{y:,.0f}<extra>Berhasil</extra>")
            f.add_bar(x=ac.peran, y=ac.ditolak, name="Ditolak", marker_color=ROSE, hovertemplate="%{x}: %{y:,.0f}<extra>Ditolak</extra>")
            f.update_layout(barmode="group")
            style(f, 320, ytitle="Jumlah akses (agregat)")
        else:
            f = empty_fig("Belum ada results/audit_access.csv\n(kolom: peran, berhasil, ditolak; dari Cloud Audit Logs)", 320)
        chart_card("a-access", "Akses rinci per peran (agregat)", f)
