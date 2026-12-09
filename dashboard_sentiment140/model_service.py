"""model_service.py - Lapisan data dan model untuk dasbor Sentiment140 (tanpa data simulasi).

Sumber data:
1. results/*.jsonl            keluaran benchmark_job.py (satu baris JSON = satu run). Bisa juga diunggah dari sidebar.
2. results/sentiment_summary.json   kata teratas + tren harian (dibuat train_export_model.py).
3. results/security_checklist.csv   hasil uji keamanan yang diisi tim (opsional).
4. results/audit_access.csv         agregat Cloud Audit Logs per peran (opsional).
5. models/lr.joblib, nb.joblib      model untuk uji prediksi langsung (dibuat train_export_model.py).

Semua angka di dasbor berasal dari berkas-berkas itu. Bila berkas belum ada, dasbor menampilkan
status kosong, bukan angka pengganti.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import text_pipeline as tp

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

# --------------------------------------------------------------------------
# Konstanta domain (Tabel 3.6 proposal; nama kolom mengikuti benchmark_job.py)
# --------------------------------------------------------------------------
STAGE_COLS = {"Baca": "t_read", "Praproses": "t_preprocess", "Fitur": "t_feature",
              "Latih": "t_train", "Evaluasi": "t_eval"}
STAGES = list(STAGE_COLS)
ALGO_OPTIONS = {"lr": "Logistic Regression", "nb": "Naive Bayes"}
ALGO_SHORT = {"lr": "LR", "nb": "NB"}
FEATURE_OPTIONS = {"hashing": "HashingTF", "countvec": "CountVectorizer"}
SEC_LABEL = {"off": "Nonaktif (baseline)", "on": "Aktif (enkripsi Spark)"}
SCENARIOS = {
    "S1": ("Strong scaling", "jumlah worker", "workers"),
    "S2": ("Pengaruh partisi", "jumlah partisi", "partitions"),
    "S3": ("Volume data", "ukuran data", "data"),
    "S4": ("Beban kerja NLP", "algoritma dan fitur", "beban"),
    "S5": ("Overhead keamanan", "mode keamanan", "mode"),
}
KEYS = ["env", "workers", "partitions", "data_label", "algo", "feature", "security"]
DIM_KEYS = {"workers": ["workers"], "partitions": ["partitions"], "data": ["data_label"],
            "beban": ["algo", "feature"], "mode": ["security"]}
DIM_TITLE = {"workers": "Jumlah worker", "partitions": "Jumlah partisi", "data": "Ukuran data",
             "beban": "Beban kerja", "mode": "Mode keamanan"}
CONF_COLS = ["conf_spark_authenticate", "conf_spark_network_crypto_enabled", "conf_spark_io_encryption_enabled"]
CONF_NAMES = {"conf_spark_authenticate": "spark.authenticate",
              "conf_spark_network_crypto_enabled": "spark.network.crypto.enabled",
              "conf_spark_io_encryption_enabled": "spark.io.encryption.enabled"}
NUM_COLS = ["rows", "n_train", "n_test", "throughput", "accuracy", "precision", "recall", "f1", "auc",
            "tp", "tn", "fp", "fn", "cpu_avg", "cpu_peak", "mem_peak_gb", "shuffle_read_mb", "shuffle_write_mb",
            "n_tasks", "task_mean_ms", "task_p95_ms", *STAGE_COLS.values(), "t_total"]


def fmt_id(x: float, digits: int = 0) -> str:
    """Format angka gaya Indonesia: 1.234.567,89"""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    s = f"{x:,.{digits}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


# --------------------------------------------------------------------------
# Pemuatan hasil benchmark
# --------------------------------------------------------------------------
def parse_jsonl(text: str) -> tuple[list[dict], int]:
    rows, bad = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
        except json.JSONDecodeError:
            bad += 1
    return rows, bad


def _signature(pattern: str) -> tuple:
    return tuple((p.name, p.stat().st_mtime_ns) for p in sorted(RESULTS_DIR.glob(pattern)))


@st.cache_data(show_spinner=False)
def _read_local_runs(sig: tuple) -> tuple[pd.DataFrame, int, list[str]]:
    rows, bad, names = [], 0, []
    for name, _ in sig:
        r, b = parse_jsonl((RESULTS_DIR / name).read_text(encoding="utf-8", errors="replace"))
        rows += r
        bad += b
        names.append(name)
    return pd.DataFrame(rows), bad, names


def load_local_runs() -> tuple[pd.DataFrame, int, list[str]]:
    return _read_local_runs(_signature("*.jsonl"))


def load_uploaded_runs(files) -> tuple[pd.DataFrame, int, list[str]]:
    rows, bad, names = [], 0, []
    for f in files:
        r, b = parse_jsonl(f.getvalue().decode("utf-8", errors="replace"))
        rows += r
        bad += b
        names.append(f.name)
    return pd.DataFrame(rows), bad, names


def _data_label(pct: float, mult: float) -> str:
    return f"{int(mult)}x" if mult and mult > 1 else f"{pct:g}%"


@st.cache_data(show_spinner=False)
def prepare_runs(raw: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Rapikan kolom, buang run warm-up, dan hitung kolom turunan. Mengembalikan (df, catatan)."""
    if raw.empty:
        return raw, ""
    df = raw.copy()
    defaults = {"workers": 1, "partitions": 32, "data_pct": 100.0, "mult": 1, "algo": "lr", "feature": "hashing",
                "security": "off", "master": "local", "warmup": False, "run": 1, "tag": ""}
    for c, v in defaults.items():
        if c not in df:
            df[c] = v
        df[c] = df[c].fillna(v)
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for c in CONF_COLS:
        if c not in df:
            df[c] = np.nan
    df["workers"] = df["workers"].astype(int)
    df["partitions"] = df["partitions"].astype(int)
    df["warmup"] = df["warmup"].astype(bool)
    df["env"] = np.where(df["master"].astype(str).str.startswith("local"), "Lokal (VM)", "Klaster (Dataproc/YARN)")
    df["data_label"] = [_data_label(p, m) for p, m in zip(df["data_pct"], df["mult"])]
    df["data_rank"] = df["data_pct"] * df["mult"]
    if "quality_valid" not in df:
        df["quality_valid"] = df["mult"] == 1
    df["quality_valid"] = df["quality_valid"].fillna(False).astype(bool)
    note = ""
    used = df[~df["warmup"]]
    if used.empty:
        used, note = df, "Semua run bertanda warm-up; ditampilkan apa adanya."
    return used.reset_index(drop=True), note


@st.cache_data(show_spinner=False)
def aggregate_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per konfigurasi: rerata antar-run (di luar warm-up) plus simpangan baku waktu total."""
    if df.empty:
        return df
    g = df.groupby(KEYS, dropna=False)
    agg = g[NUM_COLS].mean().reset_index()
    agg["n_runs"] = g.size().values
    agg["t_total_std"] = g["t_total"].std(ddof=1).values
    agg["data_rank"] = g["data_rank"].first().values
    agg["quality_valid"] = g["quality_valid"].all().values
    for c in CONF_COLS:
        agg[c] = g[c].first().values
    return agg


# --------------------------------------------------------------------------
# Pemilihan konfigurasi dan deret per dimensi
# --------------------------------------------------------------------------
def cfg_mask(agg: pd.DataFrame, sel: dict, drop=()) -> pd.Series:
    m = pd.Series(True, index=agg.index)
    for k in KEYS:
        if k not in drop and k in sel:
            m &= agg[k] == sel[k]
    return m


def sel_label(dim: str, sel: dict) -> str:
    if dim == "workers":
        return str(sel["workers"])
    if dim == "partitions":
        return str(sel["partitions"])
    if dim == "data":
        return sel["data_label"]
    if dim == "beban":
        return f"{ALGO_SHORT[sel['algo']]} · {FEATURE_OPTIONS[sel['feature']]}"
    return "Aman" if sel["security"] == "on" else "Dasar"


def by_dim(agg: pd.DataFrame, sel: dict, dim: str) -> pd.DataFrame:
    """Konfigurasi yang cocok dengan pilihan sidebar, kecuali dimensi `dim` yang dibiarkan bervariasi."""
    if agg.empty:
        return pd.DataFrame()
    df = agg[cfg_mask(agg, sel, drop=DIM_KEYS[dim])].copy()
    if df.empty:
        return df
    if dim == "workers":
        df = df.sort_values("workers")
        df["x"] = df["workers"].astype(str)
    elif dim == "partitions":
        df = df.sort_values("partitions")
        df["x"] = df["partitions"].astype(str)
    elif dim == "data":
        df = df.sort_values("data_rank")
        df["x"] = df["data_label"]
    elif dim == "beban":
        df["_o"] = df["algo"].map({"lr": 0, "nb": 1}) * 2 + df["feature"].map({"hashing": 0, "countvec": 1})
        df = df.sort_values("_o")
        df["x"] = [f"{ALGO_SHORT[a]} · {FEATURE_OPTIONS.get(f, f)}" for a, f in zip(df["algo"], df["feature"])]
    else:
        df = df.sort_values("security")
        df["x"] = np.where(df["security"] == "on", "Aman", "Dasar")
    for stage, col in STAGE_COLS.items():
        df[stage] = df[col]
    return df.reset_index(drop=True)


def _strong_scaling(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) < 2:
        return df.iloc[0:0]
    df = df.copy()
    w0, t0 = df["workers"].iloc[0], df["t_total"].iloc[0]
    df["speedup"] = t0 / df["t_total"]
    df["ideal"] = df["workers"] / w0
    df["efisiensi"] = df["speedup"] / df["ideal"] * 100
    df["w0"] = w0
    return df


def build_dashboard_data(agg: pd.DataFrame, sel: dict) -> dict:
    """Ambil semua deret yang dibutuhkan dasbor untuk satu kombinasi filter."""
    out: dict = {"agg": agg, "sel": sel}
    cur_df = agg[cfg_mask(agg, sel)] if not agg.empty else agg
    cur = cur_df.iloc[0] if len(cur_df) else None
    out["cur"] = cur
    out["dims"] = {d: by_dim(agg, sel, d) for d in DIM_KEYS}
    out["scaling"] = _strong_scaling(out["dims"]["workers"]) if not agg.empty else pd.DataFrame()

    # throughput terbaik di antara semua worker x partisi (filter lain tetap)
    best = None
    if not agg.empty:
        pool = agg[cfg_mask(agg, sel, drop=["workers", "partitions"])]
        pool = pool[pool["throughput"].notna()]
        if len(pool):
            best = pool.loc[pool["throughput"].idxmax()]
    out["best"] = best

    # overhead keamanan: konfigurasi sama, hanya mode keamanan yang berbeda
    overhead_pct = None
    sec = out["dims"]["mode"]
    if len(sec) == 2 and set(sec["security"]) == {"off", "on"}:
        t_off = float(sec.loc[sec.security == "off", "t_total"].iloc[0])
        t_on = float(sec.loc[sec.security == "on", "t_total"].iloc[0])
        overhead_pct = (t_on / t_off - 1) * 100
    out["overhead_pct"] = overhead_pct

    # perbandingan model (LR vs NB) pada konfigurasi lain yang sama; hanya run dengan kualitas valid
    rows = []
    for a in ALGO_OPTIONS:
        if agg.empty:
            break
        m = agg[cfg_mask(agg, {**sel, "algo": a})]
        m = m[m["quality_valid"] & m["f1"].notna()]
        if len(m):
            rows.append(m.iloc[0])
    out["model_compare"] = pd.DataFrame(rows) if rows else pd.DataFrame()
    return out


# --------------------------------------------------------------------------
# Berkas pendukung (ringkasan sentimen, checklist, audit)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_summary(mtime: int) -> dict | None:
    p = RESULTS_DIR / "sentiment_summary.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_sentiment_summary() -> dict | None:
    p = RESULTS_DIR / "sentiment_summary.json"
    return _read_summary(p.stat().st_mtime_ns if p.exists() else 0)


@st.cache_data(show_spinner=False)
def _read_csv(name: str, mtime: int) -> pd.DataFrame | None:
    try:
        return pd.read_csv(RESULTS_DIR / name)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None


def load_csv(name: str) -> pd.DataFrame | None:
    p = RESULTS_DIR / name
    return _read_csv(name, p.stat().st_mtime_ns if p.exists() else 0)


DEFAULT_CHECKLIST = [
    "Bucket tidak dapat diakses publik",
    "Service account klaster hanya dapat membaca raw/",
    "Akun tanpa izin ditolak saat mengakses raw/",
    "Enkripsi Spark aktif pada konfigurasi terpilih",
    "Spark UI tidak dapat diakses dari alamat luar tim",
    "curated/ dan dasbor tidak memuat kolom user",
    "Checksum SHA-256 berkas data sesuai",
    "Audit log mencatat akses ke raw/",
]


def security_checklist(cur: pd.Series | None, sel: dict) -> pd.DataFrame:
    """Item 4 dihitung otomatis dari parameter Spark yang tercatat di hasil benchmark; item lain
    diambil dari results/security_checklist.csv (diisi tim) dan default 'BELUM DIUJI'."""
    manual = load_csv("security_checklist.csv")
    base = pd.DataFrame({"No": range(1, 9), "Item": DEFAULT_CHECKLIST, "Status": "BELUM DIUJI", "Bukti": ""})
    if manual is not None and {"No", "Status"} <= set(manual.columns):
        m = manual.set_index("No")
        for i, r in base.iterrows():
            if r["No"] in m.index:
                base.at[i, "Status"] = str(m.at[r["No"], "Status"]).strip().upper() or "BELUM DIUJI"
                if "Bukti" in m.columns and pd.notna(m.at[r["No"], "Bukti"]):
                    base.at[i, "Bukti"] = str(m.at[r["No"], "Bukti"])
    if cur is None:
        status, note = "BELUM DIUJI", "konfigurasi terpilih belum pernah dijalankan"
    else:
        flags = [str(cur.get(c)).lower() == "true" for c in CONF_COLS]
        if all(flags):
            status, note = "LULUS", "spark.authenticate, network.crypto, io.encryption = true"
        elif sel["security"] == "on":
            status, note = "GAGAL", "mode aman dipilih tetapi parameter enkripsi tercatat false"
        else:
            status, note = "NONAKTIF", "run baseline tanpa enkripsi Spark"
    base.loc[base["No"] == 4, ["Status", "Bukti"]] = [status, note]
    return base


# --------------------------------------------------------------------------
# Model ML untuk uji prediksi langsung
# --------------------------------------------------------------------------
def model_meta() -> dict | None:
    try:
        return json.loads((MODELS_DIR / "meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_resource(show_spinner=False)
def _load_model(algo: str, mtime: int):
    import joblib
    return joblib.load(MODELS_DIR / f"{algo}.joblib")


def predict_sentiment(text: str, algo: str) -> dict:
    """Prediksi satu teks dengan model terlatih. Tidak ada model pengganti: bila model tidak ada
    atau tidak dapat dimuat, hasilnya `available=False` beserta alasannya."""
    path = MODELS_DIR / f"{algo}.joblib"
    if not path.exists():
        return {"available": False, "reason": f"models/{algo}.joblib belum ada. Jalankan train_export_model.py."}
    try:
        model = _load_model(algo, path.stat().st_mtime_ns)
    except Exception as e:   # versi scikit-learn berbeda, berkas rusak, dst.
        return {"available": False, "reason": f"Model tidak dapat dimuat: {type(e).__name__}: {e}"}
    meta = model_meta() or {}
    n_tok = len(tp.tokenize(text))
    import sklearn
    vwarn = ""
    if meta.get("sklearn_version") and meta["sklearn_version"] != sklearn.__version__:
        vwarn = (f"Model dilatih dengan scikit-learn {meta['sklearn_version']}, dasbor memakai {sklearn.__version__}. "
                 "Samakan versi di requirements.txt bila hasil prediksi terlihat janggal.")
    res = {"available": True, "model": ALGO_OPTIONS[algo], "tokens": n_tok, "meta": meta.get("models", {}).get(algo),
           "version_warn": vwarn}
    if n_tok == 0:
        return {**res, "label": None, "reason": "Tidak ada kata bermakna setelah praproses (URL, mention, stopword, dan simbol dibuang)."}
    classes = list(model.classes_)
    p_pos = float(model.predict_proba([text])[0][classes.index(1)])
    return {**res, "label": "Positif" if p_pos >= 0.5 else "Negatif", "p_pos": p_pos,
            "confidence": max(p_pos, 1 - p_pos), "uncertain": abs(p_pos - 0.5) < 0.05}


def now_wib() -> str:
    return datetime.now(timezone(timedelta(hours=7))).strftime("%d-%m-%Y %H:%M:%S WIB")
