"""train_export_model.py - Siapkan artefak untuk dasbor Streamlit dari dataset Sentiment140.

Jalankan SEKALI di laptop/VM (bukan di Streamlit Cloud), lalu commit hasilnya:

    python train_export_model.py --input raw/training.1600000.processed.noemoticon.csv

Keluaran:
  models/lr.joblib, models/nb.joblib   model untuk "Uji prediksi model langsung" di dasbor
  models/meta.json                     versi scikit-learn + skor uji tiap model
  results/sentiment_summary.json       kata teratas per kelas + tren tweet per hari (untuk tab Hasil Sentimen)

Rancangan mengikuti benchmark_job.py: praproses yang sama (text_pipeline.py), fitur TF-IDF
(hashing 2^18, minDocFreq setara), split 80:20 terstratifikasi seed 42, Logistic Regression
(regParam 0,01) dan Naive Bayes (smoothing 1,0).
CATATAN: ini versi scikit-learn, bukan PySpark. Hash dan solver berbeda dari Spark, sehingga skor
boleh sedikit berbeda dari hasil benchmark Spark. Metrik di tab Hasil Sentimen tetap berasal
dari benchmark_runs.jsonl (Spark); model di sini hanya dipakai untuk prediksi interaktif.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import text_pipeline as tp

N_FEATURES = 2 ** 18
CHUNK = 100_000
COLS = ["target", "ids", "date", "flag", "user", "text"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="raw/training.1600000.processed.noemoticon.csv")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--limit", type=int, default=0, help="pakai N baris acak saja (uji cepat); 0 = semua")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reg-param", type=float, default=0.01, help="regParam Spark; dipetakan ke C = 1/(regParam*n_train)")
    p.add_argument("--lr-C", type=float, default=None, help="isi untuk menimpa C Logistic Regression secara langsung")
    p.add_argument("--max-iter", type=int, default=100)
    return p.parse_args()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load(path, limit, seed):
    # hanya kolom yang dibutuhkan; kolom user/ids/flag tidak dibaca (minimisasi data)
    df = pd.read_csv(path, header=None, names=COLS, usecols=[0, 2, 5], encoding="ISO-8859-1")
    df = df[df["text"].notna()]
    if limit and limit < len(df):
        df = df.sample(n=limit, random_state=seed).reset_index(drop=True)
    df["label"] = (df["target"] == 4).astype(np.int8)
    return df


def vectorize(texts, labels, hv):
    """Satu kali lewat: hitung frekuensi kata per kelas + matriks hashing (TF mentah)."""
    counters = {0: Counter(), 1: Counter()}
    blocks = []
    for i in range(0, len(texts), CHUNK):
        toks = [tp.tokenize(t) for t in texts[i:i + CHUNK]]
        for tk, y in zip(toks, labels[i:i + CHUNK]):
            counters[int(y)].update(tk)
        blocks.append(hv.transform(toks))
        log(f"  tokenisasi/hashing {min(i + CHUNK, len(texts)):,}/{len(texts):,}")
    return sp.vstack(blocks).tocsr(), counters


def metrics(y, pred, proba):
    return {"accuracy": round(accuracy_score(y, pred), 4), "precision": round(precision_score(y, pred), 4),
            "recall": round(recall_score(y, pred), 4), "f1": round(f1_score(y, pred), 4),
            "auc": round(roc_auc_score(y, proba), 4)}


def main():
    a = parse_args()
    models_dir, results_dir = Path(a.models_dir), Path(a.results_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    log("membaca data")
    df = load(a.input, a.limit, a.seed)
    log(f"{len(df):,} baris")

    # ---- ringkasan sentimen: tren per hari -------------------------------------------------
    day = pd.to_datetime(df["date"].str.replace(" UTC ", " ", regex=False),
                         format="%a %b %d %H:%M:%S %Y", errors="coerce").dt.strftime("%Y-%m-%d")
    trend = (pd.DataFrame({"tanggal": day, "label": df["label"]}).dropna()
             .groupby(["tanggal", "label"]).size().unstack(fill_value=0).rename(columns={0: "Negatif", 1: "Positif"}))
    for c in ("Negatif", "Positif"):
        if c not in trend:
            trend[c] = 0
    trend_rows = [{"tanggal": d, "Positif": int(r["Positif"]), "Negatif": int(r["Negatif"])} for d, r in trend.iterrows()]

    # ---- split terstratifikasi 80:20 seed 42 (sama dengan benchmark_job.py) ----------------
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=a.seed, stratify=df["label"])
    texts = df["text"].to_numpy()
    y = df["label"].to_numpy()

    hv = HashingVectorizer(analyzer=lambda toks: toks, n_features=N_FEATURES, alternate_sign=False, norm=None)
    log("tokenisasi + hashing (TF)")
    X, counters = vectorize(texts, y, hv)

    # kata teratas dihitung dari seluruh data (deskriptif), bukan hanya data latih
    top_words = {name: [[w, int(c)] for w, c in counters[k].most_common(15)]
                 for k, name in ((1, "Positif"), (0, "Negatif"))}

    # ---- TF-IDF (fit hanya pada data latih) --------------------------------------------------
    tfidf = TfidfTransformer(norm=None, smooth_idf=True)
    Xtr = tfidf.fit_transform(X[idx_tr])
    Xte = tfidf.transform(X[idx_te])
    ytr, yte = y[idx_tr], y[idx_te]

    # analyzer final menerima TEKS MENTAH, tokenisasi sama persis dengan yang dipakai saat latih
    hv_final = HashingVectorizer(analyzer=tp.analyze, n_features=N_FEATURES, alternate_sign=False, norm=None)

    C = a.lr_C if a.lr_C else 1.0 / (a.reg_param * len(idx_tr))
    log(f"melatih Logistic Regression (C={C:.3g})")
    lr = LogisticRegression(C=C, max_iter=a.max_iter).fit(Xtr, ytr)
    log("melatih Naive Bayes")
    nb = MultinomialNB(alpha=1.0).fit(Xtr, ytr)

    meta = {"sklearn_version": sklearn.__version__, "n_rows": int(len(df)), "n_train": int(len(idx_tr)),
            "n_test": int(len(idx_te)), "n_features": N_FEATURES, "lr_C": C, "models": {}}
    for name, clf in (("lr", lr), ("nb", nb)):
        proba = clf.predict_proba(Xte)[:, 1]
        meta["models"][name] = metrics(yte, (proba >= 0.5).astype(int), proba)
        log(f"{name}: {meta['models'][name]}")
        pipe = Pipeline([("hash", hv_final), ("tfidf", tfidf), ("clf", clf)])
        joblib.dump(pipe, models_dir / f"{name}.joblib", compress=3)

    (models_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    (results_dir / "sentiment_summary.json").write_text(json.dumps(
        {"source": Path(a.input).name, "n_tweets": int(len(df)), "top_words": top_words, "trend": trend_rows},
        ensure_ascii=False))
    log("selesai: models/*.joblib, models/meta.json, results/sentiment_summary.json")


if __name__ == "__main__":
    main()
