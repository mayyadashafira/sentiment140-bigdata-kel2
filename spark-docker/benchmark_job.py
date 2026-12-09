"""
benchmark_job.py - Workload benchmark Sentiment140 (PySpark MLlib), Kelompok 2.

Satu proses = satu konfigurasi (Tabel 3.6 proposal). Konfigurasi Spark seperti jumlah core,
memori driver, dan parameter keamanan bersifat statis saat JVM start, sehingga setiap
konfigurasi dijalankan pada proses/SparkSession baru. Di dalam satu proses, pipeline dijalankan
berulang (run pertama = warm-up, Subbab 3.4.4) dan setiap run ditulis sebagai satu baris JSON.

Contoh (lokal)  : python benchmark_job.py --tag uji --master "local[4]" --workers 4
Contoh (Dataproc): gcloud dataproc jobs submit pyspark benchmark_job.py --cluster=C --region=R \
                   -- --master default --workers 4 \
                   --input gs://BUCKET/raw/training.1600000.processed.noemoticon.csv --out /tmp/benchmark_runs.jsonl
                   (berkas --out ditulis lokal di node driver; salin ke results/ dengan gsutil cp)
"""
import argparse
import gc
import json
import os
import threading
import time
import urllib.request

import psutil
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, NaiveBayes
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (CountVectorizer, HashingTF, IDF,
                                RegexTokenizer, StopWordsRemover)
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import IntegerType, LongType, StringType, StructField, StructType

SCHEMA = StructType([
    StructField("target", IntegerType(), True),
    StructField("ids", LongType(), True),
    StructField("date", StringType(), True),
    StructField("flag", StringType(), True),
    StructField("user", StringType(), True),
    StructField("text", StringType(), True),
])

SECURITY_CONF = {
    "spark.authenticate": "true",              # autentikasi antar-komponen
    "spark.network.crypto.enabled": "true",    # enkripsi RPC (dan shuffle yang lewat jaringan)
    "spark.io.encryption.enabled": "true",     # enkripsi spill/shuffle pada disk lokal
}
MEM = StorageLevel.MEMORY_AND_DISK


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--input", default="raw/training.1600000.processed.noemoticon.csv")
    p.add_argument("--out", default="results/benchmark_runs.jsonl")
    p.add_argument("--master", default="local[*]", help="'default' = tidak menyetel master (mis. Dataproc/YARN)")
    p.add_argument("--workers", type=int, default=1, help="label jumlah worker/core pada hasil")
    p.add_argument("--partitions", type=int, default=32)
    p.add_argument("--data-pct", type=float, default=100.0, dest="data_pct")
    p.add_argument("--mult", type=int, default=1, help="replikasi data (1,2,5,10 ...)")
    p.add_argument("--algo", choices=["lr", "nb"], default="lr")
    p.add_argument("--feature", choices=["hashing", "countvec"], default="hashing")
    p.add_argument("--security", choices=["off", "on"], default="off")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--driver-mem", default="6g", dest="driver_mem")
    return p.parse_args()


# ---------------------------------------------------------------- pemantauan sumber daya
class ResourceSampler(threading.Thread):
    """Sampling CPU (seluruh VM) dan RSS pohon proses (driver + JVM) selama satu run."""

    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval, self.stop_evt = interval, threading.Event()
        self.cpu, self.mem = [], []
        self.proc = psutil.Process()

    def _rss_gb(self):
        total = 0
        for p in [self.proc] + self.proc.children(recursive=True):
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
        return total / 1024 ** 3

    def run(self):
        psutil.cpu_percent(None)
        while not self.stop_evt.wait(self.interval):
            self.cpu.append(psutil.cpu_percent(None))
            self.mem.append(self._rss_gb())

    def stop(self):
        self.stop_evt.set()
        self.join()
        return {
            "cpu_avg": round(sum(self.cpu) / len(self.cpu), 2) if self.cpu else None,
            "cpu_peak": round(max(self.cpu), 2) if self.cpu else None,
            "mem_peak_gb": round(max(self.mem), 3) if self.mem else None,
        }


# ---------------------------------------------------------------- Spark REST API
def _rest(sc, path, is_local):
    base = sc.uiWebUrl
    if is_local:
        base = "http://127.0.0.1:" + base.rsplit(":", 1)[-1].strip("/")
    url = f"{base}/api/v1/applications/{sc.applicationId}/{path}"
    with urllib.request.urlopen(url, timeout=15) as r:
        return json.load(r)


def completed_stages(sc, is_local):
    try:
        return {(s["stageId"], s["attemptId"]): s
                for s in _rest(sc, "stages?status=complete", is_local)}
    except Exception:
        return {}


def stage_metrics(sc, before, is_local):
    """Shuffle read/write (MB) dan latensi task (rerata, P95) untuk stage baru sejak `before`."""
    try:
        new = [s for k, s in completed_stages(sc, is_local).items() if k not in before]
        if not new:
            return {}
        tasks = sum(s.get("numCompleteTasks", 0) for s in new)
        run_ms = sum(s.get("executorRunTime", 0) for s in new)
        p95_sum = 0.0
        for s in new:
            n = s.get("numCompleteTasks", 0)
            if n == 0:
                continue
            q = _rest(sc, f"stages/{s['stageId']}/{s['attemptId']}/taskSummary?quantiles=0.95", is_local)
            p95_sum += q["duration"][0] * n
        return {
            "shuffle_read_mb": round(sum(s.get("shuffleReadBytes", 0) for s in new) / 1024 ** 2, 2),
            "shuffle_write_mb": round(sum(s.get("shuffleWriteBytes", 0) for s in new) / 1024 ** 2, 2),
            "n_tasks": tasks,
            "task_mean_ms": round(run_ms / tasks, 2) if tasks else None,
            "task_p95_ms": round(p95_sum / tasks, 2) if tasks else None,  # rerata P95 per stage, berbobot jumlah task
        }
    except Exception:
        return {}


# ---------------------------------------------------------------- pipeline NLP (Tabel 3.4)
def clean_text(c):
    c = F.lower(c)
    c = F.regexp_replace(c, r"http\S+|www\.\S+", " ")
    c = F.regexp_replace(c, r"@\w+|#\w+", " ")
    c = F.regexp_replace(c, r"&[a-z]+;|&#\d+;", " ")
    c = F.regexp_replace(c, r"[^a-z\s]", " ")
    return F.trim(F.regexp_replace(c, r"\s+", " "))


def build_feature_pipeline(a):
    tok = RegexTokenizer(inputCol="clean_text", outputCol="tokens", pattern="\\W+", minTokenLength=2)
    rem = StopWordsRemover(inputCol="tokens", outputCol="filtered")
    if a.feature == "hashing":
        tf = HashingTF(inputCol="filtered", outputCol="tf", numFeatures=2 ** 18)
    else:
        tf = CountVectorizer(inputCol="filtered", outputCol="tf", vocabSize=2 ** 18, minDF=2.0)
    idf = IDF(inputCol="tf", outputCol="features", minDocFreq=2)
    return Pipeline(stages=[tok, rem, tf, idf])


def build_classifier(a):
    if a.algo == "lr":
        return LogisticRegression(featuresCol="features", labelCol="label", maxIter=20, regParam=0.01)
    return NaiveBayes(featuresCol="features", labelCol="label", smoothing=1.0)


def run_once(spark, a, is_local):
    sc = spark.sparkContext
    before = set(completed_stages(sc, is_local).keys())
    sampler = ResourceSampler()
    sampler.start()
    rec = {}
    t_all = time.perf_counter()

    # 1) Baca data (action: count) ------------------------------------------------------
    t = time.perf_counter()
    df = spark.read.csv(a.input, header=False, schema=SCHEMA, encoding="ISO-8859-1")
    if a.data_pct < 100:
        df = df.sample(False, a.data_pct / 100.0, seed=42)
    if a.mult > 1:   # replikasi tanpa shuffle (narrow) untuk simulasi volume lebih besar
        df = df.withColumn("_rep", F.explode(F.sequence(F.lit(1), F.lit(a.mult)))).drop("_rep")
    raw = df.repartition(a.partitions).persist(MEM)
    n_rows = raw.count()
    rec["t_read"] = time.perf_counter() - t

    # 2) Praproses teks + minimisasi data (user/ids/flag/date tidak ikut) --------------------
    t = time.perf_counter()
    cleaned = (raw.filter(F.col("text").isNotNull())
               .select(F.when(F.col("target") == 4, 1.0).otherwise(0.0).alias("label"),
                       clean_text(F.col("text")).alias("clean_text"))
               .persist(MEM))
    cleaned.count()
    raw.unpersist()
    rec["t_preprocess"] = time.perf_counter() - t

    # 3) Split terstratifikasi 80:20 (seed tetap) + rekayasa fitur TF-IDF ------------------
    t = time.perf_counter()
    tr_n, te_n = cleaned.filter("label = 0.0").randomSplit([0.8, 0.2], seed=42)
    tr_p, te_p = cleaned.filter("label = 1.0").randomSplit([0.8, 0.2], seed=42)
    train_raw, test_raw = tr_n.union(tr_p), te_n.union(te_p)
    feat_model = build_feature_pipeline(a).fit(train_raw)
    train = feat_model.transform(train_raw).select("label", "features").persist(MEM)
    test = feat_model.transform(test_raw).select("label", "features").persist(MEM)
    n_train, n_test = train.count(), test.count()
    cleaned.unpersist()
    rec["t_feature"] = time.perf_counter() - t

    # 4) Pelatihan ------------------------------------------------------------------------
    t = time.perf_counter()
    model = build_classifier(a).fit(train)
    rec["t_train"] = time.perf_counter() - t

    # 5) Evaluasi (satu agregasi untuk matriks konfusi + AUC dari kolom probability) ---------
    t = time.perf_counter()
    preds = model.transform(test).select("label", "prediction", "probability").persist(MEM)
    cm = {(r["label"], r["prediction"]): r["count"]
          for r in preds.groupBy("label", "prediction").count().collect()}
    # NaiveBayes: rawPrediction berisi log-probabilitas tak ternormalisasi sehingga AUC menyesatkan;
    # kolom probability dipakai untuk kedua algoritma agar sebanding.
    auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability",
                                        metricName="areaUnderROC").evaluate(preds)
    rec["t_eval"] = time.perf_counter() - t

    rec["t_total"] = time.perf_counter() - t_all
    res = sampler.stop()

    tp, tn = cm.get((1.0, 1.0), 0), cm.get((0.0, 0.0), 0)
    fp, fn = cm.get((0.0, 1.0), 0), cm.get((1.0, 0.0), 0)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rcl = tp / (tp + fn) if (tp + fn) else 0.0
    quality_valid = a.mult == 1   # data replikasi => kebocoran train/test, metrik tidak dipakai
    rec.update({
        "rows": n_rows, "n_train": n_train, "n_test": n_test,
        "throughput": round(n_rows / rec["t_total"], 2),
        "quality_valid": quality_valid,
        "accuracy": round((tp + tn) / max(tp + tn + fp + fn, 1), 4) if quality_valid else None,
        "precision": round(prec, 4) if quality_valid else None,
        "recall": round(rcl, 4) if quality_valid else None,
        "f1": round(2 * prec * rcl / (prec + rcl), 4) if quality_valid and (prec + rcl) else None,
        "auc": round(auc, 4) if quality_valid else None,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    })
    rec.update(res)
    rec.update(stage_metrics(sc, before, is_local))
    for k in ("t_read", "t_preprocess", "t_feature", "t_train", "t_eval", "t_total"):
        rec[k] = round(rec[k], 3)

    # Lepas cache antar-run (Subbab 3.4.4 poin 4)
    for d in (preds, train, test):
        d.unpersist()
    spark.catalog.clearCache()
    gc.collect()
    return rec


def main():
    a = parse_args()
    is_local = a.master.startswith("local")
    b = SparkSession.builder.appName(f"S140_{a.tag}")
    if a.master != "default":
        b = b.master(a.master)
    b = (b.config("spark.driver.memory", a.driver_mem)
          .config("spark.sql.shuffle.partitions", str(a.partitions))
          .config("spark.sql.adaptive.enabled", "false")          # agar jumlah partisi benar-benar dipakai (S2)
          .config("spark.sql.files.maxPartitionBytes", str(16 * 1024 * 1024))  # CSV 1 berkas tetap terbaca paralel
          .config("spark.ui.showConsoleProgress", "false"))
    if a.security == "on":
        for k, v in SECURITY_CONF.items():
            b = b.config(k, v)
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    conf = {k: spark.sparkContext.getConf().get(k, "false") for k in SECURITY_CONF}

    out_dir = os.path.dirname(a.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for i in range(a.runs):
        warm = i < a.warmup
        rec = run_once(spark, a, is_local)
        rec.update({
            "tag": a.tag, "run": i + 1, "warmup": warm, "workers": a.workers, "master": a.master,
            "partitions": a.partitions, "data_pct": a.data_pct, "mult": a.mult, "algo": a.algo,
            "feature": a.feature, "security": a.security, "spark_version": spark.version,
            "cpu_count": os.cpu_count(),
            **{"conf_" + k.replace(".", "_"): v for k, v in conf.items()},
        })
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[JOB] {a.tag} run {i + 1}/{a.runs}{' (warm-up)' if warm else ''}: "
              f"total={rec['t_total']}s thr={rec['throughput']} rows/s acc={rec['accuracy']}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()