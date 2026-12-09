#!/usr/bin/env python3
"""run_plan_docker.py - Jalankan rencana benchmark S1-S5 pada klaster Spark standalone Docker.

Hasil ditulis ke results/benchmark_runs.jsonl dengan format yang sama seperti notebook, sehingga Bagian 5-6
notebook (analisis dan checklist keamanan) bisa dipakai tanpa perubahan.

Contoh:
    python run_plan_docker.py --profile kaggle --dry-run      # lihat rencana dan perintah tanpa menjalankan
    python run_plan_docker.py --profile kaggle                # jalankan (bisa dilanjutkan bila terhenti)
"""
import argparse
import collections
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.request

# ---- rencana: disalin dari notebook (Bagian 4, Tabel 3.6) -------------------------------------------
PROFILES = {
    "quick":  dict(runs=2, warmup=1, partitions=[8, 32, 128], sizes=[(25, 1), (50, 1), (100, 1), (100, 2)], weak=[(1, 1), (2, 2)]),
    "full":   dict(runs=5, warmup=1, partitions=[8, 16, 32, 64, 128],
                   sizes=[(25, 1), (50, 1), (100, 1), (100, 5), (100, 10)], weak=[(1, 1), (2, 2), (4, 4)]),
    "kaggle": dict(runs=3, warmup=1, partitions=[8, 16, 32, 64, 128],
                   sizes=[(25, 1), (50, 1), (100, 1), (100, 5)], weak=[(1, 1), (2, 2), (4, 4)]),
}
BASE = dict(workers=4, partitions=32, data_pct=100, mult=1, algo="lr", feature="hashing", security="off")

INPUT = "/data/training.1600000.processed.noemoticon.csv"
RUNS_HOST = "results/benchmark_runs.jsonl"
RUNS_CONTAINER = "/work/results/benchmark_runs.jsonl"
MASTER_URL = "spark://master:7077"
MASTER_JSON = "http://127.0.0.1:8080/json/"


def tag_of(c):
    return f"w{c['workers']}_p{c['partitions']}_d{c['data_pct']}x{c['mult']}_{c['algo']}_{c['feature']}_sec{c['security']}"


def build_plan(P, skip_security=False):
    plan = collections.OrderedDict()

    def add(**kw):
        c = {**BASE, **kw}
        plan.setdefault(tag_of(c), c)

    for w in [1, 2, 4]:
        add(workers=w)                                   # S1 strong scaling
    for p in P["partitions"]:
        add(partitions=p)                                # S2 partisi
    for pct, m in P["sizes"]:
        add(data_pct=pct, mult=m)                        # S3 volume data
    for w, m in P["weak"]:
        add(workers=w, mult=m)                           # S3 weak scaling
    add(algo="nb")
    add(feature="countvec")                              # S4 beban kerja NLP
    if not skip_security:
        add(security="on")                               # S5 overhead keamanan
    return plan


# ---- util ------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, dry):
        self.dry = dry

    def compose(self, *args, env=None, stream=False):
        cmd = ["docker", "compose", *args]
        if self.dry:
            extra = " ".join(f"{k}=<...>" for k in (env or {}))
            print("   $", " ".join(cmd), f"  [{extra}]" if extra else "")
            return 0, []
        e = {**os.environ, **(env or {})}
        if not stream:
            return subprocess.run(cmd, env=e).returncode, []
        tail = collections.deque(maxlen=40)
        proc = subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            tail.append(line.rstrip())
            if line.startswith("[JOB]"):
                print("   " + line.rstrip(), flush=True)
        proc.wait()
        return proc.returncode, list(tail)

    def wait_workers(self, n, timeout=180):
        if self.dry:
            print(f"   (menunggu {n} worker ALIVE pada {MASTER_JSON})")
            return True
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                with urllib.request.urlopen(MASTER_JSON, timeout=5) as r:
                    d = json.load(r)
                alive = sum(1 for w in d.get("workers", []) if w.get("state") == "ALIVE")
                if alive == n:
                    return True
            except Exception:
                pass
            time.sleep(3)
        return False


def count_done(tag):
    if not os.path.exists(RUNS_HOST):
        return 0
    return sum(1 for l in open(RUNS_HOST) if f'"tag": "{tag}"' in l)


def drop_tag(tag):
    if not os.path.exists(RUNS_HOST):
        return
    keep = [l for l in open(RUNS_HOST) if f'"tag": "{tag}"' not in l]
    open(RUNS_HOST, "w").writelines(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=PROFILES, default="kaggle")
    ap.add_argument("--dry-run", action="store_true", help="tampilkan rencana dan perintah tanpa menjalankan Docker")
    ap.add_argument("--skip-security", action="store_true", help="lewati S5 (konfigurasi keamanan Spark)")
    ap.add_argument("--driver-mem", default="2g")
    ap.add_argument("--keep", action="store_true", help="jangan `docker compose down` di akhir")
    a = ap.parse_args()

    P = PROFILES[a.profile]
    plan = build_plan(P, a.skip_security)
    print(f"Profil '{a.profile}': {len(plan)} konfigurasi x {P['runs']} run (run ke-1..{P['warmup']} = warm-up)")

    if not a.dry_run:
        if not os.path.exists("data/training.1600000.processed.noemoticon.csv"):
            sys.exit("Berkas data/training.1600000.processed.noemoticon.csv belum ada (lihat README).")
        if (os.cpu_count() or 0) < 6:
            print(f"PERINGATAN: laptop hanya melaporkan {os.cpu_count()} core logis; 4 worker + driver + master akan "
                  "berebut CPU dan hasil skalabilitas kurang bermakna.")
    os.makedirs("results", exist_ok=True)

    secret = secrets.token_hex(16)         # hanya untuk sesi ini; tidak disimpan ke disk
    auth_opts = f"-Dspark.authenticate=true -Dspark.authenticate.secret={secret}"
    groups = collections.OrderedDict()
    for tag, c in plan.items():
        groups.setdefault((c["security"], c["workers"]), []).append((tag, c))

    R = Runner(a.dry_run)
    n_done_total = 0
    try:
        for (sec, w), items in sorted(groups.items()):
            todo = [(t, c) for t, c in items if count_done(t) < P["runs"]]
            print(f"\n== keamanan {sec}, {w} worker: {len(items)} konfigurasi ({len(items) - len(todo)} sudah selesai) ==")
            if not todo:
                continue
            env = {"SPARK_AUTH_OPTS": auth_opts if sec == "on" else ""}
            R.compose("up", "-d", "--scale", f"worker={w}", "master", "worker", env=env)
            if not R.wait_workers(w):
                sys.exit(f"Worker belum terdaftar semua pada master ({w} diharapkan). Periksa `docker compose logs`.")
            for t, c in todo:
                print(f"[{t}]")
                if not a.dry_run:
                    drop_tag(t)
                args = ["run", "--rm", "-T", "driver", "--tag", t, "--master", MASTER_URL, "--workers", str(c["workers"]),
                        "--partitions", str(c["partitions"]), "--data-pct", str(c["data_pct"]), "--mult", str(c["mult"]),
                        "--algo", c["algo"], "--feature", c["feature"], "--security", c["security"],
                        "--runs", str(P["runs"]), "--warmup", str(P["warmup"]), "--input", INPUT,
                        "--out", RUNS_CONTAINER, "--driver-mem", a.driver_mem]
                run_env = {**env, "SPARK_AUTH_SECRET": secret if sec == "on" else ""}
                rc, tail = R.compose(*args, env=run_env, stream=True)
                if rc != 0:
                    print(f"!! GAGAL {t} (kode {rc}). Log terakhir:\n" + "\n".join(tail))
                else:
                    n_done_total += 1
    finally:
        if not a.keep:
            R.compose("down")
    print(f"\nSelesai: {n_done_total} konfigurasi dijalankan. Hasil: {RUNS_HOST}")


if __name__ == "__main__":
    main()
