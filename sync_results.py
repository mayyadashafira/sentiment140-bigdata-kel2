#!/usr/bin/env python3
"""sync_results.py - Menyalin otomatis seluruh keluaran benchmark & keamanan dari
spark-docker/results/ ke dashboard_sentiment140/results/ sebelum uji lokal atau push GitHub.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "spark-docker" / "results"
DST = ROOT / "dashboard_sentiment140" / "results"

DST.mkdir(parents=True, exist_ok=True)
copied = []
for f in SRC.glob("*"):
    if f.is_file() and f.name != ".gitkeep":
        shutil.copy2(f, DST / f.name)
        copied.append(f.name)

if copied:
    print("Berhasil menyinkronkan ke dashboard_sentiment140/results/:")
    for name in copied:
        print(" -", name)
else:
    print("Belum ada file hasil di spark-docker/results/. Jalankan run_plan_docker.py terlebih dahulu.")
