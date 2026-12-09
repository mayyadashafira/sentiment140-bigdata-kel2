# Pipeline Big Data & Analisis Sentimen Sentiment140 (Kelompok 2)

Repositori terintegrasi yang menggabungkan **Klaster Apache Spark Standalone di Docker** (`spark-docker/`) dengan **Dasbor Pemantauan & Visualisasi Streamlit** (`dashboard_sentiment140/`).

## Struktur Proyek

```text
sentiment140-bigdata-kel2/
├── spark-docker/                  # Klaster Spark Standalone (1 Master + 1/2/4 Worker)
│   ├── data/                      # Letakkan training.1600000.processed.noemoticon.csv di sini
│   ├── results/                   # Keluaran benchmark_runs.jsonl, checklist & audit log
│   ├── docker-compose.yml         # Definisi klaster terisolasi (localhost UI + read-only data)
│   ├── Dockerfile                 # Image Python 3.12 + OpenJDK 17 + PySpark 4.0.5
│   ├── .env                       # Konfigurasi memori worker (siap pakai untuk RAM 24 GB)
│   ├── run_plan_docker.py         # Otomatisasi skenario benchmark S1-S5
│   ├── benchmark_job.py           # Workload NLP PySpark MLlib
│   └── verify_security.py         # Verifikasi otomatis 8 item checklist keamanan
├── dashboard_sentiment140/        # Aplikasi Web Streamlit (siap deploy ke Streamlit Cloud)
│   ├── app.py                     # 5 Tab Dasbor (Ringkasan, Kinerja, Sumber Daya, Sentimen, Keamanan)
│   ├── model_service.py           # Loader metrik jsonl & logika checklist keamanan
│   ├── text_pipeline.py           # Praproses teks konsisten untuk prediksi interaktif
│   ├── train_export_model.py      # Pelatihan model ringan & ringkasan sentimen untuk dasbor
│   ├── models/                    # Artefak model (*.joblib) hasil train_export_model.py
│   └── results/                   # Salinan hasil agregat untuk ditampilkan di dasbor
├── sync_results.py                # Skrip sinkronisasi hasil dari spark-docker ke dashboard
└── .gitignore                     # Mencegah dataset mentah & .env terunggah ke GitHub
```

## Urutan Eksekusi Lengkap (End-to-End)

### 1. Siapkan Dataset
Unduh dataset **Sentiment140** dari Kaggle, ekstrak, dan letakkan file `training.1600000.processed.noemoticon.csv` ke dalam folder `spark-docker/data/`.

### 2. Jalankan Benchmark Klaster Spark di Docker (S1–S5)
Masuk ke folder `spark-docker/`:
```bash
cd spark-docker
docker compose build
python run_plan_docker.py --profile kaggle --dry-run
python run_plan_docker.py --profile kaggle
```
*Pantau proses di `http://127.0.0.1:8080`.*

### 3. Verifikasi Checklist Keamanan & Audit Log
Saat klaster selesai atau master menyala (`docker compose up -d master`), jalankan:
```bash
python verify_security.py
docker compose down
```
Perintah ini otomatis memeriksa SHA-256 dataset, port binding `127.0.0.1:8080`, mount `:ro`, serta mengisi `security_checklist.csv` dan `audit_access.csv`.

### 4. Latih Model & Ringkasan Sentimen untuk Dasbor
Kembali ke folder utama, lalu jalankan sekali:
```bash
cd ../dashboard_sentiment140
pip install -r requirements.txt
python train_export_model.py --input ../spark-docker/data/training.1600000.processed.noemoticon.csv
```

### 5. Sinkronkan Hasil & Uji Dasbor Lokal
```bash
cd ..
python sync_results.py
cd dashboard_sentiment140
streamlit run app.py
```

### 6. Deploy Online (Streamlit Community Cloud)
1. Push seluruh folder proyek ini ke GitHub (`.gitignore` sudah otomatis mengecualikan dataset mentah `.csv` dan `.env`).
2. Buka [share.streamlit.io](https://share.streamlit.io/), pilih repositori ini, dan atur **Main file path** ke:
   `dashboard_sentiment140/app.py`
