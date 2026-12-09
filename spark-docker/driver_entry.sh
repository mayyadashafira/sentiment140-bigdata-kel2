#!/bin/bash
# Titik masuk container driver: atur alamat driver agar executor bisa menghubungi balik, lalu jalankan benchmark.
IP=$(hostname -i | awk '{print $1}')
EXTRA=""
[ -n "$SPARK_AUTH_SECRET" ] && EXTRA="--conf spark.authenticate.secret=$SPARK_AUTH_SECRET"
export PYSPARK_SUBMIT_ARGS="--conf spark.driver.host=$IP --conf spark.driver.bindAddress=0.0.0.0 --conf spark.executor.memory=${EXECUTOR_MEM:-3g} $EXTRA pyspark-shell"
exec python "${JOB_SCRIPT:-/work/benchmark_job.py}" "$@"
