# Satu image untuk master, worker, dan driver. Versi Spark disamakan dengan notebook (pyspark 4.0.5).
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pyspark==4.0.5 psutil
ENV SPARK_HOME=/usr/local/lib/python3.12/site-packages/pyspark
COPY driver_entry.sh /usr/local/bin/driver_entry.sh
RUN sed -i 's/\r$//' /usr/local/bin/driver_entry.sh && chmod +x /usr/local/bin/driver_entry.sh
WORKDIR /work
