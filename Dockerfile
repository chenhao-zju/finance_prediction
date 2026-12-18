FROM python:3.8.20-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /opt/requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/requirements.txt \
 && python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu116 torch==1.13.1+cu116
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMBA_CACHE_DIR=/tmp/numba_cache
WORKDIR /project
ENTRYPOINT ["python","-B","-u"]
