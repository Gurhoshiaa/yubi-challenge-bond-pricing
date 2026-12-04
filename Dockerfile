FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes=false -r requirements.txt

COPY pyproject.toml Makefile ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/

RUN pytest -q

CMD ["python", "-m", "src.cli", "run", "--input", "data/sample_evaluation.json", "--benchmark-count", "10000"]
