FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    AI_MODEL_VERSION=sbrev-hybrid-v1

WORKDIR /app

# CPU-only PyTorch keeps the image small enough for Render's build limits.
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu -r requirements.txt

RUN groupadd --system app && useradd --system --gid app --home-dir /app app

COPY app ./app
COPY artifacts ./artifacts
COPY data ./data
COPY train.py evaluate.py ./

# Reproducible build-time training of the small seq2seq model. The run is
# deterministic (fixed seed, CPU, deterministic algorithms) and takes seconds
# for the bundled seed dataset. The eval smoke run only verifies the pipeline
# executes; the real metric gates are documented in README and run locally/CI.
RUN python train.py --data data/seed_reviews.jsonl --out artifacts --epochs 8 --seed 13 \
 && python evaluate.py --data data/seed_reviews.jsonl --out artifacts \
      --min-rouge1 0 --min-rouge2 0 --min-rouge-l 0 --min-grounding 0 \
      --min-sentiment 0 --max-compression-ratio 10 \
 && rm -f artifacts/train_report.json artifacts/eval_report.json \
 && chown -R app:app /app

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import json, os, urllib.request; url = 'http://127.0.0.1:' + os.getenv('PORT', '8000') + '/health'; data = json.load(urllib.request.urlopen(url, timeout=3)); assert data.get('ready'), data"

CMD ["python", "-m", "app.server"]
