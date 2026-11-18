FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -e ".[dev]"
COPY . .
# default: build data + model, then run the end-to-end demo
CMD python -m guard_nlip.bench.generate --out data && \
    python -m guard_nlip.jepa.train --out models/jepa.pt && \
    python demo/run_demo.py
