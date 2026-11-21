# Hugging Face Space (Docker SDK): the Guard-NLIP console, scripted agent only (no LLM on the Space).
# Built from the repository root: docker build -f hf/space/Dockerfile .   (scripts/publish_hf.py uploads it as /Dockerfile)
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUTF8=1 HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app
COPY --chown=user pyproject.toml LICENSE README.md ./
COPY --chown=user src ./src
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -e . "transformers>=4.45" safetensors huggingface_hub
COPY --chown=user demo ./demo
EXPOSE 7860
# L3 = NLIP-JEPA from the Hub (pickle-free safetensors); GUARD_JEPA=none runs the rule layers only
ENV GUARD_JEPA=hf://saad484/guard-nlip-jepa
CMD ["sh", "-c", "python demo/console.py --host 0.0.0.0 --port 7860 --scripted-only --jepa \"$GUARD_JEPA\""]
