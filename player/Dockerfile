# wiki_compression PLAYER image: serves the submitted ONNX predictor behind the fixed
# entropy coder.
#
# Vendored gym_v1 pattern: build FROM python:3.12-slim and COPY the vendored gym_v1/ in. The
# toolkit's base images are not published to any registry.
#
# The submission is not baked in: the platform writes the miner's model to /app/submission.onnx
# (spec `submission.target_path`) at run time. This image holds no evaluation text and no scoring.
#
# Build (context = this repo root):
#   docker build -f player/Dockerfile -t wiki-player .
FROM python:3.12-slim

# Match how the platform runs sandboxes: non-root uid 1000, /app + /data owned by it.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data && chown -R 1000:1000 /app /data
WORKDIR /app

# Exact pins: decoding must reproduce encoding bit for bit, and the same model must produce the
# same streams on every evaluation.
RUN pip install --no-cache-dir numpy==2.3.4 onnxruntime==1.28.0 onnx==1.23.2

COPY player/gym_v1/ /app/gym_v1/
COPY player/codec.py player/model.py player/launch.py /app/

USER 1000
ENV PYTHONUNBUFFERED=1

CMD ["python", "/app/launch.py", "--port", "8000"]
