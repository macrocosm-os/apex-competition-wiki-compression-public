# wiki_compression REFEREE image: holds the evaluation text pool, drives the player and
# scores the round trip.
#
# Vendored gym_v1 pattern: build FROM python:3.12-slim and COPY the vendored gym_v1/ in.
#
# The pool is NOT in git. Build it first with tools/build_pool.py into referee/pool/ (the release
# workflow does this from a pinned source); the build fails if it is missing.
#
# Build (context = this repo root):
#   docker build -f referee/Dockerfile -t wiki-referee .
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app /data && chown -R 1000:1000 /app /data
WORKDIR /app

# Exact pin: the per-round draw comes from numpy's generator, so the same seed must select the
# same chunks on every evaluation.
RUN pip install --no-cache-dir numpy==2.3.4

COPY referee/gym_v1/ /app/gym_v1/
COPY referee/pool/manifest.json referee/pool/pool.bin referee/pool/reference.u16 referee/pool/strata.u8 \
     referee/pool/salt /app/pool/
COPY referee/pool.py referee/scoring.py referee/referee.py /app/

USER 1000
ENV PYTHONUNBUFFERED=1

CMD ["python", "/app/referee.py"]
