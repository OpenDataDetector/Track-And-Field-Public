# baselines/acorn/Dockerfile - GNN4ITk acorn baseline.
#
# Build from the repository root so packages/tracking_core/ is reachable:
#
#   docker build -t mltracking-acorn -f baselines/acorn/Dockerfile .
#
# Thin layer on the official acorn image: acorn + torch + torch-geometric +
# cudf/cugraph are already installed there via upstream's own Dockerfile
# (`pip install -e .`), so acorn is importable and its console scripts exist.
# We add only tracking_core (schema + I/O, NOT the [eval]/pyacts extra —
# scoring runs host-side) plus our adapter + configs.
#
# GPU required: run with `--gpus all`. The adapter has no CPU fallback.
#
# PYTHONUTF8=1: cudf/RMM's CUDA init resets the process locale (LC_CTYPE)
# away from C.UTF-8 to plain ASCII as a side effect. Without this, a later
# plain Path.read_text() in adapter/run.py's _load_config() (loading
# configs/gnn.yaml, which has a non-ASCII "—" in a comment) fails with
# UnicodeDecodeError. Forcing Python's UTF-8 mode makes text I/O ignore the
# corrupted locale.
#
# CUPY_CACHE_DIR=/tmp/cupy_cache: cudf's cupy backend JIT-compiles CUDA
# kernels on first use and caches them under $HOME/.cupy by default. Running
# as an arbitrary host uid (`docker run --user`) means $HOME often doesn't
# resolve to a writable (or even existing) directory inside the image.
# /tmp is world-writable (sticky bit) regardless of uid.
#
# Pinned 2026-09-30: resolved digest for :latest (acorn dev 99d1534). Confirmed
# to contain acorn/stages/data_reading/models/colliderml_reader.py, PyMMGGraphBuilder,
# FastWalkthrough and acorn commit b65fbcd (merge of 'fix-graph-dataset-pygz',
# which fixes the save_pyg/load_datafiles_in_dir compression-glob mismatch noted
# below). Re-verify these before bumping this digest.
FROM gitlab-registry.cern.ch/gnn4itkteam/acorn@sha256:d8e59f5fac83c21991a0c3c114725a8fb076481c7acd9a331043bb0c8b3075aa

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUTF8=1 \
    CUPY_CACHE_DIR=/tmp/cupy_cache

WORKDIR /workspace

# Install tracking_core: predictions schema + ColliderML I/O only.
COPY packages/tracking_core /opt/tracking_core
RUN pip install "/opt/tracking_core"

COPY baselines/acorn/adapter  ./adapter
COPY baselines/acorn/configs  ./configs

# WORKDIR is created root:root during the build. Lightning's default
# CSVLogger writes a "lightning_logs/" dir under the cwd (/workspace) on
# every predict() call regardless of acorn's own log_csv config key,
# so an arbitrary --user uid needs write access here too.
RUN chmod 777 /workspace

ENTRYPOINT ["python", "-m", "adapter.run"]
CMD ["--help"]
