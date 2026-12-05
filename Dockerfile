# The prediction API as a container.
#
# Two stages. The builder resolves and installs the runtime dependencies into
# a virtual environment; the final image copies that environment and the
# source, and carries no pip cache, no build metadata and no apt lists. The
# split is worth the extra lines here because scikit-learn, pandas and
# LightGBM together pull in a large amount of install-time clutter.
#
# This image has never been built on the machine where it was written: Docker
# is not installed there. It is built, run and health-checked by GitHub
# Actions on every push - see .github/workflows/ci.yml, job "container".
# That is the only evidence that it works, and it is the evidence the README
# should cite. The project is containerized with CI; it is not deployed.

# ---------------------------------------------------------------------------
# Stage 1: build the virtual environment
# ---------------------------------------------------------------------------
FROM python:3.13.17-slim AS builder

# Pinned to the patch release the project was developed and tested on, so the
# container runs the same interpreter as the test suite rather than whatever
# 3.13.x happens to be current on the day it is built.

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

# Only the requirements file, so this layer is cached until a pin changes.
# Copying the source here instead would rebuild every dependency on every
# edit to a Python file.
COPY requirements-api.txt ./

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements-api.txt

# ---------------------------------------------------------------------------
# Stage 2: the runtime image
# ---------------------------------------------------------------------------
FROM python:3.13.17-slim

# libgomp1 is the GNU OpenMP runtime. LightGBM's manylinux wheel links against
# it and does not vendor it, so `import lightgbm` fails at startup on a slim
# Debian image with an OSError about libgomp.so.1 - the one Linux-specific
# difference in this project, invisible on the Windows machine where it was
# developed because the Windows wheel bundles its own runtime.
#
# Installed in the runtime stage, not the builder: a shared library copied
# into a venv directory would not be found, and the builder's apt state is
# discarded anyway.
RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user. Nothing in the image needs to write anywhere, so
# the account owns nothing and has no shell.
RUN useradd --create-home --shell /usr/sbin/nologin --uid 10001 api

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

# Copied deliberately, one path at a time, rather than `COPY . .` with a long
# .dockerignore. src/config.py computes every path from its own location, so
# this layout must mirror the repository: PROJECT_ROOT resolves to /app, and
# the model and the monitoring outputs are found where the code expects them.
#
# The image is self-contained because all four artifacts are small - the
# model is 7 KB and the three JSON files total 154 KB. No volume, no download
# at startup, no network access of any kind.
COPY app/ ./app/
COPY src/ ./src/
COPY models/ ./models/
COPY monitoring/outputs/ ./monitoring/outputs/

USER api

EXPOSE 8000

# Binding 0.0.0.0 inside the container is not the same promise as binding
# 0.0.0.0 on a laptop. A container has its own network namespace, so 127.0.0.1
# here would mean "reachable only from inside this container" and the port
# mapping would reach nothing at all. What is actually published is decided by
# the `docker run -p` flag: `-p 127.0.0.1:8000:8000` keeps it on the host's
# loopback, which is what the CI job and the README both use. The project's
# rule that servers listen on localhost only is kept at that boundary.
#
# One worker. This model scores a single order in well under a millisecond and
# the container holds no shared state, so concurrency is a deployment concern
# for a deployment that does not exist.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# Hits the API's own readiness endpoint, which reports whether the model
# artifact actually loaded - a process that is listening but could not
# unpickle the model is not healthy, and a plain TCP check would call it so.
# Uses the standard library rather than adding curl to the image.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4); sys.exit(0 if r.status==200 else 1)"
