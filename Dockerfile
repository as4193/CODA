# CODA reproduction image (linux/amd64 and linux/arm64, CPU only).
#
#   docker build -t coda .
#   docker run --rm -v "$PWD/out:/out" coda          # default "paper": tests, tables/figure/numbers from the
#                                                    # tracked aggregates (byte-checked), PDF; a few minutes
#   docker run --rm -v "$PWD/results:/coda/results" -v "$PWD/data:/coda/data" coda full
#                                                    # download data and rerun the whole pipeline (many hours)
#   docker run --rm -it coda sh                      # shell
# The generated PDF is copied to /out when that directory is mounted.
#
# Python 3.11.18 slim (Debian), pinned by the digest of the multi-platform index (Docker Hub, 2026-11-24).
FROM python:3.11.18-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

ARG TARGETARCH
ARG TECTONIC_VERSION=0.17.0
# sha256 of the official release archives (github.com/tectonic-typesetting/tectonic, tag tectonic@0.17.0)
ARG TECTONIC_SHA256_amd64=8533d07f9ccbd7a65824b9e0459041bca34af1eb33daba48f59215593753a3b7
ARG TECTONIC_SHA256_arm64=b10954a95404f3ab2328d2fa59a5ebab8e657f893fab096f98be8db7c0c979b8

# git/curl/unzip/perl (shasum): dataset scripts of the "full" target
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git unzip perl \
 && rm -rf /var/lib/apt/lists/*

# Tectonic: static musl release binary, checksum-verified
RUN set -eu; \
    case "$TARGETARCH" in \
      amd64) triple=x86_64-unknown-linux-musl;  sha=$TECTONIC_SHA256_amd64 ;; \
      arm64) triple=aarch64-unknown-linux-musl; sha=$TECTONIC_SHA256_arm64 ;; \
      *) echo "unsupported architecture: $TARGETARCH"; exit 1 ;; \
    esac; \
    curl -sfL -o /tmp/tectonic.tgz \
      "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40${TECTONIC_VERSION}/tectonic-${TECTONIC_VERSION}-${triple}.tar.gz"; \
    echo "$sha  /tmp/tectonic.tgz" | sha256sum -c -; \
    tar -xzf /tmp/tectonic.tgz -C /usr/local/bin tectonic; \
    rm /tmp/tectonic.tgz; \
    tectonic --version

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_NUM_INTRAOP_THREADS=3

WORKDIR /coda
# Exact versions from requirements.lock. torch comes from the PyTorch CPU index first (the PyPI build for
# linux/amd64 pulls about 3 GB of CUDA libraries); "torch==2.14.1" in the lock is then already satisfied by
# 2.14.1+cpu. TensorFlow 2.18 on Linux is CPU-only unless the [and-cuda] extra is installed.
# All packages in the lock have wheels for CPython 3.11 on manylinux x86_64 and aarch64 (checked with
# `uv pip compile --only-binary :all: --python-platform {x86_64,aarch64}-manylinux_2_28`).
COPY requirements.lock ./
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.lock

COPY . .
# Warm Tectonic's TeX bundle cache at build time so that "paper" also runs without network access.
RUN cd reports/final && tectonic -X compile paper.tex && rm -f paper.pdf

ENTRYPOINT ["/bin/sh", "-c", "scripts/reproduce.sh \"${0:-paper}\" \"$@\"; rc=$?; [ -d /out ] && cp -f reports/final/paper.pdf /out/ 2>/dev/null; exit $rc"]
CMD ["paper"]
