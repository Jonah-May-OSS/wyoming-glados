# syntax=docker/dockerfile:1

# ===========================================================================
# ONNX Runtime for aarch64, with the TensorRT execution provider.
#
# onnxruntime-gpu publishes no aarch64 wheel containing
# libonnxruntime_providers_tensorrt.so - verified against the 1.29.0 release
# and the 1.30.0.dev20260901001 nightly, 354 entries each, CUDA and shared
# providers only. So TensorRT on ARM has to be compiled.
#
# It is NOT compiled here. .github/workflows/ort-aarch64-wheel.yml builds it
# once per onnxruntime version and publishes it as a release asset; this
# stage downloads that. Compiling in-image would put a full CUDA build on the
# critical path of every release for both architectures; this way a release
# pays nothing and a version bump pays once.
#
# Two stages picked by TARGETARCH, so amd64 never fetches anything: its PyPI
# wheel already has the provider, and its stage just hands over an empty
# directory.
# ===========================================================================
FROM ubuntu:24.04 AS ortwheel-amd64
RUN mkdir -p /ortwheel

FROM ubuntu:24.04 AS ortwheel-arm64
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && apt-get clean && rm -rf /var/lib/apt/lists/*
ARG ORT_REF=v1.29.0
ARG ORT_WHEEL_BASE=https://github.com/Jonah-May-OSS/wyoming-glados/releases/download
# The wheel filename carries the python and platform tags, so it is read from
# the checksum file rather than reconstructed here - and then verified with
# it, which is the point of publishing one.
RUN set -eu; \
    mkdir -p /ortwheel; \
    cd /ortwheel; \
    BASE="$ORT_WHEEL_BASE/ort-aarch64-$ORT_REF"; \
    curl -fsSL -o SHA256SUMS.txt "$BASE/SHA256SUMS.txt" \
      || { echo "No prebuilt ONNX Runtime wheel for $ORT_REF."; \
           echo "Run the 'ONNX Runtime aarch64 wheel' workflow first."; \
           exit 1; }; \
    WHEEL="$(awk '{ print $2 }' SHA256SUMS.txt | sed 's|^[*./]*||' | head -1)"; \
    [ -n "$WHEEL" ] || { echo "SHA256SUMS.txt names no wheel"; exit 1; }; \
    curl -fsSL -o "$WHEEL" "$BASE/$WHEEL"; \
    sha256sum -c SHA256SUMS.txt; \
    rm -f SHA256SUMS.txt; \
    ls -l /ortwheel

FROM ortwheel-${TARGETARCH} AS ortwheel

# ===========================================================================
# Builder: plain Ubuntu, matching the runtime stage exactly.
#
# This used to be the NGC TensorRT image (tens of GB), which the old
# ForwardTacotron backend needed because torch-tensorrt compiled against the
# CUDA toolkit. Nothing does that any more: onnxruntime-gpu and piper-tts ship
# manylinux wheels, and tensorrt-cu13 is a small sdist shim that downloads
# NVIDIA's prebuilt libraries at install time. No nvcc, no CUDA headers, no
# compiler.
#
# Using the same base as the runtime stage also removes the risk the venv
# relocation used to carry: a --copies venv loads its stdlib from base_prefix,
# so builder and runtime had to agree on glibc and the python minor version.
# They are now the same image, so they agree by construction.
# ===========================================================================
FROM ubuntu:24.04 AS dependencies

WORKDIR /usr/src

# NOTE: `--copies`
# makes the venv relocatable onto the slim runtime below. The voice itself is
# NOT baked in: download.py fetches it into --models-dir at startup, so a
# retrained voice does not require a new image.
# Make apt resilient to a stalled mirror connection: without a timeout apt can
# hang indefinitely on a half-open fetch (observed wedging a multi-hour build);
# retries + a 30s timeout make it fail fast and recover instead.
RUN printf 'Acquire::Retries "3";\nAcquire::http::Timeout "30";\nAcquire::https::Timeout "30";\n' > /etc/apt/apt.conf.d/99network-resilience \
    && apt-get update && apt-get install -y --no-install-recommends \
        curl \
        python3 \
        python3-pip \
        python3-venv \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# The source is COPIED from the build context, not cloned. Cloning fetched
# whatever was on `main` at build time, which meant (a) pull-request image
# checks validated main rather than the change under test, and (b) a release
# tag could publish an image built from a different commit than the tag. The
# build context is the repo root, so `context: .` in the workflows.
COPY requirements*.txt /usr/src/wyoming-glados/

# The Linux tensorrt wheel ships ~1.8 GB of Windows cross-compilation builder
# resources (libnvinfer_builder_resource_win_*). A Linux container cannot
# target Windows, so they are pure weight - in the image, and in every push and
# pull. The non-_win_ builder resources ARE required: TensorRT engines are
# compiled on the deployment device, one resource per GPU architecture.
WORKDIR /usr/src/wyoming-glados
#
# The pip download cache is a BuildKit cache mount, NOT a layer: it is mounted
# for the duration of the RUN and never committed, so keeping the downloads
# costs nothing in the image. That is why --no-cache-dir is gone - it was
# guarding image size against a cache that is not part of the image, at the
# price of re-downloading ~3 GB of CUDA/TensorRT/cuDNN wheels on every build.
# For the same reason /root/.cache/pip must NOT be deleted below: that path is
# the mount, and removing it would empty the cache on every build.
#
# The cache id is per-architecture. amd64 and arm64 resolve different wheels
# for the same requirement, and the multi-arch build runs both concurrently;
# sharing=locked serialises writers so the two cannot interleave.
ARG TARGETARCH

# TRT_ARCH optionally strips the TensorRT builder resources for every GPU
# architecture except one. The wheel ships eight (ptx, sm75, sm80, sm86,
# sm89, sm90, sm100, sm120) totalling ~1.9 GB, and a given deployment maps
# exactly one - measured on an RTX 4080, only sm89 (185 MB) is ever loaded.
# This is the same argument as the _win_ strip above, with one difference:
# _win_ is dead unconditionally, while these are dead only for a KNOWN GPU.
# So the default is empty and keeps all of them, because the published image
# has to build engines on whatever card it lands on.
#
#     docker build --build-arg TRT_ARCH=sm89 ...   # ~1.7 GB smaller
#
# Pinning also drops the ptx resource, so the image can no longer JIT for an
# unrecognised architecture: a pinned image runs on that architecture only.
# That failure is loud (no engine can be built) rather than silent.
#
# The arch is validated before anything is deleted. A typo would otherwise
# match nothing, strip every resource, and yield an image that looks fine
# until it cannot build an engine on any GPU at all.
# cuFFT (~257 MB) comes in with the onnxruntime-gpu [cuda] extra, and this
# graph has no DFT/STFT nodes for it to serve. Verified by stripping it and
# re-running all four provider configurations (TRT->CUDA->CPU, TRT->CPU,
# CUDA->CPU, CPU): all still synthesize valid audio.
#
# Preserve the cuDNN fallback. In particular, removing ops or precompiled
# engines broke Conv in the CUDA-only probe. See docs/runtime.md.

# Empty on amd64, one wheel on arm64. Installed AFTER requirements.txt and
# with --no-deps, so onnxruntime-gpu's CUDA and cuDNN dependency wheels are
# still what pulls the runtime libraries in - only the onnxruntime package
# itself is swapped for the build that has the TensorRT provider.
COPY --from=ortwheel /ortwheel /tmp/ortwheel

ARG TRT_ARCH=
RUN --mount=type=cache,id=pip-$TARGETARCH,target=/root/.cache/pip,sharing=locked \
    python3 -m venv --copies venv \
    && venv/bin/pip install -U setuptools wheel \
    && venv/bin/pip install -r requirements.txt \
    && if ls /tmp/ortwheel/*.whl >/dev/null 2>&1; then \
         echo "Replacing onnxruntime-gpu with the TensorRT-enabled build:"; \
         ls -l /tmp/ortwheel/*.whl; \
         venv/bin/pip install --force-reinstall --no-deps /tmp/ortwheel/*.whl; \
       fi \
    && venv/bin/pip install --no-deps -r requirements-piper.txt \
    && find venv -type d -name __pycache__ -prune -exec rm -rf {} + \
    && rm -f venv/lib/python3.12/site-packages/tensorrt_libs/*_win_* \
    && if [ -n "$TRT_ARCH" ]; then \
         TL=venv/lib/python3.12/site-packages/tensorrt_libs; \
         ls "$TL/libnvinfer_builder_resource_${TRT_ARCH}.so."* >/dev/null 2>&1 \
           || { echo "TRT_ARCH=${TRT_ARCH} matches no builder resource; have:"; \
                ls "$TL"/libnvinfer_builder_resource_*.so.*; exit 1; }; \
         find "$TL" -name 'libnvinfer_builder_resource_*.so.*' \
              ! -name "libnvinfer_builder_resource_${TRT_ARCH}.so.*" -delete; \
       fi \
    && find venv -name 'libcufft*.so*' -delete \
    && mkdir -p /extras/tensorrt_libs \
    && cd venv/lib/python3.12/site-packages \
    && mv tensorrt_libs/*nvinfer_builder_resource* /extras/tensorrt_libs/ \
    && mv onnx onnx-*.dist-info /extras/

# Keep the full library set for preparation and untested architectures.
# Moving files before the final COPY actually saves bytes in the serving layer.
RUN set -eu; \
    if [ "$TARGETARCH" = amd64 ]; then \
      cd venv/lib/python3.12/site-packages; \
      mkdir -p /extras/nvidia/cudnn/lib; \
      for lib in adv cnn ext; do \
        mv "nvidia/cudnn/lib/libcudnn_${lib}.so.9" /extras/nvidia/cudnn/lib/; \
      done; \
    fi

# ===========================================================================
# Runtime: slim Ubuntu (matches the NGC base's Ubuntu 24.04 / glibc /
# python3.12 so the --copies venv relocates cleanly). Adds only the Python
# stdlib, libgomp (OpenMP) and ca-certificates
# (TLS trust; plain ubuntu ships no CA bundle). libcuda.so / nvidia-smi are
# injected by the NVIDIA container runtime. Drops the ~3.8 GB CUDA devel
# toolkit + build toolchain that the self-contained venv makes redundant.
# ===========================================================================
FROM ubuntu:24.04 AS base

RUN printf 'Acquire::Retries "3";\nAcquire::http::Timeout "30";\nAcquire::https::Timeout "30";\n' > /etc/apt/apt.conf.d/99network-resilience \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3.12 \
        libgomp1 \
        ca-certificates \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Use the venv by default.
ENV VIRTUAL_ENV=/usr/src/wyoming-glados/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

COPY --from=dependencies /usr/src/wyoming-glados /usr/src/wyoming-glados

# onnxruntime dlopens the CUDA, cuDNN and TensorRT shared libraries at runtime.
# They live inside the venv's site-packages, which the dynamic loader does not
# search. Registering them with ldconfig is preferred over LD_LIBRARY_PATH:
# an env var is lost through anything that resets the environment (a login
# shell, a supervisor, docker exec), and the failure is silent - the provider
# just fails to load and every request falls back to CPU.
#
# Registered is not the same as loadable. onnxruntime reports a provider it
# was compiled with even when the .so behind it cannot resolve its own
# dependencies, and it then falls back to CPU in silence. That is not
# hypothetical: the CI job that launches this server the same way ran on CPU
# because libcublas.so.13 was unresolvable - it started, listened, and
# passed. ldd is what turns that into a build failure.
#
# This asserts TensorRT on BOTH architectures, which it could not do while
# arm64 was installing the stock aarch64 wheel - that one has no TensorRT
# provider at all. The ortwheel stage now supplies a compiled one, and its
# download fails hard if the wheel is missing, so there is no path to an
# arm64 image without the provider. If this ever fails on arm64, the wheel is
# the thing to look at, not this check.
RUN set -eu; \
    SP=/usr/src/wyoming-glados/venv/lib/python3.12/site-packages; \
    { ls -d "$SP"/tensorrt_libs 2>/dev/null || true; \
      ls -d "$SP"/nvidia/*/lib 2>/dev/null || true; } \
         > /etc/ld.so.conf.d/wyoming-glados.conf; \
    ldconfig; \
    ldconfig -p | grep -q libnvinfer.so.10 \
      || { echo "libnvinfer not registered"; exit 1; }; \
    PROVIDER="$SP/onnxruntime/capi/libonnxruntime_providers_tensorrt.so"; \
    [ -f "$PROVIDER" ] \
      || { echo "TensorRT provider library missing at $PROVIDER"; exit 1; }; \
    MISSING="$(ldd "$PROVIDER" | grep 'not found' || true)"; \
    [ -z "$MISSING" ] \
      || { echo "provider has unresolved libraries:"; echo "$MISSING"; exit 1; }; \
    echo "TensorRT provider resolves OK on $(uname -m)"

WORKDIR /usr/src/wyoming-glados
COPY __main__.py download.py VERSION ./
COPY piper_runtime/ piper_runtime/
COPY server/ server/
COPY docker/run.sh /run.sh

# Both images share the large serving layers. Only preparation adds the
# ONNX graph inspector and native TensorRT compiler resources.
FROM base AS builder
COPY --from=dependencies /extras/ /usr/src/wyoming-glados/venv/lib/python3.12/site-packages/
RUN ldconfig
ENTRYPOINT ["python", "-m", "piper_runtime.build"]

FROM base AS runtime
EXPOSE 10201
ENTRYPOINT ["bash", "/run.sh", "--prepared-only"]
