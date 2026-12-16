# syntax=docker/dockerfile:1
# Extract only native NVIDIA and ORT libraries from the last verified multi-arch build.
# No interpreter or package manager from that image runs or ships in either target.
FROM captnspdr/wyoming-glados:2.3.0-builder@sha256:2866d71de6a678a6e01c9e2a1838b61b1d3824819b3b88659ff76ae54f5bbcc0 AS vendor

# The revision, dictionary fix and build options used by Piper 1.9.2.
FROM debian:bookworm-slim AS espeak
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates cmake curl g++ libsonic-dev make \
    && rm -rf /var/lib/apt/lists/*
ARG ESPEAK_REV=724808c5a83f9ef95fdd0db886ba7ba537ff224a
ARG ESPEAK_SHA256=7d8ebd78201923a443245362a928999977d1721c3eeba596eafc6ea8db7e243c
WORKDIR /src/espeak
RUN curl -fsSL --retry 3 "https://codeload.github.com/espeak-ng/espeak-ng/tar.gz/${ESPEAK_REV}" -o /tmp/espeak.tar.gz \
    && echo "${ESPEAK_SHA256}  /tmp/espeak.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/espeak.tar.gz --strip-components=1 \
    && sed -i -E '/^  ipa (tS|dZ|S|N|X)$/d' phsource/ph_kyrgyz \
    && cmake -S . -B /build -DCMAKE_INSTALL_PREFIX=/opt/espeak \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DENABLE_TESTS=OFF \
        -DUSE_ASYNC=OFF -DUSE_MBROLA=OFF -DUSE_LIBSONIC=OFF -DUSE_LIBPCAUDIO=OFF \
        -DUSE_KLATT=OFF -DUSE_SPEECHPLAYER=OFF -DEXTRA_cmn=ON -DEXTRA_ru=ON \
    && cmake --build /build --parallel 4 \
    && cmake --install /build

FROM rust:1.100-slim-bookworm AS rust
FROM espeak AS toolchain
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
ARG TARGETARCH
WORKDIR /src
ARG TRT_REV=d0faf303ba766f20cd9fd8c413a112fc2e5a397b
ARG ORT_REV=fab30a46491a40f5e4c968b80e8a59acbbb91b53
RUN set -eu; mkdir /headers; cd /headers; \
    for h in NvInfer NvInferImpl NvInferLegacyDims NvInferPluginBase NvInferPluginUtils NvInferRuntime NvInferRuntimeBase NvInferRuntimeCommon NvInferRuntimePlugin NvInferVersion; do \
        curl -fsSL --retry 4 "https://raw.githubusercontent.com/NVIDIA/TensorRT/$TRT_REV/include/$h.h" -o "$h.h"; \
    done; \
    if [ "$TARGETARCH" = arm64 ]; then ORT_REV=v1.29.0; fi; \
    for h in onnxruntime_c_api onnxruntime_ep_c_api; do \
        curl -fsSL --retry 4 "https://raw.githubusercontent.com/microsoft/onnxruntime/$ORT_REV/include/onnxruntime/core/session/$h.h" -o "$h.h"; \
    done; \
    if grep -q 'include.*onnxruntime_error_code.h' onnxruntime*.h; then \
        curl -fsSL --retry 4 "https://raw.githubusercontent.com/microsoft/onnxruntime/$ORT_REV/include/onnxruntime/core/session/onnxruntime_error_code.h" -o onnxruntime_error_code.h; \
    fi
ARG SP=/usr/src/wyoming-glados/venv/lib/python3.12/site-packages
COPY --from=vendor ${SP}/nvidia/cu13/include/ /headers/
COPY --from=vendor ${SP}/nvidia/cu13/lib/libcudart.so.13 /native/libcudart.so.13
RUN set -eu; cd /native; ln -s libcudart.so.13 libcudart.so; \
    case "$TARGETARCH" in \
    amd64) wheel=d6/eb/db40d4c8f8c0fa60a142cbfaafee650ca2bdc714e7bce065d60dabfcea49/nvidia_cuda_crt-13.5.79-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl; checksum=3f0bb34086652b99925eba59087b095fd10d5f9569c25bcb73e666ba4ebebb94;; \
    arm64) wheel=d7/96/97dafd9bcd88a84c87a74864c680341df12bf754ea6e99ea55053fe93eb3/nvidia_cuda_crt-13.5.79-py3-none-manylinux2014_aarch64.manylinux_2_17_aarch64.whl; checksum=48b30da5298f3f937e6b889397d1f2d2755af2eefedfb8550eab02b35da97056;; \
    *) exit 1;; esac; \
    curl -fsSL --retry 4 "https://files.pythonhosted.org/packages/$wheel" -o crt.zip; \
    echo "$checksum  crt.zip" | sha256sum -c -; cmake -E tar xf crt.zip; cp -r nvidia/cu13/include/crt /headers/
RUN cp -a /opt/espeak/lib/libespeak-ng.so* /native/
ENV LD_LIBRARY_PATH=/native LIBRARY_PATH=/native GLADOS_INCLUDE=/headers
COPY native/glados/Cargo.* ./
RUN mkdir -p src && touch src/main.rs && cargo fetch --locked
FROM toolchain AS compile
COPY VERSION /VERSION
COPY native/glados/ ./
RUN --mount=type=cache,target=/src/target cargo build --locked --release \
    && cp target/release/glados-native target/release/prepare target/release/benchmark /usr/local/bin/
FROM compile AS tests
RUN rustup component add clippy rustfmt
RUN --mount=type=cache,target=/src/target cargo fmt --check \
    && cargo clippy --locked --all-targets -- -D warnings \
    && cargo test --locked

FROM debian:bookworm-slim AS base
# Debian includes a Python pretty-printer for GDB with libstdc++.
RUN rm -f /usr/share/gdb/auto-load/usr/lib/*/libstdc++*.py && rm -rf /usr/share/gcc/python

FROM base AS common
ARG SP=/usr/src/wyoming-glados/venv/lib/python3.12/site-packages
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility LD_LIBRARY_PATH=/opt/glados/lib
COPY --from=espeak /opt/espeak/share/espeak-ng-data/ /opt/espeak/share/espeak-ng-data/
COPY --from=espeak /opt/espeak/lib/libespeak-ng.so.1.* /opt/glados/lib/
COPY --from=espeak /usr/lib/*-linux-gnu/libgomp.so.1.* /opt/glados/lib/
COPY --from=vendor ${SP}/tensorrt_libs/libnvinfer.so.10 ${SP}/nvidia/cu13/lib/libcudart.so.13 /opt/glados/lib/
RUN ldconfig /opt/glados/lib && ! command -v python && ! command -v python3

FROM common AS builder
COPY --from=espeak /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/
COPY --from=vendor ${SP}/onnxruntime/capi/lib*.so* ${SP}/tensorrt_libs/libnvinfer_builder_resource* \
    ${SP}/tensorrt_libs/libnvinfer_plugin.so* ${SP}/tensorrt_libs/libnvonnxparser.so* \
    ${SP}/nvidia/cu13/lib/libcublas* ${SP}/nvidia/cu13/lib/libcurand* ${SP}/nvidia/cu13/lib/libnv* \
    ${SP}/nvidia/cudnn/lib/libcudnn*.so* /opt/glados/lib/
COPY --from=compile /usr/local/bin/prepare /usr/local/bin/
RUN ldconfig /opt/glados/lib && prepare --help
ENTRYPOINT ["/usr/local/bin/prepare"]

FROM base AS benchmark
COPY --from=compile /usr/local/bin/benchmark /usr/local/bin/
ENTRYPOINT ["/usr/local/bin/benchmark"]

FROM common AS runtime
COPY --from=compile /usr/local/bin/glados-native /usr/local/bin/
RUN glados-native --help
EXPOSE 10201
ENTRYPOINT ["/usr/local/bin/glados-native"]
