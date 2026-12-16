# Deploying GLaDOS 2.3.0 on discrete NVIDIA GPUs

This guide covers the stable release. For the Rust development build see
[the current instructions](../README.md#run-the-development-build).

Use the same version, GPU, model directory and voice in both containers.
The first run downloads the published voice and builds FP32 engines. Allow
time for both image pulls and compilation. The server requires a verified
cache and never downloads or repairs a voice. A failed builder blocks startup.
The separate JetPack 6 image retains its existing startup path.

## Compose

Run from the checkout root with the NVIDIA Container Toolkit configured.
The [published](../docker/docker-compose.yaml) and
[2.3.0 source](https://github.com/Jonah-May-OSS/wyoming-glados/blob/2.3.0/docker/docker-compose-github.yaml) configurations use GPU 0,
the published glados voice, its default speaker p2 and port 10201. Set
`GPU_ID`, `VOICE_NAME`, `SPEAKER`, `GLADOS_MODELS` or `GLADOS_PORT` to override.
Relative bind paths are relative to the Compose file. The default remains
`docker/models`. For a source build use the source file with `up -d --build`.

```sh
export GLADOS_VERSION=2.3.0
docker compose -f docker/docker-compose.yaml pull
docker compose -f docker/docker-compose.yaml up -d
docker compose -f docker/docker-compose.yaml logs engine-builder wyoming-glados
```

Check for Prepared or Reusing, TensorRT first in the server provider list,
the intended speaker and the listening message. A server-only restart
reuses the mounted files. After changing the GPU or voice, stop the server
and repeat the full Compose startup, including the builder.

## Custom voices

**Use local mode before mounting a custom voice.** By default the builder
manages the selected basename and can replace local files with the published
voice. Set `VOICE_NAME` to the shared basename of the ONNX and ONNX JSON
files. Add `command: ["--local"]` to the Compose engine-builder service or
`args: ["--local"]` to the Kubernetes initContainer. For single-speaker
voices remove any explicit speaker override. Keep a backup outside the mount.

## Kubernetes

Adapt [the example](../examples/glados.yaml) to your runtime class, storage
class and GPU node selector. The example uses the NVIDIA runtime with device
0 visible to both containers on a dedicated GPU node. Use a GPU UUID for
a specific card on a multi-GPU node. With device-plugin scheduling ensure
the initContainer and server get the same physical GPU. Two separate GPU
requests alone do not guarantee this. The PVC persists across pod restarts.
Recreate strategy avoids serving while another pod prepares the same voice.

```sh
kubectl apply -f examples/glados.yaml
kubectl logs deployment/wyoming-glados -c engine-builder
kubectl rollout status deployment/wyoming-glados --timeout=10m
```

## Upgrade and rollback

Stop the old writer, save its configuration and snapshot its models directory
or PVC before updating. Pin both image references together. For 2.3.0 use
`captnspdr/wyoming-glados:2.3.0-builder` and `captnspdr/wyoming-glados:2.3.0`.
On upgrade from 2.2.0 the builder creates a new cache once. A later compatible
run checks the manifest and reuses the engines. If verification fails, stop
serving and rerun the builder with a writable mount. Check the GPU identity,
file permissions, voice selection and paired versions first.

To roll back to 2.2.0, stop both new services, restore the saved volume and
the old single-service configuration with a writable models mount, and pin
`captnspdr/wyoming-glados:2.2.0`. Remove the initContainer from a Kubernetes
rollback. Do not use the new two-service Compose file with an older tag.
Confirm the speaker and TensorRT provider in logs and request speech before
switching clients back.
