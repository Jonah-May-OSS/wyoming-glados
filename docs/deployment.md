# Deploying GLaDOS 3.0.0 on discrete NVIDIA GPUs

The Rust server runs TensorRT directly. Both images are Python-free.
For the previous pair see the [2.3.0 guide](https://github.com/Jonah-May-OSS/wyoming-glados/blob/2.3.0/docs/deployment.md).

Use the same version, GPU, model directory and voice in both containers.
The first run downloads the published voice and builds FP32 engines. Allow
time for both image pulls and compilation. The server requires a verified
cache and never downloads or repairs a voice. A failed builder blocks startup.
The separate JetPack 6 image retains its existing startup path.

## Compose

Run from the checkout root with the NVIDIA Container Toolkit configured.
The [published](../docker/docker-compose.yaml) and
[source](../docker/docker-compose-github.yaml) configurations use GPU 0,
the published glados voice, its default speaker p2 and port 10201. Set
`GPU_ID`, `VOICE_NAME`, `SPEAKER`, `GLADOS_MODELS` or `GLADOS_PORT` to override.
Relative bind paths are relative to the Compose file. The default remains
`docker/models`. For a source build use the source file with `up -d --build`.

```sh
export GLADOS_VERSION=3.0.0
docker compose -f docker/docker-compose.yaml pull
docker compose -f docker/docker-compose.yaml up -d
docker compose -f docker/docker-compose.yaml logs engine-builder wyoming-glados
```

Check the builder log for `Prepared` or `Reusing`, then verify the server
logs `Loading verified plans`, the intended speaker ID and the listening
message. A server-only restart reuses the mounted files. After changing the GPU or voice, stop the server
and repeat the full Compose startup, including the builder.

## Custom voices

**Use local mode before mounting a custom voice.** By default the builder
manages the selected basename and can replace local files with the published
voice. Set `VOICE_NAME` to the shared basename of the ONNX and ONNX JSON
files. Add `command: ["--local"]` to the Compose engine-builder service or
`args: ["--local"]` to the Kubernetes initContainer. For single-speaker
voices remove any explicit speaker override. Keep a backup outside the mount.
Only the released four-speaker graph has been validated with this runtime.

## Migrating a single-container installation

A server-only deployment tracking `latest` can restart with a
`missing prepared cache` error. Keep the Service and existing models volume.
Update the workload template, so the next pod also runs preparation.

1. Stop the old writer and back up the volume. Check that it contains both
   `glados_ep1700.onnx` and `glados_ep1700.onnx.json` if that is your voice.
   Substitute your own basename below.
2. Set `VOICE_NAME=glados_ep1700` on **both** containers. Keep the same
   speaker selection and GPU. Omit `SPEAKER` to use the config's default.
3. Add `captnspdr/wyoming-glados:3.0.0-builder` as an initContainer with
   `args: ["--local"]` and the existing volume writable at `/usr/src/models`.
   In Compose use `command: ["--local"]` under `engine-builder`. Setting the
   voice name alone does not disable downloads.
4. Pin the server to `captnspdr/wyoming-glados:3.0.0`. Mount the same path
   read-only. Keep the port and probes on the server. Use `Recreate` for a
   single-writer PVC. Update both tags together in any deployment automation.
5. Verify the initContainer exits successfully and the server loads the
   expected voice. Check readiness and request speech through the Service.
   If startup fails, inspect the builder logs before changing any files.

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
or PVC before updating. Pin both image references together. For 3.0.0 use
`captnspdr/wyoming-glados:3.0.0-builder` and `captnspdr/wyoming-glados:3.0.0`.
On upgrade from 2.3.0 the builder verifies and reuses compatible plans.
If verification fails, stop serving and rerun the builder with a writable mount. Check the GPU identity,
file permissions, voice selection and paired versions first.

To roll back, stop both services and set `GLADOS_VERSION=2.3.0` in Compose.
For Kubernetes, restore `2.3.0-builder` on the initContainer and `2.3.0` on
the server. Restore the saved models if necessary. Confirm the speaker and
request speech before switching clients back.
