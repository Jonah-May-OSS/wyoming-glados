# GLaDOS serving costs

## Installed and mapped libraries

On glados-02 (RTX 3050), run the 2.2.0 amd64 image from the [baseline](baseline.md)
with the source at 5c80abe. Prepare the default p2 voice, launch with
`--prepared-only --streaming` and run `python script/benchmark.py --capture samples`.
After all 30 responses, intersect absolute paths in `/proc/<server-pid>/maps`
with regular files under each site-packages directory. Sum file lengths once
per path, excluding symlinks. The mapped column counts entire backing files,
including pages the process never touched. Server RSS was 1,281 MiB.

| Directory | Installed MiB | Mapped files MiB |
| --- | ---: | ---: |
| tensorrt_libs | 2,493.1 | 679.4 |
| nvidia/cu13 | 945.1 | 816.1 |
| nvidia/cudnn | 833.8 | 142.4 |
| onnxruntime | 341.9 | 304.6 |
| onnx | 22.1 | 0 |

The prepared process mapped libnvinfer, its plugin and the ONNX parser,
cuBLAS, cuBLASLt, CUDA runtime, cuRAND, NVRTC, cuDNN and cuDNN graph.
Check both provider shared objects with `ldd` as well. The CUDA provider
links cuRAND and cuBLAS, and the TensorRT provider links libnvinfer.so.10,
libnvonnxparser.so.10 and cuDNN. Keep libraries needed by other shapes or
fallback paths even if the sample did not load them.

In a separate disposable pod, withhold the eight TensorRT builder resource
files and their eight symlinks before starting an unprivileged prepared server.
TensorRT remained first, p2 loaded in about 2 s and 30/30 audio format and
streaming checks passed. Exclude these files only from a prepared server
image. The builder still needs them. Verify compressed size in Phase 4.
