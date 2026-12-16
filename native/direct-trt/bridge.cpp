// Thin TensorRT 10 adapter for the two published GLaDOS partitions.
// Only load trusted, verified local plans. The caller serializes all calls.
#include <NvInferRuntime.h>
#include <algorithm>
#include <cstdio>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

using namespace nvinfer1;
namespace {
constexpr char lengthName[] = "/Cast_1_output_0";
constexpr char rangeName[] = "/Range_output_0";
struct Log : ILogger {
  void log(Severity s, const char *msg) noexcept override {
    if (s <= Severity::kERROR)
      std::fprintf(stderr, "%s\n", msg);
  }
};
Log logger;

void require(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}
void check(cudaError_t code) {
  if (code != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(code));
}
struct Buffer {
  void *ptr = nullptr;
  size_t capacity = 0;
  Buffer() = default;
  Buffer(const Buffer &) = delete;
  ~Buffer() {
    if (ptr)
      cudaFree(ptr);
  }
  void reserve(size_t n) {
    if (capacity >= n)
      return;
    void *next = nullptr;
    check(cudaMalloc(&next, n));
    if (ptr)
      cudaFree(ptr);
    ptr = next;
    capacity = n;
  }
};

size_t bytes(Dims d, DataType type) {
  require(d.nbDims >= 0 &&
              (type == DataType::kFLOAT || type == DataType::kINT64),
          "unexpected tensor type or rank");
  size_t n = type == DataType::kFLOAT ? 4 : 8;
  for (int i = 0; i < d.nbDims; i++) {
    require(d.d[i] > 0 && static_cast<size_t>(d.d[i]) <= (1 << 26) / n, "invalid tensor extent");
    n *= d.d[i];
  }
  return n;
}

struct Pair {
  std::unique_ptr<IRuntime> runtime;
  std::unique_ptr<ICudaEngine> engines[2];
  std::unordered_map<std::string, Buffer> buffers;
  std::unique_ptr<IExecutionContext> contexts[2];
  cudaStream_t stream = nullptr;
  explicit Pair(const int64_t *range, size_t count) {
    static void *lib = dlopen("libnvinfer.so.10", RTLD_NOW | RTLD_LOCAL);
    require(lib != nullptr, "missing libnvinfer.so.10");
    auto create = reinterpret_cast<decltype(&createInferRuntime_INTERNAL)>(
        dlsym(lib, "createInferRuntime_INTERNAL"));
    require(create != nullptr, "missing TensorRT runtime factory");
    runtime.reset(
        static_cast<IRuntime *>(create(&logger, NV_TENSORRT_VERSION)));
    require(runtime != nullptr, "cannot create runtime");
    buffers[rangeName].reserve(count * sizeof(int64_t));
    check(cudaMemcpy(buffers.at(rangeName).ptr, range, count * 8,
                     cudaMemcpyHostToDevice));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  ~Pair() {
    cudaStreamSynchronize(stream);
    contexts[1].reset();
    contexts[0].reset();
    cudaStreamDestroy(stream);
  }

  void load(int index, const void *data, size_t size) {
    auto &e = engines[index];
    e.reset(runtime->deserializeCudaEngine(data, size));
    require(e != nullptr, "engine deserialization failed");
    contexts[index].reset(e->createExecutionContext());
    require(contexts[index] != nullptr, "context creation failed");
    for (int i = 0; i < e->getNbIOTensors(); i++) {
      auto name = e->getIOTensorName(i);
      require(e->getTensorLocation(name) == TensorLocation::kDEVICE &&
                  e->getTensorFormat(name) == TensorFormat::kLINEAR,
              "unsupported tensor layout");
      if (index == 1 && e->getTensorIOMode(name) == TensorIOMode::kINPUT &&
          std::string(name) != rangeName) {
        require(engines[0]->getTensorIOMode(name) == TensorIOMode::kOUTPUT &&
                    engines[0]->getTensorDataType(name) ==
                        e->getTensorDataType(name),
                "incompatible partitions");
      }
    }
  }
  void bind(int index) {
    auto &e = *engines[index];
    auto &c = *contexts[index];
    for (int i = 0; i < e.getNbIOTensors(); i++) {
      auto name = e.getIOTensorName(i);
      auto size = bytes(c.getTensorShape(name), e.getTensorDataType(name));
      if (e.getTensorIOMode(name) == TensorIOMode::kOUTPUT)
        buffers[name].reserve(size);
      auto &b = buffers.at(name);
      require(b.capacity >= size && c.setTensorAddress(name, b.ptr),
              "invalid binding");
    }
  }
  void upload(const char *name, const void *src, size_t n) {
    auto &b = buffers[name];
    b.reserve(n);
    require(bytes(contexts[0]->getTensorShape(name),
                  engines[0]->getTensorDataType(name)) == n,
            "invalid input size");
    check(cudaMemcpyAsync(b.ptr, src, n, cudaMemcpyHostToDevice, stream));
  }
  void first(const int64_t *ids, int32_t n, const int64_t *len,
             const float *scales, const int64_t *sid, int64_t *frames) {
    auto &c = *contexts[0];
    require(c.setInputShape("input", Dims2{1, n}), "invalid phoneme count");
    upload("input", ids, 8 * n);
    upload("input_lengths", len, 8);
    upload("scales", scales, 12);
    upload("sid", sid, 8);
    bind(0);
    require(c.enqueueV3(stream), "first partition failed");
    require(buffers.at(lengthName).capacity == 8 &&
                engines[0]->getTensorDataType(lengthName) == DataType::kINT64,
            "invalid length output");
    check(cudaMemcpyAsync(frames, buffers.at(lengthName).ptr, 8,
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
  }
  size_t second(int frames, float *out, size_t capacity) {
    auto &e = *engines[1];
    auto &c = *contexts[1];
    for (int i = 0; i < e.getNbIOTensors(); i++) {
      auto name = e.getIOTensorName(i);
      if (e.getTensorIOMode(name) != TensorIOMode::kINPUT)
        continue;
      Dims d{};
      if (std::string(name) == rangeName) {
        d.nbDims = 1;
        d.d[0] = frames;
      } else {
        d = contexts[0]->getTensorShape(name);
      }
      require(c.setInputShape(name, d), "incompatible intermediate shape");
    }
    bind(1);
    require(e.getTensorDataType("output") == DataType::kFLOAT,
            "expected FP32 audio");
    auto size = bytes(c.getTensorShape("output"), DataType::kFLOAT);
    require(size / 4 <= capacity, "waveform exceeds output capacity");
    require(c.enqueueV3(stream), "second partition failed");
    check(cudaMemcpyAsync(out, buffers.at("output").ptr, size,
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return size / 4;
  }
};
template <class F> bool guard(Pair *p, F call) noexcept {
  try {
    call();
    return true;
  } catch (const std::exception &e) {
    if (p)
      cudaStreamSynchronize(p->stream);
    std::fprintf(stderr, "direct-trt: %s\n", e.what());
    return false;
  }
}
} // namespace
extern "C" {
bool gpu_name(char *out, size_t capacity) noexcept {
  cudaDeviceProp gpu{};
  if (cudaGetDeviceProperties(&gpu, 0) != cudaSuccess)
    return false;
  int n = std::snprintf(out, capacity, "%s (sm%d%d)", gpu.name, gpu.major, gpu.minor);
  return n > 0 && static_cast<size_t>(n) < capacity;
}
Pair *open_pair(const int64_t *range, size_t count) noexcept {
  Pair *p = nullptr;
  guard(nullptr, [&] { p = new Pair(range, count); });
  return p;
}
bool load_plan(Pair *p, int index, const void *data, size_t size) noexcept {
  return guard(p, [&] { p->load(index, data, size); });
}
bool predict(Pair *p, const int64_t *ids, int n, const int64_t *len,
             const float *scales, const int64_t *sid,
             int64_t *frames) noexcept {
  return guard(p, [&] { p->first(ids, n, len, scales, sid, frames); });
}
bool synthesize(Pair *p, int frames, float *out, size_t capacity,
                size_t *count) noexcept {
  return guard(p, [&] { *count = p->second(frames, out, capacity); });
}
void close_pair(Pair *p) noexcept { delete p; }
}
