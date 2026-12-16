// The builder is the only consumer of ONNX Runtime. Keep its C API table and
// object lifetimes here, leaving cache policy and provider settings in Rust.
#include "onnxruntime_c_api.h"
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>

#ifndef ORT_SONAME
#define ORT_SONAME "libonnxruntime.so.1.32.0"
#endif

#define CHECK(call)                                                            \
  do {                                                                         \
    OrtStatus *error = api->call;                                              \
    if (error) {                                                               \
      fprintf(stderr, "ONNX Runtime: %s\n", api->GetErrorMessage(error));       \
      api->ReleaseStatus(error);                                               \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

int prepare_ort(const char *model, const char *const *keys,
                const char *const *values, size_t options, int64_t *ids,
                int64_t count, float *scales, int64_t speaker) {
  // Keep ORT and its provider libraries loaded for the lifetime of the CLI.
  void *lib = dlopen(ORT_SONAME, RTLD_NOW | RTLD_GLOBAL);
  if (!lib) {
    fprintf(stderr, "%s\n", dlerror());
    return 0;
  }
  const OrtApiBase *(*base)(void) = dlsym(lib, "OrtGetApiBase");
  const OrtApi *api = base ? base()->GetApi(ORT_API_VERSION) : NULL;
  if (!api) {
    fprintf(stderr, "Cannot load ORT API %d\n", ORT_API_VERSION);
    return 0;
  }

  OrtEnv *env = NULL;
  OrtSessionOptions *opt = NULL;
  OrtTensorRTProviderOptionsV2 *trt = NULL;
  OrtCUDAProviderOptionsV2 *cuda = NULL;
  OrtSession *session = NULL;
  OrtMemoryInfo *mem = NULL;
  OrtValue *inputs[4] = {NULL}, *audio = NULL;
  OrtTensorTypeAndShapeInfo *info = NULL;
  int voiced = 0;
  CHECK(CreateEnv(ORT_LOGGING_LEVEL_WARNING, "prepare", &env));
  CHECK(CreateSessionOptions(&opt));
  CHECK(CreateTensorRTProviderOptions(&trt));
  CHECK(UpdateTensorRTProviderOptions(trt, keys, values, options));
  CHECK(SessionOptionsAppendExecutionProvider_TensorRT_V2(opt, trt));
  // Range uses CUDA between the two TensorRT partitions.
  CHECK(CreateCUDAProviderOptions(&cuda));
  CHECK(SessionOptionsAppendExecutionProvider_CUDA_V2(opt, cuda));
  CHECK(CreateSession(env, model, opt, &session));
  CHECK(CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem));

  const char *names[] = {"input", "input_lengths", "scales", "sid"};
  const char *output = "output";
  int64_t dims[] = {1, count}, three = 3;
  CHECK(CreateTensorWithDataAsOrtValue(mem, ids, sizeof(*ids) * count, dims,
                                       2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                       &inputs[0]));
  CHECK(CreateTensorWithDataAsOrtValue(mem, &count, sizeof(count), dims, 1,
                                       ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                       &inputs[1]));
  CHECK(CreateTensorWithDataAsOrtValue(mem, scales, 3 * sizeof(*scales), &three,
                                       1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                       &inputs[2]));
  CHECK(CreateTensorWithDataAsOrtValue(mem, &speaker, sizeof(speaker), dims,
                                       1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                       &inputs[3]));
  CHECK(Run(session, NULL, names, (const OrtValue *const *)inputs, 4, &output,
            1, &audio));
  CHECK(GetTensorTypeAndShape(audio, &info));
  ONNXTensorElementDataType type;
  CHECK(GetTensorElementType(info, &type));
  if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    goto cleanup;
  size_t samples;
  float *pcm;
  CHECK(GetTensorShapeElementCount(info, &samples));
  CHECK(GetTensorMutableData(audio, (void **)&pcm));
  for (size_t i = 0; i < samples; ++i) {
    if (!isfinite(pcm[i])) {
      voiced = 0;
      break;
    }
    voiced |= fabsf(pcm[i]) > 0.001f;
  }
cleanup:
  api->ReleaseTensorTypeAndShapeInfo(info);
  api->ReleaseValue(audio);
  for (int i = 0; i < 4; ++i)
    api->ReleaseValue(inputs[i]);
  api->ReleaseMemoryInfo(mem);
  api->ReleaseSession(session);
  api->ReleaseCUDAProviderOptions(cuda);
  api->ReleaseTensorRTProviderOptions(trt);
  api->ReleaseSessionOptions(opt);
  api->ReleaseEnv(env);
  return voiced;
}
