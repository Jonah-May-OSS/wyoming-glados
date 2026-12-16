#include "onnxruntime_c_api.h"
#include <dlfcn.h>
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define OK(x)                                                                  \
  do {                                                                         \
    OrtStatus *e = a->x;                                                       \
    if (e) {                                                                   \
      fprintf(stderr, "%s\n", a->GetErrorMessage(e));                          \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)
static const OrtApi *a;
static OrtSession *s;
static OrtMemoryInfo *mem;
static FILE *f;
void setup(void) {
  void *lib = dlopen("libonnxruntime.so.1.32.0", RTLD_NOW | RTLD_GLOBAL);
  if (!lib) {
    fprintf(stderr, "%s\n", dlerror());
    exit(1);
  }
  const OrtApiBase *(*base)(void) = dlsym(lib, "OrtGetApiBase");
  if (!base)
    exit(1);
  a = base()->GetApi(ORT_API_VERSION);
  if (!a)
    exit(1);
  OrtEnv *env;
  OK(CreateEnv(ORT_LOGGING_LEVEL_WARNING, "probe", &env));
  OrtSessionOptions *opt;
  OK(CreateSessionOptions(&opt));
  OrtTensorRTProviderOptionsV2 *trt;
  OK(CreateTensorRTProviderOptions(&trt));
  f = fopen("/tmp/opts", "r");
  if (!f)
    exit(1);
  char k[32][128], v[32][4096];
  const char *keys[32], *vals[32];
  int n = 0;
  while (n < 32 && fscanf(f, "%127s %4095s", k[n], v[n]) == 2) {
    keys[n] = k[n];
    vals[n] = v[n];
    n++;
  }
  fclose(f);
  OK(UpdateTensorRTProviderOptions(trt, keys, vals, n));
  OK(SessionOptionsAppendExecutionProvider_TensorRT_V2(opt, trt));
  OrtCUDAProviderOptionsV2 *cu;
  OK(CreateCUDAProviderOptions(&cu));
  OK(SessionOptionsAppendExecutionProvider_CUDA_V2(opt, cu));
  if (getenv("PROBE_PROFILE")) {
    OK(EnableProfiling(opt, "/tmp/ort-check"));
  }
  OK(CreateSession(env, "/data/glados.onnx", opt, &s));
  OK(CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem));
  f = fopen("/tmp/inputs", "rb");
  if (!f)
    exit(1);
}
void one(void) {
  int64_t n, ids[512], len, sid;
  float scales[3];
  if (!fread(&n, 8, 1, f)) {
    rewind(f);
    if (!fread(&n, 8, 1, f))
      exit(3);
  }
  if (n < 1 || n > 512 || fread(ids, 8, n, f) != n || !fread(&len, 8, 1, f) ||
      fread(scales, 4, 3, f) != 3 || !fread(&sid, 8, 1, f) || sid != 2)
    exit(3);
  int64_t dims[] = {1, n}, three = 3;
  const char *inputs[] = {"input", "input_lengths", "scales", "sid"},
             *out = "output";
  OrtValue *x[4], *o = NULL;
  OK(CreateTensorWithDataAsOrtValue(
      mem, ids, 8 * n, dims, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &x[0]));
  OK(CreateTensorWithDataAsOrtValue(
      mem, &len, 8, dims, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &x[1]));
  OK(CreateTensorWithDataAsOrtValue(
      mem, scales, 12, &three, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &x[2]));
  OK(CreateTensorWithDataAsOrtValue(
      mem, &sid, 8, dims, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &x[3]));
  OK(Run(s, NULL, inputs, (const OrtValue *const *)x, 4, &out, 1, &o));
  OrtTensorTypeAndShapeInfo *info;
  OK(GetTensorTypeAndShape(o, &info));
  size_t count;
  OK(GetTensorShapeElementCount(info, &count));
  float *p;
  OK(GetTensorMutableData(o, (void **)&p));
  int voiced = 0;
  for (size_t j = 0; j < count; j++) {
    if (!isfinite(p[j]))
      exit(4);
    if (fabs(p[j]) > .001)
      voiced = 1;
  }
  if (!voiced)
    exit(5);
  a->ReleaseTensorTypeAndShapeInfo(info);
  a->ReleaseValue(o);
  for (int j = 0; j < 4; j++)
    a->ReleaseValue(x[j]);
}

void finish(void) {
  if (getenv("PROBE_PROFILE")) {
    OrtAllocator *alloc;
    char *path;
    OK(GetAllocatorWithDefaultOptions(&alloc));
    OK(SessionEndProfiling(s, alloc, &path));
    fprintf(stderr, "profile %s\n", path);
  }
  malloc_trim(0);
}
