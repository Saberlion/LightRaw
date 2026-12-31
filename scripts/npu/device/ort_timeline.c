#define _POSIX_C_SOURCE 200809L
/* ONNX Runtime CPU memory timeline for OHOS devices.
 *
 * usage: ort_timeline model.onnx profile_prefix threads in.bin shape [mem_pattern]
 *   shape: comma-separated dims of the single float32 input (e.g. 1,3,1024,1024),
 *          or `auto` to read the model's static input shape (in.bin must then
 *          hold exactly that many floats)
 *   mem_pattern: 1 to build the session with ORT's memory pattern (the app
 *                disables it for one-shot sessions; default 0)
 *   dtype:       f32 (default) or u8 - the element type of the input tensor
 *   opt_level:   ORT graph optimisation level 0..3 (default 3 = ORT_ENABLE_ALL,
 *                what the app uses) - to compare session-load cost
 *
 * Creates the session with the ORT profiler enabled and runs the model once
 * (cold). /proc/uptime stamps are printed around session creation and the run,
 * so RSS samples taken by the caller (scripts/npu/device/timeline_sample.sh)
 * can be aligned with the per-node events in `<profile_prefix>_<stamp>.json`.
 * The output tensor's stats are printed (NaN count, min / max / mean) and its
 * raw bytes written next to the profile as `<profile_prefix>.out.f32`.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "onnxruntime_c_api.h"

static const OrtApi *g;

static int64_t g_shape[8];
static int g_ndim;

static double uptime(void) {
    FILE *f = fopen("/proc/uptime", "r");
    if (!f) return -1.0;
    double v = -1.0;
    if (fscanf(f, "%lf", &v) != 1) v = -1.0;
    fclose(f);
    return v;
}

static long status_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    size_t n = strlen(key);
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, key, n) && sscanf(line + n, "%ld", &v) == 1) break;
    }
    fclose(f);
    return v;
}

static void stamp(const char *what) {
    printf(
        "%s uptime=%.3f hwm_kB=%ld rss_kB=%ld avail_kB=",
        what,
        uptime(),
        status_kb("VmHWM:"),
        status_kb("VmRSS:"));
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256];
    long v = -1;
    while (f && fgets(line, sizeof line, f)) {
        if (!strncmp(line, "MemAvailable:", 13) && sscanf(line + 13, "%ld", &v) == 1) break;
    }
    if (f) fclose(f);
    printf("%ld\n", v);
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 6 || argc > 9) {
        fprintf(stderr, "usage: %s model.onnx profile_prefix threads in.bin shape [mem_pattern] [dtype] [opt_level]\n", argv[0]);
        return 64;
    }
    const char *model = argv[1], *prefix = argv[2], *file = argv[4], *shs = argv[5];
    int threads = atoi(argv[3]);
    g = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!strcmp(shs, "auto")) {
        /* Read the static input shape before the session is profiled. */
        OrtEnv *probe_env = NULL;
        OrtSessionOptions *probe_opts = NULL;
        OrtSession *probe = NULL;
        g->CreateEnv(ORT_LOGGING_LEVEL_FATAL, "p", &probe_env);
        g->CreateSessionOptions(&probe_opts);
        g->SetIntraOpNumThreads(probe_opts, 1);
        OrtStatus *pst = g->CreateSession(probe_env, model, probe_opts, &probe);
        if (pst) {
            fprintf(stderr, "probe CreateSession: %s\n", g->GetErrorMessage(pst));
            return 2;
        }
        OrtTypeInfo *type = NULL;
        g->SessionGetInputTypeInfo(probe, 0, &type);
        const OrtTensorTypeAndShapeInfo *info = NULL;
        g->CastTypeInfoToTensorInfo(type, &info);
        size_t count = 0;
        g->GetDimensionsCount(info, &count);
        g_ndim = count > 8 ? 8 : (int)count;
        for (size_t j = 0; j < (size_t)g_ndim; j++) g->GetDimensions(info, g_shape, g_ndim);
        ONNXTensorElementDataType element = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        g->GetTensorElementType(info, &element);
        g->ReleaseTypeInfo(type);
        g->ReleaseSession(probe);
        if (element != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            fprintf(stderr, "input is not float32 (type %d)\n", element);
            return 2;
        }
        printf("INPUT shape");
        for (int j = 0; j < g_ndim; j++) {
            printf(" %lld", (long long)g_shape[j]);
            if (g_shape[j] <= 0) {
                fprintf(stderr, "\ninput has a dynamic dimension; pass the shape explicitly\n");
                return 2;
            }
        }
        printf("\n");
    }
    stamp("START");
    OrtEnv *env = NULL;
    g->CreateEnv(ORT_LOGGING_LEVEL_FATAL, "t", &env);
    OrtSessionOptions *opts = NULL;
    g->CreateSessionOptions(&opts);
    g->SetIntraOpNumThreads(opts, threads);
    int opt_level = argc == 9 ? atoi(argv[8]) : 3;
    g->SetSessionGraphOptimizationLevel(
        opts, opt_level == 0 ? ORT_DISABLE_ALL : opt_level == 1 ? ORT_ENABLE_BASIC : opt_level == 2 ? ORT_ENABLE_EXTENDED : ORT_ENABLE_ALL);
    if (argc >= 7 && atoi(argv[6]) == 1) {
        g->EnableMemPattern(opts);
        printf("MEM_PATTERN enabled\n");
    }
    g->EnableProfiling(opts, prefix);
    OrtSession *sess = NULL;
    OrtStatus *st = g->CreateSession(env, model, opts, &sess);
    if (st) {
        fprintf(stderr, "CreateSession: %s\n", g->GetErrorMessage(st));
        return 2;
    }
    stamp("SESSION_READY");

    int64_t shape[8];
    int ndim = 0;
    char buf[256];
    strncpy(buf, shs, 255);
    buf[255] = 0;
    if (g_ndim > 0) {
        ndim = g_ndim;
        for (int j = 0; j < ndim; j++) shape[j] = g_shape[j];
    } else {
        for (char *t = strtok(buf, ","); t && ndim < 8; t = strtok(NULL, ",")) shape[ndim++] = atoll(t);
    }
    int64_t numel = 1;
    for (int j = 0; j < ndim; j++) numel *= shape[j];
    int is_u8 = argc >= 8 && !strcmp(argv[7], "u8");
    size_t bytes = (size_t)numel * (is_u8 ? sizeof(uint8_t) : sizeof(float));
    float *data = malloc(bytes);
    FILE *f = fopen(file, "rb");
    if (!f || fread(data, 1, bytes, f) != bytes) {
        fprintf(stderr, "input %s read mismatch, want %zu bytes\n", file, bytes);
        return 4;
    }
    fclose(f);
    OrtMemoryInfo *mi = NULL;
    g->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi);
    OrtValue *in = NULL;
    g->CreateTensorWithDataAsOrtValue(
        mi, data, bytes, shape, ndim,
        is_u8 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in);
    OrtAllocator *alloc = NULL;
    g->GetAllocatorWithDefaultOptions(&alloc);
    char *in_name = NULL;
    g->SessionGetInputName(sess, 0, alloc, &in_name);
    char *out_name = NULL;
    g->SessionGetOutputName(sess, 0, alloc, &out_name);
    OrtValue *out = NULL;
    const char *out_names[1] = {out_name};
    const char *in_names[1] = {in_name};
    const OrtValue *ins[1] = {in};
    stamp("RUN_START");
    st = g->Run(sess, NULL, in_names, ins, 1, out_names, 1, &out);
    stamp("RUN_END");
    if (st) {
        fprintf(stderr, "Run: %s\n", g->GetErrorMessage(st));
        return 5;
    }
    float *od = NULL;
    g->GetTensorMutableData(out, (void **)&od);
    OrtTensorTypeAndShapeInfo *info = NULL;
    g->GetTensorTypeAndShape(out, &info);
    size_t out_numel = 0;
    g->GetTensorShapeElementCount(info, &out_numel);
    double mn = INFINITY, mx = -INFINITY, sum = 0.0;
    long nan_count = 0;
    for (size_t i = 0; i < out_numel; i++) {
        float v = od[i];
        if (isnan(v)) { nan_count++; continue; }
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
    }
    char path[4096];
    snprintf(path, sizeof path, "%s.out.f32", prefix);
    FILE *of = fopen(path, "wb");
    if (of) { fwrite(od, sizeof(float), out_numel, of); fclose(of); }
    printf("OUTPUT n=%lld nan=%ld min=%.6f max=%.6f mean=%.6f threads=%d\n",
           (long long)out_numel, nan_count, mn, mx, sum / (double)out_numel, threads);
    /* The session owns the profiler once created; releasing it flushes the
     * JSON (exit() would not run that destructor). */
    g->ReleaseSession(sess);
    stamp("PROFILE_FLUSHED");
    return 0;
}
