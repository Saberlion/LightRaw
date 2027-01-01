#define _POSIX_C_SOURCE 200809L
/* Multi-input / all-output ONNX Runtime CPU benchmark for OHOS devices.
 *
 * usage: ort_bench model.onnx out_prefix threads iters nin [file dtype shape]...
 *   dtype: f32 | f16 | i32 | i64 | u8 | b      shape: comma-separated dims
 * Runs the model `iters` times after one warm-up, prints the median / best /
 * worst wall time and writes every output of the last run to
 * `<out_prefix>.<index>.bin` (raw tensor bytes).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "onnxruntime_c_api.h"

static const OrtApi *g;

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

typedef struct {
    void *data;
    size_t bytes;
    int64_t shape[16];
    int ndim;
    ONNXTensorElementDataType dt;
    size_t esz;
    OrtValue *val;
    char *name;
} In;

int main(int argc, char **argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s model out.bin threads iters nin [file dtype shape]...\n", argv[0]); return 64; }
    const char *model = argv[1], *outpath = argv[2];
    int threads = atoi(argv[3]), iters = atoi(argv[4]), nin = atoi(argv[5]);
    if (nin > 16 || argc != 6 + nin * 3) { fprintf(stderr, "bad argument count\n"); return 64; }
    g = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv *env = NULL; g->CreateEnv(ORT_LOGGING_LEVEL_FATAL, "b", &env);
    OrtSessionOptions *opts = NULL; g->CreateSessionOptions(&opts);
    g->SetIntraOpNumThreads(opts, threads); g->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_BASIC);
    /* Memory-saving: no arena pre-allocation, no mem pattern, sequential execution.
     * Keeps peak RSS low for large models (SDXL UNet q8 ~2.45 GiB) on phone RAM. */
    g->DisableCpuMemArena(opts); g->DisableMemPattern(opts);
    g->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
    OrtSession *sess = NULL; OrtStatus *st = g->CreateSession(env, model, opts, &sess);
    if (st) { fprintf(stderr, "CreateSession: %s\n", g->GetErrorMessage(st)); return 2; }
    OrtAllocator *alloc = NULL; g->GetAllocatorWithDefaultOptions(&alloc);
    OrtMemoryInfo *mi = NULL; g->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi);
    In ins[16]; const char *in_names[16];
    for (int i = 0; i < nin; i++) {
        const char *file = argv[6 + i * 3], *dtype = argv[7 + i * 3], *shs = argv[8 + i * 3];
        In *x = &ins[i]; x->ndim = 0; char buf[256]; strncpy(buf, shs, 255); buf[255] = 0;
        char *t = strtok(buf, ","); while (t && x->ndim < 16) { x->shape[x->ndim++] = atoll(t); t = strtok(NULL, ","); }
        int64_t numel = 1; for (int j = 0; j < x->ndim; j++) numel *= x->shape[j];
        if (!strcmp(dtype, "f32")) { x->dt = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; x->esz = 4; }
        else if (!strcmp(dtype, "f16")) { x->dt = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16; x->esz = 2; }
        else if (!strcmp(dtype, "i32")) { x->dt = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32; x->esz = 4; }
        else if (!strcmp(dtype, "u8")) { x->dt = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8; x->esz = 1; }
        else if (!strcmp(dtype, "b")) { x->dt = ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL; x->esz = 1; }
        else { x->dt = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64; x->esz = 8; }
        x->bytes = (size_t)numel * x->esz; x->data = malloc(x->bytes);
        FILE *f = fopen(file, "rb"); if (!f) { perror(file); return 4; }
        if (fread(x->data, 1, x->bytes, f) != x->bytes) { fprintf(stderr, "%s read mismatch want %zu\n", file, x->bytes); return 4; }
        fclose(f);
        g->CreateTensorWithDataAsOrtValue(mi, x->data, x->bytes, x->shape, x->ndim, x->dt, &x->val);
        g->SessionGetInputName(sess, i, alloc, &x->name); in_names[i] = x->name;
    }
    size_t nout = 0; g->SessionGetOutputCount(sess, &nout);
    char *out_names[16]; for (size_t i = 0; i < nout && i < 16; i++) g->SessionGetOutputName(sess, i, alloc, &out_names[i]);
    const OrtValue *in_vals[16]; for (int i = 0; i < nin; i++) in_vals[i] = ins[i].val;
    OrtValue *out_vals[16] = {0};
    st = g->Run(sess, NULL, in_names, in_vals, nin, (const char *const *)out_names, (size_t)(nout < 16 ? nout : 16), out_vals);
    if (st) { fprintf(stderr, "Run warmup: %s\n", g->GetErrorMessage(st)); return 5; }
    for (int k = 0; k < 16; k++) if (out_vals[k]) { g->ReleaseValue(out_vals[k]); out_vals[k] = NULL; }
    double *ts = malloc(sizeof(double) * iters);
    for (int i = 0; i < iters; i++) {
        double t0 = now_ms();
        st = g->Run(sess, NULL, in_names, in_vals, nin, (const char *const *)out_names, (size_t)(nout < 16 ? nout : 16), out_vals);
        ts[i] = now_ms() - t0;
        if (st) { fprintf(stderr, "Run: %s\n", g->GetErrorMessage(st)); return 5; }
        if (i == iters - 1) {
            for (size_t k = 0; k < nout; k++) {
                OrtValue *o = NULL; o = out_vals[k];
                void *od = NULL; g->GetTensorMutableData(o, &od);
                OrtTensorTypeAndShapeInfo *info = NULL; g->GetTensorTypeAndShape(o, &info);
                size_t onum = 0; g->GetTensorShapeElementCount(info, &onum);
                ONNXTensorElementDataType odt; g->GetTensorElementType(info, &odt);
                size_t oesz = 4;
                if (odt == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) oesz = 2;
                else if (odt == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || odt == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) oesz = 8;
                else if (odt == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 || odt == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL || odt == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) oesz = 1;
                char path[4096]; snprintf(path, sizeof path, "%s.%zu.bin", outpath, k);
                FILE *of = fopen(path, "wb"); if (of) { fwrite(od, oesz, onum, of); fclose(of); }
                g->ReleaseTensorTypeAndShapeInfo(info);
            }
        }
        for (int k = 0; k < 16; k++) if (out_vals[k]) { g->ReleaseValue(out_vals[k]); out_vals[k] = NULL; }
    }
    qsort(ts, iters, sizeof(double), cmpd);
    printf("CPU ORT threads=%d iters=%d median=%.3f ms best=%.3f ms worst=%.3f ms\n", threads, iters, ts[iters / 2], ts[0], ts[iters - 1]);
    return 0;
}
