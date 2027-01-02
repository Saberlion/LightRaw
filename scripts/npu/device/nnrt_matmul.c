/* NNRt online fp16 MatMul micro-benchmark and numeric probe for Mate 80.
 * Builds C[M,N] = A[M,K] * B[K,N] with A as runtime input and B as a constant,
 * using a real UNet linear shape by default. Compares the first outputs against
 * an fp32 host reference and reports RunSync timings.
 * usage: nnrt_matmul [M K N iters]   (default 2304 640 1920 3)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include <time.h>
#include <neural_network_runtime/neural_network_runtime.h>
#include <neural_network_runtime/neural_network_core.h>

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static float f16_to_f32(unsigned short h) { __fp16 v; memcpy(&v, &h, 2); return (float)v; }
static unsigned short f32_to_f16(float f) { __fp16 v = (__fp16)f; unsigned short h; memcpy(&h, &v, 2); return h; }
static NN_TensorDesc *make_desc(const char *name, int32_t d0, int32_t d1) {
    NN_TensorDesc *d = OH_NNTensorDesc_Create(); int32_t shape[2] = {d0, d1};
    OH_NNTensorDesc_SetName(d, name); OH_NNTensorDesc_SetDataType(d, OH_NN_FLOAT16);
    OH_NNTensorDesc_SetShape(d, shape, 2); OH_NNTensorDesc_SetFormat(d, OH_NN_FORMAT_ND);
    return d;
}
static NN_TensorDesc *make_param_desc(const char *name) {
    NN_TensorDesc *d = OH_NNTensorDesc_Create(); int32_t shape[1] = {1};
    OH_NNTensorDesc_SetName(d, name); OH_NNTensorDesc_SetShape(d, shape, 1);
    OH_NNTensorDesc_SetFormat(d, OH_NN_FORMAT_ND);
    return d;
}

int main(int argc, char **argv) {
    int M = argc > 1 ? atoi(argv[1]) : 2304, K = argc > 2 ? atoi(argv[2]) : 640;
    int N = argc > 3 ? atoi(argv[3]) : 1920, iters = argc > 4 ? atoi(argv[4]) : 3;
    if (M <= 0 || K <= 0 || N <= 0 || iters <= 0) return 64;
    const size_t *ids = NULL; uint32_t ndev = 0;
    OH_NN_ReturnCode rc = OH_NNDevice_GetAllDevicesID(&ids, &ndev);
    if (rc != OH_NN_SUCCESS || ndev == 0) { fprintf(stderr, "devices rc=%d count=%u\n", rc, ndev); return 2; }
    size_t dev = ids[0];
    for (uint32_t i = 0; i < ndev; i++) { OH_NN_DeviceType t; if (OH_NNDevice_GetType(ids[i], &t) == OH_NN_SUCCESS && t == OH_NN_ACCELERATOR) dev = ids[i]; }
    unsigned short *a = malloc((size_t)M * K * 2), *b = malloc((size_t)K * N * 2);
    if (!a || !b) return 3;
    for (size_t i = 0; i < (size_t)M * K; i++) a[i] = f32_to_f16((float)((int)(i % 7) - 3) / 16.0f);
    for (size_t i = 0; i < (size_t)K * N; i++) b[i] = f32_to_f16((float)((int)(i % 5) - 2) / 16.0f);
    OH_NNModel *model = OH_NNModel_Construct();
    NN_TensorDesc *da = make_desc("a", M, K), *db = make_desc("b", K, N), *dc = make_desc("c", M, N);
    NN_TensorDesc *dpa = make_param_desc("transposeA"), *dpb = make_param_desc("transposeB"), *dact = make_param_desc("activationType");
    OH_NNTensorDesc_SetDataType(dpa, OH_NN_BOOL); OH_NNTensorDesc_SetDataType(dpb, OH_NN_BOOL); OH_NNTensorDesc_SetDataType(dact, OH_NN_INT8);
    rc = OH_NNModel_AddTensorToModel(model, da); rc |= OH_NNModel_AddTensorToModel(model, db); rc |= OH_NNModel_AddTensorToModel(model, dc);
    rc |= OH_NNModel_AddTensorToModel(model, dpa); rc |= OH_NNModel_AddTensorToModel(model, dpb); rc |= OH_NNModel_AddTensorToModel(model, dact);
    rc |= OH_NNModel_SetTensorType(model, 3, OH_NN_MATMUL_TRANSPOSE_A);
    rc |= OH_NNModel_SetTensorType(model, 4, OH_NN_MATMUL_TRANSPOSE_B);
    rc |= OH_NNModel_SetTensorType(model, 5, OH_NN_MATMUL_ACTIVATION_TYPE);
    printf("AddTensor rc=%d\n", rc);
    rc = OH_NNModel_SetTensorData(model, 1, b, (size_t)K * N * 2);
    uint8_t ta = 0, tb = 0; int8_t act = 0;
    rc |= OH_NNModel_SetTensorData(model, 3, &ta, 1); rc |= OH_NNModel_SetTensorData(model, 4, &tb, 1); rc |= OH_NNModel_SetTensorData(model, 5, &act, 1);
    uint32_t ins0[2] = {0, 1}, outs0[1] = {2}, pars0[3] = {3, 4, 5}, model_in0[1] = {0};
    OH_NN_UInt32Array ins = {ins0, 2}, outs = {outs0, 1}, pars = {pars0, 3}, model_in = {model_in0, 1};
    rc |= OH_NNModel_AddOperation(model, OH_NN_OPS_MATMUL, &pars, &ins, &outs);
    printf("AddOperation cumulative rc=%d\n", rc);
    rc = OH_NNModel_SpecifyInputsAndOutputs(model, &model_in, &outs); printf("SpecifyIO rc=%d\n", rc);
    rc = OH_NNModel_Finish(model); printf("Finish rc=%d\n", rc);
    OH_NNCompilation *comp = OH_NNCompilation_Construct(model);
    OH_NNExecutor *exec = NULL; NN_Tensor *ta_out = NULL, *tc_out = NULL;
    int exit_code = 0;
    if (!comp) { fprintf(stderr, "Construct failed\n"); exit_code = 4; goto cleanup; }
    rc = OH_NNCompilation_SetDevice(comp, dev); printf("SetDevice rc=%d\n", rc);
    rc = OH_NNCompilation_EnableFloat16(comp, true); printf("EnableFloat16 rc=%d\n", rc);
    rc = OH_NNCompilation_SetPerformanceMode(comp, OH_NN_PERFORMANCE_EXTREME); printf("SetPerformance rc=%d\n", rc);
    double t0 = now_ms(); rc = OH_NNCompilation_Build(comp); printf("Build rc=%d %.1f ms\n", rc, now_ms() - t0);
    if (rc != OH_NN_SUCCESS) { exit_code = 5; goto cleanup; }
    exec = OH_NNExecutor_Construct(comp); if (!exec) { exit_code = 6; goto cleanup; }
    NN_TensorDesc *run_da = OH_NNExecutor_CreateInputTensorDesc(exec, 0);
    NN_TensorDesc *run_dc = OH_NNExecutor_CreateOutputTensorDesc(exec, 0);
    if (!run_da || !run_dc) { exit_code = 7; goto cleanup; }
    ta_out = OH_NNTensor_Create(dev, run_da); tc_out = OH_NNTensor_Create(dev, run_dc);
    OH_NNTensorDesc_Destroy(&run_da); OH_NNTensorDesc_Destroy(&run_dc);
    printf("tensors in=%p out=%p\n", (void *)ta_out, (void *)tc_out); fflush(stdout);
    if (!ta_out || !tc_out) { exit_code = 7; goto cleanup; }
    void *in_data = OH_NNTensor_GetDataBuffer(ta_out), *out_data = OH_NNTensor_GetDataBuffer(tc_out);
    printf("data in=%p out=%p\n", in_data, out_data); fflush(stdout);
    if (!in_data || !out_data) { exit_code = 7; goto cleanup; }
    memcpy(in_data, a, (size_t)M * K * 2);
    NN_Tensor *run_in[1] = {ta_out}, *run_out[1] = {tc_out};
    for (int i = 0; i < iters; i++) {
        double t = now_ms(); rc = OH_NNExecutor_RunSync(exec, run_in, 1, run_out, 1);
        printf("RunSync %d rc=%d %.3f ms\n", i, rc, now_ms() - t);
        if (rc != OH_NN_SUCCESS) { exit_code = 8; goto cleanup; }
    }
    const unsigned short *co = (const unsigned short *)OH_NNTensor_GetDataBuffer(tc_out);
    double maxdiff = 0.0; int bad = 0;
    for (int col = 0; col < N && col < 8; col++) {
        float ref = 0;
        for (int k = 0; k < K; k++) ref += f16_to_f32(a[k]) * f16_to_f32(b[(size_t)k * N + col]);
        float got = f16_to_f32(co[col]); double diff = fabs(got - ref); if (diff > maxdiff) maxdiff = diff;
        printf("out[0,%d]=%.6f ref=%.6f\n", col, got, ref);
        if (!isfinite(got) || diff > 0.05f) bad++;
    }
    printf("sample maxdiff=%.6f bad=%d (%.2f GFLOP)\n", maxdiff, bad, 2.0 * M * K * N / 1e9);
    if (bad) exit_code = 9;
cleanup:
    if (ta_out) OH_NNTensor_Destroy(&ta_out); if (tc_out) OH_NNTensor_Destroy(&tc_out);
    if (exec) OH_NNExecutor_Destroy(&exec); if (comp) OH_NNCompilation_Destroy(&comp);
    OH_NNModel_Destroy(&model);
    NN_TensorDesc *all[] = {da, db, dc, dpa, dpb, dact};
    for (int i = 0; i < 6; i++) OH_NNTensorDesc_Destroy(&all[i]);
    free(a); free(b);
    return exit_code;
}
