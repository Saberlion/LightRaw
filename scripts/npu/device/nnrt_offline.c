/* Minimal NNRt offline-model runner for OHOS. Loads a vendor .om/.omc through
 * OH_NNCompilation_ConstructWithOfflineModelFile, selects an accelerator, builds
 * an executor, runs zero inputs, and writes raw outputs. Used to determine whether
 * NNRt provides a distinct custom-kernel path from the direct HIAI runner.
 * usage: nnrt_offline <model.om|model.omc> <out_prefix>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdbool.h>
#include <neural_network_runtime/neural_network_core.h>

enum { MAX_IO = 64 };
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static void free_tensor(NN_Tensor *t) { if (t) OH_NNTensor_Destroy(&t); }

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s model.om out_prefix\n", argv[0]); return 64; }
    const char *model_path = argv[1], *out_prefix = argv[2];
    const size_t *ids = NULL; uint32_t ndev = 0;
    OH_NN_ReturnCode rc = OH_NNDevice_GetAllDevicesID(&ids, &ndev);
    if (rc != OH_NN_SUCCESS || !ids || ndev == 0) { fprintf(stderr, "GetAllDevicesID rc=%d count=%u\n", rc, ndev); return 2; }
    size_t dev = ids[0];
    for (uint32_t i = 0; i < ndev; i++) {
        const char *name = NULL; OH_NN_DeviceType type = OH_NN_OTHERS;
        OH_NNDevice_GetName(ids[i], &name); OH_NNDevice_GetType(ids[i], &type);
        printf("device[%u] id=%llu type=%d name=%s\n", i, (unsigned long long)ids[i], (int)type, name ? name : "?");
        if (type == OH_NN_ACCELERATOR) dev = ids[i];
    }
    printf("selected device id=%llu\n", (unsigned long long)dev);
    double t0 = now_ms();
    OH_NNCompilation *comp = OH_NNCompilation_ConstructWithOfflineModelFile(model_path);
    if (!comp) { fprintf(stderr, "ConstructWithOfflineModelFile failed\n"); return 3; }
    rc = OH_NNCompilation_SetDevice(comp, dev);
    printf("SetDevice rc=%d\n", rc);
    if (rc != OH_NN_SUCCESS) { OH_NNCompilation_Destroy(&comp); return 4; }
    rc = OH_NNCompilation_SetPerformanceMode(comp, OH_NN_PERFORMANCE_EXTREME);
    printf("SetPerformanceMode rc=%d\n", rc);
    double tb = now_ms(); rc = OH_NNCompilation_Build(comp);
    printf("Build rc=%d %.1f ms\n", rc, now_ms() - tb);
    if (rc != OH_NN_SUCCESS) { OH_NNCompilation_Destroy(&comp); return 5; }
    OH_NNExecutor *exec = OH_NNExecutor_Construct(comp);
    if (!exec) { fprintf(stderr, "Executor_Construct failed\n"); OH_NNCompilation_Destroy(&comp); return 6; }
    size_t ni = 0, no = 0;
    OH_NNExecutor_GetInputCount(exec, &ni); OH_NNExecutor_GetOutputCount(exec, &no);
    printf("IO %zu/%zu\n", ni, no);
    if (ni == 0 || no == 0 || ni > MAX_IO || no > MAX_IO) { OH_NNExecutor_Destroy(&exec); OH_NNCompilation_Destroy(&comp); return 7; }
    NN_Tensor *in[MAX_IO] = {0}, *out[MAX_IO] = {0};
    size_t in_size[MAX_IO] = {0}, out_size[MAX_IO] = {0};
    int exit_code = 0;
    for (size_t i = 0; i < ni + no; i++) {
        int is_in = i < ni; size_t k = is_in ? i : i - ni;
        NN_TensorDesc *desc = is_in ? OH_NNExecutor_CreateInputTensorDesc(exec, k) : OH_NNExecutor_CreateOutputTensorDesc(exec, k);
        if (!desc) { fprintf(stderr, "desc %zu failed\n", i); exit_code = 8; goto cleanup; }
        size_t bytes = 0; rc = OH_NNTensorDesc_GetByteSize(desc, &bytes);
        if (rc != OH_NN_SUCCESS || bytes == 0) { fprintf(stderr, "bytes %zu rc=%d size=%zu\n", i, rc, bytes); OH_NNTensorDesc_Destroy(&desc); exit_code = 8; goto cleanup; }
        NN_Tensor *t = OH_NNTensor_Create(dev, desc); OH_NNTensorDesc_Destroy(&desc);
        if (!t) { fprintf(stderr, "tensor create %zu failed\n", i); exit_code = 8; goto cleanup; }
        if (is_in) { in[k] = t; in_size[k] = bytes; } else { out[k] = t; out_size[k] = bytes; }
        size_t offset = 0; OH_NNTensor_GetOffset(t, &offset);
        void *data = OH_NNTensor_GetDataBuffer(t);
        if (!data) { fprintf(stderr, "data buffer %zu failed\n", i); exit_code = 8; goto cleanup; }
        memset((unsigned char *)data + offset, 0, bytes);
        printf("%s[%zu] bytes=%zu offset=%zu\n", is_in ? "IN" : "OUT", k, bytes, offset);
    }
    double tr = now_ms(); rc = OH_NNExecutor_RunSync(exec, in, ni, out, no);
    printf("RunSync rc=%d %.3f ms (total %.1f ms)\n", rc, now_ms() - tr, now_ms() - t0);
    if (rc != OH_NN_SUCCESS) { exit_code = 9; goto cleanup; }
    for (size_t k = 0; k < no; k++) {
        size_t offset = 0; OH_NNTensor_GetOffset(out[k], &offset);
        void *data = OH_NNTensor_GetDataBuffer(out[k]);
        char path[4096]; snprintf(path, sizeof path, "%s.%zu.bin", out_prefix, k);
        FILE *f = fopen(path, "wb"); if (!f) { perror(path); exit_code = 10; goto cleanup; }
        if (fwrite((unsigned char *)data + offset, 1, out_size[k], f) != out_size[k]) { fclose(f); exit_code = 10; goto cleanup; }
        fclose(f); printf("wrote %s (%zu bytes)\n", path, out_size[k]);
    }
cleanup:
    for (size_t i = 0; i < ni; i++) free_tensor(in[i]);
    for (size_t i = 0; i < no; i++) free_tensor(out[i]);
    OH_NNExecutor_Destroy(&exec); OH_NNCompilation_Destroy(&comp);
    return exit_code;
}
