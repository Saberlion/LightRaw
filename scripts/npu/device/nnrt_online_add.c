/* Minimal NNRt online graph probe: y = x + 1, four fp32 values. Verifies whether
 * the Mate 80 NNRt backend can compile even a built-in ADD operation.
 * usage: nnrt_online_add
 */
#include <stdio.h>
#include <stdbool.h>
#include <neural_network_runtime/neural_network_runtime.h>
#include <neural_network_runtime/neural_network_core.h>

static NN_TensorDesc *desc(const char *name) {
    NN_TensorDesc *d = OH_NNTensorDesc_Create();
    int32_t shape[1] = {4};
    OH_NNTensorDesc_SetName(d, name);
    OH_NNTensorDesc_SetDataType(d, OH_NN_FLOAT32);
    OH_NNTensorDesc_SetShape(d, shape, 1);
    OH_NNTensorDesc_SetFormat(d, OH_NN_FORMAT_ND);
    return d;
}

int main(void) {
    const size_t *ids = NULL; uint32_t ndev = 0;
    OH_NN_ReturnCode rc = OH_NNDevice_GetAllDevicesID(&ids, &ndev);
    if (rc != OH_NN_SUCCESS || ndev == 0) { fprintf(stderr, "devices rc=%d count=%u\n", rc, ndev); return 2; }
    size_t dev = ids[0];
    for (uint32_t i = 0; i < ndev; i++) { OH_NN_DeviceType t; if (OH_NNDevice_GetType(ids[i], &t) == OH_NN_SUCCESS && t == OH_NN_ACCELERATOR) dev = ids[i]; }
    OH_NNModel *model = OH_NNModel_Construct();
    NN_TensorDesc *dx = desc("x"), *dy = desc("y"), *do_ = desc("out");
    rc = OH_NNModel_AddTensorToModel(model, dx); printf("add x rc=%d\n", rc);
    rc = OH_NNModel_AddTensorToModel(model, dy); printf("add y rc=%d\n", rc);
    rc = OH_NNModel_AddTensorToModel(model, do_); printf("add out rc=%d\n", rc);
    float ones[4] = {1, 1, 1, 1};
    rc = OH_NNModel_SetTensorData(model, 1, ones, sizeof ones); printf("set y rc=%d\n", rc);
    uint32_t op_in0[2] = {0, 1}, model_in0[1] = {0}, out0[1] = {2};
    OH_NN_UInt32Array no_param = {NULL, 0};
    OH_NN_UInt32Array op_in = {op_in0, 2}, model_in = {model_in0, 1}, out = {out0, 1};
    rc = OH_NNModel_AddOperation(model, OH_NN_OPS_ADD, &no_param, &op_in, &out); printf("AddOperation rc=%d\n", rc);
    rc = OH_NNModel_SpecifyInputsAndOutputs(model, &model_in, &out); printf("SpecifyIO rc=%d\n", rc);
    rc = OH_NNModel_Finish(model); printf("Finish rc=%d\n", rc);
    OH_NNCompilation *comp = OH_NNCompilation_Construct(model);
    printf("Construct comp=%p\n", (void *)comp);
    if (comp) {
        printf("SetDevice rc=%d\n", OH_NNCompilation_SetDevice(comp, dev));
        rc = OH_NNCompilation_Build(comp); printf("Build rc=%d\n", rc);
        OH_NNCompilation_Destroy(&comp);
    }
    OH_NNModel_Destroy(&model);
    OH_NNTensorDesc_Destroy(&dx); OH_NNTensorDesc_Destroy(&dy); OH_NNTensorDesc_Destroy(&do_);
    return rc == OH_NN_SUCCESS ? 0 : 3;
}
