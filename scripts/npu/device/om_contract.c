#define _POSIX_C_SOURCE 200809L
/* Print an OMC/OM input-output contract: tensor names, dims and buffer bytes.
 * usage: om_contract model.omc
 *
 * The omg input order is "topological first use", not the ONNX graph input
 * order, so a host must feed the tensors in the order printed here.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
typedef void *(*RestoreModel)(const char *);
typedef int (*TensorCount)(void *);
typedef void *(*TensorDesc)(void *, int);
typedef int (*TensorName)(void *, int, char *, unsigned);
typedef int (*DimCount)(void *);
typedef int (*Dim)(void *, unsigned);
typedef void *(*CreateBuffer)(const void *);
typedef size_t (*BufferSize)(const void *);

static void show(void *model, int n, TensorDesc desc, TensorName name, TensorCount dcount, Dim dim,
                 CreateBuffer bcreate, BufferSize bsize, const char *kind) {
  for (int i = 0; i < n; i++) {
    const void *d = desc(model, i);
    char nm[256] = {0};
    name(model, i, nm, sizeof nm);
    int nd = d ? dcount((void *)d) : 0;
    printf("  %s[%d] %-64s dims=[", kind, i, nm);
    for (int k = 0; k < nd; k++) printf("%s%d", k ? "," : "", dim((void *)d, (unsigned)k));
    void *b = d ? bcreate(d) : 0;
    printf("] bytes=%zu\n", b ? bsize(b) : 0);
  }
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s model.omc\n", argv[0]); return 64; }
  void *core = dlopen("/vendor/lib64/passthrough/indirect/libai_fmk_model_runtime_core.so", RTLD_NOW | RTLD_LOCAL);
  void *hcl = dlopen("/vendor/lib64/passthrough/libai_fmk_hcl_model_runtime.so", RTLD_NOW | RTLD_LOCAL);
  void *tensor = dlopen("/vendor/lib64/passthrough/indirect/libai_fmk_tensor.so", RTLD_NOW | RTLD_LOCAL);
  if (!core || !hcl || !tensor) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
  RestoreModel restore = (RestoreModel)dlsym(core, "HIAI_MR_BuiltModel_RestoreFromFile");
  TensorCount icount = (TensorCount)dlsym(core, "HIAI_MR_BuiltModel_GetInputTensorNum");
  TensorCount ocount = (TensorCount)dlsym(core, "HIAI_MR_BuiltModel_GetOutputTensorNum");
  TensorDesc idesc = (TensorDesc)dlsym(core, "HIAI_MR_BuiltModel_GetInputTensorDesc");
  TensorDesc odesc = (TensorDesc)dlsym(core, "HIAI_MR_BuiltModel_GetOutputTensorDesc");
  TensorName iname = (TensorName)dlsym(core, "HIAI_MR_BuiltModel_GetInputTensorName");
  TensorName oname = (TensorName)dlsym(core, "HIAI_MR_BuiltModel_GetOutputTensorName");
  TensorCount dcount = (TensorCount)dlsym(tensor, "HIAI_NDTensorDesc_GetDimNum");
  Dim dim = (Dim)dlsym(tensor, "HIAI_NDTensorDesc_GetDim");
  CreateBuffer bcreate = (CreateBuffer)dlsym(hcl, "HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc");
  BufferSize bsize = (BufferSize)dlsym(hcl, "HIAI_MR_NDTensorBuffer_GetSize");
  void *model = restore(argv[1]);
  if (!model) { fprintf(stderr, "restore failed\n"); return 2; }
  int ni = icount(model), no = ocount(model);
  printf("MODEL %s inputs=%d outputs=%d\n", argv[1], ni, no);
  show(model, ni, idesc, iname, dcount, dim, bcreate, bsize, "IN");
  show(model, no, odesc, oname, dcount, dim, bcreate, bsize, "OUT");
  return 0;
}
