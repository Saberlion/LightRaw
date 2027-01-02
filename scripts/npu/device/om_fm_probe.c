#define _POSIX_C_SOURCE 200809L
/* Probe HIAI_HCL_BuiltModel_GetFmMemorySize directly after HCL-native restore.
 * usage: om_fm_probe model.om
 * The undocumented second argument is given a zeroed 64-byte output buffer; the
 * function returns an int status. The actual FM memory layout is inferred from
 * the returned words, never from the model file size. */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

typedef void *(*RestoreModel)(const char *);
typedef int (*GetFm)(void *, void *);
typedef int (*FreeHandle)(void **);

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s model.om\n", argv[0]); return 64; }
    void *lib = dlopen("libhiai.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "dlopen libhiai: %s\n", dlerror()); return 1; }
    void *hcl = dlopen("libai_fmk_hcl_model_runtime.so", RTLD_NOW | RTLD_GLOBAL);
    RestoreModel restore = (RestoreModel)dlsym(hcl, "HIAI_HCL_BuiltModel_RestoreFromFile");
    GetFm getfm = (GetFm)dlsym(hcl, "HIAI_HCL_BuiltModel_GetFmMemorySize");
    FreeHandle bmod = (FreeHandle)dlsym(lib, "HIAI_MR_BuiltModel_Destroy");
    if (!getfm) { fprintf(stderr, "GetFmMemorySize symbol absent\n"); return 2; }
    void *model = restore(argv[1]);
    if (!model) { fprintf(stderr, "restore failed\n"); return 3; }
    uint64_t out[8] = {0};
    int rc = getfm(model, out);
    printf("FM rc=%d", rc);
    for (int i = 0; i < 8; i++) printf(" out%d=%llu", i, (unsigned long long)out[i]);
    printf("\n");
    if (bmod) bmod(&model);
    return rc ? 5 : 0;
}
