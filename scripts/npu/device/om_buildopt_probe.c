#define _POSIX_C_SOURCE 200809L
/* Read default precision/format build options and probe accepted integer values.
 * No model is initialized during the option probe. */
#include <dlfcn.h>
#include <stdio.h>

typedef void *(*CreateObject)(void);
typedef int (*GetInt)(void *);
typedef int (*SetInt)(void *, int);
typedef int (*FreeHandle)(void **);

int main(void) {
    void *lib = dlopen("libhiai.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    CreateObject create = (CreateObject)dlsym(lib, "HIAI_MR_ModelBuildOptions_Create");
    GetInt getp = (GetInt)dlsym(lib, "HIAI_MR_ModelBuildOptions_GetPrecisionModeOption");
    GetInt getf = (GetInt)dlsym(lib, "HIAI_MR_ModelBuildOptions_GetFormatModeOption");
    SetInt setp = (SetInt)dlsym(lib, "HIAI_MR_ModelBuildOptions_SetPrecisionModeOption");
    SetInt setf = (SetInt)dlsym(lib, "HIAI_MR_ModelBuildOptions_SetFormatModeOption");
    void *hcl = dlopen("libai_fmk_hcl_model_runtime.so", RTLD_NOW | RTLD_GLOBAL);
    GetInt getts = (GetInt)dlsym(hcl, "HIAI_HCL_ModelBuildOptions_GetTuningStrategy");
    SetInt setts = (SetInt)dlsym(hcl, "HIAI_HCL_ModelBuildOptions_SetTuningStrategy");
    FreeHandle destroy = (FreeHandle)dlsym(lib, "HIAI_MR_ModelBuildOptions_Destroy");
    if (!create || !getp || !getf || !setp || !setf || !getts || !setts) {
        fprintf(stderr, "build option symbols incomplete\n");
        return 2;
    }
    void *o = create();
    printf("defaults precision=%d format=%d tuning_strategy=%d\n", getp(o), getf(o), getts(o));
    for (int i = 0; i <= 6; i++) {
        int rp = setp(o, i), rf = setf(o, i), rt = setts(o, i);
        printf("mode %d: set precision rc=%d get=%d; set format rc=%d get=%d; set tuning strategy rc=%d get=%d\n",
               i, rp, getp(o), rf, getf(o), rt, getts(o));
    }
    if (destroy) destroy(&o);
    return 0;
}
