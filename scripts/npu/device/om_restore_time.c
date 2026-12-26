#define _POSIX_C_SOURCE 200809L
/* om_restore_time.c - time RestoreFromFile + ModelManager_Init (+ teardown) of an .om/.omc.
 *
 * A model that has to be split into segments pays restore + init once per
 * segment; this probe measures that cost for a given file so a chain's load
 * overhead can be estimated from bytes instead of guessed.
 *
 * usage: om_restore_time model.om[c] [repeat]
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef void *(*RestoreModel)(const char *);
typedef void *(*CreateObject)(void);
typedef int (*InitModel)(void *, const void *, const void *, void *);
typedef int (*DeinitModel)(void *);
typedef void (*DestroyObject)(void **);
typedef int (*SetPerfMode)(void *, int);

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model [repeat]\n", argv[0]);
        return 64;
    }
    int repeat = argc > 2 ? atoi(argv[2]) : 1;
    void *lib = dlopen("libhiai.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 1;
    }
    RestoreModel restore = (RestoreModel)dlsym(lib, "HIAI_MR_BuiltModel_RestoreFromFile");
    CreateObject optc = (CreateObject)dlsym(lib, "HIAI_MR_ModelInitOptions_Create");
    CreateObject mgrc = (CreateObject)dlsym(lib, "HIAI_MR_ModelManager_Create");
    InitModel init = (InitModel)dlsym(lib, "HIAI_MR_ModelManager_Init");
    DeinitModel deinit = (DeinitModel)dlsym(lib, "HIAI_MR_ModelManager_Deinit");
    SetPerfMode setperf = (SetPerfMode)dlsym(lib, "HIAI_MR_ModelInitOptions_SetPerfMode");
    DestroyObject mgrd = (DestroyObject)dlsym(lib, "HIAI_MR_ModelManager_Destroy");
    DestroyObject optd = (DestroyObject)dlsym(lib, "HIAI_MR_ModelInitOptions_Destroy");
    DestroyObject bmd = (DestroyObject)dlsym(lib, "HIAI_MR_BuiltModel_Destroy");
    if (!restore || !optc || !mgrc || !init || !deinit || !mgrd || !optd || !bmd) {
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 1;
    }
    for (int r = 0; r < repeat; r++) {
        double t0 = now_ms();
        void *model = restore(argv[1]);
        double t1 = now_ms();
        if (!model) {
            fprintf(stderr, "restore failed\n");
            return 2;
        }
        void *opt = optc();
        void *mgr = mgrc();
        if (setperf)
            setperf(opt, 4);
        int st = init(mgr, opt, model, NULL);
        double t2 = now_ms();
        printf("round %d: restore %.1f ms, init rc=%d %.1f ms\n", r, t1 - t0, st, t2 - t1);
        /* ModelCapsule teardown order: Deinit, (no buffers), manager, options, built model */
        deinit(mgr);
        mgrd(&mgr);
        optd(&opt);
        bmd(&model);
    }
    return 0;
}
