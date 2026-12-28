#define _POSIX_C_SOURCE 200809L
/* om_restore_mem.c - compare HIAI_MR_BuiltModel_RestoreFromFile with the memory-based
 * HIAI_MR_BuiltModel_Restore on the same model: read the file ourselves (timed), then
 * restore from memory (timed), init and report.
 *
 * usage: om_restore_mem model.om[c] <variant>
 *   variant 1: Restore(struct { void *data; size_t size; })
 *   variant 2: Restore(const void *data, size_t size)
 * A wrong variant simply crashes this probe process; nothing else is affected.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void *(*RestoreFile)(const char *);
typedef void *(*RestoreV1)(const void *);
typedef void *(*RestoreV2)(const void *, size_t);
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
    if (argc < 3) { fprintf(stderr, "usage: %s model variant\n", argv[0]); return 64; }
    int variant = atoi(argv[2]);
    void *lib = dlopen("libhiai.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    RestoreFile rfile = (RestoreFile)dlsym(lib, "HIAI_MR_BuiltModel_RestoreFromFile");
    void *rmem_raw = dlsym(lib, "HIAI_MR_BuiltModel_Restore");
    CreateObject optc = (CreateObject)dlsym(lib, "HIAI_MR_ModelInitOptions_Create");
    CreateObject mgrc = (CreateObject)dlsym(lib, "HIAI_MR_ModelManager_Create");
    InitModel init = (InitModel)dlsym(lib, "HIAI_MR_ModelManager_Init");
    DeinitModel deinit = (DeinitModel)dlsym(lib, "HIAI_MR_ModelManager_Deinit");
    SetPerfMode setperf = (SetPerfMode)dlsym(lib, "HIAI_MR_ModelInitOptions_SetPerfMode");
    DestroyObject mgrd = (DestroyObject)dlsym(lib, "HIAI_MR_ModelManager_Destroy");
    DestroyObject optd = (DestroyObject)dlsym(lib, "HIAI_MR_ModelInitOptions_Destroy");
    DestroyObject bmd = (DestroyObject)dlsym(lib, "HIAI_MR_BuiltModel_Destroy");
    if (!rfile || !rmem_raw || !optc || !mgrc || !init || !deinit || !mgrd || !optd || !bmd) {
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 1;
    }
    /* reference: restore from file */
    double t0 = now_ms();
    void *m0 = rfile(argv[1]);
    double t_file = now_ms() - t0;
    if (m0) bmd(&m0);
    /* read the file ourselves */
    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "open failed\n"); return 2; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    t0 = now_ms();
    void *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "read failed\n"); return 2; }
    double t_read = now_ms() - t0;
    fclose(f);
    /* restore from memory */
    void *model = NULL;
    t0 = now_ms();
    if (variant == 1) {
        struct { void *data; size_t size; } mb = { buf, (size_t)sz };
        model = ((RestoreV1)rmem_raw)(&mb);
    } else {
        model = ((RestoreV2)rmem_raw)(buf, (size_t)sz);
    }
    double t_mem = now_ms() - t0;
    printf("size %ld B: RestoreFromFile %.1f ms; fread %.1f ms; Restore(variant %d) %.1f ms -> %s\n",
           sz, t_file, t_read, variant, t_mem, model ? "ok" : "NULL");
    if (!model) return 3;
    void *opt = optc(), *mgr = mgrc();
    if (setperf) setperf(opt, 4);
    double t1 = now_ms();
    int st = init(mgr, opt, model, NULL);
    printf("init rc=%d %.1f ms\n", st, now_ms() - t1);
    deinit(mgr);
    mgrd(&mgr);
    optd(&opt);
    bmd(&model);
    free(buf);
    return 0;
}
