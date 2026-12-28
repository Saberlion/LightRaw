#define _POSIX_C_SOURCE 200809L
/* om_restore_par.c - restore + init several .om/.omc files concurrently, one thread per
 * file, to check that the runtime client is safe to use from several threads of one
 * process and to measure the wall-clock gain (and the peak-RSS cost) of a parallel load.
 *
 * usage: om_restore_par [-v] model1 model2 [...]
 *   -v  also run every model once after loading (only for single-input f32 models whose
 *       input file is named <model>.input.f32); prints Run rc and time per model.
 */
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void *(*RestoreModel)(const char *);
typedef void *(*CreateObject)(void);
typedef int (*InitModel)(void *, const void *, const void *, void *);
typedef int (*DeinitModel)(void *);
typedef void (*DestroyObject)(void **);
typedef int (*SetPerfMode)(void *, int);
typedef int (*TensorCount)(void *);
typedef void *(*TensorDesc)(void *, int);
typedef void *(*CreateBuffer)(const void *);
typedef size_t (*BufferSize)(const void *);
typedef void *(*BufferData)(const void *);
typedef int (*RunModel)(const void *, void **, unsigned, void **, unsigned);

static RestoreModel restore;
static CreateObject optc, mgrc;
static InitModel init;
static DeinitModel deinit;
static SetPerfMode setperf;
static RunModel run;
static TensorCount in_count, out_count;
static TensorDesc in_desc, out_desc;
static CreateBuffer bcreate;
static BufferSize bsize;
static BufferData bdata;
static DestroyObject mgrd, optd, bmd;

typedef struct {
    const char *path;
    void *model, *opt, *mgr;
    double restore_ms, init_ms;
    int rc;
} Job;

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static long mem_kb(const char *key) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long v = -1;
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, strlen(key)) == 0) {
            v = strtol(line + strlen(key), NULL, 10);
            break;
        }
    }
    fclose(f);
    return v;
}

static void *worker(void *arg) {
    Job *j = arg;
    double t0 = now_ms();
    j->model = restore(j->path);
    double t1 = now_ms();
    j->restore_ms = t1 - t0;
    if (!j->model) return NULL;
    j->opt = optc();
    j->mgr = mgrc();
    if (setperf) setperf(j->opt, 4);
    j->rc = init(j->mgr, j->opt, j->model, NULL);
    j->init_ms = now_ms() - t1;
    return NULL;
}

int main(int argc, char **argv) {
    int verify = 0, i = 1;
    if (i < argc && strcmp(argv[i], "-v") == 0) { verify = 1; i++; }
    int n = argc - i;
    if (n < 1) {
        fprintf(stderr, "usage: %s [-v] model1 model2 [...]\n", argv[0]);
        return 64;
    }
    void *lib = dlopen("libhiai.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    restore = (RestoreModel)dlsym(lib, "HIAI_MR_BuiltModel_RestoreFromFile");
    optc = (CreateObject)dlsym(lib, "HIAI_MR_ModelInitOptions_Create");
    mgrc = (CreateObject)dlsym(lib, "HIAI_MR_ModelManager_Create");
    init = (InitModel)dlsym(lib, "HIAI_MR_ModelManager_Init");
    deinit = (DeinitModel)dlsym(lib, "HIAI_MR_ModelManager_Deinit");
    setperf = (SetPerfMode)dlsym(lib, "HIAI_MR_ModelInitOptions_SetPerfMode");
    run = (RunModel)dlsym(lib, "HIAI_MR_ModelManager_Run");
    in_count = (TensorCount)dlsym(lib, "HIAI_MR_BuiltModel_GetInputTensorNum");
    out_count = (TensorCount)dlsym(lib, "HIAI_MR_BuiltModel_GetOutputTensorNum");
    in_desc = (TensorDesc)dlsym(lib, "HIAI_MR_BuiltModel_GetInputTensorDesc");
    out_desc = (TensorDesc)dlsym(lib, "HIAI_MR_BuiltModel_GetOutputTensorDesc");
    bcreate = (CreateBuffer)dlsym(lib, "HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc");
    bsize = (BufferSize)dlsym(lib, "HIAI_MR_NDTensorBuffer_GetSize");
    bdata = (BufferData)dlsym(lib, "HIAI_MR_NDTensorBuffer_GetData");
    mgrd = (DestroyObject)dlsym(lib, "HIAI_MR_ModelManager_Destroy");
    optd = (DestroyObject)dlsym(lib, "HIAI_MR_ModelInitOptions_Destroy");
    bmd = (DestroyObject)dlsym(lib, "HIAI_MR_BuiltModel_Destroy");
    if (!restore || !optc || !mgrc || !init || !deinit || !mgrd || !optd || !bmd) {
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 1;
    }
    Job *jobs = calloc((size_t)n, sizeof *jobs);
    pthread_t *th = calloc((size_t)n, sizeof *th);
    double wall0 = now_ms();
    for (int k = 0; k < n; k++) {
        jobs[k].path = argv[i + k];
        if (pthread_create(&th[k], NULL, worker, &jobs[k]) != 0) { fprintf(stderr, "pthread_create failed\n"); return 3; }
    }
    for (int k = 0; k < n; k++) pthread_join(th[k], NULL);
    double wall = now_ms() - wall0;
    double seq = 0;
    int failed = 0;
    for (int k = 0; k < n; k++) {
        printf("%s: restore %.1f ms, init rc=%d %.1f ms\n", jobs[k].path, jobs[k].restore_ms, jobs[k].rc, jobs[k].init_ms);
        seq += jobs[k].restore_ms + jobs[k].init_ms;
        if (!jobs[k].model || jobs[k].rc != 0) failed++;
    }
    printf("models %d, failed %d, sum of per-model time %.1f ms, wall %.1f ms, VmHWM %ld kB\n",
           n, failed, seq, wall, mem_kb("VmHWM:"));
    if (verify) {
        for (int k = 0; k < n && jobs[k].model && jobs[k].rc == 0; k++) {
            void *model = jobs[k].model;
            if (in_count(model) != 1 || out_count(model) != 1) { printf("%s: not a 1-in/1-out model, run skipped\n", jobs[k].path); continue; }
            void *in = bcreate(in_desc(model, 0)), *out = bcreate(out_desc(model, 0));
            char path[1024];
            snprintf(path, sizeof path, "%s.input.f32", jobs[k].path);
            FILE *f = fopen(path, "rb");
            size_t sz = in ? bsize(in) : 0;
            if (!f || !in || !out || !sz || fread(bdata(in), 1, sz, f) != sz) { printf("%s: input %s unavailable, run skipped\n", jobs[k].path, path); fclose(f); continue; }
            fclose(f);
            void *ins[1] = {in}, *outs[1] = {out};
            double t0 = now_ms();
            int rc = run(jobs[k].mgr, ins, 1, outs, 1);
            printf("%s: run rc=%d %.1f ms\n", jobs[k].path, rc, now_ms() - t0);
        }
    }
    /* teardown order: Deinit, manager, options, built model */
    for (int k = 0; k < n; k++) {
        if (!jobs[k].model) continue;
        if (jobs[k].mgr) { deinit(jobs[k].mgr); mgrd(&jobs[k].mgr); }
        if (jobs[k].opt) optd(&jobs[k].opt);
        bmd(&jobs[k].model);
    }
    free(jobs);
    free(th);
    return failed ? 2 : 0;
}
