#define _POSIX_C_SOURCE 200809L
/* om_run_unet_chain_keep.c - XE90 OSOR-SDXL UNet .om chain with all 13 segments
 * kept loaded, to measure the cost of (and memory for) caching the chain.
 *
 * Usage: om_run_unet_chain_keep <out_prefix> <iters> <seg0.om> ... <seg12.om>
 *
 *   phase 1: restore + init every segment and keep them alive
 *   phase 2: run the chain `iters` times without reloading
 *   phase 3: print VmRSS / MemAvailable, write <prefix>.<iter>.output.bin
 *
 * Initial blobs: input.f32, pe.f16, _to_copy_1.f16, _to_copy_3.f16 (cwd).
 * Tensors are matched by their runtime names as in om_run_unet_chain.c.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void *(*RestoreModel)(const char *);
typedef int (*TensorCount)(void *);
typedef void *(*TensorDesc)(void *, int);
typedef void *(*CreateObject)(void);
typedef int (*InitModel)(void *, const void *, const void *, void *);
typedef int (*RunModel)(const void *, void **, unsigned, void **, unsigned);
typedef int (*SetInt)(void *, int);
typedef int (*DeinitModel)(void *);
typedef void (*DestroyHandle)(void **);
typedef void *(*CreateBuffer)(const void *);
typedef size_t (*BufferSize)(const void *);
typedef void *(*BufferData)(const void *);
typedef void (*BufferDestroy)(void **);
typedef int (*TensorName)(void *, int, char *, size_t);

enum { MAX_TENSORS = 64, MAX_BLOBS = 256, MAX_NAME = 200, MAX_SEGS = 32 };

typedef struct {
    char name[MAX_NAME];
    unsigned char *data;
    size_t size;
} Blob;
static Blob blobs[MAX_BLOBS];
static int nblobs = 0;

typedef struct {
    void *model, *mgr, *opt;
    int ni, no;
    void *inbuf[MAX_TENSORS], *outbuf[MAX_TENSORS];
    char in_names[MAX_TENSORS][MAX_NAME];
    char out_names[MAX_TENSORS][MAX_NAME];
} Seg;

static Seg segs[MAX_SEGS];
static int nseg = 0;

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static Blob *blob_find(const char *name) {
    for (int i = 0; i < nblobs; i++)
        if (strcmp(blobs[i].name, name) == 0)
            return &blobs[i];
    return NULL;
}

static Blob *blob_set(const char *name, const void *data, size_t size) {
    Blob *b = blob_find(name);
    if (b) {
        free(b->data);
        b->data = NULL;
    } else {
        if (nblobs >= MAX_BLOBS) {
            fprintf(stderr, "too many blobs\n");
            exit(1);
        }
        b = &blobs[nblobs++];
        snprintf(b->name, sizeof b->name, "%s", name);
    }
    b->data = malloc(size ? size : 1);
    if (!b->data) {
        fprintf(stderr, "oom %zu\n", size);
        exit(1);
    }
    memcpy(b->data, data, size);
    b->size = size;
    return b;
}

static int load_file(const char *path, unsigned char **out, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *p = malloc(n ? (size_t)n : 1);
    if (!p) {
        fclose(f);
        return 0;
    }
    if (fread(p, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(p);
        return 0;
    }
    fclose(f);
    *out = p;
    *size = (size_t)n;
    return 1;
}

static long mem_field(const char *path, const char *key) {
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    char line[512];
    long v = -1;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, strlen(key)) == 0) {
            v = atol(line + strlen(key));
            break;
        }
    }
    fclose(f);
    return v;
}

static void report_mem(const char *when) {
    long rss = mem_field("/proc/self/status", "VmRSS:");          /* kB */
    long hwm = mem_field("/proc/self/status", "VmHWM:");          /* kB */
    long avail = mem_field("/proc/meminfo", "MemAvailable:");     /* kB */
    printf("  [mem %-8s] VmRSS %ld kB  VmHWM %ld kB  MemAvailable %ld kB\n", when, rss, hwm, avail);
}

static void load_initial_blobs(void) {
    const char *names[] = {"input", "pe", "_to_copy_1", "_to_copy_3"};
    const char *exts[] = {".f32", ".f16", ".bin"};
    for (int k = 0; k < 4; k++) {
        for (int e = 0; e < 3; e++) {
            char path[256];
            snprintf(path, sizeof path, "%s%s", names[k], exts[e]);
            unsigned char *p;
            size_t n;
            if (load_file(path, &p, &n)) {
                blob_set(names[k], p, n);
                printf("initial blob %-11s %8zu bytes from %s\n", names[k], n, path);
                free(p);
                break;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s out_prefix iters seg0.om [seg1.om ...]\n", argv[0]);
        return 64;
    }
    const char *out_prefix = argv[1];
    int iters = atoi(argv[2]);
    nseg = argc - 3;
    if (nseg > MAX_SEGS)
        nseg = MAX_SEGS;

    void *lib = dlopen("libhiai.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 1;
    }
    RestoreModel restore = (RestoreModel)dlsym(lib, "HIAI_MR_BuiltModel_RestoreFromFile");
    TensorCount ni_fn = (TensorCount)dlsym(lib, "HIAI_MR_BuiltModel_GetInputTensorNum");
    TensorCount no_fn = (TensorCount)dlsym(lib, "HIAI_MR_BuiltModel_GetOutputTensorNum");
    TensorDesc idesc = (TensorDesc)dlsym(lib, "HIAI_MR_BuiltModel_GetInputTensorDesc");
    TensorDesc odesc = (TensorDesc)dlsym(lib, "HIAI_MR_BuiltModel_GetOutputTensorDesc");
    TensorName iname = (TensorName)dlsym(lib, "HIAI_MR_BuiltModel_GetInputTensorName");
    TensorName oname = (TensorName)dlsym(lib, "HIAI_MR_BuiltModel_GetOutputTensorName");
    CreateObject optc = (CreateObject)dlsym(lib, "HIAI_MR_ModelInitOptions_Create");
    CreateObject mgrc = (CreateObject)dlsym(lib, "HIAI_MR_ModelManager_Create");
    InitModel init = (InitModel)dlsym(lib, "HIAI_MR_ModelManager_Init");
    RunModel run = (RunModel)dlsym(lib, "HIAI_MR_ModelManager_Run");
    SetInt setperf = (SetInt)dlsym(lib, "HIAI_MR_ModelInitOptions_SetPerfMode");
    CreateBuffer bcreate = (CreateBuffer)dlsym(lib, "HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc");
    BufferSize bsize = (BufferSize)dlsym(lib, "HIAI_MR_NDTensorBuffer_GetSize");
    BufferData bdata = (BufferData)dlsym(lib, "HIAI_MR_NDTensorBuffer_GetData");
    if (!restore || !ni_fn || !no_fn || !idesc || !odesc || !iname || !oname || !optc || !mgrc ||
        !init || !run || !setperf || !bcreate || !bsize || !bdata) {
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 1;
    }

    load_initial_blobs();
    report_mem("start");

    /* ---- phase 1: restore + init all segments, keep them alive ---- */
    double t0 = now_ms();
    for (int s = 0; s < nseg; s++) {
        Seg *g = &segs[s];
        double a = now_ms();
        g->model = restore(argv[3 + s]);
        if (!g->model) {
            fprintf(stderr, "restore failed: %s\n", argv[3 + s]);
            return 2;
        }
        g->ni = ni_fn(g->model);
        g->no = no_fn(g->model);
        g->opt = optc();
        g->mgr = mgrc();
        if (setperf)
            setperf(g->opt, 4);
        /* Optional per-kernel profiling, as in om_run_perf.c: OM_PROFILE_DIR=<dir> and
         * OM_PROFILE_SEG=<index> profile that one segment (one server-side .prof).  With
         * the option on several segments the second init failed on XE90. */
        {
            const char *pdir = getenv("OM_PROFILE_DIR");
            const char *pseg = getenv("OM_PROFILE_SEG");
            if (pdir && pseg && atoi(pseg) == s) {
                void *(*omc)(void) = (void *(*)(void))dlsym(lib, "HIAI_MR_ModelInitOmOptions_Create");
                int (*omtype)(void *, int) = (int (*)(void *, int))dlsym(lib, "HIAI_MR_ModelInitOmOptions_SetOmType");
                int (*omdir)(void *, const char *) = (int (*)(void *, const char *))dlsym(lib, "HIAI_MR_ModelInitOmOptions_SetOmOutDir");
                int (*setom)(void *, void *) = (int (*)(void *, void *))dlsym(lib, "HIAI_MR_ModelInitOptions_SetOmOptions");
                if (omc && omtype && omdir && setom) {
                    void *om = omc();
                    omtype(om, 1);
                    omdir(om, pdir);
                    setom(g->opt, om);
                } else {
                    fprintf(stderr, "profiling options: symbols absent\n");
                }
            }
        }
        int st = init(g->mgr, g->opt, g->model, NULL);
        if (st) {
            fprintf(stderr, "init failed: %d (seg %d)\n", st, s);
            return 4;
        }
        for (int i = 0; i < g->ni; i++) {
            const void *d = idesc(g->model, i);
            g->inbuf[i] = d ? bcreate(d) : NULL;
            if (!g->inbuf[i]) {
                fprintf(stderr, "input buffer %d null\n", i);
                return 5;
            }
            memset(g->in_names[i], 0, MAX_NAME);
            if (iname(g->model, i, g->in_names[i], MAX_NAME) != 0 || g->in_names[i][0] == 0)
                snprintf(g->in_names[i], MAX_NAME, "<input%d>", i);
        }
        for (int j = 0; j < g->no; j++) {
            const void *d = odesc(g->model, j);
            g->outbuf[j] = d ? bcreate(d) : NULL;
            if (!g->outbuf[j]) {
                fprintf(stderr, "output buffer %d null\n", j);
                return 5;
            }
            memset(g->out_names[j], 0, MAX_NAME);
            if (oname(g->model, j, g->out_names[j], MAX_NAME) != 0 || g->out_names[j][0] == 0)
                snprintf(g->out_names[j], MAX_NAME, "<output%d>", j);
        }
        (void)a;
    }
    double t1 = now_ms();
    printf("LOADED %d segments in %.0f ms (kept alive)\n", nseg, t1 - t0);
    report_mem("loaded");

    /* ---- phase 2: run the chain iters times ---- */
    for (int it = 0; it < iters; it++) {
        double r0 = now_ms();
        for (int s = 0; s < nseg; s++) {
            Seg *g = &segs[s];
            for (int i = 0; i < g->ni; i++) {
                Blob *b = blob_find(g->in_names[i]);
                if (!b) {
                    fprintf(stderr, "seg%d input %d '%s' not in blob table\n", s, i, g->in_names[i]);
                    return 6;
                }
                size_t sz = bsize(g->inbuf[i]);
                if (b->size != sz) {
                    fprintf(stderr, "seg%d input %d '%s' size mismatch blob %zu buf %zu\n", s, i,
                            g->in_names[i], b->size, sz);
                    return 6;
                }
                memcpy(bdata(g->inbuf[i]), b->data, sz);
            }
            int st = run(g->mgr, g->inbuf, (unsigned)g->ni, g->outbuf, (unsigned)g->no);
            if (st != 0) {
                fprintf(stderr, "run failed seg%d rc=%d\n", s, st);
                return 7;
            }
            for (int j = 0; j < g->no; j++) {
                size_t sz = bsize(g->outbuf[j]);
                blob_set(g->out_names[j], bdata(g->outbuf[j]), sz);
            }
            /* free consumed boundary tensors (refcount) */
            for (int i = 0; i < g->ni; i++) {
                const char *nm = g->in_names[i];
                if (strcmp(nm, "input") == 0 || strcmp(nm, "pe") == 0 ||
                    strcmp(nm, "_to_copy_1") == 0 || strcmp(nm, "_to_copy_3") == 0)
                    continue; /* initial blobs are re-read every iteration */
                int left = 0;
                for (int s2 = s + 1; s2 < nseg; s2++)
                    for (int k = 0; k < segs[s2].ni; k++)
                        if (strcmp(segs[s2].in_names[k], nm) == 0)
                            left = 1;
                if (!left) {
                    Blob *b = blob_find(nm);
                    if (b) {
                        free(b->data);
                        b->data = NULL;
                        b->size = 0;
                    }
                }
            }
        }
        double r1 = now_ms();
        printf("RUN %d: %.1f ms\n", it, r1 - r0);
        report_mem("after-run");
        Blob *out = blob_find("output");
        if (out) {
            char path[512];
            snprintf(path, sizeof path, "%s.%d.output.bin", out_prefix, it);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(out->data, 1, out->size, f);
                fclose(f);
                printf("  wrote %s (%zu bytes)\n", path, out->size);
            }
        }
    }
    printf("TOTAL %.0f ms for %d runs (load %.0f ms)\n", (now_ms() - t0), iters, t1 - t0);
    return 0;
}
