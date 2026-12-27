#define _POSIX_C_SOURCE 200809L
/* om_run_birefnet_chain.c - run a multi-model NPU chain inside one process.
 *
 * Every distinct model is restored + initialised once and kept alive; steps then
 * feed each other through host memory, so no per-step process launch and no
 * intermediate files. Based on om_run_unet_chain_keep.c.
 *
 * usage: om_run_birefnet_chain <plan.txt> <input.bin> <out.bin> <iters>
 *
 * plan.txt, one step per line (blank lines and '#' ignored):
 *   <model.omc> <in_id,in_id,...> <out_id,out_id,...>
 * 'in' is the initial input (read from <input.bin>); an output named 'final' is
 * written to <out.bin>. Any other id is an intermediate tensor that lives until
 * its last consumer has run.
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
typedef void *(*CreateBuffer)(const void *);
typedef size_t (*BufferSize)(const void *);
typedef void *(*BufferData)(const void *);

enum { MAX_TENSORS = 64, MAX_BLOBS = 256, MAX_ID = 32, MAX_NAME = 512, MAX_STEPS = 256, MAX_MODELS = 64, MAX_LINE = 4096 };

/* A blob is either owned host memory (the initial input) or a borrowed pointer into the
 * producing model's output NDI buffer, which stays valid until that model runs again
 * (the chain is sequential, so every consumer runs before that). */
typedef struct { char id[MAX_ID]; unsigned char *data; const unsigned char *borrowed; size_t size; int consumers; } Blob;
typedef struct {
    char path[MAX_NAME];
    void *model, *mgr, *opt;
    int ni, no;
    void *inbuf[MAX_TENSORS], *outbuf[MAX_TENSORS];
    size_t insz[MAX_TENSORS], outsz[MAX_TENSORS];
} Model;
typedef struct {
    Model *m;
    int n_in, n_out;
    char in[MAX_TENSORS][MAX_ID], out[MAX_TENSORS][MAX_ID];
    int own_outputs; /* the model runs again before these outputs are consumed */
} Step;

static Blob blobs[MAX_BLOBS];
static int nblobs = 0;
static Model models[MAX_MODELS];
static int nmodels = 0;
static Step steps[MAX_STEPS];
static int nsteps = 0;

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static Blob *blob_find(const char *id) {
    for (int i = 0; i < nblobs; i++)
        if (strcmp(blobs[i].id, id) == 0)
            return &blobs[i];
    return NULL;
}

static Blob *blob_get(const char *id) {
    Blob *b = blob_find(id);
    if (!b) {
        if (nblobs >= MAX_BLOBS) { fprintf(stderr, "too many blobs\n"); exit(1); }
        b = &blobs[nblobs++];
        snprintf(b->id, sizeof b->id, "%s", id);
        b->data = NULL; b->borrowed = NULL; b->size = 0; b->consumers = 0;
    }
    return b;
}

static void die(const char *msg, const char *arg) {
    fprintf(stderr, "%s %s\n", msg, arg ? arg : "");
    exit(2);
}

static long mem_field(const char *path, const char *key) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[512];
    long v = -1;
    while (fgets(line, sizeof line, f)) {
        if (strncmp(line, key, strlen(key)) == 0) { v = atol(line + strlen(key)); break; }
    }
    fclose(f);
    return v;
}

static int split_ids(char *s, char out[][MAX_ID], int max) {
    int n = 0;
    for (char *tok = strtok(s, ","); tok; tok = strtok(NULL, ",")) {
        if (n >= max) die("too many ids in", s);
        snprintf(out[n++], MAX_ID, "%s", tok);
    }
    return n;
}

static Model *model_get(const char *dir, const char *path) {
    char full[MAX_NAME * 2];
    if (path[0] == '/') snprintf(full, sizeof full, "%s", path);
    else snprintf(full, sizeof full, "%s/%s", dir, path);
    for (int i = 0; i < nmodels; i++)
        if (strcmp(models[i].path, full) == 0)
            return &models[i];
    if (nmodels >= MAX_MODELS) die("too many models", full);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s plan.txt input.bin out.bin iters\n", argv[0]);
        return 64;
    }
    const char *plan_path = argv[1], *input_path = argv[2], *out_path = argv[3];
    int iters = atoi(argv[4]);

    /* ---- parse the plan ---- */
    char dir[MAX_NAME] = ".";
    snprintf(dir, sizeof dir, "%s", plan_path);
    char *slash = strrchr(dir, '/');
    if (slash) *slash = 0; else snprintf(dir, sizeof dir, ".");
    FILE *pf = fopen(plan_path, "r");
    if (!pf) die("cannot open plan", plan_path);
    char line[MAX_LINE];
    while (fgets(line, sizeof line, pf)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\n' || *p == '#' || *p == 0) continue;
        if (nsteps >= MAX_STEPS) die("too many steps", plan_path);
        Step *st = &steps[nsteps];
        char *m = strtok(p, " \t\n");
        char *in = strtok(NULL, " \t\n");
        char *out = strtok(NULL, " \t\n");
        if (!m || !in || !out) die("bad plan line", line);
        Model *mod = model_get(dir, m);
        if (!mod) {
            mod = &models[nmodels++];
            memset(mod, 0, sizeof *mod);
            char full[MAX_NAME * 2];
            if (m[0] == '/') snprintf(full, sizeof full, "%s", m);
            else snprintf(full, sizeof full, "%s/%s", dir, m);
            snprintf(mod->path, sizeof mod->path, "%s", full);
        }
        st->m = mod;
        st->n_in = split_ids(in, st->in, MAX_TENSORS);
        st->n_out = split_ids(out, st->out, MAX_TENSORS);
        nsteps++;
    }
    fclose(pf);
    for (int s = 0; s < nsteps; s++)
        for (int i = 0; i < steps[s].n_in; i++)
            blob_get(steps[s].in[i])->consumers++;
    /* A step may leave its outputs in the model's output buffers only if that model is
     * not run again before every consumer of those outputs has executed. */
    for (int s = 0; s < nsteps; s++) {
        int last_consumer = s;
        for (int k = 0; k < steps[s].n_out; k++)
            for (int t = s + 1; t < nsteps; t++)
                for (int i = 0; i < steps[t].n_in; i++)
                    if (strcmp(steps[t].in[i], steps[s].out[k]) == 0 && t > last_consumer)
                        last_consumer = t;
        int next_reuse = nsteps;
        for (int t = s + 1; t < nsteps && t <= last_consumer; t++)
            if (steps[t].m == steps[s].m) { next_reuse = t; break; }
        steps[s].own_outputs = next_reuse <= last_consumer;
    }

    /* ---- runtime ---- */
    void *lib = dlopen("libhiai.so", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    RestoreModel restore = (RestoreModel)dlsym(lib, "HIAI_MR_BuiltModel_RestoreFromFile");
    TensorCount ni_fn = (TensorCount)dlsym(lib, "HIAI_MR_BuiltModel_GetInputTensorNum");
    TensorCount no_fn = (TensorCount)dlsym(lib, "HIAI_MR_BuiltModel_GetOutputTensorNum");
    TensorDesc idesc = (TensorDesc)dlsym(lib, "HIAI_MR_BuiltModel_GetInputTensorDesc");
    TensorDesc odesc = (TensorDesc)dlsym(lib, "HIAI_MR_BuiltModel_GetOutputTensorDesc");
    CreateObject optc = (CreateObject)dlsym(lib, "HIAI_MR_ModelInitOptions_Create");
    CreateObject mgrc = (CreateObject)dlsym(lib, "HIAI_MR_ModelManager_Create");
    InitModel init = (InitModel)dlsym(lib, "HIAI_MR_ModelManager_Init");
    RunModel run = (RunModel)dlsym(lib, "HIAI_MR_ModelManager_Run");
    SetInt setperf = (SetInt)dlsym(lib, "HIAI_MR_ModelInitOptions_SetPerfMode");
    CreateBuffer bcreate = (CreateBuffer)dlsym(lib, "HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc");
    BufferSize bsize = (BufferSize)dlsym(lib, "HIAI_MR_NDTensorBuffer_GetSize");
    BufferData bdata = (BufferData)dlsym(lib, "HIAI_MR_NDTensorBuffer_GetData");
    if (!restore || !ni_fn || !no_fn || !idesc || !odesc || !optc || !mgrc || !init || !run || !bcreate || !bsize || !bdata) {
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 1;
    }

    /* ---- initial input ---- */
    Blob *bin = blob_get("in");
    {
        FILE *f = fopen(input_path, "rb");
        if (!f) die("cannot open input", input_path);
        fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
        bin->data = malloc((size_t)n);
        if (!bin || fread(bin->data, 1, (size_t)n, f) != (size_t)n) die("cannot read input", input_path);
        bin->size = (size_t)n;
        fclose(f);
    }

    /* ---- load every distinct model once ---- */
    double t0 = now_ms();
    for (int i = 0; i < nmodels; i++) {
        Model *m = &models[i];
        double a = now_ms();
        m->model = restore(m->path);
        if (!m->model) { fprintf(stderr, "restore failed: %s\n", m->path); return 3; }
        m->ni = ni_fn(m->model);
        m->no = no_fn(m->model);
        m->opt = optc();
        m->mgr = mgrc();
        if (setperf) setperf(m->opt, 4);
        int st = init(m->mgr, m->opt, m->model, NULL);
        if (st) { fprintf(stderr, "init failed: %d (%s)\n", st, m->path); return 4; }
        for (int k = 0; k < m->ni; k++) {
            m->inbuf[k] = bcreate(idesc(m->model, k));
            if (!m->inbuf[k]) { fprintf(stderr, "input buffer %d null (%s)\n", k, m->path); return 5; }
            m->insz[k] = bsize(m->inbuf[k]);
        }
        for (int k = 0; k < m->no; k++) {
            m->outbuf[k] = bcreate(odesc(m->model, k));
            if (!m->outbuf[k]) { fprintf(stderr, "output buffer %d null (%s)\n", k, m->path); return 5; }
            m->outsz[k] = bsize(m->outbuf[k]);
        }
        fprintf(stderr, "loaded %-28s in/out %2d/%2d  %.0f ms\n", strrchr(m->path, '/') ? strrchr(m->path, '/') + 1 : m->path, m->ni, m->no, now_ms() - a);
    }
    double t1 = now_ms();
    printf("LOADED %d models for %d steps in %.0f ms\n", nmodels, nsteps, t1 - t0);

    /* ---- run ---- */
    for (int it = 0; it < iters; it++) {
        double r0 = now_ms();
        for (int s = 0; s < nsteps; s++) {
            Step *st = &steps[s];
            Model *m = st->m;
            if (st->n_in != m->ni || st->n_out != m->no) {
                fprintf(stderr, "step %d: plan has %d/%d tensors, model %d/%d\n", s, st->n_in, st->n_out, m->ni, m->no);
                return 6;
            }
            for (int k = 0; k < st->n_in; k++) {
                Blob *b = blob_find(st->in[k]);
                if (!b || (!b->data && !b->borrowed)) { fprintf(stderr, "step %d: input '%s' not produced\n", s, st->in[k]); return 6; }
                if (b->size != m->insz[k]) {
                    fprintf(stderr, "step %d: input '%s' size %zu != model %zu\n", s, st->in[k], b->size, m->insz[k]);
                    return 6;
                }
                memcpy(bdata(m->inbuf[k]), b->borrowed ? b->borrowed : b->data, b->size);
            }
            double a = now_ms();
            int rc = run(m->mgr, m->inbuf, (unsigned)m->ni, m->outbuf, (unsigned)m->no);
            double d = now_ms() - a;
            if (rc != 0) { fprintf(stderr, "run failed step %d (%s) rc=%d\n", s, m->path, rc); return 7; }
            printf("  step %2d %-22s %8.1f ms\n", s, strrchr(m->path, '/') ? strrchr(m->path, '/') + 1 : m->path, d);
            for (int k = 0; k < st->n_out; k++) {
                Blob *b = blob_get(st->out[k]);
                if (st->own_outputs) {
                    b->borrowed = NULL;
                    if (b->size != m->outsz[k]) {
                        free(b->data);
                        b->data = malloc(m->outsz[k] ? m->outsz[k] : 1);
                    }
                    b->size = m->outsz[k];
                    memcpy(b->data, bdata(m->outbuf[k]), b->size);
                } else {
                    free(b->data);
                    b->data = NULL;
                    b->borrowed = bdata(m->outbuf[k]);
                    b->size = m->outsz[k];
                }
            }
            /* release inputs nobody else needs */
            for (int k = 0; k < st->n_in; k++) {
                Blob *b = blob_find(st->in[k]);
                if (b && strcmp(b->id, "in") != 0) {
                    b->consumers--;
                    if (b->consumers == 0) { free(b->data); b->data = NULL; b->borrowed = NULL; b->size = 0; }
                }
            }
        }
        double r1 = now_ms();
        Blob *fin = blob_find("final");
        if (fin && (fin->data || fin->borrowed)) {
            FILE *f = fopen(out_path, "wb");
            if (f) { fwrite(fin->borrowed ? fin->borrowed : fin->data, 1, fin->size, f); fclose(f); }
        }
        printf("RUN %d: %.1f ms  (VmRSS %ld kB, MemAvailable %ld kB)\n", it, r1 - r0,
               mem_field("/proc/self/status", "VmRSS:"), mem_field("/proc/meminfo", "MemAvailable:"));
    }
    return 0;
}
