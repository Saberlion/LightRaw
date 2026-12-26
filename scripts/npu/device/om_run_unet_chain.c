#define _POSIX_C_SOURCE 200809L
/* om_run_unet_chain.c - run the 7 OMG-compiled OSOR-SDXL UNet segments on the NPU.
 *
 * The generic om_run_chain feeds one input blob to the first model only; the
 * UNet segments exchange named boundary tensors (skip connections!) and the
 * first segment has four inputs.  This runner keeps a name -> bytes blob table:
 *   - initial blobs are the files <name>.bin / <name>.f32 / <name>.f16 in the
 *     current directory: input, pe, _to_copy_1, _to_copy_3
 *   - for each model: every input tensor (HIAI_MR_BuiltModel_GetInputTensorName)
 *     is copied from the blob table, the model runs, every output tensor is
 *     stored back into the table by its runtime name
 *   - the outputs of the last model are written as <out_prefix>.<name>.bin
 *
 * usage: om_run_unet_chain <out_prefix> <seg0.omc> <seg1.omc> ...
 * Per model it prints: restore ms, init ms, run ms.  Total wall time at the end.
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

enum { MAX_TENSORS = 64, MAX_BLOBS = 256, MAX_NAME = 200, MAX_SEGS = 16 };
typedef struct {
    char name[MAX_NAME];
    unsigned char *data;
    size_t size;
} Blob;
static Blob blobs[MAX_BLOBS];
static int nblobs = 0;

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

/* load <name>.f16 / .f32 / .bin for the four initial tensors */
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
    if (argc < 4) {
        fprintf(stderr, "usage: %s out_prefix seg0.omc [seg1.omc ...]\n", argv[0]);
        return 64;
    }
    const char *out_prefix = argv[1];
    int nseg = argc - 2;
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
    DeinitModel deinit = (DeinitModel)dlsym(lib, "HIAI_MR_ModelManager_Deinit");
    DestroyHandle mgrd = (DestroyHandle)dlsym(lib, "HIAI_MR_ModelManager_Destroy");
    DestroyHandle bmd = (DestroyHandle)dlsym(lib, "HIAI_MR_BuiltModel_Destroy");
    DestroyHandle optd = (DestroyHandle)dlsym(lib, "HIAI_MR_ModelInitOptions_Destroy");
    CreateBuffer bcreate = (CreateBuffer)dlsym(lib, "HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc");
    BufferSize bsize = (BufferSize)dlsym(lib, "HIAI_MR_NDTensorBuffer_GetSize");
    BufferData bdata = (BufferData)dlsym(lib, "HIAI_MR_NDTensorBuffer_GetData");
    BufferDestroy bdestroy = (BufferDestroy)dlsym(lib, "HIAI_MR_NDTensorBuffer_Destroy");
    if (!restore || !ni_fn || !no_fn || !idesc || !odesc || !iname || !oname || !optc || !mgrc ||
        !init || !run || !setperf || !deinit || !mgrd || !bmd || !optd || !bcreate || !bsize ||
        !bdata || !bdestroy) {
        fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 1;
    }

    load_initial_blobs();

    double t_all = now_ms();
    double t_run_total = 0;
    char last_out_names[MAX_TENSORS][MAX_NAME];
    int last_no = 0;

    for (int s = 0; s < nseg; s++) {
        const char *model_path = argv[2 + s];
        double t0 = now_ms();
        void *model = restore(model_path);
        double t1 = now_ms();
        if (!model) {
            fprintf(stderr, "restore failed: %s\n", model_path);
            return 2;
        }
        int ni = ni_fn(model), no = no_fn(model);
        if (ni <= 0 || ni > MAX_TENSORS || no <= 0 || no > MAX_TENSORS) {
            fprintf(stderr, "bad tensor counts ni=%d no=%d\n", ni, no);
            return 3;
        }
        void *opt = optc();
        void *mgr = mgrc();
        if (setperf)
            setperf(opt, 4);
        double t2 = now_ms();
        int st = init(mgr, opt, model, NULL);
        double t3 = now_ms();
        if (st) {
            fprintf(stderr, "init failed: %d (seg %d %s)\n", st, s, model_path);
            return 4;
        }
        void *inbuf[MAX_TENSORS] = {0};
        void *outbuf[MAX_TENSORS] = {0};
        char nm[MAX_TENSORS][MAX_NAME];
        for (int i = 0; i < ni; i++) {
            const void *d = idesc(model, i);
            inbuf[i] = d ? bcreate(d) : NULL;
            if (!inbuf[i]) {
                fprintf(stderr, "input buffer %d null\n", i);
                return 5;
            }
            memset(nm[i], 0, MAX_NAME);
            int rc = iname ? iname(model, i, nm[i], MAX_NAME) : -1;
            if (rc != 0 || nm[i][0] == 0)
                snprintf(nm[i], MAX_NAME, "<input%d>", i);
            void *dst = bdata(inbuf[i]);
            size_t sz = bsize(inbuf[i]);
            Blob *b = blob_find(nm[i]);
            if (!b) {
                fprintf(stderr, "seg%d input %d name '%s' not in blob table (%zu bytes)\n", s, i,
                        nm[i], sz);
                return 6;
            }
            if (b->size != sz) {
                fprintf(stderr, "seg%d input %d '%s' size mismatch: blob %zu buffer %zu\n", s, i,
                        nm[i], b->size, sz);
                return 6;
            }
            memcpy(dst, b->data, sz);
            if (s == 0 || s == nseg - 1)
                printf("  seg%d in  %2d %-24s %8zu\n", s, i, nm[i], sz);
        }
        for (int j = 0; j < no; j++) {
            const void *d = odesc(model, j);
            outbuf[j] = d ? bcreate(d) : NULL;
            if (!outbuf[j]) {
                fprintf(stderr, "output buffer %d null\n", j);
                return 5;
            }
        }
        double t4 = now_ms();
        st = run(mgr, inbuf, (unsigned)ni, outbuf, (unsigned)no);
        double t5 = now_ms();
        t_run_total += t5 - t4;
        printf("seg%d: restore %.0f ms  init %.0f ms  run %.1f ms  (ni=%d no=%d) rc=%d\n", s,
               t1 - t0, t3 - t2, t5 - t4, ni, no, st);
        if (st != 0) {
            fprintf(stderr, "run failed seg%d rc=%d\n", s, st);
            return 7;
        }
        /* store outputs in the blob table by runtime name */
        for (int j = 0; j < no; j++) {
            char on[MAX_NAME];
            memset(on, 0, MAX_NAME);
            int rc = oname ? oname(model, j, on, MAX_NAME) : -1;
            if (rc != 0 || on[0] == 0)
                snprintf(on, MAX_NAME, "<output%d>", j);
            void *p = bdata(outbuf[j]);
            size_t sz = bsize(outbuf[j]);
            blob_set(on, p, sz);
            if (s == 0)
                printf("  seg0 out %2d %-24s %8zu\n", j, on, sz);
            if (s == nseg - 1) {
                snprintf(last_out_names[j], MAX_NAME, "%s", on);
                last_no = no;
                char path[512];
                snprintf(path, sizeof path, "%s.%s.bin", out_prefix, on);
                FILE *f = fopen(path, "wb");
                if (f) {
                    fwrite(p, 1, sz, f);
                    fclose(f);
                }
                printf("  final out %2d %-24s %8zu -> %s\n", j, on, sz, path);
            }
        }
        for (int i = 0; i < ni; i++)
            if (inbuf[i])
                bdestroy(&inbuf[i]);
        for (int j = 0; j < no; j++)
            if (outbuf[j])
                bdestroy(&outbuf[j]);
        deinit(mgr);
        mgrd(&mgr);
        optd(&opt);
        bmd(&model);
    }
    double t_all_end = now_ms();
    printf("TOTAL wall %.0f ms  (run part %.0f ms, load+init+teardown %.0f ms, %d segments)\n",
           t_all_end - t_all, t_run_total, t_all_end - t_all - t_run_total, nseg);
    return 0;
}
