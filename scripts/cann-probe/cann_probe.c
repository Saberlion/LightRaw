// cann_probe — minimal device-side HIAI_MR `.om` runner for golden evals.
//
// Replaces the lost %TEMP%\opencode\cannkit\hiai_mr_test7.c harness
// (MINDSPORE_LITE_NPU_EVAL.md §8.4). Lifecycle MIRRORS the app's production
// loader (src-tauri/src/ohos_integration.rs `om` module): dlopen
// tensor -> core -> hcl (dependency order registers sonames for DT_NEEDED),
// RestoreFromFile, ModelInitOptions(+perfmode), ModelManager_Init, ION-backed
// facade buffers (plain tensor.so buffers SIGSEGV in Run), Run, dump outputs.
//
// Usage on device:
//   cann_probe <model.om> [--infile idx:path]... [--fill F] [--iters N]
//               [--dump PREFIX] [--perfmode N] [--restore-only]
//
// Outputs are dumped as <PREFIX>_out<idx>.bin (raw f32 bytes, desc byte size).
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void *(*fn_restore)(const char *);
typedef int (*fn_num)(void *);
typedef void *(*fn_desc)(void *, size_t);
typedef int (*fn_name)(void *, size_t, char *, size_t);
typedef void *(*fn_opts_create)(void);
typedef int (*fn_opts_setperf)(void *, int);
typedef void *(*fn_mgr_create)(void);
typedef void (*fn_mgr_destroy)(void *);
typedef int (*fn_mgr_init)(void *, void *, void *, const void *);
typedef int (*fn_mgr_run)(void *, void **, size_t, void **, size_t);
typedef int (*fn_mgr_deinit)(void *);
typedef int (*fn_desc_dim)(void *, size_t);
typedef unsigned long long (*fn_desc_bytes)(void *);
typedef void *(*fn_buf_create)(void *);
typedef void *(*fn_buf_data)(void *);
typedef unsigned long long (*fn_buf_size)(void *);
typedef int (*fn_buf_fd)(void *);
typedef void (*fn_buf_destroy)(void **);
typedef void *(*fn_buf_create_size)(unsigned long long);
typedef void *(*fn_buf_create_buffer)(void *, unsigned long long);
typedef void *(*fn_desc_create)(void);
typedef int (*fn_desc_setdims)(void *, const int *, int);
typedef int (*fn_desc_setdtype)(void *, int);
typedef int (*fn_desc_setformat)(void *, int);

static fn_restore restore;
static fn_num in_num, out_num;
static fn_desc in_desc, out_desc;
static fn_name in_name, out_name;
static fn_opts_create opts_create;
static fn_opts_setperf set_perf;
static fn_mgr_create mgr_create;
static fn_mgr_destroy mgr_destroy;
static fn_mgr_init mgr_init;
static fn_mgr_run mgr_run;
static fn_mgr_deinit mgr_deinit;
static fn_desc_dim desc_dim;
static fn_desc_bytes desc_bytes;
static fn_buf_create buf_create;
static fn_buf_data buf_data;
static fn_buf_size buf_size;
static fn_buf_fd buf_fd;
static fn_buf_destroy buf_destroy;
static fn_buf_create_size buf_create_size;
static fn_buf_create_buffer buf_create_buffer;
static fn_mgr_run run_v1_fn;

static void *must(void *h, const char *n) {
  void *p = dlsym(h, n);
  if (!p) {
    fprintf(stderr, "dlsym %s failed: %s\n", n, dlerror());
    exit(2);
  }
  return p;
}

static void *open_lib(const char *soname) {
  void *h = dlopen(soname, RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    char path[512];
    snprintf(path, sizeof path, "/data/local/tmp/%s", soname);
    h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  }
  if (!h) {
    fprintf(stderr, "dlopen %s failed: %s\n", soname, dlerror());
    exit(2);
  }
  return h;
}

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

typedef struct {
  void *buf;
  unsigned char *data;
  size_t bytes;
  int dims[8];
  int ndim;
  char name[64];
} Slot;

static void fill_slot(void *desc, int is_in, int idx, Slot *s, int mode) {
  s->ndim = 0;
  for (int k = 0; k < 8; k++) {
    int d = desc_dim(desc, (size_t)k);
    if (d < 0) break;
    s->dims[s->ndim++] = d;
  }
  s->bytes = (size_t)desc_bytes(desc);
  s->name[0] = 0;
  // names are queried from the model handle at the call site; keep slot dumb.
  // Output-buffer creation strategies (face scalar-output SIGSEGV experiments,
  // 2026-12-03): 0 = facade CreateFromNDTensorDesc (production/app path),
  // 1 = CreateFromSize (ION, no desc attached), 2 = CreateFromBuffer (wrap a
  // host malloc). Inputs always use 0.
  if (is_in || mode == 0 || (mode == 1 && !buf_create_size) || (mode == 2 && !buf_create_buffer)) {
    s->buf = buf_create(desc);
  } else if (mode == 1) {
    s->buf = buf_create_size((unsigned long long)s->bytes);
  } else {
    void *host = malloc(s->bytes ? s->bytes : 1);
    s->buf = buf_create_buffer(host, (unsigned long long)s->bytes);
  }
  if (!s->buf) {
    fprintf(stderr, "buffer create failed (%s %d mode %d)\n", is_in ? "in" : "out", idx, mode);
    exit(3);
  }
  int fd = buf_fd(s->buf);
  if (fd < 0) {
    if (!is_in && mode == 2) {
      fprintf(stderr, "WARN: buffer %s%d fd=%d (host-backed experiment)\n",
              is_in ? "in" : "out", idx, fd);
    } else {
      fprintf(stderr, "buffer %s%d not ION-backed (fd=%d) — refusing to Run\n",
              is_in ? "in" : "out", idx, fd);
      exit(3);
    }
  }
  s->data = (unsigned char *)buf_data(s->buf);
  unsigned long long bs = buf_size(s->buf);
  if (!s->data || bs < s->bytes) {
    fprintf(stderr, "bad buffer %s%d (data=%p bytes=%zu buf=%llu)\n",
            is_in ? "in" : "out", idx, (void *)s->data, s->bytes, bs);
    exit(3);
  }
}

static void fill_print(void *model, int is_in, int i, Slot *s, int mode) {
  void *d = is_in ? in_desc(model, (size_t)i) : out_desc(model, (size_t)i);
  char nm[64] = {0};
  if (is_in) in_name(model, (size_t)i, nm, sizeof nm);
  else out_name(model, (size_t)i, nm, sizeof nm);
  fill_slot(d, is_in, i, s, mode);
  printf("[%s %d] name=%s dims=", is_in ? "in" : "out", i, nm);
  for (int k = 0; k < s->ndim; k++) printf("%d%s", s->dims[k], k + 1 < s->ndim ? "x" : "");
  printf(" bytes=%zu\n", s->bytes);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr,
            "usage: cann_probe <model.om> [--infile idx:path]... [--fill F] "
            "[--iters N] [--dump PREFIX] [--perfmode N] [--restore-only]\n");
    return 1;
  }
  const char *model_path = argv[1];
  const char *infile[8] = {0};
  int infile_idx[8] = {0};
  int n_infiles = 0;
  float fill = 0.5f;
  int iters = 1;
  const char *dump = NULL;
  int perfmode = 4;
  int restore_only = 0;
  int out_mode = 0;
  int post_init_out = 0;
  int use_run_v1 = 0;
  int nout_limit = 0;
  int out_null = 0;
  for (int i = 2; i < argc; i++) {
    if (!strcmp(argv[i], "--fill") && i + 1 < argc) fill = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
    else if (!strcmp(argv[i], "--perfmode") && i + 1 < argc) perfmode = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--restore-only")) restore_only = 1;
    else if (!strcmp(argv[i], "--out-create") && i + 1 < argc) {
      const char *m = argv[++i];
      out_mode = !strcmp(m, "size") ? 1 : !strcmp(m, "buffer") ? 2 : 0;
    }
    else if (!strcmp(argv[i], "--post-init-out")) post_init_out = 1;
    else if (!strcmp(argv[i], "--run-v1")) use_run_v1 = 1;
    else if (!strcmp(argv[i], "--nout") && i + 1 < argc) nout_limit = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--out-null")) out_null = 1;
    else if (!strcmp(argv[i], "--infile") && i + 1 < argc && n_infiles < 8) {
      char *spec = argv[++i];
      char *colon = strchr(spec, ':');
      if (!colon) {
        fprintf(stderr, "bad --infile spec %s (want idx:path)\n", spec);
        return 1;
      }
      *colon = 0;
      infile_idx[n_infiles] = atoi(spec);
      infile[n_infiles] = colon + 1;
      n_infiles++;
    } else {
      fprintf(stderr, "unknown arg %s\n", argv[i]);
      return 1;
    }
  }

  void *tensor = open_lib("libai_fmk_tensor.so");
  void *core = open_lib("libai_fmk_model_runtime_core.so");
  void *hcl = open_lib("libai_fmk_hcl_model_runtime.so");
  restore = (fn_restore)must(core, "HIAI_MR_BuiltModel_RestoreFromFile");
  in_num = (fn_num)must(core, "HIAI_MR_BuiltModel_GetInputTensorNum");
  out_num = (fn_num)must(core, "HIAI_MR_BuiltModel_GetOutputTensorNum");
  in_desc = (fn_desc)must(core, "HIAI_MR_BuiltModel_GetInputTensorDesc");
  out_desc = (fn_desc)must(core, "HIAI_MR_BuiltModel_GetOutputTensorDesc");
  in_name = (fn_name)must(core, "HIAI_MR_BuiltModel_GetInputTensorName");
  out_name = (fn_name)must(core, "HIAI_MR_BuiltModel_GetOutputTensorName");
  opts_create = (fn_opts_create)must(core, "HIAI_MR_ModelInitOptions_Create");
  set_perf = (fn_opts_setperf)must(hcl, "HIAI_HCL_ModelInitOptions_SetPerfMode");
  mgr_create = (fn_mgr_create)must(core, "HIAI_MR_ModelManager_Create");
  mgr_destroy = (fn_mgr_destroy)must(core, "HIAI_MR_ModelManager_Destroy");
  mgr_init = (fn_mgr_init)must(core, "HIAI_MR_ModelManager_Init");
  mgr_run = (fn_mgr_run)must(core, "HIAI_MR_ModelManager_Run");
  mgr_deinit = (fn_mgr_deinit)must(core, "HIAI_MR_ModelManager_Deinit");
  desc_dim = (fn_desc_dim)must(tensor, "HIAI_NDTensorDesc_GetDim");
  desc_bytes = (fn_desc_bytes)must(tensor, "HIAI_NDTensorDesc_GetByteSize");
  buf_create = (fn_buf_create)must(hcl, "HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc");
  buf_data = (fn_buf_data)must(hcl, "HIAI_MR_NDTensorBuffer_GetData");
  buf_size = (fn_buf_size)must(hcl, "HIAI_MR_NDTensorBuffer_GetSize");
  buf_fd = (fn_buf_fd)must(hcl, "HIAI_MR_NDTensorBuffer_GetFd");
  buf_destroy = (fn_buf_destroy)must(hcl, "HIAI_MR_NDTensorBuffer_Destroy");
  buf_create_size = (fn_buf_create_size)dlsym(hcl, "HIAI_MR_NDTensorBuffer_CreateFromSize");
  buf_create_buffer =
      (fn_buf_create_buffer)dlsym(hcl, "HIAI_MR_NDTensorBuffer_CreateFromBuffer");
  run_v1_fn = (fn_mgr_run)dlsym(hcl, "HIAI_HCL_ModelManager_Run");

  double t0 = now_ms();
  void *model = restore(model_path);
  if (!model) {
    fprintf(stderr, "RestoreFromFile(%s) returned NULL\n", model_path);
    return 3;
  }
  printf("[restore] %s in %.1f ms\n", model_path, now_ms() - t0);
  if (restore_only) return 0;

  int ni = in_num(model), no = out_num(model);
  printf("[io] inputs=%d outputs=%d\n", ni, no);
  Slot in[8], out[8];
  memset(out, 0, sizeof out);
  for (int i = 0; i < ni && i < 8; i++) fill_print(model, 1, i, &in[i], 0);
  if (!post_init_out && !out_null)
    for (int i = 0; i < no && i < 8; i++) fill_print(model, 0, i, &out[i], out_mode);
  if (out_null) printf("[out] passing NULL array — let Run allocate/save tensors\n");

  // feed inputs
  for (int i = 0; i < ni && i < 8; i++) {
    const char *path = NULL;
    for (int f = 0; f < n_infiles; f++)
      if (infile_idx[f] == i) path = infile[f];
    if (path) {
      FILE *fp = fopen(path, "rb");
      if (!fp) {
        fprintf(stderr, "cannot open infile %s\n", path);
        return 1;
      }
      size_t got = fread(in[i].data, 1, in[i].bytes, fp);
      fclose(fp);
      printf("[in %d] fed %zu bytes from %s\n", i, got, path);
      if (got != in[i].bytes)
        fprintf(stderr, "WARN: infile %zu bytes != desc %zu bytes\n", got, in[i].bytes);
    } else {
      float *f = (float *)in[i].data;
      for (size_t k = 0; k + 4 <= in[i].bytes; k += 4) f[k / 4] = fill;
      printf("[in %d] filled with %g\n", i, fill);
    }
  }

  void *opts = opts_create();
  if (perfmode >= 0) set_perf(opts, perfmode);
  void *mgr = mgr_create();
  double ti = now_ms();
  int rc = mgr_init(mgr, opts, model, NULL);
  printf("[init] rc=%d in %.1f ms (perfmode req %d)\n", rc, now_ms() - ti, perfmode);
  if (rc != 0) return 3;
  if (post_init_out && !out_null)
    for (int i = 0; i < no && i < 8; i++) fill_print(model, 0, i, &out[i], out_mode);

  for (int it = 0; it < iters; it++) {
    int no_use = (nout_limit > 0 && nout_limit < no) ? nout_limit : no;
    // Run takes ARRAYS OF BUFFER HANDLES — never cast the Slot array itself
    // (that bug read Slot0.data/Slot0.bytes as handles: face's 3rd output
    // dereferenced byte_size 0x1668 as a pointer, SIGSEGV, 2026-12-03).
    void *in_ptrs[8] = {0}, *out_ptrs[8] = {0};
    for (int i = 0; i < ni && i < 8; i++) in_ptrs[i] = in[i].buf;
    for (int i = 0; i < no && i < 8; i++) out_ptrs[i] = out_null ? NULL : out[i].buf;
    double tr = now_ms();
    if (use_run_v1 && run_v1_fn)
      rc = run_v1_fn(mgr, in_ptrs, (size_t)ni, out_ptrs, (size_t)no_use);
    else
      rc = mgr_run(mgr, in_ptrs, (size_t)ni, out_ptrs, (size_t)no_use);
    double dt = now_ms() - tr;
    printf("[run %d] rc=%d %.1f ms (nOut=%d)\n", it, rc, dt, no_use);
    if (rc != 0) return 3;
  }

  if (dump) {
    int no_use = (nout_limit > 0 && nout_limit < no) ? nout_limit : no;
    for (int i = 0; i < no_use && i < 8; i++) {
      unsigned char *dp = out[i].data;
      size_t bz = out[i].bytes;
      if (out_null) {
        dp = (unsigned char *)buf_data(out[i].buf);
        bz = (size_t)buf_size(out[i].buf);
        printf("[out %d] run-allocated data=%p bytes=%zu fd=%d\n", i, (void *)dp, bz,
               buf_fd(out[i].buf));
      }
      char path[512];
      snprintf(path, sizeof path, "%s_out%d.bin", dump, i);
      FILE *fp = fopen(path, "wb");
      if (!fp) {
        fprintf(stderr, "cannot write %s\n", path);
        return 1;
      }
      fwrite(dp, 1, bz, fp);
      fclose(fp);
      printf("[dump] %s (%zu bytes)\n", path, bz);
    }
  }

  // teardown order proven by the app: buffers -> Deinit -> Destroy
  mgr_deinit(mgr);
  for (int i = 0; i < ni && i < 8; i++)
    if (in[i].buf) buf_destroy(&in[i].buf);
  for (int i = 0; i < no && i < 8; i++)
    if (out[i].buf) buf_destroy(&out[i].buf);
  mgr_destroy(mgr);
  printf("[done] ok\n");
  return 0;
}
