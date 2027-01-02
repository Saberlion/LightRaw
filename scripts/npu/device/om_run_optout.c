#define _POSIX_C_SOURCE 200809L
/* OMC/OM runner with optional HCL tuning knobs, for A/B timing probes.
 * usage: om_run_opt model out_prefix [inputs...]
 * env:   NPU_CORES=n   -> HIAI_HCL_ModelInitOptions_SetNpuCoreNum (npu core count)
 *        REUSE_PLAN=p  -> TuningConfig.SetDeviceMemoryReusePlan (1 = LOW: more memory,
 *                         faster; 2 = HIGH: less memory, slower), attached through
 *                         ModelBuildOptions on the init options.
 *        PRECISION_MODE=0|1 -> ModelBuildOptions.SetPrecisionModeOption
 *        FORMAT_MODE=n     -> ModelBuildOptions.SetFormatModeOption
 *        TUNING_STRATEGY=n -> ModelBuildOptions.SetTuningStrategy
 *        PERF=m        -> perf mode (default 4)
 * The HCL setters are resolved by name at runtime; a missing symbol is reported
 * and skipped. Their signatures were inferred from the naming convention and
 * cann-local-lm's headers for the NNRt-level equivalents - use for probing only. */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
typedef void *(*RestoreModel)(const char *);
typedef int (*TensorCount)(void *);
typedef void *(*TensorDesc)(void *, int);
typedef void *(*CreateObject)(void);
typedef int (*InitModel)(void *, const void *, const void *, void *);
typedef void *(*CreateBuffer)(const void *);
typedef size_t (*BufferSize)(const void *);
typedef void *(*BufferData)(const void *);
typedef int (*RunModel)(const void *, void **, unsigned, void **, unsigned);
typedef int (*SetInt)(void *, int);
typedef int (*GetOne)(void *);
typedef int (*SetPtr)(void *, void *);
enum { MAX_TENSORS = 256 };
static void *sym(void *lib, const char *name) { return lib ? dlsym(lib, name) : 0; }
static int env_int(const char *name, int fallback) { const char *v = getenv(name); return v && *v ? atoi(v) : fallback; }
static int read_tensor(const char *p, void *d, size_t s){ FILE*f=fopen(p,"rb"); if(!f){perror(p);return 0;} int ok=fread(d,1,s,f)==s&&fgetc(f)==EOF&&!ferror(f); fclose(f); if(!ok)fprintf(stderr,"%s: want %zu bytes\n",p,s); return ok; }
int main(int argc,char**argv){
  if(argc<3){fprintf(stderr,"usage: %s model out_prefix [inputs...]\n",argv[0]);return 64;}
  void*lib=dlopen("libhiai.so",RTLD_NOW|RTLD_GLOBAL); if(!lib){fprintf(stderr,"dlopen: %s\n",dlerror());return 1;}
  void*hcl=dlopen("libai_fmk_hcl_model_runtime.so",RTLD_NOW);
  RestoreModel restore=(RestoreModel)dlsym(lib,"HIAI_MR_BuiltModel_RestoreFromFile");
  TensorCount inputs=(TensorCount)dlsym(lib,"HIAI_MR_BuiltModel_GetInputTensorNum");
  TensorCount outputs=(TensorCount)dlsym(lib,"HIAI_MR_BuiltModel_GetOutputTensorNum");
  TensorDesc idesc=(TensorDesc)dlsym(lib,"HIAI_MR_BuiltModel_GetInputTensorDesc");
  TensorDesc odesc=(TensorDesc)dlsym(lib,"HIAI_MR_BuiltModel_GetOutputTensorDesc");
  CreateObject optc=(CreateObject)dlsym(lib,"HIAI_MR_ModelInitOptions_Create");
  CreateObject mgrc=(CreateObject)dlsym(lib,"HIAI_MR_ModelManager_Create");
  InitModel init=(InitModel)dlsym(lib,"HIAI_MR_ModelManager_Init");
  CreateBuffer bcreate=(CreateBuffer)dlsym(lib,"HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc");
  BufferSize bsize=(BufferSize)dlsym(lib,"HIAI_MR_NDTensorBuffer_GetSize");
  BufferData bdata=(BufferData)dlsym(lib,"HIAI_MR_NDTensorBuffer_GetData");
  RunModel run=(RunModel)dlsym(lib,"HIAI_MR_ModelManager_Run");
  SetInt setperf=(SetInt)dlsym(lib,"HIAI_MR_ModelInitOptions_SetPerfMode");
  SetInt setcores=(SetInt)sym(hcl,"HIAI_HCL_ModelInitOptions_SetNpuCoreNum");
  SetInt setplan=(SetInt)sym(hcl,"HIAI_HCL_TuningConfig_SetDeviceMemoryReusePlan");
  CreateObject tunec=(CreateObject)sym(hcl,"HIAI_HCL_TuningConfig_Create");
  CreateObject buildc=(CreateObject)sym(hcl,"HIAI_HCL_ModelBuildOptions_Create");
  SetPtr setbuild=(SetPtr)sym(hcl,"HIAI_HCL_ModelInitOptions_SetBuildOptions");
  SetPtr settune=(SetPtr)sym(hcl,"HIAI_HCL_ModelBuildOptions_SetTuningConfig");
  void*model=restore(argv[1]); if(!model){fprintf(stderr,"restore failed\n");return 2;}
  int ni=inputs(model),no=outputs(model);
  if(ni!=argc-3){fprintf(stderr,"need %d inputs got %d\n",ni,argc-3);return 64;}
  void*mgr=mgrc(); void*opt=optc();
  int perf=env_int("PERF",4);
  if(setperf){ int rc=setperf(opt,perf); fprintf(stderr,"SetPerfMode(%d) rc=%d\n",perf,rc); }
  int cores=env_int("NPU_CORES",0);
  if(cores){ if(setcores){ int rc=setcores(opt,cores); fprintf(stderr,"SetNpuCoreNum(%d) rc=%d\n",cores,rc);} else fprintf(stderr,"SetNpuCoreNum symbol absent\n"); }
  int plan=env_int("REUSE_PLAN",0);
  if(plan){
    if(setplan&&tunec&&buildc&&setbuild&&settune){
      void*t=tunec(); void*b=buildc();
      int r1=setplan(t,plan); int r2=settune(b,t); int r3=setbuild(opt,b);
      fprintf(stderr,"ReusePlan(%d): tuning rc=%d, attach rc=%d, build-opt rc=%d\n",plan,r1,r2,r3);
    } else fprintf(stderr,"ReusePlan symbols incomplete\n");
  }
  int precision=env_int("PRECISION_MODE",-1), format=env_int("FORMAT_MODE",-1);
  int tuning=env_int("TUNING_STRATEGY",-1);
  if(precision>=0||format>=0||tuning>=0){
    SetInt setprec=(SetInt)sym(hcl,"HIAI_HCL_ModelBuildOptions_SetPrecisionModeOption");
    SetInt setfmt=(SetInt)sym(hcl,"HIAI_HCL_ModelBuildOptions_SetFormatModeOption");
    GetOne getprec=(GetOne)sym(hcl,"HIAI_HCL_ModelBuildOptions_GetPrecisionModeOption");
    GetOne getfmt=(GetOne)sym(hcl,"HIAI_HCL_ModelBuildOptions_GetFormatModeOption");
    if(buildc&&setbuild){
      void*b=buildc();
      if(precision>=0){int rc=setprec?setprec(b,precision):-999;fprintf(stderr,"PrecisionMode(%d) rc=%d get=%d\n",precision,rc,getprec?getprec(b):-999);}
      if(format>=0){int rc=setfmt?setfmt(b,format):-999;fprintf(stderr,"FormatMode(%d) rc=%d get=%d\n",format,rc,getfmt?getfmt(b):-999);}
      if(tuning>=0){
        SetInt setts=(SetInt)sym(hcl,"HIAI_HCL_ModelBuildOptions_SetTuningStrategy");
        GetOne getts=(GetOne)sym(hcl,"HIAI_HCL_ModelBuildOptions_GetTuningStrategy");
        int rc=setts?setts(b,tuning):-999;fprintf(stderr,"TuningStrategy(%d) rc=%d get=%d\n",tuning,rc,getts?getts(b):-999);
      }
      int rc=setbuild(opt,b); fprintf(stderr,"attach build options rc=%d\n",rc);
    } else fprintf(stderr,"build option symbols incomplete\n");
  }
  struct timespec ta,tb; clock_gettime(CLOCK_MONOTONIC,&ta);
  int st=init(mgr,opt,model,NULL); clock_gettime(CLOCK_MONOTONIC,&tb);
  fprintf(stderr,"init=%d in %.1f ms\n",st,(tb.tv_sec-ta.tv_sec)*1e3+(tb.tv_nsec-ta.tv_nsec)/1e6);
  if(st){return 3;}
  void*in[MAX_TENSORS]={0}; void*out[MAX_TENSORS]={0};
  for(int i=0;i<ni;i++){const void*d=idesc(model,i);in[i]=d?bcreate(d):0;void*p=in[i]?bdata(in[i]):0;size_t s=in[i]?bsize(in[i]):0;if(!p||!s||!read_tensor(argv[3+i],p,s))return 4;}
  for(int i=0;i<no;i++){const void*d=odesc(model,i);out[i]=d?bcreate(d):0;}
  struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
  st=run(mgr,in,(unsigned)ni,out,(unsigned)no);
  clock_gettime(CLOCK_MONOTONIC,&t1);
  double ms=(t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6;
  printf("Run = %d, %.3f ms, outputs=%d\n",st,ms,no);
  if(st)return 5;
  for(int i=0;i<no;i++){void*p=bdata(out[i]);size_t s=bsize(out[i]);char path[4096];snprintf(path,sizeof(path),"%s.%d.bin",argv[2],i);FILE*f=fopen(path,"wb");if(f){fwrite(p,1,s,f);fclose(f);}}
  return 0;
}
