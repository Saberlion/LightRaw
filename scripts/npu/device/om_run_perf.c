#define _POSIX_C_SOURCE 200809L
/* OMC runner with PerfMode=4 (EXTREME). usage: om_run_perf model.omc out_prefix [inputs...] */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/ioctl.h>
#include <stdint.h>
typedef void *(*RestoreModel)(const char *);
typedef int (*TensorCount)(void *);
typedef void *(*TensorDesc)(void *, int);
typedef void *(*CreateObject)(void);
typedef int (*InitModel)(void *, const void *, const void *, void *);
typedef void *(*CreateBuffer)(const void *);
typedef size_t (*BufferSize)(const void *);
typedef void *(*BufferData)(const void *);
typedef int (*RunModel)(const void *, void **, unsigned, void **, unsigned);
typedef int (*SetPerfMode)(void *, int);
typedef int (*BufferGetFd)(void *);
enum { MAX_TENSORS = 256 };
static int read_tensor(const char *p, void *d, size_t s){ FILE*f=fopen(p,"rb"); if(!f){perror(p);return 0;} int ok=fread(d,1,s,f)==s&&fgetc(f)==EOF&&!ferror(f); fclose(f); if(!ok)fprintf(stderr,"%s: want %zu bytes\n",p,s); return ok; }
/* DMA-buf cache maintenance, mirroring the app's proven dma_buf_sync (ohos_integration.rs).
 * Without it the NPU reads stale (zero) input after a CPU write and the CPU reads stale
 * output, which makes non-zero-input standalone numerical tests silently wrong. */
static BufferGetFd g_getfd = NULL;
static void sync_buf(void *buf){
  if(!g_getfd||!buf) return;
  int fd=g_getfd(buf); if(fd<0) return;
  const unsigned long DMA_BUF_IOCTL_SYNC=0x40086200UL;
  uint64_t start=1|2, end=1|2|4;
  ioctl(fd,DMA_BUF_IOCTL_SYNC,&start);
  ioctl(fd,DMA_BUF_IOCTL_SYNC,&end);
}
int main(int argc,char**argv){
  if(argc<3){fprintf(stderr,"usage: %s model.omc out_prefix [inputs...]\n",argv[0]);return 64;}
  void*lib=dlopen("libhiai.so",RTLD_NOW|RTLD_GLOBAL); if(!lib){fprintf(stderr,"dlopen: %s\n",dlerror());return 1;}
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
  SetPerfMode setperf=(SetPerfMode)dlsym(lib,"HIAI_MR_ModelInitOptions_SetPerfMode");
  g_getfd=(BufferGetFd)dlsym(lib,"HIAI_MR_NDTensorBuffer_GetFd");
  if(!g_getfd){ void*hcl=dlopen("libai_fmk_hcl_model_runtime.so",RTLD_NOW); if(hcl) g_getfd=(BufferGetFd)dlsym(hcl,"HIAI_MR_NDTensorBuffer_GetFd"); }
  if(!g_getfd) fprintf(stderr,"warning: NDTensorBuffer_GetFd absent; input/output cache NOT synced\n");
  void*model=restore(argv[1]); if(!model){fprintf(stderr,"restore failed\n");return 2;}
  int ni=inputs(model),no=outputs(model);
  if(ni!=argc-3){fprintf(stderr,"need %d inputs got %d\n",ni,argc-3);return 64;}
  void*mgr=mgrc(); void*opt=optc();
  if(setperf){ int mode=4; const char*env=getenv("PERF_MODE"); if(env)mode=atoi(env); int rc=setperf(opt,mode); fprintf(stderr,"SetPerfMode(%d) rc=%d\n",mode,rc); } else fprintf(stderr,"SetPerfMode symbol absent\n");
  /* Optional runtime profiling: OM_PROFILE_DIR=<dir> asks the runtime (via its
   * "operation and maintenance" options, type 1 = profiling) to write profiling data for
   * this model into <dir>. The files it writes are what the per-kernel analysis uses. */
  {const char*pdir=getenv("OM_PROFILE_DIR");
   if(pdir){void*(*omc)(void)=dlsym(lib,"HIAI_MR_ModelInitOmOptions_Create");
     int(*omtype)(void*,int)=dlsym(lib,"HIAI_MR_ModelInitOmOptions_SetOmType");
     int(*omdir)(void*,const char*)=dlsym(lib,"HIAI_MR_ModelInitOmOptions_SetOmOutDir");
     int(*setom)(void*,void*)=dlsym(lib,"HIAI_MR_ModelInitOptions_SetOmOptions");
     if(omc&&omtype&&omdir&&setom){void*om=omc();int a=omtype(om,1),b=omdir(om,pdir),c=setom(opt,om);
       fprintf(stderr,"profiling options: type rc=%d dir rc=%d set rc=%d -> %s\n",a,b,c,pdir);}
     else fprintf(stderr,"profiling options: symbols absent\n");}}
  int st=init(mgr,opt,model,NULL); if(st){fprintf(stderr,"init failed: %d\n",st);return 3;}
  void*in[MAX_TENSORS]={0}; void*out[MAX_TENSORS]={0};
  for(int i=0;i<ni;i++){const void*d=idesc(model,i);in[i]=d?bcreate(d):0;void*p=in[i]?bdata(in[i]):0;size_t s=in[i]?bsize(in[i]):0;if(!p||!s||!read_tensor(argv[3+i],p,s))return 4;}
  for(int i=0;i<ni;i++) sync_buf(in[i]);
  for(int i=0;i<no;i++){const void*d=odesc(model,i);out[i]=d?bcreate(d):0;}
  struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
  st=run(mgr,in,(unsigned)ni,out,(unsigned)no);
  clock_gettime(CLOCK_MONOTONIC,&t1);
  double ms=(t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6;
  printf("Run = %d, %.3f ms, outputs=%d\n",st,ms,no);
  if(st)return 5;
  for(int i=0;i<no;i++) sync_buf(out[i]);
  for(int i=0;i<no;i++){void*p=bdata(out[i]);size_t s=bsize(out[i]);char path[4096];snprintf(path,sizeof(path),"%s.%d.bin",argv[2],i);FILE*f=fopen(path,"wb");if(f){fwrite(p,1,s,f);fclose(f);}}
  return 0;
}
