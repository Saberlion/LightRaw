#define _POSIX_C_SOURCE 200809L
/* Sequential chain runner: load model 1, run, feed its outputs to model 2, ...
 * Each model is restored, initialised, run and released in turn (PerfMode 4).
 * usage: om_run_chain out_prefix input.bin model1.om [model2.om ...]
 * The last model's outputs are written to <out_prefix>.<i>.bin.
 * Prints per-model init/run times and the total wall time. */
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
typedef int (*OneArg)(void *);
typedef int (*SetInt)(void *, int);
typedef int (*FreeHandle)(void **);
typedef void *(*CreateBuffer)(const void *);
typedef size_t (*BufferSize)(const void *);
typedef void *(*BufferData)(const void *);
enum { MAX_TENSORS = 64 };
static double now_ms(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec/1e6; }
int main(int argc,char**argv){
  if(argc<4){fprintf(stderr,"usage: %s out_prefix input.bin model1.om [model2.om ...]\n",argv[0]);return 64;}
  void*lib=dlopen("libhiai.so",RTLD_NOW|RTLD_GLOBAL); if(!lib){fprintf(stderr,"dlopen: %s\n",dlerror());return 1;}
  RestoreModel restore=(RestoreModel)dlsym(lib,"HIAI_MR_BuiltModel_RestoreFromFile");
  TensorCount inputs=(TensorCount)dlsym(lib,"HIAI_MR_BuiltModel_GetInputTensorNum");
  TensorCount outputs=(TensorCount)dlsym(lib,"HIAI_MR_BuiltModel_GetOutputTensorNum");
  TensorDesc idesc=(TensorDesc)dlsym(lib,"HIAI_MR_BuiltModel_GetInputTensorDesc");
  TensorDesc odesc=(TensorDesc)dlsym(lib,"HIAI_MR_BuiltModel_GetOutputTensorDesc");
  CreateObject optc=(CreateObject)dlsym(lib,"HIAI_MR_ModelInitOptions_Create");
  CreateObject mgrc=(CreateObject)dlsym(lib,"HIAI_MR_ModelManager_Create");
  InitModel init=(InitModel)dlsym(lib,"HIAI_MR_ModelManager_Init");
  RunModel run=(RunModel)dlsym(lib,"HIAI_MR_ModelManager_Run");
  OneArg deinit=(OneArg)dlsym(lib,"HIAI_MR_ModelManager_Deinit");
  SetInt setperf=(SetInt)dlsym(lib,"HIAI_MR_ModelInitOptions_SetPerfMode");
  FreeHandle mgrd=(FreeHandle)dlsym(lib,"HIAI_MR_ModelManager_Destroy");
  FreeHandle optd=(FreeHandle)dlsym(lib,"HIAI_MR_ModelInitOptions_Destroy");
  FreeHandle bmod=(FreeHandle)dlsym(lib,"HIAI_MR_BuiltModel_Destroy");
  CreateBuffer bcreate=(CreateBuffer)dlsym(lib,"HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc");
  BufferSize bsize=(BufferSize)dlsym(lib,"HIAI_MR_NDTensorBuffer_GetSize");
  BufferData bdata=(BufferData)dlsym(lib,"HIAI_MR_NDTensorBuffer_GetData");
  FreeHandle bfree=(FreeHandle)dlsym(lib,"HIAI_MR_NDTensorBuffer_Destroy");
  int nm=argc-3; double t_start=now_ms(), run_sum=0, init_sum=0;
  void*prev[MAX_TENSORS]={0}; int nprev=0;
  FILE*f=fopen(argv[2],"rb"); if(!f){perror(argv[2]);return 2;}
  fseek(f,0,SEEK_END); long fs=ftell(f); fseek(f,0,SEEK_SET);
  void*first=malloc((size_t)fs);
  if(fread(first,1,(size_t)fs,f)!=(size_t)fs){fprintf(stderr,"short read\n");return 2;}
  fclose(f);
  for(int m=0;m<nm;m++){
    double t0=now_ms();
    void*model=restore(argv[3+m]); if(!model){fprintf(stderr,"restore failed: %s\n",argv[3+m]);return 2;}
    int ni=inputs(model),no=outputs(model);
    if(m>0&&ni!=nprev){fprintf(stderr,"model %d needs %d inputs, have %d\n",m,ni,nprev);return 3;}
    void*mgr=mgrc(); void*opt=optc(); if(setperf)setperf(opt,4);
    int st=init(mgr,opt,model,NULL); if(st){fprintf(stderr,"init failed: %d\n",st);return 3;}
    double t1=now_ms(); init_sum+=t1-t0;
    void*in[MAX_TENSORS]={0},*out[MAX_TENSORS]={0};
    for(int i=0;i<ni;i++){
      const void*d=idesc(model,i); in[i]=bcreate(d); void*p=bdata(in[i]); size_t s=bsize(in[i]);
      if(m==0){ if(s!=(size_t)fs){fprintf(stderr,"input %d wants %zu bytes, file has %ld\n",i,s,fs);return 4;} memcpy(p,first,(size_t)fs); }
      else { size_t ps=bsize(prev[i]); if(ps!=s){fprintf(stderr,"model %d input %d: %zu bytes, previous output %zu\n",m,i,s,ps);return 4;} memcpy(p,bdata(prev[i]),s); }
    }
    for(int i=0;i<no;i++){const void*d=odesc(model,i); out[i]=bcreate(d);}
    double t2=now_ms(); st=run(mgr,in,(unsigned)ni,out,(unsigned)no); double t3=now_ms(); run_sum+=t3-t2;
    if(st){fprintf(stderr,"model %d run failed: %d\n",m,st);return 5;}
    printf("model %d: init %.1f ms, run %.1f ms\n",m,t1-t0,t3-t2); fflush(stdout);
    for(int i=0;i<ni;i++) bfree(&in[i]);
    deinit(mgr);
    for(int i=0;i<nprev;i++) bfree(&prev[i]);
    nprev=no; for(int i=0;i<no;i++) prev[i]=out[i];
    bmod(&model); mgrd(&mgr); optd(&opt);
  }
  double t_end=now_ms();
  for(int i=0;i<nprev;i++){
    char path[4096]; snprintf(path,sizeof path,"%s.%d.bin",argv[1],i);
    FILE*o=fopen(path,"wb"); if(o){fwrite(bdata(prev[i]),1,bsize(prev[i]),o);fclose(o);}
    bfree(&prev[i]);
  }
  printf("chain: %d models, init sum %.1f ms, run sum %.1f ms, total %.1f ms\n",nm,init_sum,run_sum,t_end-t_start);
  free(first);
  return 0;
}
