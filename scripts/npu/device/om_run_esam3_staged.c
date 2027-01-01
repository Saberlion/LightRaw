#define _POSIX_C_SOURCE 200809L
/* ESAM3 staged decoder end-to-end runner (Mate 80): 6 NPU stages (HIAI) + geometry
 * and 5 glue graphs (CPU ORT), exchanging tensors BY ONNX NAME (mirrors
 * processing.rs::esam3_decoder_staged_npu). Missing inputs are auto-seeded with zeros
 * (exemplar_mask with ones), so it runs standalone without the image/text encoders.
 * usage: om_run_esam3_staged out_prefix iters model_dir
 * Needs libonnxruntime.so (+ .so.1 symlink) in model_dir / LD_LIBRARY_PATH.
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "onnxruntime_c_api.h"

typedef void *(*RestoreModel)(const char *);
typedef int (*TensorCount)(void *);
typedef void *(*TensorDesc)(void *, int);
typedef int (*TensorName)(void *, int, char *, unsigned);
typedef void *(*CreateObject)(void);
typedef int (*InitModel)(void *, const void *, const void *, void *);
typedef int (*RunModel)(const void *, void **, unsigned, void **, unsigned);
typedef int (*SetInt)(void *, int);
typedef int (*OneArg)(void *);
typedef int (*FreeHandle)(void **);
typedef void *(*CreateBuffer)(const void *);
typedef size_t (*BufferSize)(const void *);
typedef void *(*BufferData)(const void *);

static const OrtApi *g;
static OrtAllocator *alloc;
static OrtMemoryInfo *mi;

enum { MAXT = 512, MAXIN = 32, NSEG = 6, NGLUE = 5 };
typedef struct { char name[256]; void *data; size_t bytes; int64_t shape[8]; int ndim; int dt; int esz; } T;
static T map[MAXT]; static int nmap = 0;
static T *map_find(const char *n){ for(int i=0;i<nmap;i++) if(!strcmp(map[i].name,n)) return &map[i]; return NULL; }
static T *map_put(const char *n, void *data, size_t bytes, int64_t *shape, int ndim, int dt, int esz){
  T *e = map_find(n); if(!e){ if(nmap>=MAXT) return NULL; e=&map[nmap++]; }
  else free(e->data);
  strncpy(e->name,n,255); e->name[255]=0; e->data=malloc(bytes); memcpy(e->data,data,bytes); e->bytes=bytes;
  e->ndim=ndim; for(int i=0;i<ndim&&i<8;i++) e->shape[i]=shape[i]; e->dt=dt; e->esz=esz; return e;
}
static T *map_seed(const char *n, size_t bytes, int64_t *shape, int ndim, int dt, int esz){
  T *e=map_find(n); if(e) return e;
  if(nmap>=MAXT) return NULL; e=&map[nmap++];
  strncpy(e->name,n,255); e->name[255]=0; e->bytes=bytes; e->data=malloc(bytes);
  int ones = !strcmp(n,"exemplar_mask");
  if(ones){ for(size_t i=0;i<bytes;i++) ((unsigned char*)e->data)[i]= (esz==4)?0:1; if(esz==4){ float f=1.0f; for(size_t i=0;i<bytes/4;i++) ((float*)e->data)[i]=f; } }
  else memset(e->data,0,bytes);
  e->ndim=ndim; for(int i=0;i<ndim&&i<8;i++) e->shape[i]=shape[i]; e->dt=dt; e->esz=esz; return e;
}
static int esz_of(int dt){ switch(dt){ case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return 2; case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return 8; case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return 1; default: return 4; } }
static double now_ms(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec/1e6; }

/* run an ORT graph (geometry or glue), feeding inputs by name from the map */
static int run_ort(OrtSession *sess){
  size_t nin=0,nout=0; g->SessionGetInputCount(sess,&nin); g->SessionGetOutputCount(sess,&nout);
  if(nin>MAXIN||nout>MAXIN) return 10;
  OrtValue *iv[MAXIN]={0},*ov[MAXIN]={0}; const char *inm[MAXIN]; char *onm[MAXIN];
  for(size_t i=0;i<nin;i++){
    char *nm=NULL; g->SessionGetInputName(sess,i,alloc,&nm); inm[i]=nm;
    OrtTypeInfo *ti=NULL; g->SessionGetInputTypeInfo(sess,i,&ti);
    const OrtTensorTypeAndShapeInfo *ts=NULL; g->CastTypeInfoToTensorInfo(ti,&ts);
    size_t nd=0; g->GetDimensionsCount(ts,&nd); int64_t sh[8]; for(int k=0;k<8;k++) sh[k]=1;
    g->GetDimensions(ts,sh,(size_t)(nd<8?nd:8));
    ONNXTensorElementDataType dt; g->GetTensorElementType(ts,&dt);
    size_t numel=1; for(size_t k=0;k<nd;k++){ if(sh[k]>0) numel*=(size_t)sh[k]; }
    int esz=esz_of(dt); size_t bytes=numel*esz;
    T *e=map_find(nm); if(!e) e=map_seed(nm,bytes,sh,(int)nd,(int)dt,esz);
    if(e->bytes!=bytes){fprintf(stderr,"ORT input %s bytes %zu want %zu\n",nm,e->bytes,bytes);return 12;}
    /* use the ORT-expected shape: HIAI-sourced tensors are stored flat (ndim 0) */
    g->CreateTensorWithDataAsOrtValue(mi,e->data,e->bytes,sh,(int)nd,(ONNXTensorElementDataType)dt,&iv[i]);
    g->ReleaseTypeInfo(ti);
  }
  for(size_t i=0;i<nout;i++) g->SessionGetOutputName(sess,i,alloc,&onm[i]);
  OrtStatus *st=g->Run(sess,NULL,inm,(const OrtValue *const*)iv,nin,(const char *const*)onm,nout,ov);
  if(st){ fprintf(stderr,"ORT run: %s\n",g->GetErrorMessage(st)); return 11; }
  for(size_t i=0;i<nout;i++){
    void *od=NULL; g->GetTensorMutableData(ov[i],&od);
    OrtTensorTypeAndShapeInfo *info=NULL; g->GetTensorTypeAndShape(ov[i],&info);
    size_t numel=0,nd=0; g->GetTensorShapeElementCount(info,&numel); g->GetDimensionsCount(info,&nd);
    int64_t sh[8]; g->GetDimensions(info,sh,(size_t)(nd<8?nd:8));
    ONNXTensorElementDataType dt; g->GetTensorElementType(info,&dt); int esz=esz_of(dt);
    map_put(onm[i],od,numel*esz,sh,(int)nd,(int)dt,esz);
    g->ReleaseTensorTypeAndShapeInfo(info);
  }
  for(size_t i=0;i<nin;i++) if(iv[i]) g->ReleaseValue(iv[i]);
  for(size_t i=0;i<nout;i++) if(ov[i]) g->ReleaseValue(ov[i]);
  return 0;
}

int main(int argc,char**argv){
  if(argc<4){ fprintf(stderr,"usage: %s out_prefix iters model_dir\n",argv[0]); return 64; }
  const char*outpre=argv[1]; int iters=atoi(argv[2]); const char*dir=argv[3]; if(iters<1)iters=1;
  void*lib=dlopen("libhiai.so",RTLD_NOW|RTLD_GLOBAL); if(!lib){fprintf(stderr,"dlopen libhiai: %s\n",dlerror());return 1;}
  RestoreModel restore=(RestoreModel)dlsym(lib,"HIAI_MR_BuiltModel_RestoreFromFile");
  TensorCount icount=(TensorCount)dlsym(lib,"HIAI_MR_BuiltModel_GetInputTensorNum");
  TensorCount ocount=(TensorCount)dlsym(lib,"HIAI_MR_BuiltModel_GetOutputTensorNum");
  TensorDesc idesc=(TensorDesc)dlsym(lib,"HIAI_MR_BuiltModel_GetInputTensorDesc");
  TensorDesc odesc=(TensorDesc)dlsym(lib,"HIAI_MR_BuiltModel_GetOutputTensorDesc");
  TensorName iname=(TensorName)dlsym(lib,"HIAI_MR_BuiltModel_GetInputTensorName");
  TensorName oname=(TensorName)dlsym(lib,"HIAI_MR_BuiltModel_GetOutputTensorName");
  CreateObject optc=(CreateObject)dlsym(lib,"HIAI_MR_ModelInitOptions_Create");
  CreateObject mgrc=(CreateObject)dlsym(lib,"HIAI_MR_ModelManager_Create");
  InitModel init=(InitModel)dlsym(lib,"HIAI_MR_ModelManager_Init");
  RunModel run=(RunModel)dlsym(lib,"HIAI_MR_ModelManager_Run");
  SetInt setperf=(SetInt)dlsym(lib,"HIAI_MR_ModelInitOptions_SetPerfMode");
  OneArg deinit=(OneArg)dlsym(lib,"HIAI_MR_ModelManager_Deinit");
  FreeHandle mgrd=(FreeHandle)dlsym(lib,"HIAI_MR_ModelManager_Destroy");
  FreeHandle optd=(FreeHandle)dlsym(lib,"HIAI_MR_ModelInitOptions_Destroy");
  FreeHandle bmod=(FreeHandle)dlsym(lib,"HIAI_MR_BuiltModel_Destroy");
  CreateBuffer bcreate=(CreateBuffer)dlsym(lib,"HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc");
  BufferSize bsize=(BufferSize)dlsym(lib,"HIAI_MR_NDTensorBuffer_GetSize");
  BufferData bdata=(BufferData)dlsym(lib,"HIAI_MR_NDTensorBuffer_GetData");
  FreeHandle bfree=(FreeHandle)dlsym(lib,"HIAI_MR_NDTensorBuffer_Destroy");
  if(!iname||!oname){ fprintf(stderr,"HIAI tensor-name symbols absent\n"); return 1; }
  /* ORT init */
  g=OrtGetApiBase()->GetApi(ORT_API_VERSION);
  OrtEnv *env=NULL; g->CreateEnv(ORT_LOGGING_LEVEL_FATAL,"esam3",&env);
  OrtSessionOptions *opts=NULL; g->CreateSessionOptions(&opts); g->SetIntraOpNumThreads(opts,4); g->SetSessionGraphOptimizationLevel(opts,ORT_ENABLE_ALL);
  g->GetAllocatorWithDefaultOptions(&alloc); g->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&mi);
  char path[4096];
  snprintf(path,sizeof path,"%s/efficientsam3_ev_m_decoder_geo.onnx",dir);
  OrtSession *geo=NULL; OrtStatus *st=g->CreateSession(env,path,opts,&geo);
  if(st){fprintf(stderr,"geo session: %s\n",g->GetErrorMessage(st));return 2;}
  OrtSession *glue[NGLUE];
  for(int k=0;k<NGLUE;k++){ snprintf(path,sizeof path,"%s/efficientsam3_ev_m_decoder_glue%d.onnx",dir,k+1);
    st=g->CreateSession(env,path,opts,&glue[k]); if(st){fprintf(stderr,"glue%d: %s\n",k+1,g->GetErrorMessage(st));return 2;} }
  /* load stages resident */
  void*model[NSEG],*mgr[NSEG],*inb[NSEG][MAXIN],*outb[NSEG][MAXIN]; int nin[NSEG],no[NSEG];
  for(int s=0;s<NSEG;s++){
    snprintf(path,sizeof path,"%s/efficientsam3_ev_m_decoder_stage%d.om",dir,s);
    model[s]=restore(path); if(!model[s]){fprintf(stderr,"restore stage%d failed\n",s);return 2;}
    nin[s]=icount(model[s]); no[s]=ocount(model[s]);
    mgr[s]=mgrc(); void*opt=optc(); if(setperf)setperf(opt,4);
    int r=init(mgr[s],opt,model[s],NULL); if(r){fprintf(stderr,"init stage%d: %d\n",s,r);return 3;}
    for(int i=0;i<nin[s];i++){const void*d=idesc(model[s],i); inb[s][i]=bcreate(d);}
    for(int i=0;i<no[s];i++){const void*d=odesc(model[s],i); outb[s][i]=bcreate(d);}
    optd(&opt);
  }
  fprintf(stderr,"loaded 6 stages + geo + 5 glue\n");
  for(int it=0;it<iters;it++){
    double t0=now_ms();
    if(run_ort(geo)){fprintf(stderr,"geometry failed\n");return 4;}
    for(int s=0;s<NSEG;s++){
      for(int i=0;i<nin[s];i++){
        char nm[256]={0}; iname(model[s],i,nm,sizeof nm);
        size_t sz=bsize(inb[s][i]);
        T*e=map_find(nm); if(!e) e=map_seed(nm,sz,NULL,0,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,4);
        if(e->bytes!=sz){fprintf(stderr,"stage%d in %s bytes %zu want %zu\n",s,nm,e->bytes,sz);return 5;}
        memcpy(bdata(inb[s][i]),e->data,sz);
      }
      double a=now_ms(); int r=run(mgr[s],inb[s],(unsigned)nin[s],outb[s],(unsigned)no[s]); double b=now_ms();
      if(r){fprintf(stderr,"stage%d run: %d\n",s,r);return 6;}
      for(int o=0;o<no[s];o++){ char nm[256]={0}; oname(model[s],o,nm,sizeof nm);
        map_put(nm,bdata(outb[s][o]),bsize(outb[s][o]),NULL,0,ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,4); }
      printf("stage%d: %.1f ms\n",s,b-a);
      if(s<NGLUE){ if(run_ort(glue[s])){fprintf(stderr,"glue%d failed\n",s+1);return 7;} }
    }
    printf("iter %d: total %.1f ms\n",it,now_ms()-t0); fflush(stdout);
  }
  /* write last stage outputs */
  for(int o=0;o<no[NSEG-1];o++){ char nm[256]={0}; oname(model[NSEG-1],o,nm,sizeof nm);
    char op[4096]; snprintf(op,sizeof op,"%s.%d.bin",outpre,o);
    FILE*f=fopen(op,"wb"); if(f){fwrite(bdata(outb[NSEG-1][o]),1,bsize(outb[NSEG-1][o]),f);fclose(f);}
    printf("wrote %s (%s, %zu bytes)\n",op,nm,bsize(outb[NSEG-1][o])); }
  return 0;
}
