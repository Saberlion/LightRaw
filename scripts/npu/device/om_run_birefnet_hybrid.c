#define _POSIX_C_SOURCE 200809L
/* BiRefNet hybrid chain runner (Mate 80): plan-driven, NPU phases (.om, HIAI) +
 * GridSample sampling kernels (.onnx, CPU ORT). Tensors keyed by plan id, shapes tracked
 * so NPU<->ORT handoffs work. usage: om_run_birefnet_hybrid plan.txt input.bin out.bin iters
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <unistd.h>
#include "onnxruntime_c_api.h"

/* Built-in CPU DeformableSample (deform_sample.c), replaces ORT GridSample kernels. */
void deformable_sample(const unsigned char*,const unsigned char*,const unsigned char*,unsigned char*,int,int,int,int,int,int);

typedef void *(*RestoreModel)(const char *);
typedef int (*TensorCount)(void *);
typedef void *(*TensorDesc)(void *, int);
typedef int (*DescDimNum)(void *);
typedef int (*DescDim)(void *, unsigned);
typedef void *(*CreateObject)(void);
typedef int (*InitModel)(void *, const void *, const void *, void *);
typedef int (*RunModel)(const void *, void **, unsigned, void **, unsigned);
typedef int (*OneArg)(void *);
typedef int (*FreeHandle)(void **);
typedef int (*SetInt)(void *, int);
typedef void *(*CreateBuffer)(const void *);
typedef size_t (*BufferSize)(const void *);
typedef void *(*BufferData)(const void *);

enum { MAX_T = 64, MAX_B = 256, MAX_ID = 256, MAX_NAME = 512, MAX_STEPS = 256, MAX_M = 64, MAX_LINE = 4096 };
typedef struct { char id[MAX_ID]; unsigned char *data; size_t size; int64_t shape[8]; int ndim; int consumers; int produced; int view; } Blob;
typedef struct {
    char path[MAX_NAME]; int is_ort; int is_deform; int d_hp, d_k; int ni, no;
    void *model, *mgr, *opt; void *inbuf[MAX_T], *outbuf[MAX_T]; size_t insz[MAX_T], outsz[MAX_T];
    int64_t inshape[MAX_T][8]; int innd[MAX_T];
    OrtSession *sess; int64_t oshape[MAX_T][8]; int onnd[MAX_T]; int odt[MAX_T]; int idt[MAX_T];
} Model;
typedef struct { Model *m; int n_in, n_out; char in[MAX_T][MAX_ID], out[MAX_T][MAX_ID]; } Step;
static Blob blobs[MAX_B]; static int nblobs;
static Model models[MAX_M]; static int nmodels;
static Step steps[MAX_STEPS]; static int nsteps;
static const OrtApi *g; static OrtAllocator *oalloc; static OrtMemoryInfo *omi;
static double now_ms(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec/1e6; }
static void die(const char*m,const char*x){ fprintf(stderr,"%s: %s\n",m,x); exit(1); }
static Blob *blob_find(const char*id){ for(int i=0;i<nblobs;i++) if(!strcmp(blobs[i].id,id)) return &blobs[i]; return NULL; }
static Blob *blob_get(const char*id){ Blob*b=blob_find(id); if(b) return b; if(nblobs>=MAX_B) die("too many blobs",id); b=&blobs[nblobs++]; memset(b,0,sizeof*b); strncpy(b->id,id,MAX_ID-1); return b; }
static void free_owned(Blob*b){ if(b->data&&!b->view) free(b->data); b->data=NULL; b->view=0; b->size=0; }
static int split_ids(char*s,char dst[][MAX_ID],int max){ int n=0; char*t=strtok(s,","); while(t&&n<max){ strncpy(dst[n],t,MAX_ID-1); dst[n][MAX_ID-1]=0; n++; t=strtok(NULL,","); } return n; }
static Model *model_get(const char*dir,const char*name){ for(int i=0;i<nmodels;i++){ const char*p=strrchr(models[i].path,'/'); if(!strcmp(p?p+1:models[i].path,name)) return &models[i]; } return NULL; }
static int esz_of(int dt){ switch(dt){ case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return 2; case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return 8; case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return 1; default: return 4; } }

int main(int argc,char**argv){
  if(argc<5){ fprintf(stderr,"usage: %s plan.txt input.bin out.bin iters\n",argv[0]); return 64; }
  const char*plan=argv[1],*inpath=argv[2],*outpath=argv[3]; int iters=atoi(argv[4]); if(iters<1)iters=1;
  char dir[MAX_NAME]; snprintf(dir,sizeof dir,"%s",plan); char*sl=strrchr(dir,'/'); if(sl)*sl=0; else snprintf(dir,sizeof dir,".");
  FILE*pf=fopen(plan,"r"); if(!pf) die("open plan",plan);
  char line[MAX_LINE];
  while(fgets(line,sizeof line,pf)){
    char*p=line; while(*p==' '||*p=='\t')p++; if(*p=='\n'||*p=='#'||*p==0)continue;
    if(nsteps>=MAX_STEPS) die("too many steps",plan);
    Step*st=&steps[nsteps];
    char*m=strtok(p," \t\n"),*in=strtok(NULL," \t\n"),*out=strtok(NULL," \t\n");
    if(!m||!in||!out) die("bad plan line",line);
    Model*mod=model_get(dir,m);
    if(!mod){ mod=&models[nmodels++]; memset(mod,0,sizeof*mod);
      if(m[0]=='/') snprintf(mod->path,sizeof mod->path,"%s",m); else snprintf(mod->path,sizeof mod->path,"%s/%s",dir,m);
      const char*dot=strrchr(m,'.'); mod->is_ort = dot && !strcmp(dot,".onnx");
      mod->is_deform = dot && !strcmp(dot,".deform");
      if(mod->is_deform){ const char*us=strrchr(m,'_'); int hp=0,k=0; if(us&&sscanf(us+1,"%dx%d",&hp,&k)==2){mod->d_hp=hp;mod->d_k=k;} mod->ni=3; mod->no=1; } }
    st->m=mod; st->n_in=split_ids(in,st->in,MAX_T); st->n_out=split_ids(out,st->out,MAX_T); nsteps++;
  }
  fclose(pf);
  for(int s=0;s<nsteps;s++) for(int i=0;i<steps[s].n_in;i++) blob_get(steps[s].in[i])->consumers++;
  for(int s=0;s<nsteps;s++) for(int i=0;i<steps[s].n_out;i++) blob_get(steps[s].out[i])->produced=1;
  /* HIAI */
  void*lib=dlopen("libhiai.so",RTLD_NOW|RTLD_GLOBAL); if(!lib){fprintf(stderr,"dlopen: %s\n",dlerror());return 1;}
  RestoreModel restore=(RestoreModel)dlsym(lib,"HIAI_MR_BuiltModel_RestoreFromFile");
  TensorCount ni_fn=(TensorCount)dlsym(lib,"HIAI_MR_BuiltModel_GetInputTensorNum");
  TensorCount no_fn=(TensorCount)dlsym(lib,"HIAI_MR_BuiltModel_GetOutputTensorNum");
  TensorDesc idesc=(TensorDesc)dlsym(lib,"HIAI_MR_BuiltModel_GetInputTensorDesc");
  TensorDesc odesc=(TensorDesc)dlsym(lib,"HIAI_MR_BuiltModel_GetOutputTensorDesc");
  DescDimNum dnum=(DescDimNum)dlsym(lib,"HIAI_NDTensorDesc_GetDimNum");
  DescDim ddim=(DescDim)dlsym(lib,"HIAI_NDTensorDesc_GetDim");
  CreateObject optc=(CreateObject)dlsym(lib,"HIAI_MR_ModelInitOptions_Create");
  CreateObject mgrc=(CreateObject)dlsym(lib,"HIAI_MR_ModelManager_Create");
  InitModel init=(InitModel)dlsym(lib,"HIAI_MR_ModelManager_Init");
  RunModel run=(RunModel)dlsym(lib,"HIAI_MR_ModelManager_Run");
  SetInt setperf=(SetInt)dlsym(lib,"HIAI_MR_ModelInitOptions_SetPerfMode");
  CreateBuffer bcreate=(CreateBuffer)dlsym(lib,"HIAI_MR_NDTensorBuffer_CreateFromNDTensorDesc");
  BufferSize bsize=(BufferSize)dlsym(lib,"HIAI_MR_NDTensorBuffer_GetSize");
  BufferData bdata=(BufferData)dlsym(lib,"HIAI_MR_NDTensorBuffer_GetData");
  FreeHandle bfree=(FreeHandle)dlsym(lib,"HIAI_MR_NDTensorBuffer_Destroy");
  OneArg deinit=(OneArg)dlsym(lib,"HIAI_MR_ModelManager_Deinit");
  FreeHandle mgrd=(FreeHandle)dlsym(lib,"HIAI_MR_ModelManager_Destroy");
  FreeHandle optd=(FreeHandle)dlsym(lib,"HIAI_MR_ModelInitOptions_Destroy");
  FreeHandle bmod=(FreeHandle)dlsym(lib,"HIAI_MR_BuiltModel_Destroy");
  int stream=getenv("STREAM_MODELS")!=NULL;
  /* ORT */
  g=OrtGetApiBase()->GetApi(ORT_API_VERSION);
  OrtEnv*env=NULL; g->CreateEnv(ORT_LOGGING_LEVEL_FATAL,"biref",&env);
  OrtSessionOptions*opts=NULL; g->CreateSessionOptions(&opts); g->SetIntraOpNumThreads(opts,4); g->SetSessionGraphOptimizationLevel(opts,ORT_ENABLE_ALL);
  g->GetAllocatorWithDefaultOptions(&oalloc); g->CreateCpuMemoryInfo(OrtArenaAllocator,OrtMemTypeDefault,&omi);
  /* initial input */
  Blob*bin=blob_get("in");
  { FILE*f=fopen(inpath,"rb"); if(!f) die("open input",inpath); fseek(f,0,SEEK_END); long n=ftell(f); fseek(f,0,SEEK_SET);
    bin->data=malloc(n); if(fread(bin->data,1,n,f)!=(size_t)n) die("read input",inpath); bin->size=n; fclose(f); }
  /* UNet plans name the initial image tensor "input" rather than "in". */
  Blob*binput=blob_find("input");
  if(binput&&!binput->data){ binput->data=malloc(bin->size); memcpy(binput->data,bin->data,bin->size); binput->size=bin->size; binput->ndim=bin->ndim; for(int j=0;j<bin->ndim&&j<8;j++) binput->shape[j]=bin->shape[j]; }
  /* load models */
  double t0=now_ms();
  for(int i=0;i<nmodels;i++){
    Model*m=&models[i]; double a=now_ms();
    if(m->is_deform){ fprintf(stderr,"loaded %-26s DEFORM hp=%d k=%d in/out 3/1\n",strrchr(m->path,'/')?strrchr(m->path,'/')+1:m->path,m->d_hp,m->d_k); continue; }
    if(m->is_ort){
      OrtStatus*st=g->CreateSession(env,m->path,opts,&m->sess);
      if(st){fprintf(stderr,"ORT session %s: %s\n",m->path,g->GetErrorMessage(st));return 2;}
      size_t ni=0,no=0; g->SessionGetInputCount(m->sess,&ni); g->SessionGetOutputCount(m->sess,&no); m->ni=ni; m->no=no;
      for(int k=0;k<ni;k++){ OrtTypeInfo*ti=NULL; g->SessionGetInputTypeInfo(m->sess,k,&ti); const OrtTensorTypeAndShapeInfo*ts=NULL; g->CastTypeInfoToTensorInfo(ti,&ts);
        size_t nd=0; g->GetDimensionsCount(ts,&nd); m->innd[k]=nd; g->GetDimensions(ts,m->inshape[k],nd<8?nd:8);
        ONNXTensorElementDataType dt; g->GetTensorElementType(ts,&dt); m->idt[k]=dt; g->ReleaseTypeInfo(ti); }
      for(int k=0;k<no;k++){ OrtTypeInfo*ti=NULL; g->SessionGetOutputTypeInfo(m->sess,k,&ti); const OrtTensorTypeAndShapeInfo*ts=NULL; g->CastTypeInfoToTensorInfo(ti,&ts);
        size_t nd=0; g->GetDimensionsCount(ts,&nd); m->onnd[k]=nd; g->GetDimensions(ts,m->oshape[k],nd<8?nd:8);
        ONNXTensorElementDataType dt; g->GetTensorElementType(ts,&dt); m->odt[k]=dt; g->ReleaseTypeInfo(ti); }
    } else if(stream){
      fprintf(stderr,"stream %-26s NPU (restore per step)\n",strrchr(m->path,'/')?strrchr(m->path,'/')+1:m->path);
      continue;
    } else {
      m->model=restore(m->path); if(!m->model){fprintf(stderr,"restore failed: %s\n",m->path);return 3;}
      m->ni=ni_fn(m->model); m->no=no_fn(m->model); m->opt=optc(); m->mgr=mgrc(); if(setperf)setperf(m->opt,4);
      int st=init(m->mgr,m->opt,m->model,NULL); if(st){fprintf(stderr,"init failed %d %s\n",st,m->path);return 4;}
      for(int k=0;k<m->ni;k++){ const void*d=idesc(m->model,k); m->inbuf[k]=bcreate(d); m->insz[k]=bsize(m->inbuf[k]);
        m->innd[k]=dnum?dnum((void*)d):0; for(int j=0;j<m->innd[k]&&j<8;j++) m->inshape[k][j]=ddim((void*)d,j); }
      for(int k=0;k<m->no;k++){ const void*d=odesc(m->model,k); m->outbuf[k]=bcreate(d); m->outsz[k]=bsize(m->outbuf[k]); }
    }
    fprintf(stderr,"loaded %-26s %s in/out %d/%d %.0f ms\n",strrchr(m->path,'/')?strrchr(m->path,'/')+1:m->path,m->is_ort?"ORT":"NPU",m->ni,m->no,now_ms()-a);
  }
  printf("LOADED %d models %d steps %.0f ms\n",nmodels,nsteps,now_ms()-t0);
  /* set initial input shape from first NPU model input 0 */
  for(int i=0;i<nmodels;i++) if(!models[i].is_ort){ bin->ndim=models[i].innd[0]; for(int j=0;j<bin->ndim&&j<8;j++) bin->shape[j]=models[i].inshape[0][j]; break; }
  /* run */
  for(int it=0;it<iters;it++){
    double r0=now_ms();
    for(int s=0;s<nsteps;s++){
      Step*st=&steps[s]; Model*m=st->m;
      if(!stream&&(st->n_in!=m->ni||st->n_out!=m->no)){fprintf(stderr,"step %d plan %d/%d model %d/%d\n",s,st->n_in,st->n_out,m->ni,m->no);return 6;}
      double a=now_ms();
      if(m->is_deform){
        Blob*bf=blob_find(st->in[0]); Blob*bl=blob_find(st->in[1]); Blob*bm=blob_find(st->in[2]);
        if(!bf||!bl||!bm||!bf->data||!bl->data||!bm->data){fprintf(stderr,"deform step %d missing input\n",s);return 6;}
        int hp=m->d_hp, wp=m->d_hp, k=m->d_k;
        int c=(int)(bf->size/(2*(size_t)hp*wp));
        int hw=(int)(bl->size/(8*(size_t)k)); int h=(int)(sqrt((double)hw)+0.5); int w=h;
        Blob*bo=blob_get(st->out[0]); free_owned(bo); bo->size=(size_t)c*k*hw*2; bo->data=malloc(bo->size);
        deformable_sample(bf->data,bl->data,bm->data,bo->data,c,k,h,w,hp,wp);
        bo->ndim=4; bo->shape[0]=1; bo->shape[1]=c*k; bo->shape[2]=h; bo->shape[3]=w;
      } else if(m->is_ort){
        OrtValue*iv[MAX_T]={0},*ov[MAX_T]={0}; const char*inm[MAX_T]; char*onm[MAX_T];
        for(int k=0;k<st->n_in;k++){ Blob*b=blob_find(st->in[k]); if(!b||!b->data){fprintf(stderr,"step %d input %s missing\n",s,st->in[k]);return 6;}
          char*nm=NULL; g->SessionGetInputName(m->sess,k,oalloc,&nm); inm[k]=nm;
          int nd=b->ndim?b->ndim:m->innd[k]; int64_t sh[8]; for(int j=0;j<nd;j++) sh[j]=b->ndim?b->shape[j]:m->inshape[k][j];
          g->CreateTensorWithDataAsOrtValue(omi,b->data,b->size,sh,nd,(ONNXTensorElementDataType)m->idt[k],&iv[k]); }
        for(int k=0;k<st->n_out;k++) g->SessionGetOutputName(m->sess,k,oalloc,&onm[k]);
        OrtStatus*ost=g->Run(m->sess,NULL,inm,(const OrtValue*const*)iv,st->n_in,(const char*const*)onm,st->n_out,ov);
        if(ost){fprintf(stderr,"ORT run step %d: %s\n",s,g->GetErrorMessage(ost));return 7;}
        for(int k=0;k<st->n_out;k++){ void*od=NULL; g->GetTensorMutableData(ov[k],&od);
          OrtTensorTypeAndShapeInfo*info=NULL; g->GetTensorTypeAndShape(ov[k],&info); size_t numel=0,nd=0; g->GetTensorShapeElementCount(info,&numel); g->GetDimensionsCount(info,&nd);
          int64_t sh[8]; g->GetDimensions(info,sh,nd<8?nd:8); ONNXTensorElementDataType dt; g->GetTensorElementType(info,&dt); size_t bytes=numel*esz_of(dt);
          Blob*b=blob_get(st->out[k]); free_owned(b); b->data=malloc(bytes); memcpy(b->data,od,bytes); b->size=bytes; b->ndim=nd; for(int j=0;j<nd&&j<8;j++) b->shape[j]=sh[j];
          g->ReleaseTensorTypeAndShapeInfo(info); }
        for(int k=0;k<st->n_in;k++) if(iv[k]) g->ReleaseValue(iv[k]);
        for(int k=0;k<st->n_out;k++) if(ov[k]) g->ReleaseValue(ov[k]);
      } else {
        if(stream){
          m->model=restore(m->path); if(!m->model){fprintf(stderr,"stream restore failed %s\n",m->path);return 3;}
          m->ni=ni_fn(m->model); m->no=no_fn(m->model);
          if(st->n_in!=m->ni||st->n_out!=m->no){fprintf(stderr,"stream step %d plan %d/%d model %d/%d\n",s,st->n_in,st->n_out,m->ni,m->no);return 6;}
          m->opt=optc(); m->mgr=mgrc(); if(setperf)setperf(m->opt,4);
          int ist=init(m->mgr,m->opt,m->model,NULL); if(ist){fprintf(stderr,"stream init failed %s: %d\n",m->path,ist);return 4;}
          for(int k=0;k<m->ni;k++){ const void*d=idesc(m->model,k); m->inbuf[k]=bcreate(d); m->insz[k]=bsize(m->inbuf[k]);
            m->innd[k]=dnum?dnum((void*)d):0; for(int j=0;j<m->innd[k]&&j<8;j++) m->inshape[k][j]=ddim((void*)d,j); }
          for(int k=0;k<m->no;k++){ const void*d=odesc(m->model,k); m->outbuf[k]=bcreate(d); m->outsz[k]=bsize(m->outbuf[k]); }
        }
        for(int k=0;k<st->n_in;k++){ Blob*b=blob_find(st->in[k]);
          if((!b||!b->data)&&getenv("ZERO_ROOT_INPUTS")&&b&&!b->produced){
            b->data=calloc(1,m->insz[k]); if(!b->data){fprintf(stderr,"oom zero input %s\n",st->in[k]);return 6;}
            b->size=m->insz[k]; b->ndim=m->innd[k]; for(int j=0;j<b->ndim&&j<8;j++) b->shape[j]=m->inshape[k][j];
            fprintf(stderr,"zero root input %s (%zu bytes)\n",st->in[k],b->size);
          }
          if(!b||!b->data){fprintf(stderr,"step %d input %s missing\n",s,st->in[k]);return 6;}
          if(b->size!=m->insz[k]){fprintf(stderr,"step %d input %s size %zu != %zu\n",s,st->in[k],b->size,m->insz[k]);return 6;}
          memcpy(bdata(m->inbuf[k]),b->data,b->size); }
        /* Optional workaround for the HIAI ION cache-coherency issue documented in
         * kirin-npu-cann-op-adapt: let CPU writes reach memory before the NPU reads. */
        if(getenv("SYNC_INPUTS")){ struct timespec sync_ts={0,200000000}; nanosleep(&sync_ts,NULL); }
        int rc=run(m->mgr,m->inbuf,(unsigned)m->ni,m->outbuf,(unsigned)m->no);
        if(rc){fprintf(stderr,"NPU run step %d rc=%d\n",s,rc);return 7;}
        for(int k=0;k<st->n_out;k++){ Blob*b=blob_get(st->out[k]);
          if(!stream&&getenv("ZERO_COPY_NPU_OUT")){
            /* Borrow the resident NPU output buffer instead of copying it to a
             * second host allocation. The next step still copies once into its
             * NPU input. Stream mode frees the buffer below, so it must copy. */
            if(!b->view) free(b->data); b->data=(unsigned char*)bdata(m->outbuf[k]); b->view=1;
          } else {
            if(!b->view) free(b->data); b->view=0; b->data=malloc(m->outsz[k]); memcpy(b->data,bdata(m->outbuf[k]),m->outsz[k]);
          }
          b->size=m->outsz[k];
          const void*d=odesc(m->model,k); b->ndim=dnum?dnum((void*)d):0; for(int j=0;j<b->ndim&&j<8;j++) b->shape[j]=ddim((void*)d,j); }
        if(stream){
          for(int k=0;k<m->ni;k++) if(bfree)bfree(&m->inbuf[k]);
          for(int k=0;k<m->no;k++) if(bfree)bfree(&m->outbuf[k]);
          if(deinit)deinit(m->mgr); if(bmod)bmod(&m->model); if(mgrd)mgrd(&m->mgr); if(optd)optd(&m->opt);
          m->model=NULL; m->mgr=NULL; m->opt=NULL;
        }
      }
      printf("  step %2d %-24s %8.1f ms\n",s,strrchr(m->path,'/')?strrchr(m->path,'/')+1:m->path,now_ms()-a);
      for(int k=0;k<st->n_in;k++){ Blob*b=blob_find(st->in[k]); if(b&&b->produced&&strcmp(b->id,"in")){ b->consumers--; if(b->consumers==0)free_owned(b); } }
    }
    Blob*fin=blob_find("final");
    if(fin&&fin->data){ FILE*f=fopen(outpath,"wb"); if(f){fwrite(fin->data,1,fin->size,f);fclose(f);} }
    printf("RUN %d: %.1f ms\n",it,now_ms()-r0); fflush(stdout);
  }
  return 0;
}
