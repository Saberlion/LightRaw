#define _POSIX_C_SOURCE 200809L
/* SAM ViT-b encoder 29-segment chain runner (XE90 / Mate 80).
 * Per-segment restore->init->run->release (memory-safe; only one model resident).
 * Mirrors src-tauri/src/ai/sam_chain.rs SAM_CHAIN_STEPS (named-buffer DAG):
 *   8 window segs + 4 global blocks x (4 query chunks + 1 post) + neck.
 * usage: om_run_sam_chain out_prefix input.bin iters model_dir
 *   input.bin = [1,3,1024,1024] u8; writes final [1,256,64,64] f32 to out_prefix.0.bin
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
typedef int (*OneArg)(void *);
typedef int (*SetInt)(void *, int);
typedef int (*FreeHandle)(void **);
typedef void *(*CreateBuffer)(const void *);
typedef size_t (*BufferSize)(const void *);
typedef void *(*BufferData)(const void *);
enum { NSEG = 29, NBUF = 30, MAXIN = 5 };
#define ACT (1u*64*64*768*4)
#define CHK (1u*12*1024*64*4)
#define EMB (1u*256*64*64*4)
#define INP (1u*3*1024*1024)
static const size_t bufsz[NBUF] = {
  INP, ACT,ACT, CHK,CHK,CHK,CHK, ACT, ACT,ACT, CHK,CHK,CHK,CHK, ACT,
  ACT,ACT, CHK,CHK,CHK,CHK, ACT, ACT,ACT, CHK,CHK,CHK,CHK, ACT, EMB };
static const char *segfile[NSEG] = {
  "sam_vit_b_chain_seg0_om.om","sam_vit_b_chain_seg1_om.om",
  "sam_vit_b_chain_blk2_chunk0_om.om","sam_vit_b_chain_blk2_chunk1_om.om",
  "sam_vit_b_chain_blk2_chunk2_om.om","sam_vit_b_chain_blk2_chunk3_om.om",
  "sam_vit_b_chain_blk2_post_om.om","sam_vit_b_chain_seg3_om.om","sam_vit_b_chain_seg4_om.om",
  "sam_vit_b_chain_blk5_chunk0_om.om","sam_vit_b_chain_blk5_chunk1_om.om",
  "sam_vit_b_chain_blk5_chunk2_om.om","sam_vit_b_chain_blk5_chunk3_om.om",
  "sam_vit_b_chain_blk5_post_om.om","sam_vit_b_chain_seg6_om.om","sam_vit_b_chain_seg7_om.om",
  "sam_vit_b_chain_blk8_chunk0_om.om","sam_vit_b_chain_blk8_chunk1_om.om",
  "sam_vit_b_chain_blk8_chunk2_om.om","sam_vit_b_chain_blk8_chunk3_om.om",
  "sam_vit_b_chain_blk8_post_om.om","sam_vit_b_chain_seg9_om.om","sam_vit_b_chain_seg10_om.om",
  "sam_vit_b_chain_blk11_chunk0_om.om","sam_vit_b_chain_blk11_chunk1_om.om",
  "sam_vit_b_chain_blk11_chunk2_om.om","sam_vit_b_chain_blk11_chunk3_om.om",
  "sam_vit_b_chain_blk11_post_om.om","sam_vit_b_chain_seg12_om.om" };
static const int nin[NSEG] = {1,1,1,1,1,1,5,1,1,1,1,1,1,5,1,1,1,1,1,1,5,1,1,1,1,1,1,5,1};
static const int inidx[NSEG][MAXIN] = {
  {0},{1},{2},{2},{2},{2},{3,4,5,6,2},{7},{8},{9},{9},{9},{9},{10,11,12,13,9},
  {14},{15},{16},{16},{16},{16},{17,18,19,20,16},{21},{22},{23},{23},{23},{23},
  {24,25,26,27,23},{28} };
static const int outidx[NSEG] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29};
static double now_ms(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec/1e6; }
int main(int argc,char**argv){
  if(argc<5){fprintf(stderr,"usage: %s out_prefix input.bin iters model_dir\n",argv[0]);return 64;}
  const char*outpre=argv[1],*inpath=argv[2]; int iters=atoi(argv[3]); const char*dir=argv[4];
  if(iters<1)iters=1;
  void*lib=dlopen("libhiai.so",RTLD_NOW|RTLD_GLOBAL); if(!lib){fprintf(stderr,"dlopen: %s\n",dlerror());return 1;}
  RestoreModel restore=(RestoreModel)dlsym(lib,"HIAI_MR_BuiltModel_RestoreFromFile");
  TensorCount tcount=(TensorCount)dlsym(lib,"HIAI_MR_BuiltModel_GetInputTensorNum");
  TensorCount ocount=(TensorCount)dlsym(lib,"HIAI_MR_BuiltModel_GetOutputTensorNum");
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
  void*buf[NBUF]={0}; for(int i=0;i<NBUF;i++){buf[i]=malloc(bufsz[i]); if(!buf[i]){fprintf(stderr,"oom buf %d\n",i);return 1;}}
  FILE*f=fopen(inpath,"rb"); if(!f){perror(inpath);return 2;}
  if(fread(buf[0],1,INP,f)!=INP){fprintf(stderr,"input wants %u bytes\n",INP);return 2;} fclose(f);
  for(int it=0;it<iters;it++){
    double t0=now_ms(),runsum=0,loadsum=0;
    for(int s=0;s<NSEG;s++){
      char path[4096]; snprintf(path,sizeof path,"%s/%s",dir,segfile[s]);
      double l0=now_ms();
      void*model=restore(path); if(!model){fprintf(stderr,"restore failed: %s\n",path);return 2;}
      int ni=tcount(model),no=ocount(model);
      if(ni!=nin[s]||no!=1){fprintf(stderr,"%s: IO %d/%d expect %d/1\n",segfile[s],ni,no,nin[s]);return 3;}
      void*mgr=mgrc(); void*opt=optc(); if(setperf)setperf(opt,4);
      int st=init(mgr,opt,model,NULL); if(st){fprintf(stderr,"init failed %s: %d\n",segfile[s],st);return 3;}
      void*in[MAXIN]={0},*out0=0;
      for(int i=0;i<ni;i++){const void*d=idesc(model,i); in[i]=bcreate(d);
        if(bsize(in[i])!=bufsz[inidx[s][i]]){fprintf(stderr,"%s in%d bytes %zu want %zu\n",segfile[s],i,bsize(in[i]),bufsz[inidx[s][i]]);return 4;}
        memcpy(bdata(in[i]),buf[inidx[s][i]],bufsz[inidx[s][i]]);}
      const void*d0=odesc(model,0); out0=bcreate(d0);
      if(bsize(out0)!=bufsz[outidx[s]]){fprintf(stderr,"%s out bytes %zu want %zu\n",segfile[s],bsize(out0),bufsz[outidx[s]]);return 4;}
      loadsum+=now_ms()-l0;
      double a=now_ms(); st=run(mgr,in,(unsigned)ni,&out0,1); double b=now_ms(); runsum+=b-a;
      if(st){fprintf(stderr,"seg %d (%s) run failed: %d\n",s,segfile[s],st);return 5;}
      printf("seg %2d %-34s run %7.1f ms  load %6.0f ms\n",s,segfile[s],b-a,now_ms()-l0-(b-a)); fflush(stdout);
      memcpy(buf[outidx[s]],bdata(out0),bufsz[outidx[s]]);
      for(int i=0;i<ni;i++) bfree(&in[i]); bfree(&out0);
      deinit(mgr); bmod(&model); mgrd(&mgr); optd(&opt);
    }
    printf("iter %d: load sum %.0f ms, run sum %.1f ms, wall %.1f ms\n",it,loadsum,runsum,now_ms()-t0); fflush(stdout);
  }
  char op[4096]; snprintf(op,sizeof op,"%s.0.bin",outpre);
  FILE*o=fopen(op,"wb"); if(o){fwrite(buf[29],1,EMB,o);fclose(o);}
  printf("wrote %s (%u bytes embedding)\n",op,EMB);
  return 0;
}
