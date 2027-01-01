/* Host-side DeformableSample for the BiRefNet chain (C port of
 * src-tauri/src/ai/birefnet_deform.rs). Replaces the CPU ORT GridSample kernels
 * (~4s for K=49) with a direct bilinear sampler. Mirrors the NPU kernel clamp
 * order / truncation / row-window clamp / accumulation order. Rows write disjoint
 * output ranges so they run in parallel pthreads (like the app's rayon version).
 * Layout NCHW little endian: feat[1,C,Hp,Wp] fp16, loc[1,2K,H,W] f32,
 * mod[1,K,H,W] fp16, out[1,C*K,H,W] fp16 (channel = c*K+k). */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

typedef unsigned short f16_t;
static inline float h2f(f16_t h){ __fp16 v; memcpy(&v,&h,2); return (float)v; }
static inline f16_t f2h(float f){ __fp16 v=(__fp16)f; f16_t h; memcpy(&h,&v,2); return h; }

typedef struct {
  const float* ff; const float* lf; const float* mf; f16_t* o16;
  int c,k,h,w,hp,wp,hw,hp_wp,dmn,win; float wm1,hm1;
  int hb0,hb1;
} Job;

static void* row_worker(void* arg){
  Job* j=(Job*)arg;
  int c=j->c,k=j->k,w=j->w,hp=j->hp,wp=j->wp,hw=j->hw,hp_wp=j->hp_wp;
  const float* ff=j->ff; const float* lf=j->lf; const float* mf=j->mf; f16_t* o16=j->o16;
  int i00[256],i01[256],i10[256],i11[256];
  float w00[256],w01[256],w10[256],w11[256];
  for(int hb=j->hb0;hb<j->hb1;hb++){
    int ylo=hb+j->dmn; if(ylo<0)ylo=0;
    int span=j->win; if(ylo+span>hp)span=hp-ylo;
    float y_lo=(float)ylo, y_hi=(float)(ylo+span-1);
    for(int kk=0;kk<k;kk++){
      const float* ly=lf+(size_t)(kk*2)*hw+hb*w;
      const float* lx=lf+(size_t)(kk*2+1)*hw+hb*w;
      for(int x=0;x<w;x++){
        float y=ly[x]; if(y<0)y=0; if(y>j->hm1)y=j->hm1;
        float xx=lx[x]; if(xx<0)xx=0; if(xx>j->wm1)xx=j->wm1;
        float y0f=truncf(y), x0f=truncf(xx);
        float wy=y-y0f, wx=xx-x0f;
        int y0=(int)y0f; if(y0<0)y0=0; if(y0>hp-1)y0=hp-1;
        int x0=(int)x0f; if(x0<0)x0=0; if(x0>wp-1)x0=wp-1;
        int x1=x0+1; if(x1>wp-1)x1=wp-1;
        int y1=y0+1; if(y1>hp-1)y1=hp-1;
        float y0wf=(float)y0; if(y0wf<y_lo)y0wf=y_lo; if(y0wf>y_hi)y0wf=y_hi;
        float y1wf=(float)y1; if(y1wf<y_lo)y1wf=y_lo; if(y1wf>y_hi)y1wf=y_hi;
        int y0w=(int)y0wf, y1w=(int)y1wf;
        i00[x]=y0w*wp+x0; i01[x]=y0w*wp+x1; i10[x]=y1w*wp+x0; i11[x]=y1w*wp+x1;
        float omx=1.0f-wx, omy=1.0f-wy;
        w00[x]=omy*omx; w01[x]=omy*wx; w10[x]=wy*omx; w11[x]=wy*wx;
      }
      const float* pm=mf+(size_t)kk*hw+hb*w;
      for(int ch=0;ch<c;ch++){
        size_t fb=(size_t)ch*hp_wp;
        size_t ob=((size_t)(ch*k+kk)*hw+hb*w);
        for(int x=0;x<w;x++){
          float acc=w00[x]*ff[fb+i00[x]];
          acc+=w01[x]*ff[fb+i01[x]];
          acc+=w10[x]*ff[fb+i10[x]];
          acc+=w11[x]*ff[fb+i11[x]];
          o16[ob+x]=f2h(acc*pm[x]);
        }
      }
    }
  }
  return NULL;
}

void deformable_sample(const unsigned char* feat, const unsigned char* loc,
                       const unsigned char* mod, unsigned char* out,
                       int c,int k,int h,int w,int hp,int wp){
  int hw=h*w, hp_wp=hp*wp;
  float* ff=(float*)malloc(sizeof(float)*(size_t)c*hp_wp);
  float* mf=(float*)malloc(sizeof(float)*(size_t)k*hw);
  const f16_t* f16=(const f16_t*)feat; const f16_t* m16=(const f16_t*)mod;
  for(size_t i=0;i<(size_t)c*hp_wp;i++) ff[i]=h2f(f16[i]);
  for(size_t i=0;i<(size_t)k*hw;i++) mf[i]=h2f(m16[i]);
  Job j; j.ff=ff; j.lf=(const float*)loc; j.mf=mf; j.o16=(f16_t*)out;
  j.c=c;j.k=k;j.h=h;j.w=w;j.hp=hp;j.wp=wp;j.hw=hw;j.hp_wp=hp_wp;
  j.dmn = k>=25 ? -16 : -3; j.win = k>=25 ? 32 : 9;
  j.wm1=(float)(wp-1); j.hm1=(float)(hp-1);
  enum { NT = 8 };
  pthread_t th[NT]; Job jobs[NT];
  int rows_per = (h + NT - 1) / NT;
  int nt = 0;
  for(int hb0=0; hb0<h; hb0+=rows_per){
    int hb1=hb0+rows_per; if(hb1>h)hb1=h;
    jobs[nt]=j; jobs[nt].hb0=hb0; jobs[nt].hb1=hb1;
    if(pthread_create(&th[nt],NULL,row_worker,&jobs[nt])!=0){ row_worker(&jobs[nt]); }
    nt++;
  }
  for(int t=0;t<nt;t++) pthread_join(th[t],NULL);
  free(ff); free(mf);
}