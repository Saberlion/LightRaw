#include "kernel_operator.h"
using namespace AscendC;

// Sync notes for this kernel on X90 (measured 2026-12-27/28, see
// docs/npu/BIREFNET_NPU_OPTIMIZATION.md):
//  - The full-pipeline barrier after each gather4f is required: without it (or with a
//    Reg::LocalMemBar / PIPE_V barrier instead) the output is wrong.
//  - Doing the bilinear multiply-add in registers, or gathering several chunks before
//    one barrier, also produced wrong output (channel-shifted); both were abandoned.
//  - Keep every vector instruction at <= 64 lanes; wider multi-repeat variants were not
//    numerically stable in this kernel.
//  - Precomputed corner indices are reused across all channels. There is no requirement
//    to recompute them before each gather; the strip Cast and gather barriers below order
//    the actual UB dependencies.

// Register-level b32 gather of 4 corners into contiguous UB destinations.
__simd_vf__ inline void gather4f(__ubuf__ float* strip,
    __ubuf__ uint32_t* i00, __ubuf__ uint32_t* i01, __ubuf__ uint32_t* i10, __ubuf__ uint32_t* i11,
    __ubuf__ float* o00, __ubuf__ float* o01, __ubuf__ float* o10, __ubuf__ float* o11, uint32_t n)
{
    auto mask = Reg::UpdateMask<float>(n);
    Reg::RegTensor<uint32_t> r00, r01, r10, r11;
    Reg::RegTensor<float> v00, v01, v10, v11;
    Reg::DataCopy(r00, i00); Reg::DataCopy(r01, i01); Reg::DataCopy(r10, i10); Reg::DataCopy(r11, i11);
    Reg::Gather(v00, strip, r00, mask);
    Reg::Gather(v01, strip, r01, mask);
    Reg::Gather(v10, strip, r10, mask);
    Reg::Gather(v11, strip, r11, mask);
    Reg::DataCopy(o00, v00, mask);
    Reg::DataCopy(o01, v01, mask);
    Reg::DataCopy(o10, v10, mask);
    Reg::DataCopy(o11, v11, mask);
}

namespace AscendC {

// Work decomposition: a block = T consecutive sampling points (k) of one output row h.
// All of them lie inside the original kernel's fixed 32-row window of h, so one strip
// load + cast per (channel, block) serves T samples instead of one load per
// (channel, sample). Everything that does not depend on the channel (corner columns,
// window-relative row terms, bilinear weights, modulation) is computed once per sample
// in pass 1; pass 2 gathers those indices and uses one Mul plus three MulAddDst operations
// per chunk, followed by the modulation multiply and the output cast.
class KernelDeformSample {
public:
    __aicore__ inline KernelDeformSample() {}
    __aicore__ inline void Init(TPipe* pipe, GM_ADDR feat, GM_ADDR loc, GM_ADDR mod, GM_ADDR out,
                                const DeformSampleTilingData& td)
    {
        pipe_ = pipe;
        C_ = td.C; K_ = td.K; H_ = td.H; W_ = td.W; Hp_ = td.Hp; Wp_ = td.Wp;
        fWp_ = td.fWp; Wm1_ = td.fWm1; Hm1_ = td.fHm1;
        HW_ = H_ * W_; HpWp_ = Hp_ * Wp_; KHW_ = K_ * HW_;
        T_ = td.blkT;
        if (T_ > K_) T_ = K_;
        if (T_ > 16) T_ = 16;
        nblk_ = (K_ + T_ - 1) / T_;
        totalBlocks_ = H_ * nblk_;
        uint32_t usedCore = td.usedCore;
        uint32_t blockCount = (totalBlocks_ + usedCore - 1) / usedCore;
        startBlock_ = blockCount * GetBlockIdx();
        uint32_t endBlock = startBlock_ + blockCount; if (endBlock > totalBlocks_) endBlock = totalBlocks_;
        blockCount_ = endBlock > startBlock_ ? endBlock - startBlock_ : 0;
        // Vector width per instruction. Keep at least two iterations per row for W <= 64
        // (a single-iteration loop mis-aligned one output channel, R81b).
        chunk_ = (W_ >= 128) ? 64 : ((W_ >= 64) ? 32 : 16);
        nchunks_ = (W_ + chunk_ - 1) / chunk_;
        featGm_.SetGlobalBuffer((__gm__ half*)feat, C_ * HpWp_);
        locGm_.SetGlobalBuffer((__gm__ float*)loc, K_ * 2 * HW_);
        modGm_.SetGlobalBuffer((__gm__ half*)mod, KHW_);
        outGm_.SetGlobalBuffer((__gm__ half*)out, C_ * KHW_);
        // Register loads move 64 lanes; pad every per-row buffer to 64 lanes so
        // the unmasked loads at the end of a row stay inside their buffer.
        rowLanes_ = (W_ + 63u) & ~63u;
        uint32_t wB = rowLanes_ * sizeof(float);
        uint32_t iB = rowLanes_ * sizeof(uint32_t);
        pipe_->InitBuffer(xB_, wB); pipe_->InitBuffer(yB_, wB);
        pipe_->InitBuffer(x0B_, wB); pipe_->InitBuffer(y0B_, wB);
        pipe_->InitBuffer(x1B_, wB); pipe_->InitBuffer(y1B_, wB);
        pipe_->InitBuffer(wxB_, wB); pipe_->InitBuffer(wyB_, wB);
        pipe_->InitBuffer(tmpB_, wB); pipe_->InitBuffer(accB_, wB);
        pipe_->InitBuffer(outB_, wB);
        pipe_->InitBuffer(stripB_, 32 * Wp_ * sizeof(float));
        pipe_->InitBuffer(stripHB_, 32 * Wp_ * sizeof(half));
        pipe_->InitBuffer(xiB_, iB); pipe_->InitBuffer(yiB_, iB);
        pipe_->InitBuffer(g00B_, wB); pipe_->InitBuffer(g01B_, wB);
        pipe_->InitBuffer(g10B_, wB); pipe_->InitBuffer(g11B_, wB);
        pipe_->InitBuffer(outHB_, rowLanes_ * sizeof(half));
        pipe_->InitBuffer(modHB_, rowLanes_ * sizeof(half));
        // Per-sample data (T rows): corner columns, window-relative row terms, weights,
        // modulation. Allocated last: the strip and the per-chunk scratch buffers are
        // read far more often and run faster at low unified-buffer addresses.
        // Operands that are read together are kept 4 KB apart (not a multiple of 8 KB):
        // pairs at an 8 KB distance ran several times slower on X90 (measured 2026-12-28).
        pipe_->InitBuffer(px0B_, T_ * wB); pipe_->InitBuffer(rt0B_, T_ * wB);
        pipe_->InitBuffer(px1B_, T_ * wB); pipe_->InitBuffer(rt1B_, T_ * wB);
        pipe_->InitBuffer(pmodB_, T_ * wB);
        pipe_->InitBuffer(pw00B_, T_ * wB); pipe_->InitBuffer(pw01B_, T_ * wB);
        pipe_->InitBuffer(pw10B_, T_ * wB); pipe_->InitBuffer(pw11B_, T_ * wB);
    }

    __aicore__ inline void Process()
    {
        if (blockCount_ == 0 || nchunks_ == 0) return;
        LocalTensor<float> xL=xB_.Get<float>(), yL=yB_.Get<float>();
        LocalTensor<float> x0=x0B_.Get<float>(), x1=x1B_.Get<float>();
        LocalTensor<float> y0=y0B_.Get<float>(), y1=y1B_.Get<float>();
        LocalTensor<float> wx=wxB_.Get<float>(), wy=wyB_.Get<float>();
        LocalTensor<float> px0=px0B_.Get<float>(), px1=px1B_.Get<float>();
        LocalTensor<float> rt0=rt0B_.Get<float>(), rt1=rt1B_.Get<float>();
        LocalTensor<float> pw00=pw00B_.Get<float>(), pw01=pw01B_.Get<float>();
        LocalTensor<float> pw10=pw10B_.Get<float>(), pw11=pw11B_.Get<float>();
        LocalTensor<float> pmod=pmodB_.Get<float>();
        LocalTensor<float> tmp=tmpB_.Get<float>(), acc=accB_.Get<float>();
        LocalTensor<float> outL=outB_.Get<float>();
        LocalTensor<float> strip=stripB_.Get<float>();
        LocalTensor<half> stripLH=stripHB_.Get<half>();
        LocalTensor<int32_t> xi=xiB_.Get<int32_t>(), yi=yiB_.Get<int32_t>();
        LocalTensor<float> g00=g00B_.Get<float>(), g01=g01B_.Get<float>();
        LocalTensor<float> g10=g10B_.Get<float>(), g11=g11B_.Get<float>();
        LocalTensor<half> outH=outHB_.Get<half>(), modH=modHB_.Get<half>();
        DataCopyPadExtParams<float> padF(true,0,0,0);
        DataCopyPadExtParams<half> padH(true,0,0,0);
        float fWp=fWp_, one=1.0f, zero=0.0f, Wm1=Wm1_, Hm1=Hm1_;
        for (uint32_t b=0; b<blockCount_; b++) {
            uint32_t blk=startBlock_+b;
            uint32_t hb=blk%H_; uint32_t kb=(blk/H_)*T_;
            uint32_t Tn = (K_ - kb < T_) ? K_ - kb : T_;
            uint32_t hw=hb*W_;
            // Row window: the per-sample kernel's fixed window (h-16 .. h+16 for K>=25;
            // the real offsets of every k reach h-14 .. h+15).
            int32_t dmn = (K_ >= 25) ? -16 : -3;
            uint32_t win = (K_ >= 25) ? 32u : 9u;
            int32_t ylo = (int32_t)hb + dmn; if (ylo < 0) ylo = 0;
            uint32_t span = win; if (ylo + (int32_t)span > (int32_t)Hp_) span = Hp_ - (uint32_t)ylo;
            float yLo = (float)ylo, yHi = (float)(ylo + (int32_t)span - 1), negYlo = (float)(-ylo);
            // ---- pass 1: per sample, channel-independent data ----
            for (uint32_t t=0; t<Tn; t++) {
                uint32_t k=kb+t; uint32_t off=t*rowLanes_;
                DataCopyExtParams cpF(1, W_*sizeof(float),0,0,0);
                DataCopyPad(yL, locGm_[(k*2+0)*HW_+hw], cpF, padF);
                DataCopyPad(xL, locGm_[(k*2+1)*HW_+hw], cpF, padF);
                DataCopyExtParams cpH(1, W_*sizeof(half),0,0,0);
                DataCopyPad(modH, modGm_[k*HW_+hw], cpH, padH);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                for (uint32_t bb=0; bb<W_; bb+=64u) {
                    uint32_t n=W_-bb; if (n>64u) n=64u;
                    Cast(pmod[off+bb], modH[bb], RoundMode::CAST_NONE, n);
                    // clamp to the padded feature, then split into integer corner + fraction
                    Maxs(xL[bb], xL[bb], zero, n); Mins(xL[bb], xL[bb], Wm1, n);
                    Maxs(yL[bb], yL[bb], zero, n); Mins(yL[bb], yL[bb], Hm1, n);
                    Cast(xi[bb], xL[bb], RoundMode::CAST_TRUNC, n); Cast(x0[bb], xi[bb], RoundMode::CAST_NONE, n);
                    Cast(yi[bb], yL[bb], RoundMode::CAST_TRUNC, n); Cast(y0[bb], yi[bb], RoundMode::CAST_NONE, n);
                    Sub(wx[bb], xL[bb], x0[bb], n); Sub(wy[bb], yL[bb], y0[bb], n);
                    Maxs(x0[bb], x0[bb], zero, n); Mins(x0[bb], x0[bb], Wm1, n);
                    Maxs(y0[bb], y0[bb], zero, n); Mins(y0[bb], y0[bb], Hm1, n);
                    Adds(x1[bb], x0[bb], one, n); Mins(x1[bb], x1[bb], Wm1, n);
                    Adds(y1[bb], y0[bb], one, n); Mins(y1[bb], y1[bb], Hm1, n);
                    // sampled rows clamped into the block's window, as (y - ylo) * Wp
                    Maxs(y0[bb], y0[bb], yLo, n); Mins(y0[bb], y0[bb], yHi, n);
                    Maxs(y1[bb], y1[bb], yLo, n); Mins(y1[bb], y1[bb], yHi, n);
                    Adds(rt0[off+bb], y0[bb], negYlo, n); Muls(rt0[off+bb], rt0[off+bb], fWp, n);
                    Adds(rt1[off+bb], y1[bb], negYlo, n); Muls(rt1[off+bb], rt1[off+bb], fWp, n);
                    Adds(px0[off+bb], x0[bb], zero, n); Adds(px1[off+bb], x1[bb], zero, n);
                    // Reuse the four corner/row-term slots as the flat gather indices.
                    // The original columns and row terms are dead after these four sums.
                    Add(acc[bb], rt0[off+bb], px0[off+bb], n);
                    Add(tmp[bb], rt0[off+bb], px1[off+bb], n);
                    Add(x0[bb], rt1[off+bb], px0[off+bb], n);
                    Add(x1[bb], rt1[off+bb], px1[off+bb], n);
                    Cast(px0[off+bb].ReinterpretCast<int32_t>(), acc[bb], RoundMode::CAST_TRUNC, n);
                    Cast(px1[off+bb].ReinterpretCast<int32_t>(), tmp[bb], RoundMode::CAST_TRUNC, n);
                    Cast(rt0[off+bb].ReinterpretCast<int32_t>(), x0[bb], RoundMode::CAST_TRUNC, n);
                    Cast(rt1[off+bb].ReinterpretCast<int32_t>(), x1[bb], RoundMode::CAST_TRUNC, n);
                    // weights: w00=(1-wx)(1-wy) w01=wx(1-wy) w10=(1-wx)wy w11=wx*wy
                    Subs(tmp[bb], one, wx[bb], n); Subs(acc[bb], one, wy[bb], n);
                    Mul(pw00[off+bb], acc[bb], tmp[bb], n); Mul(pw01[off+bb], acc[bb], wx[bb], n);
                    Mul(pw10[off+bb], wy[bb], tmp[bb], n); Mul(pw11[off+bb], wy[bb], wx[bb], n);
                }
                // The next sample reuses xL/yL/modH/xi/yi: its MTE2 load must not land
                // before the vector ops above have read them.
                SetFlag<HardEvent::V_MTE2>(EVENT_ID2); WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            }
            // ---- pass 2: one strip per channel, all T samples of the block ----
            for (uint32_t c=0; c<C_; c++) {
                DataCopyExtParams cpS(1, span*Wp_*sizeof(half),0,0,0);
                uint32_t soff = c*HpWp_ + (uint32_t)ylo*Wp_;
                DataCopyPad(stripLH, featGm_[soff], cpS, padH);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3); WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                Cast(strip, stripLH, RoundMode::CAST_NONE, span*Wp_);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t t=0; t<Tn; t++) {
                    uint32_t off=t*rowLanes_;
                    for (uint32_t bb=0; bb<W_; bb+=chunk_) {
                        uint32_t n=W_-bb; if (n>chunk_) n=chunk_;
                        gather4f((__ubuf__ float*)strip.GetPhyAddr(),
                            (__ubuf__ uint32_t*)px0[off+bb].GetPhyAddr(), (__ubuf__ uint32_t*)px1[off+bb].GetPhyAddr(),
                            (__ubuf__ uint32_t*)rt0[off+bb].GetPhyAddr(), (__ubuf__ uint32_t*)rt1[off+bb].GetPhyAddr(),
                            (__ubuf__ float*)g00[bb].GetPhyAddr(), (__ubuf__ float*)g01[bb].GetPhyAddr(),
                            (__ubuf__ float*)g10[bb].GetPhyAddr(), (__ubuf__ float*)g11[bb].GetPhyAddr(), n);
                        // Required (see the sync notes at the top of this file).
                        PipeBarrier<PIPE_ALL>();
                        // One product and three fused multiply-accumulates.
                        Mul(acc[bb], pw00[off+bb], g00[bb], n);
                        MulAddDst(acc[bb], pw01[off+bb], g01[bb], n);
                        MulAddDst(acc[bb], pw10[off+bb], g10[bb], n);
                        MulAddDst(acc[bb], pw11[off+bb], g11[bb], n);
                        Mul(outL[bb], acc[bb], pmod[off+bb], n);
                        Cast(outH[bb], outL[bb], RoundMode::CAST_NONE, n);
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::S_MTE3>(EVENT_ID4); WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
                    DataCopyExtParams cpO(1, W_*sizeof(half),0,0,0);
                    DataCopyPad(outGm_[c*KHW_+(kb+t)*HW_+hw], outH, cpO);
                    SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
                }
            }
        }
    }

private:
    TPipe* pipe_;
    TBuf<TPosition::VECCALC> xB_,yB_,x0B_,y0B_,x1B_,y1B_,wxB_,wyB_;
    TBuf<TPosition::VECCALC> tmpB_,accB_,outB_,modHB_,outHB_;
    TBuf<TPosition::VECCALC> stripB_,stripHB_;
    TBuf<TPosition::VECCALC> xiB_,yiB_;
    TBuf<TPosition::VECCALC> g00B_,g01B_,g10B_,g11B_;
    TBuf<TPosition::VECCALC> px0B_,px1B_,rt0B_,rt1B_,pw00B_,pw01B_,pw10B_,pw11B_,pmodB_;
    GlobalTensor<half> featGm_,modGm_,outGm_;
    GlobalTensor<float> locGm_;
    uint32_t C_,K_,H_,W_,Hp_,Wp_,HW_,HpWp_,KHW_,totalBlocks_,nblk_,startBlock_,blockCount_,nchunks_,chunk_,rowLanes_,T_;
    float fWp_,Wm1_,Hm1_;
};
}

extern "C" __global__ __aicore__ void deformable_sample(GM_ADDR feat, GM_ADDR loc, GM_ADDR mod, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    AscendC::TPipe pipe;
    AscendC::KernelDeformSample op;
    op.Init(&pipe, feat, loc, mod, out, tiling_data);
    op.Process();
}
