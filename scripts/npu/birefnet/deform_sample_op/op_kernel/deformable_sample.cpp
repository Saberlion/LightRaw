#include "kernel_operator.h"
using namespace AscendC;

// Sync notes for this kernel on X90 (measured 2026-12-27, see
// docs/npu/BIREFNET_NPU_OPTIMIZATION.md):
//  - The full-pipeline barrier after each gather4f is required: without it (or with a
//    Reg::LocalMemBar / PIPE_V barrier instead) the output is wrong.
//  - Doing the bilinear multiply-add in registers, or gathering several chunks before
//    one barrier, also produced wrong output (channel-shifted); both were abandoned.
//  - No barrier is needed between the strip Cast and the first gather (bit-identical).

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
        totalRows_ = K_ * H_;
        uint32_t usedCore = td.usedCore;
        uint32_t blockRows = (totalRows_ + usedCore - 1) / usedCore;
        startRow_ = blockRows * GetBlockIdx();
        uint32_t endRow = startRow_ + blockRows; if (endRow > totalRows_) endRow = totalRows_;
        rowCount_ = endRow > startRow_ ? endRow - startRow_ : 0;
        // Vector width per instruction (64 floats = 256 B for wide rows). Keep at least two
        // iterations per row for W <= 64 (a single-iteration loop mis-aligned one output
        // channel, R81b). Measured on X90: 32 vs 64 lanes makes no speed difference here.
        chunk_ = (W_ >= 128) ? 64 : ((W_ >= 64) ? 32 : 16);
        nchunks_ = (W_ + chunk_ - 1) / chunk_;
        featGm_.SetGlobalBuffer((__gm__ half*)feat, C_ * HpWp_);
        locGm_.SetGlobalBuffer((__gm__ float*)loc, K_ * 2 * HW_);
        modGm_.SetGlobalBuffer((__gm__ half*)mod, KHW_);
        outGm_.SetGlobalBuffer((__gm__ half*)out, C_ * KHW_);
        // Register loads move 64 lanes; pad every per-row buffer to 64 lanes so
        // the unmasked loads at the end of a row stay inside their buffer.
        uint32_t rowLanes = (W_ + 63u) & ~63u;
        uint32_t wB = rowLanes * sizeof(float);
        uint32_t iB = rowLanes * sizeof(uint32_t);
        pipe_->InitBuffer(xB_, wB); pipe_->InitBuffer(yB_, wB);
        pipe_->InitBuffer(x0B_, wB); pipe_->InitBuffer(y0B_, wB);
        pipe_->InitBuffer(x1B_, wB); pipe_->InitBuffer(y1B_, wB);
        pipe_->InitBuffer(wxB_, wB); pipe_->InitBuffer(wyB_, wB);
        pipe_->InitBuffer(w00B_, wB); pipe_->InitBuffer(w01B_, wB);
        pipe_->InitBuffer(w10B_, wB); pipe_->InitBuffer(w11B_, wB);
        pipe_->InitBuffer(tmpB_, wB); pipe_->InitBuffer(accB_, wB);
        pipe_->InitBuffer(modB_, wB); pipe_->InitBuffer(outB_, wB);
        pipe_->InitBuffer(stripB_, 32 * Wp_ * sizeof(float));
        pipe_->InitBuffer(stripHB_, 32 * Wp_ * sizeof(half));
        pipe_->InitBuffer(xiB_, iB); pipe_->InitBuffer(yiB_, iB);
        pipe_->InitBuffer(y0iB_, iB); pipe_->InitBuffer(y1iB_, iB);
        pipe_->InitBuffer(redIB_, 8 * sizeof(int32_t)); pipe_->InitBuffer(rtmpIB_, iB);
        pipe_->InitBuffer(i00B_, iB); pipe_->InitBuffer(i01B_, iB);
        pipe_->InitBuffer(i10B_, iB); pipe_->InitBuffer(i11B_, iB);
        pipe_->InitBuffer(g00B_, wB); pipe_->InitBuffer(g01B_, wB);
        pipe_->InitBuffer(g10B_, wB); pipe_->InitBuffer(g11B_, wB);
        pipe_->InitBuffer(outHB_, rowLanes * sizeof(half)); pipe_->InitBuffer(modHB_, rowLanes * sizeof(half));
    }
    __aicore__ inline void Process()
    {
        if (rowCount_ == 0 || nchunks_ == 0) return;
        LocalTensor<float> xL=xB_.Get<float>(), yL=yB_.Get<float>();
        LocalTensor<float> x0=x0B_.Get<float>(), y0=y0B_.Get<float>(), x1=x1B_.Get<float>(), y1=y1B_.Get<float>();
        LocalTensor<float> wx=wxB_.Get<float>(), wy=wyB_.Get<float>();
        LocalTensor<float> w00=w00B_.Get<float>(), w01=w01B_.Get<float>(), w10=w10B_.Get<float>(), w11=w11B_.Get<float>();
        LocalTensor<float> tmp=tmpB_.Get<float>(), acc=accB_.Get<float>();
        LocalTensor<float> modL=modB_.Get<float>(), outL=outB_.Get<float>();
        LocalTensor<float> strip=stripB_.Get<float>();
        LocalTensor<half> stripLH=stripHB_.Get<half>();
        LocalTensor<int32_t> xi=xiB_.Get<int32_t>(), yi=yiB_.Get<int32_t>(), y0i=y0iB_.Get<int32_t>(), y1i=y1iB_.Get<int32_t>();
        LocalTensor<int32_t> redI=redIB_.Get<int32_t>(), rtmpI=rtmpIB_.Get<int32_t>();
        LocalTensor<uint32_t> i00=i00B_.Get<uint32_t>(), i01=i01B_.Get<uint32_t>(), i10=i10B_.Get<uint32_t>(), i11=i11B_.Get<uint32_t>();
        LocalTensor<float> g00=g00B_.Get<float>(), g01=g01B_.Get<float>(), g10=g10B_.Get<float>(), g11=g11B_.Get<float>();
        LocalTensor<half> outH=outHB_.Get<half>(), modH=modHB_.Get<half>();
        DataCopyPadExtParams<float> padF(true,0,0,0);
        DataCopyPadExtParams<half> padH(true,0,0,0);
        float fWp=fWp_, one=1.0f, zero=0.0f, Wm1=Wm1_, Hm1=Hm1_;
        for (uint32_t r=0; r<rowCount_; r++) {
            uint32_t row=startRow_+r; uint32_t k=row/H_; uint32_t h=row%H_; uint32_t hw=h*W_;
            DataCopyExtParams cpF(1, W_*sizeof(float),0,0,0);
            DataCopyPad(yL, locGm_[(k*2+0)*HW_+hw], cpF, padF);
            DataCopyPad(xL, locGm_[(k*2+1)*HW_+hw], cpF, padF);
            DataCopyExtParams cpH(1, W_*sizeof(half),0,0,0);
            DataCopyPad(modH, modGm_[k*HW_+hw], cpH, padH);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            Cast(modL, modH, RoundMode::CAST_NONE, W_);
            // Row window loaded into UB. Real offsets for K>=49 reach h-14..h+15,
            // so use the full 32-row buffer; rows are clamped into the window below.
            int32_t dmn = (K_ >= 25) ? -16 : -3;
            uint32_t win = (K_ >= 25) ? 32u : 9u;
            int32_t ybase = (int32_t)h + dmn; if (ybase < 0) ybase = 0;
            uint32_t stripH = win; if (ybase + stripH > Hp_) stripH = Hp_ - ybase;
            if (stripH>32) stripH=32;
            for (uint32_t bb=0; bb<W_; bb+=chunk_) {
                uint32_t n = W_-bb; if (n>chunk_) n=chunk_;
                Maxs(xL[bb], xL[bb], zero, n); Mins(xL[bb], xL[bb], Wm1, n);
                Maxs(yL[bb], yL[bb], zero, n); Mins(yL[bb], yL[bb], Hm1, n);
                Cast(xi[bb], xL[bb], RoundMode::CAST_TRUNC, n); Cast(x0[bb], xi[bb], RoundMode::CAST_NONE, n);
                Cast(yi[bb], yL[bb], RoundMode::CAST_TRUNC, n); Cast(y0[bb], yi[bb], RoundMode::CAST_NONE, n);
                Sub(wx[bb], xL[bb], x0[bb], n); Sub(wy[bb], yL[bb], y0[bb], n);
                Maxs(x0[bb], x0[bb], zero, n); Mins(x0[bb], x0[bb], Wm1, n);
                Maxs(y0[bb], y0[bb], zero, n); Mins(y0[bb], y0[bb], Hm1, n);
                Adds(x1[bb], x0[bb], one, n); Mins(x1[bb], x1[bb], Wm1, n);
                Adds(y1[bb], y0[bb], one, n); Mins(y1[bb], y1[bb], Hm1, n);
                // Keep both sampled rows inside the loaded strip (never read UB garbage).
                int32_t yLoI = ybase, yHiI = ybase + (int32_t)stripH - 1;
                float yLo = (float)yLoI, yHi = (float)yHiI;
                Maxs(y0[bb], y0[bb], yLo, n); Mins(y0[bb], y0[bb], yHi, n);
                Maxs(y1[bb], y1[bb], yLo, n); Mins(y1[bb], y1[bb], yHi, n);
                Subs(tmp[bb], one, wx[bb], n); Subs(acc[bb], one, wy[bb], n);
                Mul(w00[bb], acc[bb], tmp[bb], n); Mul(w01[bb], acc[bb], wx[bb], n);
                Mul(w10[bb], wy[bb], tmp[bb], n); Mul(w11[bb], wy[bb], wx[bb], n);
                Adds(tmp[bb], y0[bb], (float)(-ybase), n); Muls(tmp[bb], tmp[bb], fWp, n);
                Add(acc[bb], tmp[bb], x0[bb], n); Cast(i00[bb].ReinterpretCast<int32_t>(), acc[bb], RoundMode::CAST_TRUNC, n);
                Add(acc[bb], tmp[bb], x1[bb], n); Cast(i01[bb].ReinterpretCast<int32_t>(), acc[bb], RoundMode::CAST_TRUNC, n);
                Adds(tmp[bb], y1[bb], (float)(-ybase), n); Muls(tmp[bb], tmp[bb], fWp, n);
                Add(acc[bb], tmp[bb], x0[bb], n); Cast(i10[bb].ReinterpretCast<int32_t>(), acc[bb], RoundMode::CAST_TRUNC, n);
                Add(acc[bb], tmp[bb], x1[bb], n); Cast(i11[bb].ReinterpretCast<int32_t>(), acc[bb], RoundMode::CAST_TRUNC, n);
            }
            for (uint32_t c=0; c<C_; c++) {
                DataCopyExtParams cpS(1, stripH*Wp_*sizeof(half),0,0,0);
                uint32_t soff = c*HpWp_ + (uint32_t)ybase*Wp_;
                DataCopyPad(stripLH, featGm_[soff], cpS, padH);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3); WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                Cast(strip, stripLH, RoundMode::CAST_NONE, stripH*Wp_);
                for (uint32_t bb=0; bb<W_; bb+=chunk_) {
                    uint32_t n = W_-bb; if (n>chunk_) n=chunk_;
                    gather4f((__ubuf__ float*)strip.GetPhyAddr(),
                        (__ubuf__ uint32_t*)i00[bb].GetPhyAddr(), (__ubuf__ uint32_t*)i01[bb].GetPhyAddr(),
                        (__ubuf__ uint32_t*)i10[bb].GetPhyAddr(), (__ubuf__ uint32_t*)i11[bb].GetPhyAddr(),
                        (__ubuf__ float*)g00[bb].GetPhyAddr(), (__ubuf__ float*)g01[bb].GetPhyAddr(),
                        (__ubuf__ float*)g10[bb].GetPhyAddr(), (__ubuf__ float*)g11[bb].GetPhyAddr(), n);
                    // Required (see the sync notes at the top of this file).
                    PipeBarrier<PIPE_ALL>();
                    Mul(acc[bb], w00[bb], g00[bb], n);
                    Mul(tmp[bb], w01[bb], g01[bb], n); Add(acc[bb], acc[bb], tmp[bb], n);
                    Mul(tmp[bb], w10[bb], g10[bb], n); Add(acc[bb], acc[bb], tmp[bb], n);
                    Mul(tmp[bb], w11[bb], g11[bb], n); Add(acc[bb], acc[bb], tmp[bb], n);
                    Mul(outL[bb], acc[bb], modL[bb], n);
                    Cast(outH[bb], outL[bb], RoundMode::CAST_NONE, n);
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::S_MTE3>(EVENT_ID4); WaitFlag<HardEvent::S_MTE3>(EVENT_ID4);
                DataCopyExtParams cpO(1, W_*sizeof(half),0,0,0);
                DataCopyPad(outGm_[c*KHW_+k*HW_+hw], outH, cpO);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
            }
        }
    }
private:
    TPipe* pipe_;
    TBuf<TPosition::VECCALC> xB_,yB_,x0B_,y0B_,x1B_,y1B_,wxB_,wyB_,w00B_,w01B_,w10B_,w11B_,tmpB_,accB_,modB_,outB_,stripB_,stripHB_,xiB_,yiB_,y0iB_,y1iB_,redIB_,rtmpIB_,i00B_,i01B_,i10B_,i11B_,g00B_,g01B_,g10B_,g11B_,outHB_,modHB_;
    GlobalTensor<half> featGm_,modGm_,outGm_;
    GlobalTensor<float> locGm_;
    uint32_t C_,K_,H_,W_,Hp_,Wp_,HW_,HpWp_,KHW_,totalRows_,startRow_,rowCount_,nchunks_,chunk_;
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
