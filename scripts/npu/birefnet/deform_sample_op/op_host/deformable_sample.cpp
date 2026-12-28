#include "deformable_sample_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static ge::graphStatus CheckSupport(const ge::Operator&, ge::AscendString& result)
{
    result = ge::AscendString("1");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* feat = context->GetInputShape(0);
    const gert::StorageShape* loc = context->GetInputShape(1);
    const gert::StorageShape* mod = context->GetInputShape(2);
    const gert::StorageShape* out = context->GetOutputShape(0);
    // All tensors are 4-D: feat [1,C,Hp,Wp], loc [1,2K,H,W] ((k,c) packed into
    // the channel axis exactly like the 6-D [1,1,K,2,H,W] layout), mod [1,K,H,W],
    // out [1,C*K,H,W] (channel = c*K + k). Only ranks <= 4 compile reliably on X90.
    if (feat->GetStorageShape().GetDimNum() != 4 || loc->GetStorageShape().GetDimNum() != 4 ||
        mod->GetStorageShape().GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    const auto& fs = feat->GetStorageShape();
    const auto& ls = loc->GetStorageShape();
    const auto& ms = mod->GetStorageShape();
    const auto& os = out->GetStorageShape();
    const uint32_t c = static_cast<uint32_t>(fs.GetDim(1));
    const uint32_t h = static_cast<uint32_t>(ls.GetDim(2));
    const uint32_t w = static_cast<uint32_t>(ls.GetDim(3));
    const uint32_t hp = static_cast<uint32_t>(fs.GetDim(2));
    const uint32_t wp = static_cast<uint32_t>(fs.GetDim(3));
    if (ls.GetDim(1) % 2 != 0) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t k = static_cast<uint32_t>(ls.GetDim(1)) / 2;
    if (c == 0 || k == 0 || h == 0 || w == 0 || hp == 0 || wp == 0 ||
        ms.GetDim(1) != static_cast<int64_t>(k) || ms.GetDim(2) != static_cast<int64_t>(h) ||
        ms.GetDim(3) != static_cast<int64_t>(w) ||
        os.GetDimNum() != 4 || os.GetDim(1) != static_cast<int64_t>(c) * k ||
        os.GetDim(2) != static_cast<int64_t>(h) || os.GetDim(3) != static_cast<int64_t>(w)) {
        return ge::GRAPH_FAILED;
    }
    DeformSampleTilingData tiling;
    tiling.set_C(c);
    tiling.set_K(k);
    tiling.set_H(h);
    tiling.set_W(w);
    tiling.set_Hp(hp);
    tiling.set_Wp(wp);
    tiling.set_fWp(static_cast<float>(wp));
    tiling.set_fWm1(static_cast<float>(wp - 1));
    tiling.set_fHm1(static_cast<float>(hp - 1));
    // 16 blocks: on X90 the H=256,K=49 kernel takes ~2.65 s with 12-28 blocks but
    // ~3.6 s with 32 (measured 2026-12-27); <=8 blocks fail at run time.
    const uint32_t used_core = 16;
    tiling.set_usedCore(used_core);
    {
        // Per-sample buffers: 2 corner columns + 2 row terms + 4 weights + 1 modulation.
        uint32_t rowLanes = (w + 63u) / 64u * 64u;
        uint32_t perSample = 9u * rowLanes * 4u;
        uint32_t fixed = 32u * wp * 6u + 11u * rowLanes * 4u + 2u * rowLanes * 2u + 2u * rowLanes * 4u + 4096u;
        // X90 ub_size is 122880 B. Stay just below it: W=256 selects T=6, smaller
        // shapes select T<=7, and the persistent buffers plus the strip fit in UB.
        uint32_t t = 7u;
        while (t > 1u && fixed + t * perSample > 122000u) t--;
        tiling.set_blkT(t);
    }
    context->SetBlockDim(used_core);
    auto* raw = context->GetRawTilingData();
    if (raw == nullptr || raw->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tiling.GetDataSize());
    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* feat = context->GetInputShape(0);
    const gert::Shape* loc = context->GetInputShape(1);
    gert::Shape* out = context->GetOutputShape(0);
    const gert::Shape* mod = context->GetInputShape(2);
    out->SetDimNum(4);
    out->SetDim(0, 1);
    out->SetDim(1, feat->GetDim(1) * mod->GetDim(1));
    out->SetDim(2, loc->GetDim(2));
    out->SetDim(3, loc->GetDim(3));
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class DeformableSample : public OpDef {
public:
    explicit DeformableSample(const char* name) : OpDef(name)
    {
        this->Input("feat").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("loc").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Input("mod").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().SetCheckSupport(optiling::CheckSupport);
        this->AICore().AddConfig("kirinx90");
    }
};
OP_ADD(DeformableSample);
}  // namespace ops
