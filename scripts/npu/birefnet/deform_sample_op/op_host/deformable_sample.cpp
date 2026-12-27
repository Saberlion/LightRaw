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
    const gert::StorageShape* out = context->GetOutputShape(0);
    if (feat->GetStorageShape().GetDimNum() != 4 || loc->GetStorageShape().GetDimNum() != 6) {
        return ge::GRAPH_FAILED;
    }
    const auto& fs = feat->GetStorageShape();
    const auto& ls = loc->GetStorageShape();
    const auto& os = out->GetStorageShape();
    const uint32_t c = static_cast<uint32_t>(fs.GetDim(1));
    const uint32_t k = static_cast<uint32_t>(ls.GetDim(2));
    const uint32_t h = static_cast<uint32_t>(ls.GetDim(4));
    const uint32_t w = static_cast<uint32_t>(ls.GetDim(5));
    const uint32_t hp = static_cast<uint32_t>(fs.GetDim(2));
    const uint32_t wp = static_cast<uint32_t>(fs.GetDim(3));
    if (c == 0 || k == 0 || h == 0 || w == 0 || hp == 0 || wp == 0 ||
        os.GetDimNum() != 6 || os.GetDim(1) != 1 || os.GetDim(2) != c ||
        os.GetDim(3) != k || os.GetDim(4) != h || os.GetDim(5) != w) {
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
    const uint32_t used_core = 32;
    tiling.set_usedCore(used_core);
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
    out->SetDimNum(6);
    out->SetDim(0, 1);
    out->SetDim(1, 1);
    out->SetDim(2, feat->GetDim(1));
    out->SetDim(3, loc->GetDim(2));
    out->SetDim(4, loc->GetDim(4));
    out->SetDim(5, loc->GetDim(5));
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
