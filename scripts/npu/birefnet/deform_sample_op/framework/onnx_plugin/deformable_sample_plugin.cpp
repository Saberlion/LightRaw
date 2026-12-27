#include "register/register.h"

namespace domi {
Status ParseParamDeformableSample(const ge::Operator& op_src, ge::Operator& op_dest)
{
    return SUCCESS;
}

// The ONNX parser keys custom ops as "<domain>::<opset>::<OpType>". Register the
// default ONNX domain for every opset the BiRefNet exports may carry (17) plus
// the single-op kernel models (11).
#define REGISTER_DEFORMABLE_SAMPLE_OPSET(v) \
    REGISTER_CUSTOM_OP("DeformableSample") \
        .FrameworkType(ONNX) \
        .OriginOpType("ai.onnx::" #v "::DeformableSample") \
        .ParseParamsByOperatorFn(ParseParamDeformableSample);

REGISTER_DEFORMABLE_SAMPLE_OPSET(11)
REGISTER_DEFORMABLE_SAMPLE_OPSET(12)
REGISTER_DEFORMABLE_SAMPLE_OPSET(13)
REGISTER_DEFORMABLE_SAMPLE_OPSET(14)
REGISTER_DEFORMABLE_SAMPLE_OPSET(15)
REGISTER_DEFORMABLE_SAMPLE_OPSET(16)
REGISTER_DEFORMABLE_SAMPLE_OPSET(17)
REGISTER_DEFORMABLE_SAMPLE_OPSET(18)
REGISTER_DEFORMABLE_SAMPLE_OPSET(19)
REGISTER_DEFORMABLE_SAMPLE_OPSET(20)
REGISTER_DEFORMABLE_SAMPLE_OPSET(21)
REGISTER_DEFORMABLE_SAMPLE_OPSET(22)
}  // namespace domi
