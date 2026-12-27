#include "register/register.h"

namespace domi {
Status ParseParamDeformableSample(const ge::Operator& op_src, ge::Operator& op_dest)
{
    return SUCCESS;
}

REGISTER_CUSTOM_OP("DeformableSample")
    .FrameworkType(ONNX)
    .OriginOpType("ai.onnx::11::DeformableSample")
    .ParseParamsByOperatorFn(ParseParamDeformableSample);
}  // namespace domi
