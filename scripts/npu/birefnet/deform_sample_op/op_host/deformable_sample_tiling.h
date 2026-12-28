#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DeformSampleTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, C);
    TILING_DATA_FIELD_DEF(uint32_t, K);
    TILING_DATA_FIELD_DEF(uint32_t, H);
    TILING_DATA_FIELD_DEF(uint32_t, W);
    TILING_DATA_FIELD_DEF(uint32_t, Hp);
    TILING_DATA_FIELD_DEF(uint32_t, Wp);
    TILING_DATA_FIELD_DEF(float, fWp);
    TILING_DATA_FIELD_DEF(float, fWm1);
    TILING_DATA_FIELD_DEF(float, fHm1);
    TILING_DATA_FIELD_DEF(uint32_t, usedCore);
    TILING_DATA_FIELD_DEF(uint32_t, blkT);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DeformableSample, DeformSampleTilingData)
}  // namespace optiling
