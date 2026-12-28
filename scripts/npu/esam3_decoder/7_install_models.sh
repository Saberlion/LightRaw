#!/bin/bash
# Install the validated decoder artifacts into the app's OHOS model dir.
# usage: install_decoder_models.sh
D=/home/w/cann92/work/esam3dec
M=/mnt/c/workspace/LightRaw/src-tauri/libs/ohos/models
set -e
cp "$D/esam3_dec_geo.onnx"        "$M/efficientsam3_ev_m_decoder_geo.onnx"
cp "$D/tf_npu_u.omc"              "$M/efficientsam3_ev_m_decoder_tf.omc"
cp "$D/tf_om_xe90.om"             "$M/efficientsam3_ev_m_decoder_tf.om"
ls -la "$M" | grep decoder
sha256sum "$M/efficientsam3_ev_m_decoder_geo.onnx" "$M/efficientsam3_ev_m_decoder_tf.omc" "$M/efficientsam3_ev_m_decoder_tf.om" | cut -c1-16,65-
