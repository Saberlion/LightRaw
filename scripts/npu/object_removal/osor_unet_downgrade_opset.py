"""Lower the opset import of the folded UNet (OMG's ONNX front-end accepts
opset 7..18 only; the exporter wrote 19).  Keeps the external weight file."""
import sys

import onnx

src, dst, ver = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = onnx.load(src, load_external_data=False)
for o in m.opset_import:
    if o.domain in ("", "ai.onnx"):
        print("opset", o.version, "->", ver)
        o.version = ver
onnx.save(m, dst)
print("saved", dst)
