#!/bin/bash
# Build the DeformableSample custom operator package for kirinx90.
SDK=${KIRIN_CANN_SDK:-/home/w/cann92/sdk/cann-9.2.0}
PYVENV=${KIRIN_PYTHON_VENV:-/home/w/cann92/venv310}
export KIRIN_CANN_WORK=${KIRIN_CANN_WORK:-/home/w/cann92/kirinx90-omg}
PROJ=${1:-$(cd "$(dirname "$(realpath "$0")")" && pwd)}
unset TOOLCHAIN_HOME TOOLKIT_HOME
export ASCEND_HOME_PATH="$SDK"
export ASCEND_TOOLKIT_HOME="$SDK"
export PATH="$SDK/x86_64-linux/bin:$SDK/compiler/bin:$SDK/bin:$PATH"
export LD_LIBRARY_PATH="$SDK/lib64:$SDK/x86_64-linux/lib64:$SDK/x86_64-linux/devlib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$SDK/python/site-packages:$SDK/omg/tools/tools_ascendc/package/python:$KIRIN_CANN_WORK/onnx-python:$PYVENV/lib/python3.10/site-packages:${PYTHONPATH:-}"
export ASCEND_TENSOR_COMPILER_INCLUDE="$SDK/compiler/include"
cd "$PROJ" || exit 1
rm -rf build_out
cmake --preset default -DASCEND_CANN_PACKAGE_PATH="$SDK" > configure.log 2>&1
rc=$?
echo "configure rc=$rc"
if [ $rc -ne 0 ]; then tail -n 40 configure.log; exit 1; fi
cmake --build build_out --target binary -j8 > binary.log 2>&1
rc=$?
echo "binary rc=$rc"
if [ $rc -ne 0 ]; then grep -E 'error|Error|错误' binary.log | head -n 30; tail -n 30 binary.log; exit 1; fi
cmake --build build_out --target package -j8 > package.log 2>&1
rc=$?
echo "package rc=$rc"
if [ $rc -ne 0 ]; then tail -n 30 package.log; exit 1; fi
ls -lh build_out/*.run
