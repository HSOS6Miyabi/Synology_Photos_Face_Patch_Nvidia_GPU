#!/usr/bin/env bash
set -euo pipefail
sdk=$1
lib=$2
mkdir -p build
cxx=g++
if [ -n "${CXX:-}" ]; then cxx=$CXX; fi
ie="$sdk/inference-engine"
"$cxx" -std=c++14 -O2 -fPIC -shared -pthread -Wno-deprecated-declarations \
  -DIE_BUILD_POSTFIX='""' -DIMPLEMENT_INFERENCE_ENGINE_PLUGIN -D_GLIBCXX_USE_CXX11_ABI=1 \
  -I"$ie/include" -I"$ie/src/plugin_api" -I"$ie/src/preprocessing" \
  -I"$ie/src/inference_engine" -I"$ie/src/common" \
  -I"$sdk/ngraph/core/include" \
  -Wl,-z,relro,-z,now -Wl,-soname,libspcuda_backend.so -Wl,-rpath,'$ORIGIN' \
  src/backend.cpp -L"$lib" -linference_engine -o build/libspcuda_backend.so
"$cxx" -std=c++14 -O2 -pthread -Wno-deprecated-declarations -D_GLIBCXX_USE_CXX11_ABI=1 \
  -I"$ie/include" src/verify.cpp -L"$lib" -Wl,-rpath-link,"$lib" -linference_engine -ldl \
  -o build/spcuda-verify
