#!/bin/sh
# Native Debian 11 ARM64 build in an isolated board directory with pinned headers.
set -eu
if [ "$#" -ne 2 ]; then
    echo "Usage: build.sh MNN_BUNDLE RKNN_VISION_BUNDLE" >&2
    exit 2
fi
bundle=$1
vision=$2
g++ -std=c++17 -O2 -fno-rtti -Wall -Wextra -Werror -pthread -I. \
    -isystem headers/include -isystem headers/transformers/llm/engine/include \
    -isystem headers/transformers/llm/engine/src -isystem headers/3rd_party \
    -isystem headers/apps/frameworks/3rd_party/include -isystem headers/3rd_party/OpenCLHeaders \
    -isystem /usr/include/opencv4 main.cpp -L"$bundle" -L"$vision/lib" \
    -l:libOpenCL.so.1 -lMNN -lrknnrt -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -o edgedoc_pipeline
