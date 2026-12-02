#!/bin/sh
# Keep the driver's stdout banner in the raw log; the CSV contains only data.
set -eu
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
    -isystem headers/3rd_party/OpenCLHeaders -isystem /usr/include/opencv4 \
    resample_bench.cpp -l:libOpenCL.so.1 -lopencv_core -lopencv_imgproc -lopencv_imgcodecs \
    -o resample_bench >bench-build.log 2>&1
mkdir rgb
taskset -c 0-3 ./resample_bench resample.cl rgb \
    inputs/notice.png inputs/receipt.jpg inputs/mixed.jpg inputs/omni-en-single.jpg \
    inputs/omni-zh-single.jpg inputs/omni-zh-double.jpg >bench-raw.log 2>bench.log
awk -F, 'NR==1 || (NF==11 && $2 ~ /^aa-(cubic|lanczos)$/)' bench-raw.log >bench.csv
test "$(wc -l <bench.csv)" -eq 13
cat bench.csv
