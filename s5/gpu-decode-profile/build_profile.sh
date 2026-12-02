#!/bin/bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
    echo "Usage: build_profile.sh MNN_SOURCE ORIGINAL_BUILD NEW_STAGE" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
mnn=$(realpath "$1")
original=$(realpath "$2")
mkdir "$3"
stage=$(realpath "$3")
git -C "$mnn" worktree add --detach "$stage/mnn" d407447ed56c4121a11ccbd266dc184ca1ead0c2
python3 "$here/instrument_mnn.py" "$stage/mnn"

python3 - "$original" "$stage" <<'PY'
import pathlib, subprocess, sys
original, stage = map(pathlib.Path, sys.argv[1:])
allowed = {"CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_ASM_COMPILER", "CMAKE_C_FLAGS",
           "CMAKE_CXX_FLAGS", "CMAKE_ASM_FLAGS", "CMAKE_SYSROOT", "CMAKE_SYSTEM_NAME",
           "CMAKE_SYSTEM_PROCESSOR", "CMAKE_BUILD_TYPE", "CMAKE_FIND_ROOT_PATH_MODE_PROGRAM",
           "CMAKE_FIND_ROOT_PATH_MODE_LIBRARY", "CMAKE_FIND_ROOT_PATH_MODE_INCLUDE"}
opts = []
for line in (original / "CMakeCache.txt").read_text().splitlines():
    if line.startswith(("#", "//")) or ":" not in line or "=" not in line:
        continue
    key, rest = line.split(":", 1)
    kind, value = rest.split("=", 1)
    if key in allowed or (key.startswith("MNN_") and kind == "BOOL"):
        if key in ("MNN_GPU_TIME_PROFILE", "MNN_GPU_PROFILE_SILENT"):
            value = "ON"
        opts.append(f"-D{key}={value}")
if subprocess.run(["which", "ccache"], stdout=subprocess.DEVNULL).returncode == 0:
    opts.extend(["-DCMAKE_C_COMPILER_LAUNCHER=ccache", "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"])
(stage / "configure-options.txt").write_text("\n".join(opts) + "\n")
with (stage / "configure.log").open("w") as output:
    subprocess.run(["cmake", "-S", str(stage / "mnn"), "-B", str(stage / "build"), *opts],
                   stdout=output, stderr=subprocess.STDOUT, check=True)
PY
cmake --build "$stage/build" --target MNN -j "${JOBS:-7}" > "$stage/build.log" 2>&1
echo "Profile library: $stage/build/libMNN.so"
