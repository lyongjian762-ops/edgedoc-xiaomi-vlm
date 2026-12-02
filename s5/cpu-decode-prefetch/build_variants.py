"""Relink the verified ARM64 MNN Release build without modifying its objects or checkout.

Only the two AArch64 SDOT W4 assembly objects are replaced. A diagnostic library
counts the actual selected one-row kernel separately from timed variants.
"""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

REVISION = "d407447ed56c4121a11ccbd266dc184ca1ead0c2"
BASELINE_SHA = "9e1b0e5d97691489e671dcf1f2e9f28d00b815f0815f0538a604357db86e95fa"
KERNELS = {
    "fp32": ("MNNARM64", "source/backend/cpu/arm/arm64/low_memory/MNNGemmInt8AddBiasScale_ARMV82_w4_Unit.S"),
    "fp16": ("MNN_Arm82", "source/backend/arm82/asm/arm64/low_memory/MNNGemmInt8AddBiasScale_ARMV82_w4_Unit_FP16.S"),
}
# Each hint targets a cache line within the remaining packed weight of the
# current eight-output-channel tile. 64 B cache line; x3 counts 16-byte weight
# loads per block. Ignoring scale/bias bytes is a conservative lower bound.
PREFETCH = {"near": (256, "pldl1keep"), "far": (1024, "pldl2keep")}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_run(args, cwd, log):
    with log.open("a", encoding="utf-8") as out:
        out.write(shlex.join(map(str, args)) + "\n")
        out.flush()
        subprocess.run(list(map(str, args)), cwd=cwd, stdout=out, stderr=subprocess.STDOUT, check=True)


def insert_once(text, anchor, addition):
    if text.count(anchor) != 1:
        raise RuntimeError(f"expected exactly one anchor: {anchor!r}")
    return text.replace(anchor, anchor + addition, 1)


def patch_kernel(text, variant, kind):
    if variant == "register":
        if kind != "fp16":
            raise RuntimeError("register candidate applies only to the verified FP16 path")
        # TILE_1 has two vectors of four FP32 partial sums. v2 is normally
        # used for group sum only after the dot loop, and v14 is only used for
        # the first high nibble in lu8. Move those ephemeral values to v3
        # (dead at the respective points), freeing v2/v14 for cumulative sums.
        begin, end = text.index("\nTILE_1:\n"), text.index("\nTile1End:\n")
        body = text[begin:end]
        def replace(old, new):
            nonlocal body
            if body.count(old) != 1:
                raise RuntimeError(f"unexpected TILE_1 region: {old!r}")
            body = body.replace(old, new)
        replace("        ushr v14.16b, v3.16b, #4\n        and v22.16b, v3.16b, v7.16b", "        and v22.16b, v3.16b, v7.16b\n        ushr v3.16b, v3.16b, #4")
        replace(".inst 0x4f80e1c8 // sdot v8.4s, v14.16b, v0.4b[0]", ".inst 0x4f80e068 // sdot v8.4s, v3.16b, v0.4b[0]")
        replace("ld1 {v2.s}[0], [x8], x22", "ld1 {v3.s}[0], [x8], x22")
        replace("ld1 {v2.s}[0], [x27], x25", "ld1 {v3.s}[0], [x27], x25")
        if body.count("MLA_WEIGHTZERO v8, v2,") != 2 or body.count("MLA_WEIGHTZERO v9, v2,") != 2:
            raise RuntimeError("unexpected zero point correction")
        body = body.replace("MLA_WEIGHTZERO v8, v2,", "MLA_WEIGHTZERO v8, v3,").replace("MLA_WEIGHTZERO v9, v2,", "MLA_WEIGHTZERO v9, v3,")
        # Assert nothing else in this loop touches the newly reserved registers.
        if any(token in body for token in ("v2.", "v2,", "v14.", "v14,")):
            raise RuntimeError("unhandled live registers in TILE_1")
        replace("    ld1 {v10.4s, v11.4s}, [x10]\n    fadd v8.4s, v8.4s, v10.4s\n    fadd v9.4s, v9.4s, v11.4s", "    // EdgeDoc: same FP32 addition order, prior partial sums stay in v2/v14.\n    fadd v8.4s, v8.4s, v2.4s\n    fadd v9.4s, v9.4s, v14.4s")
        replace("    st1 {v8.4s, v9.4s}, [x10]\n    b TILE1_BLOCKNUM", "    mov v2.16b, v8.16b\n    mov v14.16b, v9.16b\n    b TILE1_BLOCKNUM")
        return text[:begin] + body + text[end:]
    if variant == "trace":
        # x15/x16/x17 are caller-saved scratch registers; x0-x7 and SIMD input
        # registers are untouched. Numeric flags are not an input to this ABI.
        symbol = "MNNGemmInt8AddBiasScale_ARMV82_w4_Unit" + ("_FP16" if kind == "fp16" else "")
        trace = f"""    // Diagnostic only: count calls without changing math or ABI.
    cmp x7, #1
    b.ne .Ledgedoc_many_{kind}
    adrp x16, edgedoc_{kind}_single
    add x16, x16, :lo12:edgedoc_{kind}_single
    b .Ledgedoc_add_{kind}
.Ledgedoc_many_{kind}:
    adrp x16, edgedoc_{kind}_many
    add x16, x16, :lo12:edgedoc_{kind}_many
.Ledgedoc_add_{kind}:
    ldxr x17, [x16]
    add x17, x17, #1
    stxr w15, x17, [x16]
    cbnz w15, .Ledgedoc_add_{kind}
"""
        return insert_once(text, f"asm_function {symbol}\n", trace)
    distance, hint = PREFETCH[variant]
    # Four hints cover a full 256-byte window. x16 > (distance+192)/16
    # proves the highest address is within the remaining packed weight bytes.
    # No extra load, store, or change to accumulators. The following original
    # compare instructions set the flags used by the arithmetic loop.
    last = distance + 192
    addition = f"""    // EdgeDoc: bounded software prefetch of future packed W4 cache lines.
    sub x16, x26, x19
    mul x16, x16, x3
    cmp x16, #{last // 16}
    b.le .Ledgedoc_prefetch_done_{kind}
""" + "".join(f"    prfm {hint}, [x12, #{distance + offset}]\n" for offset in (0, 64, 128, 192)) + f".Ledgedoc_prefetch_done_{kind}:\n"
    return insert_once(text, "\nTILE1_BLOCKNUM:\n", addition)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("build", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--variants", nargs="+", choices=("trace", "near", "far", "register"), default=["trace", "near", "far", "register"])
    args = ap.parse_args()
    source, build, out = (p.resolve() for p in (args.source, args.build, args.output))
    if subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise RuntimeError("unexpected MNN source revision")
    if sha(build / "libMNN.so") != BASELINE_SHA:
        raise RuntimeError("original build does not match the proven board library")
    out.mkdir(parents=True, exist_ok=False)
    link = shlex.split((build / "CMakeFiles/MNN.dir/link.txt").read_text())
    response = next(v[1:] for v in link if v.startswith("@"))
    objects = shlex.split((build / response).read_text())
    toolchain = next(v.split("=", 1)[1] for v in link if v.startswith("--sysroot="))
    gcc = str(Path(link[0]).with_name("aarch64-linux-gnu-gcc-10"))
    config = {"revision": REVISION, "baseline_sha256": BASELINE_SHA, "variants": {}}
    for variant in ("relink", *args.variants):
        target = out / variant
        target.mkdir()
        log = target / "build.log"
        replacements = {}
        for kind, (group, relative) in KERNELS.items():
            if variant == "relink" or (variant == "register" and kind != "fp16"):
                continue
            original = (source / relative).read_text()
            pinned = subprocess.check_output(["git", "-C", str(source), "show", REVISION + ":" + relative], text=True)
            if original != pinned:
                raise RuntimeError("upstream kernel is not pristine")
            modified = patch_kernel(original, variant, kind)
            dest = target / Path(relative).name
            dest.write_text(modified)
            (target / (kind + ".diff")).write_text("".join(difflib.unified_diff(original.splitlines(True), modified.splitlines(True), fromfile="a/"+relative, tofile="b/"+relative)))
            flags = {}
            for line in (build / f"CMakeFiles/{group}.dir/flags.make").read_text().splitlines():
                if line.startswith(("ASM_DEFINES =", "ASM_INCLUDES =", "ASM_FLAGS =")):
                    key, value = line.split("=", 1)
                    flags[key.strip()] = shlex.split(value)
            obj = target / (dest.name + ".o")
            checked_run([gcc, "--sysroot="+toolchain, *flags["ASM_DEFINES"], *flags["ASM_INCLUDES"], *flags["ASM_FLAGS"], "-o", obj, "-c", dest], build, log)
            key = f"CMakeFiles/{group}.dir/{relative}.o"
            if objects.count(key) != 1:
                raise RuntimeError(f"missing object {key}")
            replacements[key] = str(obj)
        new_objects = [replacements.get(obj, obj) for obj in objects]
        if variant == "trace":
            src = Path(__file__).with_name("trace_counters.cpp").resolve()
            obj = target / "trace_counters.o"
            checked_run([link[0], "--sysroot="+toolchain, "-B/usr/aarch64-linux-gnu/bin/", "-std=c++11", "-O2", "-fPIC", "-fvisibility=hidden", "-o", obj, "-c", src], build, log)
            new_objects.append(str(obj))
        rsp = target / "objects.rsp"
        rsp.write_text(" ".join(shlex.quote(v) for v in new_objects)+"\n")
        cmd = ["@"+str(rsp) if v == "@"+response else str(target/"libMNN.so") if v == "libMNN.so" else v for v in link]
        checked_run(cmd, build, log)
        config["variants"][variant] = {"sha256": sha(target/"libMNN.so"), "changed_objects": list(replacements), "prefetch": PREFETCH.get(variant)}
        print(variant, config["variants"][variant], flush=True)
    config["relink_byte_identical"] = config["variants"]["relink"]["sha256"] == BASELINE_SHA
    (out/"manifest.json").write_text(json.dumps(config, indent=2)+"\n")
    if not config["relink_byte_identical"]:
        raise RuntimeError("unmodified relink differs from the proven library; do not benchmark")


if __name__ == "__main__":
    main()
