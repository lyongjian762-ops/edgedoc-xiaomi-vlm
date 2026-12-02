"""Independent native MNN relinks for stripes within a Q4/64 group."""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu-decode-kernels"))
import build as previous

VARIANTS = ("stripe16", "stripe8")


def striped(chunk):
    # A quantization block contains 16 original j positions, each 4 inputs.
    # lanes_per_block adjacent lanes cover adjacent 16-byte weight loads, then
    # advance within the same block by lanes_per_block.
    lanes = 64 // chunk
    assert lanes in (4, 8)
    s = previous.GROUP.replace("srcChannel / 16", f"srcChannel / {chunk}")
    s = s.replace("int j0 = chunk * 4;\n            int block = chunk / 4;",
                  f"int block = chunk / {lanes};\n            int j0 = block * 16 + chunk % {lanes};")
    s = s.replace("t < 4", f"t < {chunk // 4}").replace("int j = j0 + t;", f"int j = j0 + t * {lanes};")
    assert s != previous.GROUP and "int j0 = chunk * 4;" not in s
    return s


def insert(original, replacement):
    start = original.index("#if WGS >= 8")
    pos = original.index("    for(int j = lid; j < loop; j+=WGS){", start)
    return original[:pos] + replacement + original[pos:]


def selected_patch(selection):
    # Each explicitly measured output width maps to one policy; fallback is
    # the previously validated Group kernel for every other supported shape.
    # Do not touch batched/prefill kernels or repack model weights.
    def condition(shapes):
        return " || ".join(f"(srcChannel == {inc} && dstChannelC4 == {out // 4})" for inc, out in shapes)
    result = ""
    for mode in VARIANTS:
        shapes = [tuple(shape) for shape, variant in selection if variant == mode]
        if shapes:
            branch = striped(int(mode[6:]))
            branch = branch.replace("if (blockDim == 64 && srcChannel % 64 == 0)",
                                    "if (blockDim == 64 && srcChannel % 64 == 0 && (" + condition(shapes) + "))")
            result += branch
    result += previous.GROUP
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "build", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--variant", required=True, choices=(*VARIANTS, "selected"))
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--selection", type=Path)
    args = ap.parse_args()
    if args.variant == "selected":
        selection = json.loads(args.selection.read_text())["selection"]
        assert all(len(shape) == 2 and shape[1] % 8 == 0 and mode in (*VARIANTS, "group") for shape, mode in selection)
        replacement = selected_patch(selection)
    else:
        selection = None
        replacement = striped(int(args.variant[6:]))
    previous.modified = lambda source, _variant: insert(source, replacement)
    sys.argv = [sys.argv[0], str(args.source), str(args.build), str(args.output), "--variants", "group"]
    if args.profile:
        sys.argv.append("--profile")
    previous.main()
    manifest = args.output / "candidate.json"
    manifest.write_text(json.dumps({"candidate": args.variant, "shape_selection": selection,
                                    "implementation": "group/libMNN.so", "profile": args.profile},
                                   indent=2) + "\n")


if __name__ == "__main__":
    main()
