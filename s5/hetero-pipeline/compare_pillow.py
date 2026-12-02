"""Offline reference check only: compare the board's raw RGB with Pillow 10.4."""
import argparse
import json
from pathlib import Path

from PIL import Image, __version__


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    args = ap.parse_args()
    comparisons = []
    for path in sorted((args.archive / "inputs").iterdir()):
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            for kind, filt in (("aa-cubic", Image.Resampling.BICUBIC), ("aa-lanczos", Image.Resampling.LANCZOS)):
                ref = rgb.resize((448, 448), filt).tobytes()
                actual = (args.archive / "rgb" / f"{path.name}.{kind}.rgb").read_bytes()
                assert len(ref) == len(actual) == 448 * 448 * 3
                diff = [abs(a-b) for a, b in zip(ref, actual)]
                row = {"image": path.name, "filter": kind, "max_abs_diff": max(diff),
                       "different_channel_values": sum(v != 0 for v in diff), "mae": sum(diff)/len(diff)}
                comparisons.append(row)
                print(row)
    (args.archive / "pillow-compare.json").write_text(json.dumps({"pillow_version": __version__, "comparisons": comparisons}, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
