"""Offline ROI geometry diagnostics against original annotations, never used in planning.

Span/word polygons are rasterized at original image resolution. Metrics concern
annotation coverage, crop-boundary risk, and projected height, not OCR accuracy.
"""
import argparse
import json
from pathlib import Path
import math
import statistics

import numpy as np
from PIL import Image, ImageDraw


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def units(annotation):
    if "layout_dets" in annotation:
        for block in annotation["layout_dets"]:
            if block.get("ignore") or block.get("category_type") not in ("title", "text_block"):
                continue
            for i, span in enumerate(block.get("line_with_spans", [])):
                if span.get("category_type") not in ("text_span", "equation_inline"):
                    continue
                coords = span.get("poly")
                if coords and len(coords) == 8:
                    yield f"{block['anno_id']}:{i}", list(zip(coords[::2], coords[1::2]))
    else:
        for i, line in enumerate(annotation["valid_line"]):
            for j, word in enumerate(line["words"]):
                q = word["quad"]
                yield f"{i}:{j}", [(q[f"x{k}"], q[f"y{k}"]) for k in range(1, 5)]


def unit_stats(pts, tiles, image_size):
    xs, ys = zip(*pts)
    x0, y0 = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
    x1, y1 = min(image_size[0], math.ceil(max(xs))+1), min(image_size[1], math.ceil(max(ys))+1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"annotation outside image: {pts}")
    mask = Image.new("1", (x1-x0, y1-y0))
    ImageDraw.Draw(mask).polygon([(x-x0, y-y0) for x, y in pts], fill=1)
    poly = np.asarray(mask, dtype=bool)
    area = int(poly.sum())
    if area == 0:
        raise ValueError(f"empty polygon: {pts}")
    union = np.zeros_like(poly)
    # Approximate height from opposite quadrilateral edges (works for rotations).
    height = (math.dist(pts[0], pts[3])+math.dist(pts[1], pts[2]))/2
    best_scale = None
    max_single = 0.0
    for tile in tiles:
        tx, ty, w, h = tile["original_rect_xywh"]
        l, t = max(x0, tx), max(y0, ty)
        r, b = min(x1, tx+w), min(y1, ty+h)
        if r <= l or b <= t:
            continue
        box = np.s_[t-y0:b-y0, l-x0:r-x0]
        frac = float(poly[box].sum())/area
        union[box] = True
        max_single = max(max_single, frac)
        if frac >= .995:
            scale = 448.*height/tile["canvas_size"]
            best_scale = scale if best_scale is None else max(best_scale, scale)
    covered = int((poly & union).sum())
    return {"annotation_pixels": area, "covered_pixels": covered,
            "union_fraction": covered/area, "max_single_fraction": max_single,
            "projected_height_px": best_scale}


def evaluate(manifest, project):
    out = {}
    for sample in load(manifest)["samples"]:
        id = sample["id"]
        if id == "notice":
            out[id] = {"tiles": len(sample["tiles"]), "annotation_metrics": None}
            continue
        gt = load(project / "data/ocr-eval-mini/holdout" / id.removesuffix("-holdout") / "annotation.json")
        meta = gt["page_info"] if "layout_dets" in gt else gt["meta"]["image_size"]
        assert sample["original_size"] == [meta["width"], meta["height"]]
        rows = [{"id": i, **unit_stats(p, sample["tiles"], sample["original_size"])} for i,p in units(gt)]
        scales = [r["projected_height_px"] for r in rows if r["projected_height_px"] is not None]
        out[id] = {"tiles": len(sample["tiles"]), "unit": "text/inline_formula_span" if "layout_dets" in gt else "word",
                   "units": len(rows), "polygon_area_coverage": sum(r["covered_pixels"] for r in rows)/sum(r["annotation_pixels"] for r in rows),
                   "union_full_units": sum(r["union_fraction"] >= .995 for r in rows),
                   "single_tile_full_units": len(scales),
                   "split_units": sum(r["union_fraction"] >= .995 and r["max_single_fraction"] < .995 for r in rows),
                   "median_projected_height_px": statistics.median(scales) if scales else None,
                   "p10_projected_height_px": float(np.percentile(scales,10)) if scales else None,
                   "under_12px_or_not_fully_in_one_tile": sum(r["projected_height_px"] is None or r["projected_height_px"] < 12 for r in rows),
                   "detail": rows}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("v3",type=Path)
    p.add_argument("v4",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--candidate-label",default="v4")
    a=p.parse_args()
    results={k:evaluate(v,a.project) for k,v in (("v3",a.v3),(a.candidate_label,a.v4))}
    for id in results["v3"]:
        print(id)
        for k,d in results.items():
            print(k,{x:v for x,v in d[id].items() if x!="detail"})
    a.output.write_text(json.dumps({"scope":"geometry diagnostic only; GT never fed to planner", "results":results},indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
