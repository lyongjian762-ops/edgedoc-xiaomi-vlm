"""Compare the actual quantization groups in two exported MNN graphs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline_export", "baseline_deploy", "candidate", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = {}
    graphs = []
    for folder, deploy, label, expected in ((args.baseline_export, args.baseline_deploy, "q4-64", 64),
                                           (args.candidate, args.candidate, "q4-128", 128)):
        graph = json.loads((folder / "llm.mnn.json").read_text())
        graphs.append(graph)
        ops = [op for op in graph["oplists"] if op["type"] == "Convolution"]
        groups = Counter()
        for op in ops:
            main = op["main"]
            quan = main["quanParameter"]
            assert quan["aMaxOrBits"] == 4 and quan["scaleStorage"] == "FP16"
            ic, oc = (main["common"][k] for k in ("inputCount", "outputCount"))
            count = quan["readType"]
            assert count > 0 and count % oc == 0 and ic % (count // oc) == 0
            group = ic // (count // oc)
            assert group == expected and main["external"][2] == count * 4
            groups[group] += 1
        names = ("llm.mnn", "llm.mnn.weight", "llm_config.json", "tokenizer.mtok")
        result[label] = {"file_sizes": {name: (deploy / name).stat().st_size for name in names},
                         "projection_count": len(ops), "actual_quant_blocks_by_projection": dict(groups),
                         "projection_scale_bytes": sum(op["main"]["external"][2] for op in ops),
                         "weights_sha256": hashlib.sha256((deploy / "llm.mnn.weight").read_bytes()).hexdigest(),
                         "graph_sha256": hashlib.sha256((deploy / "llm.mnn").read_bytes()).hexdigest()}
    def topology(graph):
        return [(op["name"], op["type"], op.get("inputIndexes"), op.get("outputIndexes")) for op in graph["oplists"]]
    assert topology(graphs[0]) == topology(graphs[1])
    a, b = [json.loads((folder / "llm_config.json").read_text()) for folder in (args.baseline_deploy, args.candidate)]
    result["same_operator_topology"] = True
    result["effective_llm_config_differences"] = {k: [a.get(k), b.get(k)] for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)}
    # The deployed baseline has already corrected has_deepstack to false; compare effective configs.
    assert set(result["effective_llm_config_differences"]) == {"tie_embeddings"}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
