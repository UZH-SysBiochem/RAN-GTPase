#!/usr/bin/env python3
"""Build a csv linking guide sequences / genes to all their GO term annotations.

Joins:
  - data/annotation/dolcetto_gene_annotation_short.csv (sequence -> gene_symbol)
  - data/go/HUMAN-uniprot.gaf (gene_symbol -> GO_ID, aspect)
  - data/go/go.json (GO_ID -> label, namespace)

Output columns: sequence, gene_symbol, GO_ID, GO_label, GO_type
where GO_type is one of cellular_component, molecular_function, biological_process.
One row per (sequence, GO term) edge.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOLCETTO = ROOT / "data/annotation/dolcetto_gene_annotation_short.csv"
GAF = ROOT / "data/go/HUMAN-uniprot.gaf"
GO_JSON = ROOT / "data/go/go.json"
OUT = ROOT / "data/go/guide_go_terms.csv"

ASPECT_TO_NAMESPACE = {
    "C": "cellular_component",
    "F": "molecular_function",
    "P": "biological_process",
}


def load_go_terms():
    """Return dict GO:ID -> (label, namespace)."""
    with open(GO_JSON) as f:
        data = json.load(f)
    terms = {}
    for node in data["graphs"][0]["nodes"]:
        node_id = node.get("id", "")
        if "_GO_" not in node_id and not node_id.rsplit("/", 1)[-1].startswith("GO_"):
            continue
        short_id = "GO:" + node_id.rsplit("_", 1)[-1]
        namespace = None
        for bpv in node.get("meta", {}).get("basicPropertyValues", []):
            if bpv["pred"].endswith("hasOBONamespace"):
                namespace = bpv["val"]
                break
        if namespace is None:
            continue
        terms[short_id] = (node.get("lbl", ""), namespace)
    return terms


def load_gene_to_go():
    """Return dict gene_symbol -> set of (GO_ID, aspect)."""
    gene_to_go = {}
    with open(GAF) as f:
        for line in f:
            if line.startswith("!"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                continue
            gene_symbol = fields[2]
            go_id = fields[4]
            aspect = fields[8]
            gene_to_go.setdefault(gene_symbol, set()).add((go_id, aspect))
    return gene_to_go


def main():
    go_terms = load_go_terms()
    gene_to_go = load_gene_to_go()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(DOLCETTO, newline="") as fin, open(OUT, "w", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.writer(fout)
        writer.writerow(["sequence", "gene_symbol", "GO_ID", "GO_label", "GO_type"])
        for row in reader:
            sequence = row["sequence"]
            gene_symbol = row["gene_symbol"]
            for go_id, aspect in sorted(gene_to_go.get(gene_symbol, ())):
                label, namespace = go_terms.get(go_id, ("", ASPECT_TO_NAMESPACE.get(aspect, "")))
                writer.writerow([sequence, gene_symbol, go_id, label, namespace])

    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
