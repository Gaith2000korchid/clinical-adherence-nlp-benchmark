"""Analyse indépendante de ``regimen_basis`` à partir de rapports de benchmark.

Recalcule, sans relancer les extracteurs, l'analyse de
``adherence_extraction.evaluation.regimen_basis_analysis`` sur les prédictions
enregistrées dans un ou plusieurs rapports JSON de ``run_benchmark.py``
(par exemple un rapport spaCy et un rapport Qwen). Les rapports doivent porter
sur le même corpus (même empreinte SHA-256, mêmes références) ; un extracteur
présent dans plusieurs rapports n'est retenu qu'une fois, s'il y a produit des
prédictions identiques.

Usage :
    python scripts/analyze_regimen_basis.py RAPPORT.json [AUTRE.json ...] [--output analyse.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adherence_extraction.evaluation import EVALUATOR_VERSION, regimen_basis_analysis  # noqa: E402
from run_benchmark import portable_path, print_regimen_analysis  # noqa: E402


def merge_reports(reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Prédictions par extracteur et références communes ; refuse des corpus différents."""
    first = reports[0]
    sha = first["corpus"]["sha256"]
    ids = [d["id"] for d in first["documents"]]
    gold = [d["gold"] for d in first["documents"]]
    preds: Dict[str, List[Any]] = {}
    for rep in reports:
        if rep["corpus"]["sha256"] != sha:
            raise ValueError("Rapports sur des corpus différents (SHA-256 distincts)")
        if [d["id"] for d in rep["documents"]] != ids or [d["gold"] for d in rep["documents"]] != gold:
            raise ValueError("Rapports sur des documents ou des références différents")
        for name in rep["extractors"]:
            p = [d["predictions"][name] for d in rep["documents"]]
            if name in preds and preds[name] != p:
                raise ValueError(f"Prédictions différentes pour {name!r} d'un rapport à l'autre")
            preds[name] = p
    return {"corpus": {k: first["corpus"].get(k) for k in
                       ("sha256", "schema_version", "generator_version", "seed")},
            "gold": gold, "predictions": preds}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse indépendante de regimen_basis")
    parser.add_argument("reports", nargs="+", type=Path, help="rapports JSON de run_benchmark.py")
    parser.add_argument("--output", type=Path, default=None, help="fichier JSON de sortie")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.reports]
    merged = merge_reports(reports)
    analysis = regimen_basis_analysis(merged["predictions"], merged["gold"])
    print_regimen_analysis(analysis)
    if args.output:
        out = {"warning": "Données synthétiques : ces chiffres ne mesurent pas la généralisation.",
               "evaluator_version": EVALUATOR_VERSION,
               "sources": [portable_path(p) for p in args.reports],
               "corpus": merged["corpus"], "analysis": analysis}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                               newline="\n")
        print(f"\nAnalyse écrite : {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
