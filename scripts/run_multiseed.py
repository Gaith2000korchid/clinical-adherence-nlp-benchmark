"""Benchmark reproductible sur plusieurs graines du générateur synthétique.

Pour chaque graine : génère le corpus en mémoire (déterministe), le valide,
applique les extracteurs (règles, et spaCy avec --nlp), évalue dans les quatre
modes, puis agrège (moyenne, écart-type, min, max). Le résultat JSON contient
l'empreinte SHA-256 de chaque corpus, ce qui permet de vérifier qu'une
nouvelle exécution porte sur les mêmes documents.

Attention : changer de graine ne change pas les gabarits ; cette variabilité
ne mesure pas la généralisation.

Usage :
    python scripts/run_multiseed.py --seeds 1-10 --n 120 --output results/schema_2.1/multiseed_rules.json
    python scripts/run_multiseed.py --seeds 1-10 --nlp --output results/schema_2.1/multiseed_rules_spacy.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import generate_synthetic_data as gen  # noqa: E402
from adherence_extraction.corpus import validate_corpus  # noqa: E402
from adherence_extraction.evaluation import (  # noqa: E402
    EVALUATOR_VERSION, MODES, attribute_agreement, evaluate_all, regimen_basis_analysis,
)
from adherence_extraction.rules_extractor import extract_with_rules  # noqa: E402
from run_benchmark import environment_info  # noqa: E402


def parse_seeds(spec: str) -> List[int]:
    """« 1-10 » ou « 1,5,42 » (combinables : « 1-3,42 »)."""
    seeds: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            seeds.extend(range(a, b + 1))
        elif part:
            seeds.append(int(part))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"Graines invalides ou dupliquées : {spec!r}")
    return seeds


def corpus_sha256(corpus: Dict[str, Any]) -> str:
    """Empreinte du corpus tel que l'écrit le générateur (indent=2, UTF-8)."""
    return hashlib.sha256(json.dumps(corpus, indent=2, ensure_ascii=False).encode("utf-8")).hexdigest()


def _stats(values: List[float]) -> Dict[str, Any]:
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values), "n": len(values)}


def run(seeds: List[int], n: int, use_nlp: bool) -> Dict[str, Any]:
    extractors = {"Règles": extract_with_rules}
    if use_nlp:
        from adherence_extraction.nlp_extractor import check_spacy, extract_with_nlp
        ok, msg = check_spacy()
        if not ok:
            raise SystemExit(f"spaCy indisponible : {msg}")
        extractors["NLP (spaCy)"] = extract_with_nlp

    per_seed: Dict[str, Dict[int, Any]] = {name: {} for name in extractors}
    corpora: Dict[int, Dict[str, Any]] = {}
    for seed in seeds:
        corpus = gen.generate_corpus(n, seed)
        errors = validate_corpus(corpus)
        if errors:
            raise SystemExit(f"Corpus graine {seed} invalide : {errors[:5]}")
        docs = corpus["documents"]
        gold = [d["annotations"] for d in docs]
        corpora[seed] = {"sha256": corpus_sha256(corpus),
                         "n_events": sum(len(g) for g in gold)}
        for name, fn in extractors.items():
            preds = [fn(d["text"]) for d in docs]
            metrics = evaluate_all(preds, gold)
            per_seed[name][seed] = {
                mode: {"micro": m["micro"], "macro": {k: m["macro"][k] for k in ("precision", "recall", "f1")},
                       "counts": m["counts"],
                       "by_type_f1": {t: v["f1"] for t, v in m["by_type"].items()}}
                for mode, m in metrics.items()
            }
            per_seed[name][seed]["attribute_agreement"] = {
                f: {k: a[k] for k in ("n_pairs", "n_correct", "accuracy")}
                for f, a in attribute_agreement(preds, gold).items()}
            rb = regimen_basis_analysis({name: preds}, gold)["extractors"][name]
            per_seed[name][seed]["regimen_basis"] = {
                "n_matched": rb["n_matched"], "n_ambiguous": rb["n_ambiguous"],
                "n_unmatched_reference": rb["n_unmatched_reference"],
                "accuracy": rb["report"]["accuracy"], "macro_f1": rb["report"]["macro_f1"],
                "baseline_null_accuracy": rb["baseline_null"]["accuracy"],
                "baseline_null_macro_f1": rb["baseline_null"]["macro_f1"],
            }

    aggregate: Dict[str, Any] = {}
    for name, seeds_res in per_seed.items():
        aggregate[name] = {}
        for mode in MODES:
            aggregate[name][mode] = {
                "micro_f1": _stats([r[mode]["micro"]["f1"] for r in seeds_res.values()]),
                "macro_f1": _stats([r[mode]["macro"]["f1"] for r in seeds_res.values()]),
                "fp_total": sum(r[mode]["counts"]["fp"] for r in seeds_res.values()),
                "fn_total": sum(r[mode]["counts"]["fn"] for r in seeds_res.values()),
            }
        aggregate[name]["regimen_basis"] = {
            k: _stats([r["regimen_basis"][k] for r in seeds_res.values() if r["regimen_basis"][k] is not None])
            for k in ("accuracy", "macro_f1", "baseline_null_accuracy", "baseline_null_macro_f1")
        }
    return {
        "warning": "Corpus synthétiques générés par gabarits : la variabilité entre graines "
                   "ne mesure pas la généralisation.",
        "schema_version": gen.SCHEMA_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "generator_version": gen.GENERATOR_VERSION,
        "n_documents_per_seed": n,
        "seeds": seeds,
        "corpora": corpora,
        "environment": environment_info(),
        "aggregate": aggregate,
        "per_seed": per_seed,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark multi-graines reproductible")
    parser.add_argument("--seeds", default="1-10", help="graines, ex. 1-10 ou 1,5,42 (défaut : 1-10)")
    parser.add_argument("--n", type=int, default=120, help="documents par graine (défaut : 120)")
    parser.add_argument("--nlp", action="store_true", help="inclut l'extracteur spaCy")
    parser.add_argument("--output", type=Path, default=None, help="fichier JSON de résultats")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    result = run(parse_seeds(args.seeds), args.n, args.nlp)
    for name, modes in result["aggregate"].items():
        for mode, a in modes.items():
            if mode == "regimen_basis":
                print(f"{name:12s} regimen_basis macro-F1 {a['macro_f1']['mean']:.4f} ± {a['macro_f1']['sd']:.4f} "
                      f"(baseline null {a['baseline_null_macro_f1']['mean']:.4f}) | accuracy "
                      f"{a['accuracy']['mean']:.4f} (baseline null {a['baseline_null_accuracy']['mean']:.4f})")
                continue
            mi, ma = a["micro_f1"], a["macro_f1"]
            print(f"{name:12s} {mode:9s} micro F1 {mi['mean']:.4f} ± {mi['sd']:.4f} "
                  f"[{mi['min']:.4f}, {mi['max']:.4f}] | macro F1 {ma['mean']:.4f} "
                  f"| FP {a['fp_total']} FN {a['fn_total']}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                               newline="\n")
        print(f"Résultats écrits : {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
