"""Script principal de benchmark.

    1. Charge data/raw/synthetic_samples.json (le génère s'il est absent).
    2. Applique l'extracteur par règles, et en option l'extracteur NLP spaCy
       (--nlp) et l'extracteur LLM Ollama (--llm).
    3. Évalue les prédictions contre les annotations gold (P/R/F1).
    4. Affiche un résumé, quelques exemples et les métriques côte à côte.

Usage :
    python scripts/run_benchmark.py [--examples 5]
    python scripts/run_benchmark.py --nlp
    python scripts/run_benchmark.py --nlp --llm [--model mistral] [--limit 20]

Sans spaCy / modèle français (--nlp) ou sans Ollama (--llm), l'extracteur
concerné est ignoré avec un message explicatif et le benchmark continue.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "synthetic_samples.json"
GENERATOR = PROJECT_ROOT / "scripts" / "generate_synthetic_data.py"

# Permet l'exécution sans `pip install -e .`
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adherence_extraction.evaluation import evaluate  # noqa: E402
from adherence_extraction.llm_extractor import check_ollama, extract_with_llm  # noqa: E402
from adherence_extraction.nlp_extractor import check_spacy, extract_with_nlp  # noqa: E402
from adherence_extraction.rules_extractor import extract_with_rules  # noqa: E402

EVENT_TYPES = ("Prescription", "Prise", "Interruption")


def load_samples(path: Path = DATA_PATH) -> list[dict]:
    """Charge le jeu synthétique ; lance le générateur si le fichier manque."""
    if not path.exists():
        print(f"{path} introuvable : génération des données synthétiques...")
        subprocess.run([sys.executable, str(GENERATOR), "--output", str(path)], check=True)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_extractor(name: str, fn: Callable[[str], list[dict]], samples: list[dict],
                  show_progress: bool = False) -> tuple[list[list[dict]], float]:
    """Applique ``fn`` à chaque texte ; renvoie (prédictions, durée en secondes)."""
    preds: list[list[dict]] = []
    start = time.perf_counter()
    for i, s in enumerate(samples, 1):
        preds.append(fn(s["text"]))
        if show_progress and (i % 5 == 0 or i == len(samples)):
            elapsed = time.perf_counter() - start
            print(f"  [{name}] {i}/{len(samples)} textes ({elapsed:.0f} s)", flush=True)
    return preds, time.perf_counter() - start


def _format_event(ev: dict) -> str:
    skip = {"type", "evidence", "medication_span"}
    fields = ", ".join(f"{k}={v!r}" for k, v in ev.items() if k not in skip and v not in (None, False))
    neg = " [NÉGATION]" if ev.get("negated") else ""
    return f"{ev['type']}{neg} : {fields}"


def print_summary(samples: list[dict], results: dict[str, list[list[dict]]]) -> None:
    """Comptes d'événements extraits par type, pour chaque extracteur."""
    gold_counts = Counter(a["type"] for s in samples for a in s["annotations"])
    gold_neg = Counter(a["type"] for s in samples for a in s["annotations"] if a.get("negated"))
    names = list(results)
    w = max(16, *(len(n) + 2 for n in names))  # largeur des colonnes d'extracteurs

    print("=" * 72)
    print(f"Résumé : {len(samples)} textes")
    print("=" * 72)
    for name, preds in results.items():
        empty = sum(1 for p in preds if not p)
        no_med = sum(1 for p in preds for ev in p if not ev.get("medication"))
        print(f"[{name}] textes sans événement : {empty} | événements sans médicament : {no_med}")
    print()
    header = f"{'Type':<14}{'Référence':>11}" + "".join(f"{n:>{w}}" for n in names)
    print(header + "   négués (réf. / " + " / ".join(names) + ")")
    print("-" * 72)
    counts = {n: Counter(ev["type"] for p in results[n] for ev in p) for n in names}
    negs = {n: Counter(ev["type"] for p in results[n] for ev in p if ev.get("negated")) for n in names}
    for t in EVENT_TYPES:
        row = f"{t:<14}{gold_counts[t]:>11}" + "".join(f"{counts[n][t]:>{w}}" for n in names)
        neg = " / ".join([str(gold_neg[t])] + [str(negs[n][t]) for n in names])
        print(f"{row}   {neg}")
    print("-" * 72)
    totals = "".join(f"{sum(len(p) for p in results[n]):>{w}}" for n in names)
    print(f"{'Total':<14}{sum(gold_counts.values()):>11}{totals}")


def print_examples(samples: list[dict], results: dict[str, list[list[dict]]], n_examples: int) -> None:
    if n_examples <= 0 or not samples:
        return
    print()
    print(f"Exemples ({n_examples}) :")
    step = max(1, len(samples) // n_examples)
    for idx in list(range(0, len(samples), step))[:n_examples]:
        sample = samples[idx]
        print("-" * 72)
        print(f"[{sample['id']}] {sample['text']}")
        print("  Référence :")
        for ann in sample["annotations"]:
            print(f"    - {_format_event(ann)}")
        for name, preds in results.items():
            print(f"  {name} :")
            for ev in preds[idx]:
                print(f"    - {_format_event(ev)}")
            if not preds[idx]:
                print("    (aucun)")


def print_metrics(metrics: dict[str, dict], timings: dict[str, float], n_texts: int) -> None:
    """Affiche P/R/F1 par type et global, extracteurs côte à côte."""
    names = list(metrics)
    col = 24
    width = 14 + col * len(names)
    print()
    print("=" * width)
    print("Évaluation (TP = même type + même médicament, insensible à la casse)")
    print("=" * width)
    print(f"{'':<14}" + "".join(f"{n:>{col}}" for n in names))
    print(f"{'Type':<14}" + "".join(f"{'P':>8}{'R':>8}{'F1':>8}" for _ in names))
    print("-" * width)

    def row(label: str, getter: Callable[[dict], dict]) -> None:
        cells = ""
        for n in names:
            m = getter(metrics[n])
            cells += f"{m['precision']:>8.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}"
        print(f"{label:<14}{cells}")

    for t in EVENT_TYPES:
        row(t, lambda m, t=t: m["by_type"][t])
    print("-" * width)
    row("Global (micro)", lambda m: m["overall"])
    row("Macro", lambda m: m["macro"])
    print()
    for n in names:
        c = metrics[n]["counts"]
        per_text = timings[n] / max(1, n_texts)
        print(f"[{n}] TP={c['tp']} FP={c['fp']} FN={c['fn']} | "
              f"durée {timings[n]:.1f} s ({per_text * 1000:.0f} ms/texte)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark d'extraction d'observance")
    parser.add_argument("--examples", type=int, default=5, help="nombre d'exemples affichés")
    parser.add_argument("--nlp", action="store_true", help="lance aussi l'extracteur NLP (spaCy)")
    parser.add_argument("--llm", action="store_true", help="lance aussi l'extracteur LLM (Ollama)")
    parser.add_argument("--model", default="mistral", help="modèle Ollama (défaut : mistral)")
    parser.add_argument("--limit", type=int, default=None,
                        help="n'évalue que les N premiers textes (utile avec --llm, plus lent)")
    args = parser.parse_args()

    # Évite un plantage sur une console Windows non UTF-8
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    samples = load_samples()
    if args.limit is not None:
        samples = samples[: max(0, args.limit)]
    gold = [s["annotations"] for s in samples]

    results: dict[str, list[list[dict]]] = {}
    timings: dict[str, float] = {}
    results["Règles"], timings["Règles"] = run_extractor("Règles", extract_with_rules, samples)

    if args.nlp:
        ok, msg = check_spacy()
        if ok:
            results["NLP (spaCy)"], timings["NLP (spaCy)"] = run_extractor(
                "NLP (spaCy)", extract_with_nlp, samples
            )
        else:
            print(f"\n[!] Extracteur NLP ignoré : {msg}")
            print("    Le benchmark continue sans l'extracteur NLP.\n")

    if args.llm:
        ok, msg = check_ollama(args.model)
        if ok:
            name = f"LLM ({args.model})"
            print(f"Extraction LLM avec '{args.model}' sur {len(samples)} textes...")
            results[name], timings[name] = run_extractor(
                name, lambda t: extract_with_llm(t, model=args.model), samples, show_progress=True
            )
        else:
            print(f"\n[!] Extracteur LLM ignoré : {msg}")
            print("    Le benchmark continue sans l'extracteur LLM.\n")

    metrics = {name: evaluate(preds, gold) for name, preds in results.items()}

    print_summary(samples, results)
    print_examples(samples, results, args.examples)
    print_metrics(metrics, timings, len(samples))


if __name__ == "__main__":
    main()
