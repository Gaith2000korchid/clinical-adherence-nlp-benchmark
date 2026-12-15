"""Script principal de benchmark.

    1. Charge et valide un corpus au schéma 2.1 (par défaut celui du
       générateur courant, data/raw/synthetic_samples_schema2.1_gen2.1.1.json,
       généré s'il est absent).
    2. Applique l'extracteur par règles, et en option l'extracteur NLP spaCy
       (--nlp) et l'extracteur LLM Ollama (--llm).
    3. Évalue les prédictions dans les quatre modes (relaxed, polarity, strict,
       extended ; cf. docs/annotation_guidelines.md), plus l'accord sur
       ``regimen_basis``, mesuré à part (accord, et analyse indépendante :
       distribution, matrice de confusion, P/R/F1 par classe, macro-F1,
       baseline constante ``null``, population commune aux extracteurs).
    4. Affiche un résumé, quelques exemples et les métriques ; exporte en
       option un rapport JSON complet (--report) : environnement, versions,
       empreinte du corpus, durées, métriques et prédictions individuelles.
       Les chemins y sont écrits relativement à la racine du projet.

Usage :
    python scripts/run_benchmark.py [--data PATH] [--examples 5] [--report out.json]
    python scripts/run_benchmark.py --nlp
    python scripts/run_benchmark.py --llm --model qwen3.5:4b --limit 20

Les données sont SYNTHÉTIQUES (gabarits) : les scores mesurent la cohérence
avec les gabarits, pas la généralisation à des comptes-rendus réels.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENERATOR = PROJECT_ROOT / "scripts" / "generate_synthetic_data.py"

# Permet l'exécution sans `pip install -e .`
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import generate_synthetic_data as _gen  # noqa: E402

DATA_PATH = _gen.DEFAULT_OUTPUT  # corpus du générateur courant (schéma + version du générateur)

from adherence_extraction.corpus import CorpusError, corpus_summary  # noqa: E402
from adherence_extraction.corpus import load_corpus as _load_and_validate  # noqa: E402
from adherence_extraction.evaluation import (  # noqa: E402
    EVALUATOR_VERSION, MODES, attribute_agreement, evaluate_all, regimen_basis_analysis,
)
from adherence_extraction.llm_extractor import (  # noqa: E402
    check_ollama, extract_with_llm_status, get_ollama_info,
)
from adherence_extraction.nlp_extractor import check_spacy, extract_with_nlp, get_nlp  # noqa: E402
from adherence_extraction.rules_extractor import extract_with_rules  # noqa: E402

EVENT_TYPES = ("Prescription", "Prise", "Interruption")


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

def load_corpus(path: Path = DATA_PATH, generate_if_missing: Optional[bool] = None) -> Dict[str, Any]:
    """Charge et valide un corpus 2.1 (``adherence_extraction.corpus``).

    Le corpus par défaut est généré s'il manque ; un chemin explicite
    inexistant est une erreur. Les corpus v1 et 2.0 sont refusés.
    """
    path = Path(path)
    if generate_if_missing is None:
        generate_if_missing = path.resolve() == DATA_PATH.resolve()
    if not path.exists() and generate_if_missing:
        print(f"{path} introuvable : génération du corpus synthétique 2.1...")
        subprocess.run([sys.executable, str(GENERATOR), "--output", str(path)], check=True)
    return _load_and_validate(path)


def portable_path(value: Any) -> Any:
    """Chemin relatif à la racine du projet (pas de chemin personnel dans les
    rapports) ; un fichier hors du projet est réduit à « <externe>/nom »."""
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return f"<externe>/{path.name}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Exécution
# ---------------------------------------------------------------------------

def run_extractor(name: str, fn: Callable[[str], Tuple[List[dict], Optional[str]]],
                  samples: List[dict], show_progress: bool = False) -> Dict[str, Any]:
    """Applique ``fn`` (texte -> (événements, erreur)) à chaque document."""
    preds: List[List[dict]] = []
    errors: List[Optional[str]] = []
    per_doc: List[float] = []
    start = time.perf_counter()
    for i, s in enumerate(samples, 1):
        t0 = time.perf_counter()
        events, err = fn(s["text"])
        per_doc.append(time.perf_counter() - t0)
        preds.append(events)
        errors.append(err)
        if show_progress and (i % 5 == 0 or i == len(samples)):
            print(f"  [{name}] {i}/{len(samples)} textes ({time.perf_counter() - start:.0f} s)",
                  flush=True)
    total = time.perf_counter() - start
    return {
        "predictions": preds,
        "errors": errors,
        "duration_s": total,
        "per_text_ms_mean": 1000 * total / max(1, len(samples)),
        "per_text_ms_max": 1000 * max(per_doc, default=0.0),
        "n_errors": sum(e is not None for e in errors),
        "error_types": dict(Counter(e for e in errors if e)),
    }


def _no_error(fn: Callable[[str], List[dict]]) -> Callable[[str], Tuple[List[dict], None]]:
    return lambda text: (fn(text), None)


# ---------------------------------------------------------------------------
# Versions et environnement
# ---------------------------------------------------------------------------

def _pkg_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_info() -> Dict[str, Any]:
    def git(*args: str) -> Optional[str]:
        try:
            out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                                 text=True, timeout=10)
            return out.stdout.strip() if out.returncode == 0 else None
        except Exception:
            return None
    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"),
            "dirty": bool(status) if status is not None else None}


def environment_info() -> Dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": {p: _pkg_version(p) for p in ("spacy", "fr_core_news_sm", "fr_core_news_md",
                                                  "ollama", "medkit-lib", "pytest")},
        "git": _git_info(),
    }


# ---------------------------------------------------------------------------
# Affichage
# ---------------------------------------------------------------------------

def _format_event(ev: dict) -> str:
    skip = {"type", "evidence", "medication_span", "negated"}
    fields = ", ".join(f"{k}={v!r}" for k, v in ev.items() if k not in skip and v is not None)
    neg = {True: " [NÉGATION]", None: " [négation ?]"}.get(ev.get("negated"), "")
    return f"{ev['type']}{neg} : {fields}"


def print_summary(samples: List[dict], results: Dict[str, Dict[str, Any]]) -> None:
    gold_counts = Counter(a["type"] for s in samples for a in s["annotations"])
    gold_neg = Counter(a["type"] for s in samples for a in s["annotations"] if a.get("negated"))
    names = list(results)
    w = max(16, *(len(n) + 2 for n in names))
    preds = {n: results[n]["predictions"] for n in names}

    print("=" * 72)
    print(f"Résumé : {len(samples)} textes (données SYNTHÉTIQUES)")
    print("=" * 72)
    for n in names:
        empty = sum(1 for p in preds[n] if not p)
        no_med = sum(1 for p in preds[n] for ev in p if not ev.get("medication"))
        err = results[n]["n_errors"]
        print(f"[{n}] textes sans événement : {empty} | événements sans médicament : {no_med}"
              f" | erreurs techniques : {err}")
    print()
    print(f"{'Type':<14}{'Référence':>11}" + "".join(f"{n:>{w}}" for n in names)
          + "   niés (réf. / " + " / ".join(names) + ")")
    print("-" * 72)
    counts = {n: Counter(ev["type"] for p in preds[n] for ev in p) for n in names}
    negs = {n: Counter(ev["type"] for p in preds[n] for ev in p if ev.get("negated")) for n in names}
    for t in EVENT_TYPES:
        row = f"{t:<14}{gold_counts[t]:>11}" + "".join(f"{counts[n][t]:>{w}}" for n in names)
        print(f"{row}   " + " / ".join([str(gold_neg[t])] + [str(negs[n][t]) for n in names]))
    print("-" * 72)
    totals = "".join(f"{sum(len(p) for p in preds[n]):>{w}}" for n in names)
    print(f"{'Total':<14}{sum(gold_counts.values()):>11}{totals}")


def print_examples(samples: List[dict], results: Dict[str, Dict[str, Any]], n_examples: int) -> None:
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
        for name, res in results.items():
            print(f"  {name} :")
            for ev in res["predictions"][idx]:
                print(f"    - {_format_event(ev)}")
            if not res["predictions"][idx]:
                print("    (aucun)" + (f" [erreur : {res['errors'][idx]}]" if res["errors"][idx] else ""))


def _fmt(x: Optional[float]) -> str:
    return f"{x:>8.3f}" if x is not None else f"{'n/a':>8}"


def print_metrics(metrics: Dict[str, Dict[str, dict]], results: Dict[str, Dict[str, Any]]) -> None:
    names = list(metrics)
    col = 24
    width = 14 + col * len(names)
    for mode in MODES:
        print()
        print("=" * width)
        print(f"Mode {mode}")
        print("=" * width)
        print(f"{'':<14}" + "".join(f"{n:>{col}}" for n in names))
        print(f"{'Type':<14}" + "".join(f"{'P':>8}{'R':>8}{'F1':>8}" for _ in names))
        print("-" * width)
        for t in EVENT_TYPES:
            cells = "".join(_fmt(metrics[n][mode]["by_type"][t]["precision"])
                            + _fmt(metrics[n][mode]["by_type"][t]["recall"])
                            + _fmt(metrics[n][mode]["by_type"][t]["f1"]) for n in names)
            support = metrics[names[0]][mode]["by_type"][t]["support"]
            print(f"{t:<14}{cells}   (support {support})")
        print("-" * width)
        for label, key in (("Micro", "micro"), ("Macro", "macro")):
            cells = "".join(_fmt(metrics[n][mode][key]["precision"]) + _fmt(metrics[n][mode][key]["recall"])
                            + _fmt(metrics[n][mode][key]["f1"]) for n in names)
            print(f"{label:<14}{cells}")
        for n in names:
            c = metrics[n][mode]["counts"]
            print(f"  [{n}] TP={c['tp']} FP={c['fp']} FN={c['fn']}")
    print()
    for n in names:
        r = results[n]
        print(f"[{n}] durée {r['duration_s']:.2f} s ({r['per_text_ms_mean']:.1f} ms/texte en moyenne, "
              f"max {r['per_text_ms_max']:.0f} ms) | erreurs : {r['n_errors']} {r['error_types'] or ''}")


def print_regimen_analysis(a: Dict[str, Any]) -> None:
    """Résumé de ``regimen_basis_analysis`` (cf. evaluation.py)."""
    dist = ", ".join(f"{k}={v}" for k, v in a["reference_distribution"].items())
    print(f"\nAnalyse indépendante de {a['field']} : {a['n_reference_events']} événements de référence ({dist})")
    for name, e in a["extractors"].items():
        r, b = e["report"], e["baseline_null"]
        print(f"  [{name}] appariés {e['n_matched']} (dont ambigus {e['n_ambiguous']}), "
              f"non appariés {e['n_unmatched_reference']} | "
              f"accuracy {_fmt(r['accuracy']).strip()} (baseline null {_fmt(b['accuracy']).strip()}) | "
              f"macro-F1 {_fmt(r['macro_f1']).strip()} (baseline null {_fmt(b['macro_f1']).strip()})")
        print("      " + " ; ".join(
            f"{c} P={_fmt(v['precision']).strip()} R={_fmt(v['recall']).strip()} F1={_fmt(v['f1']).strip()}"
            f" (n={v['support']})" for c, v in r["per_class"].items()))
    c = a["common"]
    print(f"  Population commune (appariée par tous les extracteurs) : {c['n']} événements")


# ---------------------------------------------------------------------------
# Rapport JSON
# ---------------------------------------------------------------------------

def build_report(args: argparse.Namespace, data_path: Path, corpus: Dict[str, Any],
                 samples: List[dict], results: Dict[str, Dict[str, Any]],
                 metrics: Dict[str, Dict[str, dict]], extractor_info: Dict[str, Any],
                 agreement: Dict[str, Dict[str, dict]],
                 regimen_analysis: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "warning": "Données synthétiques générées par gabarits : pas de données cliniques réelles ; "
                   "les scores ne mesurent pas la généralisation.",
        "command": [portable_path(a) if Path(a).is_absolute() else a for a in sys.argv],
        "arguments": {k: (portable_path(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "environment": environment_info(),
        "evaluator_version": EVALUATOR_VERSION,
        "corpus": {
            "path": portable_path(data_path),
            "sha256": sha256_file(data_path),
            "schema_version": corpus.get("schema_version"),
            "generator_version": corpus.get("generator_version"),
            "synthetic": corpus.get("synthetic"),
            "seed": corpus.get("seed"),
            "n_documents_total": len(corpus["documents"]),
            "n_documents_evaluated": len(samples),
            "summary": corpus_summary(corpus),
        },
        "extractors": {
            name: {"info": extractor_info.get(name, {}),
                   **{k: v for k, v in r.items() if k not in ("predictions", "errors")}}
            for name, r in results.items()
        },
        "metrics": metrics,
        "attribute_agreement": agreement,
        "regimen_basis_analysis": regimen_analysis,
        "documents": [
            {"id": s["id"], "text": s["text"], "gold": s["annotations"],
             "predictions": {n: r["predictions"][i] for n, r in results.items()},
             "errors": {n: r["errors"][i] for n, r in results.items() if r["errors"][i]}}
            for i, s in enumerate(samples)
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark d'extraction d'observance")
    parser.add_argument("--data", type=Path, default=DATA_PATH,
                        help=f"corpus JSON au schéma 2.1 (défaut : {DATA_PATH.relative_to(PROJECT_ROOT)})")
    parser.add_argument("--report", type=Path, default=None, help="exporte le rapport complet en JSON")
    parser.add_argument("--examples", type=int, default=5, help="nombre d'exemples affichés")
    parser.add_argument("--nlp", action="store_true", help="lance aussi l'extracteur NLP (spaCy)")
    parser.add_argument("--llm", action="store_true", help="lance aussi l'extracteur LLM (Ollama)")
    parser.add_argument("--model", default="mistral", help="modèle Ollama (défaut : mistral)")
    parser.add_argument("--limit", type=int, default=None,
                        help="n'évalue que les N premiers textes (utile avec --llm, plus lent)")
    args = parser.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):  # console Windows non UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    try:
        corpus = load_corpus(args.data)
    except CorpusError as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 2
    if corpus.get("generator_version") != _gen.GENERATOR_VERSION:
        print(f"[info] corpus produit par le générateur {corpus.get('generator_version')} "
              f"(générateur courant : {_gen.GENERATOR_VERSION}) : ne pas présenter ces résultats "
              "comme ceux du générateur courant.")
    samples = corpus["documents"]
    if args.limit is not None:
        samples = samples[: max(0, args.limit)]
    gold = [s["annotations"] for s in samples]

    results: Dict[str, Dict[str, Any]] = {}
    info: Dict[str, Any] = {"Règles": {"kind": "rules"}}
    results["Règles"] = run_extractor("Règles", _no_error(extract_with_rules), samples)

    if args.nlp:
        ok, msg = check_spacy()
        if ok:
            nlp = get_nlp()
            info["NLP (spaCy)"] = {"kind": "spacy", "model": f"{nlp.meta.get('lang')}_{nlp.meta.get('name')}",
                                   "model_version": nlp.meta.get("version"),
                                   "spacy": _pkg_version("spacy")}
            results["NLP (spaCy)"] = run_extractor("NLP (spaCy)", _no_error(extract_with_nlp), samples)
        else:
            print(f"\n[!] Extracteur NLP ignoré : {msg}\n    Le benchmark continue sans lui.\n")

    if args.llm:
        ok, msg = check_ollama(args.model)
        if ok:
            name = f"LLM ({args.model})"
            info[name] = {"kind": "ollama", **get_ollama_info(args.model)}
            print(f"Extraction LLM avec '{args.model}' sur {len(samples)} textes...")
            results[name] = run_extractor(
                name, lambda t: extract_with_llm_status(t, model=args.model), samples, show_progress=True
            )
        else:
            print(f"\n[!] Extracteur LLM ignoré : {msg}\n    Le benchmark continue sans lui.\n")

    metrics = {name: evaluate_all(r["predictions"], gold) for name, r in results.items()}
    agreement = {name: attribute_agreement(r["predictions"], gold) for name, r in results.items()}
    regimen = regimen_basis_analysis({n: r["predictions"] for n, r in results.items()}, gold)

    print_summary(samples, results)
    print_examples(samples, results, args.examples)
    print_metrics(metrics, results)
    print("\nAccord hors métriques (paires appariées en mode relaxed) :")
    for name, fields in agreement.items():
        for field, a in fields.items():
            acc = f"{a['accuracy']:.3f}" if a["accuracy"] is not None else "n/a"
            print(f"  [{name}] {field} : {a['n_correct']}/{a['n_pairs']} = {acc}")
    print_regimen_analysis(regimen)

    if args.report:
        report = build_report(args, Path(args.data), corpus, samples, results, metrics, info, agreement,
                              regimen)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with open(args.report, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nRapport JSON écrit : {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
