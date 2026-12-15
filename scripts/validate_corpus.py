"""Valide un ou plusieurs corpus annotés (schéma 2.1) avant évaluation.

Usage :
    python scripts/validate_corpus.py data/raw/synthetic_samples_schema2.1_gen2.1.1.json [autre.json ...]

Code de sortie : 0 si tous les corpus sont valides, 1 sinon.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from adherence_extraction.corpus import CorpusError, corpus_summary, load_corpus  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Valide des corpus annotés (schéma 2.1)")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    ok = True
    for path in args.paths:
        try:
            data = load_corpus(path)
        except CorpusError as exc:
            ok = False
            print(f"[INVALIDE] {exc}")
            continue
        s = corpus_summary(data)
        print(f"[OK] {path} : schéma {data['schema_version']}, {s['n_documents']} documents, "
              f"{s['events_by_type']}, {s['n_negated']} niés, synthétique={data.get('synthetic')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
