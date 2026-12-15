"""Comparaison générateur 2.1.0 (archivé) / 2.1.1 (corrections linguistiques), graine 42.

Les deux corpus se correspondent un à un (mêmes tirages, mêmes conventions) :
seules certaines phrases changent de formulation. Pour chaque extracteur, on
compare les F1 micro des quatre modes et l'analyse de regimen_basis, puis on
sépare les documents dont le texte a changé de ceux restés identiques :
- documents identiques : un écart de prédiction n'y vient pas de la langue
  (pour le LLM : prompt modifié, non-déterminisme) ;
- documents modifiés : un écart peut venir de la correction linguistique.

Usage (depuis la racine du projet) :
    python results/comparison/gen_2.1.0_vs_2.1.1.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from adherence_extraction.evaluation import MODES, evaluate_all, regimen_basis_analysis  # noqa: E402

OLD, NEW = Path("results/schema_2.1"), Path("results/schema_2.1_gen2.1.1")
REPORTS = ("report_rules_spacy_seed42.json", "report_rules_qwen3.5-4b_seed42.json")


def load(folder):
    out = {}
    for f in REPORTS:
        p = folder / f
        if p.exists():
            out[f] = json.loads(p.read_text(encoding="utf-8"))
    return out


def correct_extended(preds, gold):
    """Nombre d'événements prédits corrects en mode extended (TP) dans un document."""
    return evaluate_all([preds], [gold])["extended"]["counts"]["tp"]


old, new = load(OLD), load(NEW)
result = {"description": __doc__, "corpus_sha256": {}, "extractors": {}}
for f in REPORTS:
    if f not in old or f not in new:
        continue
    o, n = old[f], new[f]
    result["corpus_sha256"] = {"2.1.0": o["corpus"]["sha256"], "2.1.1": n["corpus"]["sha256"]}
    assert [d["id"] for d in o["documents"]] == [d["id"] for d in n["documents"]]
    changed = [i for i, (a, b) in enumerate(zip(o["documents"], n["documents"])) if a["text"] != b["text"]]
    result["n_documents"] = len(o["documents"])
    result["n_documents_text_changed"] = len(changed)
    gold_o = [d["gold"] for d in o["documents"]]
    gold_n = [d["gold"] for d in n["documents"]]
    for ext in o["extractors"]:
        if ext in result["extractors"]:
            continue  # « Règles » figure dans les deux rapports
        po = [d["predictions"][ext] for d in o["documents"]]
        pn = [d["predictions"][ext] for d in n["documents"]]
        mo, mn = evaluate_all(po, gold_o), evaluate_all(pn, gold_n)
        ro = regimen_basis_analysis({ext: po}, gold_o)["extractors"][ext]
        rn = regimen_basis_analysis({ext: pn}, gold_n)["extractors"][ext]

        def strip(evs):
            return [{k: v for k, v in e.items() if k not in ("evidence", "medication_span")} for e in evs]

        same_text = [i for i in range(len(po)) if i not in changed]
        delta_tp = {"changed_docs": 0, "unchanged_docs": 0}
        for i in range(len(po)):
            d = correct_extended(pn[i], gold_n[i]) - correct_extended(po[i], gold_o[i])
            delta_tp["changed_docs" if i in changed else "unchanged_docs"] += d
        result["extractors"][ext] = {
            "micro_f1": {m: {"2.1.0": round(mo[m]["micro"]["f1"], 4), "2.1.1": round(mn[m]["micro"]["f1"], 4)}
                         for m in MODES},
            "regimen_basis": {
                v: {"accuracy": round(r["report"]["accuracy"], 4), "macro_f1": round(r["report"]["macro_f1"], 4),
                    "n_matched": r["n_matched"]}
                for v, r in (("2.1.0", ro), ("2.1.1", rn))
            },
            "unchanged_text_docs_with_identical_predictions": (
                f"{sum(strip(po[i]) == strip(pn[i]) for i in same_text)}/{len(same_text)}"),
            "changed_text_docs_with_identical_predictions": (
                f"{sum(strip(po[i]) == strip(pn[i]) for i in changed)}/{len(changed)}"),
            "delta_extended_tp": delta_tp,
        }

print(json.dumps(result, indent=1, ensure_ascii=False))
Path("results/comparison/gen_2.1.0_vs_2.1.1.json").write_text(
    json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
