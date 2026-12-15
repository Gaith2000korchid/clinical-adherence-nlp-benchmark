"""Ré-étiquetage déterministe du corpus 2.0 aux conventions 2.1 (évaluées dans les 4 modes)
et réévaluation des prédictions 2.0 archivées : isole l'effet des conventions."""
import copy, json, sys
from pathlib import Path
sys.path.insert(0, "src")
from adherence_extraction.evaluation import evaluate_all

R20 = Path("results/schema_2.0")
corpus = json.loads((R20 / "corpus_seed42.json").read_text(encoding="utf-8"))
changes = {"fenetre_initiative": 0, "a_interrompu_initiative": 0, "refus_injections_initiative": 0,
           "negated_interruption_reason": 0, "ne_plus_prendre_adherence": 0}

def relabel(a):
    a = copy.deepcopy(a); t = a["evidence"]["text"]
    if a["type"] == "Interruption":
        if t.startswith("Fenêtre thérapeutique") and a["initiative"] is not None:
            a["initiative"] = None; changes["fenetre_initiative"] += 1
        if "a interrompu" in t and a["reason"] != "décision du patient" and a["initiative"] is not None:
            a["initiative"] = None; changes["a_interrompu_initiative"] += 1
        if a["reason"] == "refus des injections" and a["initiative"] is not None:
            a["initiative"] = None; changes["refus_injections_initiative"] += 1
        if a["negated"] and a["reason"] is not None:
            a["reason"] = None; changes["negated_interruption_reason"] += 1
    if a["type"] == "Prise" and a["negated"] and "ne plus prendre" in t and a["adherence"] is not None:
        a["adherence"] = None; changes["ne_plus_prendre_adherence"] += 1
    return a

gold20 = [d["annotations"] for d in corpus["documents"]]
gold21 = [[relabel(a) for a in g] for g in gold20]
n_changed = sum(a != b for g0, g1 in zip(gold20, gold21) for a, b in zip(g0, g1))
out = {"description": __doc__, "relabel_changes": changes, "n_annotations_changed": n_changed,
       "n_annotations": sum(map(len, gold20)), "micro_f1": {}}
for f in ("report_rules_spacy_seed42.json", "report_rules_qwen3.5-4b_seed42.json"):
    r = json.loads((R20 / f).read_text(encoding="utf-8"))
    for ext in r["documents"][0]["predictions"]:
        preds = [d["predictions"][ext] for d in r["documents"]]
        a, b = evaluate_all(preds, gold20), evaluate_all(preds, gold21)
        out["micro_f1"][ext] = {m: {"gold_2.0": round(a[m]["micro"]["f1"], 4), "gold_2.0_relabelled_2.1": round(b[m]["micro"]["f1"], 4)} for m in a}
print(json.dumps(out, indent=1, ensure_ascii=False))
Path("results/comparison").mkdir(exist_ok=True)
