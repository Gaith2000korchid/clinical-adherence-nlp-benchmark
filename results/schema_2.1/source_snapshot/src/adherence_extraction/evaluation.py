"""Évaluation comparative (Precision, Recall, F1) en quatre modes.

Modes (clé d'appariement d'un événement) :

    relaxed   type + médicament normalisé
    polarity  relaxed + negated
    strict    polarity + dose + frequency (Prescription et Prise)
    extended  strict + duration (Prescription) ;
              + quantity, date, since, adherence (Prise) ;
              + date, reason, initiative (Interruption)

Conventions (détaillées dans docs/annotation_guidelines.md, section 9) :

- Appariement un à un, document par document, indépendant de l'ordre : le
  nombre de vrais positifs d'un document est l'intersection des multiensembles
  de clés prédites et de référence. Un doublon prédit en surnombre est un FP.
- Les valeurs textuelles sont normalisées (casse, apostrophes, virgule décimale,
  espace nombre-unité, espaces, ponctuation de bord) ; aucune autre équivalence.
- ``negated`` inconnu (None) est distinct de False ; un attribut à None est
  distinct de toute valeur.
- Micro : TP/FP/FN cumulés. Macro : moyenne non pondérée par type, en excluant
  les types absents des prédictions ET des références (tp + fp + fn = 0), dont
  les métriques valent None.
- Dénominateur nul pour une classe présente : la métrique vaut 0.0.

Attributs hors des quatre modes (schéma 2.1 : ``regimen_basis``) : mesurés à
part par ``attribute_agreement`` (accord sur les paires appariées en mode
relaxed), sans effet sur P/R/F1.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from adherence_extraction.utils import normalize_medication

EVENT_TYPES = ("Prescription", "Prise", "Interruption")
MODES = ("relaxed", "polarity", "strict", "extended")

_STRICT_ATTRS = {"Prescription": ("dose", "frequency"), "Prise": ("dose", "frequency"),
                 "Interruption": ()}
_EXTENDED_ATTRS = {"Prescription": ("duration",),
                   "Prise": ("quantity", "date", "since", "adherence"),
                   "Interruption": ("date", "reason", "initiative")}

# Champs comparés (en plus du type et du médicament), par mode et par type
MODE_FIELDS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "relaxed": {t: () for t in EVENT_TYPES},
    "polarity": {t: ("negated",) for t in EVENT_TYPES},
    "strict": {t: ("negated",) + _STRICT_ATTRS[t] for t in EVENT_TYPES},
    "extended": {t: ("negated",) + _STRICT_ATTRS[t] + _EXTENDED_ATTRS[t] for t in EVENT_TYPES},
}

Events = List[Dict[str, Any]]
EventsInput = Union[Events, Sequence[Events]]

_APOSTROPHES_RE = re.compile(r"[’‘`´]")
_DECIMAL_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_NUM_UNIT_RE = re.compile(r"(?<=\d)\s+(?=[^\W\d])")
_SPACES_RE = re.compile(r"\s+")
_EDGE_PUNCT = " \t\n.,;:!?()[]{}\"'-–—"


def normalize_value(value: Any) -> Any:
    """Normalise une valeur d'attribut pour la comparaison.

    Les booléens et None sont renvoyés tels quels (None ≠ False) ; les chaînes
    vides ou réduites à de la ponctuation deviennent None.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        value = str(value)
    if not isinstance(value, str):
        return value
    s = _APOSTROPHES_RE.sub("'", value.lower())
    s = _DECIMAL_COMMA_RE.sub(".", s)
    s = _NUM_UNIT_RE.sub("", s)
    s = _SPACES_RE.sub(" ", s).strip(_EDGE_PUNCT)
    return s or None


def event_key(event: Dict[str, Any], mode: str = "relaxed") -> tuple:
    """Clé d'appariement d'un événement pour le mode donné."""
    if mode not in MODE_FIELDS:
        raise ValueError(f"Mode inconnu : {mode!r} (attendu : {', '.join(MODES)})")
    ev_type = event.get("type")
    med = event.get("medication")
    key: List[Any] = [ev_type, normalize_medication(med) if med else None]
    for field in MODE_FIELDS[mode].get(ev_type, ("negated",)):
        key.append(normalize_value(event.get(field)))
    return tuple(key)


def _is_corpus(x: EventsInput) -> bool:
    return any(isinstance(item, (list, tuple)) for item in x)


def _as_documents(predictions: EventsInput, gold: EventsInput) -> Tuple[List[Events], List[Events]]:
    if _is_corpus(predictions) or _is_corpus(gold):
        pred_docs, gold_docs = [list(d) for d in predictions], [list(d) for d in gold]
        if len(pred_docs) != len(gold_docs):
            raise ValueError(
                f"Nombre de documents différent : {len(pred_docs)} prédits vs {len(gold_docs)} références"
            )
        return pred_docs, gold_docs
    return [list(predictions)], [list(gold)]


def match_document(preds: Events, gold: Events, mode: str = "relaxed") -> Dict[str, Dict[str, int]]:
    """TP/FP/FN par type pour un document (appariement un à un par multiensembles)."""
    pred_keys = Counter(event_key(p, mode) for p in preds)
    gold_keys = Counter(event_key(g, mode) for g in gold)
    counts: Dict[str, Dict[str, int]] = {}

    def bucket(ev_type: Any) -> Dict[str, int]:
        return counts.setdefault(str(ev_type), {"tp": 0, "fp": 0, "fn": 0})

    for key in pred_keys.keys() | gold_keys.keys():
        n_pred, n_gold = pred_keys.get(key, 0), gold_keys.get(key, 0)
        c = bucket(key[0])
        tp = min(n_pred, n_gold)
        c["tp"] += tp
        c["fp"] += n_pred - tp
        c["fn"] += n_gold - tp
    return counts


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Optional[float]]:
    if tp + fp + fn == 0:  # classe absente des deux côtés : non définie
        return {"precision": None, "recall": None, "f1": None}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate(predictions: EventsInput, gold: EventsInput, mode: str = "relaxed") -> Dict[str, Any]:
    """P/R/F1 micro, macro et par type pour un mode.

    Args:
        predictions: un document (liste d'événements) ou un corpus (liste de listes).
        gold: références, même forme que ``predictions``.
        mode: ``relaxed``, ``polarity``, ``strict`` ou ``extended``.

    Returns:
        ``{"mode", "fields", "micro", "overall" (alias de micro), "macro",
        "by_type", "counts"}``. ``by_type[t]`` contient precision, recall, f1
        (None si la classe est absente des deux côtés), tp, fp, fn, n_pred,
        n_gold et support (= n_gold).
    """
    if mode not in MODE_FIELDS:
        raise ValueError(f"Mode inconnu : {mode!r} (attendu : {', '.join(MODES)})")
    pred_docs, gold_docs = _as_documents(predictions, gold)

    counts: Dict[str, Dict[str, int]] = {t: {"tp": 0, "fp": 0, "fn": 0} for t in EVENT_TYPES}
    for preds, golds in zip(pred_docs, gold_docs):
        for ev_type, c in match_document(preds, golds, mode).items():
            total = counts.setdefault(ev_type, {"tp": 0, "fp": 0, "fn": 0})
            for k in ("tp", "fp", "fn"):
                total[k] += c[k]

    by_type: Dict[str, Dict[str, Any]] = {}
    for ev_type, c in counts.items():
        by_type[ev_type] = {**_prf(c["tp"], c["fp"], c["fn"]), **c,
                            "n_pred": c["tp"] + c["fp"], "n_gold": c["tp"] + c["fn"],
                            "support": c["tp"] + c["fn"]}

    tp = sum(c["tp"] for c in counts.values())
    fp = sum(c["fp"] for c in counts.values())
    fn = sum(c["fn"] for c in counts.values())
    micro = _prf(tp, fp, fn)
    if micro["f1"] is None:  # corpus vide et aucune prédiction
        micro = {"precision": None, "recall": None, "f1": None}

    present = [t for t, m in by_type.items() if m["f1"] is not None]
    macro: Dict[str, Any] = {
        m: (sum(by_type[t][m] for t in present) / len(present)) if present else None
        for m in ("precision", "recall", "f1")
    }
    macro["classes"] = present

    return {
        "mode": mode,
        "fields": {t: list(f) for t, f in MODE_FIELDS[mode].items()},
        "micro": micro,
        "overall": micro,
        "macro": macro,
        "by_type": by_type,
        "counts": {"tp": tp, "fp": fp, "fn": fn, "n_pred": tp + fp, "n_gold": tp + fn,
                   "n_documents": len(pred_docs)},
    }


def evaluate_all(predictions: EventsInput, gold: EventsInput,
                 modes: Sequence[str] = MODES) -> Dict[str, Dict[str, Any]]:
    """Évalue dans chacun des modes demandés."""
    return {mode: evaluate(predictions, gold, mode) for mode in modes}


# Attributs évalués hors des quatre modes (schéma 2.1)
EXTRA_FIELDS = ("regimen_basis",)


def attribute_agreement(predictions: EventsInput, gold: EventsInput,
                        fields: Sequence[str] = EXTRA_FIELDS) -> Dict[str, Dict[str, Any]]:
    """Accord attribut par attribut sur les paires appariées en mode relaxed.

    Dans chaque document, les événements de même clé relaxed (type +
    médicament) sont appariés dans leur ordre d'apparition. Seuls les types de
    référence qui portent l'attribut sont comptés. Renvoie, par champ :
    ``n_pairs``, ``n_correct``, ``accuracy`` (None si aucune paire) et
    ``confusion`` (``"référence -> prédiction"`` : effectif).
    """
    pred_docs, gold_docs = _as_documents(predictions, gold)
    out: Dict[str, Dict[str, Any]] = {f: {"n_pairs": 0, "n_correct": 0, "confusion": Counter()}
                                      for f in fields}
    for preds, golds in zip(pred_docs, gold_docs):
        by_key: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
        for p in preds:
            by_key[event_key(p, "relaxed")].append(p)
        for g in golds:
            bucket = by_key.get(event_key(g, "relaxed"))
            if not bucket:
                continue
            p = bucket.pop(0)
            for f in fields:
                if f not in g:
                    continue
                gv, pv = normalize_value(g.get(f)), normalize_value(p.get(f))
                out[f]["n_pairs"] += 1
                out[f]["n_correct"] += int(gv == pv)
                out[f]["confusion"][f"{gv} -> {pv}"] += 1
    for f, r in out.items():
        r["accuracy"] = r["n_correct"] / r["n_pairs"] if r["n_pairs"] else None
        r["confusion"] = dict(sorted(r["confusion"].items()))
    return out
