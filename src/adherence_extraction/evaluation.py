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
part, sans effet sur P/R/F1, par ``attribute_agreement`` (accord sur les paires
appariées en mode relaxed par ``match_attribute_pairs``, appariement
déterministe et indépendant de l'ordre, cf. ``EVALUATOR_VERSION``) et ``regimen_basis_analysis`` (distribution de
référence, matrice de confusion, P/R/F1 par classe, macro-F1, accuracy,
baseline constante ``null`` sur la même population, population commune).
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

# Version de l'évaluateur (consignée dans les rapports) :
#   1.0.0  appariement des attributs dans l'ordre des listes (bucket.pop(0)) :
#          résultats dépendant de l'ordre des prédictions (archives antérieures
#          au 2026-12-15, cf. results/*/README.md) ;
#   1.1.0  appariement déterministe, indépendant de l'ordre, fondé sur les
#          positions textuelles ; ambiguïtés irréductibles décidées au niveau
#          du groupe (composantes de paires de même coût), exclues et comptées.
# Les quatre modes (P/R/F1) ne dépendent pas de l'appariement des attributs :
# ils sont identiques dans les deux versions.
EVALUATOR_VERSION = "1.1.0"

_INF = float("inf")


def _positions(event: Dict[str, Any], key: str) -> Optional[Tuple[int, int]]:
    span = event.get(key)
    if isinstance(span, dict) and isinstance(span.get("start"), int) and isinstance(span.get("end"), int):
        return span["start"], span["end"]
    return None


def _evidence_text(event: Dict[str, Any]) -> Optional[str]:
    ev = event.get("evidence")
    text = ev.get("text") if isinstance(ev, dict) else ev if isinstance(ev, str) else None
    return normalize_value(text) if text else None


def _pair_cost(g: Dict[str, Any], p: Dict[str, Any], exclude: Sequence[str]) -> tuple:
    """Coût d'appariement (plus petit = meilleur), sans jamais lire les champs ``exclude``.

    1. ``evidence`` : positions qui se recouvrent, ou à défaut textes normalisés
       égaux -> (0, 0) ; information absente d'un côté -> (1, 0) ; positions
       disjointes -> (2, écart en caractères) ; textes différents -> (2, 0).
    2. ``medication_span`` : (0, |Δdébut| + |Δfin|) si présent des deux côtés,
       sinon (1, 0).
    3. nombre de désaccords sur les attributs du mode extended du type
       (dont ``negated``), hors ``exclude``.
    """
    gi, pi = _positions(g, "evidence"), _positions(p, "evidence")
    if gi and pi:
        gap = max(gi[0], pi[0]) - min(gi[1], pi[1])
        ev = (0, 0) if gap < 0 else (2, gap + 1)
    else:
        gt, pt = _evidence_text(g), _evidence_text(p)
        ev = (1, 0) if gt is None or pt is None else ((0, 0) if gt == pt else (2, 0))
    gs, ps = _positions(g, "medication_span"), _positions(p, "medication_span")
    sp = (0, abs(gs[0] - ps[0]) + abs(gs[1] - ps[1])) if gs and ps else (1, 0)
    fields = [f for f in MODE_FIELDS["extended"].get(g.get("type"), ("negated",)) if f not in exclude]
    attr = sum(normalize_value(g.get(f)) != normalize_value(p.get(f)) for f in fields)
    return ev, sp, attr


def _canonical_key(event: Dict[str, Any], exclude: Sequence[str]) -> tuple:
    """Clé de départage indépendante de l'ordre des listes et des champs ``exclude``."""
    content = {k: normalize_value(v) for k, v in event.items()
               if k not in exclude and k not in ("evidence", "medication_span")}
    return (_positions(event, "evidence") or (-1, -1), _positions(event, "medication_span") or (-1, -1),
            _evidence_text(event) or "", repr(sorted(content.items(), key=lambda kv: kv[0])))


def _match_group(golds: List[Tuple[int, Dict[str, Any]]], preds: List[Dict[str, Any]],
                 fields: Sequence[str]) -> List[Tuple[int, Dict[str, Any], Dict[str, Any], frozenset]]:
    """Appariement glouton déterministe d'un groupe (même type + médicament).

    Les paires candidates sont traitées par niveau de coût croissant. À
    chaque niveau, on retient, dans l'ordre (clé canonique de la référence,
    clé canonique de la prédiction), les paires de ce coût dont ni la
    référence ni la prédiction ne sont déjà prises (même résultat que le tri
    global par (coût, clés)).

    Ambiguïté, décidée au niveau du groupe et non paire par paire : à chaque
    niveau, les paires disponibles de ce coût forment un graphe biparti dont
    on prend les composantes connexes. À l'intérieur d'une composante, le
    choix entre paires de même coût est arbitraire. Une composante n'est
    **décisive** pour un champ que si toutes ses références portent la même
    valeur, toutes ses prédictions la même valeur, et qu'aucun de ses
    événements n'est « contaminé » : le résultat (référence -> prédiction) est
    alors le même quel que soit le choix (doublons exacts, par exemple).
    Sinon, toutes les paires retenues dans la composante sont ambiguës pour
    ce champ, et ses événements restés libres sont contaminés : une paire
    formée plus tard avec eux est elle aussi ambiguë, de sorte qu'une
    décision arbitraire antérieure ne rend jamais une paire ultérieure
    artificiellement certaine. Règle conservatrice : une composante non
    uniforme est exclue même si, par exception, toutes ses affectations
    donnaient le même résultat.
    """
    cost = {(a, b): _pair_cost(g, p, fields) for a, (_, g) in enumerate(golds) for b, p in enumerate(preds)}
    gkey = [_canonical_key(g, fields) for _, g in golds]
    pkey = [_canonical_key(p, fields) for p in preds]
    gval = [{f: normalize_value(g.get(f)) for f in fields} for _, g in golds]
    pval = [{f: normalize_value(p.get(f)) for f in fields} for p in preds]
    tainted_g = {f: set() for f in fields}
    tainted_p = {f: set() for f in fields}
    used_g, used_p, out = set(), set(), []
    for c in sorted(set(cost.values())):
        edges = [ab for ab, v in cost.items() if v == c and ab[0] not in used_g and ab[1] not in used_p]
        if not edges:
            continue
        # composantes connexes du graphe biparti des paires disponibles de coût c
        parent: Dict[tuple, tuple] = {}

        def find(x: tuple) -> tuple:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in edges:
            parent[find(("g", a))] = find(("p", b))
        members: Dict[tuple, Tuple[set, set]] = defaultdict(lambda: (set(), set()))
        for a, b in edges:
            root = find(("g", a))
            members[root][0].add(a)
            members[root][1].add(b)
        chosen = []
        for a, b in sorted(edges, key=lambda ab: (gkey[ab[0]], pkey[ab[1]])):
            if a in used_g or b in used_p:
                continue
            used_g.add(a)
            used_p.add(b)
            chosen.append((a, b))
        undecided: Dict[str, set] = {f: set() for f in fields}
        for root, (ga, pb) in members.items():
            for f in fields:
                if (len({gval[a][f] for a in ga}) > 1 or len({pval[b][f] for b in pb}) > 1
                        or ga & tainted_g[f] or pb & tainted_p[f]):
                    undecided[f].add(root)
                    tainted_g[f] |= ga - used_g
                    tainted_p[f] |= pb - used_p
        for a, b in chosen:
            root = find(("g", a))
            amb = frozenset(f for f in fields if root in undecided[f])
            out.append((golds[a][0], golds[a][1], preds[b], amb))
    return out


def match_attribute_pairs(predictions: EventsInput, gold: EventsInput,
                          fields: Sequence[str] = EXTRA_FIELDS) -> List[Dict[str, Any]]:
    """Paires référence / prédiction du mode relaxed pour comparer des attributs.

    Dans chaque document, les événements de même clé relaxed (type +
    médicament normalisé) sont appariés un à un par ``_match_group`` : le
    résultat ne dépend ni de l'ordre des prédictions ni de celui des
    références, et les valeurs des champs ``fields`` ne servent jamais à
    choisir. Le nombre de paires par clé est min(n_ref, n_pred), comme dans
    ``match_document``. Chaque paire : ``doc``, ``gold_index``, ``gold``,
    ``pred``, ``ambiguous`` (champs pour lesquels le choix est arbitraire).
    """
    pred_docs, gold_docs = _as_documents(predictions, gold)
    out: List[Dict[str, Any]] = []
    for d, (preds, golds) in enumerate(zip(pred_docs, gold_docs)):
        p_groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
        g_groups: Dict[tuple, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
        for p in preds:
            p_groups[event_key(p, "relaxed")].append(p)
        for j, g in enumerate(golds):
            g_groups[event_key(g, "relaxed")].append((j, g))
        for key, g_list in g_groups.items():
            for j, g, p, amb in _match_group(g_list, p_groups.get(key, []), fields):
                out.append({"doc": d, "gold_index": j, "gold": g, "pred": p, "ambiguous": amb})
    out.sort(key=lambda r: (r["doc"], r["gold_index"]))
    return out


def relaxed_pairs(predictions: EventsInput, gold: EventsInput,
                  fields: Sequence[str] = EXTRA_FIELDS) -> List[Tuple[int, int, Dict[str, Any], Dict[str, Any]]]:
    """(document, indice de référence, référence, prédiction) de ``match_attribute_pairs``."""
    return [(r["doc"], r["gold_index"], r["gold"], r["pred"])
            for r in match_attribute_pairs(predictions, gold, fields)]


def attribute_agreement(predictions: EventsInput, gold: EventsInput,
                        fields: Sequence[str] = EXTRA_FIELDS) -> Dict[str, Dict[str, Any]]:
    """Accord attribut par attribut sur les paires appariées en mode relaxed.

    Seuls les types de référence qui portent l'attribut sont comptés. Les
    paires ambiguës pour un champ en sont exclues et comptées à part. Renvoie,
    par champ : ``n_pairs`` (paires évaluées), ``n_ambiguous``, ``n_correct``,
    ``accuracy`` (None si aucune paire) et ``confusion``
    (``"référence -> prédiction"`` : effectif).
    """
    out: Dict[str, Dict[str, Any]] = {f: {"n_pairs": 0, "n_ambiguous": 0, "n_correct": 0,
                                          "confusion": Counter()} for f in fields}
    for r in match_attribute_pairs(predictions, gold, fields):
        g, p = r["gold"], r["pred"]
        for f in fields:
            if f not in g:
                continue
            if f in r["ambiguous"]:
                out[f]["n_ambiguous"] += 1
                continue
            gv, pv = normalize_value(g.get(f)), normalize_value(p.get(f))
            out[f]["n_pairs"] += 1
            out[f]["n_correct"] += int(gv == pv)
            out[f]["confusion"][f"{gv} -> {pv}"] += 1
    for f, r in out.items():
        r["accuracy"] = r["n_correct"] / r["n_pairs"] if r["n_pairs"] else None
        r["confusion"] = dict(sorted(r["confusion"].items()))
    return out


# ---------------------------------------------------------------------------
# Analyse indépendante d'un attribut catégoriel (regimen_basis)
# ---------------------------------------------------------------------------

REGIMEN_BASIS_LABELS = ("null", "prescribed", "reported_actual")


def _label(value: Any) -> str:
    v = normalize_value(value)
    return "null" if v is None else str(v)


def classification_report(pairs: Sequence[Tuple[str, str]],
                          labels: Sequence[str] = REGIMEN_BASIS_LABELS) -> Dict[str, Any]:
    """Accuracy, P/R/F1 par classe, macro-F1 et matrice de confusion.

    ``pairs`` : couples (référence, prédiction) déjà convertis en étiquettes
    (None -> "null", qui est une classe à part entière). Une étiquette
    inattendue est ajoutée aux classes. Macro-F1 : moyenne non pondérée des
    classes définies (tp + fp + fn > 0), même convention que ``evaluate``.
    """
    labels = list(labels)
    for g, p in pairs:
        for v in (g, p):
            if v not in labels:
                labels.append(v)
    confusion = {g: {p: 0 for p in labels} for g in labels}
    for g, p in pairs:
        confusion[g][p] += 1
    per_class: Dict[str, Dict[str, Any]] = {}
    for c in labels:
        tp = confusion[c][c]
        fn = sum(confusion[c].values()) - tp
        fp = sum(confusion[g][c] for g in labels) - tp
        per_class[c] = {"support": tp + fn, "predicted": tp + fp, "tp": tp, "fp": fp, "fn": fn,
                        **_prf(tp, fp, fn)}
    defined = [r["f1"] for r in per_class.values() if r["f1"] is not None]
    n = len(pairs)
    return {
        "n": n,
        "accuracy": sum(confusion[c][c] for c in labels) / n if n else None,
        "macro_f1": sum(defined) / len(defined) if defined else None,
        "per_class": per_class,
        "confusion": confusion,
    }


def regimen_basis_analysis(predictions_by_extractor: Dict[str, Sequence[Events]],
                           gold_docs: Sequence[Events], field: str = "regimen_basis",
                           labels: Sequence[str] = REGIMEN_BASIS_LABELS) -> Dict[str, Any]:
    """Analyse indépendante d'un attribut catégoriel hors des quatre modes.

    Population de référence : tous les événements de référence qui portent le
    champ (Prise pour ``regimen_basis``). Pour chaque extracteur, l'attribut
    n'est comparable que sur les références appariées en mode relaxed
    (``match_attribute_pairs``, indépendant de l'ordre) ; les références non
    appariées et les paires ambiguës (``n_ambiguous``) sont comptées à part et
    exclues de la population évaluée (``n_evaluated``). Chaque extracteur est
    comparé à une baseline constante prédisant ``null`` sur la MÊME population.
    Comme les populations appariées diffèrent d'un extracteur à l'autre, la
    section ``common`` recalcule tout sur l'intersection des références
    appariées par tous les extracteurs.
    """
    gold_docs = [list(d) for d in gold_docs]
    ref_ids = [(d, j) for d, doc in enumerate(gold_docs) for j, g in enumerate(doc) if field in g]
    gold_label = {(d, j): _label(gold_docs[d][j].get(field)) for d, j in ref_ids}
    field_types = {gold_docs[d][j].get("type") for d, j in ref_ids}

    def distribution(ids: Sequence[Tuple[int, int]]) -> Dict[str, int]:
        c = Counter(gold_label[i] for i in ids)
        return {lab: c.get(lab, 0) for lab in list(labels) + sorted(set(c) - set(labels))}

    def with_baseline(ids: Sequence[Tuple[int, int]], pred_label: Dict[Tuple[int, int], str]) -> Dict[str, Any]:
        rep = classification_report([(gold_label[i], pred_label[i]) for i in ids], labels)
        base = classification_report([(gold_label[i], "null") for i in ids], labels)
        return {
            "report": rep,
            "baseline_null": {k: base[k] for k in ("n", "accuracy", "macro_f1", "per_class")},
            "delta_vs_baseline": {
                k: (rep[k] - base[k]) if rep[k] is not None and base[k] is not None else None
                for k in ("accuracy", "macro_f1")
            },
        }

    out: Dict[str, Any] = {
        "field": field,
        "population": "événements de référence portant le champ, appariés en mode relaxed",
        "n_reference_events": len(ref_ids),
        "reference_distribution": distribution(ref_ids),
        "baseline_null_all_references": {
            k: v for k, v in classification_report([(gold_label[i], "null") for i in ref_ids],
                                                   labels).items() if k != "confusion"
        },
        "extractors": {},
    }
    matched_by_ext: Dict[str, Dict[Tuple[int, int], str]] = {}
    for name, preds in predictions_by_extractor.items():
        pred_label: Dict[Tuple[int, int], str] = {}
        ambiguous: List[Tuple[int, int]] = []
        n_pred_field = 0
        for r in match_attribute_pairs(list(preds), gold_docs, (field,)):
            if field in r["gold"]:
                ref = (r["doc"], r["gold_index"])
                if field in r["ambiguous"]:
                    ambiguous.append(ref)
                else:
                    pred_label[ref] = _label(r["pred"].get(field))
        for doc in preds:
            n_pred_field += sum(1 for p in doc if p.get("type") in field_types)
        evaluated = [i for i in ref_ids if i in pred_label]
        n_matched = len(evaluated) + len(ambiguous)
        matched_by_ext[name] = pred_label
        out["extractors"][name] = {
            "n_matched": n_matched,
            "n_ambiguous": len(ambiguous),
            "n_evaluated": len(evaluated),
            "n_unmatched_reference": len(ref_ids) - n_matched,
            "n_predicted_events_with_field": n_pred_field,
            "n_unmatched_predicted": n_pred_field - n_matched,
            "matched_reference_distribution": distribution(evaluated),
            **with_baseline(evaluated, pred_label),
        }
    common = [i for i in ref_ids if all(i in m for m in matched_by_ext.values())]
    out["common"] = {
        "description": "références appariées sans ambiguïté par TOUS les extracteurs (même population)",
        "n": len(common),
        "reference_distribution": distribution(common),
        "extractors": {name: with_baseline(common, m) for name, m in matched_by_ext.items()},
    }
    return out
