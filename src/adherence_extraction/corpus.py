"""Chargement et validation des corpus annotés (schéma 2.1).

Un corpus externe (challenge set figé, futur jeu indépendant...) doit passer
``validate_corpus`` avant toute évaluation : structure, champs autorisés,
valeurs catégorielles, positions, ancrage des attributs dans le texte et
conventions du schéma 2.1 (docs/annotation_guidelines.md).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

SCHEMA_VERSION = "2.1"
SUPPORTED_SCHEMA_VERSIONS = ("2.1",)

EVENT_TYPES = ("Prescription", "Prise", "Interruption")
TYPE_FIELDS: Dict[str, tuple] = {
    "Prescription": ("dose", "quantity", "frequency", "duration"),
    "Prise": ("dose", "quantity", "frequency", "date", "since", "adherence", "regimen_basis"),
    "Interruption": ("date", "reason", "initiative"),
}
COMMON_FIELDS = ("type", "medication", "negated", "evidence", "medication_span")
CATEGORICAL_VALUES: Dict[str, set] = {
    "adherence": {"bonne", "partielle", "nulle"},
    "initiative": {"patient", "médecin"},
    "regimen_basis": {"prescribed", "reported_actual"},
}


class CorpusError(ValueError):
    """Corpus illisible, invalide ou d'un schéma non pris en charge."""


def _check_span(span: Any, where: str, lo: int, hi: int, errors: List[str]) -> bool:
    if not isinstance(span, dict) or not all(isinstance(span.get(k), int) for k in ("start", "end")):
        errors.append(f"{where} : positions start/end entières attendues")
        return False
    if not lo <= span["start"] < span["end"] <= hi:
        errors.append(f"{where} : positions [{span['start']}, {span['end']}) hors de [{lo}, {hi}]")
        return False
    return True


def _validate_annotation(ann: Any, text: str, where: str, errors: List[str]) -> None:
    if not isinstance(ann, dict):
        errors.append(f"{where} : objet attendu")
        return
    ev_type = ann.get("type")
    if ev_type not in EVENT_TYPES:
        errors.append(f"{where} : type inconnu {ev_type!r}")
        return
    expected = set(COMMON_FIELDS) | set(TYPE_FIELDS[ev_type])
    missing, extra = expected - set(ann), set(ann) - expected
    if missing:
        errors.append(f"{where} : champs manquants {sorted(missing)}")
    if extra:
        errors.append(f"{where} : champs non autorisés pour {ev_type} {sorted(extra)}")
    med = ann.get("medication")
    if not isinstance(med, str) or not med.strip():
        errors.append(f"{where} : medication doit être une chaîne non vide")
    if not isinstance(ann.get("negated"), bool):
        errors.append(f"{where} : negated doit être un booléen (true/false) dans les références")

    evidence = ann.get("evidence")
    ev_text = None
    if _check_span(evidence, f"{where}.evidence", 0, len(text), errors):
        ev_text = text[evidence["start"]:evidence["end"]]
        if evidence.get("text") != ev_text:
            errors.append(f"{where}.evidence : le texte ne correspond pas aux positions")
    span = ann.get("medication_span")
    if ev_text is not None and _check_span(span, f"{where}.medication_span",
                                           evidence["start"], evidence["end"], errors):
        if isinstance(med, str) and text[span["start"]:span["end"]].lower() != med.lower():
            errors.append(f"{where}.medication_span : ne désigne pas {med!r}")

    for field in TYPE_FIELDS[ev_type]:
        value = ann.get(field)
        if value is None:
            continue
        if field in CATEGORICAL_VALUES:
            if value not in CATEGORICAL_VALUES[field]:
                errors.append(f"{where} : {field}={value!r} hors des valeurs autorisées "
                              f"{sorted(CATEGORICAL_VALUES[field])} ou null")
        elif not isinstance(value, str) or not value.strip():
            errors.append(f"{where} : {field} doit être une chaîne non vide ou null")
        elif ev_text is not None and value.lower() not in ev_text.lower():
            errors.append(f"{where} : {field}={value!r} absent de la phrase d'évidence")

    # Conventions du schéma 2.1
    if ev_type == "Interruption" and ann.get("negated") is True:
        for field in ("reason", "initiative"):
            if ann.get(field) is not None:
                errors.append(f"{where} : interruption niée, {field} doit être null")
    if ev_type == "Prise" and ann.get("negated") is True and ann.get("adherence") in ("bonne", "partielle"):
        errors.append(f"{where} : prise niée incompatible avec adherence={ann.get('adherence')!r}")


def validate_corpus(data: Any, max_errors: int = 50) -> List[str]:
    """Liste des erreurs (vide si le corpus est valide)."""
    errors: List[str] = []
    if isinstance(data, list):
        return ["corpus au schéma v1 (simple liste de documents) : non pris en charge"]
    if not isinstance(data, dict):
        return ["objet JSON attendu à la racine"]
    version = str(data.get("schema_version", ""))
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        hint = (" (résultats et code 2.0 archivés dans results/schema_2.0/)" if version == "2.0" else "")
        return [f"schema_version={version!r} non pris en charge, attendu "
                f"{', '.join(SUPPORTED_SCHEMA_VERSIONS)}{hint}"]
    if "synthetic" in data and not isinstance(data["synthetic"], bool):
        errors.append("synthetic doit être un booléen")
    docs = data.get("documents")
    if not isinstance(docs, list):
        return errors + ["clé 'documents' (liste) absente"]
    if "n_documents" in data and data["n_documents"] != len(docs):
        errors.append(f"n_documents={data['n_documents']} mais {len(docs)} documents")
    seen = set()
    for i, doc in enumerate(docs):
        where = f"documents[{i}]"
        if not isinstance(doc, dict):
            errors.append(f"{where} : objet attendu")
            continue
        doc_id = doc.get("id")
        if not isinstance(doc_id, str) or not doc_id:
            errors.append(f"{where} : id manquant")
        elif doc_id in seen:
            errors.append(f"{where} : id dupliqué {doc_id!r}")
        seen.add(doc_id)
        text = doc.get("text")
        if not isinstance(text, str):
            errors.append(f"{where} : text doit être une chaîne")
            continue
        anns = doc.get("annotations")
        if not isinstance(anns, list):
            errors.append(f"{where} : annotations doit être une liste")
            continue
        for j, ann in enumerate(anns):
            _validate_annotation(ann, text, f"{where}.annotations[{j}] ({doc_id})", errors)
        if len(errors) >= max_errors:
            errors.append("… arrêt après trop d'erreurs")
            break
    return errors


def load_corpus(path: Union[str, Path], validate: bool = True) -> Dict[str, Any]:
    """Charge un corpus JSON ; lève ``CorpusError`` s'il est illisible ou invalide."""
    path = Path(path)
    if not path.exists():
        raise CorpusError(f"Corpus introuvable : {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CorpusError(f"{path} : JSON illisible ({exc})") from exc
    if validate:
        errors = validate_corpus(data)
        if errors:
            shown = "\n  - ".join(errors[:20])
            raise CorpusError(f"{path} : corpus invalide ({len(errors)} erreur(s))\n  - {shown}")
    return data


def corpus_summary(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Effectifs par type et négations, pour les rapports."""
    docs = data.get("documents", [])
    counts: Dict[str, int] = {}
    negated = 0
    for d in docs:
        for a in d.get("annotations", []):
            counts[a["type"]] = counts.get(a["type"], 0) + 1
            negated += bool(a.get("negated"))
    return {"n_documents": len(docs), "events_by_type": counts, "n_negated": negated}
