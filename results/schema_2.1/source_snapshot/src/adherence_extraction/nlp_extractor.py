"""Extracteur NLP classique (spaCy : segmentation, lemmes, morphologie, syntaxe, entités).

Approche :

1. Analyse du texte par un modèle spaCy français (``fr_core_news_md`` puis
   ``fr_core_news_sm``) : tokens, lemmes, traits morphologiques, dépendances
   et entités nommées. Les phrases sont découpées par la ponctuation
   (``split_sentences``) plutôt que par le parseur, qui coupe à tort après
   « Traitement habituel : » ou rattache « Pas » à la phrase précédente.
2. Mentions de médicaments : lexique et suffixes de ``rules_extractor``
   (``find_medications``), complétés par les entités spaCy MISC/ORG suivies
   d'une dose (noms commerciaux hors lexique).
3. Type d'événement : on cherche, dans la phrase, un **lemme déclencheur**
   (prescrire, prendre, arrêter, interrompre...) autour du médicament :
   déclencheur précédent le plus proche dans la proposition, sinon ancêtre
   syntaxique, sinon déclencheur suivant le plus proche. Le lemmatiseur
   couvre les formes conjuguées (« arrêtons », « prescrivons », « prenait »...).
4. Négation : tokens négatifs (trait ``Polarity=Neg``, « pas », « jamais »,
   « sans »...) dans la proposition du déclencheur.
5. Dose, quantité et fréquence : motifs simples dans le segment du médicament
   (du médicament au médicament suivant).
6. Propositions hypothétiques (lemmes « discuter », « envisager », futur ou
   conditionnel de « pouvoir »...) : déclencheur ignoré.

Sortie au schéma v2 (docs/annotation_guidelines.md). Périmètre volontairement
limité : les attributs temporels, le motif, l'observance et l'initiative ne
sont pas extraits (null), ce qui pénalise cet extracteur en mode ``extended``.

Si spaCy ou le modèle français est indisponible, un message clair est affiché
une seule fois et ``extract_with_nlp`` renvoie ``[]``.
"""

from __future__ import annotations

import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from adherence_extraction.rules_extractor import find_medications, split_sentences

SPACY_MODELS = ("fr_core_news_md", "fr_core_news_sm")

# ---------------------------------------------------------------------------
# Déclencheurs (comparés au lemme ET à la forme en minuscules). Quelques formes
# fléchies fréquentes sont listées en plus des lemmes, par sécurité : le
# lemmatiseur des petits modèles se trompe parfois en début de phrase.
# ---------------------------------------------------------------------------

CUES: Dict[str, set] = {
    "Prescription": {
        "prescrire", "prescription", "prescrit", "prescris", "introduire", "introduction",
        "instaurer", "instauration", "débuter", "débute", "initier", "démarrer", "ordonnance", "rx",
        "relais", "remplacer", "remplacé", "majorer", "majoration", "mise", "mis",
    },
    "Prise": {
        "prendre", "prise", "pris", "prend", "recevoir", "reçoit", "observance", "oubli",
        "oublis", "oublier", "habituel",
    },
    "Interruption": {
        "arrêt", "arrêter", "arrête", "arrêté", "interrompre", "interrompu", "interruption", "stop",
        "stopper", "stoppé", "suspendre", "suspendu", "suspension", "fenêtre", "sevrage",
    },
}
# « sous » ne vaut Prise que hors « mise sous » / « mis sous »
_SOUS_BLOCKERS = {"mise", "mis"}
# Faux amis : « arrêt de travail », « prise en charge »
_FALSE_FRIENDS = {("arrêt", "de", "travail"), ("prise", "en", "charge")}

_NEG_WORDS = {"pas", "jamais", "aucun", "aucune", "sans", "ni"}
# Verbes qui nient la prise qu'ils introduisent : « refuse de prendre », « a oublié sa prise »
_NEG_VERBS = {"refuser", "oublier"}
_NE_WORDS = {"ne", "n'", "n’"}
_CLAUSE_BREAKS = {",", ";", ":", "(", ")", "-"}

_UNIT = r"(?:mg|g|µg|mcg|ug|UI|ml|mL)(?![\wÀ-ÿ])"
_DOSE_RE = re.compile(rf"\d+(?:[.,]\d+)?\s?{_UNIT}")
_FREQ_RE = re.compile(
    r"\d+\s*x\s*/\s*j(?:our)?|\d+\s*fois\s+par\s+jour|(?:une|deux|trois|quatre)\s+fois\s+par\s+jour"
    r"|\d+\s*/\s*j\b|matin,\s*midi\s+et\s+soir|(?:le\s+)?matin\s+et\s+(?:le\s+)?soir"
    r"|(?:le\s+)?matin\s+à\s+jeun|à\s+jeun\s+le\s+matin|(?:le|chaque)\s+mat(?:in)?\b"
    r"|(?:le|chaque)\s+soir\b|au\s+coucher|le\s+midi|au\s+déjeuner|si\s+besoin|si\s+douleurs?"
    r"|en\s+cas\s+de\s+douleurs?|si\s+fièvre|si\s+T°\s*>\s*[\d,.]+\s*°?C?"
    r"|toutes\s+les\s+\d+\s*h\b|/\s*\d+\s*h\b",
    re.IGNORECASE,
)
_QUANTITY_RE = re.compile(
    r"(?<![\wÀ-ÿ,.])\d+(?:\s+à\s+\d+)?\s*(?:cp|gél|comprimés?|gélules?|sachets?|inj|injections?)"
    r"(?![\wÀ-ÿ])",
    re.IGNORECASE,
)
# Indices d'événement envisagé (comparés au lemme et à la forme)
# Événements envisagés ou seulement proposés (aucune réalisation)
_HYPO_WORDS = {"discuter", "envisager", "envisagé", "éventuel", "éventuellement", "rediscuter",
               "proposer", "proposé", "proposée"}
_PRESCRIBED_RE = re.compile(r"\ben\s+théorie\b|\bthéorique\b|\bmalgré\s+l['’]ordonnance\b",
                            re.IGNORECASE)
_IRREGULAR_RE = re.compile(r"\boublis?\b|irrégul", re.IGNORECASE)
_ACTUAL_CUES = {"prendre", "prend", "pris", "prise"}
TYPE_FIELDS = {
    "Prescription": ("dose", "quantity", "frequency", "duration"),
    "Prise": ("dose", "quantity", "frequency", "date", "since", "adherence", "regimen_basis"),
    "Interruption": ("date", "reason", "initiative"),
}
_ENT_DRUG_RE = re.compile(rf"^\s+\d+(?:[.,]\d+)?\s?{_UNIT}")

# ---------------------------------------------------------------------------
# Chargement paresseux du modèle (une seule tentative, un seul message)
# ---------------------------------------------------------------------------

_NLP: Any = None
_LOAD_ATTEMPTED = False


def _warn(msg: str) -> None:
    print(f"[nlp_extractor] {msg}", file=sys.stderr)


def load_spacy_model() -> Tuple[Optional[Any], str]:
    """Charge le premier modèle français disponible.

    Returns:
        ``(nlp, "")`` si le chargement réussit, sinon ``(None, message)``.
    """
    try:
        import spacy
    except ModuleNotFoundError:
        return None, "spaCy n'est pas installé. Installez-le : pip install spacy"
    except Exception as exc:  # paquet présent mais inutilisable (DLL bloquée, version...)
        hint = ("une DLL native a été bloquée (antivirus / contrôle des applications Windows ?)"
                if "DLL" in str(exc) else "installation incomplète ou incompatible")
        return None, f"spaCy est installé mais ne peut pas être chargé : {hint}. Détail : {exc}"
    for name in SPACY_MODELS:
        try:
            return spacy.load(name), ""
        except Exception:  # OSError [E050] modèle absent, incompatibilité de version...
            continue
    return None, ("Aucun modèle spaCy français trouvé (" + ", ".join(SPACY_MODELS) + "). "
                  "Installez-en un : python -m spacy download fr_core_news_sm")


def get_nlp() -> Optional[Any]:
    """Modèle spaCy partagé ; ``None`` (avec un message unique) si indisponible."""
    global _NLP, _LOAD_ATTEMPTED
    if not _LOAD_ATTEMPTED:
        _LOAD_ATTEMPTED = True
        _NLP, msg = load_spacy_model()
        if _NLP is None:
            _warn(msg + " Extraction NLP désactivée.")
    return _NLP


def check_spacy() -> Tuple[bool, str]:
    """Vérifie la disponibilité de spaCy + modèle français (sans message console)."""
    global _NLP, _LOAD_ATTEMPTED
    if _NLP is not None:
        return True, ""
    nlp, msg = load_spacy_model()
    if nlp is not None:
        _NLP, _LOAD_ATTEMPTED = nlp, True
        return True, ""
    return False, msg


# ---------------------------------------------------------------------------
# Analyse
# ---------------------------------------------------------------------------

def _forms(tok: Any) -> set:
    return {tok.lower_, tok.lemma_.lower()}


def _cue_type(tok: Any, doc: Any) -> Optional[str]:
    """Type d'événement évoqué par le token, ou ``None``."""
    forms = _forms(tok)
    nxt = [doc[j].lower_ for j in range(tok.i + 1, min(tok.i + 3, len(doc)))]
    for a, b, c in _FALSE_FRIENDS:
        if a in forms and nxt[:2] == [b, c]:
            return None
    if "sous" in forms:
        prev = doc[tok.i - 1].lower_ if tok.i > 0 else ""
        return None if prev in _SOUS_BLOCKERS else "Prise"
    for ev_type, words in CUES.items():
        if forms & words:
            # « mise »/« mis » ne déclenchent une prescription que suivis de « sous »
            if forms & {"mise", "mis"} and not (nxt and nxt[0] == "sous"):
                continue
            return ev_type
    return None


def _clause_start(doc: Any, sent: Any, i: int) -> int:
    """Indice du premier token de la proposition contenant le token ``i``."""
    j = i
    while j > sent.start and doc[j - 1].text not in _CLAUSE_BREAKS:
        j -= 1
    return j


def _clause_end(doc: Any, sent: Any, i: int) -> int:
    j = i
    while j < sent.end - 1 and doc[j + 1].text not in _CLAUSE_BREAKS:
        j += 1
    return j + 1


def _is_hypothetical(doc: Any, sent: Any, cue_i: int) -> bool:
    """La proposition du déclencheur décrit-elle un événement seulement envisagé ?"""
    for tok in doc[_clause_start(doc, sent, cue_i):_clause_end(doc, sent, cue_i)]:
        forms = _forms(tok)
        if forms & _HYPO_WORDS:
            return True
        if "pouvoir" in forms and ({"Fut"} & set(tok.morph.get("Tense"))
                                   or "Cnd" in tok.morph.get("Mood")):
            return True
        if tok.lower_ in {"pourra", "pourrait", "pourront"}:
            return True
    return False


def _is_negated(doc: Any, sent: Any, cue_i: int) -> bool:
    start = _clause_start(doc, sent, cue_i)
    end = min(cue_i + 3, sent.end)  # « ne prend pas » : forclusif juste après
    has_ne = False
    for tok in doc[start:end]:
        low = tok.lower_
        if low in _NE_WORDS:
            has_ne = True
        if low in _NEG_WORDS or (low == "plus" and has_ne):
            return True
        if "Neg" in tok.morph.get("Polarity") and low not in _NE_WORDS:
            return True
    # « refuse de prendre », « a oublié sa prise » (verbe négatif juste avant le déclencheur)
    for tok in doc[max(start, cue_i - 4):cue_i]:
        if _forms(tok) & _NEG_VERBS:
            return True
    # « X non prescrit »
    return cue_i > sent.start and doc[cue_i - 1].lower_ == "non"


def _regimen_basis(doc: Any, cue_i: int, context: str, negated: bool, has_regimen: bool) -> Optional[str]:
    """Posologie prescrite (« en théorie ») ou prise réellement rapportée ; sinon None."""
    if not has_regimen:
        return None
    if _PRESCRIBED_RE.search(context):
        return "prescribed"
    if negated or _IRREGULAR_RE.search(context):
        return None
    return "reported_actual" if _forms(doc[cue_i]) & _ACTUAL_CUES else None


def _choose_cue(doc: Any, sent: Any, med_tok: Any, cues: List[Tuple[int, str]],
                used: set) -> Optional[Tuple[int, str]]:
    """Déclencheur associé au médicament : précédent, ancêtre syntaxique, suivant."""
    clause = _clause_start(doc, sent, med_tok.i)
    before = [c for c in cues if clause <= c[0] < med_tok.i]
    if before:
        return before[-1]
    before_sent = [c for c in cues if c[0] < med_tok.i and c[0] not in used]
    by_index = dict(cues)
    for anc in med_tok.ancestors:
        if anc.i in by_index and sent.start <= anc.i < sent.end:
            return anc.i, by_index[anc.i]
    after = [c for c in cues if c[0] > med_tok.i]
    if after:
        return after[0]
    return before_sent[-1] if before_sent else None


def _find_med_spans(doc: Any, sent: Any) -> List[Tuple[int, int, str]]:
    """Mentions (début, fin, texte) en offsets absolus : lexique + entités spaCy."""
    base = sent.start_char
    spans = [(base + m.start, base + m.end, m.text) for m in find_medications(sent.text)]
    for ent in doc.ents:
        if ent.start_char < sent.start_char or ent.end_char > sent.end_char:
            continue
        if ent.label_ not in {"MISC", "ORG"}:
            continue
        if any(ent.start_char < e and ent.end_char > s for s, e, _ in spans):
            continue
        if _ENT_DRUG_RE.match(doc.text[ent.end_char:ent.end_char + 15]):
            spans.append((ent.start_char, ent.end_char, ent.text))
    return sorted(spans)


def _extract_sentence(doc: Any, sent: Any) -> List[Dict]:
    cues = [(tok.i, t) for tok in sent
            if (t := _cue_type(tok, doc)) and not _is_hypothetical(doc, sent, tok.i)]
    meds = _find_med_spans(doc, sent)
    if not cues or not meds:
        return []

    events: List[Dict] = []
    used: set = set()
    clause_cues: Dict[int, Tuple[int, str]] = {}
    for k, (start, end, med_text) in enumerate(meds):
        span = doc.char_span(start, end, alignment_mode="expand")
        if span is None:
            continue
        chosen = _choose_cue(doc, sent, span.root, cues, used)
        clause = _clause_start(doc, sent, span.root.i)
        if chosen is None:
            # Énumération (« Traitement habituel : X ... et Y ... ») : un
            # médicament sans déclencheur propre partage celui du médicament
            # précédent de la même proposition.
            chosen = clause_cues.get(clause)
        if chosen is None:
            continue
        clause_cues[clause] = chosen
        cue_i, ev_type = chosen
        used.add(cue_i)

        # Segment des attributs : du médicament au médicament suivant (ou fin de phrase)
        seg_end = meds[k + 1][0] if k + 1 < len(meds) else sent.end_char
        segment = doc.text[start:seg_end]
        # La quantité précède souvent le médicament (« A pris 2 cp de X ») :
        # on la cherche aussi entre le déclencheur et le médicament.
        cue_char = doc[cue_i].idx
        prev_med_end = meds[k - 1][1] if k > 0 else sent.start_char
        qty_zone = doc.text[max(cue_char, prev_med_end):seg_end] if cue_char < start else segment
        event: Dict[str, Any] = {"type": ev_type, "medication": med_text}
        event.update({f: None for f in TYPE_FIELDS[ev_type]})
        if ev_type in ("Prescription", "Prise"):
            for field, rx, zone in (("dose", _DOSE_RE, segment), ("frequency", _FREQ_RE, segment),
                                    ("quantity", _QUANTITY_RE, qty_zone)):
                m = rx.search(zone)
                event[field] = m.group() if m else None
        event["negated"] = _is_negated(doc, sent, cue_i)
        if ev_type == "Prise":
            event["regimen_basis"] = _regimen_basis(
                doc, cue_i, doc.text[sent.start_char:seg_end], event["negated"],
                any(event[f] for f in ("dose", "frequency", "quantity")))
        event["evidence"] = {"start": sent.start_char, "end": sent.end_char, "text": sent.text}
        event["medication_span"] = {"start": start, "end": end}
        events.append(event)
    return events


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------

def extract_with_nlp(text: str) -> List[Dict]:
    """Extraction des événements d'observance avec spaCy.

    Renvoie ``[]`` (avec un message unique sur stderr) si spaCy ou le modèle
    français n'est pas disponible.
    """
    if not text or not text.strip():
        return []
    nlp = get_nlp()
    if nlp is None:
        return []
    doc = nlp(text)
    events: List[Dict] = []
    seen: set = set()
    for sp in split_sentences(text):
        sent = doc.char_span(sp.start, sp.end, alignment_mode="expand")
        if sent is None:
            continue
        for ev in _extract_sentence(doc, sent):
            key = (ev["type"], ev["medication"].lower(), ev["evidence"]["start"])
            if key not in seen:
                seen.add(key)
                events.append(ev)
    return events
