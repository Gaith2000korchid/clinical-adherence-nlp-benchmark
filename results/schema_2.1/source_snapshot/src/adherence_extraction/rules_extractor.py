"""Extracteur basé sur règles et expressions régulières.

Pipeline (pur Python + ``re``, aucun appel externe) :

1. Segmentation en phrases.
2. Détection des médicaments : lexique (DCI et noms commerciaux courants),
   suffixes pharmacologiques (-pril, -statine, -prazole...) puis repli sur
   « mot + dose » (ex. « xyzine 10 mg »).
3. Détection des déclencheurs d'événements (Prescription / Prise / Interruption).
4. Rattachement de chaque médicament au déclencheur qui le précède dans la
   phrase (ou au plus proche avant, ex. « Kardégic : arrêt hier »).
5. Extraction des attributs dans le segment propre à chaque médicament (du
   déclencheur, ou du médicament, jusqu'au médicament suivant) : dose,
   quantité, fréquence, durée, date, motif... et détection de la négation.
6. Les propositions hypothétiques (« à discuter », « pourra être envisagé »)
   sont ignorées.

Schéma de sortie v2 (docs/annotation_guidelines.md) : ``type``,
``medication``, attributs du type (null si absents), ``negated``,
``evidence`` et ``medication_span``. L'observance et l'initiative ne sont
renseignées que sur indice explicite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Lexique et patterns
# ---------------------------------------------------------------------------

_W = r"[\wÀ-ÿœŒ]"  # caractère de mot, accents inclus

# DCI et noms commerciaux fréquents (non exhaustif). Les entrées multi-mots
# sont prioritaires grâce au tri par longueur décroissante.
MEDICATION_LEXICON: List[str] = [
    # antalgiques / AINS
    "paracétamol", "Doliprane", "Dafalgan", "Efferalgan", "tramadol", "codéine",
    "morphine", "oxycodone", "néfopam", "ibuprofène", "kétoprofène", "naproxène",
    "diclofénac", "aspirine", "acide acétylsalicylique", "Kardégic",
    # anti-infectieux
    "amoxicilline", "Augmentin", "acide clavulanique", "azithromycine",
    "clarithromycine", "ciprofloxacine", "lévofloxacine", "ofloxacine",
    "doxycycline", "métronidazole", "cotrimoxazole", "ceftriaxone", "céfixime",
    "fluconazole", "valaciclovir",
    # cardio-vasculaire
    "ramipril", "périndopril", "énalapril", "lisinopril", "losartan", "valsartan",
    "irbésartan", "candésartan", "amlodipine", "nicardipine", "bisoprolol",
    "aténolol", "nébivolol", "propranolol", "furosémide", "Lasilix",
    "hydrochlorothiazide", "indapamide", "spironolactone", "atorvastatine",
    "rosuvastatine", "simvastatine", "pravastatine", "Tahor", "Crestor",
    "ézétimibe", "apixaban", "rivaroxaban", "dabigatran", "Eliquis", "Xarelto",
    "warfarine", "fluindione", "Préviscan", "clopidogrel", "Plavix", "ticagrélor",
    "enoxaparine", "Lovenox", "héparine", "amiodarone", "digoxine",
    # endocrino / métabolique
    "metformine", "Glucophage", "gliclazide", "sitagliptine", "dapagliflozine",
    "empagliflozine", "insuline glargine", "insuline asparte", "insuline lispro",
    "insuline", "Lantus", "lévothyroxine", "Levothyrox", "allopurinol",
    "colchicine", "prednisolone", "prednisone", "Solupred", "Cortancyl",
    "hydrocortisone",
    # digestif
    "oméprazole", "ésoméprazole", "pantoprazole", "lansoprazole", "Inexium",
    "Mopral", "Spasfon", "lopéramide", "macrogol",
    # psy / neuro
    "sertraline", "escitalopram", "fluoxétine", "paroxétine", "venlafaxine",
    "mirtazapine", "alprazolam", "bromazépam", "zolpidem", "lorazépam",
    "diazépam", "quétiapine", "rispéridone", "olanzapine", "lévétiracétam",
    "valproate", "lamotrigine", "prégabaline", "gabapentine",
    # pneumo
    "salbutamol", "Ventoline", "budésonide", "formotérol", "tiotropium",
    "montélukast",
]

# Familles reconnues par suffixe (médicaments hors lexique)
_SUFFIX_RE = re.compile(
    rf"\b{_W}{{2,}}(?:pril|sartan|olol|statine|prazole|cilline|mycine|floxacine|"
    rf"parine|xaban|gatran|dipine|semide|thiazide|lukast|gliptine|gliflozine|"
    rf"azépam|tidine|cycline|conazole|ciclovir)\b",
    re.IGNORECASE,
)

_LEXICON_RE = re.compile(
    r"(?<![\wÀ-ÿ])(?:"
    + "|".join(re.escape(m) for m in sorted(MEDICATION_LEXICON, key=len, reverse=True))
    + r")(?![\wÀ-ÿ])",
    re.IGNORECASE,
)

_DOSE = r"\d+(?:[.,]\d+)?\s?(?:mg|g|µg|mcg|ug|UI|ml|mL)(?![\wÀ-ÿ])"
_DOSE_RE = re.compile(_DOSE)

# Repli : un mot inconnu suivi immédiatement d'une dose
_DOSE_ANCHORED_RE = re.compile(rf"\b({_W}{{4,}})\s+{_DOSE}")
_NOT_A_DRUG = {
    "prescription", "prescris", "posologie", "prise", "prend", "pris", "dose",
    "sous", "débute", "instauration", "introduction", "traitement", "habituel",
    "théorie", "environ", "dernière", "régulière", "reçoit", "remise",
    "ordonnance", "comprimé", "comprimés", "gélule", "gélules", "sachet",
    "injection", "jamais", "plus", "fois",
}

# Déclencheurs d'événements. Ordre sans importance : les chevauchements sont
# résolus en gardant le plus long (ex. « mise sous » l'emporte sur « sous »).
TRIGGERS: Dict[str, List[str]] = {
    "Prescription": [
        r"\bRx\s*:",
        r"\bprescri(?:s|t|te|re|ption|vons)\b",
        r"\bmise\s+sous\b",
        r"\bmis\s+sous\b",
        r"\bintroduction\b",
        r"\bintrodui(?:re|t|sons)\b",
        r"\binstauration\b",
        r"\binstaur(?:er|é|ée)\b",
        r"\bon\s+(?:débute|introduit|instaure|initie|démarre)\b",
        r"\bordonnance\b",
        r"\brelais\s+par\b",
        r"\bremplacée?\s+par\b",
        r"\bmajoration\b",
    ],
    "Prise": [
        r"\bprend(?:s|re)?\b",
        r"\bprise(?!\s+en\s+charge)s?\b",
        r"\ba\s+pris\b",
        r"\bpris\b",
        r"\b(?:Pte?|patiente?)\s+sous\b",
        r"\bsous\b",
        r"\btraitement\s+habituel\b",
        r"\bTTT\s+habituel\b",
        r"\bobservance\b",
        r"\boublis?\b",
        r"\breçoit\b",
    ],
    "Interruption": [
        r"\barr[êe]t(?:é|ée|er)?\b(?!\s+de\s+travail)",
        r"\ba\s+arrêté\b",
        r"\barr[êe]tons\b",
        r"\binterromp(?:u|ue|re|t)\b",
        r"\binterruption\b",
        r"\bstopp?(?:é|ée)?\b",
        r"\bsuspen(?:du|due|sion|dre)\b",
        r"\bfenêtre\s+thérapeutique\b",
        r"\bsevrage\b",
        r"\bdéprescri\w*",
    ],
}
_TRIGGER_RES = {t: [re.compile(p, re.IGNORECASE) for p in pats] for t, pats in TRIGGERS.items()}

# Négation : cherchée dans la proposition à gauche du déclencheur
_NEG_LEFT_RE = re.compile(
    r"\bpas\s+d(?:e\b|['’])"
    r"|\bn['’]\w+\s+(?:pas|jamais|plus)\b"
    r"|\bne\s+(?:pas|plus|jamais)\b"
    r"|\bjamais\b"
    r"|\baucun(?:e)?\b"
    r"|\bsans\s*$"
    r"|\bnon\s*$"
    # refus du patient (« refuse de prendre ») et omission (« a oublié sa prise »)
    r"|\brefus\w*\s+de\s*$"
    r"|\boubli(?:é|ée)\s+(?:sa|la|une|de|d['’])\s*$",
    re.IGNORECASE,
)
# « ne prend pas », « n'a pas pris » : particule avant, forclusif après
_NEG_BEFORE_RE = re.compile(r"\b(?:ne|n['’])\s*(?:\w+\s+)?$", re.IGNORECASE)
_NEG_AFTER_RE = re.compile(r"^\s*(?:pas|plus|jamais)\b", re.IGNORECASE)
# Négation postposée : « X non prescrit »
_NEG_POST_RE = re.compile(r"\bnon\s+(?:prescrit|pris|arrêté|interrompu)", re.IGNORECASE)

_FREQ_CORE = (
    r"\d+\s*x\s*/\s*j(?:our)?"
    r"|\d+\s*fois\s+par\s+jour"
    r"|(?:une|deux|trois|quatre)\s+fois\s+par\s+jour"
    r"|\d+\s*/\s*j\b"
    r"|matin,\s*midi\s+et\s+soir"
    r"|(?:le\s+)?matin\s+et\s+(?:le\s+)?soir"
    r"|(?:le\s+)?matin\s+à\s+jeun"
    r"|à\s+jeun\s+le\s+matin"
    r"|(?:le|chaque)\s+mat(?:in)?\b"
    r"|(?:le|chaque)\s+soir\b"
    r"|au\s+coucher"
    r"|le\s+midi"
    r"|au\s+déjeuner"
    r"|si\s+besoin"
    r"|si\s+douleurs?"
    r"|en\s+cas\s+de\s+douleurs?"
    r"|si\s+fièvre"
    r"|si\s+T°\s*>\s*[\d,.]+\s*°?C?"
    r"|toutes\s+les\s+\d+\s*h\b"
    r"|/\s*\d+\s*h\b"
)
# Fréquence = rythme posologique. « ce matin », « hier soir » sont des dates.
_FREQ_RE = re.compile(rf"(?<![\wÀ-ÿ])(?:{_FREQ_CORE})", re.IGNORECASE)

# Quantité d'unités administrées (distincte de la dose unitaire)
_QUANTITY_RE = re.compile(
    r"(?<![\wÀ-ÿ,.])\d+(?:\s+à\s+\d+)?\s*(?:cp|gél|comprimés?|gélules?|sachets?|inj|injections?)"
    r"(?![\wÀ-ÿ])",
    re.IGNORECASE,
)

# Date d'une prise effective (les formes « depuis ... » relèvent de ``since``)
_INTAKE_DATE_RE = re.compile(
    r"\bavant-hier\b|\bhier(?:\s+(?:soir|matin))?\b|\bce\s+(?:matin|soir|midi)\b"
    r"|\baujourd['’]hui\b"
    r"|\bil\s+y\s+a\s+(?:\d+|une?|quelques)\s+(?:jours?|semaines?|mois|ans?)\b"
    r"|\ble\s+\d{1,2}/\d{1,2}(?:/\d{2,4})?",
    re.IGNORECASE,
)

# Propositions hypothétiques / envisagées : non extraites
_HYPOTHETICAL_RE = re.compile(
    r"\bdiscut\w*|\benvisag\w*|\bpourr(?:a|ait|ont)\s+être\b|\béventuel\w*"
    r"|\bà\s+(?:discuter|envisager|rediscuter)\b|\bsi\s+nécessaire\b"
    # traitement seulement proposé : aucune prescription réalisée
    r"|\bpropos(?:é|ée|és|ées|er)\b",
    re.IGNORECASE,
)

_DURATION_RE = re.compile(
    r"pendant\s+\d+\s*(?:jours?|semaines?|mois|j)\b"
    r"|(?<![\wÀ-ÿ])x\s*\d+\s*(?:j|jours?|sem(?:aines?)?|mois)\b"
    r"|pour\s+\d+\s*(?:jours?|semaines?|mois)\b"
    r"|au\s+long\s+cours"
    r"|jusqu['’]à\s+(?:la\s+prochaine\s+consultation|reconsultation|nouvel\s+ordre)",
    re.IGNORECASE,
)

_SINCE_RE = re.compile(r"\bdepuis\s+[^,.;()]+", re.IGNORECASE)

_MONTHS = r"janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"
_DATE_RE = re.compile(
    r"\bavant-hier\b|\bhier(?:\s+(?:soir|matin))?\b|\bce\s+(?:matin|soir|jour)\b"
    r"|\baujourd['’]hui\b"
    r"|\bil\s+y\s+a\s+(?:\d+|une?|quelques)\s+(?:jours?|semaines?|mois|ans?)\b"
    r"|\ble\s+\d{1,2}/\d{1,2}(?:/\d{2,4})?"
    rf"|\ble\s+\d{{1,2}}(?:er)?\s+(?:{_MONTHS})(?:\s+\d{{4}})?"
    r"|\bdepuis\s+\d+\s*(?:h|heures?|jours?)\b"
    r"|\bla\s+semaine\s+dernière\b|\ble\s+mois\s+dernier\b"
    r"|\bà\s+J\d+\b"
    r"|\blors\s+de\s+l['’]hospitalisation\b",
    re.IGNORECASE,
)

_REASON_RE = re.compile(
    r"(?:\bpour\b|\ben\s+raison\s+d(?:e\b|['’])|\bsuite\s+à\b|\bmotif\s*:|\bdevant\b"
    r"|\bmalgré\b|\bcar\b|\bdu\s+fait\s+d(?:e\b|['’]))"
    r"\s*:?\s*(?P<reason>[^.;()]+?)\s*(?=[.;)]|$)",
    re.IGNORECASE,
)
_PAREN_RE = re.compile(r"\((?P<reason>[^)]+)\)")
_NO_REASON_RE = re.compile(r"non\s+précisé|inconnu", re.IGNORECASE)

# Initiative : uniquement si le décideur est explicite (schéma 2.1, guide §7).
# « a interrompu », un oubli, un coût... ne suffisent pas ; un refus ne vaut
# « patient » que s'il est attribué explicitement au patient.
_PATIENT_INITIATIVE_RE = re.compile(
    r"initiative\s+du\s+patient|de\s+(?:lui|elle)-même|auto-?arr[êe]t|décision\s+du\s+patient"
    r"|refus\w*\s+(?:du|de\s+la)\s+patiente?|refus[^.;]*?\bpar\s+(?:le|la)\s+patiente?"
    r"|\b(?:patiente?|il|elle)\s+refuse",
    re.IGNORECASE,
)
_DOCTOR_INITIATIVE_RE = re.compile(
    r"\bnous\s+arr[êe]tons\b|initiative\s+du\s+médecin|décision\s+médicale|sur\s+avis\s+médical",
    re.IGNORECASE,
)
# Observance « nulle » : absence complète (jamais / sur une période) d'un
# traitement attendu (prescrit, « son traitement »), cf. guide §6.
_EXPECTED_TREATMENT_RE = re.compile(
    r"\bson\s+traitement\b|\bmalgré\s+l['’]ordonnance\b|\bprescrite?s?\b", re.IGNORECASE)
_COMPLETE_ABSENCE_RE = re.compile(r"\bjamais\b|\bdepuis\b", re.IGNORECASE)
# regimen_basis : posologie prescrite / théorique vs prise réellement rapportée
_PRESCRIBED_REGIMEN_RE = re.compile(
    r"\ben\s+théorie\b|\bthéorique\b|\bmalgré\s+l['’]ordonnance\b|\bselon\s+l['’]ordonnance\b"
    r"|\bposologie\s+prescrite\b", re.IGNORECASE)
_ACTUAL_INTAKE_RE = re.compile(
    r"\bprend\b|\ba\s+pris\b|\bdernière\s+prise\b|\bprise\s+régulière\b", re.IGNORECASE)
# Observance : uniquement sur énoncé explicite (cf. guide, section 6)
_GOOD_ADHERENCE_RE = re.compile(
    r"\bprend\s+bien\b|\bprise\s+régulière\b|\bbonne\s+observance\b"
    r"|\bobservance\s+(?:correcte|bonne|satisfaisante)\b",
    re.IGNORECASE,
)
_PARTIAL_RE = re.compile(r"\boublis?\b|irrégul|partielle|mauvaise\s+observance|prises?\s+manquées?",
                         re.IGNORECASE)

# Fin de phrase : ponctuation + espace + majuscule, sauf après « M. »
_SENT_SPLIT_RE = re.compile(r"(?<!\bM\.)(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])|\n+")


# ---------------------------------------------------------------------------
# Structures internes
# ---------------------------------------------------------------------------

@dataclass
class _Span:
    start: int
    end: int
    text: str


@dataclass
class _Trigger:
    type: str
    start: int
    end: int
    text: str


# ---------------------------------------------------------------------------
# Étapes du pipeline
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> List[_Span]:
    """Segmente le texte en phrases en conservant les offsets."""
    spans: List[_Span] = []
    pos = 0
    for m in _SENT_SPLIT_RE.finditer(text):
        _add_span(text, pos, m.start(), spans)
        pos = m.end()
    _add_span(text, pos, len(text), spans)
    return spans


def _add_span(text: str, start: int, end: int, out: List[_Span]) -> None:
    chunk = text[start:end]
    stripped = chunk.strip()
    if stripped:
        s = start + chunk.index(stripped)
        out.append(_Span(s, s + len(stripped), stripped))


def find_medications(sentence: str) -> List[_Span]:
    """Repère les mentions de médicaments dans une phrase (offsets locaux)."""
    found: List[_Span] = []

    def overlaps(a: int, b: int) -> bool:
        return any(a < m.end and b > m.start for m in found)

    for m in _LEXICON_RE.finditer(sentence):
        found.append(_Span(m.start(), m.end(), m.group()))
    for m in _SUFFIX_RE.finditer(sentence):
        if not overlaps(m.start(), m.end()):
            found.append(_Span(m.start(), m.end(), m.group()))
    for m in _DOSE_ANCHORED_RE.finditer(sentence):
        word = m.group(1)
        if word.lower() not in _NOT_A_DRUG and not overlaps(m.start(1), m.end(1)):
            found.append(_Span(m.start(1), m.end(1), word))
    return sorted(found, key=lambda s: s.start)


def find_triggers(sentence: str) -> List[_Trigger]:
    """Repère les déclencheurs d'événements ; résout les chevauchements."""
    cands: List[_Trigger] = []
    for ev_type, regexes in _TRIGGER_RES.items():
        for rx in regexes:
            for m in rx.finditer(sentence):
                cands.append(_Trigger(ev_type, m.start(), m.end(), m.group()))
    # le plus long d'abord, puis on écarte ce qui chevauche un déclencheur retenu
    cands.sort(key=lambda t: (-(t.end - t.start), t.start))
    kept: List[_Trigger] = []
    for t in cands:
        if all(t.end <= k.start or t.start >= k.end for k in kept):
            kept.append(t)
    return sorted(kept, key=lambda t: t.start)


def _is_negated(sentence: str, trig: _Trigger, left_bound: int) -> bool:
    """Négation dans la proposition gauche (jusqu'à 60 caractères) ou juste après."""
    clause_start = max(left_bound, trig.start - 60)
    for sep in ",;:":
        idx = sentence.rfind(sep, clause_start, trig.start)
        if idx >= 0:
            clause_start = max(clause_start, idx + 1)
    left = sentence[clause_start:trig.start]
    if _NEG_LEFT_RE.search(left):
        return True
    right = sentence[trig.end:]
    if _NEG_BEFORE_RE.search(left) and _NEG_AFTER_RE.search(right):
        return True
    return bool(_NEG_POST_RE.search(sentence[max(0, trig.start - 5):trig.end]))


def _first(rx: re.Pattern, segment: str) -> Optional[str]:
    m = rx.search(segment)
    return m.group().strip() if m else None


def _extract_reason(segment: str) -> Optional[str]:
    m = _REASON_RE.search(segment) or _PAREN_RE.search(segment)
    if not m:
        return None
    reason = m.group("reason").strip(" :-,")
    if not reason or _NO_REASON_RE.search(reason):
        return None
    return reason


def _adherence(context: str, negated: bool) -> Optional[str]:
    """Observance énoncée dans le texte, sinon None (jamais « bonne » par défaut).

    Une prise niée ne vaut « nulle » que si l'absence de prise d'un traitement
    attendu est complète et documentée (« n'a jamais pris … malgré
    l'ordonnance », « ne prend pas son traitement … depuis … »).
    """
    if negated:
        if _EXPECTED_TREATMENT_RE.search(context) and _COMPLETE_ABSENCE_RE.search(context):
            return "nulle"
        return None
    if _PARTIAL_RE.search(context):
        return "partielle"
    if _GOOD_ADHERENCE_RE.search(context):
        return "bonne"
    return None


def _regimen_basis(context: str, negated: bool, has_regimen: bool) -> Optional[str]:
    """Base de la dose / fréquence décrite : prescrite, réellement prise, ou inconnue."""
    if not has_regimen:
        return None
    if _PRESCRIBED_REGIMEN_RE.search(context):
        return "prescribed"
    if negated or _PARTIAL_RE.search(context):  # prise irrégulière : posologie réelle inconnue
        return None
    return "reported_actual" if _ACTUAL_INTAKE_RE.search(context) else None


def _initiative(context: str, reason: Optional[str], negated: bool) -> Optional[str]:
    """Initiative énoncée dans le texte, sinon None (jamais « médecin » par défaut)."""
    if negated:  # pas d'arrêt, pas d'initiateur
        return None
    if _PATIENT_INITIATIVE_RE.search(context):
        return "patient"
    if _DOCTOR_INITIATIVE_RE.search(context):
        return "médecin"
    return None


def _build_event(ev_type: str, med: Optional[_Span], segment: str, context: str,
                 negated: bool, sent: _Span) -> Dict:
    """``segment`` : portion propre au médicament (attributs chiffrés) ;
    ``context`` : déclencheur précédent -> fin du segment (indices
    qualitatifs : « Prend bien », « de lui-même »...)."""
    dose = _first(_DOSE_RE, segment)
    freq = _first(_FREQ_RE, segment)
    quantity = _first(_QUANTITY_RE, segment)
    event: Dict = {
        "type": ev_type,
        "medication": med.text if med else None,
    }
    if ev_type == "Prescription":
        event.update({
            "dose": dose,
            "quantity": quantity,
            "frequency": freq,
            "duration": _first(_DURATION_RE, segment),
        })
    elif ev_type == "Prise":
        event.update({
            "dose": dose,
            "quantity": quantity,
            "frequency": freq,
            "date": _first(_INTAKE_DATE_RE, segment),
            "since": _first(_SINCE_RE, segment),
            "adherence": _adherence(context, negated),
            "regimen_basis": _regimen_basis(context, negated, any((dose, freq, quantity))),
        })
    else:  # Interruption
        # interruption non réalisée : le contexte clinique n'est pas un motif
        reason = None if negated else _extract_reason(segment)
        event.update({
            "date": _first(_DATE_RE, segment),
            "reason": reason,
            "initiative": _initiative(context, reason, negated),
        })
    event["negated"] = negated
    event["evidence"] = {"start": sent.start, "end": sent.end, "text": sent.text}
    if med:
        event["medication_span"] = {"start": sent.start + med.start, "end": sent.start + med.end}
    return event


def _is_hypothetical(sentence: str, trig: _Trigger) -> bool:
    """Le déclencheur est-il dans une proposition hypothétique / envisagée ?"""
    start = max(sentence.rfind(sep, 0, trig.start) for sep in ",;") + 1
    ends = [i for i in (sentence.find(sep, trig.end) for sep in ",;") if i >= 0]
    end = min(ends) if ends else len(sentence)
    return bool(_HYPOTHETICAL_RE.search(sentence[start:end]))


def _extract_from_sentence(sent: _Span) -> List[Dict]:
    s = sent.text
    meds = find_medications(s)
    triggers = [t for t in find_triggers(s) if not _is_hypothetical(s, t)]
    if not triggers:
        return []

    # 1) Rattachement : médicaments situés entre un déclencheur et le suivant ;
    #    à défaut, médicament libre le plus proche avant le déclencheur.
    assigned: Dict[int, List[_Span]] = {}
    used: set[int] = set()
    for i, trig in enumerate(triggers):
        seg_end = triggers[i + 1].start if i + 1 < len(triggers) else len(s)
        inside = [j for j, m in enumerate(meds) if trig.start <= m.start < seg_end and j not in used]
        if inside:
            assigned[i] = [meds[j] for j in inside]
            used.update(inside)
    for i, trig in enumerate(triggers):
        if i in assigned:
            continue
        before = [j for j, m in enumerate(meds) if m.end <= trig.start and j not in used]
        if before:
            j = before[-1]
            assigned[i] = [meds[j]]
            used.add(j)

    # Phrase avec un déclencheur mais aucun médicament : « Arrêt du traitement hier. »
    if not meds:
        assigned = {0: [None]}  # type: ignore[list-item]

    # 2) Segments d'attributs calculés sur les seuls déclencheurs retenus
    kept = sorted(assigned)
    events: List[Dict] = []
    for rank, i in enumerate(kept):
        trig = triggers[i]
        seg_end = triggers[kept[rank + 1]].start if rank + 1 < len(kept) else len(s)
        prev_end = triggers[kept[rank - 1]].end if rank > 0 else 0
        negated = _is_negated(s, trig, prev_end)
        group = assigned[i]
        for k, med in enumerate(group):
            # Segment propre au médicament : il s'arrête au médicament suivant
            # pour ne pas lui attribuer la dose d'un autre (« X 5 mg et Y 10 mg »).
            if med is None:
                seg_start, med_end = trig.start, seg_end
            else:
                seg_start = min(trig.start, med.start) if k == 0 else med.start
                nxt = [m.start for m in meds if m.start > med.start]
                med_end = min([seg_end] + nxt)
            segment = s[seg_start:med_end]
            context = s[prev_end:med_end]
            events.append(_build_event(trig.type, med, segment, context, negated, sent))
    return events


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------

def extract_with_rules(text: str) -> List[Dict]:
    """Extraction des événements d'observance par patterns.

    Args:
        text: compte-rendu clinique en français.

    Returns:
        Liste d'événements ``{"type", "medication", "negated", "evidence", ...}``
        dans l'ordre d'apparition dans le texte.
    """
    if not text or not text.strip():
        return []
    events: List[Dict] = []
    seen: set[tuple] = set()
    for sent in split_sentences(text):
        for ev in _extract_from_sentence(sent):
            key = (ev["type"], (ev["medication"] or "").lower(), sent.start)
            if key not in seen:
                seen.add(key)
                events.append(ev)
    return events
