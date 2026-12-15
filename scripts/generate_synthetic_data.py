"""Génération de comptes-rendus cliniques SYNTHÉTIQUES annotés (observance médicamenteuse).

Les textes sont produits par gabarits : ce ne sont pas des données cliniques
réelles et ils ne doivent pas être présentés comme tels.

Schéma d'annotation 2.1 (voir docs/annotation_guidelines.md) :
    - chaque attribut textuel annoté (dose, fréquence, quantité, date...) est
      une sous-chaîne de la phrase source ; sinon il vaut null ;
    - l'observance (``adherence``) n'est annotée que si le texte l'énonce ;
      « nulle » exige une absence complète, explicitement documentée, de prise
      d'un traitement attendu (une prise niée ne suffit pas) ;
    - l'initiative d'un arrêt n'est annotée que si le décideur est explicite ;
    - une interruption niée n'a ni initiative ni motif ;
    - ``regimen_basis`` (Prise) indique si la dose / fréquence décrite est la
      posologie prescrite ou la prise réellement rapportée ;
    - quantité administrée (« 2 cp »), dose (« 5 mg »), date (« hier ») et
      fréquence (« 2x/j ») sont des champs distincts ;
    - les événements hypothétiques (« discuter l'introduction de... ») ne sont
      pas annotés : ils servent de distracteurs.

Le corpus est versionné (``schema_version`` / ``generator_version``) et écrit
par défaut dans data/raw/synthetic_samples_schema2.1_gen2.1.1.json, distinct
des corpus v1, 2.0 (archivé dans results/schema_2.0/) et 2.1 / générateur
2.1.0 (archivé dans results/schema_2.1/).

Générateur 2.1.1 : corrections linguistiques seules (genre des médicaments,
articles définis et contractés, élisions, « d'elle-même », accord de
« prescrit », pluriel de « sachet »). Mêmes tirages aléatoires et mêmes
conventions d'annotation qu'en 2.1.0 : à graine égale, les documents se
correspondent un à un ; seules certaines formulations (et les valeurs
textuelles qui en dépendent, comme « 2 sachets ») changent.

Usage :
    python scripts/generate_synthetic_data.py [--n 120] [--seed 42] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

SCHEMA_VERSION = "2.1"
GENERATOR_VERSION = "2.1.1"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / f"synthetic_samples_schema{SCHEMA_VERSION}_gen{GENERATOR_VERSION}.json"

EVENT_TYPES = ("Prescription", "Prise", "Interruption")
# Champs propres à chaque type (toujours présents, null si absents du texte)
TYPE_FIELDS: Dict[str, Tuple[str, ...]] = {
    "Prescription": ("dose", "quantity", "frequency", "duration"),
    "Prise": ("dose", "quantity", "frequency", "date", "since", "adherence", "regimen_basis"),
    "Interruption": ("date", "reason", "initiative"),
}
# Champs catégoriels (valeurs contrôlées, pas des sous-chaînes du texte)
CATEGORICAL_FIELDS = {"adherence", "initiative", "regimen_basis"}
ADHERENCE_VALUES = {"bonne", "partielle", "nulle"}
INITIATIVE_VALUES = {"patient", "médecin"}
REGIMEN_BASIS_VALUES = {"prescribed", "reported_actual"}

# ---------------------------------------------------------------------------
# Ressources lexicales
# ---------------------------------------------------------------------------

MEDICATIONS: List[Dict[str, Any]] = [
    {"name": "paracétamol", "g": "m", "doses": ["1g", "500 mg", "1 g"], "form": ("cp", "comprimé"),
     "freqs": ["3x/j", "4x/j", "si douleur", "toutes les 6h"], "indication": "des douleurs lombaires",
     "reasons": ["inefficacité", "disparition des douleurs"]},
    {"name": "amoxicilline", "g": "f", "doses": ["1g", "500 mg"], "form": ("gél", "gélule"),
     "freqs": ["3x/j", "2x/j"], "indication": "une angine bactérienne",
     "reasons": ["éruption cutanée", "diarrhée", "suspicion d'allergie"]},
    {"name": "metformine", "g": "f", "doses": ["850 mg", "1000 mg", "500 mg"], "form": ("cp", "comprimé"),
     "freqs": ["2x/j", "3x/j", "matin et soir"], "indication": "un diabète de type 2",
     "reasons": ["troubles digestifs", "insuffisance rénale aiguë", "injection de produit de contraste"]},
    {"name": "ramipril", "g": "m", "doses": ["5 mg", "2,5 mg", "10 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le matin"], "indication": "une HTA",
     "reasons": ["toux sèche", "hyperkaliémie", "hypotension orthostatique"]},
    {"name": "amlodipine", "g": "f", "doses": ["5 mg", "10 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le soir"], "indication": "une HTA",
     "reasons": ["œdèmes des membres inférieurs", "céphalées"]},
    {"name": "atorvastatine", "g": "f", "doses": ["20 mg", "40 mg", "10 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le soir"], "indication": "une dyslipidémie",
     "reasons": ["myalgies", "élévation des CPK", "cytolyse hépatique"]},
    {"name": "lévothyroxine", "g": "f", "doses": ["75 µg", "100 µg", "50 µg"], "form": ("cp", "comprimé"),
     "freqs": ["le matin à jeun", "1x/j"], "indication": "une hypothyroïdie",
     "reasons": ["palpitations", "surdosage biologique"]},
    {"name": "Kardégic", "g": "m", "doses": ["75 mg", "160 mg"], "form": ("sachet", "sachet"),
     "freqs": ["1x/j", "le midi"], "indication": "une cardiopathie ischémique",
     "reasons": ["épistaxis", "intervention chirurgicale programmée", "rectorragies"]},
    {"name": "apixaban", "g": "m", "doses": ["5 mg", "2,5 mg"], "form": ("cp", "comprimé"),
     "freqs": ["2x/j", "matin et soir"], "indication": "une FA paroxystique",
     "reasons": ["hématurie", "saignement digestif", "geste chirurgical"]},
    {"name": "oméprazole", "g": "m", "doses": ["20 mg", "40 mg"], "form": ("gél", "gélule"),
     "freqs": ["1x/j", "le matin"], "indication": "un RGO",
     "reasons": ["amélioration clinique", "fin de traitement"]},
    {"name": "furosémide", "g": "m", "doses": ["40 mg", "20 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le matin"], "indication": "une insuffisance cardiaque",
     "reasons": ["déshydratation", "insuffisance rénale aiguë", "hypokaliémie"]},
    {"name": "bisoprolol", "g": "m", "doses": ["2,5 mg", "5 mg", "1,25 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le matin"], "indication": "une insuffisance cardiaque",
     "reasons": ["bradycardie", "asthénie importante"]},
    {"name": "prednisolone", "g": "f", "doses": ["20 mg", "40 mg", "10 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le matin"], "indication": "une poussée de BPCO",
     "reasons": ["fin de cure", "déséquilibre glycémique"]},
    {"name": "tramadol", "g": "m", "doses": ["50 mg", "100 mg"], "form": ("cp", "comprimé"),
     "freqs": ["3x/j", "si douleur", "toutes les 8h"], "indication": "des douleurs post-opératoires",
     "reasons": ["nausées", "vertiges", "somnolence"]},
    {"name": "ibuprofène", "g": "m", "doses": ["400 mg", "200 mg"], "form": ("cp", "comprimé"),
     "freqs": ["3x/j", "si douleur"], "indication": "une tendinite",
     "reasons": ["épigastralgies", "dégradation de la fonction rénale"]},
    {"name": "insuline glargine", "g": "f", "doses": ["20 UI", "14 UI", "30 UI"], "form": ("inj", "injection"),
     "freqs": ["le soir", "1x/j"], "indication": "un diabète de type 2",
     "reasons": ["hypoglycémies", "refus des injections", "refus des injections par le patient"]},
    {"name": "sertraline", "g": "f", "doses": ["50 mg", "100 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le matin"], "indication": "un épisode dépressif",
     "reasons": ["nausées", "troubles du sommeil", "projet de grossesse"]},
    {"name": "allopurinol", "g": "m", "doses": ["100 mg", "200 mg", "300 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j"], "indication": "une goutte",
     "reasons": ["éruption cutanée", "crise de goutte"]},
    {"name": "enoxaparine", "g": "f", "doses": ["4000 UI", "6000 UI"], "form": ("inj", "injection"),
     "freqs": ["1x/j", "2x/j"], "indication": "une prévention thromboembolique",
     "reasons": ["thrombopénie", "reprise de la marche", "hématome au point d'injection"]},
    {"name": "Doliprane", "g": "m", "doses": ["1000 mg", "500 mg"], "form": ("cp", "comprimé"),
     "freqs": ["3x/j", "si fièvre"], "indication": "un syndrome grippal",
     "reasons": ["apyrexie", "disparition des symptômes"]},
]

# Fréquences : forme abrégée -> variantes rédigées
FREQUENCIES: Dict[str, List[str]] = {
    "1x/j": ["1x/j", "1 fois par jour", "une fois par jour", "1/j"],
    "2x/j": ["2x/j", "2 fois par jour", "deux fois par jour", "matin et soir"],
    "3x/j": ["3x/j", "3 fois par jour", "trois fois par jour", "matin, midi et soir"],
    "4x/j": ["4x/j", "4 fois par jour", "quatre fois par jour"],
    "matin et soir": ["matin et soir", "2x/j", "le matin et le soir"],
    "le matin": ["le matin", "le mat", "chaque matin"],
    "le soir": ["le soir", "au coucher", "chaque soir"],
    "le midi": ["le midi", "au déjeuner"],
    "le matin à jeun": ["le matin à jeun", "à jeun le matin"],
    "si douleur": ["si douleur", "si besoin", "en cas de douleur"],
    "si fièvre": ["si fièvre", "si T° > 38,5°C"],
    "toutes les 6h": ["toutes les 6h", "/6h"],
    "toutes les 8h": ["toutes les 8h", "/8h"],
}

DURATIONS: List[Tuple[str, str]] = [  # (forme rédigée, forme abrégée)
    ("pendant 7 jours", "x 7j"),
    ("pendant 10 jours", "x 10j"),
    ("pendant 5 jours", "x 5j"),
    ("pendant 3 mois", "x 3 mois"),
    ("pendant 1 mois", "x 1 mois"),
    ("au long cours", "au long cours"),
    ("jusqu'à la prochaine consultation", "jusqu'à reconsultation"),
]

SINCE = ["depuis 2 ans", "depuis 6 mois", "depuis 3 semaines", "depuis le mois dernier",
         "depuis sa sortie d'hospitalisation", "depuis 10 jours", "depuis 2019"]

# Dates d'arrêt et dates de prise effective (distinctes d'une fréquence)
STOP_DATES = ["hier", "il y a 3 jours", "il y a une semaine", "le 12/03", "le 05/11/2024",
              "depuis 48h", "la semaine dernière", "le 2 février", "avant-hier", "il y a 15 jours",
              "à J3", "lors de l'hospitalisation"]
INTAKE_DATES = ["hier", "ce matin", "avant-hier", "hier soir", "il y a 2 jours"]

GENERIC_REASONS = ["oubli", "rupture de stock en pharmacie", "décision du patient",
                   "coût du traitement", "mauvaise tolérance digestive", "voyage à l'étranger"]
# Seuls motifs qui énoncent explicitement une décision personnelle du patient.
# « refus des injections » seul ne dit pas qui refuse : initiative null.
EXPLICIT_PATIENT_REASONS = {"décision du patient", "refus des injections par le patient"}

PATIENTS = [
    {"subj": "Le patient", "short": "Pt", "self": "lui-même", "age_tpl": "Patient de {age} ans", "g": "m"},
    {"subj": "La patiente", "short": "Pte", "self": "elle-même", "age_tpl": "Patiente de {age} ans", "g": "f"},
    {"subj": "M. X", "short": "Pt", "self": "lui-même", "age_tpl": "Homme de {age} ans", "g": "m"},
    {"subj": "Mme Y", "short": "Pte", "self": "elle-même", "age_tpl": "Femme de {age} ans", "g": "f"},
]

CONTEXT_TPL = [
    "{age_intro}, vu(e) en consultation pour {indication}.",
    "{age_intro}, suivi(e) pour {indication}.",
    "Motif : suivi pour {indication}. {age_intro}.",
    "CR de consultation. {age_intro}, ATCD : {indication}.",
    "{age_intro}, adressé(e) par son MT pour {indication}.",
    "Consultation de contrôle. {age_intro} connu(e) pour {indication}.",
]

HYPOTHETICAL_CONDITIONS = ["si persistance des symptômes", "en cas de récidive",
                           "selon le bilan biologique", "si mauvaise tolérance"]

CLOSING = ["Contrôle dans 1 mois.", "Bilan bio à prévoir.", "RDV de suivi dans 3 mois.",
           "Éducation thérapeutique réalisée.", "Courrier au médecin traitant.",
           "Reconsulter si aggravation.", "TA 135/80, examen clinique sans particularité.", ""]


# ---------------------------------------------------------------------------
# Helpers linguistiques
# ---------------------------------------------------------------------------

def _starts_with_vowel(word: str) -> bool:
    return word[:1].lower() in "aâàeéèêiîoôuûyh"


# Genre grammatical des médicaments (« la metformine », « le ramipril »)
MED_GENDER: Dict[str, str] = {m["name"]: m["g"] for m in MEDICATIONS}


def _feminine(med: str) -> bool:
    return MED_GENDER.get(med, "m") == "f"


def de(word: str) -> str:
    """« de » avec élision : d'amoxicilline / de metformine / d'elle-même."""
    return f"d'{word}" if _starts_with_vowel(word) else f"de {word}"


def du(med: str) -> str:
    """Article contracté : du ramipril / de la metformine / de l'oméprazole."""
    if _starts_with_vowel(med):
        return f"de l'{med}"
    return f"de la {med}" if _feminine(med) else f"du {med}"


def le(med: str) -> str:
    """Article défini : le ramipril / la metformine / l'oméprazole."""
    if _starts_with_vowel(med):
        return f"l'{med}"
    return f"la {med}" if _feminine(med) else f"le {med}"


def agree_med(adjective: str, med: str) -> str:
    """Accord d'un participe avec le médicament : prescrit / prescrite."""
    return adjective + ("e" if _feminine(med) else "")


def plural(unit: str, n: str) -> str:
    """Pluriel d'une unité rédigée en toutes lettres (« 2 sachets ») ; les
    abréviations (cp, gél, inj) sont invariables."""
    if n not in ("0", "1") and unit in ("sachet", "comprimé", "gélule", "injection"):
        return unit + "s"
    return unit


def cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def agree(text: str, gender: str) -> str:
    """Résout les marques inclusives « (e) » selon le genre."""
    return text.replace("(e)", "e" if gender == "f" else "")


def _ann(ev_type: str, medication: str, negated: bool = False, **fields: Any) -> Dict[str, Any]:
    """Annotation complète : tous les champs du type, null par défaut."""
    ann: Dict[str, Any] = {"type": ev_type, "medication": medication}
    for f in TYPE_FIELDS[ev_type]:
        ann[f] = fields.pop(f, None)
    if fields:
        raise ValueError(f"Champs inattendus pour {ev_type} : {sorted(fields)}")
    ann["negated"] = negated
    return ann


Sentence = Tuple[str, List[Dict[str, Any]]]


# ---------------------------------------------------------------------------
# Générateurs d'événements : chaque fonction renvoie (phrase, [annotations])
# ---------------------------------------------------------------------------

def make_prescription(rng: random.Random, med: dict, pat: dict) -> Sentence:
    name = med["name"]
    dose = rng.choice(med["doses"])
    freq_key = rng.choice(med["freqs"])
    freq = rng.choice(FREQUENCIES[freq_key])
    form_abbr, form_full = med["form"]
    dur_full, dur_abbr = rng.choice(DURATIONS) if rng.random() < 0.6 else (None, None)

    def opt(prefix: str, value: Optional[str]) -> str:
        return f"{prefix}{value}" if value else ""

    style = rng.randrange(9)
    if style == 0:
        s = f"Prescription {de(name)} {dose} {freq}{opt(' ', dur_full)}."
        return s, [_ann("Prescription", name, dose=dose, frequency=freq, duration=dur_full)]
    if style == 1:
        s = f"Rx : {name} {dose} {freq_key}{opt(' ', dur_abbr)}."
        return s, [_ann("Prescription", name, dose=dose, frequency=freq_key, duration=dur_abbr)]
    if style == 2:
        s = f"Mise sous {name} {dose} {freq}{opt(', ', dur_full)}."
        return s, [_ann("Prescription", name, dose=dose, frequency=freq, duration=dur_full)]
    if style == 3:
        s = f"Introduction {du(name)} à la posologie de {dose} {freq}{opt(' ', dur_full)}."
        return s, [_ann("Prescription", name, dose=dose, frequency=freq, duration=dur_full)]
    if style == 4:
        qty = f"1 {form_abbr}"
        s = f"Je prescris {name} {dose} : {qty} {freq}{opt(' ', dur_abbr)}."
        return s, [_ann("Prescription", name, dose=dose, quantity=qty, frequency=freq,
                        duration=dur_abbr)]
    if style == 5:
        qty = f"1 {form_full}"
        s = f"Ordonnance remise : {name} {dose}, {qty} {freq}{opt(' ', dur_full)}."
        return s, [_ann("Prescription", name, dose=dose, quantity=qty, frequency=freq,
                        duration=dur_full)]
    if style == 6:
        s = f"Instauration d'un traitement par {name} {dose} {freq}{opt(' ', dur_full)}."
        return s, [_ann("Prescription", name, dose=dose, frequency=freq, duration=dur_full)]
    if style == 7:
        s = f"On débute {name} {dose} {freq}{opt(' ', dur_abbr)}."
        return s, [_ann("Prescription", name, dose=dose, frequency=freq, duration=dur_abbr)]
    # Négation : prescription envisagée mais explicitement non réalisée
    s = rng.choice([
        f"Pas de prescription {de(name)} ce jour, avis spécialisé attendu.",
        f"Il n'a pas été jugé utile de prescrire {name}.",
        f"Pas d'indication à introduire {name} en raison du terrain.",
    ])
    return s, [_ann("Prescription", name, negated=True)]


def make_prise(rng: random.Random, med: dict, pat: dict) -> Sentence:
    name = med["name"]
    dose = rng.choice(med["doses"])
    freq_key = rng.choice(med["freqs"])
    freq = rng.choice(FREQUENCIES[freq_key])
    form_abbr, _ = med["form"]
    since = rng.choice(SINCE)
    subj, short = pat["subj"], pat["short"]

    actual = "reported_actual"  # la phrase rapporte ce que le patient prend / a pris
    style = rng.randrange(14)
    if style == 0:  # prise en cours rapportée : pas d'observance énoncée
        s = f"{subj} prend {name} {dose} {freq} {since}."
        return s, [_ann("Prise", name, dose=dose, frequency=freq, since=since, regimen_basis=actual)]
    if style == 1:  # « bien » : observance explicite
        s = f"Prend bien son traitement par {name} {dose} {freq}."
        return s, [_ann("Prise", name, dose=dose, frequency=freq, adherence="bonne",
                        regimen_basis=actual)]
    if style == 2:  # « régulière » : observance explicite
        s = f"Prise régulière {de(name)} ({dose} {freq}) {since}."
        return s, [_ann("Prise", name, dose=dose, frequency=freq, since=since, adherence="bonne",
                        regimen_basis=actual)]
    if style == 3:
        s = f"Observance correcte : {name} {dose} {freq}."
        return s, [_ann("Prise", name, dose=dose, frequency=freq, adherence="bonne")]
    if style == 4:  # « sous » : traitement en cours, observance inconnue
        s = f"{short} sous {name} {dose} {freq_key} {since}."
        return s, [_ann("Prise", name, dose=dose, frequency=freq_key, since=since)]
    if style == 5:  # prise effective : quantité + dose + date, pas de fréquence
        n_units = rng.choice(['2', '3', '4'])
        qty = f"{n_units} {plural(form_abbr, n_units)}"
        date = rng.choice(INTAKE_DATES)
        s = f"A pris {qty} {de(name)} {dose} {date}."
        return s, [_ann("Prise", name, dose=dose, quantity=qty, date=date, regimen_basis=actual)]
    if style == 6:  # dernière prise : date, pas de fréquence
        date = rng.choice(INTAKE_DATES)
        s = f"Dernière prise {de(name)} {dose} {date}."
        return s, [_ann("Prise", name, dose=dose, date=date, regimen_basis=actual)]
    if style == 7:
        s = f"Traitement habituel : {name} {dose} {freq}."
        return s, [_ann("Prise", name, dose=dose, frequency=freq)]
    if style == 8:
        n = rng.choice(["1 à 2", "2", "3"])
        s = (f"Oublis fréquents {de(name)} (environ {n} prises manquées par semaine), "
             f"{dose} {freq} en théorie.")
        # posologie explicitement théorique (« en théorie ») : prescrite, pas réelle
        return s, [_ann("Prise", name, dose=dose, frequency=freq, adherence="partielle",
                        regimen_basis="prescribed")]
    if style == 9:  # non-prise
        variant = rng.randrange(3)
        if variant == 0:  # traitement attendu (« son traitement ») + période : nulle
            s = f"{subj} ne prend pas son traitement par {name} {since}."
            return s, [_ann("Prise", name, negated=True, since=since, adherence="nulle")]
        if variant == 1:  # traitement prescrit jamais pris : nulle ; dose prescrite
            s = f"N'a jamais pris {le(name)} {dose} malgré l'ordonnance."
            return s, [_ann("Prise", name, negated=True, dose=dose, adherence="nulle",
                            regimen_basis="prescribed")]
        # non-prise sans prescription établie ni période : observance inconnue
        s = f"{subj} dit ne plus prendre {le(name)} {freq}."
        return s, [_ann("Prise", name, negated=True, frequency=freq)]
    if style == 10:  # posologie énoncée mais prise irrégulière : base indéterminée
        s = f"Prend {name} {dose} {freq} de façon irrégulière."
        return s, [_ann("Prise", name, dose=dose, frequency=freq, adherence="partielle")]
    if style == 11:  # « bonne tolérance » ne dit rien de l'observance : piège volontaire
        s = f"{short} reçoit {name} {dose} {freq} {since}, bonne tolérance."
        return s, [_ann("Prise", name, dose=dose, frequency=freq, since=since)]
    if style == 12:  # omission ponctuelle : prise niée, observance non établie
        date = rng.choice(INTAKE_DATES)
        s = f"A oublié sa prise {de(name)} {date}."
        return s, [_ann("Prise", name, negated=True, date=date)]
    # refus du patient de prendre un traitement prescrit : Prise niée ;
    # aucune période documentée, donc observance non établie
    s = f"{subj} refuse de prendre {le(name)} {agree_med('prescrit', name)}."
    return s, [_ann("Prise", name, negated=True)]


def make_interruption(rng: random.Random, med: dict, pat: dict) -> Sentence:
    name = med["name"]
    date = rng.choice(STOP_DATES)
    reason = rng.choice(med["reasons"] * 2 + GENERIC_REASONS)
    subj = pat["subj"]

    def by_reason(r: Optional[str]) -> Optional[str]:
        return "patient" if r in EXPLICIT_PATIENT_REASONS else None

    style = rng.randrange(12)
    if style == 0:
        s = f"Arrêt {du(name)} {date} pour {reason}."
        return s, [_ann("Interruption", name, date=date, reason=reason, initiative=by_reason(reason))]
    if style == 1:
        s = f"{cap(name)} : arrêt {date} en raison de : {reason}."
        return s, [_ann("Interruption", name, date=date, reason=reason, initiative=by_reason(reason))]
    if style == 2:  # « a interrompu » ne suffit pas à établir la décision du patient
        s = f"{subj} a interrompu {le(name)} {date} ({reason})."
        return s, [_ann("Interruption", name, date=date, reason=reason, initiative=by_reason(reason))]
    if style == 3:
        s = f"Stop {name} {date} - motif : {reason}."
        return s, [_ann("Interruption", name, date=date, reason=reason, initiative=by_reason(reason))]
    if style == 4:
        s = f"Interruption {du(name)} {date} suite à : {reason}."
        return s, [_ann("Interruption", name, date=date, reason=reason, initiative=by_reason(reason))]
    if style == 5:
        s = f"Suspension {du(name)} {date}."
        return s, [_ann("Interruption", name, date=date)]
    if style == 6:
        s = f"A arrêté {de(pat['self'])} {le(name)} {date}, motif non précisé."
        return s, [_ann("Interruption", name, date=date, initiative="patient")]
    if style == 7:
        s = f"Arrêt {du(name)} {date} à l'initiative du patient pour {reason}."
        return s, [_ann("Interruption", name, date=date, reason=reason, initiative="patient")]
    if style == 8:
        s = f"Arrêt définitif {du(name)} devant : {reason}."
        return s, [_ann("Interruption", name, reason=reason, initiative=by_reason(reason))]
    if style == 9:  # négation : pas d'interruption
        variant = rng.randrange(3)
        if variant == 0:  # le contexte clinique n'est pas le motif d'un arrêt non réalisé
            s = f"Pas d'arrêt {du(name)} malgré {reason}."
            return s, [_ann("Interruption", name, negated=True)]
        if variant == 1:
            s = f"Poursuite {du(name)} sans interruption."
        else:
            s = f"Pas d'interruption {du(name)} depuis la dernière consultation."
        return s, [_ann("Interruption", name, negated=True)]
    if style == 10:  # décideur non identifiable : initiative null (arbitrage 2.1)
        reason = rng.choice([r for r in med["reasons"] if r not in EXPLICIT_PATIENT_REASONS])
        s = f"Fenêtre thérapeutique {du(name)} {date} pour {reason}."
        return s, [_ann("Interruption", name, date=date, reason=reason)]
    # Décision médicale explicite (motif cohérent avec une décision médicale)
    reason = rng.choice([r for r in med["reasons"] if r not in EXPLICIT_PATIENT_REASONS])
    s = f"Nous arrêtons {le(name)} ce jour en raison de : {reason}."
    return s, [_ann("Interruption", name, date="ce jour", reason=reason, initiative="médecin")]


def make_multi_prise(rng: random.Random, m1: dict, m2: dict) -> Sentence:
    """Deux traitements habituels dans une phrase : teste l'association médicament-dose."""
    d1, d2 = rng.choice(m1["doses"]), rng.choice(m2["doses"])
    f1, f2 = rng.choice(m1["freqs"]), rng.choice(m2["freqs"])
    s = f"Traitement habituel : {m1['name']} {d1} {f1} et {m2['name']} {d2} {f2}."
    return s, [_ann("Prise", m1["name"], dose=d1, frequency=f1),
               _ann("Prise", m2["name"], dose=d2, frequency=f2)]


def make_multi_prescription(rng: random.Random, m1: dict, m2: dict) -> Sentence:
    d1, d2 = rng.choice(m1["doses"]), rng.choice(m2["doses"])
    f1, f2 = rng.choice(m1["freqs"]), rng.choice(m2["freqs"])
    s = f"Rx : {m1['name']} {d1} {f1} ; {m2['name']} {d2} {f2}."
    return s, [_ann("Prescription", m1["name"], dose=d1, frequency=f1),
               _ann("Prescription", m2["name"], dose=d2, frequency=f2)]


def make_switch(rng: random.Random, m1: dict, m2: dict) -> Sentence:
    """Arrêt + relais dans la même phrase."""
    date = rng.choice(STOP_DATES)
    reason = rng.choice(m1["reasons"])
    d2, f2 = rng.choice(m2["doses"]), rng.choice(m2["freqs"])
    s = f"Arrêt {du(m1['name'])} {date} pour {reason}, relais par {m2['name']} {d2} {f2}."
    initiative = "patient" if reason in EXPLICIT_PATIENT_REASONS else None
    return s, [_ann("Interruption", m1["name"], date=date, reason=reason, initiative=initiative),
               _ann("Prescription", m2["name"], dose=d2, frequency=f2)]


def make_hypothetical(rng: random.Random, med: dict) -> str:
    """Événement envisagé, NON annoté (distracteur)."""
    cond = rng.choice(HYPOTHETICAL_CONDITIONS)
    return rng.choice([
        f"Discuter l'introduction {du(med['name'])} {cond}.",
        f"Un relais par {med['name']} pourra être envisagé {cond}.",
        f"Introduction {du(med['name'])} à discuter lors de la prochaine consultation.",
    ])


def make_refused_proposal(rng: random.Random, med: dict, pat: dict) -> str:
    """Traitement proposé puis refusé : NON annoté (aucune prescription réalisée)."""
    agent = pat["subj"][:1].lower() + pat["subj"][1:] if pat["subj"][:2] in ("Le", "La") else pat["subj"]
    return rng.choice([
        f"Un traitement par {med['name']} a été proposé, refusé par {agent}.",
        f"Introduction {du(med['name'])} proposée, refusée par {agent}.",
    ])


SINGLE_MAKERS: Dict[str, Callable[[random.Random, dict, dict], Sentence]] = {
    "Prescription": make_prescription,
    "Prise": make_prise,
    "Interruption": make_interruption,
}


# ---------------------------------------------------------------------------
# Construction d'un document
# ---------------------------------------------------------------------------

def _plan_events(rng: random.Random, primary: str) -> List[Tuple[str, Tuple[int, ...]]]:
    """Liste (gabarit, indices des médicaments utilisés)."""
    x = rng.random()
    if x < 0.32:
        return [(primary, (0,))]
    if x < 0.47:  # relais : prise, arrêt, prescription d'un autre médicament
        return [("Prise", (0,)), ("Interruption", (0,)), ("Prescription", (1,))]
    if x < 0.59:  # traitement habituel puis arrêt du même médicament
        return [("Prise", (0,)), ("Interruption", (0,))]
    if x < 0.71:
        return [(primary, (0,)), ("Prise" if primary != "Prise" else "Prescription", (1,))]
    if x < 0.79:
        return [("MultiPrise", (0, 1))]
    if x < 0.87:
        return [("MultiPrescription", (0, 1))]
    if x < 0.94:
        return [("Switch", (0, 1))]
    return [("Interruption", (0,)), ("Prescription", (0,))]  # reprise après arrêt


def _check_and_locate(sentence: str, start: int, ann: Dict[str, Any]) -> None:
    """Vérifie que chaque attribut textuel figure dans la phrase ; ajoute les positions."""
    low = sentence.lower()
    for field in ("medication",) + TYPE_FIELDS[ann["type"]]:
        value = ann.get(field)
        if value is None or field in CATEGORICAL_FIELDS:
            continue
        if value.lower() not in low:
            raise AssertionError(f"Attribut {field}={value!r} absent de la phrase : {sentence!r}")
    pos = low.find(ann["medication"].lower())
    ann["evidence"] = {"start": start, "end": start + len(sentence), "text": sentence}
    ann["medication_span"] = {"start": start + pos, "end": start + pos + len(ann["medication"])}


def build_document(rng: random.Random, idx: int, seed: int) -> Dict[str, Any]:
    primary = EVENT_TYPES[idx % 3]  # équilibrage des types principaux
    plan = _plan_events(rng, primary)
    n_meds = max(i for _, meds in plan for i in meds) + 1
    meds = rng.sample(MEDICATIONS, n_meds + 1)  # +1 pour un éventuel distracteur
    distractor_med = meds.pop()
    pat = rng.choice(PATIENTS)

    age_intro = pat["age_tpl"].format(age=rng.randint(18, 92))
    context = agree(rng.choice(CONTEXT_TPL).format(age_intro=age_intro,
                                                  indication=meds[0]["indication"]), pat["g"])
    sentences: List[Tuple[str, List[Dict[str, Any]]]] = [(context, [])]
    for kind, idxs in plan:
        if kind == "MultiPrise":
            sent, anns = make_multi_prise(rng, meds[idxs[0]], meds[idxs[1]])
        elif kind == "MultiPrescription":
            sent, anns = make_multi_prescription(rng, meds[idxs[0]], meds[idxs[1]])
        elif kind == "Switch":
            sent, anns = make_switch(rng, meds[idxs[0]], meds[idxs[1]])
        else:
            sent, anns = SINGLE_MAKERS[kind](rng, meds[idxs[0]], pat)
        sentences.append((cap(sent), anns))
    x = rng.random()
    if x < 0.15:
        sentences.append((make_hypothetical(rng, distractor_med), []))
    elif x < 0.22:
        sentences.append((make_refused_proposal(rng, distractor_med, pat), []))
    closing = rng.choice(CLOSING)
    if closing:
        sentences.append((closing, []))

    text, annotations = "", []
    for sent, anns in sentences:
        if text:
            text += " "
        start = len(text)
        text += sent
        for ann in anns:
            _check_and_locate(sent, start, ann)
            annotations.append(ann)
    return {"id": f"synth_v2_s{seed}_{idx:04d}", "text": text, "annotations": annotations}


def generate_corpus(n: int = 120, seed: int = 42) -> Dict[str, Any]:
    """Corpus complet avec métadonnées de version ; déterministe pour une graine donnée."""
    rng = random.Random(seed)
    return {
        "schema_version": SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "synthetic": True,
        "description": ("Comptes-rendus SYNTHÉTIQUES générés par gabarits "
                        "(pas de données cliniques réelles)."),
        "seed": seed,
        "n_documents": n,
        "documents": [build_document(rng, i, seed) for i in range(n)],
    }


def generate_samples(n: int = 120, seed: int = 42) -> List[Dict[str, Any]]:
    """Compatibilité : liste des documents seule."""
    return generate_corpus(n, seed)["documents"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Génère un corpus synthétique annoté (schéma v2)")
    parser.add_argument("--n", type=int, default=120, help="nombre de documents (défaut : 120)")
    parser.add_argument("--seed", type=int, default=42, help="graine aléatoire (défaut : 42)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="fichier JSON de sortie")
    args = parser.parse_args()

    corpus = generate_corpus(args.n, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n" : octets identiques sous Windows et Linux (empreinte SHA-256 stable)
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)

    counts: Dict[str, int] = {}
    for doc in corpus["documents"]:
        for a in doc["annotations"]:
            counts[a["type"]] = counts.get(a["type"], 0) + 1
    print(f"{args.n} documents générés (schéma v{SCHEMA_VERSION}, graine {args.seed}) -> {args.output}")
    print("   Événements : " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
