"""Génération de textes cliniques synthétiques annotés (observance médicamenteuse).

Chaque échantillon est un court compte-rendu médical en français contenant au
moins un événement d'observance parmi :
    - Prescription : médicament, dose, fréquence, durée éventuelle
    - Prise        : prise habituelle / effective, fréquence, observance
    - Interruption : arrêt, motif et/ou date

Le style varie (abréviations « 1g 3x/j », « cp », « Rx », négations,
formulations multiples) afin de constituer un banc d'essai réaliste pour les
extracteurs (règles, NLP, LLM).

Usage :
    python scripts/generate_synthetic_data.py [--n 120] [--seed 42] [--output PATH]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "synthetic_samples.json"

# ---------------------------------------------------------------------------
# Ressources lexicales
# ---------------------------------------------------------------------------

# Chaque médicament : doses plausibles, forme galénique (abrégée, complète),
# fréquences plausibles (clés de FREQUENCIES), indication, motifs d'arrêt
# spécifiques (effets indésirables typiques).
MEDICATIONS: list[dict[str, Any]] = [
    {"name": "paracétamol", "doses": ["1g", "500 mg", "1 g"], "form": ("cp", "comprimé"),
     "freqs": ["3x/j", "4x/j", "si douleur", "toutes les 6h"], "indication": "douleurs lombaires",
     "reasons": ["inefficacité", "disparition des douleurs"]},
    {"name": "amoxicilline", "doses": ["1g", "500 mg"], "form": ("gél", "gélule"),
     "freqs": ["3x/j", "2x/j"], "indication": "une angine bactérienne",
     "reasons": ["éruption cutanée", "diarrhée", "suspicion d'allergie"]},
    {"name": "metformine", "doses": ["850 mg", "1000 mg", "500 mg"], "form": ("cp", "comprimé"),
     "freqs": ["2x/j", "3x/j", "matin et soir"], "indication": "un diabète de type 2",
     "reasons": ["troubles digestifs", "insuffisance rénale aiguë", "injection de produit de contraste"]},
    {"name": "ramipril", "doses": ["5 mg", "2,5 mg", "10 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le matin"], "indication": "une HTA",
     "reasons": ["toux sèche", "hyperkaliémie", "hypotension orthostatique"]},
    {"name": "amlodipine", "doses": ["5 mg", "10 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le soir"], "indication": "une HTA",
     "reasons": ["œdèmes des membres inférieurs", "céphalées"]},
    {"name": "atorvastatine", "doses": ["20 mg", "40 mg", "10 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le soir"], "indication": "une dyslipidémie",
     "reasons": ["myalgies", "élévation des CPK", "cytolyse hépatique"]},
    {"name": "lévothyroxine", "doses": ["75 µg", "100 µg", "50 µg"], "form": ("cp", "comprimé"),
     "freqs": ["le matin à jeun", "1x/j"], "indication": "une hypothyroïdie",
     "reasons": ["palpitations", "surdosage biologique"]},
    {"name": "Kardégic", "doses": ["75 mg", "160 mg"], "form": ("sachet", "sachet"),
     "freqs": ["1x/j", "le midi"], "indication": "une cardiopathie ischémique",
     "reasons": ["épistaxis", "intervention chirurgicale programmée", "rectorragies"]},
    {"name": "apixaban", "doses": ["5 mg", "2,5 mg"], "form": ("cp", "comprimé"),
     "freqs": ["2x/j", "matin et soir"], "indication": "une FA paroxystique",
     "reasons": ["hématurie", "saignement digestif", "geste chirurgical"]},
    {"name": "oméprazole", "doses": ["20 mg", "40 mg"], "form": ("gél", "gélule"),
     "freqs": ["1x/j", "le matin"], "indication": "un RGO",
     "reasons": ["amélioration clinique", "fin de traitement"]},
    {"name": "furosémide", "doses": ["40 mg", "20 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le matin"], "indication": "une insuffisance cardiaque",
     "reasons": ["déshydratation", "insuffisance rénale aiguë", "hypokaliémie"]},
    {"name": "bisoprolol", "doses": ["2,5 mg", "5 mg", "1,25 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le matin"], "indication": "une insuffisance cardiaque",
     "reasons": ["bradycardie", "asthénie importante"]},
    {"name": "prednisolone", "doses": ["20 mg", "40 mg", "10 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le matin"], "indication": "une poussée de BPCO",
     "reasons": ["fin de cure", "déséquilibre glycémique"]},
    {"name": "tramadol", "doses": ["50 mg", "100 mg"], "form": ("cp", "comprimé"),
     "freqs": ["3x/j", "si douleur", "toutes les 8h"], "indication": "des douleurs post-opératoires",
     "reasons": ["nausées", "vertiges", "somnolence"]},
    {"name": "ibuprofène", "doses": ["400 mg", "200 mg"], "form": ("cp", "comprimé"),
     "freqs": ["3x/j", "si douleur"], "indication": "une tendinite",
     "reasons": ["épigastralgies", "dégradation de la fonction rénale"]},
    {"name": "insuline glargine", "doses": ["20 UI", "14 UI", "30 UI"], "form": ("inj", "injection"),
     "freqs": ["le soir", "1x/j"], "indication": "un diabète de type 2",
     "reasons": ["hypoglycémies", "refus des injections"]},
    {"name": "sertraline", "doses": ["50 mg", "100 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j", "le matin"], "indication": "un épisode dépressif",
     "reasons": ["nausées", "troubles du sommeil", "projet de grossesse"]},
    {"name": "allopurinol", "doses": ["100 mg", "200 mg", "300 mg"], "form": ("cp", "comprimé"),
     "freqs": ["1x/j"], "indication": "une goutte",
     "reasons": ["éruption cutanée", "crise de goutte"]},
    {"name": "enoxaparine", "doses": ["4000 UI", "6000 UI"], "form": ("inj", "injection"),
     "freqs": ["1x/j", "2x/j"], "indication": "une prévention thromboembolique",
     "reasons": ["thrombopénie", "reprise de la marche", "hématome au point d'injection"]},
    {"name": "Doliprane", "doses": ["1000 mg", "500 mg"], "form": ("cp", "comprimé"),
     "freqs": ["3x/j", "si fièvre"], "indication": "un syndrome grippal",
     "reasons": ["apyrexie", "disparition des symptômes"]},
]

# Fréquences : forme abrégée -> variantes rédigées
FREQUENCIES: dict[str, list[str]] = {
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

DURATIONS: list[tuple[str, str]] = [
    # (forme rédigée, forme abrégée)
    ("pendant 7 jours", "x 7j"),
    ("pendant 10 jours", "x 10j"),
    ("pendant 5 jours", "x 5j"),
    ("pendant 3 mois", "x 3 mois"),
    ("pendant 1 mois", "x 1 mois"),
    ("au long cours", "au long cours"),
    ("jusqu'à la prochaine consultation", "jusqu'à reconsultation"),
]

SINCE: list[str] = [
    "depuis 2 ans", "depuis 6 mois", "depuis 3 semaines", "depuis le mois dernier",
    "depuis sa sortie d'hospitalisation", "depuis 10 jours", "depuis 2019",
]

DATES: list[str] = [
    "hier", "il y a 3 jours", "il y a une semaine", "le 12/03", "le 05/11/2024",
    "depuis 48h", "la semaine dernière", "le 2 février", "avant-hier", "il y a 15 jours",
    "à J3", "lors de l'hospitalisation",
]

GENERIC_REASONS: list[str] = [
    "oubli", "rupture de stock en pharmacie", "décision du patient", "coût du traitement",
    "mauvaise tolérance digestive", "voyage à l'étranger",
]

# Motifs relevant de l'initiative du patient
PATIENT_REASONS = {
    "oubli", "rupture de stock en pharmacie", "décision du patient", "coût du traitement",
    "voyage à l'étranger", "refus des injections", "projet de grossesse",
}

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

CLOSING = [
    "Contrôle dans 1 mois.",
    "Bilan bio à prévoir.",
    "RDV de suivi dans 3 mois.",
    "Éducation thérapeutique réalisée.",
    "Courrier au médecin traitant.",
    "Reconsulter si aggravation.",
    "TA 135/80, examen clinique sans particularité.",
    "",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _starts_with_vowel(word: str) -> bool:
    return word[:1].lower() in "aâàeéèêiîoôuûyh"


def de(med: str) -> str:
    """« de » avec élision : de l'amoxicilline / de metformine."""
    return f"d'{med}" if _starts_with_vowel(med) else f"de {med}"


def du(med: str) -> str:
    """Article contracté : du ramipril / de l'oméprazole."""
    if med[:1].isupper():  # nom commercial
        return f"du {med}"
    return f"de l'{med}" if _starts_with_vowel(med) else f"du {med}"


def le(med: str) -> str:
    """Article défini : le ramipril / l'oméprazole."""
    if med[:1].isupper():
        return f"le {med}"
    return f"l'{med}" if _starts_with_vowel(med) else f"le {med}"


def cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def agree(text: str, gender: str) -> str:
    """Résout les marques inclusives « (e) » selon le genre."""
    return text.replace("(e)", "e" if gender == "f" else "")


# ---------------------------------------------------------------------------
# Générateurs d'événements
# Chaque fonction renvoie (phrase, annotation).
# ---------------------------------------------------------------------------

def make_prescription(rng: random.Random, med: dict, pat: dict) -> tuple[str, dict]:
    name = med["name"]
    dose = rng.choice(med["doses"])
    freq_key = rng.choice(med["freqs"])
    freq = rng.choice(FREQUENCIES[freq_key])
    form_abbr, form_full = med["form"]
    dur_full, dur_abbr = rng.choice(DURATIONS) if rng.random() < 0.6 else ("", "")
    negated = False

    style = rng.randrange(9)
    if style == 0:
        s = f"Prescription {de(name)} {dose} {freq}" + (f" {dur_full}" if dur_full else "") + "."
    elif style == 1:
        s = f"Rx : {name} {dose} {freq_key}" + (f" {dur_abbr}" if dur_abbr else "") + "."
        freq = freq_key
        dur_full = dur_abbr
    elif style == 2:
        s = f"Mise sous {name} {dose} {freq}" + (f", {dur_full}" if dur_full else "") + "."
    elif style == 3:
        s = f"Introduction {du(name)} à la posologie de {dose} {freq}" + (f" {dur_full}" if dur_full else "") + "."
    elif style == 4:
        s = f"Je prescris {name} {dose} : 1 {form_abbr} {freq}" + (f" {dur_abbr}" if dur_abbr else "") + "."
        freq = f"1 {form_abbr} {freq}"
        dur_full = dur_abbr
    elif style == 5:
        s = f"Ordonnance remise : {name} {dose}, 1 {form_full} {freq}" + (f" {dur_full}" if dur_full else "") + "."
        freq = f"1 {form_full} {freq}"
    elif style == 6:
        s = f"Instauration d'un traitement par {name} {dose} {freq}" + (f" {dur_full}" if dur_full else "") + "."
    elif style == 7:
        s = f"On débute {name} {dose} {freq}" + (f" {dur_abbr}" if dur_abbr else "") + "."
        dur_full = dur_abbr
    else:
        # Négation : prescription envisagée mais non réalisée
        s = rng.choice([
            f"Pas de prescription {de(name)} ce jour, avis spécialisé attendu.",
            f"Il n'a pas été jugé utile de prescrire {name}.",
            f"Pas d'indication à introduire {name} en raison du terrain.",
        ])
        dose, freq, dur_full = None, None, ""
        negated = True

    ann = {
        "type": "Prescription",
        "medication": name,
        "dose": dose,
        "frequency": freq,
        "posology": f"{dose} {freq}" if dose and freq else None,
        "duration": dur_full or None,
        "negated": negated,
    }
    return s, ann


def make_prise(rng: random.Random, med: dict, pat: dict) -> tuple[str, dict]:
    name = med["name"]
    dose = rng.choice(med["doses"])
    freq_key = rng.choice(med["freqs"])
    freq = rng.choice(FREQUENCIES[freq_key])
    form_abbr, _ = med["form"]
    since = rng.choice(SINCE)
    subj, short = pat["subj"], pat["short"]
    negated = False
    adherence = "bonne"
    since_out: str | None = since

    style = rng.randrange(12)
    if style == 0:
        s = f"{subj} prend {name} {dose} {freq} {since}."
    elif style == 1:
        s = f"Prend bien son traitement par {name} {dose} {freq}."
        since_out = None
    elif style == 2:
        s = f"Prise régulière {de(name)} ({dose} {freq}) {since}."
    elif style == 3:
        s = f"Observance correcte : {name} {dose} {freq}."
        since_out = None
    elif style == 4:
        s = f"{short} sous {name} {dose} {freq_key} {since}."
        freq = freq_key
    elif style == 5:
        n = rng.choice(["2", "3", "4"])
        s = f"A pris {n} {form_abbr} {de(name)} {dose} hier."
        freq = f"{n} {form_abbr} hier"
        since_out = None
        adherence = "prise effective"
    elif style == 6:
        s = f"Dernière prise {de(name)} {dose} ce matin."
        freq = "ce matin"
        since_out = None
        adherence = "prise effective"
    elif style == 7:
        s = f"Traitement habituel : {name} {dose} {freq}."
        since_out = None
    elif style == 8:
        n = rng.choice(["1 à 2", "2", "3"])
        s = f"Oublis fréquents {de(name)} (environ {n} prises manquées par semaine), {dose} {freq} en théorie."
        since_out = None
        adherence = "partielle"
    elif style == 9:
        s = rng.choice([
            f"{subj} ne prend pas son traitement par {name} {since}.",
            f"N'a jamais pris {le(name)} {dose} malgré l'ordonnance.",
            f"{subj} dit ne plus prendre {le(name)} {freq}.",
        ])
        negated = True
        adherence = "nulle"
        if "jamais" in s:
            since_out = None
    elif style == 10:
        s = f"Prend {name} {dose} {freq} de façon irrégulière."
        since_out = None
        adherence = "partielle"
    else:
        s = f"{short} reçoit {name} {dose} {freq} {since}, bonne tolérance."

    ann = {
        "type": "Prise",
        "medication": name,
        "dose": dose,
        "frequency": freq,
        "posology": f"{dose} {freq}" if dose and freq else None,
        "since": since_out,
        "adherence": adherence,
        "negated": negated,
    }
    return s, ann


def make_interruption(rng: random.Random, med: dict, pat: dict) -> tuple[str, dict]:
    name = med["name"]
    date = rng.choice(DATES)
    pool = med["reasons"] * 2 + GENERIC_REASONS  # biais vers les motifs pharmacologiques
    reason: str | None = rng.choice(pool)
    subj = pat["subj"]
    negated = False
    initiative = "médecin"

    style = rng.randrange(11)
    if style == 0:
        s = f"Arrêt {du(name)} {date} pour {reason}."
    elif style == 1:
        s = f"{cap(name)} : arrêt {date} en raison de : {reason}."
    elif style == 2:
        s = f"{subj} a interrompu {le(name)} {date} ({reason})."
        initiative = "patient"
    elif style == 3:
        s = f"Stop {name} {date} - motif : {reason}."
    elif style == 4:
        s = f"Interruption {du(name)} {date} suite à : {reason}."
    elif style == 5:
        s = f"Suspension {du(name)} {date}."
        reason = None
    elif style == 6:
        s = f"A arrêté de {pat['self']} {le(name)} {date}, motif non précisé."
        reason = None
        initiative = "patient"
    elif style == 7:
        s = f"Arrêt {du(name)} {date} à l'initiative du patient pour {reason}."
        initiative = "patient"
    elif style == 8:
        s = f"Arrêt définitif {du(name)} devant : {reason}."
        date = None
    elif style == 9:
        # Négation : pas d'interruption
        s = rng.choice([
            f"Pas d'arrêt {du(name)} malgré {reason}.",
            f"Poursuite {du(name)} sans interruption.",
            f"Pas d'interruption {du(name)} depuis la dernière consultation.",
        ])
        negated = True
        if "malgré" not in s:
            reason = None
        date = None
    else:
        s = f"Fenêtre thérapeutique {du(name)} {date} pour {reason}."

    if reason in PATIENT_REASONS:
        initiative = "patient"

    ann = {
        "type": "Interruption",
        "medication": name,
        "date": date,
        "reason": reason,
        "initiative": initiative,
        "negated": negated,
    }
    return s, ann


EVENT_MAKERS = {
    "Prescription": make_prescription,
    "Prise": make_prise,
    "Interruption": make_interruption,
}


# ---------------------------------------------------------------------------
# Construction d'un échantillon
# ---------------------------------------------------------------------------

def _plan_events(rng: random.Random, primary: str) -> list[tuple[str, int]]:
    """Retourne une liste (type d'événement, index du médicament dans le texte)."""
    scenario = rng.random()
    if scenario < 0.40:
        return [(primary, 0)]
    if scenario < 0.60:
        # Relais thérapeutique : arrêt d'un médicament, prescription d'un autre
        return [("Prise", 0), ("Interruption", 0), ("Prescription", 1)]
    if scenario < 0.75:
        # Traitement habituel + arrêt du même médicament
        return [("Prise", 0), ("Interruption", 0)]
    if scenario < 0.90:
        # Prescription + autre traitement en cours
        return [(primary, 0), ("Prise", 1)] if primary != "Prise" else [("Prise", 0), ("Prescription", 1)]
    # Reprise après arrêt
    return [("Interruption", 0), ("Prescription", 0)]


def build_sample(rng: random.Random, idx: int) -> dict:
    primary = ("Prescription", "Prise", "Interruption")[idx % 3]  # équilibrage des types
    plan = _plan_events(rng, primary)
    n_meds = max(m for _, m in plan) + 1
    meds = rng.sample(MEDICATIONS, n_meds)
    pat = rng.choice(PATIENTS)

    age_intro = pat["age_tpl"].format(age=rng.randint(18, 92))
    context = agree(rng.choice(CONTEXT_TPL).format(age_intro=age_intro,
                                                  indication=meds[0]["indication"]), pat["g"])

    sentences: list[tuple[str, dict | None]] = [(context, None)]
    for ev_type, m in plan:
        sent, ann = EVENT_MAKERS[ev_type](rng, meds[m], pat)
        sentences.append((cap(sent), ann))
    closing = rng.choice(CLOSING)
    if closing:
        sentences.append((closing, None))

    # Assemblage + calcul des offsets (utile pour l'évaluation au niveau span)
    text = ""
    annotations: list[dict] = []
    for sent, ann in sentences:
        if text:
            text += " "
        start = len(text)
        text += sent
        if ann is None:
            continue
        ann["evidence"] = {"start": start, "end": start + len(sent), "text": sent}
        pos = sent.lower().find(ann["medication"].lower())
        if pos >= 0:
            ann["medication_span"] = {"start": start + pos, "end": start + pos + len(ann["medication"])}
        annotations.append(ann)

    return {"id": f"synth_{idx:04d}", "text": text, "annotations": annotations}


def generate_samples(n: int = 120, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    return [build_sample(rng, i) for i in range(n)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=120, help="nombre d'échantillons (défaut : 120)")
    parser.add_argument("--seed", type=int, default=42, help="graine aléatoire (défaut : 42)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="fichier JSON de sortie")
    args = parser.parse_args()

    samples = generate_samples(args.n, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    counts: dict[str, int] = {}
    for s in samples:
        for a in s["annotations"]:
            counts[a["type"]] = counts.get(a["type"], 0) + 1
    print(f"{len(samples)} échantillons générés -> {args.output}")
    print("   Événements : " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
