"""Extracteur LLM local via Ollama.

Prompt few-shot en français + sortie JSON contrainte par schéma (structured
outputs d'Ollama). Le module reste importable et utilisable sans Ollama :
toute erreur (paquet absent, serveur arrêté, modèle non téléchargé, JSON
invalide, timeout) est signalée une fois dans la console et
``extract_with_llm`` renvoie ``[]``.

Hôte : variable d'environnement ``OLLAMA_HOST`` (défaut http://localhost:11434).
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

EVENT_TYPES = ("Prescription", "Prise", "Interruption")
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_TIMEOUT = 120.0  # secondes par requête

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Tu es un assistant d'extraction d'information médicale.
À partir d'un compte-rendu clinique en français, extrais TOUS les événements d'observance médicamenteuse.

Types d'événements :
- "Prescription" : le médecin prescrit, introduit, débute ou remplace un médicament (Rx, mise sous, ordonnance, on débute...).
- "Prise" : le patient prend / a pris / est sous un médicament, ou ne le prend pas, ou l'oublie.
- "Interruption" : arrêt, interruption, suspension, stop ou fenêtre thérapeutique d'un médicament.

Règles :
- Un événement par médicament et par action. Ignore les phrases sans médicament (contexte, examen, suivi).
- "medication" : nom du médicament tel qu'écrit dans le texte (sans la dose).
- Recopie les valeurs telles qu'elles apparaissent dans le texte (abréviations comprises : "3x/j", "cp", "x 7j").
- Mets null pour toute information absente du texte. N'invente rien.
- "negated" : true si l'événement est nié ("pas de prescription", "ne prend pas", "n'a jamais pris", "pas d'arrêt", "sans interruption"), sinon false.
- "adherence" (Prise uniquement) : "bonne", "partielle" (oublis, irrégulier), "nulle" (ne prend pas) ou "prise effective" (a pris, dernière prise).
- "initiative" (Interruption uniquement) : "patient" si l'arrêt vient du patient (de lui-même, à son initiative, oubli, coût...), sinon "médecin".
- "evidence" : la phrase du texte qui contient l'événement, recopiée mot pour mot.

Réponds uniquement avec un objet JSON de la forme {"events": [...]}."""

FEW_SHOT: List[Tuple[str, Dict[str, Any]]] = [
    (
        "Patient de 67 ans, suivi pour une HTA. Pt sous ramipril 5 mg 1x/j depuis 2 ans. "
        "Arrêt du ramipril il y a une semaine pour toux sèche. "
        "Rx : amlodipine 5 mg le soir x 1 mois. Contrôle dans 1 mois.",
        {"events": [
            {"type": "Prise", "medication": "ramipril", "dose": "5 mg", "frequency": "1x/j",
             "duration": None, "since": "depuis 2 ans", "adherence": "bonne", "date": None,
             "reason": None, "initiative": None, "negated": False,
             "evidence": "Pt sous ramipril 5 mg 1x/j depuis 2 ans."},
            {"type": "Interruption", "medication": "ramipril", "dose": None, "frequency": None,
             "duration": None, "since": None, "adherence": None, "date": "il y a une semaine",
             "reason": "toux sèche", "initiative": "médecin", "negated": False,
             "evidence": "Arrêt du ramipril il y a une semaine pour toux sèche."},
            {"type": "Prescription", "medication": "amlodipine", "dose": "5 mg",
             "frequency": "le soir", "duration": "x 1 mois", "since": None, "adherence": None,
             "date": None, "reason": None, "initiative": None, "negated": False,
             "evidence": "Rx : amlodipine 5 mg le soir x 1 mois."},
        ]},
    ),
    (
        "Femme de 58 ans, vue en consultation pour un diabète de type 2. "
        "Oublis fréquents de metformine (environ 3 prises manquées par semaine), 850 mg 2x/j en théorie. "
        "Pas de prescription d'insuline ce jour, avis spécialisé attendu. "
        "A arrêté d'elle-même l'atorvastatine le 12/03, motif non précisé.",
        {"events": [
            {"type": "Prise", "medication": "metformine", "dose": "850 mg", "frequency": "2x/j",
             "duration": None, "since": None, "adherence": "partielle", "date": None,
             "reason": None, "initiative": None, "negated": False,
             "evidence": "Oublis fréquents de metformine (environ 3 prises manquées par semaine), "
                         "850 mg 2x/j en théorie."},
            {"type": "Prescription", "medication": "insuline", "dose": None, "frequency": None,
             "duration": None, "since": None, "adherence": None, "date": None, "reason": None,
             "initiative": None, "negated": True,
             "evidence": "Pas de prescription d'insuline ce jour, avis spécialisé attendu."},
            {"type": "Interruption", "medication": "atorvastatine", "dose": None,
             "frequency": None, "duration": None, "since": None, "adherence": None,
             "date": "le 12/03", "reason": None, "initiative": "patient", "negated": False,
             "evidence": "A arrêté d'elle-même l'atorvastatine le 12/03, motif non précisé."},
        ]},
    ),
]

_NULLABLE_STR = {"type": ["string", "null"]}
OUTPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": list(EVENT_TYPES)},
                    "medication": _NULLABLE_STR,
                    "dose": _NULLABLE_STR,
                    "frequency": _NULLABLE_STR,
                    "duration": _NULLABLE_STR,
                    "since": _NULLABLE_STR,
                    "adherence": _NULLABLE_STR,
                    "date": _NULLABLE_STR,
                    "reason": _NULLABLE_STR,
                    "initiative": _NULLABLE_STR,
                    "negated": {"type": "boolean"},
                    "evidence": _NULLABLE_STR,
                },
                # Tous requis (null autorisé) : sinon le décodage contraint
                # d'Ollama tend à omettre les champs optionnels.
                "required": ["type", "medication", "dose", "frequency", "duration", "since",
                             "adherence", "date", "reason", "initiative", "negated", "evidence"],
            },
        }
    },
    "required": ["events"],
}

# Champs conservés par type (alignés sur les annotations du générateur)
_FIELDS_BY_TYPE = {
    "Prescription": ("dose", "frequency", "posology", "duration"),
    "Prise": ("dose", "frequency", "posology", "since", "adherence"),
    "Interruption": ("date", "reason", "initiative"),
}

_TYPE_ALIASES = {
    "prescription": "Prescription", "prescrit": "Prescription", "introduction": "Prescription",
    "prise": "Prise", "administration": "Prise", "intake": "Prise",
    "interruption": "Interruption", "arrêt": "Interruption", "arret": "Interruption",
    "stop": "Interruption", "suspension": "Interruption",
}


def build_messages(text: str) -> List[Dict[str, str]]:
    """Construit la conversation : consignes, exemples few-shot, texte à traiter."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_text, example_out in FEW_SHOT:
        messages.append({"role": "user", "content": f"Texte : {example_text}"})
        messages.append({"role": "assistant", "content": json.dumps(example_out, ensure_ascii=False)})
    messages.append({"role": "user", "content": f"Texte : {text}"})
    return messages


# ---------------------------------------------------------------------------
# Gestion des erreurs : un message clair, affiché une seule fois
# ---------------------------------------------------------------------------

_reported: set[str] = set()


def _warn(msg: str) -> None:
    if msg not in _reported:
        _reported.add(msg)
        print(f"[llm_extractor] {msg}", file=sys.stderr)


def _client(host: str, timeout: float):
    import ollama  # import paresseux : le module reste importable sans le paquet

    return ollama.Client(host=host, timeout=timeout)


def check_ollama(model: str = "mistral", host: str = DEFAULT_HOST) -> Tuple[bool, str]:
    """Vérifie que le paquet, le serveur et le modèle sont disponibles.

    Returns:
        ``(True, "")`` si tout est prêt, sinon ``(False, message explicatif)``.
    """
    try:
        client = _client(host, timeout=5.0)
    except ImportError:
        return False, "Paquet Python 'ollama' introuvable. Installez-le : pip install ollama"
    try:
        listing = client.list()
    except Exception as exc:  # ConnectionError, httpx.ConnectError, timeout...
        return False, (f"Serveur Ollama injoignable sur {host} ({type(exc).__name__}). "
                       "Lancez-le avec : ollama serve")
    names = {m.model for m in listing.models if m.model}
    wanted = {model, f"{model}:latest"} if ":" not in model else {model}
    if not names & wanted:
        available = ", ".join(sorted(names)) or "aucun"
        return False, (f"Modèle '{model}' non disponible localement. "
                       f"Téléchargez-le : ollama pull {model} (modèles présents : {available})")
    return True, ""


# ---------------------------------------------------------------------------
# Parsing et normalisation de la réponse
# ---------------------------------------------------------------------------

def _parse_json(raw: str) -> Optional[Any]:
    """Parse la réponse ; tolère les balises ```json et le texte autour."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = raw.find(open_c), raw.rfind(close_c)
        if 0 <= start < end:
            try:
                return json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


def _clean_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    return None if s.lower() in {"", "null", "none", "n/a", "nan"} else s


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "vrai", "oui", "1", "yes"}


def _normalize_event(raw: Dict[str, Any], text: str) -> Optional[Dict]:
    """Valide un événement brut du LLM et l'aligne sur le schéma du benchmark."""
    ev_type = _TYPE_ALIASES.get(str(raw.get("type", "")).strip().lower())
    if ev_type is None:
        return None
    medication = _clean_str(raw.get("medication"))
    event: Dict[str, Any] = {"type": ev_type, "medication": medication}

    dose, freq = _clean_str(raw.get("dose")), _clean_str(raw.get("frequency"))
    values = {
        "dose": dose,
        "frequency": freq,
        "posology": f"{dose} {freq}" if dose and freq else None,
        "duration": _clean_str(raw.get("duration")),
        "since": _clean_str(raw.get("since")),
        "adherence": _clean_str(raw.get("adherence")),
        "date": _clean_str(raw.get("date")),
        "reason": _clean_str(raw.get("reason")),
        "initiative": _clean_str(raw.get("initiative")),
    }
    for field in _FIELDS_BY_TYPE[ev_type]:
        event[field] = values[field]
    event["negated"] = _to_bool(raw.get("negated", False))

    # Ancrage dans le texte quand la citation est retrouvée telle quelle
    evidence = _clean_str(raw.get("evidence"))
    if evidence:
        pos = text.find(evidence)
        event["evidence"] = ({"start": pos, "end": pos + len(evidence), "text": evidence}
                             if pos >= 0 else {"start": None, "end": None, "text": evidence})
    if medication:
        pos = text.lower().find(medication.lower())
        if pos >= 0:
            event["medication_span"] = {"start": pos, "end": pos + len(medication)}
    return event


def parse_llm_output(raw: str, text: str) -> Optional[List[Dict]]:
    """Convertit la réponse brute en liste d'événements ; ``None`` si illisible."""
    data = _parse_json(raw)
    if isinstance(data, dict):
        data = data.get("events", [])
    if not isinstance(data, list):
        return None
    events = [_normalize_event(item, text) for item in data if isinstance(item, dict)]
    return [e for e in events if e is not None]


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------

def extract_with_llm(text: str, model: str = "mistral", host: str = DEFAULT_HOST,
                     timeout: float = DEFAULT_TIMEOUT) -> List[Dict]:
    """Extraction structurée via prompt few-shot sur un modèle Ollama local.

    Ne lève jamais d'exception : en cas de problème, affiche un message clair
    sur stderr (une seule fois par type d'erreur) et renvoie ``[]``.
    """
    if not text or not text.strip():
        return []
    try:
        client = _client(host, timeout)
    except ImportError:
        _warn("Paquet Python 'ollama' introuvable : extraction LLM désactivée (pip install ollama).")
        return []

    import ollama

    kwargs: Dict[str, Any] = dict(
        model=model,
        messages=build_messages(text),
        format=OUTPUT_SCHEMA,
        options={"temperature": 0, "seed": 42},
    )
    try:
        try:
            # Désactive le raisonnement des modèles « thinking » (plus rapide, JSON direct)
            response = client.chat(**kwargs, think=False)
        except ollama.ResponseError as exc:
            if "think" not in str(exc).lower():
                raise
            response = client.chat(**kwargs)  # modèle sans option de raisonnement
    except ollama.ResponseError as exc:
        if exc.status_code == 404:
            _warn(f"Modèle '{model}' introuvable sur le serveur Ollama. "
                  f"Téléchargez-le : ollama pull {model}")
        else:
            _warn(f"Erreur Ollama ({exc.status_code}) : {exc.error}")
        return []
    except ConnectionError:
        _warn(f"Serveur Ollama injoignable sur {host}. Lancez-le avec : ollama serve")
        return []
    except Exception as exc:  # timeout httpx, erreur réseau, etc.
        _warn(f"Appel Ollama échoué ({type(exc).__name__}) : {exc}")
        return []

    raw = response.message.content or ""
    events = parse_llm_output(raw, text)
    if events is None:
        _warn(f"Réponse JSON invalide du modèle '{model}' (texte ignoré). Début : {raw[:120]!r}")
        return []
    return events
