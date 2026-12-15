"""Extracteur LLM local via Ollama.

Prompt few-shot en français + sortie JSON contrainte par schéma (structured
outputs d'Ollama), au schéma d'annotation 2.1 (docs/annotation_guidelines.md).
Le module reste importable et utilisable sans Ollama : toute erreur (paquet
absent, serveur arrêté, modèle non téléchargé, JSON invalide, timeout) est
signalée une fois dans la console ; ``extract_with_llm`` renvoie alors ``[]``
et ``extract_with_llm_status`` renvoie aussi la nature de l'erreur.

Les exemples few-shot utilisent volontairement des formulations absentes des
gabarits du générateur synthétique, pour limiter la fuite vers le corpus évalué.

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
GENERATION_OPTIONS = {"temperature": 0, "seed": 42}

TYPE_FIELDS: Dict[str, Tuple[str, ...]] = {
    "Prescription": ("dose", "quantity", "frequency", "duration"),
    "Prise": ("dose", "quantity", "frequency", "date", "since", "adherence", "regimen_basis"),
    "Interruption": ("date", "reason", "initiative"),
}
ADHERENCE_VALUES = ("bonne", "partielle", "nulle")
INITIATIVE_VALUES = ("patient", "médecin")
REGIMEN_BASIS_VALUES = ("prescribed", "reported_actual")
_ALL_FIELDS = ("dose", "quantity", "frequency", "duration", "date", "since",
               "adherence", "regimen_basis", "reason", "initiative")

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """Tu es un assistant d'extraction d'information médicale.
À partir d'un compte-rendu clinique en français, extrais les événements médicamenteux RÉELLEMENT rapportés.

Types d'événements :
- "Prescription" : un médicament est prescrit, introduit, débuté ou mis en relais.
  Si le médecin décide de ne pas prescrire, c'est une Prescription avec negated = true.
- "Prise" : le patient prend, a pris ou est sous un médicament, ou ne le prend pas.
  Si le patient refuse de prendre un médicament prescrit, ou oublie une prise, c'est une Prise avec negated = true.
- "Interruption" : arrêt, interruption, suspension, stop ou fenêtre thérapeutique d'un médicament.

Règles :
- Un événement par médicament et par action. Ignore les phrases sans médicament.
- N'extrais PAS les événements seulement envisagés ou conditionnels ("à discuter", "pourra être envisagé", "si récidive"),
  ni un traitement seulement proposé puis refusé : aucune prescription n'a été réalisée.
- "medication" : nom du médicament tel qu'écrit (sans la dose).
- Recopie les valeurs telles qu'elles apparaissent dans le texte. Mets null pour toute information absente. N'invente rien.
- "dose" : dosage unitaire ("5 mg", "20 UI"). "quantity" : nombre d'unités ("2 cp", "1 comprimé").
- "frequency" : rythme ("2x/j", "le soir", "si douleur"). "duration" : durée prescrite ("pendant 7 jours", "x 10j").
- "date" : moment ponctuel ("hier", "ce matin", "le 12/03"). "since" : ancienneté d'une prise en cours ("depuis 2 ans").
- "negated" : true si le texte dit que l'événement n'a pas eu lieu ("pas de prescription", "ne prend pas", "pas d'arrêt", "sans interruption"), false sinon.
- "adherence" (Prise) : "bonne" ou "partielle" UNIQUEMENT si le texte énonce l'observance ("prend bien", "oublis fréquents", "de façon irrégulière").
  "nulle" UNIQUEMENT si le texte documente une absence complète de prise d'un traitement attendu sur une période ("n'a jamais pris malgré l'ordonnance", "ne prend pas son traitement depuis 3 mois").
  Sinon null : être sous traitement, le tolérer, oublier une prise, refuser sans période précisée ou ne plus prendre un médicament ne suffit pas.
- "regimen_basis" (Prise) : "prescribed" si la dose ou la fréquence citée est la posologie prescrite ou théorique ("en théorie", "malgré l'ordonnance") ;
  "reported_actual" si elle décrit ce que le patient prend ou a réellement pris ("prend", "a pris", "dernière prise") ; sinon null.
- "initiative" (Interruption) : "patient" ou "médecin" UNIQUEMENT si le texte identifie qui a décidé l'arrêt ("de lui-même", "à l'initiative du patient", "nous arrêtons", "par le cardiologue").
  Sinon null : ne déduis l'initiative ni du motif (oubli, coût, voyage, rupture de stock), ni de "le patient a interrompu", ni d'une fenêtre thérapeutique.
- Interruption niée ("pas d'arrêt malgré …") : "reason" et "initiative" valent null, le contexte clinique n'est pas un motif d'arrêt.
- "evidence" : la phrase du texte qui contient l'événement, recopiée mot pour mot.

Réponds uniquement avec un objet JSON de la forme {"events": [...]}."""


def _ex(ev_type: str, medication: str, evidence: str, negated: bool = False, **fields: Any) -> Dict:
    event: Dict[str, Any] = {"type": ev_type, "medication": medication}
    event.update({f: fields.get(f) for f in _ALL_FIELDS})
    event.update({"negated": negated, "evidence": evidence})
    return event


FEW_SHOT: List[Tuple[str, Dict[str, Any]]] = [
    (
        "Patiente de 71 ans. Elle est traitée par losartan 50 mg une fois par jour depuis 2018 "
        "et le prend scrupuleusement. Le losartan a été stoppé par le cardiologue le 3 mai pour "
        "hyperkaliémie. Nous instaurons l'indapamide 1,5 mg le matin pendant 3 mois.",
        {"events": [
            _ex("Prise", "losartan",
                "Elle est traitée par losartan 50 mg une fois par jour depuis 2018 et le prend scrupuleusement.",
                dose="50 mg", frequency="une fois par jour", since="depuis 2018", adherence="bonne",
                regimen_basis="reported_actual"),
            _ex("Interruption", "losartan",
                "Le losartan a été stoppé par le cardiologue le 3 mai pour hyperkaliémie.",
                date="le 3 mai", reason="hyperkaliémie", initiative="médecin"),
            _ex("Prescription", "indapamide",
                "Nous instaurons l'indapamide 1,5 mg le matin pendant 3 mois.",
                dose="1,5 mg", frequency="le matin", duration="pendant 3 mois"),
        ]},
    ),
    (
        "Homme de 49 ans. Il a avalé 3 gélules de prégabaline 75 mg avant-hier. "
        "Il ne prend plus son escitalopram. Un traitement par colchicine pourrait être proposé "
        "en cas de récidive. Le traitement par allopurinol est maintenu malgré le prurit, sans arrêt.",
        {"events": [
            _ex("Prise", "prégabaline", "Il a avalé 3 gélules de prégabaline 75 mg avant-hier.",
                dose="75 mg", quantity="3 gélules", date="avant-hier", regimen_basis="reported_actual"),
            _ex("Prise", "escitalopram", "Il ne prend plus son escitalopram.", negated=True),
            _ex("Interruption", "allopurinol",
                "Le traitement par allopurinol est maintenu malgré le prurit, sans arrêt.",
                negated=True),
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
                    "quantity": _NULLABLE_STR,
                    "frequency": _NULLABLE_STR,
                    "duration": _NULLABLE_STR,
                    "date": _NULLABLE_STR,
                    "since": _NULLABLE_STR,
                    "adherence": {"type": ["string", "null"], "enum": [*ADHERENCE_VALUES, None]},
                    "regimen_basis": {"type": ["string", "null"], "enum": [*REGIMEN_BASIS_VALUES, None]},
                    "reason": _NULLABLE_STR,
                    "initiative": {"type": ["string", "null"], "enum": [*INITIATIVE_VALUES, None]},
                    "negated": {"type": ["boolean", "null"]},
                    "evidence": _NULLABLE_STR,
                },
                # Tous requis (null autorisé) : sinon le décodage contraint
                # d'Ollama tend à omettre les champs optionnels.
                "required": ["type", "medication", *_ALL_FIELDS, "negated", "evidence"],
            },
        }
    },
    "required": ["events"],
}

_TYPE_ALIASES = {
    "prescription": "Prescription", "prescrit": "Prescription", "introduction": "Prescription",
    "prise": "Prise", "administration": "Prise", "intake": "Prise",
    "interruption": "Interruption", "arrêt": "Interruption", "arret": "Interruption",
    "stop": "Interruption", "suspension": "Interruption",
}
_ADHERENCE_ALIASES = {"bonne": "bonne", "partielle": "partielle", "nulle": "nulle"}
_REGIMEN_ALIASES = {"prescribed": "prescribed", "reported_actual": "reported_actual"}
_INITIATIVE_ALIASES = {"patient": "patient", "patiente": "patient",
                       "médecin": "médecin", "medecin": "médecin"}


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


def get_ollama_info(model: str, host: str = DEFAULT_HOST) -> Dict[str, Any]:
    """Métadonnées du modèle pour la traçabilité (digest, taille, quantification...).

    Ne lève pas d'exception : renvoie ``{"error": ...}`` en cas d'échec.
    """
    info: Dict[str, Any] = {"model": model, "host": host, "options": GENERATION_OPTIONS}
    try:
        client = _client(host, timeout=5.0)
        for m in client.list().models:
            if m.model in {model, f"{model}:latest"}:
                info["digest"] = m.digest
                info["size_bytes"] = m.size
                info["modified_at"] = str(m.modified_at) if m.modified_at else None
                details = getattr(m, "details", None)
                if details is not None:
                    info["parameter_size"] = getattr(details, "parameter_size", None)
                    info["quantization_level"] = getattr(details, "quantization_level", None)
                    info["family"] = getattr(details, "family", None)
        try:
            import ollama
            info["ollama_python"] = getattr(ollama, "__version__", None)
        except Exception:
            pass
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


# ---------------------------------------------------------------------------
# Parsing et normalisation de la réponse
# ---------------------------------------------------------------------------

def _parse_json(raw: str) -> Optional[Any]:
    """Parse la réponse ; tolère les balises ```json, <think> et le texte autour."""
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


def _to_bool(value: Any) -> Optional[bool]:
    """Booléen ; None si inconnu (distinct de False à l'évaluation)."""
    if value is None or isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"true", "vrai", "oui", "1", "yes"}:
        return True
    if s in {"false", "faux", "non", "0", "no"}:
        return False
    return None


def _categorical(value: Any, aliases: Dict[str, str]) -> Optional[str]:
    s = _clean_str(value)
    return aliases.get(s.lower()) if s else None


def _normalize_event(raw: Dict[str, Any], text: str) -> Optional[Dict]:
    """Valide un événement brut du LLM et l'aligne sur le schéma v2."""
    ev_type = _TYPE_ALIASES.get(str(raw.get("type", "")).strip().lower())
    if ev_type is None:
        return None
    medication = _clean_str(raw.get("medication"))
    event: Dict[str, Any] = {"type": ev_type, "medication": medication}
    for field in TYPE_FIELDS[ev_type]:
        if field == "adherence":
            event[field] = _categorical(raw.get(field), _ADHERENCE_ALIASES)
        elif field == "initiative":
            event[field] = _categorical(raw.get(field), _INITIATIVE_ALIASES)
        elif field == "regimen_basis":
            event[field] = _categorical(raw.get(field), _REGIMEN_ALIASES)
        else:
            event[field] = _clean_str(raw.get(field))
    event["negated"] = _to_bool(raw.get("negated"))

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

def extract_with_llm_status(text: str, model: str = "mistral", host: str = DEFAULT_HOST,
                            timeout: float = DEFAULT_TIMEOUT) -> Tuple[List[Dict], Optional[str]]:
    """Comme ``extract_with_llm`` mais renvoie aussi l'erreur éventuelle.

    Returns:
        ``(événements, None)`` si l'appel a abouti (liste éventuellement vide),
        ``([], code_erreur)`` sinon : ``import``, ``model_not_found``,
        ``response_error``, ``connection``, ``call_failed`` ou ``invalid_json``.
    """
    if not text or not text.strip():
        return [], None
    try:
        client = _client(host, timeout)
    except ImportError:
        _warn("Paquet Python 'ollama' introuvable : extraction LLM désactivée (pip install ollama).")
        return [], "import"

    import ollama

    kwargs: Dict[str, Any] = dict(
        model=model,
        messages=build_messages(text),
        format=OUTPUT_SCHEMA,
        options=dict(GENERATION_OPTIONS),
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
            return [], "model_not_found"
        _warn(f"Erreur Ollama ({exc.status_code}) : {exc.error}")
        return [], "response_error"
    except ConnectionError:
        _warn(f"Serveur Ollama injoignable sur {host}. Lancez-le avec : ollama serve")
        return [], "connection"
    except Exception as exc:  # timeout httpx, erreur réseau, etc.
        _warn(f"Appel Ollama échoué ({type(exc).__name__}) : {exc}")
        return [], "call_failed"

    raw = response.message.content or ""
    events = parse_llm_output(raw, text)
    if events is None:
        _warn(f"Réponse JSON invalide du modèle '{model}' (texte ignoré). Début : {raw[:120]!r}")
        return [], "invalid_json"
    return events, None


def extract_with_llm(text: str, model: str = "mistral", host: str = DEFAULT_HOST,
                     timeout: float = DEFAULT_TIMEOUT) -> List[Dict]:
    """Extraction structurée via prompt few-shot sur un modèle Ollama local.

    Ne lève jamais d'exception : en cas de problème, affiche un message clair
    sur stderr (une seule fois par type d'erreur) et renvoie ``[]``.
    """
    return extract_with_llm_status(text, model, host, timeout)[0]
