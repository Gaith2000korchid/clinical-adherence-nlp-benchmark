"""Extracteur LLM : parsing JSON, normalisation et erreurs techniques simulées (sans Ollama)."""

import json
from types import SimpleNamespace

import pytest

from adherence_extraction import llm_extractor as llm

TEXT = "A pris 2 cp de ramipril 5 mg hier. Arrêt du Kardégic hier pour épistaxis."


def raw_event(**kw):
    base = {"type": "Prise", "medication": "ramipril", "dose": "5 mg", "quantity": "2 cp",
            "frequency": None, "duration": None, "date": "hier", "since": None,
            "adherence": None, "reason": None, "initiative": None, "negated": False,
            "evidence": "A pris 2 cp de ramipril 5 mg hier."}
    base.update(kw)
    return base


def test_parse_plain_json():
    evs = llm.parse_llm_output(json.dumps({"events": [raw_event()]}), TEXT)
    assert len(evs) == 1
    e = evs[0]
    assert (e["quantity"], e["dose"], e["date"], e["frequency"]) == ("2 cp", "5 mg", "hier", None)
    assert "posology" not in e and "duration" not in e  # champs hors type écartés
    assert e["evidence"]["start"] == 0
    assert TEXT[e["medication_span"]["start"]:e["medication_span"]["end"]] == "ramipril"


@pytest.mark.parametrize("wrap", [
    "```json\n{}\n```", "Voici le résultat : {} Fin.", "<think>blabla</think>{}",
])
def test_parse_wrapped_json(wrap):
    payload = json.dumps({"events": [raw_event()]})
    assert len(llm.parse_llm_output(wrap.replace("{}", payload), TEXT)) == 1


def test_parse_bare_list():
    assert len(llm.parse_llm_output(json.dumps([raw_event()]), TEXT)) == 1


@pytest.mark.parametrize("raw", ["", "pas du JSON", "{\"events\": [", "42"])
def test_parse_invalid(raw):
    assert llm.parse_llm_output(raw, TEXT) is None


def test_unknown_type_dropped_and_aliases():
    raw = json.dumps({"events": [raw_event(type="Bidule"), raw_event(type="arrêt", medication="Kardégic")]})
    evs = llm.parse_llm_output(raw, TEXT)
    assert [e["type"] for e in evs] == ["Interruption"]


def test_categorical_validation():
    e = llm._normalize_event(raw_event(adherence="Excellente"), TEXT)
    assert e["adherence"] is None
    e = llm._normalize_event(raw_event(type="Interruption", initiative="Medecin"), TEXT)
    assert e["initiative"] == "médecin"


@pytest.mark.parametrize("value,expected", [
    (True, True), (False, False), (None, None), ("true", True), ("non", False), ("peut-être", None),
])
def test_negation_unknown_kept_as_none(value, expected):
    assert llm._normalize_event(raw_event(negated=value), TEXT)["negated"] is expected


def test_evidence_not_found_in_text():
    e = llm._normalize_event(raw_event(evidence="phrase inventée"), TEXT)
    assert e["evidence"]["start"] is None


def test_schema_and_prompt():
    props = llm.OUTPUT_SCHEMA["properties"]["events"]["items"]["properties"]
    assert "quantity" in props and "posology" not in props
    assert None in props["adherence"]["enum"] and None in props["initiative"]["enum"]
    assert "null" in props["negated"]["type"]
    msgs = llm.build_messages("xyz")
    assert msgs[0]["role"] == "system" and msgs[-1]["content"].endswith("xyz")
    for _, out in llm.FEW_SHOT:  # exemples few-shot cohérents avec le schéma
        for ev in out["events"]:
            assert set(props) == set(ev)


# --------------------------- erreurs simulées ------------------------------

ollama = pytest.importorskip("ollama")


class FakeClient:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        b = self.behaviour
        if isinstance(b, Exception):
            raise b
        if callable(b):
            return b(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=b))


@pytest.fixture
def fake(monkeypatch):
    def install(behaviour):
        client = FakeClient(behaviour)
        monkeypatch.setattr(llm, "_client", lambda host, timeout: client)
        llm._reported.clear()
        return client
    return install


def test_success(fake):
    client = fake(json.dumps({"events": [raw_event()]}))
    evs, err = llm.extract_with_llm_status(TEXT, model="m")
    assert err is None and len(evs) == 1
    assert client.calls[0]["options"]["temperature"] == 0
    assert client.calls[0]["format"] is llm.OUTPUT_SCHEMA


def test_empty_text_no_call(fake):
    client = fake("{}")
    assert llm.extract_with_llm_status("  ") == ([], None)
    assert client.calls == []


@pytest.mark.parametrize("behaviour,code", [
    (ollama.ResponseError("model not found", 404), "model_not_found"),
    (ollama.ResponseError("boom", 500), "response_error"),
    (ConnectionError("refused"), "connection"),
    (TimeoutError("timeout"), "call_failed"),
    ("ceci n'est pas du JSON", "invalid_json"),
])
def test_technical_errors(fake, behaviour, code, capsys):
    fake(behaviour)
    evs, err = llm.extract_with_llm_status(TEXT, model="m")
    assert evs == [] and err == code
    assert llm.extract_with_llm(TEXT, model="m") == []
    assert "[llm_extractor]" in capsys.readouterr().err


def test_think_retry(fake):
    def behaviour(kwargs):
        if "think" in kwargs:
            raise ollama.ResponseError("model does not support thinking", 400)
        return SimpleNamespace(message=SimpleNamespace(content=json.dumps({"events": []})))
    client = fake(behaviour)
    assert llm.extract_with_llm_status(TEXT) == ([], None)
    assert len(client.calls) == 2


def test_missing_package(monkeypatch):
    def boom(host, timeout):
        raise ImportError
    monkeypatch.setattr(llm, "_client", boom)
    assert llm.extract_with_llm_status(TEXT) == ([], "import")
    ok, msg = llm.check_ollama("m")
    assert not ok and "pip install ollama" in msg


def test_check_ollama_unreachable(monkeypatch):
    class Down:
        def list(self):
            raise ConnectionError
    monkeypatch.setattr(llm, "_client", lambda host, timeout: Down())
    ok, msg = llm.check_ollama("m")
    assert not ok and "injoignable" in msg
