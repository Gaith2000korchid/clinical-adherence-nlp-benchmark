"""Générateur synthétique v2 : reproductibilité et cohérence annotations / texte."""

import json
import random
from collections import Counter
import subprocess
import sys

import pytest

import generate_synthetic_data as gen

SEEDS = [0, 1, 7, 42, 123]


@pytest.fixture(scope="module")
def corpora():
    return {s: gen.generate_corpus(120, s) for s in SEEDS}


def test_reproducible_same_seed():
    a, b = gen.generate_corpus(50, 3), gen.generate_corpus(50, 3)
    assert json.dumps(a, ensure_ascii=False) == json.dumps(b, ensure_ascii=False)


def test_different_seeds_differ():
    a, b = gen.generate_corpus(30, 1), gen.generate_corpus(30, 2)
    assert [d["text"] for d in a["documents"]] != [d["text"] for d in b["documents"]]


def test_metadata(corpora):
    c = corpora[42]
    assert c["schema_version"] == gen.SCHEMA_VERSION == "2.1"
    assert c["synthetic"] is True
    assert c["seed"] == 42 and c["n_documents"] == 120 == len(c["documents"])
    ids = [d["id"] for d in c["documents"]]
    assert len(set(ids)) == len(ids)
    assert all(i.startswith("synth_v2_s42_") for i in ids)


def test_generate_samples_compat():
    assert gen.generate_samples(5, 9) == gen.generate_corpus(5, 9)["documents"]


def _all_annotations(corpora):
    for c in corpora.values():
        for d in c["documents"]:
            for a in d["annotations"]:
                yield d, a


def test_schema_fields_complete(corpora):
    for _, a in _all_annotations(corpora):
        expected = {"type", "medication", "negated", "evidence", "medication_span",
                    *gen.TYPE_FIELDS[a["type"]]}
        assert set(a) == expected, a
        assert "posology" not in a
        assert isinstance(a["negated"], bool)


def test_textual_attributes_are_substrings_of_evidence(corpora):
    for d, a in _all_annotations(corpora):
        ev = a["evidence"]["text"].lower()
        for f in gen.TYPE_FIELDS[a["type"]]:
            v = a[f]
            if v is not None and f not in gen.CATEGORICAL_FIELDS:
                assert v.lower() in ev, (f, v, ev)


def test_positions_valid(corpora):
    for d, a in _all_annotations(corpora):
        text = d["text"]
        e = a["evidence"]
        assert 0 <= e["start"] < e["end"] <= len(text)
        assert text[e["start"]:e["end"]] == e["text"]
        m = a["medication_span"]
        assert e["start"] <= m["start"] < m["end"] <= e["end"]
        assert text[m["start"]:m["end"]].lower() == a["medication"].lower()


def test_categorical_values(corpora):
    for _, a in _all_annotations(corpora):
        if a["type"] == "Prise":
            assert a["adherence"] in {None, *gen.ADHERENCE_VALUES}
        if a["type"] == "Interruption":
            assert a["initiative"] in {None, *gen.INITIATIVE_VALUES}


def test_no_default_good_adherence_or_doctor_initiative(corpora):
    prises = [a for _, a in _all_annotations(corpora) if a["type"] == "Prise"]
    stops = [a for _, a in _all_annotations(corpora) if a["type"] == "Interruption"]
    assert any(a["adherence"] is None for a in prises)
    assert any(a["initiative"] is None for a in stops)
    # « bonne » uniquement avec un indice explicite d'observance
    cues = ("prend bien", "prise régulière", "observance correcte")
    for a in prises:
        if a["adherence"] == "bonne":
            assert any(c in a["evidence"]["text"].lower() for c in cues), a["evidence"]["text"]
    # interruption niée : pas d'initiateur
    for a in stops:
        if a["negated"]:
            assert a["initiative"] is None


def test_intake_example_quantity_dose_date():
    """« A pris 2 cp de X 5 mg hier » : quantité, dose, date distinctes ; pas de fréquence."""
    found = False
    for seed in range(40):
        rng = random.Random(seed)
        for _ in range(40):
            s, anns = gen.make_prise(rng, gen.MEDICATIONS[3], gen.PATIENTS[0])
            if s.startswith("A pris"):
                a = anns[0]
                assert a["quantity"] and a["dose"] and a["date"]
                assert a["frequency"] is None and a["adherence"] is None
                found = True
    assert found


def test_hypothetical_distractors_not_annotated(corpora):
    n = 0
    for c in corpora.values():
        for d in c["documents"]:
            for sent in ("Discuter l'introduction", "pourra être envisagé", "à discuter lors"):
                if sent in d["text"]:
                    n += 1
                    start = d["text"].index(sent)
                    assert not any(a["evidence"]["start"] <= start < a["evidence"]["end"]
                                   for a in d["annotations"])
    assert n > 0


def test_multi_medication_sentences_present(corpora):
    multi = 0
    for c in corpora.values():
        for d in c["documents"]:
            starts = Counter(a["evidence"]["start"] for a in d["annotations"])
            multi += sum(1 for v in starts.values() if v >= 2)
    assert multi > 0


def test_check_and_locate_rejects_absent_attribute():
    ann = gen._ann("Prise", "ramipril", dose="10 mg")
    with pytest.raises(AssertionError):
        gen._check_and_locate("Prend ramipril 5 mg.", 0, ann)


def test_cli_writes_versioned_file(tmp_path):
    out = tmp_path / "c.json"
    subprocess.run([sys.executable, gen.__file__, "--n", "4", "--seed", "5", "--output", str(out)],
                   check=True, capture_output=True)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == "2.1" and len(data["documents"]) == 4


def test_generated_corpora_pass_validation(corpora):
    from adherence_extraction.corpus import validate_corpus
    for c in corpora.values():
        assert validate_corpus(c) == []


def test_type_fields_consistent_across_modules():
    from adherence_extraction import corpus, llm_extractor, nlp_extractor
    for mod in (corpus, llm_extractor, nlp_extractor):
        assert {k: tuple(v) for k, v in mod.TYPE_FIELDS.items()} == gen.TYPE_FIELDS
