"""Tests de clôture de la phase 1.

- générateur 2.1.1 : corrections linguistiques, correspondance un à un avec
  le générateur 2.1.0 archivé, reproductibilité du corpus archivé ;
- arbitrage 3 précisé : prise irrégulière et ``regimen_basis`` ;
- analyse indépendante de ``regimen_basis`` (matrice, P/R/F1, baseline null,
  populations appariées) ;
- contrôles avant publication : empreintes des résultats archivés, absence de
  chemins personnels dans les rapports.
"""

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

import generate_synthetic_data as gen
from adherence_extraction import llm_extractor as llm
from adherence_extraction.evaluation import classification_report, regimen_basis_analysis
from adherence_extraction.rules_extractor import extract_with_rules

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_21 = ROOT / "results" / "schema_2.1"
FEMININE = [m["name"] for m in gen.MEDICATIONS if m["g"] == "f"]
MASCULINE = [m["name"] for m in gen.MEDICATIONS if m["g"] == "m"]


def _load_module(path, name):
    """Charge un module archivé sans écrire de __pycache__ dans results/."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = previous
    return mod


def _texts(seeds=range(1, 6), n=120):
    return [d["text"] for s in seeds for d in gen.generate_corpus(n, s)["documents"]]


# ---------------------------------------------------------------------------
# Générateur 2.1.1
# ---------------------------------------------------------------------------

def test_generator_version_and_default_output():
    assert gen.SCHEMA_VERSION == "2.1" and gen.GENERATOR_VERSION == "2.1.1"
    assert gen.DEFAULT_OUTPUT.name == "synthetic_samples_schema2.1_gen2.1.1.json"
    assert all(m.get("g") in ("m", "f") for m in gen.MEDICATIONS)


@pytest.mark.parametrize("helper,med,expected", [
    ("le", "metformine", "la metformine"), ("le", "ramipril", "le ramipril"),
    ("le", "oméprazole", "l'oméprazole"), ("le", "insuline glargine", "l'insuline glargine"),
    ("le", "Kardégic", "le Kardégic"), ("du", "sertraline", "de la sertraline"),
    ("du", "tramadol", "du tramadol"), ("du", "amoxicilline", "de l'amoxicilline"),
    ("de", "elle-même", "d'elle-même"), ("de", "lui-même", "de lui-même"),
    ("de", "metformine", "de metformine"), ("de", "apixaban", "d'apixaban"),
])
def test_articles_and_elisions(helper, med, expected):
    assert getattr(gen, helper)(med) == expected


def test_agreement_helpers():
    assert gen.agree_med("prescrit", "lévothyroxine") == "prescrite"
    assert gen.agree_med("prescrit", "ramipril") == "prescrit"
    assert gen.plural("sachet", "3") == "sachets" and gen.plural("cp", "3") == "cp"
    assert gen.plural("sachet", "1") == "sachet"


def test_no_residual_grammar_errors():
    fem, masc = "|".join(map(re.escape, FEMININE)), "|".join(map(re.escape, MASCULINE))
    patterns = [
        rf"\b(le|du) ({fem})\b", rf"\b(la|de la) ({masc})\b",
        r"\bde [aâàeéèêiîoôuûy]", r"\b(le|la) [aâàeéèêiîoôuûy]",
        rf"\b({fem}) prescrit\b", r"\b[2-9] sachet\b", r"\(e\)",
    ]
    for text in _texts():
        for pat in patterns:
            assert not re.search(pat, text), (pat, text)


def test_one_to_one_correspondence_with_archived_generator_2_1_0():
    old = _load_module(ARCHIVE_21 / "source_snapshot" / "scripts" / "generate_synthetic_data.py", "gen_2_1_0")
    assert old.GENERATOR_VERSION == "2.1.0"
    strip = ("evidence", "medication_span")
    for seed in (42, 3):
        a, b = old.generate_corpus(60, seed), gen.generate_corpus(60, seed)
        for da, db in zip(a["documents"], b["documents"], strict=True):
            assert da["id"] == db["id"]
            for x, y in zip(da["annotations"], db["annotations"], strict=True):
                diff = {k for k in x if k not in strip and x[k] != y[k]}
                assert diff <= {"quantity"}, (x, y)
                if diff:
                    assert y["quantity"] == x["quantity"] + "s"


def test_archived_2_1_0_corpus_is_reproducible():
    """Le corpus archivé (générateur 2.1.0, écrit sous Windows en CRLF) se
    régénère à l'identique, fins de ligne mises à part."""
    old = _load_module(ARCHIVE_21 / "source_snapshot" / "scripts" / "generate_synthetic_data.py", "gen_2_1_0b")
    data = json.dumps(old.generate_corpus(120, 42), indent=2, ensure_ascii=False).encode("utf-8")
    assert data == (ARCHIVE_21 / "corpus_seed42.json").read_bytes().replace(b"\r\n", b"\n")


def test_generator_output_is_platform_independent(tmp_path):
    out = tmp_path / "c.json"
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_synthetic_data.py"), "--n", "3",
                    "--output", str(out)], check=True, capture_output=True)
    raw = out.read_bytes()
    assert b"\r\n" not in raw
    expected = json.dumps(gen.generate_corpus(3, 42), indent=2, ensure_ascii=False).encode("utf-8")
    assert raw == expected


# ---------------------------------------------------------------------------
# Arbitrage 3 précisé : prise irrégulière
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("Prend ramipril 5 mg 1x/j de façon irrégulière.", None),            # posologie et irrégularité mêlées
    ("A pris 2 cp de ramipril 5 mg hier malgré des oublis fréquents.", "reported_actual"),
    ("Dernière prise de ramipril 5 mg hier, prises irrégulières.", "reported_actual"),
    ("Oublis fréquents de ramipril, 5 mg 1x/j en théorie.", "prescribed"),
])
def test_irregular_intake_regimen_basis_rules(text, expected):
    evs = [e for e in extract_with_rules(text) if e["type"] == "Prise"]
    assert len(evs) == 1 and evs[0]["regimen_basis"] == expected


def test_prompt_states_irregular_intake_rule():
    assert "Une prise irrégulière n'impose pas null" in llm.SYSTEM_PROMPT
    assert "regimen_basis" not in llm.TYPE_FIELDS["Prescription"]


def test_regimen_basis_only_on_prise_in_corpus():
    for d in gen.generate_corpus(60, 7)["documents"]:
        for a in d["annotations"]:
            assert ("regimen_basis" in a) == (a["type"] == "Prise")


# ---------------------------------------------------------------------------
# Analyse indépendante de regimen_basis
# ---------------------------------------------------------------------------

def test_classification_report_values():
    pairs = [("null", "null"), ("null", "reported_actual"), ("prescribed", "prescribed"),
             ("reported_actual", "reported_actual")]
    r = classification_report(pairs)
    assert r["n"] == 4 and r["accuracy"] == 0.75
    assert r["confusion"]["null"] == {"null": 1, "prescribed": 0, "reported_actual": 1}
    pc = r["per_class"]
    assert pc["null"]["precision"] == 1.0 and pc["null"]["recall"] == 0.5
    assert pc["reported_actual"]["precision"] == 0.5 and pc["reported_actual"]["recall"] == 1.0
    assert r["macro_f1"] == pytest.approx((2 / 3 + 1.0 + 2 / 3) / 3)


def test_classification_report_excludes_undefined_classes():
    r = classification_report([("null", "null")])
    assert r["per_class"]["prescribed"]["f1"] is None and r["macro_f1"] == 1.0


def _prise(med, rb):
    return {"type": "Prise", "medication": med, "negated": False, "regimen_basis": rb}


def test_regimen_basis_analysis_populations_and_baseline():
    gold = [[_prise("ramipril", None), _prise("metformine", "prescribed")],
            [_prise("apixaban", "reported_actual"),
             {"type": "Prescription", "medication": "tramadol", "negated": False}]]
    a_preds = [[_prise("ramipril", None), _prise("metformine", "reported_actual")],
               [_prise("apixaban", "reported_actual")]]
    b_preds = [[_prise("ramipril", "reported_actual")], [_prise("warfarine", None)]]
    res = regimen_basis_analysis({"A": a_preds, "B": b_preds}, gold)
    assert res["n_reference_events"] == 3
    assert res["reference_distribution"] == {"null": 1, "prescribed": 1, "reported_actual": 1}
    a, b = res["extractors"]["A"], res["extractors"]["B"]
    assert (a["n_matched"], a["n_unmatched_reference"], a["n_unmatched_predicted"]) == (3, 0, 0)
    assert (b["n_matched"], b["n_unmatched_reference"], b["n_unmatched_predicted"]) == (1, 2, 1)
    assert a["report"]["accuracy"] == pytest.approx(2 / 3)
    assert a["baseline_null"]["accuracy"] == pytest.approx(1 / 3)
    assert a["delta_vs_baseline"]["accuracy"] == pytest.approx(1 / 3)
    assert b["report"]["accuracy"] == 0.0 and b["baseline_null"]["accuracy"] == 1.0
    common = res["common"]
    assert common["n"] == 1 and common["reference_distribution"]["null"] == 1
    assert common["extractors"]["A"]["report"]["accuracy"] == 1.0
    assert common["extractors"]["B"]["report"]["accuracy"] == 0.0
    assert res["baseline_null_all_references"]["accuracy"] == pytest.approx(1 / 3)


def test_analysis_script_merges_and_rejects(tmp_path):
    import analyze_regimen_basis as arb
    doc = {"id": "d1", "text": "t", "gold": [_prise("ramipril", None)],
           "predictions": {"R": [_prise("ramipril", None)]}}
    rep = {"corpus": {"sha256": "x"}, "extractors": {"R": {}}, "documents": [doc]}
    merged = arb.merge_reports([rep, rep])
    assert list(merged["predictions"]) == ["R"]
    with pytest.raises(ValueError):
        arb.merge_reports([rep, {**rep, "corpus": {"sha256": "y"}}])
    p = tmp_path / "r.json"
    p.write_text(json.dumps(rep), encoding="utf-8")
    assert arb.main([str(p), "--output", str(tmp_path / "a.json")]) == 0
    out = json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    assert out["analysis"]["n_reference_events"] == 1


@pytest.mark.skipif(not (ARCHIVE_21 / "report_rules_qwen3.5-4b_seed42.json").exists(),
                    reason="rapport archivé absent")
def test_archived_2_1_reference_distribution():
    """Vérifie 43 null / 17 reported_actual / 6 prescribed sur le corpus 2.1 archivé."""
    corpus = json.loads((ARCHIVE_21 / "corpus_seed42.json").read_text(encoding="utf-8"))
    gold = [d["annotations"] for d in corpus["documents"]]
    res = regimen_basis_analysis({}, gold)
    assert res["reference_distribution"] == {"null": 43, "prescribed": 6, "reported_actual": 17}


# ---------------------------------------------------------------------------
# Contrôles avant publication
# ---------------------------------------------------------------------------

def _sha256sums(folder):
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        yield digest, folder / name.lstrip("*")


@pytest.mark.parametrize("folder", sorted(p.parent for p in (ROOT / "results").glob("*/SHA256SUMS")))
def test_archived_results_checksums(folder):
    entries = list(_sha256sums(folder))
    assert entries
    for digest, name in entries:
        # schema_2.0/SHA256SUMS garde les chemins d'origine (racine du projet) :
        # les sources sont dans source_snapshot/, le corpus à la racine.
        rel = name.relative_to(folder)
        candidates = [name, folder / "source_snapshot" / rel, ROOT / rel]
        path = next((c for c in candidates if c.exists()), None)
        assert path is not None, name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path


def test_no_personal_paths_in_results():
    pattern = re.compile(r"[A-Za-z]:\\\\?Users|/home/[^/\s\"]+|/mnt/c/Users", re.IGNORECASE)
    for path in (ROOT / "results").rglob("*"):
        if path.is_file() and path.suffix in (".json", ".md", ".txt", ".py", ""):
            assert not pattern.search(path.read_text(encoding="utf-8", errors="replace")), path


def test_portable_path():
    import run_benchmark as rb
    assert rb.portable_path(rb.PROJECT_ROOT / "data" / "x.json") == "data/x.json"
    assert rb.portable_path(Path("rel/x.json")) == "rel/x.json"
    outside = rb.PROJECT_ROOT.parent.parent / "ailleurs" / "c.json"
    assert rb.portable_path(outside) == "<externe>/c.json"
