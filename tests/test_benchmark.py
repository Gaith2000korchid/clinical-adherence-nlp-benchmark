"""Script de benchmark : chargement du corpus, rapport JSON, rejet du schéma v1 (hors ligne)."""

import json

import pytest

import generate_synthetic_data as gen
import run_benchmark as rb


@pytest.fixture
def corpus_file(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(gen.generate_corpus(12, 3), ensure_ascii=False), encoding="utf-8")
    return path


def test_load_v2(corpus_file):
    assert len(rb.load_corpus(corpus_file)["documents"]) == 12


def test_reject_v1(tmp_path):
    p = tmp_path / "v1.json"
    p.write_text(json.dumps([{"id": "x", "text": "t", "annotations": []}]), encoding="utf-8")
    with pytest.raises(rb.CorpusError, match="v1"):
        rb.load_corpus(p)


def test_missing_explicit_path_is_error(tmp_path):
    with pytest.raises(rb.CorpusError):
        rb.load_corpus(tmp_path / "absent.json")


def test_end_to_end_report(corpus_file, tmp_path, capsys):
    report = tmp_path / "out" / "report.json"
    assert rb.main(["--data", str(corpus_file), "--report", str(report), "--examples", "0"]) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert set(data["metrics"]["Règles"]) == {"relaxed", "polarity", "strict", "extended"}
    assert data["corpus"]["sha256"] == rb.sha256_file(corpus_file)
    assert data["corpus"]["synthetic"] is True
    assert len(data["documents"]) == 12
    assert "Règles" in data["documents"][0]["predictions"]
    assert data["extractors"]["Règles"]["duration_s"] >= 0
    assert data["environment"]["python"]
    out = capsys.readouterr().out
    for mode in ("relaxed", "polarity", "strict", "extended"):
        assert f"Mode {mode}" in out


def test_limit(corpus_file, tmp_path):
    report = tmp_path / "r.json"
    rb.main(["--data", str(corpus_file), "--report", str(report), "--limit", "3", "--examples", "0"])
    assert len(json.loads(report.read_text(encoding="utf-8"))["documents"]) == 3


def test_v1_exit_code(tmp_path):
    p = tmp_path / "v1.json"
    p.write_text("[]", encoding="utf-8")
    assert rb.main(["--data", str(p)]) == 2
