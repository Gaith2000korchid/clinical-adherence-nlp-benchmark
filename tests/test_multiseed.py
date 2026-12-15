"""Script multi-graines : reproductibilité et structure des résultats."""

import json

import pytest

import generate_synthetic_data as gen
import run_multiseed as ms


def test_parse_seeds():
    assert ms.parse_seeds("1-3,42") == [1, 2, 3, 42]
    with pytest.raises(ValueError):
        ms.parse_seeds("1,1")


def test_sha_matches_generator_file(tmp_path):
    import subprocess
    import sys
    out = tmp_path / "c.json"
    subprocess.run([sys.executable, gen.__file__, "--n", "5", "--seed", "8", "--output", str(out)], check=True,
                   capture_output=True)
    import hashlib
    assert hashlib.sha256(out.read_bytes()).hexdigest() == ms.corpus_sha256(gen.generate_corpus(5, 8))


def test_run_is_reproducible(tmp_path):
    a = ms.run([1, 2], 15, use_nlp=False)
    b = ms.run([1, 2], 15, use_nlp=False)
    assert a["corpora"] == b["corpora"]
    assert a["per_seed"] == b["per_seed"]
    agg = a["aggregate"]["Règles"]
    assert set(agg) == {"relaxed", "polarity", "strict", "extended", "regimen_basis"}
    assert agg["relaxed"]["micro_f1"]["n"] == 2


def test_cli_writes_output(tmp_path):
    out = tmp_path / "ms.json"
    assert ms.main(["--seeds", "3", "--n", "10", "--output", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == "2.1" and data["seeds"] == [3]
