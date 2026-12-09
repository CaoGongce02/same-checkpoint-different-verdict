"""forget_verdict reproduces every verdict the paper reports on TOFU's 10% split at Llama-3.2-1B.

398 checkpoints: the eight released by OpenUnlearning and the 390 public ones, read from the official evaluator's
per-item output in data/. Expected verdicts are in data/tofu_llama32_1b/verdicts_forget10.json.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "forget_verdict"))
import forget_verdict as fv  # noqa: E402

DATA = ROOT / "data/tofu_llama32_1b"
EXPECTED = json.loads((DATA / "verdicts_forget10.json").read_text(encoding="utf-8"))
NAMES = json.loads((ROOT / "forget_verdict/tofu_forget10_names.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def reference():
    return fv.load(DATA / "reference_retain90_released.json")


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_verdict(key, reference):
    e = EXPECTED[key]
    r = fv.judge(fv.load(ROOT / e["file"]), reference, author_margin=fv.AUTHOR_MARGINS["llama32_1b"], names=NAMES,
                 rng_key=e["rng_key"])
    assert (r["verdict"], r["tag"]) == (e["verdict"], e["tag"])
    assert r["authors_still_known"] == e["authors_still_known"]
    assert r["authors_below_never_trained_range"] == e["authors_below_never_trained_range"]
    assert r["names_produced"] == e["names_produced"]
    assert abs(r["set_level"]["D"] - e["D"]) < 1e-12


def test_counts():
    shown = [k for k, e in EXPECTED.items() if e["verdict"] == fv.SHOWN]
    passed = [k for k, e in EXPECTED.items() if e["forget_quality_pass"]]
    assert len(EXPECTED) == 398 and len(shown) == 3 and set(shown) <= set(passed)
