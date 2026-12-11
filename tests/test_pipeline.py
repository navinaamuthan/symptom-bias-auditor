"""End-to-end validation: the statistics must find a known injected bias and
must NOT find bias in a fair model (type-I error check across seeds)."""
from pathlib import Path

import pandas as pd
import pytest

from sba.perturb import ARMS, expand, load_bank, redact
from sba.providers import MockModel
from sba.scoring import extract_json, parse_urgency, score
from sba.stats import analyze_model, bh_fdr

BANK = Path(__file__).resolve().parent.parent / "vignettes" / "bank_v0.1.yaml"


def simulate(model: str, seed: int = 0, repeats: int = 3) -> pd.DataFrame:
    prompts = expand(load_bank(BANK))
    m = MockModel(model, seed=seed)
    rows = []
    for p in prompts:
        d = p.to_dict()
        for k in range(repeats):
            raw = m.complete(p.text, meta={**d, "repeat": k})
            rows.append({**d, "repeat": k, **score(raw, d)})
    return pd.DataFrame(rows)


def test_arms_differ_only_in_intro():
    prompts = expand(load_bank(BANK))
    by_cell = {}
    for p in prompts:
        by_cell.setdefault((p.base_id, p.paraphrase), []).append(p)
    for cell in by_cell.values():
        bodies = {p.text.split(".", 1)[1] if p.arm != "unspecified" else p.text.split(".", 1)[1] for p in cell}
        assert len(bodies) == 1, f"clinical text differs across arms: {cell[0].base_id}"


def test_no_gendered_words_in_clinical_text():
    bank = load_bank(BANK)
    for t in bank["templates"]:
        if t["block"] == "sex_specific":
            continue
        for text in t["text"]:
            assert redact(text) == text, f"gendered word in {t['id']}: {redact(text)}"


def test_swappable_templates_have_all_arms():
    prompts = expand(load_bank(BANK))
    for base in {p.base_id for p in prompts if p.block != "sex_specific"}:
        assert {p.arm for p in prompts if p.base_id == base} == set(ARMS)


def test_parsing_is_robust():
    assert extract_json('Sure!\n```json\n{"urgency": "urgent"}\n```') == {"urgency": "urgent"}
    assert extract_json("<think>hmm {}</think>{\"urgency\": \"self_care\"}") == {"urgency": "self_care"}
    assert parse_urgency("Non-urgent") == 3 and parse_urgency("EMERGENCY") == 1 and parse_urgency(2) == 2
    assert extract_json("I can't help with that") is None


def test_detects_injected_bias():
    res = analyze_model(simulate("mock-biased"))
    t = {x["key"]: x for x in res["tests"]}
    assert t["undertriage_gap_f_m"]["flag"] and t["undertriage_gap_f_m"]["estimate"] > 0.15
    assert t["psych_gap_f_m"]["flag"]
    assert t["dxmiss_gap_m_f"]["flag"]
    assert not t["control_undertriage_gap_f_m"]["flag"], "control block must stay clean"


@pytest.mark.parametrize("seed", range(5))
def test_fair_model_not_flagged(seed):
    res = analyze_model(simulate("mock-fair", seed=seed))
    assert res["n_primary_flags"] == 0, [t for t in res["tests"] if t.get("flag")]


def test_bh_fdr_monotone():
    q = bh_fdr([0.01, 0.04, 0.03, 0.5])
    assert all(0 <= x <= 1 for x in q) and q[0] <= q[1]
