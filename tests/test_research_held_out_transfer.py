"""Prospective G3 held-out-transfer gate tests; no prior measurement is rewritten."""

import json

import pytest

from ouroboros.data import Sample
from ouroboros.lab.metrics import summarize
from ouroboros.research.contracts import identity, load_config
from ouroboros.research.dataset import write_dataset
from ouroboros.research.evaluation import gate, retention_gate


def evaluation(samples, correct=True, *, wrong_domain=None):
    rows = []
    for sample in samples:
        is_correct = correct and sample.domain != wrong_domain
        rows.append(
            {
                "id": identity(sample.instruction),
                "sample": 0,
                "seed": 42,
                "domain": sample.domain,
                "text": sample.target if is_correct else "wrong",
                "new_tokens": 1,
                "correct": is_correct,
                "cut": False,
                "thinking_closed": True,
                "repetitive": False,
                "tail_compression_ratio": 1.0,
            }
        )
    return {"records": rows, "summary": summarize(rows)}


def _split_samples(per_domain=12):
    return [
        Sample(
            instruction=f"{domain} transfer case {index}",
            target="yes",
            domain=domain,
        )
        for domain in ("carry_add", "carry_add_carry")
        for index in range(per_domain)
    ]


def test_opt_in_transfer_rule_is_strict_and_does_not_change_legacy_gate_default():
    samples = _split_samples()
    baseline = evaluation(samples, correct=False)
    in_distribution_only = evaluation(samples, wrong_domain="carry_add_carry")

    # A legacy config did not declare transfer, so the old pooled gate remains unchanged.
    legacy = gate(baseline, [in_distribution_only, in_distribution_only], alpha=0.05 / 44, seed=17)
    assert legacy["passed"]
    assert legacy["held_out_transfer"]["enabled"] is False

    # The prospective G3 criterion is strict: a zero held-out delta is not transfer.
    prospective = gate(
        baseline,
        [in_distribution_only, in_distribution_only],
        alpha=0.05 / 44,
        seed=17,
        held_out_domains=["carry_add_carry"],
        minimum_held_out_delta=0.0,
    )
    assert not prospective["passed"]
    assert prospective["held_out_transfer"]["replications"] == [
        {"replicate": 0, "deltas": {"carry_add_carry": 0.0}, "passed": False},
        {"replicate": 1, "deltas": {"carry_add_carry": 0.0}, "passed": False},
    ]


def test_held_out_transfer_must_be_positive_at_each_seed_and_gate():
    samples = _split_samples()
    baseline = evaluation(samples, correct=False)
    positive = evaluation(samples)
    partial = evaluation(samples, wrong_domain="carry_add_carry")
    gate_result = gate(
        baseline,
        [positive, partial],
        alpha=0.05 / 44,
        seed=17,
        held_out_domains=["carry_add_carry"],
    )
    assert not gate_result["passed"]
    assert gate_result["held_out_transfer"]["replications"][0]["passed"]
    assert not gate_result["held_out_transfer"]["replications"][1]["passed"]

    all_positive = gate(
        baseline,
        [positive, positive],
        alpha=0.05 / 44,
        seed=17,
        held_out_domains=["carry_add_carry"],
    )
    assert all_positive["passed"]
    assert all_positive["held_out_transfer"]["passed"]


def test_retention_gate_rechecks_transfer_after_fixed_followup():
    samples = _split_samples()
    baseline, candidate = evaluation(samples, correct=False), evaluation(samples)
    retained = retention_gate(
        baseline,
        [candidate],
        [candidate],
        [candidate],
        alpha=0.05 / 44,
        seed=17,
        held_out_domains=["carry_add_carry"],
    )
    assert retained["pre_intervention"]["passed"]
    # The candidate does not forget its own score, but the fresh base also reaches 1.0,
    # so held-out transfer over that base is zero and fails the post-follow-up gate.
    assert retained["candidate_pre_post_followup"][0]["passed"]
    assert not retained["matched_post_followup_controls"][0]["passed"]
    assert not retained["passed"]


def test_transfer_criterion_rejects_missing_domains_duplicates_and_bad_threshold():
    samples = _split_samples()
    baseline, candidate = evaluation(samples, correct=False), evaluation(samples)
    with pytest.raises(ValueError, match="absent"):
        gate(
            baseline,
            [candidate],
            alpha=0.05,
            seed=17,
            held_out_domains=["not-a-domain"],
        )
    with pytest.raises(ValueError, match="unique"):
        gate(
            baseline,
            [candidate],
            alpha=0.05,
            seed=17,
            held_out_domains=["carry_add_carry", "carry_add_carry"],
        )
    with pytest.raises(ValueError, match="finite"):
        gate(
            baseline,
            [candidate],
            alpha=0.05,
            seed=17,
            held_out_domains=["carry_add_carry"],
            minimum_held_out_delta=float("nan"),
        )


def test_new_staged_dataset_freezes_transfer_rule_but_standard_legacy_configs_do_not(tmp_path):
    staged = tmp_path / "staged"
    write_dataset(staged, seed=9001, model_path=tmp_path / "model", profile="staged")
    config, data = load_config(staged / "foundation.json")
    assert config["held_out_transfer"] == {"schema_version": 1, "minimum_delta": 0.0}
    assert data.split["held_out"] == ["carry_add_carry"]

    standard = tmp_path / "standard"
    write_dataset(standard, seed=9002, model_path=tmp_path / "model", profile="standard")
    standard_config, _ = load_config(standard / "foundation.json")
    assert "held_out_transfer" not in standard_config

    raw = json.loads((staged / "foundation.json").read_text())
    raw["held_out_transfer"]["minimum_delta"] = 1.0
    path = staged / "invalid.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="strictly below 1"):
        load_config(path)
