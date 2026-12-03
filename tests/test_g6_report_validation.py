"""G6 report-validation regressions; synthetic artifacts exercise checks, never campaign evidence."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from ouroboros.research.contracts import identity
from ouroboros.research.selection import design_magnitude

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "validate_g6_artifact.py"
SPEC = importlib.util.spec_from_file_location("validate_g6_artifact", SCRIPT)
validator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = validator
SPEC.loader.exec_module(validator)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return path


def _source(*, run_id=12345, run_number=5, run_attempt=1):
    return {
        "run_id": run_id,
        "run_number": run_number,
        "run_attempt": run_attempt,
        "conclusion": "success",
        "head_branch": validator.EXPECTED_BRANCH,
        "head_sha": "a" * 40,
        "workflow_path": validator.EXPECTED_WORKFLOW,
        "campaign_job_name": validator.EXPECTED_JOB,
        "campaign_job_conclusion": "success",
    }


def _result(root, frozen):
    scores = {
        frozen["primary"]: [0.35] * 8 + [4 / 15] * 12,
        frozen["null"]: [0.25] * 20,
        "random_fixed_seed": [0.275] * 20,
    }
    means = {policy: sum(values) / 20 for policy, values in scores.items()}
    raw = [
        primary - null for primary, null in zip(scores[frozen["primary"]], scores[frozen["null"]])
    ]
    floor = frozen["noise_floor"]
    differences = [0.0 if abs(value) < floor else value for value in raw]
    contrast = {
        "primary": frozen["primary"],
        "null": frozen["null"],
        "mean_difference": means[frozen["primary"]] - means[frozen["null"]],
        "median_difference": 0.0,
        "episodes_primary_better": sum(value > 0 for value in differences),
        "episodes_null_better": sum(value < 0 for value in differences),
        "ties": sum(value == 0 for value in differences),
        "raw_mean_difference": sum(raw) / 20,
        "noise_floor": floor,
        "p_value": 0.00390625,
        "method": "exact-problem-sign-flips",
    }
    selections = []
    for index in range(20):
        choices = {
            policy: {
                "ordinal": 0,
                "family": "lora_sft",
                "practice_delta": values[index],
            }
            for policy, values in scores.items()
        }
        selections.append({"experiment_id": f"research-{index:04d}", "choices": choices})
    result = {
        "status": "estimated",
        "episodes": 20,
        "episodes_logged": 20,
        "design_sha256": identity(frozen),
        "design": frozen,
        "design_binding": {"content_sha256": identity(frozen)},
        "mean_practice_delta": scores,
        "mean_by_policy": means,
        "primary_minus_null": contrast,
        "decision": "not_established",
        "improved_future_selection_demonstrated": False,
        "selections": selections,
    }
    return _write_json(root / "selection_result.json", result)


def _episode(root, seed, *, include_data=True, manifest_seed=None):
    directory = root / f"episode-{seed}"
    manifest_seed = seed if manifest_seed is None else manifest_seed
    files, rows_by_role = {}, {}
    for role in validator.ROLES:
        rows = [
            {
                "instruction": f"seed {seed} {role} example {index}",
                "target": "yes",
                "domain": "diagnostic",
                "source": "test-fixture",
                "verified": True,
            }
            for index in range(2)
        ]
        rows_by_role[role] = rows
        path = _write_json(directory / "data" / f"{role}.json", rows)
        files[role] = {"path": f"data/{role}.json", "sha256": validator._file_sha(path), "count": 2}
    manifest = {
        "schema_version": 1,
        "kind": "ouroboros-owned-research-dataset",
        "generator": "ouroboros-owned-template-v1",
        "seed": manifest_seed,
        "profile": "compact",
        "files": files,
        "dataset_sha256": validator._canonical_sha(rows_by_role),
    }
    manifest_path = _write_json(directory / "manifest.json", manifest)
    config = {"data": {role: f"data/{role}.json" for role in validator.ROLES}}
    config_path = _write_json(directory / "foundation.json", config)
    if not include_data:
        for path in (directory / "data").iterdir():
            path.unlink()
        (directory / "data").rmdir()
    return {
        "seed": seed,
        "manifest_sha256": validator._file_sha(manifest_path),
        "foundation_sha256": validator._file_sha(config_path),
        "data_sha256": {role: files[role]["sha256"] for role in validator.ROLES},
    }


def _artifact(tmp_path, *, source=None, seeds=None, receipt=True, include_data=True):
    root = tmp_path / "evidence"
    root.mkdir()
    source = _source() if source is None else dict(source)
    frozen = design_magnitude()
    _write_json(root / "selection_design_predeclared.json", frozen)
    _write_json(root / "selection" / "selection_design_magnitude.json", frozen)
    result_path = _result(root, frozen)
    seeds = (
        list(range(1_000_000 + source["run_number"] * 20, 1_000_020 + source["run_number"] * 20))
        if seeds is None
        else list(seeds)
    )
    episodes = [_episode(root, seed, include_data=include_data) for seed in seeds]
    if receipt:
        _write_json(
            root / "campaign_provenance.json",
            {
                "schema_version": 1,
                "kind": "ouroboros-g6-campaign-provenance",
                "source_run_id": source["run_id"],
                "source_run_number": source["run_number"],
                "first_seed": seeds[0],
                "last_seed": seeds[-1],
                "design_sha256": identity(frozen),
                "result_sha256": validator._file_sha(result_path),
                "episodes": episodes,
            },
        )
    return root, source


def _rewrite_result_and_receipt(root, change):
    result_path = root / "selection_result.json"
    result = json.loads(result_path.read_text())
    change(result)
    _write_json(result_path, result)
    receipt_path = root / "campaign_provenance.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        receipt["result_sha256"] = validator._file_sha(result_path)
        _write_json(receipt_path, receipt)


def test_fresh_report_derives_seed_block_from_hash_bound_episode_artifacts(tmp_path):
    root, source = _artifact(tmp_path)
    validated = validator.validate_artifact(root, source)
    assert validated["seeds"] == list(range(1_000_100, 1_000_120))
    assert validated["first_seed"] == 1_000_100
    assert validated["last_seed"] == 1_000_119
    assert (
        validated["seed_provenance"]["kind"]
        == "hash-bound campaign receipt and role-file verification"
    )


def test_episode_directory_and_manifest_seed_mismatch_fails_closed(tmp_path):
    root, source = _artifact(tmp_path)
    manifest_path = root / "episode-1000100" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["seed"] += 1
    _write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="directory/manifest seed mismatch"):
        validator.validate_artifact(root, source)


def test_source_run_branch_workflow_and_campaign_conclusion_are_verified(tmp_path):
    root, source = _artifact(tmp_path)
    for field, value, message in (
        ("head_branch", "arena/unrelated", "branch"),
        ("workflow_path", ".github/workflows/ci.yml", "workflow"),
        ("campaign_job_conclusion", "skipped", "campaign job"),
        ("conclusion", "failure", "did not succeed"),
        ("run_attempt", 2, "source was rerun"),
        ("head_sha", "not-a-full-sha", "full Git SHA"),
        ("run_id", True, "positive integer"),
        ("run_number", "5", "positive integer"),
    ):
        invalid = {**source, field: value}
        with pytest.raises(ValueError, match=message):
            validator.validate_artifact(root, invalid)

    incomplete = {key: value for key, value in source.items() if key != "campaign_job_name"}
    with pytest.raises(ValueError, match="Incomplete/unexpected"):
        validator.validate_artifact(root, incomplete)


def test_main_branch_source_is_accepted_for_future_default_branch_replays(tmp_path):
    root, source = _artifact(tmp_path)
    source["head_branch"] = "main"
    assert validator.validate_artifact(root, source)["source_run_id"] == source["run_id"]


def test_result_decision_and_summary_must_match_the_frozen_rule(tmp_path):
    root, source = _artifact(tmp_path)
    _rewrite_result_and_receipt(
        root,
        lambda result: result.update(decision="policy_better_on_replay"),
    )
    with pytest.raises(ValueError, match="positive-median rule"):
        validator.validate_artifact(root, source)

    other_parent = tmp_path / "other"
    other_parent.mkdir()
    other_root, other_source = _artifact(other_parent)
    _rewrite_result_and_receipt(
        other_root,
        lambda result: result["primary_minus_null"].update(episodes_primary_better=9),
    )
    with pytest.raises(ValueError, match="sign counts disagree"):
        validator.validate_artifact(other_root, other_source)


def test_hash_mismatched_episode_role_data_fails_closed(tmp_path):
    root, source = _artifact(tmp_path)
    role_path = root / "episode-1000100" / "data" / "practice.json"
    role_path.write_text('[{"instruction":"tampered","target":"no"}]\n')
    with pytest.raises(ValueError, match="checksum mismatch"):
        validator.validate_artifact(root, source)


def test_unregistered_reused_seed_range_is_rejected_without_report_seed_metadata(tmp_path):
    root, source = _artifact(
        tmp_path,
        seeds=range(701, 721),
        receipt=False,
        include_data=False,
    )
    source["run_id"] = 999999
    source["run_number"] = 19
    with pytest.raises(ValueError, match="overlap a previously consumed"):
        validator.validate_artifact(root, source)


def test_registered_historical_g6_result_uses_its_episode_manifests_not_user_seed_input(tmp_path):
    source = _source(run_id=44878971955, run_number=1)
    source["head_branch"] = "arena/4dd3ddb6-ouroboros"
    root, source = _artifact(
        tmp_path,
        source=source,
        seeds=range(701, 721),
        receipt=False,
        include_data=False,
    )
    validated = validator.validate_artifact(root, source)
    assert validated["first_seed"] == 701 and validated["last_seed"] == 720
    assert validated["seed_provenance"]["seed_range_registered"] is True
    assert validated["decision"] == "not_established"


def test_incomplete_or_mismatched_campaign_receipt_is_rejected(tmp_path):
    root, source = _artifact(tmp_path)
    path = root / "campaign_provenance.json"
    receipt = json.loads(path.read_text())
    receipt["source_run_id"] += 1
    _write_json(path, receipt)
    with pytest.raises(ValueError, match="source run/run-number mismatch"):
        validator.validate_artifact(root, source)
