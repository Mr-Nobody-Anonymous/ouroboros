"""Safe evolution-coordinator tests use synthetic configs; no model inference is performed."""

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from ouroboros.evolution import check_evolution_plan, create_evolution_plan, run_evolution
from ouroboros.research.project import init_foundation


def _make_project(root, model, *, seed, namespace, database):
    scaffold = root / f"cycle-{seed}"
    init_foundation(scaffold, model)
    config_path = scaffold / "foundation.json"
    config = json.loads(config_path.read_text())
    config["seed"] = seed
    config["database"] = str(database)
    config["output_dir"] = str(root / f"runs-{seed}")
    config["researcher"] = {
        "kind": "local_model",
        "model_path": str(model),
        "max_new_tokens": 64,
        "schema": "v4",
        "draft": False,
        "context": "minimal",
    }
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    for role in config["data"]:
        data_path = scaffold / config["data"][role]
        rows = json.loads(data_path.read_text())
        for row in rows:
            row["instruction"] = f"{namespace} {row['instruction']}"
        data_path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    return config_path


def _base_model(root):
    model = root / "base-model"
    model.mkdir(parents=True)
    save_file({"weight": np.zeros((2, 2), dtype=np.float32)}, str(model / "model.safetensors"))
    (model / "config.json").write_text("{}\n")
    return model


def test_evolution_plan_freezes_cycles_without_loading_model_and_checks_integrity(tmp_path):
    model = _base_model(tmp_path)
    database = tmp_path / "shared.sqlite3"
    configs = [
        _make_project(tmp_path, model, seed=501, namespace="alpha", database=database),
        _make_project(tmp_path, model, seed=502, namespace="beta", database=database),
    ]
    output = tmp_path / "evolution-study"
    planned = create_evolution_plan(output, configs, max_cycles=2)

    assert planned["status"] == "planned"
    assert planned["cycles"] == 2
    assert planned["models_loaded"] is False
    assert planned["network_accessed"] is False
    assert planned["components"]["self_evaluation"]["enabled"]
    assert planned["components"]["weight_optimization"]["enabled"]
    assert planned["components"]["adapter_architecture_search"]["enabled"]
    assert planned["components"]["independent_evaluation"]["enabled"]
    assert planned["components"]["proposer_modes"][0]["same_target_model"]
    assert planned["components"]["continuous_weight_carry_forward"]["enabled"] is False
    assert planned["components"]["self_modifying_agent_code"]["enabled"] is False

    checked = check_evolution_plan(planned["plan_path"])
    assert checked["status"] == "ready"
    assert checked["ready_to_run"] is True
    assert not (output / "evolution_started.json").exists()
    assert not database.exists()

    data_path = configs[0].parent / "data" / "practice.json"
    rows = json.loads(data_path.read_text())
    rows[0]["target"] = "tampered"
    data_path.write_text(json.dumps(rows) + "\n")
    with pytest.raises(ValueError, match="bindings changed"):
        check_evolution_plan(planned["plan_path"])


def test_evolution_plan_requires_one_immutable_target_base(tmp_path):
    model_a_root = tmp_path / "a"
    model_a_root.mkdir()
    model_a = _base_model(model_a_root)
    model_b_root = tmp_path / "b"
    model_b_root.mkdir()
    model_b = _base_model(model_b_root)
    database = tmp_path / "shared.sqlite3"
    configs = [
        _make_project(
            tmp_path / "projects", model_a, seed=601, namespace="alpha", database=database
        ),
        _make_project(
            tmp_path / "projects", model_b, seed=602, namespace="beta", database=database
        ),
    ]
    with pytest.raises(ValueError, match="same pinned target base"):
        create_evolution_plan(tmp_path / "evolution-study", configs, max_cycles=2)


def test_evolution_plan_is_single_use_and_records_a_negative_cycle(monkeypatch, tmp_path):
    model = _base_model(tmp_path)
    config = _make_project(
        tmp_path,
        model,
        seed=701,
        namespace="only-cycle",
        database=tmp_path / "shared.sqlite3",
    )
    planned = create_evolution_plan(tmp_path / "evolution-study", [config], max_cycles=1)

    def synthetic_run_campaign(paths, *, max_cycles):
        assert list(paths) == [str(config)]
        assert max_cycles == 1
        return {
            "kind": "bounded-research-campaign",
            "reports": [
                {
                    "run_id": "synthetic-negative",
                    "state": "rejected",
                    "full_gate_passed": False,
                    "report_file": "ignored-local-report.json",
                }
            ],
            "automatic_baseline_overwrite": False,
            "improved_future_selection_demonstrated": False,
        }

    monkeypatch.setattr("ouroboros.evolution.run_campaign", synthetic_run_campaign)
    result = run_evolution(planned["plan_path"])
    assert result["status"] == "completed"
    assert result["accepted_cycle_count"] == 0
    assert result["general_autonomous_improvement_claim"] is False
    assert check_evolution_plan(planned["plan_path"])["status"] == "consumed"
    with pytest.raises(FileExistsError, match="already started"):
        run_evolution(planned["plan_path"])

    report = json.loads((tmp_path / "evolution-study" / "evolution_report.json").read_text())
    assert report["cross_cycle_weight_carry_forward"] is False
    assert report["improved_future_selection_demonstrated"] is False
    assert report["campaign"]["reports"][0]["state"] == "rejected"
