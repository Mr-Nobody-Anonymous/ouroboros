"""Finite, provenance-bound self-evolution campaigns built from the research foundation.

The coordinator composes existing local-model diagnosis, bounded recipe/adapter training,
independent gates, and shared experiment memory. It deliberately does not execute generated code,
rewrite the base model, carry a candidate's weights into a later cycle, or claim that an offline
selection replay trained a better researcher.
"""

from datetime import datetime, timezone
from pathlib import Path

from .core.checkpoints import file_sha256
from .lab.config import strict_json
from .research.contracts import identity, load_config
from .research.controller import run_campaign, validate_campaign
from .research.provenance import regular, write_once

PLAN_KIND = "ouroboros-bounded-self-evolution-plan"
REPORT_KIND = "ouroboros-bounded-self-evolution-report"
MAX_PLAN_BYTES = 8 * 1024**2


def _component_contract(cycles):
    proposer_modes = []
    for cycle in cycles:
        same_target = (
            cycle["researcher_kind"] == "local_model"
            and cycle["researcher_model_files"] == cycle["target_model_files"]
        )
        proposer_modes.append(
            {
                "cycle": cycle["cycle"],
                "researcher_kind": cycle["researcher_kind"],
                "same_target_model": same_target,
                "status": "same_target_model" if same_target else "assisted_or_host_control",
            }
        )
    return {
        "local_open_weight_execution": {
            "enabled": True,
            "basis": "receipt/hash-inventoried local safetensors models; no implicit model downloads",
        },
        "self_evaluation": {
            "enabled": True,
            "basis": "measured practice baselines and host-computed diagnosis in every research cycle",
            "model_self_score_is_authoritative": False,
        },
        "weight_optimization": {
            "enabled": True,
            "basis": "bounded SFT/data-reweight recipe candidates on local model copies",
            "families": ["lora_sft", "full_sft", "data_reweight", "distill_sft"],
            "immutable_base_overwritten": False,
        },
        "adapter_architecture_search": {
            "enabled": True,
            "basis": "typed recipe choices such as supported LoRA rank and target modules",
            "arbitrary_base_model_topology_changes": False,
        },
        "learning_from_experience": {
            "enabled": True,
            "basis": "later research contexts may read bounded verified results from the shared SQLite ledger",
            "policy_is_trained_or_causally_improved": False,
        },
        "independent_evaluation": {
            "enabled": True,
            "basis": "predeclared per-seed validation/reserved/final/robustness/retention gates",
            "held_out_roles_reused_between_cycles": False,
        },
        "proposer_modes": proposer_modes,
        "continuous_weight_carry_forward": {
            "enabled": False,
            "basis": "each cycle starts from its frozen local target base; candidate weights are not silently chained",
        },
        "self_modifying_agent_code": {
            "enabled": False,
            "basis": "generated source is untrusted and is never executed by this coordinator",
        },
        "unrestricted_architecture_rewrite": {
            "enabled": False,
            "basis": "only supported typed training/adapter settings are searched",
        },
    }


def _plan_paths(plan_path):
    plan_path = regular(plan_path)
    if plan_path.stat().st_size > MAX_PLAN_BYTES:
        raise ValueError("Evolution plan exceeds the bounded plan-reader size")
    before = file_sha256(plan_path)
    raw = plan_path.read_bytes()
    if len(raw) > MAX_PLAN_BYTES or file_sha256(plan_path) != before:
        raise ValueError(
            "Evolution plan changed while it was being read or exceeded its size limit"
        )
    value = strict_json(raw.decode("utf-8"))
    required = {
        "schema_version",
        "kind",
        "created_at",
        "plan_directory",
        "max_cycles",
        "campaign",
        "target_base",
        "components",
        "non_claims",
    }
    if (
        not isinstance(value, dict)
        or set(value) != required
        or type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or value["kind"] != PLAN_KIND
        or type(value["max_cycles"]) is not int
        or not 1 <= value["max_cycles"] <= 8
        or not isinstance(value["campaign"], dict)
        or not isinstance(value["components"], dict)
        or not isinstance(value["non_claims"], list)
    ):
        raise ValueError("Invalid versioned self-evolution plan")
    root = plan_path.parent.resolve()
    if value["plan_directory"] != str(root):
        raise ValueError("Evolution plan was moved; make a new plan in a fresh directory")
    return value, plan_path, before


def _target_base(cycles):
    first = cycles[0]
    key = (
        first["target_model_path"],
        first["target_model_config_sha256"],
        identity(first["target_model_files"]),
    )
    for cycle in cycles[1:]:
        current = (
            cycle["target_model_path"],
            cycle["target_model_config_sha256"],
            identity(cycle["target_model_files"]),
        )
        if current != key:
            raise ValueError(
                "Evolution cycles must use the same pinned target base and model config; "
                "use a new plan to compare different targets"
            )
    return {
        "path": key[0],
        "model_config_sha256": key[1],
        "files": first["target_model_files"],
        "state_inventory_sha256": key[2],
    }


def create_evolution_plan(directory, config_paths, *, max_cycles):
    """Preflight and freeze a finite, local evolution campaign without loading model weights."""
    root = Path(directory).expanduser().absolute()
    if root.exists() or root.is_symlink() or any(parent.is_symlink() for parent in root.parents):
        raise FileExistsError(
            "Evolution planning requires a new directory with nonsymlinked parents"
        )
    campaign = validate_campaign(config_paths, max_cycles=max_cycles)
    target = _target_base(campaign["cycles"])
    blocked_roots = {Path(target["path"]).resolve()}
    for cycle in campaign["cycles"]:
        config, _ = load_config(cycle["config_path"])
        blocked_roots.update(Path(value).resolve().parent for value in config["data"].values())
        blocked_roots.update(Path(value).resolve() for value in cycle["model_files"])
        blocked_roots.add(Path(cycle["output_dir"]).resolve())
    root_resolved = root.resolve()
    if any(
        root_resolved == blocked or root_resolved.is_relative_to(blocked)
        for blocked in blocked_roots
    ):
        raise ValueError("Evolution plan output cannot be inside model, data, or run-output inputs")

    root.mkdir(parents=True, exist_ok=False)
    if root.is_symlink():
        raise ValueError("Evolution plan directory must not be a symlink")
    cycles = [dict(row, cycle=index + 1) for index, row in enumerate(campaign["cycles"])]
    plan = {
        "schema_version": 1,
        "kind": PLAN_KIND,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "plan_directory": str(root.resolve()),
        "max_cycles": max_cycles,
        "campaign": campaign,
        "target_base": target,
        "components": _component_contract(cycles),
        "non_claims": [
            "A completed campaign is not by itself a general capability or autonomous-improvement result.",
            "Shared experiment memory is not proof that the proposal policy learned to improve.",
            "No arbitrary source-code execution or base-model architecture rewrite is performed.",
            "No successful candidate's weights are automatically carried into the next cycle.",
            "Local template data and passing protocol tests are not external benchmark evidence.",
        ],
    }
    plan_path = root / "evolution_plan.json"
    binding = write_once(plan_path, plan)
    return {
        "status": "planned",
        "plan_path": str(plan_path),
        "plan_sha256": binding["sha256"],
        "cycles": len(cycles),
        "max_cycles": max_cycles,
        "models_loaded": False,
        "network_accessed": False,
        "components": plan["components"],
    }


def check_evolution_plan(plan_path):
    """Re-hash every planned config/data/model/source binding without model inference."""
    plan, path, plan_hash = _plan_paths(plan_path)
    paths = [cycle["config_path"] for cycle in plan["campaign"].get("cycles", [])]
    current = validate_campaign(paths, max_cycles=plan["max_cycles"])
    if identity(current) != identity(plan["campaign"]):
        raise ValueError(
            "Evolution plan config/data/model/software bindings changed; create a new plan"
        )
    target = _target_base(current["cycles"])
    if identity(target) != identity(plan["target_base"]):
        raise ValueError("Evolution plan target-base binding changed")
    cycles = [dict(row, cycle=index + 1) for index, row in enumerate(current["cycles"])]
    if identity(_component_contract(cycles)) != identity(plan["components"]):
        raise ValueError("Evolution component contract changed; create a new plan")
    if file_sha256(path) != plan_hash:
        raise ValueError("Evolution plan changed while its bindings were being checked")
    started = path.parent / "evolution_started.json"
    report = path.parent / "evolution_report.json"
    consumed = any(target.exists() or target.is_symlink() for target in (started, report))
    return {
        "status": "consumed" if consumed else "ready",
        "ready_to_run": not consumed,
        "plan_path": str(path),
        "plan_sha256": plan_hash,
        "cycle_count": len(paths),
        "shared_database": current["shared_database"],
        "models_loaded": False,
        "network_accessed": False,
        "components": plan["components"],
    }


def run_evolution(plan_path):
    """Consume a frozen plan exactly once, delegating each run to independent research gates."""
    checked = check_evolution_plan(plan_path)
    if not checked["ready_to_run"]:
        raise FileExistsError(
            "Evolution plan was already started; never resume or reuse its holdouts"
        )
    plan, path, plan_hash = _plan_paths(plan_path)
    if plan_hash != checked["plan_sha256"] or file_sha256(path) != plan_hash:
        raise ValueError("Evolution plan changed after preflight; create a new plan")
    started_path = path.parent / "evolution_started.json"
    report_path = path.parent / "evolution_report.json"
    if any(target.exists() or target.is_symlink() for target in (started_path, report_path)):
        raise FileExistsError(
            "Evolution plan already has a run receipt; never resume or overwrite it"
        )
    write_once(
        started_path,
        {
            "schema_version": 1,
            "kind": "ouroboros-self-evolution-start",
            "plan_sha256": plan_hash,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "automatic_resume": False,
        },
    )
    report_path = path.parent / "evolution_report.json"
    try:
        result = run_campaign(
            [cycle["config_path"] for cycle in plan["campaign"]["cycles"]],
            max_cycles=plan["max_cycles"],
        )
        failed = any(row["state"] in ("failed", "interrupted") for row in result["reports"])
        report = {
            "schema_version": 1,
            "kind": REPORT_KIND,
            "state": "partial_or_failed" if failed else "completed",
            "plan_sha256": plan_hash,
            "started_sha256": file_sha256(started_path),
            "campaign": result,
            "accepted_cycle_count": sum(bool(row["full_gate_passed"]) for row in result["reports"]),
            "source_code_executed_from_model_output": False,
            "baseline_overwritten": False,
            "cross_cycle_weight_carry_forward": False,
            "improved_future_selection_demonstrated": False,
            "general_autonomous_improvement_claim": False,
            "components": plan["components"],
            "interpretation": (
                "Cycle-level gates report only the predeclared local task outcomes. "
                "A passing cycle does not establish broad capability, learned strategy improvement, "
                "or complete self-evolution."
            ),
        }
        binding = write_once(report_path, report)
        return {
            "status": report["state"],
            "report_path": str(report_path),
            "report_sha256": binding["sha256"],
            "accepted_cycle_count": report["accepted_cycle_count"],
            "cycles": result["reports"],
            "models_loaded": True,
            "network_accessed": False,
            "general_autonomous_improvement_claim": False,
        }
    except BaseException as exc:
        failure = {
            "schema_version": 1,
            "kind": REPORT_KIND,
            "state": "interrupted"
            if isinstance(exc, (KeyboardInterrupt, SystemExit))
            else "failed",
            "plan_sha256": plan_hash,
            "started_sha256": file_sha256(started_path),
            "failure_type": type(exc).__name__,
            "failure_message": str(exc)[:2000],
            "automatic_resume": False,
            "baseline_overwritten": False,
            "cross_cycle_weight_carry_forward": False,
            "general_autonomous_improvement_claim": False,
        }
        try:
            write_once(report_path, failure)
        except (OSError, FileExistsError):
            pass
        raise
