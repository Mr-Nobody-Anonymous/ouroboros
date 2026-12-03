"""Run real selection-policy episodes, then replay the frozen comparison.

Each episode is a full foundation run on its own freshly generated `compact` dataset (fresh
hidden prompts, three domains), all sharing one authoritative ledger so the counterfactual
candidate log accumulates in a single selection context. No prompt is reused.

This collects *data*; it does not change the predeclared design in
`ouroboros/research/selection.py`.
"""

import argparse
import json
import sqlite3
from pathlib import Path

from ouroboros.core.checkpoints import file_sha256
from ouroboros.research.contracts import Budget, identity
from ouroboros.research.controller import run_campaign
from ouroboros.research.dataset import verify_dataset, write_dataset
from ouroboros.research.memory import ExperimentMemory
from ouroboros.research.provenance import write_once
from ouroboros.research.selection import (
    analyse,
    analyse_magnitude,
    design,
    design_magnitude,
)

SEED_REGISTRY_PATH = Path(__file__).with_name("g6_seed_registry.json")
_SEED_REGISTRY = json.loads(SEED_REGISTRY_PATH.read_text(encoding="utf-8"))
CONSUMED_SEED_RANGES = tuple(
    (row["first_seed"], row["last_seed"]) for row in _SEED_REGISTRY["consumed_ranges"]
)
GITHUB_SEED_BASE = _SEED_REGISTRY["github_campaign_seed_policy"]["base"]
GITHUB_EPISODES_PER_RUN = _SEED_REGISTRY["github_campaign_seed_policy"]["episodes_per_run"]
MAGNITUDE_V2_SHA256 = "f166076cfc02432e604bf089056006da3e2589c7425df42fa8f19afb9caa43e5"
COMPACT_CAMPAIGN_BUDGET = Budget(
    max_steps=60,
    max_seconds=3600,
    max_rss_bytes=2400 * 1024**2,
    max_seq_length=192,
    max_new_tokens=12,
    max_train_examples=256,
    max_total_steps=900,
    max_candidates=2,
    repeats=2,
    checkpoint_every=30,
    cpu_threads=2,
)


def validate_fresh_seed_range(first_seed, episodes):
    """Refuse registered consumed ranges; GitHub campaigns use unique workflow-run blocks."""
    if type(first_seed) is not int or first_seed < 0:
        raise ValueError("first_seed must be a nonnegative integer")
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    last_seed = first_seed + episodes - 1
    if last_seed >= 2**31 - 2:
        raise ValueError("Campaign seeds leave no room for the fixed evaluation-seed budget")
    for consumed_first, consumed_last in CONSUMED_SEED_RANGES:
        if first_seed <= consumed_last and last_seed >= consumed_first:
            raise ValueError(
                f"Seed range {first_seed}–{last_seed} overlaps consumed G6 seeds "
                f"{consumed_first}–{consumed_last}; choose a fresh range"
            )
    return first_seed, last_seed


def workflow_seed_range(run_number, episodes=GITHUB_EPISODES_PER_RUN):
    """Allocate a unique block from GitHub's monotonic workflow run number, not user metadata."""
    if type(run_number) is not int or run_number <= 0:
        raise ValueError("source_run_number must be a positive integer")
    if type(episodes) is not int or episodes != GITHUB_EPISODES_PER_RUN:
        raise ValueError("GitHub G6 campaigns use exactly the registered 20-episode block")
    first = GITHUB_SEED_BASE + run_number * GITHUB_EPISODES_PER_RUN
    return validate_fresh_seed_range(first, episodes)


def write_campaign_provenance(
    root, *, first_seed, episodes, source_run_id, source_run_number, design_sha256
):
    """Bind the actual seed-bearing datasets/configs/data bytes and completed replay result."""
    root = Path(root)
    first, last = validate_fresh_seed_range(first_seed, episodes)
    if (source_run_id is None) != (source_run_number is None):
        raise ValueError("GitHub source run id and run number must be supplied together")
    if source_run_id is not None:
        if type(source_run_id) is not int or source_run_id <= 0:
            raise ValueError("source_run_id must be a positive integer")
        if (first, last) != workflow_seed_range(source_run_number, episodes):
            raise ValueError(
                "Campaign seed range does not match its unique GitHub workflow run number"
            )
    result_path = root / "selection_result.json"
    if source_run_id is not None and (
        result_path.is_symlink()
        or not result_path.is_file()
        or design_sha256 != MAGNITUDE_V2_SHA256
    ):
        raise ValueError("Reportable G6 campaigns require the frozen magnitude_v2 result file")
    result_sha256 = file_sha256(result_path) if result_path.is_file() else None
    episodes_manifest = []
    for seed in range(first, last + 1):
        directory = root / f"episode-{seed}"
        verify_dataset(directory)
        manifest_path, config_path = directory / "manifest.json", directory / "foundation.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("seed") != seed:
            raise ValueError(f"Episode {seed} dataset manifest seed mismatch")
        episodes_manifest.append(
            {
                "seed": seed,
                "manifest_sha256": file_sha256(manifest_path),
                "foundation_sha256": file_sha256(config_path),
                "data_sha256": {
                    role: file_sha256(directory / entry["path"])
                    for role, entry in manifest["files"].items()
                },
            }
        )
    receipt = {
        "schema_version": 1,
        "kind": "ouroboros-g6-campaign-provenance",
        "source_run_id": source_run_id,
        "source_run_number": source_run_number,
        "first_seed": first,
        "last_seed": last,
        "design_sha256": design_sha256,
        "result_sha256": result_sha256,
        "episodes": episodes_manifest,
    }
    write_once(root / "campaign_provenance.json", receipt)
    return receipt


def prepare(root, *, episodes, first_seed, model_path):
    validate_fresh_seed_range(first_seed, episodes)
    root.mkdir(parents=True, exist_ok=True)
    database = str(root / "experiments.sqlite3")
    configs = []
    for seed in range(first_seed, first_seed + episodes):
        directory = root / f"episode-{seed}"
        write_dataset(
            directory,
            seed=seed,
            model_path=model_path,
            profile="compact",
            budget=COMPACT_CAMPAIGN_BUDGET,
        )
        path = directory / "foundation.json"
        config = json.loads(path.read_text())
        config["database"] = database
        config["output_dir"] = str(root / "runs" / f"episode-{seed}")
        path.write_text(json.dumps(config, indent=2, sort_keys=True))
        configs.append(str(path))
    return database, configs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument(
        "--first-seed",
        type=int,
        required=True,
        help="First seed in a fresh block; GitHub runs derive this from their unique workflow run number",
    )
    parser.add_argument("--source-run-id", type=int)
    parser.add_argument("--source-run-number", type=int)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--batch",
        type=int,
        default=7,
        help=(
            "campaign cycles per invocation; the family-correction budget allows 7 "
            "(7 cycles x 2 repeats x 3 gates = 42 <= family_size 44), so 8 is refused"
        ),
    )
    parser.add_argument("--analyse", action="store_true", help="Run the frozen replay at the end")
    parser.add_argument(
        "--design",
        default="binary_v1",
        choices=("binary_v1", "magnitude_v2"),
        help="Which frozen selection design to replay; the design is never changed here",
    )
    arguments = parser.parse_args()
    if not 1 <= arguments.batch <= 7:
        raise SystemExit(
            "A campaign holds at most 7 cycles per invocation: the family-correction budget "
            "covers 7 x 2 repeats x 3 gate checks = 42 of 44"
        )
    try:
        seed_range = validate_fresh_seed_range(arguments.first_seed, arguments.episodes)
        if (arguments.source_run_id is None) != (arguments.source_run_number is None):
            raise ValueError("--source-run-id and --source-run-number must be supplied together")
        if arguments.source_run_id is not None:
            if type(arguments.source_run_id) is not int or arguments.source_run_id <= 0:
                raise ValueError("--source-run-id must be a positive integer")
            if seed_range != workflow_seed_range(arguments.source_run_number, arguments.episodes):
                raise ValueError(
                    "GitHub campaign seeds must derive from the source workflow run number"
                )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if arguments.source_run_id is not None and (
        not arguments.analyse or arguments.design != "magnitude_v2"
    ):
        raise SystemExit("GitHub reportable campaigns require the frozen magnitude_v2 analysis")
    if arguments.analyse and arguments.episodes < 20:
        raise SystemExit("magnitude_v2 confirmation requires at least 20 logged fresh episodes")

    frozen = design_magnitude() if arguments.design == "magnitude_v2" else design()
    if arguments.design == "magnitude_v2" and identity(frozen) != MAGNITUDE_V2_SHA256:
        raise SystemExit("Frozen magnitude_v2 design hash changed; refusing to collect episodes")

    root = Path(arguments.workdir).absolute()
    if root.exists() or root.is_symlink():
        raise SystemExit("Campaign workdir must be new; never reuse consumed episodes or a ledger")
    root.mkdir(parents=True)
    predeclared = write_once(root / "selection_design_predeclared.json", frozen)
    print(
        f"=== selection design frozen before data collection: {predeclared['content_sha256']}",
        flush=True,
    )
    database, configs = prepare(
        root,
        episodes=arguments.episodes,
        first_seed=arguments.first_seed,
        model_path=arguments.model,
    )
    for start in range(0, len(configs), arguments.batch):
        chunk = configs[start : start + arguments.batch]
        print(f"=== campaign {start // arguments.batch + 1}: {len(chunk)} cycles", flush=True)
        print(json.dumps(run_campaign(chunk, max_cycles=len(chunk)))[:400], flush=True)

    ledger = sqlite3.connect(database, timeout=10)
    episodes_logged = ledger.execute(
        "select count(*) from (select distinct experiment_id from candidates)"
    ).fetchone()[0]
    print(f"=== {episodes_logged} episodes with a logged candidate set")
    ledger.close()
    if arguments.analyse:
        if episodes_logged != arguments.episodes:
            raise RuntimeError(
                f"Expected {arguments.episodes} complete candidate episodes, observed "
                f"{episodes_logged}; refusing to report an incomplete replay"
            )
        memory = ExperimentMemory(database, readonly=True)
        try:
            replay = analyse_magnitude if arguments.design == "magnitude_v2" else analyse
            result = replay(memory, directory=root / "selection")
        finally:
            memory.close()
        if result["design_sha256"] != predeclared["content_sha256"]:
            raise RuntimeError("Analysis design differs from the pre-run frozen design")
        write_once(root / "selection_result.json", result)
        if arguments.source_run_id is not None:
            write_campaign_provenance(
                root,
                first_seed=arguments.first_seed,
                episodes=arguments.episodes,
                source_run_id=arguments.source_run_id,
                source_run_number=arguments.source_run_number,
                design_sha256=predeclared["content_sha256"],
            )
        print(json.dumps(result, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
