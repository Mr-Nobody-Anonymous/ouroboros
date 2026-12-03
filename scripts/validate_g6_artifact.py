"""Validate a downloaded G6 report against its source-run API record and episode artifacts.

Standard library only: this runs in the report-only workflow without installing the ML stack.
The legacy magnitude_v2 run predates the per-campaign receipt and did not upload role data files;
its seed declarations are checked against the registered source run plus per-episode manifests.
Future runs must carry the full hash-bound campaign_provenance.json receipt and role files.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

DESIGN_SHA256 = "f166076cfc02432e604bf089056006da3e2589c7425df42fa8f19afb9caa43e5"
EXPECTED_BRANCH = "arena/57d9eb74-ouroboros"
EXPECTED_WORKFLOW = ".github/workflows/g6-magnitude-v2.yml"
EXPECTED_JOB = "magnitude-v2-replay"
EXPECTED_EPISODES = 20
ROLES = (
    "train",
    "practice",
    "validation",
    "reserved",
    "final",
    "robustness",
    "retention",
    "followup",
)


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON number is not permitted: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(path, *, max_bytes=16 * 1024**2):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError(f"Expected a bounded regular artifact file: {path}")
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def _canonical_sha(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _load_registry(path=None):
    path = Path(path) if path else Path(__file__).with_name("g6_seed_registry.json")
    registry = _json(path, max_bytes=1024**2)
    if (
        not isinstance(registry, dict)
        or set(registry) != {"schema_version", "github_campaign_seed_policy", "consumed_ranges"}
        or type(registry["schema_version"]) is not int
        or registry["schema_version"] != 1
    ):
        raise ValueError("Invalid G6 seed registry schema")
    policy = registry["github_campaign_seed_policy"]
    if (
        not isinstance(policy, dict)
        or set(policy) != {"kind", "base", "episodes_per_run", "reruns_allowed"}
        or policy["kind"] != "workflow-run-number"
        or type(policy["base"]) is not int
        or policy["base"] < 0
        or type(policy["episodes_per_run"]) is not int
        or policy["episodes_per_run"] != EXPECTED_EPISODES
        or policy["reruns_allowed"] is not False
    ):
        raise ValueError("Unsupported G6 workflow seed policy")
    if not isinstance(registry["consumed_ranges"], list):
        raise ValueError("G6 consumed seed ranges must be a list")
    ranges = []
    for row in registry["consumed_ranges"]:
        required = {
            "first_seed",
            "last_seed",
            "source_run_id",
            "source_run_number",
            "source_branch",
            "design_sha256",
            "legacy",
        }
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError("Invalid G6 consumed-range entry")
        first, last = row["first_seed"], row["last_seed"]
        if type(first) is not int or type(last) is not int or first < 0 or last < first:
            raise ValueError("Invalid consumed G6 seed range")
        for key in ("source_run_id", "source_run_number"):
            value = row[key]
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"Invalid consumed-range {key}")
        if row["source_branch"] is not None and (
            not isinstance(row["source_branch"], str) or not row["source_branch"]
        ):
            raise ValueError("Invalid consumed-range source branch")
        if row["design_sha256"] is not None and not _is_sha(row["design_sha256"]):
            raise ValueError("Invalid consumed-range design hash")
        if type(row["legacy"]) is not bool:
            raise ValueError("Consumed-range legacy marker must be boolean")
        ranges.append(row)
    ordered = sorted(ranges, key=lambda row: row["first_seed"])
    if any(left["last_seed"] >= right["first_seed"] for left, right in zip(ordered, ordered[1:])):
        raise ValueError("G6 consumed seed registry contains overlapping ranges")
    return policy, ordered


def validate_source(source, registry):
    """Refuse source runs except the current branch or an explicitly registered legacy run."""
    required = {
        "run_id",
        "run_number",
        "run_attempt",
        "conclusion",
        "head_branch",
        "head_sha",
        "workflow_path",
        "campaign_job_name",
        "campaign_job_conclusion",
    }
    if not isinstance(source, dict) or set(source) != required:
        raise ValueError("Incomplete/unexpected GitHub source-run metadata")
    _positive_int(source["run_id"], "source run id")
    _positive_int(source["run_number"], "source run number")
    if _positive_int(source["run_attempt"], "source run attempt") != 1:
        raise ValueError("Campaign source was rerun; a new workflow run is required")
    if source["conclusion"] != "success":
        raise ValueError("Source workflow run did not succeed")
    legacy = [row for row in registry if row["source_run_id"] == source["run_id"]]
    allowed_branches = {EXPECTED_BRANCH, "main"}
    if len(legacy) == 1 and legacy[0]["source_branch"]:
        allowed_branches.add(legacy[0]["source_branch"])
    if source["head_branch"] not in allowed_branches:
        raise ValueError(
            "Source run is not from the active or explicitly registered legacy campaign branch"
        )
    if (
        not isinstance(source["head_sha"], str)
        or re.fullmatch(r"[0-9a-fA-F]{40}", source["head_sha"]) is None
    ):
        raise ValueError("Source run head commit is not a full Git SHA")
    if source["workflow_path"] != EXPECTED_WORKFLOW:
        raise ValueError("Source run is not from the G6 magnitude_v2 workflow")
    if source["campaign_job_name"] != EXPECTED_JOB:
        raise ValueError("Source workflow does not identify the G6 campaign job")
    if source["campaign_job_conclusion"] != "success":
        raise ValueError("The G6 campaign job did not complete successfully")
    return source


def _regular_artifact(path, root):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular, nonsymlinked campaign artifact: {path}")
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Campaign artifact escapes the downloaded evidence root")
    return path


def _locate_unique(root, filename, *, required=True):
    matches = [path for path in root.rglob(filename) if path.is_file()]
    if not matches and not required:
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected one {filename}, found {len(matches)}")
    return _regular_artifact(matches[0], root)


def _validate_result(root):
    result_path = _locate_unique(root, "selection_result.json")
    result = _json(result_path)
    if (
        not isinstance(result, dict)
        or result.get("design_sha256") != DESIGN_SHA256
        or type(result.get("episodes")) is not int
        or result["episodes"] != EXPECTED_EPISODES
        or type(result.get("episodes_logged")) is not int
        or result["episodes_logged"] != EXPECTED_EPISODES
        or result.get("status") != "estimated"
    ):
        raise ValueError("Artifact does not contain a complete 20-episode magnitude_v2 replay")
    design_path = _locate_unique(root, "selection_design_predeclared.json")
    design = _json(design_path, max_bytes=1024**2)
    if not isinstance(design, dict) or _canonical_sha(design) != DESIGN_SHA256:
        raise ValueError("Artifact predeclared design does not match the frozen magnitude_v2 hash")
    if result.get("design") != design:
        raise ValueError("Analysis result disagrees with the predeclared design")
    binding = result.get("design_binding")
    if not isinstance(binding, dict) or binding.get("content_sha256") != DESIGN_SHA256:
        raise ValueError("Analysis result is not bound to its frozen design")
    magnitude_design_path = _locate_unique(root, "selection_design_magnitude.json")
    if _json(magnitude_design_path, max_bytes=1024**2) != design:
        raise ValueError("Analysis design file disagrees with the predeclared design")

    policies = design.get("policies")
    if not isinstance(policies, list) or len(policies) != 3 or len(set(policies)) != 3:
        raise ValueError("Frozen magnitude_v2 policy list is malformed")
    selections = result.get("selections")
    if not isinstance(selections, list) or len(selections) != EXPECTED_EPISODES:
        raise ValueError("Selection replay lacks 20 logged episode identities")
    if (
        any(
            not isinstance(row, dict)
            or not isinstance(row.get("experiment_id"), str)
            or not row["experiment_id"]
            or not isinstance(row.get("choices"), dict)
            or set(row["choices"]) != set(policies)
            for row in selections
        )
        or len({row["experiment_id"] for row in selections}) != EXPECTED_EPISODES
    ):
        raise ValueError("Selection replay lacks 20 distinct, complete policy-choice records")

    selected = {policy: [] for policy in policies}
    for row in selections:
        for policy in policies:
            choice = row["choices"][policy]
            if (
                not isinstance(choice, dict)
                or type(choice.get("ordinal")) is not int
                or choice["ordinal"] < 0
                or not isinstance(choice.get("family"), str)
                or not choice["family"]
            ):
                raise ValueError("Replay contains an invalid selected-candidate record")
            delta = choice.get("practice_delta")
            if type(delta) not in (int, float) or not math.isfinite(delta) or abs(delta) > 1:
                raise ValueError("Replay candidate practice delta is outside [-1, 1]")
            selected[policy].append(float(delta))

    recorded = result.get("mean_practice_delta")
    means = result.get("mean_by_policy")
    if (
        not isinstance(recorded, dict)
        or set(recorded) != set(policies)
        or not isinstance(means, dict)
        or set(means) != set(policies)
    ):
        raise ValueError("Replay mean scores do not match the frozen policy set")
    for policy in policies:
        values = recorded[policy]
        if (
            not isinstance(values, list)
            or len(values) != EXPECTED_EPISODES
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
            or any(
                not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                for a, b in zip(values, selected[policy])
            )
        ):
            raise ValueError("Per-policy episode scores disagree with the selected candidates")
        mean = means[policy]
        expected_mean = sum(selected[policy]) / EXPECTED_EPISODES
        if (
            type(mean) not in (int, float)
            or not math.isfinite(mean)
            or not -1 <= mean <= 1
            or not math.isclose(mean, expected_mean, rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError("Replay policy mean disagrees with its selected-candidate scores")

    contrast = result.get("primary_minus_null")
    primary, null = design.get("primary"), design.get("null")
    if (
        not isinstance(contrast, dict)
        or contrast.get("primary") != primary
        or contrast.get("null") != null
    ):
        raise ValueError("Replay contrast does not match the frozen primary/null policies")
    for key in ("mean_difference", "median_difference", "raw_mean_difference", "p_value"):
        value = contrast.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Replay contrast has invalid {key}")
    if not 0 <= contrast["p_value"] <= 1:
        raise ValueError("Replay p-value is outside [0, 1]")
    floor = design.get("noise_floor")
    if (
        type(floor) not in (int, float)
        or not math.isfinite(floor)
        or not 0 <= floor < 0.5
        or contrast.get("noise_floor") != floor
    ):
        raise ValueError("Replay noise floor does not match the frozen design")

    raw = [a - b for a, b in zip(selected[primary], selected[null])]
    differences = [0.0 if abs(value) < floor else value for value in raw]
    ordered = sorted(differences)
    midpoint = EXPECTED_EPISODES // 2
    median = (ordered[midpoint - 1] + ordered[midpoint]) / 2
    expected_mean_difference = means[primary] - means[null]
    if (
        not math.isclose(
            contrast["mean_difference"], expected_mean_difference, rel_tol=1e-12, abs_tol=1e-12
        )
        or not math.isclose(
            contrast["raw_mean_difference"],
            sum(raw) / EXPECTED_EPISODES,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        or not math.isclose(contrast["median_difference"], median, rel_tol=1e-12, abs_tol=1e-12)
    ):
        raise ValueError("Replay contrast summaries disagree with the selected episode scores")
    counts = [
        sum(value > 0 for value in differences),
        sum(value < 0 for value in differences),
        sum(value == 0 for value in differences),
    ]
    recorded_counts = [
        contrast.get(key) for key in ("episodes_primary_better", "episodes_null_better", "ties")
    ]
    if recorded_counts != counts or sum(counts) != EXPECTED_EPISODES:
        raise ValueError("Replay sign counts disagree with the frozen noise-floor rule")

    nonzero = [value for value in differences if value != 0]
    expected_method = (
        "exact-problem-sign-flips"
        if len(nonzero) <= 16
        else "monte-carlo-problem-sign-flips-plus-one"
    )
    if contrast.get("method") != expected_method:
        raise ValueError("Replay sign-flip method disagrees with the number of nonzero episodes")
    if len(nonzero) <= 16:
        observed = sum(nonzero)
        total = 1 << len(nonzero)
        extreme = 0
        for mask in range(total):
            flipped = sum(
                value if mask & (1 << index) else -value for index, value in enumerate(nonzero)
            )
            extreme += flipped >= observed - 1e-12
        expected_p = extreme / total if total else 1.0
        if not math.isclose(contrast["p_value"], expected_p, rel_tol=0, abs_tol=1e-15):
            raise ValueError(
                "Exact sign-flip p-value disagrees with the frozen episode differences"
            )
    else:
        scaled = contrast["p_value"] * 10001
        if not math.isclose(scaled, round(scaled), rel_tol=0, abs_tol=1e-8):
            raise ValueError("Monte Carlo p-value does not use the frozen plus-one correction")

    decisive = contrast["p_value"] <= design["alpha"] and median > 0
    expected_decision = "policy_better_on_replay" if decisive else "not_established"
    if (
        result.get("decision") != expected_decision
        or result.get("improved_future_selection_demonstrated") is not decisive
    ):
        raise ValueError("Replay decision disagrees with the frozen positive-median rule")
    return result, result_path, design


def _episode_dirs(root):
    manifests = [path for path in root.rglob("manifest.json") if path.is_file()]
    episodes = []
    for manifest_path in manifests:
        parent = manifest_path.parent
        if not re.fullmatch(r"episode-[0-9]+", parent.name):
            continue
        _regular_artifact(manifest_path, root)
        episodes.append(parent)
    if len(episodes) != EXPECTED_EPISODES:
        raise ValueError(f"Expected 20 episode manifests; found {len(episodes)}")
    seeds = []
    for episode in episodes:
        manifest_path = episode / "manifest.json"
        manifest = _json(manifest_path, max_bytes=4 * 1024**2)
        if (
            not isinstance(manifest, dict)
            or manifest.get("kind") != "ouroboros-owned-research-dataset"
            or manifest.get("generator") != "ouroboros-owned-template-v1"
            or manifest.get("profile") != "compact"
        ):
            raise ValueError("Unexpected G6 episode dataset manifest")
        seed = manifest.get("seed")
        if type(seed) is not int or not 0 <= seed < 2**31 - 1:
            raise ValueError("Episode dataset manifest has an invalid seed")
        if episode.name != f"episode-{seed}":
            raise ValueError(f"Episode directory/manifest seed mismatch: {episode.name} vs {seed}")
        if not _is_sha(manifest.get("dataset_sha256")):
            raise ValueError("Episode manifest has no dataset fingerprint")
        files = manifest.get("files")
        if not isinstance(files, dict) or set(files) != set(ROLES):
            raise ValueError("Episode manifest does not bind all eight dataset roles")
        config_path = _regular_artifact(episode / "foundation.json", root)
        config = _json(config_path, max_bytes=1024**2)
        if (
            not isinstance(config, dict)
            or not isinstance(config.get("data"), dict)
            or set(config["data"]) != set(ROLES)
        ):
            raise ValueError("Episode foundation config does not name all eight roles")
        local_files, available = {}, []
        for role in ROLES:
            entry = files[role]
            if (
                not isinstance(entry, dict)
                or set(entry) != {"path", "sha256", "count"}
                or entry["path"] != f"data/{role}.json"
                or not _is_sha(entry["sha256"])
                or type(entry["count"]) is not int
                or entry["count"] <= 0
                or config["data"][role] != entry["path"]
            ):
                raise ValueError(f"Invalid {role} role binding in episode {seed}")
            path = episode / entry["path"]
            if path.exists() or path.is_symlink():
                _regular_artifact(path, root)
                if _file_sha(path) != entry["sha256"]:
                    raise ValueError(f"Episode {seed} {role} data checksum mismatch")
                rows = _json(path)
                if not isinstance(rows, list) or len(rows) != entry["count"]:
                    raise ValueError(f"Episode {seed} {role} data count mismatch")
                local_files[role] = rows
                available.append(role)
        if available and len(available) != len(ROLES):
            raise ValueError("Episode has only a partial copy of its role data files")
        if len(available) == len(ROLES):
            if _canonical_sha(local_files) != manifest["dataset_sha256"]:
                raise ValueError(f"Episode {seed} role files disagree with the dataset fingerprint")
        seeds.append(seed)
    seeds.sort()
    if seeds != list(range(seeds[0], seeds[0] + EXPECTED_EPISODES)):
        raise ValueError("Episode manifest seeds are not one contiguous, nonreused 20-seed block")
    return seeds


def _validate_campaign_receipt(root, source, result_path, design, seeds, policy, registry):
    receipt_path = _locate_unique(root, "campaign_provenance.json", required=False)
    registered_legacy = [
        row for row in registry if row["source_run_id"] == source["run_id"] and row["legacy"]
    ]
    overlaps = [
        row for row in registry if seeds[0] <= row["last_seed"] and seeds[-1] >= row["first_seed"]
    ]
    if overlaps and not (
        len(overlaps) == 1
        and len(registered_legacy) == 1
        and overlaps[0] == registered_legacy[0]
        and seeds == list(range(overlaps[0]["first_seed"], overlaps[0]["last_seed"] + 1))
    ):
        raise ValueError("Episode seeds overlap a previously consumed G6 seed range")
    if receipt_path is None:
        if len(registered_legacy) != 1:
            raise ValueError("A fresh source run must include campaign_provenance.json")
        legacy = registered_legacy[0]
        if (
            seeds != list(range(legacy["first_seed"], legacy["last_seed"] + 1))
            or legacy["design_sha256"] != DESIGN_SHA256
        ):
            raise ValueError("Legacy source run seeds/design do not match its registered range")
        return {"kind": "legacy episode-manifest verification", "seed_range_registered": True}

    receipt = _json(receipt_path, max_bytes=4 * 1024**2)
    required = {
        "schema_version",
        "kind",
        "source_run_id",
        "source_run_number",
        "first_seed",
        "last_seed",
        "design_sha256",
        "result_sha256",
        "episodes",
    }
    if (
        not isinstance(receipt, dict)
        or set(receipt) != required
        or type(receipt["schema_version"]) is not int
        or receipt["schema_version"] != 1
        or receipt["kind"] != "ouroboros-g6-campaign-provenance"
    ):
        raise ValueError("Invalid G6 campaign provenance receipt")
    if (
        receipt["source_run_id"] != source["run_id"]
        or receipt["source_run_number"] != source["run_number"]
    ):
        raise ValueError("Campaign receipt source run/run-number mismatch")
    if receipt["design_sha256"] != DESIGN_SHA256 or receipt["result_sha256"] != _file_sha(
        result_path
    ):
        raise ValueError("Campaign receipt result/design checksum mismatch")
    if (
        type(receipt["first_seed"]) is not int
        or type(receipt["last_seed"]) is not int
        or receipt["first_seed"] != seeds[0]
        or receipt["last_seed"] != seeds[-1]
    ):
        raise ValueError("Campaign receipt seed range disagrees with episode manifests")
    episodes = receipt["episodes"]
    if not isinstance(episodes, list) or len(episodes) != EXPECTED_EPISODES:
        raise ValueError("Campaign receipt must bind 20 episode datasets")
    by_seed = {
        row["seed"]: row
        for row in episodes
        if isinstance(row, dict) and type(row.get("seed")) is int
    }
    if len(by_seed) != EXPECTED_EPISODES or set(by_seed) != set(seeds):
        raise ValueError("Campaign receipt episodes do not match the dataset seed block")
    for seed in seeds:
        row = by_seed[seed]
        if set(row) != {"seed", "manifest_sha256", "foundation_sha256", "data_sha256"}:
            raise ValueError("Invalid per-episode campaign provenance fields")
        episode = root / f"episode-{seed}"
        if row["manifest_sha256"] != _file_sha(episode / "manifest.json") or row[
            "foundation_sha256"
        ] != _file_sha(episode / "foundation.json"):
            raise ValueError(f"Campaign receipt manifest/config binding mismatch for seed {seed}")
        manifest = _json(episode / "manifest.json", max_bytes=4 * 1024**2)
        expected_data = {role: manifest["files"][role]["sha256"] for role in ROLES}
        if row["data_sha256"] != expected_data:
            raise ValueError(f"Campaign receipt role hashes disagree for seed {seed}")
        for role in ROLES:
            data_path = episode / manifest["files"][role]["path"]
            if not data_path.is_file() or _file_sha(data_path) != expected_data[role]:
                raise ValueError(f"Campaign receipt lacks verified {role} data for seed {seed}")

    if any(seeds[0] <= row["last_seed"] and seeds[-1] >= row["first_seed"] for row in registry):
        raise ValueError("Episode seeds overlap a previously consumed G6 seed range")
    expected_first = policy["base"] + source["run_number"] * policy["episodes_per_run"]
    if seeds != list(range(expected_first, expected_first + EXPECTED_EPISODES)):
        raise ValueError(
            "Episode seed range does not derive from the unique source workflow run number"
        )
    return {
        "kind": "hash-bound campaign receipt and role-file verification",
        "seed_range_registered": False,
    }


def validate_artifact(root, source, *, registry_path=None):
    root = Path(root).absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Downloaded G6 artifact root must be a real directory")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Downloaded G6 artifact contains a symlink")
    policy, registry = _load_registry(registry_path)
    source = validate_source(source, registry)
    result, result_path, design = _validate_result(root)
    seeds = _episode_dirs(root)
    receipt = _validate_campaign_receipt(root, source, result_path, design, seeds, policy, registry)
    if not any(seeds[0] <= row["last_seed"] and seeds[-1] >= row["first_seed"] for row in registry):
        expected_first = policy["base"] + source["run_number"] * policy["episodes_per_run"]
        if seeds[0] != expected_first:
            raise ValueError("Fresh episode seeds do not match the source workflow run number")
    return {
        "source_run_id": source["run_id"],
        "source_run_number": source["run_number"],
        "source_head_sha": source["head_sha"],
        "first_seed": seeds[0],
        "last_seed": seeds[-1],
        "seeds": seeds,
        "seed_provenance": receipt,
        "design_sha256": result["design_sha256"],
        "episodes": result["episodes"],
        "episodes_logged": result["episodes_logged"],
        "decision": result["decision"],
        "mean_by_policy": result["mean_by_policy"],
        "primary_minus_null": result["primary_minus_null"],
        "frozen_design": design,
        "scope": "offline replay of logged candidates; not online learning or general capability evidence",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--source-metadata", required=True)
    parser.add_argument("--output")
    parser.add_argument("--seed-registry")
    args = parser.parse_args(argv)
    source = _json(args.source_metadata, max_bytes=1024**2)
    validated = validate_artifact(args.artifact_root, source, registry_path=args.seed_registry)
    encoded = json.dumps(validated, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        path = Path(args.output)
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite validation report: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"G6 artifact validation failed: {exc}") from exc
