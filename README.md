<p align="center">
  <img src="docs/assets/ouroboros.png" alt="Ouroboros: a circuit-patterned serpent biting its tail" width="190">
</p>

<h1 align="center">Ouroboros</h1>
<p align="center"><strong>Local model research, with guardrails and receipts.</strong></p>
<p align="center">Propose → adapt → independently measure → accept, reject, or roll back</p>
<p align="center">
  <img alt="Python 3.10 to 3.12" src="https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&amp;logoColor=white">
  <img alt="Local first" src="https://img.shields.io/badge/Runtime-local--first-2E8B57">
  <img alt="MIT licensed code" src="https://img.shields.io/badge/Code%20license-MIT-555555">
  <img alt="CPU quickstart" src="https://img.shields.io/badge/Quickstart-CPU%20tested-6A5ACD">
</p>

Ouroboros is an experimental toolkit for **bounded, measurable model adaptation**. It includes
small-model weight editing, a typed research lab, controlled training studies, and a finite
multi-cycle coordinator. Local workers make candidate changes; a separate controller measures
results and keeps the evidence. The small CPU quickstart needs no API key or GPU, and model
provisioning is an explicit, hash-checked step.

> [!IMPORTANT]
> This project has **not** demonstrated autonomous model improvement. Real pretrained-model
> attempts have produced no beneficial model-authored edit; runs may reject every candidate, and
> they have. A successful command means an experiment completed, **not** that the model improved.
> Generated Python is not executed, and this toolkit is not an operating-system sandbox.

**Start here:** [Quickstart](#quickstart-cpu) · [Choose a workflow](#choose-a-workflow) ·
[Measured results](#what-has-been-measured) · [Safety and scope](#safety-and-scientific-claims) ·
[Testing](#develop-and-verify)

**Guides:** [Self-editing](docs/SELF_EDITING.md) · [Research Lab](docs/RESEARCH_LAB.md) ·
[Discovery experiments](docs/DISCOVERY_EXPERIMENTS.md) · [Research foundation](docs/RESEARCH_FOUNDATION.md) ·
[Self-evolution campaigns](docs/SELF_EVOLUTION.md) · [Paper-gap audit](docs/PAPER_PARITY.md) ·
[MCP](docs/MCP.md) · [Related systems](docs/RELATED_SELF_IMPROVEMENT_SYSTEMS.md)

## Quickstart (CPU)

Requirements: Python **3.10–3.12**, Git, a few GB of free RAM, and disk space for the ML environment
and local model. The installer creates a project-local `.venv`; it does not download a model.

```bash
git clone --single-branch --branch main https://github.com/Mr-Nobody-Anonymous/ouroboros.git
cd ouroboros
python scripts/install.py --profile llm
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Create local configs and explicitly fetch the pinned smoke model.
ouroboros init ouroboros-lab
ouroboros models fetch-smoke --directory ouroboros-lab/models/smollm2

# Inspect the plan first, then run the bounded experiment.
ouroboros self-edit --config ouroboros-lab/self_edit.json --check-only
ouroboros self-edit --config ouroboros-lab/self_edit.json
```

The smoke model is **SmolLM2-135M-Instruct**, dequantized from a Q4_1 distribution—not the
original full-precision checkpoint. The pinned 98 MB GGUF is converted locally to about 542 MB of
float32 safetensors. Source commit, input checksum, conversion and output hashes are recorded;
model files and caches stay out of Git. Review the model's Apache-2.0 terms before reuse. See the
[model setup and troubleshooting guide](docs/SELF_EDITING.md).

The **0.5 source is merged into `main`**; the existing [v0.3.0 pre-release](https://github.com/Mr-Nobody-Anonymous/ouroboros/releases/tag/v0.3.0)
does not contain these newer features. This repository checkout is not a released 0.5 package.

### What does `self-edit` do?

1. Validates separate practice, validation and final-test files; loads local safetensors.
2. Measures a real validation baseline.
3. Lets the target model choose from a **finite menu** of small MLP ablations.
4. Enforces changed-entry, norm, patch-byte and retention limits.
5. Keeps only strictly improved candidates in memory; rejects and undoes the rest.
6. Uses the final-test role once, then restores the accepted chain too.

The source model files are never overwritten. Accepted patches, if any, are stored separately and
must be explicitly replayed in order. The report records choices, measurements, decisions and
restoration fingerprints. **Exit 0 means completed, not improved.**

## Choose a workflow

| If you want to… | Start with | What it does—and does not do |
| --- | --- | --- |
| Try a small model-authored weight edit | `ouroboros self-edit` | Finite menu, measured gates and rollback; not open-ended self-rewriting. |
| Test structured numerical experiments | `ouroboros lab run` | Separates editor and target, provides typed read/edit actions and independent checks; does not execute generated Python. |
| Study hypotheses and iterative feedback | `ouroboros lab experiment` | Logs proposals and measured practice feedback; valid JSON or a plausible explanation is not evidence of a useful edit. |
| Train and compare bounded recipes | `ouroboros research run` | Uses separate researcher/executor/evaluator processes, fresh training workers and predeclared gates. |
| Coordinate several fresh cycles | `ouroboros evolve plan|check|run` | Shares verified experience across a finite campaign while each cycle starts from the same pinned base. |
| Inspect a model or run ordinary local SFT | `ouroboros weights` / `ouroboros run` | Bounded inspection/trials or a local training config; GPU QLoRA is not established here. |
| Use it from an agent | `ouroboros-mcp` | Local stdio MCP, read-only by default; execution requires explicit allowlists. |
| Try the lightweight demo | `ouroboros demo` | A NumPy color-label classifier—not an LLM or model-improvement result. |

The paths above are **separate experiments**, not one automatically integrated self-modifying agent.
For background on how their claims differ, see the [related-systems map](docs/RELATED_SELF_IMPROVEMENT_SYSTEMS.md).

## Research Lab

The Lab is for controlled, model-authored experiments rather than a free-form shell. A frozen editor
proposes typed actions against a separate target; the host owns evaluation, budgets, receipts and
rollback.

Highlights:

- **19 research actions / 7 numerical operators**, including bounded model reads, measured
  contrasts, writer ranking, atomic multi-tensor edits, projections/clipping and saved alternatives.
- Paired seeded evaluation, random/no-op/layer controls, strength sweeps and problem-clustered
  uncertainty.
- Once-only sealed reserved validation, confirm/withdraw, a fixed evaluation plan and separate
  final testing.
- Exact reversible bundles bound to the target state, explicit dataset import, JSON CLI and
  allowlisted MCP execution.

The older finite-menu weight-edit loop is **not** the self-rewriting paper's workflow. The
[source-linked parity audit](docs/PAPER_PARITY.md) compares 24 paper claims and eight related
experiments, marking each as implemented, partial, missing or unrun.

```bash
# The quickstart's `ouroboros init` also creates the Lab config.
ouroboros lab tools
ouroboros lab run --config ouroboros-lab/research_lab.json --check-only
ouroboros lab diagnose --config ouroboros-lab/research_lab.json  # practice only
ouroboros lab run --config ouroboros-lab/research_lab.json
```

A real 135M editor attempt initially produced **zero valid actions**. In a separate follow-up,
unconstrained decoding produced zero valid commands in four replies; schema-constrained decoding
produced three read-only inventory calls, then stalled. Neither authored an edit or demonstrated a
gain. Scripted action traces are protocol tests, not model capability evidence. See the
[Lab results](docs/RESEARCH_LAB.md) and [editor experiments](docs/EDITOR_EXPERIMENTS.md).

### Closed-loop discovery

The opt-in discovery profile adds hypotheses, gradient inspection, checkpoint comparisons,
evaluation, rollback, failure analysis, experiment logging and explicit stop/abstain actions.
Every attempted edit is tied to a prospective hypothesis and a numerical audit. Gradient help is
labeled as assistance; it is not presented as autonomous discovery.

```bash
# Build a fresh discovery scaffold and inspect available tools.
ouroboros init ouroboros-discovery --discovery
ouroboros lab tools --discovery

# Run the declared local study against the receipt-verified model.
ouroboros lab experiment --model-dir ouroboros-lab/models/smollm2 \
  --data-dir ouroboros-discovery/discovery \
  --workdir outputs/discovery-135m-01 --profile 135m
```

The fixed study has **240 examples across four categories**, including 60 independently authored
GSM8K problems, two seeds and eleven control/ablation arms per seed. Development seals before its
first look; reserved confirms independently; final never reselects; retention checks a fixed
subsequent edit. A conservative 44-submission family correction, strict accuracy gain and
zero-per-category forgetting rule apply.

**Measured status:** the 360M study completed 22 arms and 64 model-editor replies, with zero
model-authored numerical edits and zero accepted candidates. Host gradient controls made real
changes but harmed practice and rolled back. The 135M study was OOM-killed after seven completed
arms; it was not silently resumed. See [reviewed results](docs/DISCOVERY_RESULTS.md) and the
[protocol](docs/DISCOVERY_EXPERIMENTS.md).

## Research foundation

`ouroboros research` separates the **researcher, executor and evaluator**. A host reference or local
model emits versioned typed proposals; fixed workers train candidate LoRA, full-SFT or distillation
recipes; the controller freezes the plan and gate set before inference; independent workers score
validation, reserved, final, robustness and retention roles. Selection uses worst-seed practice
performance. Model narratives are stored as unverified claims, not evidence.

```bash
ouroboros research tools
ouroboros research deepseek
ouroboros research init ouroboros-research --model-path /path/to/local/model
ouroboros research run --config ouroboros-research/foundation.json --check-only
ouroboros research run --config ouroboros-research/foundation.json
ouroboros research verify-run --report ouroboros-research/runs/<run>/research.json
ouroboros research history --database ouroboros-research/experiments.sqlite3
```

The controller freezes model, code, data and budget bindings; hidden prompts are consumed before
inference and cannot be reopened; reports are write-once; an append-only SQLite chain is the
research ledger. Interrupted work is not resumed against spent holdouts. New `staged` configs can
opt into a strict per-domain held-out-transfer floor; historical configs and results are not
retroactively changed. See [the architecture and measured runs](docs/RESEARCH_FOUNDATION.md).

## Bounded self-evolution campaigns

`ouroboros evolve` coordinates a finite list of research-foundation configs. It is a bounded
campaign manager, **not** an unrestricted self-improving agent. Generate each cycle's data
separately; use distinct seeds, hidden prompts and output directories, but the same pinned target
base and absolute SQLite database. If the proposer is a different model, describe the run as
assisted—not same-model self-improvement.

```bash
# Scaffold two separate staged datasets/configs; review their foundation.json files.
ouroboros research data --directory studies/cycle-1 --model-path /models/my-open-model \
  --profile staged --seed 8101
ouroboros research data --directory studies/cycle-2 --model-path /models/my-open-model \
  --profile staged --seed 8102

# Freeze the configs/data and then run the finite campaign.
ouroboros evolve plan \
  --config studies/cycle-1/foundation.json \
  --config studies/cycle-2/foundation.json \
  --max-cycles 2 \
  --directory outputs/evolution-study-001

# Re-hash inputs without model loading, then consume the plan once.
ouroboros evolve check --plan outputs/evolution-study-001/evolution_plan.json
ouroboros evolve run --plan outputs/evolution-study-001/evolution_plan.json
```

`plan` and `check` do not load weights or run inference; `run` writes a start receipt and cannot be
resumed or reused. A campaign is capped at eight cycles. Every cycle must have fresh hidden-role
data, a distinct output directory, a shared SQLite database and the same pinned target model/config.

```mermaid
flowchart LR
    base[(Pinned local base)] --> c1[Cycle 1: bounded training + independent gates]
    base --> c2[Cycle 2: bounded training + independent gates]
    c1 --> ledger[(Shared SQLite ledger)]
    ledger -. verified history only .-> c2
    c2 --> ledger
    c1 --> report[Hash-bound campaign report]
    c2 --> report
```

*Illustration only: each cycle starts from the same base; verified experience may inform a later
proposal, but candidate weights are not chained forward.* The coordinator does not execute model-
generated code, overwrite the baseline or demonstrate that future experiment selection improved.
Its execution tests are synthetic; they do not show model capability. See the
[full campaign guide](docs/SELF_EVOLUTION.md).

## Use it from an agent (MCP)

The optional official Model Context Protocol SDK provides a local **stdio** server. It is
read-only by default: dependency/config checks, bounded weight inspection, patch verification and
report reading. Running an experiment requires both `--allow-experiments` and an explicit config
allowlist at server startup. Research approvals bind config, dataset and scripted-action bytes.
There is no arbitrary shell, model-download, patch-apply or delete tool; a subprocess timeout is
not an OS security sandbox.

```json
{
  "mcpServers": {
    "ouroboros": {
      "command": "/absolute/path/to/ouroboros/.venv/bin/ouroboros-mcp",
      "args": ["--workspace", "/absolute/path/to/ouroboros-lab"]
    }
  }
}
```

See [MCP tools, permissions and client setup](docs/MCP.md).

## Lighter paths and local training

```bash
# Core demo + MCP, no Torch and no model download.
python scripts/install.py --profile core
source .venv/bin/activate
ouroboros doctor
ouroboros demo --generations 3

# Read-only safetensors inspection.
ouroboros weights inspect --file /path/to/model.safetensors --limit 20 --values 8

# Optional local LoRA SFT; review the example config and use licensed local data/model files.
python scripts/install.py --profile train
ouroboros run --config examples/local_sft.json --check-only
ouroboros run --config examples/local_sft.json
```

See [training formats](docs/TRAINING.md), the [weight-edit contract](docs/WEIGHT_EDITING.md) and
[integration boundaries](docs/INTEGRATIONS.md).

## What has been measured

These are scoped observations, not proof of general reasoning or autonomous self-improvement.
Historical artifacts and hashes are linked in the research docs.

| Experiment | Observation | Correct interpretation |
| --- | --- | --- |
| Pretrained self-edit, 134.5M SmolLM2 | Two edits, 884 weights each; both plateaued and were restored. | No accepted patch or capability gain. |
| Real Lab editor | Initial run: zero valid actions. Schema-constrained follow-up: three read-only calls, then stalled. | No model-authored edit or demonstrated gain. |
| Discovery, 360M | 22 arms, 64 editor replies, zero model-authored numerical edits, zero accepted candidates. | Host-assisted controls are not autonomous successes. |
| Discovery, 135M | OOM-killed after seven completed arms. | Interrupted; no silent restart or complete result. |
| Research foundation | Real pretrained candidate(s) failed the predeclared validation/reserved gates. | Narrow synthetic task/answer-format acquisition, not broad reasoning evidence. |
| G5 model-authored attempt | Seeds 17 and 42 each had zero valid commands and zero edits; base restored. | Negative attempt, not G5 completion. |
| G6 magnitude-v2 replay | 20 episodes; primary-minus-null mean +0.0500, median 0.0000, 8/0/12 better/worse/ties, exact one-sided p=0.00390625. | Frozen positive-median rule returns `not_established`; offline replay only. |
| Evolution coordinator | Planning/checking and synthetic orchestration tests pass. | Integration plumbing, not a pretrained-model capability result. |

The G6 campaign was not rerun in this change set. See [G6/G3/G5 verification notes](docs/TESTING.md),
[foundation results](docs/RESEARCH_FOUNDATION.md), [discovery results](docs/DISCOVERY_RESULTS.md),
and the [G5 evidence receipt](docs/evidence/g5-model-authored-attempt.json).

## Safety and scientific claims

- **Local-first, explicit artifacts:** model fetching is opt-in; local models/data remain the
  operator's responsibility, including license and provenance review.
- **Baseline protection:** training and edits operate on candidate copies; source model files are
  not silently overwritten. Reversible outputs must be explicitly replayed.
- **Independent evaluation:** practice may guide a proposal, but reserved/final roles cannot be
  reopened to rescue a rejected candidate. Frozen configs and hashes make input changes visible.
- **No generated-source execution:** proposals use typed actions or fixed workers. This is not a
  sandbox for arbitrary generated programs or a guarantee against OS-level risk.
- **No improvement claim by default:** improved prompts, a successful fine-tune, lower loss, a
  scripted fixture or a passing test is not by itself an autonomous-improvement result.

For threat boundaries, see [SECURITY.md](SECURITY.md). For related approaches—DGM, OpenEvolve,
DARWIN and Memento—see the [research comparison](docs/RELATED_SELF_IMPROVEMENT_SYSTEMS.md).

## Research and source checkouts

The [research index](papers/PAPERS_INDEX.md) contains 52 references, including the 19 pinned
DeepSeek papers/reports reviewed in the [applicability audit](papers/DEEPSEEK_APPLICABILITY.md).
Source-reported results remain distinct from local observations. The Astra/Qwen item is an MIT
CSAIL research blog, not a Harvard paper or an Ouroboros reproduction.

Seven pinned submodules and five preserved snapshots are inventoried in
[external/README.md](external/README.md) and discussed in the
[repository deep dive](analysis/REPOSITORY_DEEP_DIVE.md). Cloning a reference does not install or
execute it. Core operation does not require those checkouts.

```bash
ouroboros repos sync    # explicit source fetch; does not execute upstream code
ouroboros repos verify
```

The pretrained smoke source is pinned independently in [model provisioning code](ouroboros/model_files.py);
only model data/license are used. The optional command decoder has a separate source receipt in
[docs/evidence](docs/evidence/structured-decoder-source.json).

## Develop and verify

```bash
python scripts/install.py --profile train --dev
python -m pytest -q
ruff check ouroboros tests scripts
ruff format --check ouroboros tests scripts
python scripts/check_docs.py
python -m pip check
```

**Latest local verification (2026-11-19):** **498 passed, 0 skipped**, with five expected PEFT
`Conv1D` warnings; the focused G6/G3/evolution/campaign checks passed **29 tests**. Ruff was clean,
129 Python files were formatted, and the documentation checker reported 43 owned Markdown files
and 52 research references. These are local results, not a claim about remote CI. See
[testing notes](docs/TESTING.md) for historical run bindings, optional-dependency coverage and
limits.

For clearly labelled local model runs, see `scripts/run_pretrained_smoke.py` and
`scripts/run_research_smoke.py`; use a fresh output directory and explicit `--fetch` when a download
is intended. Do not treat fixture outputs as pretrained-model evidence.

## Storage, releases and license

Models, checkpoints, virtual environments and run outputs are ignored by default. The
[storage/LFS guide](docs/STORAGE_AND_RELEASES.md) describes approved artifacts and safe run-scoped
pruning. Missing historical 600 MB payloads have **not** been recovered; the artifact registry
remains empty, and LFS patterns do not create uploads.

The existing [v0.3.0 pre-release](https://github.com/Mr-Nobody-Anonymous/ouroboros/releases/tag/v0.3.0)
contains core source/checksums, not these newer features, local models or upstream trees. Historical
releases remain unchanged. [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) ·
[Agent guide](AGENTS.md)

Original code: [MIT](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md); models and
upstream sources retain their own licenses. The README emblem is AI-generated artwork. Ouroboros
is experimental software, not a guarantee of safety, generalization or indefinite self-improvement.
