# Bounded self-evolution campaigns

`ouroboros evolve` is the safe coordination layer for local model research. It composes the
existing research-foundation workers into a finite, predeclared campaign; it does not turn the
project into an unrestricted code-writing agent. For neighboring approaches and the exact
meaning of self-improvement claims, see [Related systems](RELATED_SELF_IMPROVEMENT_SYSTEMS.md).

## What the coordinator includes

| Component | Campaign behavior | Boundary |
| --- | --- | --- |
| Self-evaluation | Each cycle measures a practice baseline and derives host-computed diagnostics. | The model's own explanation or score is never authoritative. |
| Weight optimization | The fixed research worker tests bounded SFT/data-reweight candidate recipes and records checkpoints. | Candidate training runs on copies; the original local base is not overwritten. |
| Adapter-architecture search | Typed recipes can vary supported LoRA rank and target modules. | This is adapter design search, not unrestricted transformer graph/architecture rewriting. |
| Learning from experience | Cycles share one authoritative SQLite ledger; later research prompts may receive a bounded history of verified results. | That mechanism is not a trained researcher or proof that future choices improved. G6 remains a separate frozen/offline test. |
| Independent evaluation | Every config freezes the existing validation, reserved, final, robustness, and retention rules. | Each cycle needs fresh hidden-role prompts. Final scores never reselect a candidate. |
| Continuous adaptation | The existing finite `ouroboros run` loop can keep an accepted candidate as the incumbent across generations within that run. | `evolve` campaign cycles intentionally start from one pinned base; they do not chain weights across configs. |
| Local open-weight models | Preflight inventories local safetensors and binds model files/configuration. | No implicit downloads; license/terms and hardware compatibility remain the operator's responsibility. |

The coordinator deliberately **does not** carry successful weights into the next cycle, execute
model-generated source code, or perform unrestricted architecture edits. This makes its campaign
an apples-to-apples search over a pinned base with sequential access to recorded experience—not
continuous weight inheritance or complete self-evolution. Arbitrary generated code is untrusted;
this command is not an OS sandbox.

## Prepare distinct, fresh cycles

Each cycle needs its own config and data directory, a unique output directory, and fresh
reserved/final/robustness/retention examples. All cycle configs must use the **same immutable target
model/config** and the same SQLite database. The campaign controller rejects reused hidden prompts
and freezes each config, role file, model inventory, and source/dependency binding before execution.

Start by generating separate local datasets. The staged profile includes the prospective held-out
transfer rule:

```bash
ouroboros research data \
  --directory studies/cycle-1 --model-path /models/my-open-model \
  --profile staged --seed 8101
ouroboros research data \
  --directory studies/cycle-2 --model-path /models/my-open-model \
  --profile staged --seed 8102
```

Review each generated `foundation.json` and set the following before planning:

- The same local `model.model_name_or_path` in all cycles.
- `researcher.kind: "local_model"` and `researcher.model_path` equal to the target model when
  testing the same model as proposer. A different local proposer is an assisted-improvement
  condition, not evidence that the target improved itself. `host_reference` remains a useful
  control, but is not autonomous.
- A distinct `seed` and `output_dir` for each cycle.
- The same absolute `database` path in every cycle.
- Licensed, independently justified data. Generated arithmetic templates are plumbing/diagnostic
  data, not broad reasoning benchmarks or pretraining-decontaminated evidence.

The planner rejects configurations whose hidden roles overlap, whose run outputs collide, whose
family correction is too small, whose target base differs, or whose inputs/software change after
planning. `evolve plan` performs this preflight without loading model weights or doing inference.

## Freeze, check, and run

```bash
ouroboros evolve plan \
  --config studies/cycle-1/foundation.json \
  --config studies/cycle-2/foundation.json \
  --max-cycles 2 \
  --directory outputs/evolution-study-001

ouroboros evolve check --plan outputs/evolution-study-001/evolution_plan.json

# This is the only command that starts inference/training:
ouroboros evolve run --plan outputs/evolution-study-001/evolution_plan.json
```

The plan directory must be new and outside model/data/run-output inputs. `evolve check` verifies
config/data/model/software bindings without inference. `evolve run` records a start receipt before
running, then writes `evolution_report.json`. A started plan cannot be resumed or reused—even after
an interruption; make a new plan with new hidden data. Candidate failures/rejections remain
measured outcomes, not successful exits silently converted to wins.

The controller has a hard maximum of eight explicit cycles. It does not invent extra cycles,
rewrite configs after outcomes, patch source code, or select a new base checkpoint based on a final
test. Each candidate must pass the ordinary research controller's fixed gates; a complete campaign
can still have **zero** accepted cycles.

## Claims and current boundary

A passing cycle supports only the result for its predeclared model, recipe, data, seeds, and gates.
A shared-memory trend is not evidence of learning to learn; offline candidate replay is not online
policy improvement. The source-code evolution in DGM, program evolution in OpenEvolve,
training-recipe evolution in DARWIN, and memory-based agent adaptation in Memento are different
mechanisms, summarized in [the related-systems map](RELATED_SELF_IMPROVEMENT_SYSTEMS.md).

Ouroboros' existing weight-edit lab remains a separate path. The fresh G5 pretrained attempt
produced zero valid commands and zero edits, so lab-authored numerical edits have **not** yet been
connected to the foundation campaign's independent training gates. The attempt and its hashes are
in [the G5 evidence receipt](evidence/g5-model-authored-attempt.json). Do not call this coordinator
complete self-evolution, continuous weight adaptation, or a demonstration of autonomous
self-improvement.
