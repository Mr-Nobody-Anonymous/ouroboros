# Related systems and the levels of self-improvement

This is a research map, not an endorsement, reproduction, or claim that a general autonomous
self-improving model already exists. The projects below work on different parts of the problem.
The most important question is **what state changes** and which independent measurement is allowed
to keep that change.

## Four neighboring approaches

| Project | What the system changes or learns | What it is useful to study | What it does *not* establish by itself |
| --- | --- | --- | --- |
| [Darwin Gödel Machine (DGM)](https://github.com/jennyzzt/dgm) · [paper](https://arxiv.org/abs/2505.22954) | The project describes editing agent code, tools, and problem-solving workflows; candidate agents are benchmarked and retained in an archive. The public reference setup calls hosted model APIs and does not implement foundation-model weight updates. | A code-edit/evaluate/archive loop, candidate ancestry, and empirical selection of agent changes. | Autonomous improvement of the foundation model's neural weights. The reference repository's setup uses hosted-model credentials; running it with a local model requires a compatible backend and a safe execution environment. |
| [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) | Programs selected for evolution: language models propose program variants, evaluators score them, and an evolutionary archive/population retains candidates. | Program search, evaluator design, diversity, population management, and reproducible candidate selection. | A change to the LLM that proposed the programs. Evolving a solver program is not the same as fine-tuning or editing the solver model's parameters. |
| [DARWIN](https://github.com/henryyjiang/DARWIN) | Training code and recipes, including data/LoRA choices; the loop fine-tunes offspring and benchmarks them before evolutionary selection. Its repository describes both hosted and local-model mutation backends. | The closest of these examples to **learning to improve a training process** and producing new model checkpoints through recipe search. | A guarantee that the base model can safely or beneficially rewrite its own training system. The repository distinguishes its published v1 demonstration from its newer v2 implementation; check the current architecture, build status, hardware requirements, and exact experiment before treating it as a reproduced result. |
| [Memento](https://github.com/hertzel/memento) | Experience and case memory used to plan future actions; its stated objective is continual agent improvement **without updating the LLM's weights**. Auxiliary retrieval/selection components are distinct from the foundation model. | Memory, retrieval, and learning from trajectories while keeping the generator fixed. Its repository describes a local-LLM executor option. | Fine-tuning or self-optimizing the foundation model. Better retrieval or behavior from memory is a different claim from a neural-weight improvement. |

Repository implementations change over time. The summaries above describe the projects' stated
approaches, not independently reproduced performance. In particular, a provider interface that
accepts an OpenAI-compatible endpoint does not prove that every model, quantization, tool-calling
template, or training path will work unchanged.

## Can this use open-weight models locally?

**In principle, yes.** A self-improvement loop does not inherently require a commercial inference
API: an open-weight model can generate diagnoses, hypotheses, code or edit proposals using local
inference, and a local training stack can create candidate checkpoints. Current project examples
show different levels of local support: DARWIN describes a local mutation backend, and Memento
describes a local executor. DGM's reference setup, by contrast, asks for hosted-model credentials;
that implementation should not be described as plug-and-play local inference.

“Open weights” is not a promise of unrestricted use. Check the exact checkpoint's license and
terms, architecture, tokenizer/chat template, inference backend, available memory/compute, and
whether the proposed fine-tuning method supports that model. Llama, Qwen, Mistral, and Gemma are
examples of model families with released weights, but the rights and technical compatibility are
specific to each release and variant.

A local generator also should not be its own final judge. Freeze the task, data roles, score, and
acceptance rule in advance; use a separate controller/evaluator for hidden measurements; bind
results to candidate and dataset hashes; and restore the baseline on rejection or interruption.
Generated source code is untrusted and needs a real isolation boundary—an in-process check or a
passing unit test is not a sandbox.

## Three distinct targets—and a long-term fourth

1. **Continuous adaptation:** the model is updated on new experience or data. Measure useful
   performance on predeclared new tasks as well as retention and forgetting on prior tasks.
2. **Self-optimization:** the system searches over model weights, adapters, or bounded edits and
   keeps a better checkpoint only when an independent held-out evaluation passes. This changes the
   candidate model; it does not necessarily improve the method that chooses future updates.
3. **Learning to learn:** the system changes its own training recipe, evaluator-facing research
   strategy, or update-selection policy. Test that claim on *unseen optimization tasks* against a
   fixed strategy; gains on the tasks used to tune the strategy are not enough.
4. **Integrated self-evolution:** all three operate together, with versioned components and
   independent evaluation. This is a useful long-term research goal, not a single result that can
   be inferred from improved prompts, a successful fine-tune, or a good code-search run.

The practical recommendation is to treat goal 4 as the destination and implement goals 1–3 as
separate, falsifiable components. Keep a frozen base and a rollback point, record exactly which
component changed, and require each claim to pass its own independent criterion before integrating
it with the others.

## A staged architecture for this repository

A cautious local system can be composed from these roles:

1. **Immutable base:** a pinned, licensed local checkpoint with source, conversion, and state
   hashes. Candidate work must never overwrite it.
2. **Diagnoser/proposer:** a model may inspect practice evidence, describe weaknesses, and propose
   hypotheses, recipes, or a bounded edit. This is the self-evaluation interface, not the authority
   that grades its own result; its narrative cannot write the evidence ledger.
3. **Separate optimizers:** a weight optimizer can train a bounded adapter or apply an audited
   numerical edit; a training/architecture optimizer can propose versioned changes to a recipe,
   training code, or supported model structure. Each needs its own candidate artifact and test plan.
4. **Candidate builder:** fixed host-owned workers create versioned adapters/checkpoints from the
   proposals. Do not execute arbitrary generated Python as a shortcut; structural changes need an
   explicitly reviewed build and execution boundary.
5. **Independent evaluator:** a predeclared practice/development/reserved/final/retention protocol
   measures the same candidate against the same baseline, with hidden roles sealed from the
   proposer and candidate builder.
6. **Controller and archive:** a deterministic controller accepts or rejects, writes hash-bound
   provenance, preserves candidate ancestry, and restores the base on failure. A separate study
   is needed to show that the controller itself learns to choose better future experiments.

The current Ouroboros code supplies bounded local-model adaptation, structured edit protocols,
rollback, provenance, and independent evaluation mechanisms. It is **not yet an integrated
self-evolving system**: the fresh G5 model-authored attempt on two seeds produced zero valid
commands and zero edits, so no candidate reached the independent promotion gates. The complete
scope and hashes are recorded in [the G5 attempt evidence](evidence/g5-model-authored-attempt.json).

## Suggested reading order

- Start with [Memento](https://github.com/hertzel/memento) for memory-based behavior with a fixed
  foundation model.
- Read [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) for evolutionary
  program search and candidate archives.
- Compare [DGM](https://github.com/jennyzzt/dgm) for self-modifying agent code and fixed external
  evaluation.
- Then study [DARWIN](https://github.com/henryyjiang/DARWIN) for evolving training procedures and
  producing fine-tuned offspring.

These are complementary components, not interchangeable demonstrations of autonomous weight
improvement. The more ambitious the claim, the more important it is to separate proposer,
optimizer, evaluator, and promotion authority.
