# VA-CfC affect and urge evaluation

> **Preprint v3 (Zenodo)**: [10.5281/zenodo.25703313](https://doi.org/10.5281/zenodo.25703313) · [PDF](output/pdf/va-cfc.pdf) · [LaTeX source](paper/va-cfc.tex)

This repository evaluates continuous valence and arousal (VA) and proactive expression / reflection urges across three auditable synthetic and dynamics-prior replay revisions (`v1`, `v4`, and `v4.3`–`v4.4.2` Jump-Flow).

## Jump-Flow VA-CfC v4.4.2 (Preprint v3)

`v4_4/` implements **Jump-Flow VA-CfC** (20,068 parameters, 48-dim hidden state, 276-param local adapter `cfc-adapter-v3 = 3H + 4D + 4`), separating continuous-time inter-event flow (`raw_dt`, zero event inputs) from unit-step liquid event jumps (`dt = 1.0`, event inputs) with `[0.04, 0.90]` urge calibration. Exported weights live in [v4_4/weights/va_cfc_v4_4_weights.json](v4_4/weights/va_cfc_v4_4_weights.json) and [v4_4/data/replay_v4_4.jsonl](v4_4/data/replay_v4_4.jsonl); Preprint v3 benchmarks reproduce via `python -m v4_4.paper_benchmarks`, `python -m v4_4.paper_supplements`, `python -m v4_4.paper_tuning`, and `python -m unittest v4_4.test_v44 -v`.

## Conversation weights v4.1.0

The [v4.1 release notes and reproduction guide](v4_1/README.md) describe the [updated temporal and semantic weights](v4_1/weights/), public training inputs and [side-by-side results](v4_1/metrics.json). This release separates neutral conversation from quiet intervals and unanswered messages. It improves long-dialogue stability and inner-monologue scoring in synthetic tests, with a regression on short contextual pairs. The original v4 checkpoints and manuscript results below remain unchanged.

[Research proposal for v4.2](docs/specs/2026-12-19-va-cfc-v4-2-learned-waiting.md) explores whether the temporal model can learn when to expect a reply without a binary decision from the language model. It includes a reproducible v4.1 sensitivity test. No v4.2 weights have been released.

## Environment

Use Python 3.11 on CPU. The recorded training environment used Python 3.11.9, PyTorch 2.13.0+cpu, NumPy 2.3.5 and ncps 1.0.1. From the repository root, create and activate a virtual environment and install the pinned dependencies.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

The reference runtime, evaluator and timing diagnostic use the Python standard library. Training and baseline fitting require the packages above. The CPU wheel index is included in requirements.txt.

## Data and provenance

- **Data origin**: The trajectory corpora (`data/trajectories.jsonl`, `v4/data/trajectories_v4.jsonl`) and the bilingual semantic corpus (`data/09_contextual_bilingual_va_corpus_v4_4.jsonl`) are **annotated synthetic data derived from real chat logs**. Conversation rhythms, emotional transitions, quiet-period reflection patterns, and valence/arousal/urge annotations were distilled and labeled from real conversational records, then reconstructed into anonymized synthetic event trajectories and synthesized bilingual examples; no raw private chat logs or personally identifiable transcripts are included in this repository.
- `data/trajectories.jsonl` contains 226 trajectories with recorded events, probe targets and split hints. There are 154 training, 33 validation and 39 test trajectories, with 118 test probes.
- `data/factory.json` contains the supplied factory weights from the kit’s `weights/va_cfc_v3_2_weights.json`. The trajectories originate from `training/07_dual_axis_va_cfc_v3_2.jsonl`. The pure Python runtime in `reference/dsh_semantic_va_cfc_pure.py` is the supplied reference. Factory weights are evaluated as provided and are not retrained in this experiment.
- Targets are ordered as valence, arousal, follow-up and recall. Event order is preserved, including when a probe and a subsequent sent event share a timestamp. Predictions use events available at the probe.
- The test set contains all 12 scenario families. Twelve of 39 test trajectories share an event, pulse and zone sequence with training when timing is omitted. The sequences can differ in time of day and intervals. This limits claims about independent generalization.

## Optional semantic front end

The [SemanticVAHead v4.4 checkpoint](data/semantic_va_head_v4_4_ctx_qwen3_mrl128.json) contains 6,386 learned parameters and two 128-dimensional clue prototypes. Its [bilingual corpus](data/09_contextual_bilingual_va_corpus_v4_4.jsonl) contains 395 training examples, 40 single-turn test examples and 12 minimal pairs (24 examples). Both files come from the original v4.4 kit. The paper's replay experiments consume recorded numeric pulses directly. Their scores do not measure text understanding.

For text inference, use the external [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) encoder. Pass the exact prompt from `format_for_embedding` to the encoder once. Pool the last non-padding token. The Python head takes the first 128 coordinates and L2-normalizes them. The encoder itself is downloaded separately.

~~~python
from reference.dsh_semantic_va_cfc_pure import PurePythonSemanticVACfCPipeline

pipeline = PurePythonSemanticVACfCPipeline(
    "data/semantic_va_head_v4_4_ctx_qwen3_mrl128.json", "data/factory.json"
)
prompt = pipeline.format_for_embedding("Ready to go?", "Sure!")
# Replace this test fixture with the encoder output for prompt in real use.
vector = pipeline.head.clue_prototypes["lighthearted"]
pulse = pipeline.on_embedded_message(vector, "2026-12-14T15:00:00+08:00")
print(pulse, pipeline.probe("2026-12-14T15:05:00+08:00"))
~~~

Run `python -m unittest discover -s tests -p test_semantic.py` for offline checks using the embedded prototypes. No model download is required for these checks.

## Reproduce

Run from the repository root. Existing result files are overwritten by the corresponding scripts.

~~~powershell
python baselines.py
python learned.py --epochs 200
python evaluate.py --strict
python -m unittest discover -s tests -v
~~~

The learned experiment fits VA-CfC, GRU and standard CfC with seeds 42, 102 and 202. Validation loss selects the checkpoint. Training uses one CPU thread per process. Predictions and checkpoints are saved under `results/`. The baseline script fits the fixed schedule and an exponential linear model using training and validation data.

The evaluator regenerates factory and zero-hidden-state predictions, validates exact test-probe coverage and scores all available prediction files. Strict mode requires all 13 model/seed pairs. Use `python evaluate.py --strict --reuse` to score existing factory and ablation predictions without regenerating them. Results are in `results/metrics.csv` and `results/metrics_summary.json`.

Additional diagnostics can be run separately.

~~~powershell
python audit_timing.py
python generalization.py --workers 3
python supplemental.py
~~~

The timing experiment uses hourly hooks from 08:00 through 20:00 at UTC+08, one-second probes for three hours, and no partner replies. The original condition sends an acknowledgement after five seconds with `expectsReply` absent. The closed condition sets it to false. The no-feedback condition records eligible seconds and inclusive windows. Independent no-sent probes at 6, 24, 48 and 72 hours measure potential reactivation. The experiment is diagnostic and has no ground-truth timing labels.

The leave-one-scenario-out script excludes each scenario from both training and validation, then evaluates that scenario's original test probes. It saves `results/generalization_summary.json` and `results/generalization_predictions.csv`. This is a separate experiment with new fitted weights for each fold.

## Primary test results

VA MAE is the mean of valence and arousal absolute errors over pooled probes. Urge classification uses the intrinsic pre-guard score at threshold 0.45. Learned results show mean and population standard deviation across three seeds.

| Model | VA MAE | Follow-up F1 | Recall F1 |
| --- | ---: | ---: | ---: |
| Factory | 0.02653 | 1.000 | 1.000 |
| Zero hidden state | 0.21074 | 0.000 | 0.952 |
| Fixed schedule | — | 1.000 | 0.800 |
| Exponential | 0.05974 | 0.929 | 1.000 |
| VA-CfC | 0.02649 ± 0.00206 | 1.000 | 1.000 |
| GRU | 0.02946 ± 0.00219 | 1.000 | 1.000 |
| Standard CfC | 0.02064 ± 0.00110 | 1.000 | 1.000 |

Standard CfC has the lowest VA error on the primary split. Fixed scheduling also achieves perfect follow-up F1 on this small test set. The test set has only 13 positive follow-up and 10 positive recall probes, so these scores have limited resolution.

The summary includes paired trajectory bootstrap intervals for VA-CfC minus each comparator's mean VA MAE. Each trajectory receives equal weight in this comparison, and seed losses are averaged before resampling. The 5,000 resamples quantify variation across the observed trajectories conditional on the fitted models. They do not account for uncertainty in the synthetic labels or the choice of model family.

## Limitations

The supplied corpus is synthetic and highly structured. Shared templates and scenario families can make random or supplied splits optimistic. Leave-one-scenario-out results are provided to examine this limitation. Neither experiment establishes performance on real conversations. Pre-guard urge scores do not measure the final action under sleep, alarm or clue-delivery guards. The timing simulation illustrates behavior under specified inputs and acknowledgement conventions and cannot establish appropriate intervention times.

## Held-out scenario results

Each fold removes one scenario from training and validation and scores only that scenario’s original test probes. The recurrent rows average the three seed-level pooled scores across all 118 test probes. The exploratory simple baselines are refitted for every fold. Run `python supplemental.py` after the scenario evaluation for per-fold support and a common set of replay guards.

| Model | VA MAE | Follow-up F1 | Recall F1 | Guarded follow-up F1 | Guarded recall F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | — | 0.455 | 0.800 | 0.455 | 0.800 |
| Exponential | 0.1900 | 0.250 | 0.800 | 0.400 | 0.800 |
| VA-CfC | 0.1460 | 0.441 | 0.509 | 0.455 | 0.546 |
| GRU | 0.1327 | 0.448 | 0.666 | 0.455 | 0.677 |
| Standard CfC | 0.1522 | 0.436 | 0.554 | 0.455 | 0.554 |

The GRU achieved the lowest affect error. The two simple baselines had the highest recall F1. Guarded scores use the same recorded history and apply the runtime constraints before scoring. They do not simulate how different actions would change later events. The anxious follow-up family accounts for 12 of 13 positive test probes for follow-up. Leaving it out removes all ranking sequences from training.

## Timing observations

At 15:00 local time, the first follow-up fires after 395 seconds. Over the three-hour simulation the original acknowledgement convention produces four fires, while explicitly setting `expectsReply=false` produces one. The first latency is unchanged. Across the 13 hourly starts, first latency varies with time of day and the 08:00 start has no fire within three hours. Independent no-sent probes still yield eligible follow-ups at 6 hours in 7 of 13 starts and at 24, 48 and 72 hours in 6 of 13 starts each. These are diagnostic observations under the specified simulation.

## VA-CfC v4 (unified expression and autonomous reflection)

The `v4/` directory extends the benchmark without modifying the archived v1/v3.2 files (`data/trajectories.jsonl`, `data/factory.json`, `results/`):

- **12-dimensional pure-factual state** (`v4/state.py`): removes handcrafted decay/elapsed-time inputs, unifies follow-up and thought/clue sharing into `expression_urge`, and adds a native zero-clue `reflection_urge`.
- **18-scenario corpus** (`v4/data/trajectories_v4.jsonl`): 382 trajectories and 1,174 probes (258 train / 59 val / 65 test, 201 test probes) adding `arc13`–`arc18` reflection and coexistence families.
- **Exported weights** (`v4/data/va_cfc_v4.json`, release tag `v4.0.0`): 5,444 parameters, PyTorch vs. pure-Python max discrepancy $1.54 \times 10^{-6}$.

| Model (v4 regular split, 201 test probes) | VA MAE | Expr F1 | Refl F1 | Zero-clue Recall | Cooldown FPR | `arc1` Mono |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VA-CfC v4 (3 seeds) | 0.0264 ± 0.0015 | 1.000 | 0.997 ± 0.004 | 0.993 | 0.000 | 4/4 |
| Factory v4 (seed 42) | 0.0244 | 1.000 | 1.000 | 1.000 | 0.000 | 4/4 |
| Standard CfC (v4, 3 seeds) | 0.0363 ± 0.0033 | 1.000 | 0.991 ± 0.007 | 0.979 | 0.000 | 4/4 |
| GRU + time (v4, 3 seeds) | 0.0428 ± 0.0048 | 1.000 | 0.977 ± 0.004 | 0.951 | 0.000 | 4/4 |
| Transitional v3.2 + logistic | 0.0599 | 1.000 | 0.983 | 1.000 | 0.030 | 3/4 |
| Zero state (`zero_h`) | 0.1891 | 0.877 | 0.853 | 1.000 | 0.121 | 0/4 |

Reproduce v4 from the repository root:

~~~powershell
python -m v4.dataset
python -m v4.train --epochs 260
python -m v4.evaluate --generalization
python -m unittest discover -s v4/tests -v
~~~

## Paper

The [v2 manuscript](output/pdf/va-cfc.pdf) (preserving all v1 tables and adding Section 6 on VA-CfC v4) is accompanied by the [LaTeX source](paper/va-cfc.tex), the [v2 standalone source archive](output/arxiv/va-cfc-v2-source.zip), and the original [v1 source archive](output/arxiv/va-cfc-v1-source.zip). With Tectonic installed, reproduce it from the repository root.

~~~powershell
tectonic -o output/pdf paper/va-cfc.tex
~~~
