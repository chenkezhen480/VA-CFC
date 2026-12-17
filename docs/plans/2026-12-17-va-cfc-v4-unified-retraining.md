# VA-CfC v4 Unified Expression & Native Autonomous Reflection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train VA-CfC v4 (12-dim factual input, unified `expression_urge` + native `reflection_urge` output heads) in `C:\projects\va-cfc\v4\`, verify Python ↔ TypeScript numerical parity and held-out / LOSO metrics, and integrate the trained v4 weights into `c:\projects\dsh-world` (removing `motivation-v1.json`) and the live `dsh-va-cfc-verify` Docker container.

**Architecture:** Build a self-contained `v4/` package in `C:\projects\va-cfc` that leaves all published v1/v3.2 paper files (`data/factory.json`, `data/trajectories.jsonl`, `results/*`) untouched. Expand the trajectory dataset from 12 to 18 scenarios (`arc1`–`arc12` remapped + `arc13`–`arc18` spontaneous reflection, reflection-to-expression, low-energy silent reflection, coexisting hook+reflection, cooldown/interrupt suppression, delayed expression), train 3-seed `va_cfc_v4` vs `gru_v4` / `cfc_v4` / `zero_h` / transitional `v3.2+motivation-v1`, export `va_cfc_v4.json`, then wire it into `dsh-world` with smooth v3.2 → v4 checkpoint migration and updated night-training canaries.

**Tech Stack:** Python 3.11 + PyTorch 2.13 (CPU), Node.js 22+ (`--experimental-strip-types`), TypeScript 5.9, Docker (`dsh-va-cfc-verify`).

**Spec:** `C:\projects\va-cfc\docs\specs\2026-12-17-va-cfc-v4-unified-retraining-design.md`

## Global Constraints

- Published v1/v3.2 paper assets in `C:\projects\va-cfc` (`data/factory.json`, `data/trajectories.jsonl`, `results/*`, `paper/*`) MUST remain untouched.
- Zero leaked decay or pacing formulas in the 12-dim input vector: `dt_hours` enters ONLY `LiquidCfCCell`.
- Python PyTorch vs pure-Python vs TypeScript `engine.ts` max absolute difference across all test probes MUST be `< 5e-5`.
- Existing live `cfc/state.json` checkpoints from v3.2 MUST migrate cleanly without throwing or losing `recentThoughts` or console thresholds (`recallThreshold`, `expressionThreshold`).
- All VA-CfC design/plan documents live under `C:\projects\va-cfc\docs\`, never in `c:\projects\dsh-world\docs\`.

## Review Focus

1. **Old v3.2 checkpoint migration on live upgrade:** A world with v3.2 `weightsId`, 24-dim old `h`, and v3.2 `dream.active` biases boots on v4 → must preserve `recentThoughts` and `waitingSince`, drop incompatible old `h` and `dream.active`, and start ticking cleanly with zero `faults` (tested in Task 5).
2. **Revoked memory ref on an unexpressed reflection:** `thought.ref` becomes unreadable via `canRead(ref) === false` before expression triggers → `probe()` must set `has_unexpressed_thought = 0` (unless a separate valid clue exists) and never emit `action: "expression"` with the revoked ref (tested in Tasks 1 & 5).
3. **Zero-clue spontaneous reflection vs immediate post-reflection cooldown:** After `partner_reply` → quiet alone time (~60–90m, `has_valid_clue = 0`), `reflection_urge` crosses `0.45`; right after `onEvent({ type: 'reflected', ... })`, `reflection_urge` drops back below `0.45` so consecutive reflections cannot fire back-to-back (tested in Tasks 2, 3 & 4).
4. **Low-energy silent reflection (`V < 0, A < 0`):** A disappointed/tired reflection pulse writes back into CfC `h` without pushing `expression_urge` across `0.45`, preventing spam when she is low-energy (tested in Tasks 2 & 3).
5. **PyTorch vs pure-Python vs TypeScript parity including `reflected` + `expression_sent` + `partner_declared_busy`:** Replaying the full v4 test split through all three implementations yields max absolute error `< 5e-5` on `[v, a, expression_urge, reflection_urge]` and 100% identical `(action, blocked_by, clue_id)` decisions (tested in Tasks 1, 3 & 4).

---

## File Structure

### `C:\projects\va-cfc\` (New `v4/` tree only; v1 files untouched)
- Create: `v4/__init__.py`
- Create: `v4/state.py` — 12-dim factual state machine (`AffectStateV4`), pure-Python inference engine (`PurePythonVACfCEngineV4`), and action gating.
- Create: `v4/model.py` — PyTorch `LiquidCfCCellV4`, `VACfCV4Net`, matched `GRU`/`CfC` baselines, batch packing, and loss function.
- Create: `v4/dataset.py` — Remaps `data/trajectories.jsonl` (`arc1`–`arc12`) and generates `arc13`–`arc18` into `v4/data/trajectories_v4.jsonl` with split audit.
- Create: `v4/train.py` — 3-seed training (`va_cfc_v4`, `gru_v4`, `cfc_v4`), validation selection, export of `v4/data/va_cfc_v4.json`, and `v4/results/training.json`.
- Create: `v4/evaluate.py` — Held-out test metrics (V/A MAE, unified expression F1 + subgroup breakdown, reflection F1 + zero-clue recall + cooldown FPR, ECE, monotonic decay), transitional `v3.2+motivation-v1` comparison, `zero_h` ablation, and LOSO generalization.
- Create: `v4/tests/test_v4_model.py` — State machine, feature bounds, gating, and PyTorch ↔ pure-Python parity tests.
- Create: `v4/tests/test_v4_dataset.py` — Dataset schema, split disjointness, zero leakage, and behavioral label invariants.

### `c:\projects\dsh-world\`
- Create: `assets/cfc/va_cfc_v4_weights.json` (exported from `C:\projects\va-cfc\v4\data\va_cfc_v4.json`)
- Modify: `assets/cfc/dream-replay.jsonl` (exported v4 trajectories)
- Delete: `assets/cfc/motivation-v1.json`, `scripts/fit-cfc-motivation.py`
- Modify: `src/cfc/engine.ts` — 12-dim v4 `rawFeat`, `urge_head`, native `[expression_urge, reflection_urge]`, remove `Motivation` / logistic scoring.
- Modify: `src/cfc/sdk.ts` — Load `va_cfc_v4_weights.json`, drop `motivation-v1.json`.
- Modify: `src/cfc/lifecycle.ts` — Smooth migration on `weightsId` mismatch (keep `recentThoughts` & thresholds, reset `anchor.h = null`), simplify `reflection` policy (no external weights).
- Modify: `src/cfc/world.ts` — Pass native engine options, drop incompatible v3.2 `dream` biases on `weightsId` upgrade.
- Modify: `src/cfc/dreamTrainer.ts` & `src/cfc/dream.ts` — Load `va_cfc_v4_weights.json`, 4 dims `['valence', 'arousal', 'expression', 'reflection']`, v4 canaries.
- Create: `tests/cfc-v4-parity.test.mjs` — Cross-language Python ↔ TS parity check on held-out v4 test split.
- Modify: `tests/cfcReflection.test.mjs`, `tests/cfc-lifecycle.test.mjs`, `tests/cfc-bridge.test.mjs`, `tests/cfc-delivery.test.mjs`, `tests/cfcThresholdsAndToggle.test.ts`, `NOTES.md`.

---

### Task 1: VA-CfC v4 State Machine & PyTorch Model (`C:\projects\va-cfc\v4\`)

**Files:**
- Create: `C:\projects\va-cfc\v4\__init__.py`
- Create: `C:\projects\va-cfc\v4\state.py`
- Create: `C:\projects\va-cfc\v4\model.py`
- Test: `C:\projects\va-cfc\v4\tests\test_v4_model.py`

**Interfaces:**
- Produces:
  - `AffectStateV4(sleep_window=None)` with `.apply_real_event(event) -> (feat12, dt_hours)` and `.peek_probe(now_ts, ..., expressed=None, waiting=None, can_read=None) -> (feat12, dt_hours, meta)`
  - `PurePythonVACfCEngineV4(weights_or_path, sleep_window=None, thr_expression=0.45, thr_reflection=0.45)` with `.on_event(event)`, `.probe(...)`, `.dump_state()`, `.load_state(state)`
  - `VACfCV4Net(hidden_dim=24)`, `V4Network(kind)` (`"va_cfc" | "gru" | "cfc"`), `pack_v4(trajs)`, `loss_v4(pred, batch)`

- [ ] **Step 1: Write failing unit & parity tests in `C:\projects\va-cfc\v4\tests\test_v4_model.py`**

```python
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v4.state import AffectStateV4, INPUT_DIM, PurePythonVACfCEngineV4
from v4.model import VACfCV4Net, export_weights_dict, pack_v4


def test_feature_vector_has_12_factual_dims_and_zero_event_flags_on_probe():
    st = AffectStateV4()
    f1, dt1 = st.apply_real_event({"ts": "2026-12-16T10:00:00+08:00", "type": "self_emotional_hook", "pulse_v": -0.2, "pulse_a": 0.5})
    assert len(f1) == INPUT_DIM == 12
    assert f1[2] == 1.0 and f1[6] == 1.0 and dt1 == 0.25
    fp, dtp, meta = st.peek_probe("2026-12-16T10:15:00+08:00")
    assert fp[:6] == [0.0] * 6
    assert fp[6] == 1.0 and fp[7] == 0.0
    assert abs(dtp - 0.25) < 1e-9 and meta["waiting_reply"] is True


def test_reflected_sets_event_flag_and_revoked_ref_hides_unexpressed_thought():
    st = AffectStateV4()
    st.apply_real_event({"ts": "2026-12-16T10:00:00+08:00", "type": "partner_reply", "pulse_v": 0.2, "pulse_a": -0.1})
    fr, _ = st.apply_real_event({"ts": "2026-12-16T11:15:00+08:00", "type": "reflected", "pulse_v": 0.5, "pulse_a": 0.6, "clue_id": "m1", "clue_urgency": 0.8})
    assert fr[5] == 1.0 and fr[7] == 1.0 and fr[9] == 0.8
    fp_ok, _, meta_ok = st.peek_probe("2026-12-16T11:20:00+08:00", can_read=lambda ref: ref == "m1")
    assert fp_ok[7] == 1.0 and meta_ok["has_unexpressed_thought"] is True
    fp_rev, _, meta_rev = st.peek_probe("2026-12-16T11:20:00+08:00", can_read=lambda _ref: False)
    assert fp_rev[7] == 0.0 and meta_rev["has_unexpressed_thought"] is False


def test_pytorch_and_pure_python_engine_exact_parity():
    torch.manual_seed(7)
    net = VACfCV4Net()
    net.eval()
    weights = export_weights_dict(net)
    traj = {
        "traj_id": "T1",
        "sleep_window_local": ["00:00", "07:00"],
        "events": [
            {"ts": "2026-12-16T10:00:00+08:00", "type": "partner_reply", "pulse_v": 0.2, "pulse_a": -0.1},
            {"ts": "2026-12-16T11:10:00+08:00", "type": "probe"},
            {"ts": "2026-12-16T11:10:00+08:00", "type": "reflected", "pulse_v": 0.6, "pulse_a": 0.5, "clue_id": None, "clue_urgency": 0.4},
            {"ts": "2026-12-16T11:15:00+08:00", "type": "probe"},
            {"ts": "2026-12-16T11:15:00+08:00", "type": "expression_sent", "pulse_v": 0.1, "pulse_a": -0.2, "expectsReply": False},
            {"ts": "2026-12-16T11:30:00+08:00", "type": "probe"},
        ],
        "targets": {},
    }
    batch, _ = pack_v4([traj])
    with torch.no_grad():
        pt = net.forward_batch(batch).tolist()
    eng = PurePythonVACfCEngineV4(weights)
    py = []
    for ev in traj["events"]:
        if ev["type"] == "probe":
            p = eng.probe(ev["ts"])
            py.append([p["valence"], p["arousal"], p["expression_urge"], p["reflection_urge"]])
        else:
            eng.on_event(ev)
    max_err = max(abs(a - b) for r1, r2 in zip(pt, py) for a, b in zip(r1, r2))
    assert max_err < 5e-5, f"max_err={max_err}"
```

- [ ] **Step 2: Run test to verify RED**
  Run: `pytest v4/tests/test_v4_model.py -v` (in `C:\projects\va-cfc`)
  Expected: FAIL (`ModuleNotFoundError: No module named 'v4'`).

- [ ] **Step 3: Implement `v4/__init__.py`, `v4/state.py`, and `v4/model.py`**
  Implement exact 12-dim `AffectStateV4`, `PurePythonVACfCEngineV4` (using exact same `erf` GELU approximation as `src/cfc/engine.ts` so parity is `< 5e-5`), and PyTorch `VACfCV4Net` / `V4Network` / `pack_v4` / `loss_v4` / `export_weights_dict`.

- [ ] **Step 4: Run test to verify GREEN**
  Run: `pytest v4/tests/test_v4_model.py -v`
  Expected: PASS (3/3).

---

### Task 2: VA-CfC v4 Dataset Builder (`arc1`–`arc18`) & Audit (`C:\projects\va-cfc\v4\`)

**Files:**
- Create: `C:\projects\va-cfc\v4\dataset.py`
- Test: `C:\projects\va-cfc\v4\tests\test_v4_dataset.py`

**Interfaces:**
- Consumes: `C:\projects\va-cfc\data\trajectories.jsonl` (read-only), `v4/state.py`
- Produces: `build_v4_dataset(seed=20261217) -> List[dict]`, `audit_v4_corpus(trajs) -> dict`, writes `C:\projects\va-cfc\v4\data\trajectories_v4.jsonl`

- [ ] **Step 1: Write failing dataset audit & invariant tests in `C:\projects\va-cfc\v4\tests\test_v4_dataset.py`**

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from v4.dataset import build_v4_dataset, audit_v4_corpus


def test_v4_dataset_covers_all_18_arcs_with_clean_splits_and_zero_leakage():
    trajs = build_v4_dataset(seed=20261217)
    audit = audit_v4_corpus(trajs)
    scenarios = set(audit["scenario_counts_by_split"].keys())
    for required in (
        "arc1_anxious_followup_to_fade",
        "arc13_spontaneous_reflection_calm",
        "arc14_reflection_to_expression",
        "arc15_reflection_low_energy_silent",
        "arc16_hook_and_reflection_coexist",
        "arc17_cooldown_and_interrupt_suppress",
        "arc18_reflection_delayed_expression",
    ):
        assert required in scenarios
        counts = audit["scenario_counts_by_split"][required]
        assert counts.get("train", 0) >= 6 and counts.get("val", 0) >= 2 and counts.get("test", 0) >= 2
    assert audit["new_arc_test_signature_overlap"] == 0
    # Verify zero-clue spontaneous reflection positives exist in test split
    spont = [t for t in trajs if t["scenario_type"] == "arc13_spontaneous_reflection_calm" and t["split_hint"] == "test"]
    assert any(any(v[3] >= 0.5 and v[2] < 0.5 for v in t["targets"].values()) for t in spont)
    # Verify low-energy silent reflection keeps expression target < 0.5
    low_e = [t for t in trajs if t["scenario_type"] == "arc15_reflection_low_energy_silent" and t["split_hint"] == "test"]
    assert all(all(v[2] < 0.5 for v in t["targets"].values()) for t in low_e)
```

- [ ] **Step 2: Run test to verify RED**
  Run: `pytest v4/tests/test_v4_dataset.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'v4.dataset'`).

- [ ] **Step 3: Implement `C:\projects\va-cfc\v4\dataset.py`**
  - Load all 226 `arc1`–`arc12` trajectories from `data/trajectories.jsonl` (read-only), preserving `split_hint` and `followup_order`, mapping `target_u0` (unified expression = followup OR mood-matched clue share) and `target_u1` (reflection = clue-sparked reflection).
  - Generate `arc13`–`arc18` (104 train / 26 val / 26 test = 156 trajectories, total 382 trajectories) with disjoint randomized timestamps/pulses per split, plus `reflection_order` triples `[early_ts, trigger_ts, post_reflect_cooldown_ts]` on `arc13`/`arc14` for ranking hinge loss.
  - Implement `audit_v4_corpus` checking unique IDs, monotonic timestamps, exact probe/target keys, and zero event-pulse-zone signature overlap on new arcs.

- [ ] **Step 4: Run test & generate `v4/data/trajectories_v4.jsonl`**
  Run: `pytest v4/tests/test_v4_dataset.py -v && python -m v4.dataset`
  Expected: PASS and writes `C:\projects\va-cfc\v4\data\trajectories_v4.jsonl`.

---

### Task 3: Train VA-CfC v4, Baselines, LOSO Generalization & Export Weights (`C:\projects\va-cfc\v4\`)

**Files:**
- Create: `C:\projects\va-cfc\v4\train.py`
- Create: `C:\projects\va-cfc\v4\evaluate.py`
- Output: `C:\projects\va-cfc\v4\data\va_cfc_v4.json`, `C:\projects\va-cfc\v4\results\metrics_summary.json`, `C:\projects\va-cfc\v4\results\generalization_summary.json`

**Interfaces:**
- Consumes: `v4/data/trajectories_v4.jsonl`, `v4/model.py`, `v4/state.py`, `data/factory.json` + `c:\projects\dsh-world\assets\cfc\motivation-v1.json` (for transitional baseline comparison)
- Produces: `C:\projects\va-cfc\v4\data\va_cfc_v4.json` (version `"va_cfc_v4_unified_reflection"`, `input_dim: 12`, `hidden_dim: 24`, `backbone_units: 32`, `thr_expression`, `thr_reflection`, `weights`)

- [ ] **Step 1: Implement `v4/train.py` and `v4/evaluate.py`**
  - Train 3 seeds (`42, 102, 202`) of `va_cfc`, `gru`, and `cfc` for 260 epochs (`AdamW(lr=8e-3, wd=1e-3)` + cosine schedule), selecting each run's best epoch strictly by validation loss.
  - Select best `va_cfc` seed by validation loss and export `v4/data/va_cfc_v4.json`.
  - Evaluate held-out test split on: `va_cfc` (3 seeds), `gru` (3 seeds), `cfc` (3 seeds), `zero_h` ablation, and transitional `v3.2 + motivation-v1` baseline.
  - Report: `v_mae`, `a_mae`, `va_mae`, `expression` P/R/F1/FPR + subgroup F1 (`followup_only`, `reflection_sharing`, `coexist`), `reflection` P/R/F1/FPR + `zero_clue_reflection_recall` + `post_reflection_cooldown_fpr`, ECE for both heads, `arc1` monotonic decay rate, PyTorch ↔ pure-Python max abs diff, and LOSO leave-one-scenario-out on `arc13`–`arc18`.

- [ ] **Step 2: Run training & full evaluation**
  Run: `python -m v4.train --epochs 260 && python -m v4.evaluate` (in `C:\projects\va-cfc`)
  Expected quality gates:
  - `VA_MAE < 0.08`
  - `expression_f1 >= 0.90` and `reflection_f1 >= 0.90` on held-out test
  - `zero_clue_reflection_recall >= 0.90` and `post_reflection_cooldown_fpr <= 0.05`
  - `arc1` monotonic decay `100%`
  - PyTorch ↔ pure-Python max error `< 5e-5`
  - `va_cfc` beats `zero_h` ablation and transitional `v3.2 + motivation-v1`

- [ ] **Step 3: Verify existing v1 tests in `C:\projects\va-cfc` are untouched and still pass**
  Run: `pytest tests/ v4/tests/ -v` (in `C:\projects\va-cfc`)
  Expected: All v1 and v4 tests PASS.

---

### Task 4: Upgrade `dsh-world` Engine & SDK to VA-CfC v4 + Cross-Language Parity Test

**Files:**
- Copy: `C:\projects\va-cfc\v4\data\va_cfc_v4.json` → `c:\projects\dsh-world\assets\cfc\va_cfc_v4_weights.json`
- Copy: `C:\projects\va-cfc\v4\data\trajectories_v4.jsonl` → `c:\projects\dsh-world\assets\cfc\dream-replay.jsonl`
- Delete: `c:\projects\dsh-world\assets\cfc\motivation-v1.json`, `c:\projects\dsh-world\scripts\fit-cfc-motivation.py`
- Modify: `c:\projects\dsh-world\src\cfc\engine.ts`
- Modify: `c:\projects\dsh-world\src\cfc\sdk.ts`
- Create: `c:\projects\dsh-world\tests\cfc-v4-parity.test.mjs`

**Interfaces:**
- Produces:
  - `VACfCEngineV3TS` supporting v4 `input_dim = 12` weights, `probe(nowTs, _minutesToAlarm, clueExpiresTs, alarmRunning, policy?)` where `policy` has NO `weights` field (only `{ expressed?, waiting?, considered?, deferred?, canRead? }`), returning `{ valence, arousal, mood_label, expression_urge, reflection_urge, followup_urge, recall_urge, action, blocked_by, clue_id, reflection_ts?, defer_reflection? }`.
  - `createCfcSdk(sleepWindow?, thresholds?)` returning `{ engine, head, weightsId, dimension }` (no `motivation`).

- [ ] **Step 1: Write failing parity test in `c:\projects\dsh-world\tests\cfc-v4-parity.test.mjs`**
  Replays the held-out test split of `assets/cfc/dream-replay.jsonl` through `VACfCEngineV3TS` and compares every probe's `[valence, arousal, expression_urge, reflection_urge]` and `(action, blocked_by, clue_id)` against `C:\projects\va-cfc\v4\results\factory_v4_predictions.csv` (or bundled expected fixture), asserting `maxErr < 5e-5` and 0 action mismatches.

- [ ] **Step 2: Run parity test to verify RED**
  Run: `node --experimental-strip-types --disable-warning=ExperimentalWarning --test tests/cfc-v4-parity.test.mjs`
  Expected: FAIL (`input_dim=10` mismatch / missing v4 weights).

- [ ] **Step 3: Copy v4 assets, remove `motivation-v1.json` & `fit-cfc-motivation.py`, update `src/cfc/engine.ts` and `src/cfc/sdk.ts`**
  - Update `inputDim = 12`, `rawFeat` (12 dims), `urge_head` concat (`hNext.concat([v, a, feat[6], feat[7], feat[8], feat[9]])`), `onEvent` (`isReflected`, `isExpressionSent`, `thought` state).
  - Remove `MotivationWeights` and logistic `score(...)` completely.
  - Keep `followup_urge` (= `expression_urge` when waiting, else raw/alias) and `recall_urge` (= `reflection_urge`) for snapshot/client compatibility.

- [ ] **Step 4: Run parity test to verify GREEN**
  Run: `node --experimental-strip-types --disable-warning=ExperimentalWarning --test tests/cfc-v4-parity.test.mjs`
  Expected: PASS (`maxErr < 5e-5`).

---

### Task 5: Lifecycle Migration, Night-Training (`dreamTrainer.ts`), World Wiring & Test Suite Updates

**Files:**
- Modify: `c:\projects\dsh-world\src\cfc\lifecycle.ts`
- Modify: `c:\projects\dsh-world\src\cfc\world.ts`
- Modify: `c:\projects\dsh-world\src\cfc\dreamTrainer.ts`
- Modify: `c:\projects\dsh-world\src\cfc\dream.ts`
- Modify: `c:\projects\dsh-world\src\senses\cfc\controller.ts`
- Modify: `c:\projects\dsh-world\tests\cfcReflection.test.mjs`
- Modify: `c:\projects\dsh-world\tests\cfc-lifecycle.test.mjs`
- Modify: `c:\projects\dsh-world\tests\cfc-bridge.test.mjs`
- Modify: `c:\projects\dsh-world\tests\cfc-delivery.test.mjs`
- Modify: `c:\projects\dsh-world\tests\cfcThresholdsAndToggle.test.ts`
- Modify: `c:\projects\dsh-world\NOTES.md`

**Interfaces:**
- Produces:
  - `createWorldClock` smoothly migrates checkpoints whose `weightsId !== weightsId` (same `worldId`) by keeping `recentThoughts`, resetting `anchor.h = null` and `afterEvent = undefined`, and saving the upgraded checkpoint without throwing.
  - `createWorldCfc` drops incompatible `dreamState.active` when `validDreamVersion` fails after a weights upgrade.
  - `fitDream` trains 4 biases against v4 `va_cfc_v4_weights.json` + v4 `dream-replay.jsonl` + v4 canaries (both followup and zero-clue reflection).

- [ ] **Step 1: Add failing migration & v4 canary tests in `tests/cfc-lifecycle.test.mjs` and `tests/cfcReflection.test.mjs`**
  - Test loading a v3.2 checkpoint (`weightsId: 'legacy-v32'`, 24-dim `h`, `recentThoughts: [...]`) into v4 `createWorldCfc`: starts cleanly with 0 faults, preserves `recentThoughts`, resets `h`, and updates `weightsId`.
  - Test `fitDream` canaries pass on `va_cfc_v4_weights.json`.

- [ ] **Step 2: Run targeted tests to verify RED**
  Run: `node --experimental-strip-types --disable-warning=ExperimentalWarning --test tests/cfc-lifecycle.test.mjs tests/cfcReflection.test.mjs`
  Expected: FAIL (`世界或权重版本不匹配` / v3.2 path references).

- [ ] **Step 3: Implement migration, dreamTrainer v4, and test updates**
  - Update `lifecycle.ts` (`start()` migrates mismatched `weightsId` for same `worldId`; remove `reflectionSince` external age hack if no longer needed by engine!).
  - Update `world.ts` (validate `dreamState.active` with `validDreamVersion`, drop if invalid from older weights; remove `motivation` pass-through).
  - Update `dreamTrainer.ts` & `dream.ts` to v4 weights, `['valence', 'arousal', 'expression', 'reflection']`, and v4 canaries.
  - Update all CfC tests referencing `va_cfc_v3_2_weights.json` to `va_cfc_v4_weights.json` and update `NOTES.md`.

- [ ] **Step 4: Run targeted CfC tests to verify GREEN**
  Run: `node --experimental-strip-types --disable-warning=ExperimentalWarning --test tests/cfc*.test.{mjs,ts}`
  Expected: All CfC tests PASS.

---

### Task 6: Full Verification & Docker Container (`dsh-va-cfc-verify`) Deployment

**Files:**
- Deploy packed tarball to `dsh-va-cfc-verify:/tmp/dsh-world-0.8.11-<hash>.tgz`

- [ ] **Step 1: Run full local verification suite in `c:\projects\dsh-world`**
  Run: `npm run typecheck`, `npm run build`, `npm run test:package`, `npm test`, and `npm pack`.
  Expected: 0 type errors, build clean, package smoke passes, 0 test failures.

- [ ] **Step 2: Back up, install v4 package into `dsh-va-cfc-verify`, and restart `dsh web` with `TZ=Asia/Shanghai`**
  - Verify `dsh-va-cfc-verify`'s existing v3.2 `cfc/state.json` migrates cleanly to v4 `weightsId` with 0 faults, preserves `recentThoughts`, and reports live `expressionUrge` and `reflectionUrge` from VA-CfC v4.
