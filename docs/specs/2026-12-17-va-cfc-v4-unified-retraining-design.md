# VA-CfC v4 Design Spec: Unified Expression & Native Autonomous Reflection

**Date:** 2026-12-17
**Repositories:**
- Training, evaluation, and paper artifacts: `C:\projects\va-cfc`
- Runtime host integration: `C:\projects\dsh-world`

---

## 1. Purpose & Success Criteria

Replace the transitional hand-fitted logistic readout (`assets/cfc/motivation-v1.json`) with an end-to-end trained **VA-CfC v4** continuous-time recurrent model whose own `urge_head` natively outputs both behavioral urges directly from the liquid hidden state `h(t)`:

1. **`valence`, `arousal`** $\in [-1, +1]^2$: continuous emotional trajectory (preserving all v3.2 emotional dynamics).
2. **`expression_urge`** $\in [0, 1]$: a single unified expression urge merging waiting-for-reply followups, post-reflection sharing/expression, and clue-driven sharing.
3. **`reflection_urge`** $\in [0, 1]$: a natively learned autonomous thinking / spontaneous memory reflection urge that rises organically during quiet alone time, modulates by mood and time-of-day, accelerates with optional clues, and enters cooldown after reflection — with **zero hand-written decay or pacing formulas** in the input vector.

### Hard Constraints
- **Preserve v1 / v3.2 reproducibility:** Never overwrite `C:\projects\va-cfc\data\factory.json`, `data\trajectories.jsonl`, or v1 `results\*`. All v4 training code, dataset, checkpoints, and evaluation reports live cleanly under `v4/` (or version-suffixed paths) alongside v1 so existing v1 tests and paper baseline remain intact and ready for a future v2 / Zenodo release update.
- **Zero leaked formulas:** `dt_hours` enters ONLY `LiquidCfCCell`'s continuous-time gate. No elapsed-time features (`age`, `log(1+age)`, exponential decays) may appear in the feature vector.
- **Exact Python ↔ TypeScript numerical parity:** Point-by-point max absolute error between PyTorch (`v4/model.py`), pure-Python reference, and TypeScript (`src/cfc/engine.ts`) across the full v4 test split must be $< 5 \times 10^{-5}$.
- **Safe upgrade for live worlds:** Existing `cfc/state.json` files from v3.2 must migrate cleanly without crashing or losing `recentThoughts` or console threshold settings (`recallThreshold`, `expressionThreshold`).

---

## 2. Model Architecture (VA-CfC v4)

### 2.1 Feature Vector (`INPUT_DIM = 12`)

Pure factual inputs only. On read-only `probe(now)` steps, all discrete event slots (`0..5`) are `0.0`; only continuous-state facts (`6..11`) are populated.

| Index | Name | Range | Meaning | Event step | Probe step |
|---|---|---|---|---|---|
| 0 | `pulse_v` | `[-1, 1]` | Semantic valence impulse (from Qwen3-Embedding + VA head) | Event pulse | `0` |
| 1 | `pulse_a` | `[-1, 1]` | Semantic arousal impulse | Event pulse | `0` |
| 2 | `is_hook` | `{0, 1}` | Assistant sent a message expecting a reply (`self_emotional_hook`, or `expression_sent` with `expectsReply=true`) | `0/1` | `0` |
| 3 | `is_reply_or_close` | `{0, 1}` | Partner replied, calm chat closed, or partner declared busy | `0/1` | `0` |
| 4 | `is_expression_sent` | `{0, 1}` | Proactive expression delivered (`self_followup_sent`, `expression_sent`, `clue_handed_off`) | `0/1` | `0` |
| 5 | `is_reflected` | `{0, 1}` | Private autonomous reflection finished and wrote back its pulse (`reflected`) | `0/1` | `0` |
| 6 | `waiting_reply` | `{0, 1}` | Factual flag: currently waiting for partner reply (`unansweredHookActive && !partnerBusyActive`) | Live fact | Live fact |
| 7 | `has_unexpressed_thought` | `{0, 1}` | Factual flag: an unexpressed reflection thought or valid clue is currently held and readable | Live fact | Live fact |
| 8 | `context_valence` | `[-1, 1]` | Valence of held thought/clue context (`0` when `feat[7] == 0`) | Live fact | Live fact |
| 9 | `context_urgency` | `[0, 1]` | Urgency / importance of held thought/clue context (`0` when `feat[7] == 0`) | Live fact | Live fact |
| 10 | `sin_tod` | `[-1, 1]` | $\sin(2\pi \cdot \text{hour} / 24)$ in world local time | Local time | Local time |
| 11 | `cos_tod` | `[-1, 1]` | $\cos(2\pi \cdot \text{hour} / 24)$ in world local time | Local time | Local time |

**Why `is_reflected`, `waiting_reply`, and `has_unexpressed_thought` are needed:**
- Without `is_reflected`, `onEvent('reflected')` is indistinguishable from a neutral pulse step, preventing CfC from learning post-reflection cooldown cleanly.
- `waiting_reply` and `has_unexpressed_thought` are zero-decay boolean facts (mirroring v3.2's `has_valid_clue`) that let `urge_head` natively separate "eligible to express" from "quiet alone time" without external host heuristics.

### 2.2 Network Topology (~4.5k parameters)

Identical liquid cell structure to v3.2, with `INPUT_DIM = 12`:
- **`LiquidCfCCell(input_size=12, hidden_size=24, backbone_units=32)`**:
  - `backbone`: `Linear(36, 32) -> LayerNorm(32) -> SiLU`
  - `ff1`, `ff2`: `Linear(32, 24) -> tanh`
  - `time_a`, `time_b`: `Linear(32, 24)` (`rate = softplus(time_a)`, `t_interp = sigmoid(rate * dt + time_b)`, `decay = exp(-rate * dt)`)
  - `h_next = decay * h_prev + (1 - decay) * (f1 * (1 - t_interp) + f2 * t_interp)`
- **`affect_head`**: `Linear(24, 16) -> LayerNorm(16) -> GELU -> Linear(16, 2) -> tanh` → `(v, a)`
- **`urge_head`**: input is `concat(h_next [24], v, a [2], feat[6:10] [4])` = **30 dims** → `Linear(30, 16) -> LayerNorm(16) -> GELU -> Linear(16, 2) -> sigmoid` → `(expression_urge, reflection_urge)`.

Because the final layer biases remain 4 scalars (`affect_head.3.bias[0..1]` and `urge_head.3.bias[0..1]`), night training (`dreamTrainer.ts`) keeps its exact 4-bias bounded readout fine-tuning with zero structural change.

### 2.3 Action Gating Rules (`probe`)

Hard safety gates remain outside the neural network (never overridden by raw scores):
1. `inSleepWindow(hour, minute, sleepWindow)` → `action: "none", blocked_by: "sleep_window"`
2. `alarmInProgress || alarmRunning` → `action: "none", blocked_by: "alarm_in_progress"` (sets `defer_reflection: true` if `reflection_urge >= thrRecall && !partnerBusyActive` so one missed reflection runs right after the alarm turn ends)
3. `partnerBusyActive` → `action: "none", blocked_by: "partner_busy"`
4. **Expression admission** (`expression_urge >= thrExpression` and not blocked by deferred reflection or already-consumed opportunity):
   - Eligibility guard: requires either `waiting_reply` (valid waiting hook) OR `has_unexpressed_thought` (unexpressed reflection with readable memory ref, or valid undelivered clue). If neither factual condition holds, `action` stays `"none"` (or falls through to reflection).
   - Context attribution (for prompt framing & delivery receipt only, NOT separate thresholds):
     - If a valid unexpressed reflection is active and no waiting reply (or reflection-triggered): `action: "expression", clue_id: thought.ref`
     - If waiting for reply without a fresh unexpressed reflection: `action: "followup", clue_id: null`
     - If both waiting reply and an unexpressed reflection coexist: single wake (`considered = 'expression'`), `action: "expression"` if reflection carries an unread memory ref or stronger pulse, else `"followup"` — never two wakes.
     - Legacy external clue without reflection: `action: "recall", clue_id: activeClueId`
5. **Reflection admission** (`reflection_urge >= thrRecall` or `deferred`):
   - `action: "reflection", clue_id: hasClue ? activeClueId : null`
   - Never triggers a public chat message directly; runs private `reflect()` → embeds feeling → commits `reflected` event back into CfC `h`.

---

## 3. Dataset & Scenario Design (`C:\projects\va-cfc\v4\`)

### 3.1 Preserving Existing Dynamics (`arc1` – `arc12`, 226 trajectories)

All 226 existing trajectories from `data/trajectories.jsonl` are converted into v4 format with exact train/val/test split preservation:
- Target `[v, a, target_u0, target_u1]`:
  - `target_u0` (`expression_urge`): inherits v3.2's `followup` positives (`arc1`) AND clue-sharing positives (`arc3`, `arc4`, `arc10` positive mood-matched clue probes), verifying unified expression on both waiting-followup and clue-sharing!
  - `target_u1` (`reflection_urge`): `0.0` immediately after chat/reply/busy/followup cooldowns; `1.0` on clue-sparked pre-recall moments (`arc3`, `arc4`, `arc10` where `has_valid_clue=1` before delivery) and quiet long-alone anchors where appropriate.
- Monotonic decay ranking constraints on `arc1` (`f1 > f2 > f3 > faded` for both `arousal` and `expression_urge`) are preserved intact.

### 3.2 New Native Reflection & Unified Expression Scenarios (`arc13` – `arc18`, ~160 trajectories)

Generated with randomized timestamps, realistic pulse jitter, and strictly disjoint train / val / test seeds (zero template-pulse-zone leakage across splits, verified by `corpus_audit`):

| Scenario | Count (tr/va/te) | Behavioral Pattern Taught |
|---|---|---|
| `arc13_spontaneous_reflection_calm` | 20 / 5 / 5 | `partner_reply` / `calm_chat_closed` → early probes (5–20m): both urges low → quiet alone time (~50–90m, **zero clues**): `reflection_urge` rises $\ge 0.45$ (`expression_urge` stays low) → `reflected` with calm/mild pulse → post-reflection cooldown (5–25m): both urges low. |
| `arc14_reflection_to_expression` | 20 / 5 / 5 | Quiet alone time → `reflection_urge` rises → `reflected` with strong emotional pulse (excited positive or caring/urgent memory ref, high `context_urgency`) → **`expression_urge` rises $\ge 0.45$** while `reflection_urge` drops into cooldown → `expression_sent` (`expectsReply: false` or `true`) → cooldown drops both urges. |
| `arc15_reflection_low_energy_silent` | 16 / 4 / 4 | Negative low-energy state (`V < 0, A < 0`, e.g., post-cold-reply or disappointed fade) → takes longer alone time (~80–130m) for `reflection_urge` to rise → `reflected` produces low-arousal sad/tired pulse → **`expression_urge` stays suppressed** (she reflects quietly without bothering partner). |
| `arc16_hook_and_reflection_coexist` | 16 / 4 / 4 | Unanswered hook (`waiting_reply = 1`) + quiet period → `reflection_urge` rises → `reflected` writes back pulse → unified `expression_urge` rises cleanly → single `expression_sent` with `expectsReply: false` clears both urges into cooldown. |
| `arc17_cooldown_and_interrupt_suppress` | 16 / 4 / 4 | Hard negative cases: right after `partner_reply`, rapid chat exchanges, `partner_declared_busy`, right after `reflected` (back-to-back reflection prevention), right after `expression_sent` (no double-texting), and partner interrupting right after a `reflected` event (`partner_reply` immediately drops both urges). |
| `arc18_reflection_delayed_expression` | 16 / 4 / 4 | `reflected` with moderate-high pulse → brief settle/alarm pause (5–25m) → `expression_urge` remains elevated / rises across threshold after pause → `expression_sent` → cooldown; also includes silent choice / long fade (>3h) where unexpressed thought naturally decays back below threshold. |

Total dataset: ~390–400 trajectories across 18 scenario families.

---

## 4. Training, Ablation & Evaluation Pipeline (`C:\projects\va-cfc\v4\`)

### 4.1 Training Protocol
- **Models compared (3 seeds: 42, 102, 202):**
  1. `va_cfc_v4` (our `LiquidCfCCell` 12-dim v4)
  2. `gru_v4` (matched-capacity GRUCell baseline with `dt` concatenated)
  3. `cfc_v4` (standard `ncps` CfCCell baseline)
  4. `zero_h` ablation (zeroing `h` at every probe to prove recurrent continuous-time state carries the dynamics)
  5. `transitional_v3_2_plus_motivation` (previous v3.2 + `motivation-v1.json` max-rule baseline, evaluated on the exact same v4 test split!)
- **Loss function:**
  - `1.5 * smooth_l1_loss(V, target_V) + 1.5 * smooth_l1_loss(A, target_A)`
  - `BCE(expression_urge, target_expr) + BCE(reflection_urge, target_refl)`
  - Preserved `arc1` monotonic decay hinge loss (`f1 > f2 > f3 > faded` on `A` and `expression_urge`)
  - Reflection cooldown & monotonic rise auxiliary hinge on `arc13`/`arc14` (`early < trigger` and `post_reflect_cooldown < trigger`)
- **Optimizer:** `AdamW(lr=8e-3, weight_decay=1e-3)` + `CosineAnnealingLR(T_max=260, eta_min=4e-4)`, grad clip `1.5`, best checkpoint selected strictly by **validation loss** (test split untouched until final evaluation).

### 4.2 Evaluation Metrics & Gates
All reported on the held-out **test split** + **leave-one-scenario-out (LOSO)** generalization across new arcs:
1. `V_MAE`, `A_MAE`, `VA_MAE` (must stay comparable to v3.2, target `< 0.08`)
2. `expression` precision / recall / F1 / FPR + breakdown by **followup-only**, **reflection-sharing-only**, and **coexisting** subgroups
3. `reflection` precision / recall / F1 / FPR (specifically verifying **zero-clue spontaneous reflection** recall & post-reflection cooldown FPR)
4. Expected Calibration Error (ECE) on both heads
5. `arc1` monotonic decay pass rate (`100%` on test)
6. Thresholds selected on **val split** (default target `0.45` checked; if optimal differs significantly, inspect calibration before accepting)
7. **Parity test:** PyTorch vs pure-Python vs TypeScript max abs diff `< 5e-5` across all test probes

### 4.3 Exported Artifacts
- `C:\projects\va-cfc\v4\data\trajectories_v4.jsonl`
- `C:\projects\va-cfc\v4\data\va_cfc_v4.json` (version: `"va_cfc_v4_unified_reflection"`, `input_dim: 12`, `hidden_dim: 24`, `backbone_units: 32`, weights + metadata)
- `C:\projects\va-cfc\v4\results\*` (predictions, metrics summary, LOSO generalization, timing audit, comparison vs transitional `v3.2 + motivation-v1`)
- Ready-to-sync figures & metric tables for a follow-up paper / Zenodo v2 update (kept separate from published v1 files).

---

## 5. `dsh-world` Runtime Integration

1. **Assets:**
   - Copy `va_cfc_v4.json` → `assets/cfc/va_cfc_v4_weights.json` (and update `assets/cfc/dream-replay.jsonl` to v4 schema).
   - Remove `assets/cfc/motivation-v1.json` and `scripts/fit-cfc-motivation.py`.
2. **Engine (`src/cfc/engine.ts` & `src/cfc/sdk.ts`):**
   - Update `VACfCEngineV3TS` (keeping exported class/type names backward-compatible or cleanly aliasing v4) to `input_dim = 12`, implementing the 12-dim `rawFeat`, `urge_head` reading `[hNext, v, a, feat[6..9]]`, and direct `[expression_urge, reflection_urge]` outputs — **no `motivation` parameter or logistic score helper**.
   - Keep `followup_urge` / `recall_urge` fields populated (mapped cleanly to `expression_urge` / `reflection_urge` or deprecated aliases) so console snapshot & tests stay clean.
   - `onEvent('reflected')` sets `isReflected = 1.0`, stores `this.thought`, and feeds `(pulse_v, pulse_a, is_reflected=1, context_valence, context_urgency)` directly into CfC `h`.
   - `onEvent('expression_sent' | 'self_followup_sent' | 'clue_handed_off')` sets `isExpressionSent = 1.0` and clears unexpressed thought state cleanly.
3. **Checkpoint & State Migration (`src/cfc/lifecycle.ts` & `src/cfc/world.ts`):**
   - When loading an older v3.2 `cfc/state.json` whose `weightsId` mismatches v4:
     - Log/handle cleanly instead of throwing `世界或权重版本不匹配`!
     - Preserve `recentThoughts` (including `consumed` flags), `waitingSince`, and console thresholds (`recallThreshold`, `expressionThreshold`).
     - Reset `anchor.h = null` and `dream` biases (incompatible with v4 weights) so the world seamlessly starts evolving on v4 from the next tick.
4. **Night Training (`src/cfc/dreamTrainer.ts`):**
   - Point `factoryPath` to `va_cfc_v4_weights.json`.
   - Target dims become `['valence', 'arousal', 'expression', 'reflection']` (accepting legacy `'followup'`/`'recall'` keys if present in stored feedback).
   - Update `canaries()` to verify BOTH:
     - waiting followup + cooldown + sleep window + alarm block, AND
     - zero-clue autonomous reflection rise + post-reflection cooldown + reflection-to-expression!
5. **Testing & Verification:**
   - Add Python ↔ TS exact parity test in `tests/`.
   - Update `tests/cfcReflection.test.mjs`, `tests/cfc-lifecycle.test.mjs`, `tests/cfcChatMood.test.ts`, and `dream` tests to verify the v4 native heads, old checkpoint migration, and unified expression/reflection lifecycle.
   - Run full `npm run typecheck`, `npm test`, `npm run build`, `npm run test:package`, and deploy to `dsh-va-cfc-verify` container.

---

## 6. Out of Scope (Follow-up)
- Editing `C:\projects\va-cfc\paper\va-cfc.tex` and preparing the Zenodo v2 release bundle will be handled as a dedicated follow-up step once v4 training results and live container runs are verified.
