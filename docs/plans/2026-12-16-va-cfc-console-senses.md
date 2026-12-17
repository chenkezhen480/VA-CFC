# VA-CfC 控制台接管与感官一键部署 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move CfC control out of manual `cordis.patch.yml` config into a dedicated 「VA-CfC」 console tab (single bundled toggle + privacy confirmation + configurable followup/recall thresholds + one-click Python/`uv`/`torch`/`transformers` + `Qwen/Qwen3-Embedding-0.6B` setup), show a read-only status line in 「健康 → 感官与表达」, and remove the hardcoded `'0.2.1-rc.2'` version lock in `src/cfc/privateOutput.ts`.

**Architecture:** Keep the existing pure-TS CfC core (`src/cfc/*`) and `lib/cfc/sdk.js` contract intact with minimal extensions for runtime threshold updates (`followup` and `recall`) and capability-only `LlmRuntime` checks. Add `src/senses/cfc/` to own shared `<dshHome>/worlds/.senses/cfc/` environment probing, `uv`/Python bootstrapping, mirrored `Qwen3-Embedding-0.6B` downloading with SHA-256 verification, and per-world hot-reconcilable CfC lifecycle management (`worldSwitch` + `src/index.ts` + console routes + `client/index.js`).

**Tech Stack:** TypeScript (`node --experimental-strip-types`), Node.js `node:test` + `node:assert/strict`, Node `fetch` + `node:crypto` + `node:child_process`, React (`createElement` in `client/index.js`).

**Spec:** `docs/superpowers/specs/2026-12-16-va-cfc-console-senses-design.md`

## Global Constraints

- Do NOT introduce any periodic background timer for `memoryFlash` or spontaneous diary sampling (`memoryFlash` stays untouched; spontaneous diary recall is deferred to `C:\projects\va-cfc\后续规划.md`).
- Remove `supportedPackageVersion === '0.2.1-rc.2'` check in `src/cfc/privateOutput.ts`; check only `runtime instanceof LlmRuntime` and `typeof Reflect.get(LlmRuntime.prototype, 'adapterStream') === 'function'`.
- Shared environment path is `<dshHome>/worlds/.senses/cfc/`; per-world settings live in `<worldDir>/world.json` and state in `<worldDir>/cfc/state.json`.
- Pinned `Qwen/Qwen3-Embedding-0.6B` revision: `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`; `model.safetensors` SHA-256: `0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd`; PyTorch `2.7.1` CPU + Transformers `4.57.6`.
- Thresholds (`followupThreshold`, `recallThreshold`) must fall in `[0.05, 0.95]`, default `0.45`; changing thresholds must NOT change `weightsId` or break `dreamTrainer` synthetic validation.
- All console write routes (`POST /console/cfc/install`, `/console/cfc/toggle`, `/console/cfc/thresholds`) require same-origin host check and `x-dsh-world: 1` header; existing `cfc/clue`, `cfc/rollback`, `cfc/feedback` routes remain owner-gated.
- In `client/index.js`, 「健康 → 感官与表达」 shows ONLY CfC current status; top-level `TABS` adds `['cfc', 'VA-CfC']` with bundled toggle + privacy checkbox + environment installer + followup/recall threshold inputs.
- Preserve ESM `.ts` relative import specifiers throughout `src/` and `tests/` for Node `--experimental-strip-types` and `tsconfig.build.json`.

## Review Focus

1. Corrupted/truncated `model.safetensors` or mismatching SHA-256 during download: must fail verification, keep `models/Qwen3-Embedding-0.6B` untouched, expose `env.status === 'failed'`, and discard invalid `.tmp` file on retry -> pinned in **Task 3**.
2. Multi-world concurrent install & mid-install cancel: two worlds triggering install must join one shared task; cancelling must kill child process trees without marking `ready` -> pinned in **Task 4**.
3. Hot toggle off/on while world life line is running: toggling off must stop `WorldCfc` (flushing `state.json` and closing Python worker) and disable `cfcHostActive()`; toggling back on must resume from saved `state.json` -> pinned in **Task 5**.
4. Out-of-range or malformed threshold values (`NaN`, `0`, `1.2`, `'abc'`): HTTP `/console/cfc/thresholds` must return `400`, and malformed `world.json` must fall back safely to `0.45` -> pinned in **Task 2** and **Task 5**.
5. Enabling VA-CfC without `audited`, without ready environment, with `config.bridge: true`, or without `adapterStream`: `/console/cfc/toggle` must reject with `400` and clear Chinese explanation -> pinned in **Task 5**.

---

### File Structure

- Modify: `src/cfc/privateOutput.ts` — remove `'0.2.1-rc.2'` package version lock; keep `LlmRuntime` + `adapterStream` capability gate.
- Modify: `src/cfc/engine.ts` — export threshold constants/validator, accept optional thresholds in `VACfCEngineV3TS`, add `setThresholds()`.
- Modify: `src/cfc/sdk.ts` — pass optional `thresholds` into `VACfCEngineV3TS`.
- Modify: `src/cfc/world.ts` — accept optional `thresholds` and expose `setThresholds()`.
- Modify: `docs/cfc-v2.md` — reflect capability-based `dsh-llm` support instead of hardcoded `0.2.1-rc.2`.
- Modify: `src/worldSwitch.ts` — add `cfc` persistence (`enabled`, `audited`, `followupThreshold`, `recallThreshold`) with legacy `config.cfc` initial fallback.
- Create: `src/senses/cfc/env.ts` — shared `<dshHome>/worlds/.senses/cfc` paths, system Python detector, legacy/shared env validator, offline Python encoder smoke probe.
- Create: `src/senses/cfc/modelDownload.ts` — pinned `Qwen/Qwen3-Embedding-0.6B` manifest, `huggingface.co` / `hf-mirror.com` downloader, path-traversal guard, progress reporting, SHA-256 verification, atomic promotion.
- Create: `src/senses/cfc/installer.ts` — global shared-dir mutex installer (`uv` bootstrap + standalone Python 3.11 + venv + CPU `torch==2.7.1` + `transformers==4.57.6` + model download + offline probe + cancellation).
- Create: `src/senses/cfc/controller.ts` — world-level dynamic CfC controller bridging `worldSwitch`, `createCfcInstaller`, home `agent.options`, `WorldCfc` lifecycle, and `snapshot.cfc`.
- Modify: `src/senses/index.ts` — re-export CfC senses installer/controller helpers cleanly.
- Modify: `src/promptSection.ts` — add optional `cfcHostActive?(): boolean` on `WorldPromptSource`.
- Modify: `src/runtime.ts` — check `world.cfcHostActive?.() ?? !!world.cfcHost` before populating `cfcInput` or intercepting stream.
- Modify: `src/life/runtime.ts` — `cfc` dep stays `{ start(): void; stop(): void }`.
- Modify: `src/console/snapshot.ts` — include `cfc?: unknown` in `SnapshotDeps` and returned snapshot.
- Modify: `src/console/routes.ts` — add `/console/cfc/install`, `/console/cfc/toggle`, `/console/cfc/thresholds` and dynamic `cfcActive` check for `/console/cfc/{clue,rollback,feedback}`.
- Modify: `src/index.ts` — wire `createCfcInstaller` (profile-shared via `dshWorldProfile`) + `createWorldCfcController` into memory/life/wechat/console.
- Modify: `client/index.js` — add VA-CfC status row under `Health` -> `感官与表达`, add `['cfc', 'VA-CfC']` tab + `VaCfc` component.
- Create: `tests/cfcThresholdsAndToggle.test.ts` — unit + integration tests for threshold config, dynamic toggle, and unlocked `privateOutput`.
- Create: `tests/cfcSensesEnv.test.ts` — unit tests for Python probe, `uv` bootstrap, HF/mirror model download + SHA-256 checks, concurrent install mutex, and cancellation.
- Modify: `tests/console.test.ts` — route and client UI verification for new CfC endpoints and UI components.

---

### Task 1: Core CfC Threshold Configuration & Capability-Only Private Output

**Files:**
- Modify: `src/cfc/privateOutput.ts:1-52`
- Modify: `src/cfc/engine.ts:152-193`
- Modify: `src/cfc/sdk.ts:1-27`
- Modify: `src/cfc/world.ts:29-44,64-68,261-324`
- Modify: `docs/cfc-v2.md:23`
- Create: `tests/cfcThresholdsAndToggle.test.ts`

**Interfaces:**
- Produces:
  - `src/cfc/engine.ts`: `DEFAULT_CFC_THRESHOLD = 0.45`, `MIN_CFC_THRESHOLD = 0.05`, `MAX_CFC_THRESHOLD = 0.95`, `validCfcThreshold(value: unknown): value is number`, `CfcThresholds { followup?: number; recall?: number }`, `VACfCEngineV3TS.setThresholds(next: CfcThresholds): void`, `VACfCEngineV3TS.thresholds(): { followup: number; recall: number }`
  - `src/cfc/sdk.ts`: `createCfcSdk(sleepWindow?: [string, string], thresholds?: CfcThresholds)`
  - `src/cfc/world.ts`: `Options.thresholds?: CfcThresholds`, `WorldCfc.setThresholds(next: CfcThresholds): void`

- [ ] **Step 1: Write the failing test**

Create `tests/cfcThresholdsAndToggle.test.ts`:

```ts
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { LlmRuntime } from '@deepseek-ai/dsh-llm';
import { createLockedDshPrivateHost } from '../src/cfc/privateOutput.ts';
import { VACfCEngineV3TS, validCfcThreshold } from '../src/cfc/engine.ts';
import { createCfcSdk } from '../src/cfc/sdk.ts';
import { createWorldCfc } from '../src/cfc/world.ts';
import { fitDream } from '../src/cfc/dreamTrainer.ts';

test('createLockedDshPrivateHost checks LlmRuntime capability without pinning dsh-llm package version', () => {
  const fake = Object.create(LlmRuntime.prototype) as LlmRuntime;
  const host = createLockedDshPrivateHost(fake, (p, m) => p === 'p' && m === 'm', { finalOnly: true });
  assert.ok(host);
  assert.equal(host.supports('p', 'm'), true);
  assert.equal(createLockedDshPrivateHost({} as unknown, () => true), undefined);
});

test('VACfCEngineV3TS and createWorldCfc support configurable followup and recall thresholds without changing weightsId', t => {
  const dir = mkdtempSync(join(tmpdir(), 'dsh-cfc-thr-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const weights = JSON.parse(readFileSync(new URL('../assets/cfc/va_cfc_v3_2_weights.json', import.meta.url), 'utf8'));
  const engine = new VACfCEngineV3TS(weights, undefined, { followup: 0.9, recall: 0.2 });
  assert.deepEqual(engine.thresholds(), { followup: 0.9, recall: 0.2 });
  assert.equal(validCfcThreshold(0.45), true);
  assert.equal(validCfcThreshold(0.04), false);
  assert.equal(validCfcThreshold(0.96), false);
  assert.equal(validCfcThreshold(Number.NaN), false);
  assert.throws(() => engine.setThresholds({ followup: 0.01 }), RangeError);
  assert.throws(() => engine.setThresholds({ recall: 1.0 }), RangeError);

  const sdkDefault = createCfcSdk(undefined);
  const sdkCustom = createCfcSdk(undefined, { followup: 0.85, recall: 0.15 });
  assert.equal(sdkCustom.weightsId, sdkDefault.weightsId);

  const nowTs = '2026-12-16T10:00:00+08:00';
  const laterTs = '2026-12-16T10:05:00+08:00';
  const world = createWorldCfc({
    worldId: 'fish', worldDir: dir, timeZone: 'Asia/Shanghai',
    observeOnly: false, moodPrompt: true, now: () => new Date(nowTs),
    alarm: () => ({}), thresholds: { followup: 0.95, recall: 0.95 }, fault: () => {},
  });
  const owner = world.start()!;
  assert.equal(world.event(owner, { ts: nowTs, type: 'self_emotional_hook' }), true);
  const e = new VACfCEngineV3TS(weights, undefined, { followup: 0.95, recall: 0.15 });
  e.onEvent({ ts: nowTs, type: 'self_emotional_hook' });
  e.onEvent({ ts: nowTs, type: 'memory_fragment_spark', clue_id: 'c1', clue_valence: -0.5, clue_urgency: 0.8 });
  const highGate = e.probe(laterTs);
  e.setThresholds({ followup: 0.1, recall: 0.1 });
  const lowGate = e.probe(laterTs);
  assert.equal(highGate.action === 'none' || highGate.followup_urge < 0.95, true);
  assert.equal(lowGate.action, 'followup');
  world.setThresholds({ followup: 0.2, recall: 0.3 });
  world.stop();

  const candidate = fitDream({
    examples: [{ origin: { ts: '2026-12-14T15:15:00+08:00', anchor: e.dumpState() }, target: { valence: 0.2 } }],
  });
  assert.ok(candidate === null || Array.isArray(candidate.biases));
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `node --experimental-strip-types --test tests/cfcThresholdsAndToggle.test.ts`
Expected: FAIL (`validCfcThreshold` not exported / `setThresholds` missing / `createLockedDshPrivateHost` checks `'0.2.1-rc.2'`).

- [ ] **Step 3: Write minimal implementation across `privateOutput.ts`, `engine.ts`, `sdk.ts`, `world.ts`, and `docs/cfc-v2.md`**

In `src/cfc/privateOutput.ts`: remove `createRequire` / `supportedPackageVersion` / `packageRequire(...).version !== supportedPackageVersion` check:

```ts
import { BlockAssembler, isAgentLoopRequest, LlmRuntime, type GenerateOptions, type StreamChunk, type TokenUsage } from '@deepseek-ai/dsh-llm';
import { parseRole, roleInstruction, roleSchema } from './turn.ts';

const maxOutputChars = 64 * 1024;
const maxChunks = 32 * 1024;
const privateCapability = 'dsh-world-cfc-private-v1' as const;
const instructions = `${roleInstruction}\nJSON Schema: ${JSON.stringify(roleSchema)}`;

export type CfcRoleOutput = ReturnType<typeof parseRole>;
export type CfcPrivateFault = 'capability' | 'dispatch' | 'output' | 'callback';
export interface CfcPrivateReservation {
  signal: AbortSignal;
  current(): boolean;
  onRole(role: CfcRoleOutput, signal: AbortSignal): void | Promise<void>;
}
export interface CfcPrivateHost {
  readonly protocol: typeof privateCapability;
  readonly finalOnly?: boolean;
  supports(provider: string, model: string): boolean;
  /** Calls the same provider/model once, below public middleware. Must not log its request or raw response. */
  dispatch(request: GenerateOptions, role: { instruction: string; schema: typeof roleSchema }): AsyncIterable<StreamChunk>;
}

/** Verifies the internal adapterStream boundary directly on LlmRuntime without pinning a single package release string. */
export function createLockedDshPrivateHost(
  runtime: unknown, allowsRoute: (provider: string, model: string) => boolean,
  options: { finalOnly?: boolean } = {},
): CfcPrivateHost | undefined {
  if (!(runtime instanceof LlmRuntime)) return;
  const raw = Reflect.get(LlmRuntime.prototype, 'adapterStream');
  if (typeof raw !== 'function') return;
  return Object.freeze({
    protocol: privateCapability, finalOnly: options.finalOnly === true,
    supports: allowsRoute,
    dispatch(request: GenerateOptions, role: { instruction: string; schema: typeof roleSchema }): AsyncIterable<StreamChunk> {
      const text = role.instruction === roleInstruction && role.schema === roleSchema
        ? instructions : `${role.instruction}\nJSON Schema: ${JSON.stringify(role.schema)}`;
      const privateRequest: GenerateOptions = { ...request, messages: [...request.messages, {
        role: 'user', content: [{ type: 'text', text }],
      }] };
      return Reflect.apply(raw, runtime, [privateRequest]) as AsyncIterable<StreamChunk>;
    },
  });
}
```

In `src/cfc/engine.ts` (before `export class VACfCEngineV3TS` and updating lines 152-193):

```ts
export const DEFAULT_CFC_THRESHOLD = 0.45;
export const MIN_CFC_THRESHOLD = 0.05;
export const MAX_CFC_THRESHOLD = 0.95;
export interface CfcThresholds { followup?: number; recall?: number }
export const validCfcThreshold = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value >= MIN_CFC_THRESHOLD && value <= MAX_CFC_THRESHOLD;
```

Update `VACfCEngineV3TS` fields & methods:

```ts
export class VACfCEngineV3TS {
  private readonly hiddenDim: number;
  private thrFollowup: number;
  private thrRecall: number;
  private readonly sleepWindow: [string, string];
  private readonly nearAlarmYieldMin: number;
  private w: Record<string, any>;
  private readonly factoryBiases: readonly [number, number, number, number];
  ...
  constructor(weightsJson: VACfCWeightsV3, sleepWindowOverride?: [string, string], thresholds?: CfcThresholds) {
    if (weightsJson.input_dim !== inputDim) {
      throw new RangeError(`VA-CfC v3.2 expects input_dim=${inputDim}, got ${weightsJson.input_dim}`);
    }
    this.hiddenDim = weightsJson.hidden_dim;
    this.thrFollowup = weightsJson.thr_followup ?? DEFAULT_CFC_THRESHOLD;
    this.thrRecall = weightsJson.thr_recall ?? DEFAULT_CFC_THRESHOLD;
    if (thresholds) this.setThresholds(thresholds);
    this.sleepWindow = sleepWindowOverride ?? weightsJson.sleep_window_local ?? ["00:00", "07:00"];
    this.nearAlarmYieldMin = weightsJson.near_alarm_yield_min ?? 20.0;
    this.w = weightsJson.weights;
    const a = this.w['affect_head.3.bias'], u = this.w['urge_head.3.bias'];
    this.factoryBiases = [a[0], a[1], u[0], u[1]];
  }

  thresholds(): { followup: number; recall: number } {
    return { followup: this.thrFollowup, recall: this.thrRecall };
  }

  setThresholds(next: CfcThresholds): void {
    if (next.followup !== undefined) {
      if (!validCfcThreshold(next.followup)) throw new RangeError(`Invalid CfC followup threshold: ${next.followup}`);
      this.thrFollowup = next.followup;
    }
    if (next.recall !== undefined) {
      if (!validCfcThreshold(next.recall)) throw new RangeError(`Invalid CfC recall threshold: ${next.recall}`);
      this.thrRecall = next.recall;
    }
  }
```

In `src/cfc/sdk.ts`:

```ts
import type { CfcThresholds, SemanticVAHeadWeights, VACfCWeightsV3 } from './engine.ts';
...
export function createCfcSdk(sleepWindow?: [string, string], thresholds?: CfcThresholds) {
  const { engine, head, weightsId } = factoryWeights ??= loadFactoryWeights();
  return {
    engine: new VACfCEngineV3TS(engine, sleepWindow && [...sleepWindow], thresholds),
    head: new PureTSSemanticVAHead(head),
    weightsId,
    dimension: head.mrl_dim,
  };
}
```

In `src/cfc/world.ts`:
- Add `thresholds?: CfcThresholds;` to `Options` (`import { validCfcThreshold, type AffectEventV3, type CfcThresholds } from './engine.ts';`)
- Pass `options.thresholds` to `createCfcSdk(undefined, currentThresholds)` and track `let currentThresholds: CfcThresholds = { ...(options.thresholds?.followup !== undefined ? { followup: options.thresholds.followup } : {}), ...(options.thresholds?.recall !== undefined ? { recall: options.thresholds.recall } : {}) };`
- Expose `setThresholds(next: CfcThresholds)` on the returned object:

```ts
    setThresholds(next: CfcThresholds) {
      if (next.followup !== undefined && !validCfcThreshold(next.followup)) throw new RangeError('追问阈值必须在 0.05 到 0.95 之间');
      if (next.recall !== undefined && !validCfcThreshold(next.recall)) throw new RangeError('回忆阈值必须在 0.05 到 0.95 之间');
      currentThresholds = { ...currentThresholds, ...(next.followup !== undefined ? { followup: next.followup } : {}), ...(next.recall !== undefined ? { recall: next.recall } : {}) };
      run?.engine.setThresholds(next);
    },
```

(Make sure `startRun()` returns `engine` in its return object `{ engine, clock, ... }` so `run.engine.setThresholds(next)` works cleanly!)

In `docs/cfc-v2.md` line 23: update the sentence `此实现仅对 @deepseek-ai/dsh-llm@0.2.1-rc.2 已验证的适配器边界生效，其他版本或未审核路由不启用` to `此实现仅在宿主 LlmRuntime 具备 adapterStream 私有流边界且路由已审核时生效；配置旧阳台 bridge 时不接管`.

- [ ] **Step 4: Run test to verify it passes**

Run: `node --experimental-strip-types --test tests/cfcThresholdsAndToggle.test.ts`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cfc/privateOutput.ts src/cfc/engine.ts src/cfc/sdk.ts src/cfc/world.ts docs/cfc-v2.md tests/cfcThresholdsAndToggle.test.ts
git commit -m "feat(cfc): support configurable thresholds and capability-based private host"
```

---

### Task 2: `worldSwitch` CfC Persistence & Legacy `config.cfc` Fallback

**Files:**
- Modify: `src/worldSwitch.ts:1-85,180-255`
- Test: `tests/cfcThresholdsAndToggle.test.ts`

**Interfaces:**
- Consumes: `DEFAULT_CFC_THRESHOLD`, `MIN_CFC_THRESHOLD`, `MAX_CFC_THRESHOLD`, `validCfcThreshold` from `src/cfc/engine.ts`; `WorldConfig['cfc']` from `src/types.ts`
- Produces:
  - `src/worldSwitch.ts`: `DEFAULT_CFC_THRESHOLD`, `MIN_CFC_THRESHOLD`, `MAX_CFC_THRESHOLD`, `validCfcThreshold`, `CfcSwitchSettings { enabled: boolean; audited: boolean; followupThreshold: number; recallThreshold: number; configuredOverride: boolean }`, `power.cfcSettings(): CfcSwitchSettings`, `power.setCfcSettings(patch: { enabled?: boolean; audited?: boolean; followupThreshold?: number | null; recallThreshold?: number | null }): CfcSwitchSettings`

- [ ] **Step 1: Write the failing test**

Append to `tests/cfcThresholdsAndToggle.test.ts`:

```ts
test('worldSwitch persists VA-CfC switch, audited flag, and thresholds while honoring legacy config.cfc as initial default', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'dsh-cfc-switch-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const { createWorldSwitch } = await import('../src/worldSwitch.ts');

  const fresh = createWorldSwitch(dir);
  assert.deepEqual(fresh.cfcSettings(), {
    enabled: false, audited: false, followupThreshold: 0.45, recallThreshold: 0.45, configuredOverride: false,
  });

  fresh.setCfcSettings({ audited: true, enabled: true, followupThreshold: 0.62, recallThreshold: 0.38 });
  assert.deepEqual(createWorldSwitch(dir).cfcSettings(), {
    enabled: true, audited: true, followupThreshold: 0.62, recallThreshold: 0.38, configuredOverride: true,
  });

  fresh.setCfcSettings({ followupThreshold: null, recallThreshold: null, enabled: false });
  const reset = createWorldSwitch(dir).cfcSettings();
  assert.equal(reset.followupThreshold, 0.45);
  assert.equal(reset.recallThreshold, 0.45);
  assert.equal(reset.enabled, false);
  assert.equal(reset.audited, true);

  // Hand-edited out-of-range values fall back safely to 0.45 without throwing.
  const { writeFileSync } = await import('node:fs');
  writeFileSync(join(dir, 'world.json'), JSON.stringify({
    running: false, cfc: { enabled: true, audited: true, followupThreshold: 2.5, recallThreshold: 0.001 },
  }));
  assert.deepEqual(createWorldSwitch(dir).cfcSettings(), {
    enabled: true, audited: true, followupThreshold: 0.45, recallThreshold: 0.45, configuredOverride: true,
  });

  // Legacy config.cfc acts as initial default when world.json has no cfc block yet.
  const legacyDir = mkdtempSync(join(tmpdir(), 'dsh-cfc-legacy-'));
  t.after(() => rmSync(legacyDir, { recursive: true, force: true }));
  const legacy = createWorldSwitch(legacyDir, 'workspace', '09:00', {
    cfc: { enabled: true, observeOnly: false, moodPrompt: true, innerVoice: true, privateRoute: { provider: 'p', model: 'm', audited: true, finalOnly: true } },
  });
  assert.deepEqual(legacy.cfcSettings(), {
    enabled: true, audited: true, followupThreshold: 0.45, recallThreshold: 0.45, configuredOverride: false,
  });
  legacy.setCfcSettings({ enabled: false });
  assert.equal(createWorldSwitch(legacyDir, 'workspace', '09:00', { cfc: { enabled: true } }).cfcSettings().enabled, false);
});
```

(Make sure the test callback is `async t =>` since `await import(...)` is used, or import `createWorldSwitch` and `writeFileSync` at the top of `tests/cfcThresholdsAndToggle.test.ts`!)

- [ ] **Step 2: Run test to verify it fails**

Run: `node --experimental-strip-types --test tests/cfcThresholdsAndToggle.test.ts`
Expected: FAIL (`cfcSettings` is not a function on `createWorldSwitch`).

- [ ] **Step 3: Write minimal implementation in `src/worldSwitch.ts`**

Import `DEFAULT_CFC_THRESHOLD`, `MAX_CFC_THRESHOLD`, `MIN_CFC_THRESHOLD`, `validCfcThreshold` from `./cfc/engine.ts` and `type WorldConfig` from `./types.ts`.
Add `cfc?: { enabled?: boolean; audited?: boolean; followupThreshold?: number; recallThreshold?: number };` to `WorldSettings` and `cfc?: WorldConfig['cfc'];` to `WorldSwitchConfig`.
Sanitize stored `cfc` on read:

```ts
function parseStoredCfc(raw: unknown): WorldSettings['cfc'] | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const candidate = raw as Record<string, unknown>;
  const result: NonNullable<WorldSettings['cfc']> = {};
  if (typeof candidate.enabled === 'boolean') result.enabled = candidate.enabled;
  if (typeof candidate.audited === 'boolean') result.audited = candidate.audited;
  if (validCfcThreshold(candidate.followupThreshold)) result.followupThreshold = candidate.followupThreshold;
  if (validCfcThreshold(candidate.recallThreshold)) result.recallThreshold = candidate.recallThreshold;
  return Object.keys(result).length ? result : undefined;
}
```

Include `...(parseStoredCfc(stored?.cfc) ? { cfc: parseStoredCfc(stored?.cfc) } : {})` inside `let settings: WorldSettings = { ... }`.
Expose `cfcSettings()` and `setCfcSettings()`:

```ts
export interface CfcSwitchSettings {
  enabled: boolean;
  audited: boolean;
  followupThreshold: number;
  recallThreshold: number;
  /** True once the console explicitly persisted enabled/audited/thresholds in world.json. */
  configuredOverride: boolean;
}
```

Inside `createWorldSwitch` return object:

```ts
    cfcSettings(): CfcSwitchSettings {
      const storedCfc = settings.cfc;
      const configuredOverride = storedCfc?.enabled !== undefined;
      return {
        enabled: storedCfc?.enabled ?? (configured.cfc?.enabled === true),
        audited: storedCfc?.audited ?? (configured.cfc?.privateRoute?.audited === true),
        followupThreshold: storedCfc?.followupThreshold ?? DEFAULT_CFC_THRESHOLD,
        recallThreshold: storedCfc?.recallThreshold ?? DEFAULT_CFC_THRESHOLD,
        configuredOverride,
      };
    },
    setCfcSettings(patch: { enabled?: boolean; audited?: boolean; followupThreshold?: number | null; recallThreshold?: number | null }): CfcSwitchSettings {
      const { cfc: oldCfc, ...rest } = settings;
      const next: NonNullable<WorldSettings['cfc']> = { ...oldCfc };
      if (patch.enabled !== undefined) next.enabled = patch.enabled;
      if (patch.audited !== undefined) next.audited = patch.audited;
      if (patch.followupThreshold !== undefined) {
        if (patch.followupThreshold === null || patch.followupThreshold === DEFAULT_CFC_THRESHOLD) delete next.followupThreshold;
        else {
          if (!validCfcThreshold(patch.followupThreshold)) throw new RangeError(`追问阈值必须在 ${MIN_CFC_THRESHOLD} 到 ${MAX_CFC_THRESHOLD} 之间`);
          next.followupThreshold = patch.followupThreshold;
        }
      }
      if (patch.recallThreshold !== undefined) {
        if (patch.recallThreshold === null || patch.recallThreshold === DEFAULT_CFC_THRESHOLD) delete next.recallThreshold;
        else {
          if (!validCfcThreshold(patch.recallThreshold)) throw new RangeError(`回忆阈值必须在 ${MIN_CFC_THRESHOLD} 到 ${MAX_CFC_THRESHOLD} 之间`);
          next.recallThreshold = patch.recallThreshold;
        }
      }
      save(Object.keys(next).length ? { ...rest, cfc: next } : rest);
      return this.cfcSettings();
    },
```

Re-export `DEFAULT_CFC_THRESHOLD`, `MIN_CFC_THRESHOLD`, `MAX_CFC_THRESHOLD`, `validCfcThreshold`.

- [ ] **Step 4: Run test to verify it passes**

Run: `node --experimental-strip-types --test tests/cfcThresholdsAndToggle.test.ts`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/worldSwitch.ts tests/cfcThresholdsAndToggle.test.ts
git commit -m "feat(cfc): persist console CfC switches and thresholds in worldSwitch"
```

---

### Task 3: Shared CfC Environment Probe & `Qwen3-Embedding-0.6B` Downloader

**Files:**
- Create: `src/senses/cfc/env.ts`
- Create: `src/senses/cfc/modelDownload.ts`
- Create: `tests/cfcSensesEnv.test.ts`

**Interfaces:**
- Consumes: `fileURLToPath` + `../../assets/cfc/qwen-embedding.py`
- Produces:
  - `src/senses/cfc/env.ts`:
    - `sharedCfcDir(dshHome: string): string` (`join(dshHome, 'worlds', '.senses', 'cfc')`)
    - `sharedCfcPaths(sharedDir: string): { sharedDir: string; binDir: string; pythonDir: string; venvDir: string; venvPython: string; uvBin: string; modelDir: string; modelTmpDir: string }`
    - `detectSystemPython(run?: ExecProbe): Promise<string | undefined>`
    - `probeCfcEnvironment(options: { sharedDir: string; configured?: { modelPath?: string; pythonPath?: string }; runProbe?: ExecProbe; signal?: AbortSignal }): Promise<{ ready: true; modelPath: string; pythonPath: string; source: 'shared' | 'configured' } | { ready: false; reason?: string }>`
    - `verifyModelDirectory(dir: string): Promise<{ ok: true } | { ok: false; reason: string }>`
    - `smokeProbePython(pythonPath: string, modelPath: string, signal?: AbortSignal, runProbe?: ExecProbe): Promise<void>`
  - `src/senses/cfc/modelDownload.ts`:
    - `QWEN_EMBEDDING_REPO = 'Qwen/Qwen3-Embedding-0.6B'`
    - `QWEN_EMBEDDING_REVISION = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'`
    - `QWEN_MODEL_SAFETENSORS_SHA256 = '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd'`
    - `QWEN_EMBEDDING_MANIFEST`: exact verified array of `{ path: string; size: number; sha256?: string }` (including `model.safetensors`, `tokenizer.json`, `config.json`, `config_sentence_transformers.json`, `generation_config.json`, `merges.txt`, `modules.json`, `tokenizer_config.json`, `vocab.json`, `1_Pooling/config.json`)
    - `downloadQwenEmbeddingModel(options: { modelDir: string; tmpDir: string; hosts?: readonly string[]; fetch?: typeof fetch; signal: AbortSignal; onProgress?(progress: { downloadedBytes: number; totalBytes: number; file: string }): void }): Promise<void>`

- [ ] **Step 1: Write the failing test**

Create `tests/cfcSensesEnv.test.ts` (part 1 covering `env.ts` and `modelDownload.ts`):

```ts
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { detectSystemPython, probeCfcEnvironment, sharedCfcDir, sharedCfcPaths, verifyModelDirectory } from '../src/senses/cfc/env.ts';
import { downloadQwenEmbeddingModel, type ModelManifestEntry } from '../src/senses/cfc/modelDownload.ts';

const sha256 = (data: string | Uint8Array) => createHash('sha256').update(data).digest('hex');

test('probeCfcEnvironment reuses valid legacy configured paths before downloading into shared dir', async t => {
  const root = mkdtempSync(join(tmpdir(), 'dsh-cfc-env-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const legacyModel = join(root, 'legacy-model');
  mkdirSync(legacyModel, { recursive: true });
  const safetensors = Buffer.from('fake-safetensors');
  writeFileSync(join(legacyModel, 'config.json'), '{}');
  writeFileSync(join(legacyModel, 'tokenizer.json'), '{}');
  writeFileSync(join(legacyModel, 'tokenizer_config.json'), '{}');
  writeFileSync(join(legacyModel, 'model.safetensors'), safetensors);

  const probeCalls: string[][] = [];
  const res = await probeCfcEnvironment({
    sharedDir: sharedCfcDir(root),
    configured: { modelPath: legacyModel, pythonPath: '/legacy/python' },
    expectedModelSha256: sha256(safetensors),
    runProbe: async (cmd, args) => { probeCalls.push([cmd, ...args]); return JSON.stringify({ ok: true }); },
  });
  assert.deepEqual(res, { ready: true, modelPath: legacyModel, pythonPath: '/legacy/python', source: 'configured' });
  assert.equal(probeCalls[0]?.[0], '/legacy/python');
});

test('detectSystemPython selects first usable Python 3.10-3.13 interpreter', async () => {
  const seen: string[] = [];
  const python = await detectSystemPython(async (cmd, args) => {
    seen.push(`${cmd}:${args.join(' ')}`);
    if (cmd === 'py') throw new Error('missing');
    if (cmd === 'python') return JSON.stringify({ major: 3, minor: 9, venv: true, exe: '/old/py' });
    if (cmd === 'python3') return JSON.stringify({ major: 3, minor: 11, venv: true, exe: '/usr/bin/python3.11' });
    throw new Error('unexpected');
  }, ['py', 'python', 'python3']);
  assert.equal(python, '/usr/bin/python3.11');
  assert.equal(seen.length, 3);
});

test('downloadQwenEmbeddingModel falls back to mirror, verifies SHA-256, rejects corrupt downloads, and promotes atomically', async t => {
  const root = mkdtempSync(join(tmpdir(), 'dsh-cfc-dl-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const modelDir = join(root, 'model');
  const tmpDir = join(root, 'model.tmp');
  const cfg = Buffer.from('{"model_type":"qwen3"}');
  const tok = Buffer.from('{"tok":1}');
  const tcfg = Buffer.from('{}');
  const weights = Buffer.from('valid-model-weights-bytes');
  const manifest: ModelManifestEntry[] = [
    { path: 'config.json', size: cfg.byteLength, sha256: sha256(cfg) },
    { path: 'tokenizer.json', size: tok.byteLength, sha256: sha256(tok) },
    { path: 'tokenizer_config.json', size: tcfg.byteLength, sha256: sha256(tcfg) },
    { path: 'model.safetensors', size: weights.byteLength, sha256: sha256(weights) },
  ];
  const files: Record<string, Buffer> = {
    'config.json': cfg, 'tokenizer.json': tok, 'tokenizer_config.json': tcfg, 'model.safetensors': weights,
  };
  const progress: number[] = [];
  await downloadQwenEmbeddingModel({
    modelDir, tmpDir, manifest, hosts: ['https://primary.test', 'https://mirror.test'],
    signal: new AbortController().signal,
    onProgress: p => progress.push(p.downloadedBytes),
    fetch: (async (url: string) => {
      if (String(url).startsWith('https://primary.test')) throw new Error('network timeout');
      const name = String(url).split('/resolve/')[1]!.split('/').slice(1).join('/');
      return new Response(files[name], { status: 200, headers: { 'content-length': String(files[name]!.byteLength) } });
    }) as typeof fetch,
  });
  assert.equal(existsSync(tmpDir), false);
  assert.equal(readFileSync(join(modelDir, 'model.safetensors')).equals(weights), true);
  assert.equal(progress.at(-1), cfg.byteLength + tok.byteLength + tcfg.byteLength + weights.byteLength);
  assert.deepEqual(await verifyModelDirectory(modelDir, sha256(weights)), { ok: true });

  // Corrupt SHA-256 on retry must fail and never promote into modelDir2.
  const modelDir2 = join(root, 'model2'), tmpDir2 = join(root, 'model2.tmp');
  await assert.rejects(() => downloadQwenEmbeddingModel({
    modelDir: modelDir2, tmpDir: tmpDir2, manifest, hosts: ['https://mirror.test'],
    signal: new AbortController().signal,
    fetch: (async (url: string) => {
      const name = String(url).split('/resolve/')[1]!.split('/').slice(1).join('/');
      const payload = name === 'model.safetensors' ? Buffer.from('corrupt-bytes-wrong-len!!') : files[name]!;
      return new Response(payload, { status: 200 });
    }) as typeof fetch,
  }), /校验|大小|SHA-256/i);
  assert.equal(existsSync(modelDir2), false);

  // Path traversal in manifest must be rejected before writing anything.
  await assert.rejects(() => downloadQwenEmbeddingModel({
    modelDir: join(root, 'model3'), tmpDir: join(root, 'model3.tmp'),
    manifest: [{ path: '../escape.txt', size: 1 }],
    hosts: ['https://mirror.test'], signal: new AbortController().signal,
    fetch: (async () => new Response('x', { status: 200 })) as typeof fetch,
  }), /路径/);
  assert.ok(sharedCfcPaths(sharedCfcDir(root)).venvPython);
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `node --experimental-strip-types --test tests/cfcSensesEnv.test.ts`
Expected: FAIL (`Cannot find module '../src/senses/cfc/env.ts'`).

- [ ] **Step 3: Implement `src/senses/cfc/env.ts` and `src/senses/cfc/modelDownload.ts`**

`src/senses/cfc/modelDownload.ts`:

```ts
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, rename, rm, stat } from 'node:fs/promises';
import { dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { insideDir } from '../../worldScope.ts';

export const QWEN_EMBEDDING_REPO = 'Qwen/Qwen3-Embedding-0.6B';
export const QWEN_EMBEDDING_REVISION = '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3';
export const QWEN_MODEL_SAFETENSORS_SHA256 = '0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd';
export const DEFAULT_HF_HOSTS = ['https://huggingface.co', 'https://hf-mirror.com'] as const;

export interface ModelManifestEntry {
  path: string;
  size: number;
  sha256?: string;
}

/** Immutable commit manifest for Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3. */
export const QWEN_EMBEDDING_MANIFEST: readonly ModelManifestEntry[] = [
  { path: '1_Pooling/config.json', size: 313 },
  { path: 'config.json', size: 727 },
  { path: 'config_sentence_transformers.json', size: 215 },
  { path: 'generation_config.json', size: 117 },
  { path: 'merges.txt', size: 1_671_853 },
  { path: 'model.safetensors', size: 1_191_586_416, sha256: QWEN_MODEL_SAFETENSORS_SHA256 },
  { path: 'modules.json', size: 349 },
  { path: 'tokenizer.json', size: 11_423_705, sha256: 'def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a' },
  { path: 'tokenizer_config.json', size: 9_706 },
  { path: 'vocab.json', size: 2_776_833 },
];

export async function fileSha256(file: string, signal?: AbortSignal): Promise<string> {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file, { signal })) hash.update(chunk);
  return hash.digest('hex');
}

function safeModelTarget(root: string, rel: string): string {
  if (!rel || rel.includes('\0') || rel.includes('\\') || isAbsolute(rel) || rel.split('/').some(seg => !seg || seg === '.' || seg === '..')) {
    throw new Error(`模型文件路径非法：${rel}`);
  }
  const absRoot = resolve(root);
  const absTarget = resolve(absRoot, ...rel.split('/'));
  if (!insideDir(absRoot, absTarget) || relative(absRoot, absTarget).startsWith('..')) {
    throw new Error(`模型文件路径越界：${rel}`);
  }
  return absTarget;
}

async function alreadyValid(file: string, entry: ModelManifestEntry, signal: AbortSignal): Promise<boolean> {
  try {
    const info = await stat(file);
    if (!info.isFile() || info.size !== entry.size) return false;
    if (entry.sha256 && (await fileSha256(file, signal)) !== entry.sha256) return false;
    return true;
  } catch {
    return false;
  }
}

export async function downloadQwenEmbeddingModel(options: {
  modelDir: string;
  tmpDir: string;
  hosts?: readonly string[];
  manifest?: readonly ModelManifestEntry[];
  revision?: string;
  fetch?: typeof fetch;
  signal: AbortSignal;
  onProgress?(progress: { downloadedBytes: number; totalBytes: number; file: string }): void;
}): Promise<void> {
  const hosts = options.hosts ?? DEFAULT_HF_HOSTS;
  const manifest = options.manifest ?? QWEN_EMBEDDING_MANIFEST;
  const revision = options.revision ?? QWEN_EMBEDDING_REVISION;
  const fetcher = options.fetch ?? fetch;
  const totalBytes = manifest.reduce((sum, entry) => sum + entry.size, 0);

  for (const entry of manifest) safeModelTarget(options.tmpDir, entry.path);
  await mkdir(options.tmpDir, { recursive: true });

  let completedBytes = 0;
  for (const entry of manifest) {
    options.signal.throwIfAborted();
    const target = safeModelTarget(options.tmpDir, entry.path);
    if (await alreadyValid(target, entry, options.signal)) {
      completedBytes += entry.size;
      options.onProgress?.({ downloadedBytes: completedBytes, totalBytes, file: entry.path });
      continue;
    }
    await rm(target, { force: true });
    await mkdir(dirname(target), { recursive: true });

    let lastError: unknown;
    let downloaded = false;
    for (const host of hosts) {
      options.signal.throwIfAborted();
      const url = `${host.replace(/\/+$/, '')}/${QWEN_EMBEDDING_REPO}/resolve/${revision}/${entry.path}`;
      const part = target + '.part';
      try {
        const res = await fetcher(url, { signal: AbortSignal.any([options.signal, AbortSignal.timeout(60_000)]) });
        if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
        const hash = createHash('sha256');
        let bytes = 0;
        const out = createWriteStream(part);
        try {
          const reader = res.body.getReader();
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            options.signal.throwIfAborted();
            bytes += value.byteLength;
            hash.update(value);
            if (!out.write(value)) await new Promise<void>((resolveWrite, rejectWrite) => {
              out.once('drain', resolveWrite);
              out.once('error', rejectWrite);
            });
            options.onProgress?.({ downloadedBytes: completedBytes + bytes, totalBytes, file: entry.path });
          }
          await new Promise<void>((resolveEnd, rejectEnd) => {
            out.once('error', rejectEnd);
            out.end(() => resolveEnd());
          });
        } catch (error) {
          out.destroy();
          await rm(part, { force: true });
          throw error;
        }
        if (bytes !== entry.size) {
          await rm(part, { force: true });
          throw new Error(`${entry.path} 大小不匹配（预期 ${entry.size}，实际 ${bytes}）`);
        }
        if (entry.sha256 && hash.digest('hex') !== entry.sha256) {
          await rm(part, { force: true });
          throw new Error(`${entry.path} SHA-256 校验失败`);
        }
        await rename(part, target);
        completedBytes += bytes;
        downloaded = true;
        break;
      } catch (error) {
        if (options.signal.aborted) throw options.signal.reason;
        lastError = error;
      }
    }
    if (!downloaded) throw new Error(`下载 ${entry.path} 失败：${lastError instanceof Error ? lastError.message : String(lastError)}`);
  }

  // Re-verify all required files before atomic promotion.
  for (const entry of manifest) {
    const target = safeModelTarget(options.tmpDir, entry.path);
    if (!await alreadyValid(target, entry, options.signal)) throw new Error(`模型校验失败：${entry.path}`);
  }
  const backup = `${options.modelDir}.old-${Date.now()}`;
  let movedOld = false;
  try {
    try { await rename(options.modelDir, backup); movedOld = true; }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error; }
    await mkdir(dirname(options.modelDir), { recursive: true });
    await rename(options.tmpDir, options.modelDir);
  } catch (error) {
    if (movedOld) await rename(backup, options.modelDir).catch(() => {});
    throw error;
  }
  if (movedOld) await rm(backup, { recursive: true, force: true }).catch(() => {});
}
```

`src/senses/cfc/env.ts`:

```ts
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { stat } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { fileSha256, QWEN_MODEL_SAFETENSORS_SHA256 } from './modelDownload.ts';

export type ExecProbe = (command: string, args: readonly string[], options?: { signal?: AbortSignal; timeoutMs?: number; env?: NodeJS.ProcessEnv }) => Promise<string>;

const REQUIRED_MODEL_FILES = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors'] as const;

export function sharedCfcDir(dshHome: string): string {
  return join(dshHome, 'worlds', '.senses', 'cfc');
}

export function sharedCfcPaths(sharedDir: string) {
  const win = process.platform === 'win32';
  const venvDir = join(sharedDir, 'venv');
  return {
    sharedDir,
    binDir: join(sharedDir, 'bin'),
    pythonDir: join(sharedDir, 'python'),
    venvDir,
    venvPython: win ? join(venvDir, 'Scripts', 'python.exe') : join(venvDir, 'bin', 'python'),
    uvBin: join(sharedDir, 'bin', win ? 'uv.exe' : 'uv'),
    modelDir: join(sharedDir, 'models', 'Qwen3-Embedding-0.6B'),
    modelTmpDir: join(sharedDir, 'models', 'Qwen3-Embedding-0.6B.tmp'),
  };
}

export function killProcessTree(child: ReturnType<typeof spawn>): void {
  if (!child.pid) return;
  try {
    if (process.platform === 'win32') {
      const killer = spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' });
      killer.once('error', () => child.kill('SIGKILL'));
    } else {
      process.kill(-child.pid, 'SIGKILL');
    }
  } catch {
    child.kill('SIGKILL');
  }
}

export const runCommand: ExecProbe = (command, args, options = {}) => {
  const signal = options.signal;
  signal?.throwIfAborted();
  return new Promise((resolveOut, rejectOut) => {
    const windows = process.platform === 'win32';
    const child = spawn(command, [...args], {
      windowsHide: true, detached: !windows, stdio: ['ignore', 'pipe', 'pipe'],
      env: options.env ?? process.env,
    });
    let out = '', err = '', done = false;
    const finish = (error?: Error) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      if (error) rejectOut(error);
      else resolveOut(out.trim());
    };
    const onAbort = () => { killProcessTree(child); finish(new Error('操作已取消')); };
    const timer = setTimeout(() => { killProcessTree(child); finish(new Error('命令执行超时')); }, options.timeoutMs ?? 60_000);
    child.stdout.on('data', chunk => { out = (out + chunk).slice(-32_000); });
    child.stderr.on('data', chunk => { err = (err + chunk).slice(-16_000); });
    child.once('error', error => finish(error));
    child.once('close', code => finish(code === 0 ? undefined : new Error((err || out || `退出码 ${code}`).trim().slice(-1500))));
    signal?.addEventListener('abort', onAbort, { once: true });
  });
};

export async function detectSystemPython(
  exec: ExecProbe = runCommand,
  candidates: readonly string[] = process.platform === 'win32' ? ['py', 'python', 'python3'] : ['python3', 'python'],
  signal?: AbortSignal,
): Promise<string | undefined> {
  const probeCode = 'import importlib.util, json, sys; print(json.dumps({"major": sys.version_info[0], "minor": sys.version_info[1], "venv": importlib.util.find_spec("venv") is not None, "exe": sys.executable}))';
  for (const cmd of candidates) {
    const args = cmd === 'py' ? ['-3', '-c', probeCode] : ['-c', probeCode];
    try {
      const raw = await exec(cmd, args, { signal, timeoutMs: 10_000 });
      const info = JSON.parse(raw) as { major?: number; minor?: number; venv?: boolean; exe?: string };
      if (info.major === 3 && typeof info.minor === 'number' && info.minor >= 10 && info.minor <= 13 && info.venv && typeof info.exe === 'string' && info.exe) {
        return info.exe;
      }
    } catch {
      // Try next Python candidate.
    }
  }
  return undefined;
}

export async function verifyModelDirectory(dir: string, expectedSha256 = QWEN_MODEL_SAFETENSORS_SHA256, signal?: AbortSignal): Promise<{ ok: true } | { ok: false; reason: string }> {
  try {
    const rootInfo = await stat(dir);
    if (!rootInfo.isDirectory()) return { ok: false, reason: '模型目录不存在' };
    for (const file of REQUIRED_MODEL_FILES) {
      const info = await stat(join(dir, file));
      if (!info.isFile() || info.size <= 0) return { ok: false, reason: `缺少模型文件 ${file}` };
    }
    const actual = await fileSha256(join(dir, 'model.safetensors'), signal);
    if (actual !== expectedSha256) return { ok: false, reason: 'model.safetensors SHA-256 校验不匹配' };
    return { ok: true };
  } catch (error) {
    return { ok: false, reason: error instanceof Error ? error.message : String(error) };
  }
}

export async function smokeProbePython(
  pythonPath: string, modelPath: string, signal?: AbortSignal, exec: ExecProbe = runCommand,
): Promise<void> {
  const script = fileURLToPath(new URL('../../../assets/cfc/qwen-embedding.py', import.meta.url));
  const code = [
    'import importlib.util, json, sys',
    'spec = importlib.util.spec_from_file_location("qwen_probe", sys.argv[1])',
    'mod = importlib.util.module_from_spec(spec)',
    'spec.loader.exec_module(mod)',
    'enc = mod.load_encoder(sys.argv[2])',
    'vec = enc("Instruct: Check\\nQuery: Prev: a\\nCurr: ", "b", "")',
    'assert isinstance(vec, list) and len(vec) == 128',
    'print(json.dumps({"ok": True}))',
  ].join('; ');
  const out = await exec(pythonPath, ['-B', '-X', 'utf8', '-c', code, script, resolve(modelPath)], {
    signal, timeoutMs: 120_000,
    env: { ...process.env, HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1', TOKENIZERS_PARALLELISM: 'false' },
  });
  const parsed = JSON.parse(out) as { ok?: boolean };
  if (parsed.ok !== true) throw new Error('离线向量探针未通过');
}

export async function probeCfcEnvironment(options: {
  sharedDir: string;
  configured?: { modelPath?: string; pythonPath?: string };
  expectedModelSha256?: string;
  runProbe?: ExecProbe;
  signal?: AbortSignal;
}): Promise<{ ready: true; modelPath: string; pythonPath: string; source: 'shared' | 'configured' } | { ready: false; reason?: string }> {
  const paths = sharedCfcPaths(options.sharedDir);
  const candidates: Array<{ modelPath: string; pythonPath: string; source: 'shared' | 'configured' }> = [];
  if (options.configured?.modelPath?.trim()) {
    candidates.push({
      modelPath: resolve(options.configured.modelPath.trim()),
      pythonPath: options.configured.pythonPath?.trim() || (process.platform === 'win32' ? 'python' : 'python3'),
      source: 'configured',
    });
  }
  if (existsSync(paths.modelDir) && existsSync(paths.venvPython)) {
    candidates.push({ modelPath: paths.modelDir, pythonPath: paths.venvPython, source: 'shared' });
  }
  let lastReason: string | undefined;
  for (const candidate of candidates) {
    const verified = await verifyModelDirectory(candidate.modelPath, options.expectedModelSha256, options.signal);
    if (!verified.ok) { lastReason = verified.reason; continue; }
    try {
      await smokeProbePython(candidate.pythonPath, candidate.modelPath, options.signal, options.runProbe);
      return { ready: true, ...candidate };
    } catch (error) {
      lastReason = error instanceof Error ? error.message : String(error);
    }
  }
  return lastReason ? { ready: false, reason: lastReason } : { ready: false };
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `node --experimental-strip-types --test tests/cfcSensesEnv.test.ts`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/senses/cfc/env.ts src/senses/cfc/modelDownload.ts tests/cfcSensesEnv.test.ts
git commit -m "feat(cfc): add shared environment probing and mirrored model downloader"
```

---

### Task 4: Global Singleton `uv`/Python Installer & `src/senses/index.ts`

**Files:**
- Create: `src/senses/cfc/installer.ts`
- Modify: `src/senses/index.ts`
- Test: `tests/cfcSensesEnv.test.ts`

**Interfaces:**
- Consumes: `sharedCfcPaths`, `detectSystemPython`, `probeCfcEnvironment`, `smokeProbePython`, `runCommand`, `killProcessTree` from `src/senses/cfc/env.ts`; `downloadQwenEmbeddingModel` from `src/senses/cfc/modelDownload.ts`
- Produces:
  - `CfcEnvSnapshot { status: 'missing' | 'checking' | 'installing' | 'ready' | 'failed'; stage?: string; downloadedBytes?: number; totalBytes?: number; error?: string; sharedDir: string; source?: 'shared' | 'configured'; modelPath?: string; pythonPath?: string }`
  - `CfcInstaller { snapshot(): CfcEnvSnapshot; recheck(): Promise<CfcEnvSnapshot>; install(): Promise<CfcEnvSnapshot>; cancel(): void; subscribe(listener: () => void): () => void; dispose(): void }`
  - `createCfcInstaller(options: { sharedDir: string; configured?: { modelPath?: string; pythonPath?: string }; registry?: Map<string, CfcInstaller>; ...testSeams }): CfcInstaller`

- [ ] **Step 1: Write the failing test**

Append to `tests/cfcSensesEnv.test.ts` (using `spawn` / `exec` / `downloadModel` test seams):

```ts
test('createCfcInstaller deduplicates concurrent installs across worlds, bootstraps uv when Python missing, and handles cancel cleanly', async t => {
  const root = mkdtempSync(join(tmpdir(), 'dsh-cfc-inst-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const { createCfcInstaller } = await import('../src/senses/cfc/installer.ts');
  const sharedDir = sharedCfcDir(root);
  const registry = new Map<string, ReturnType<typeof createCfcInstaller>>();

  const steps: string[] = [];
  let releaseDeps!: () => void;
  const gate = new Promise<void>(r => { releaseDeps = r; });

  const instA = createCfcInstaller({
    sharedDir, registry,
    probeSystemPython: async () => undefined,
    ensureUv: async () => { steps.push('uv'); return '/mock/uv'; },
    exec: async (cmd, args, opts) => {
      steps.push(`${cmd}:${args[0]}`);
      if (args[0] === 'pip') {
        opts?.signal?.throwIfAborted();
        await gate;
        opts?.signal?.throwIfAborted();
      }
      return JSON.stringify({ ok: true });
    },
    downloadModel: async ({ onProgress }) => {
      steps.push('model');
      onProgress?.({ downloadedBytes: 50, totalBytes: 100, file: 'model.safetensors' });
      onProgress?.({ downloadedBytes: 100, totalBytes: 100, file: 'model.safetensors' });
    },
    verifyReady: async () => ({ ready: true, modelPath: '/m', pythonPath: '/p', source: 'shared' }),
  });
  const instB = createCfcInstaller({ sharedDir, registry });
  assert.equal(instA, instB);

  const p1 = instA.install();
  const p2 = instB.install();
  assert.equal(instA.snapshot().status, 'installing');
  releaseDeps();
  const [r1, r2] = await Promise.all([p1, p2]);
  assert.equal(r1.status, 'ready');
  assert.equal(r2.status, 'ready');
  assert.equal(steps.filter(s => s === 'uv').length, 1);
  assert.equal(steps.filter(s => s === 'model').length, 1);

  // Cancellation aborts active install and clears ready state.
  let aborted = false;
  const instC = createCfcInstaller({
    sharedDir: join(root, 'c'), registry,
    probeSystemPython: async () => '/usr/bin/python3',
    exec: async (_cmd, args, opts) => {
      if (args.includes('pip')) {
        await new Promise((_res, rej) => opts?.signal?.addEventListener('abort', () => { aborted = true; rej(new Error('操作已取消')); }));
      }
      return '';
    },
    verifyReady: async () => ({ ready: false }),
  });
  const pending = instC.install();
  await new Promise(r => setTimeout(r, 20));
  instC.cancel();
  const cancelled = await pending;
  assert.equal(aborted, true);
  assert.equal(cancelled.status, 'failed');
  assert.match(cancelled.error ?? '', /取消/);
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `node --experimental-strip-types --test tests/cfcSensesEnv.test.ts`
Expected: FAIL (`Cannot find module '../src/senses/cfc/installer.ts'`).

- [ ] **Step 3: Implement `src/senses/cfc/installer.ts` and update `src/senses/index.ts`**

Create `src/senses/cfc/installer.ts`:

```ts
import { existsSync } from 'node:fs';
import { createWriteStream } from 'node:fs';
import { mkdir, rename, rm } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { detectSystemPython, probeCfcEnvironment, runCommand, sharedCfcPaths, type ExecProbe } from './env.ts';
import { downloadQwenEmbeddingModel } from './modelDownload.ts';

export interface CfcEnvSnapshot {
  status: 'missing' | 'checking' | 'installing' | 'ready' | 'failed';
  stage?: string;
  downloadedBytes?: number;
  totalBytes?: number;
  error?: string;
  sharedDir: string;
  source?: 'shared' | 'configured';
  modelPath?: string;
  pythonPath?: string;
}

export interface CfcInstaller {
  snapshot(): CfcEnvSnapshot;
  recheck(): Promise<CfcEnvSnapshot>;
  install(): Promise<CfcEnvSnapshot>;
  cancel(): void;
  subscribe(listener: () => void): () => void;
  dispose(): void;
}

const TORCH_INDEXES = [
  'https://download.pytorch.org/whl/cpu',
  'https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cpu',
  'https://mirrors.aliyun.com/pytorch-wheels/cpu',
] as const;
const PYPI_INDEXES = [
  'https://pypi.org/simple',
  'https://pypi.tuna.tsinghua.edu.cn/simple',
  'https://mirrors.aliyun.com/pypi/simple',
] as const;
const UV_JSON_URLS = [
  'https://pypi.org/pypi/uv/json',
  'https://pypi.tuna.tsinghua.edu.cn/pypi/uv/json',
  'https://mirrors.aliyun.com/pypi/web/json/uv',
] as const;

function uvPlatformTag(): string {
  if (process.platform === 'win32') return process.arch === 'arm64' ? 'win_arm64' : 'win_amd64';
  if (process.platform === 'darwin') return process.arch === 'arm64' ? 'macosx_11_0_arm64' : 'macosx_10_12_x86_64';
  return process.arch === 'arm64' ? 'manylinux_2_17_aarch64' : 'manylinux_2_17_x86_64';
}

async function defaultEnsureUv(paths: ReturnType<typeof sharedCfcPaths>, signal: AbortSignal, exec: ExecProbe, fetcher: typeof fetch = fetch): Promise<string> {
  if (existsSync(paths.uvBin)) return paths.uvBin;
  await mkdir(paths.binDir, { recursive: true });
  const tag = uvPlatformTag();
  let lastError: unknown;
  for (const metaUrl of UV_JSON_URLS) {
    signal.throwIfAborted();
    try {
      const metaRes = await fetcher(metaUrl, { signal: AbortSignal.any([signal, AbortSignal.timeout(15_000)]) });
      if (!metaRes.ok) throw new Error(`HTTP ${metaRes.status}`);
      const meta = await metaRes.json() as { urls?: Array<{ packagetype?: string; filename?: string; url?: string }> };
      const wheel = meta.urls?.find(u => u.packagetype === 'bdist_wheel' && u.filename?.includes(tag) && u.url);
      if (!wheel?.url) throw new Error(`未找到匹配架构 ${tag} 的 uv 包`);
      const wheelFile = join(paths.binDir, 'uv.whl');
      const binRes = await fetcher(wheel.url, { signal: AbortSignal.any([signal, AbortSignal.timeout(120_000)]) });
      if (!binRes.ok || !binRes.body) throw new Error(`HTTP ${binRes.status}`);
      const out = createWriteStream(wheelFile);
      const reader = binRes.body.getReader();
      try {
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          signal.throwIfAborted();
          if (!out.write(value)) await new Promise<void>((r, j) => { out.once('drain', r); out.once('error', j); });
        }
        await new Promise<void>((r, j) => { out.once('error', j); out.end(() => r()); });
      } finally { out.destroy(); }
      const extractDir = join(paths.binDir, 'uv-extract');
      await rm(extractDir, { recursive: true, force: true });
      await mkdir(extractDir, { recursive: true });
      if (process.platform === 'win32') {
        const { quotePowerShell } = await import('../../powershell.ts');
        await exec('powershell', ['-NoProfile', '-Command', `Expand-Archive -LiteralPath ${quotePowerShell(wheelFile)} -DestinationPath ${quotePowerShell(extractDir)} -Force`], { signal, timeoutMs: 30_000 });
      } else {
        await exec('unzip', ['-o', wheelFile, '-d', extractDir], { signal, timeoutMs: 30_000 });
      }
      const exeName = process.platform === 'win32' ? 'uv.exe' : 'uv';
      const { readdirSync } = await import('node:fs');
      const findBin = (dir: string): string | undefined => {
        for (const entry of readdirSync(dir, { withFileTypes: true })) {
          const full = join(dir, entry.name);
          if (entry.isDirectory()) { const nested = findBin(full); if (nested) return nested; }
          else if (entry.name === exeName) return full;
        }
      };
      const found = findBin(extractDir);
      if (!found) throw new Error('解压 uv 失败，未找到可执行文件');
      await rename(found, paths.uvBin);
      await rm(wheelFile, { force: true });
      await rm(extractDir, { recursive: true, force: true });
      return paths.uvBin;
    } catch (error) {
      if (signal.aborted) throw signal.reason;
      lastError = error;
    }
  }
  throw new Error(`准备 uv 失败：${lastError instanceof Error ? lastError.message : String(lastError)}`);
}

async function pipInstallWithMirrors(
  runInstall: (indexUrl: string) => Promise<void>,
  indexes: readonly string[],
  signal: AbortSignal,
): Promise<void> {
  let lastError: unknown;
  for (const indexUrl of indexes) {
    signal.throwIfAborted();
    try { await runInstall(indexUrl); return; }
    catch (error) { if (signal.aborted) throw signal.reason; lastError = error; }
  }
  throw lastError;
}

export function createCfcInstaller(options: {
  sharedDir: string;
  configured?: { modelPath?: string; pythonPath?: string };
  registry?: Map<string, CfcInstaller>;
  exec?: ExecProbe;
  probeSystemPython?: () => Promise<string | undefined>;
  ensureUv?: (paths: ReturnType<typeof sharedCfcPaths>, signal: AbortSignal) => Promise<string>;
  downloadModel?: (opts: { modelDir: string; tmpDir: string; signal: AbortSignal; onProgress(p: { downloadedBytes: number; totalBytes: number; file: string }): void }) => Promise<void>;
  verifyReady?: (signal?: AbortSignal) => Promise<Awaited<ReturnType<typeof probeCfcEnvironment>>>;
}): CfcInstaller {
  const key = resolve(options.sharedDir);
  const existing = options.registry?.get(key);
  if (existing) return existing;

  const paths = sharedCfcPaths(key);
  const exec = options.exec ?? runCommand;
  const listeners = new Set<() => void>();
  let state: CfcEnvSnapshot = { status: 'missing', sharedDir: key };
  let inflight: Promise<CfcEnvSnapshot> | undefined;
  let controller: AbortController | undefined;
  let disposed = false;

  const emit = () => { for (const listener of listeners) listener(); };
  const update = (next: CfcEnvSnapshot) => { state = next; emit(); return state; };
  const verify = (signal?: AbortSignal) => options.verifyReady
    ? options.verifyReady(signal)
    : probeCfcEnvironment({ sharedDir: key, configured: options.configured, runProbe: exec, signal });

  async function recheck(): Promise<CfcEnvSnapshot> {
    if (inflight) return inflight;
    update({ status: 'checking', stage: '正在检查环境', sharedDir: key });
    const run = (async () => {
      try {
        const res = await verify();
        return res.ready
          ? update({ status: 'ready', sharedDir: key, source: res.source, modelPath: res.modelPath, pythonPath: res.pythonPath })
          : update({ status: res.reason ? 'failed' : 'missing', ...(res.reason ? { error: res.reason } : {}), sharedDir: key });
      } catch (error) {
        return update({ status: 'failed', error: error instanceof Error ? error.message : String(error), sharedDir: key });
      } finally { inflight = undefined; }
    })();
    return inflight = run;
  }

  async function install(): Promise<CfcEnvSnapshot> {
    if (inflight) return inflight;
    if (disposed) return state;
    const abort = controller = new AbortController();
    const signal = abort.signal;
    const run = (async () => {
      try {
        update({ status: 'installing', stage: '正在检查已有环境', sharedDir: key });
        const initial = await verify(signal);
        if (initial.ready) return update({ status: 'ready', sharedDir: key, source: initial.source, modelPath: initial.modelPath, pythonPath: initial.pythonPath });

        update({ status: 'installing', stage: '正在探测 Python', sharedDir: key });
        const sysPy = await (options.probeSystemPython ? options.probeSystemPython() : detectSystemPython(exec, undefined, signal));
        let useUv = false;
        if (sysPy && !existsSync(paths.venvPython)) {
          await mkdir(paths.sharedDir, { recursive: true });
          await exec(sysPy, ['-m', 'venv', paths.venvDir], { signal, timeoutMs: 120_000 });
        } else if (!existsSync(paths.venvPython)) {
          useUv = true;
          update({ status: 'installing', stage: '正在准备独立 Python', sharedDir: key });
          const uv = await (options.ensureUv ? options.ensureUv(paths, signal) : defaultEnsureUv(paths, signal, exec));
          await mkdir(paths.pythonDir, { recursive: true });
          await exec(uv, ['python', 'install', '3.11'], { signal, timeoutMs: 300_000, env: { ...process.env, UV_PYTHON_INSTALL_DIR: paths.pythonDir } });
          await exec(uv, ['venv', paths.venvDir, '--python', '3.11'], { signal, timeoutMs: 120_000, env: { ...process.env, UV_PYTHON_INSTALL_DIR: paths.pythonDir } });
        }

        update({ status: 'installing', stage: '正在安装推理依赖（torch / transformers）', sharedDir: key });
        const pip = async (args: string[]) => {
          if (useUv || existsSync(paths.uvBin)) {
            const uv = options.ensureUv ? await options.ensureUv(paths, signal) : paths.uvBin;
            await exec(uv, ['pip', 'install', '--python', paths.venvPython, ...args], { signal, timeoutMs: 900_000 });
          } else {
            await exec(paths.venvPython, ['-m', 'pip', 'install', ...args], { signal, timeoutMs: 900_000 });
          }
        };
        await pipInstallWithMirrors(idx => pip(['torch==2.7.1', '--index-url', idx]), TORCH_INDEXES, signal);
        await pipInstallWithMirrors(idx => pip(['transformers==4.57.6', '--index-url', idx]), PYPI_INDEXES, signal);

        update({ status: 'installing', stage: '正在下载向量模型', downloadedBytes: 0, sharedDir: key });
        const downloader = options.downloadModel ?? (opts => downloadQwenEmbeddingModel(opts));
        await downloader({
          modelDir: paths.modelDir, tmpDir: paths.modelTmpDir, signal,
          onProgress: p => update({ status: 'installing', stage: `正在下载向量模型（${p.file}）`, downloadedBytes: p.downloadedBytes, totalBytes: p.totalBytes, sharedDir: key }),
        });

        update({ status: 'installing', stage: '正在离线自检', sharedDir: key });
        const finalCheck = await verify(signal);
        if (!finalCheck.ready) throw new Error(finalCheck.reason || '离线自检未通过');
        return update({ status: 'ready', sharedDir: key, source: finalCheck.source, modelPath: finalCheck.modelPath, pythonPath: finalCheck.pythonPath });
      } catch (error) {
        const message = signal.aborted ? '安装已取消' : error instanceof Error ? error.message : String(error);
        return update({ status: 'failed', error: message, sharedDir: key });
      } finally {
        if (controller === abort) controller = undefined;
        inflight = undefined;
      }
    })();
    return inflight = run;
  }

  const instance: CfcInstaller = {
    snapshot: () => state,
    recheck,
    install,
    cancel: () => { controller?.abort(new Error('安装已取消')); },
    subscribe(listener) { listeners.add(listener); return () => listeners.delete(listener); },
    dispose() { disposed = true; controller?.abort(new Error('插件已卸载')); options.registry?.delete(key); },
  };
  options.registry?.set(key, instance);
  return instance;
}
```

In `src/senses/index.ts`, append:

```ts
export { createCfcInstaller, type CfcEnvSnapshot, type CfcInstaller } from './cfc/installer.ts';
```

- [ ] **Step 4: Run test to verify it passes**

Run: `node --experimental-strip-types --test tests/cfcSensesEnv.test.ts`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/senses/cfc/installer.ts src/senses/index.ts tests/cfcSensesEnv.test.ts
git commit -m "feat(cfc): add shared singleton uv/Python/model installer under senses"
```

---

### Task 5: Dynamic World CfC Controller & `src/index.ts` / `src/runtime.ts` / `src/console/*` Wiring

**Files:**
- Create: `src/senses/cfc/controller.ts`
- Modify: `src/promptSection.ts:32-36`
- Modify: `src/runtime.ts:603-623,660-671`
- Modify: `src/console/snapshot.ts:27-74,96-119`
- Modify: `src/console/routes.ts:36-45,116-145,269-273`
- Modify: `src/index.ts:156-175,239-310,335-360,520-530,610-740`
- Test: `tests/cfcThresholdsAndToggle.test.ts`
- Modify: `tests/console.test.ts`

**Interfaces:**
- Consumes: `createWorldCfc`, `WorldCfc` (`src/cfc/world.ts`); `createLockedDshPrivateHost`, `CfcPrivateHost` (`src/cfc/privateOutput.ts`); `CfcInstaller` (`src/senses/cfc/installer.ts`); `createWorldSwitch` (`src/worldSwitch.ts`)
- Produces:
  - `src/senses/cfc/controller.ts`: `createWorldCfcController(deps)` exposing:
    - `cfc`: stable `WorldCfc` facade whose methods delegate to the currently active `WorldCfc` instance (and start/stop cleanly on `reconcile()`)
    - `host`: `CfcPrivateHost | undefined` + `hostActive(): boolean`
    - `reconcile(lifeRunning: boolean): void`
    - `toggle(input: { enabled: boolean; audited?: boolean }, lifeRunning: boolean): string | undefined`
    - `setThresholds(patch: { followup?: number | null; recall?: number | null }): void`
    - `features(): { proactive: boolean; dream: boolean }` (for `routes.ts` dynamic gating)
    - `snapshot(lifeRunning: boolean): SnapshotCfc`
    - `dispose(): void`

- [ ] **Step 1: Write the failing tests**

Append hot-toggle + dynamic route tests to `tests/cfcThresholdsAndToggle.test.ts`:

```ts
test('createWorldCfcController supports hot toggle on/off preserving state.json and dynamic home route matching', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'dsh-cfc-ctrl-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const { createWorldSwitch } = await import('../src/worldSwitch.ts');
  const { createWorldCfcController } = await import('../src/senses/cfc/controller.ts');
  const { existsSync, readFileSync } = await import('node:fs');
  const power = createWorldSwitch(dir);
  let envReady = false;
  const fakeInstaller = {
    snapshot: () => envReady
      ? { status: 'ready' as const, sharedDir: dir, source: 'shared' as const, modelPath: join(dir, 'missing-model'), pythonPath: 'python' }
      : { status: 'missing' as const, sharedDir: dir },
    recheck: async () => fakeInstaller.snapshot(),
    install: async () => fakeInstaller.snapshot(),
    cancel: () => {},
    subscribe: () => () => {},
    dispose: () => {},
  };
  const faults = new (await import('../src/faults.ts')).Faults();
  const fakeLlm = Object.create((await import('@deepseek-ai/dsh-llm')).LlmRuntime.prototype);
  const ctrl = createWorldCfcController({
    worldId: 'fish', worldDir: dir, timeZone: 'Asia/Shanghai', hasLifeStore: true, bridge: false,
    llm: fakeLlm, power, installer: fakeInstaller, faults,
    homeRoute: () => ({ provider: 'deepseek', model: 'deepseek-chat' }),
    alarm: () => ({}),
  });
  assert.match(ctrl.toggle({ enabled: true, audited: false }, true) ?? '', /隐私/);
  assert.match(ctrl.toggle({ enabled: true, audited: true }, true) ?? '', /环境/);
  envReady = true;
  assert.equal(ctrl.toggle({ enabled: true, audited: true }, true), undefined);
  assert.equal(ctrl.hostActive(), true);
  assert.equal(ctrl.host?.supports('deepseek', 'deepseek-chat'), true);
  assert.equal(ctrl.host?.supports('other', 'm'), false);
  const file = join(dir, 'cfc', 'state.json');
  assert.equal(existsSync(file), true);
  assert.equal(ctrl.toggle({ enabled: false }, true), undefined);
  assert.equal(ctrl.hostActive(), false);
  assert.ok(JSON.parse(readFileSync(file, 'utf8')).checkpoint.stoppedAt);
  assert.equal(ctrl.toggle({ enabled: true }, true), undefined);
  assert.equal(ctrl.hostActive(), true);
  ctrl.dispose();
});
```

And append endpoint tests to `tests/console.test.ts`:

```ts
test('CfC console endpoints validate write header, toggle preconditions, and threshold bounds', async () => {
  const prefix = '/dsh-world/worlds/fish';
  const calls: string[] = [];
  const actions: ConsoleActions = {
    ...fakeActions().actions,
    cfcActive: () => ({ proactive: false, dream: true }),
    cfcInstall: async action => { calls.push(`install:${action}`); return { status: 'installing' }; },
    cfcToggle: async patch => { calls.push(`toggle:${JSON.stringify(patch)}`); return patch.audited ? undefined : '请先确认隐私告知'; },
    cfcSetThresholds: async patch => { calls.push(`thr:${JSON.stringify(patch)}`); return undefined; },
  };
  const post = (path: string, body: Record<string, unknown>, write = true) =>
    handleConsole(prefix, sources, actions, { method: 'POST', url: `${prefix}/console/${path}`, write, body });
  assert.equal((await post('cfc/install', {}, false)).status, 403);
  assert.equal((await post('cfc/install', { action: 'install' })).status, 200);
  assert.equal((await post('cfc/toggle', { enabled: true })).status, 400);
  assert.equal((await post('cfc/toggle', { enabled: true, audited: true })).status, 200);
  assert.equal((await post('cfc/thresholds', { followup: 1.5 })).status, 400);
  assert.equal((await post('cfc/thresholds', { followup: 0.35, recall: 0.6 })).status, 200);
  assert.equal((await post('cfc/clue', { ref: 'c:r:v', expiresMinutes: 10 })).status, 404);
  assert.deepEqual(calls, ['install:install', 'toggle:{"enabled":true}', 'toggle:{"enabled":true,"audited":true}', 'thr:{"followup":0.35,"recall":0.6}']);
});
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `node --experimental-strip-types --test tests/cfcThresholdsAndToggle.test.ts tests/console.test.ts`
Expected: FAIL (`controller.ts` and new console routes do not exist yet).

- [ ] **Step 3: Implement `controller.ts` and update `promptSection.ts`, `runtime.ts`, `snapshot.ts`, `routes.ts`, and `index.ts`**

`src/senses/cfc/controller.ts`:

```ts
import { createLockedDshPrivateHost, type CfcPrivateHost } from '../../cfc/privateOutput.ts';
import { createWorldCfc, type WorldCfc } from '../../cfc/world.ts';
import type { Faults } from '../../faults.ts';
import type { WorldConfig } from '../../types.ts';
import type { createWorldSwitch } from '../../worldSwitch.ts';
import type { CfcInstaller } from './installer.ts';

type WorldSwitch = ReturnType<typeof createWorldSwitch>;
type CfcOptions = Parameters<typeof createWorldCfc>[0];

export function createWorldCfcController(deps: {
  worldId: string;
  worldDir: string;
  timeZone: string;
  hasLifeStore: boolean;
  bridge: boolean;
  legacyConfig?: WorldConfig['cfc'];
  llm: unknown;
  power: WorldSwitch;
  installer: CfcInstaller;
  faults: Faults;
  homeRoute(): { provider?: string; model?: string } | undefined;
  alarm: CfcOptions['alarm'];
  proactive?: CfcOptions['proactive'];
  dreamIdle?: CfcOptions['dreamIdle'];
  clue?: CfcOptions['clue'];
  proof?: CfcOptions['proof'];
}) {
  let active: WorldCfc | undefined;
  let lifeRunning = false;

  const isLegacyCustom = () => !deps.power.cfcSettings().configuredOverride && deps.legacyConfig !== undefined;
  const effectivePolicy = () => {
    const sw = deps.power.cfcSettings();
    const leg = isLegacyCustom() ? deps.legacyConfig : undefined;
    return {
      enabled: sw.enabled,
      audited: sw.audited,
      observeOnly: leg ? leg.observeOnly !== false : false,
      moodPrompt: leg ? leg.moodPrompt === true : true,
      innerVoice: leg ? leg.innerVoice === true : true,
      finalOnly: leg?.privateRoute ? leg.privateRoute.finalOnly === true : true,
      proactive: leg ? leg.proactive === true : true,
      dream: leg ? leg.dream?.enabled === true : true,
      privateRoute: leg?.privateRoute,
      followupThreshold: sw.followupThreshold,
      recallThreshold: sw.recallThreshold,
    };
  };

  const baseHost = !deps.bridge
    ? createLockedDshPrivateHost(deps.llm, (provider, model) => {
        if (!hostActive()) return false;
        const p = effectivePolicy();
        if (p.privateRoute?.provider && p.privateRoute.model) {
          return provider === p.privateRoute.provider && model === p.privateRoute.model;
        }
        const route = deps.homeRoute();
        return Boolean(route?.provider && route.model && provider === route.provider && model === route.model);
      }, { finalOnly: isLegacyCustom() ? deps.legacyConfig?.privateRoute?.finalOnly : true })
    : undefined;

  const availability = (): { available: boolean; reason?: string } => {
    if (!deps.hasLifeStore) return { available: false, reason: 'CfC 需要已启用的生活线' };
    if (deps.bridge) return { available: false, reason: '启用旧阳台 bridge 时不支持 VA-CfC 私有输出' };
    if (!baseHost) return { available: false, reason: '当前宿主不支持 CfC 私有输出边界' };
    return { available: true };
  };

  function hostActive(): boolean {
    const p = effectivePolicy();
    const env = deps.installer.snapshot();
    return Boolean(active && baseHost && !p.observeOnly && p.innerVoice && p.audited && env.status === 'ready');
  }

  function reconcile(running = lifeRunning): void {
    lifeRunning = running;
    deps.faults.clear('cfc'); deps.faults.clear('cfc-private'); deps.faults.clear('cfc-proactive');
    const p = effectivePolicy();
    const env = deps.installer.snapshot();
    const avail = availability();
    const canStart = lifeRunning && p.enabled && deps.hasLifeStore && (p.observeOnly || (env.status === 'ready' && (!p.innerVoice || (p.audited && avail.available))));
    if (!canStart) {
      active?.stop();
      active = undefined;
      if (p.enabled && !avail.available && avail.reason) deps.faults.set('cfc', avail.reason);
      return;
    }
    if (active) {
      active.setThresholds({ followup: p.followupThreshold, recall: p.recallThreshold });
      return;
    }
    active = createWorldCfc({
      worldId: deps.worldId, worldDir: deps.worldDir, timeZone: deps.timeZone,
      observeOnly: p.observeOnly, moodPrompt: p.moodPrompt,
      thresholds: { followup: p.followupThreshold, recall: p.recallThreshold },
      alarm: deps.alarm,
      role: !p.observeOnly && p.innerVoice && env.modelPath ? { modelPath: env.modelPath, pythonPath: env.pythonPath } : undefined,
      proactive: p.proactive && p.finalOnly ? deps.proactive : undefined,
      dreamIdle: p.dream ? deps.dreamIdle : undefined,
      clue: deps.clue, proof: deps.proof,
      fault: op => deps.faults.set('cfc', `CfC 心境时钟异常（${op}），不影响生活线。`),
    });
    active.start();
  }

  const unsub = deps.installer.subscribe(() => { reconcile(lifeRunning); });

  const cfc: WorldCfc = {
    start() { reconcile(true); return undefined; },
    stop() { reconcile(false); },
    partnerArrived: busy => active?.partnerArrived(busy) ?? false,
    event: (owner, event) => active?.event(owner, event) ?? false,
    chatMood: () => active?.chatMood(),
    roomEvent: (session, event) => active?.roomEvent(session, event),
    reserveRoom: input => active?.reserveRoom(input),
    channelMayQueue: (ch, id, target) => active?.channelMayQueue(ch, id, target) ?? false,
    channelReceipt: (ch, id, target, status) => active?.channelReceipt(ch, id, target, status) ?? false,
    cancelTrigger: id => active?.cancelTrigger(id),
    seedClue: (id, minutes) => active?.seedClue(id, minutes) ?? false,
    rollbackDream: () => active?.rollbackDream() ?? false,
    dreamTargets: () => active?.dreamTargets() ?? [],
    recordDreamFeedback: (id, val) => active?.recordDreamFeedback(id, val) ?? false,
    setThresholds: next => active?.setThresholds(next),
    snapshot: () => active?.snapshot() ?? { running: false },
  };

  return {
    cfc,
    host: baseHost as CfcPrivateHost | undefined,
    hostActive,
    reconcile,
    toggle(input: { enabled: boolean; audited?: boolean }, running = lifeRunning): string | undefined {
      const current = deps.power.cfcSettings();
      const nextAudited = input.audited ?? current.audited;
      if (input.enabled) {
        const avail = availability();
        if (!avail.available) return avail.reason;
        if (!nextAudited) return '请先勾选确认私有独白隐私告知';
        if (deps.installer.snapshot().status !== 'ready') return '请先完成 VA-CfC 本地环境安装';
      }
      deps.power.setCfcSettings({ enabled: input.enabled, ...(input.audited !== undefined ? { audited: input.audited } : {}) });
      reconcile(running);
      return undefined;
    },
    setThresholds(patch: { followup?: number | null; recall?: number | null }) {
      const updated = deps.power.setCfcSettings({
        ...(patch.followup !== undefined ? { followupThreshold: patch.followup } : {}),
        ...(patch.recall !== undefined ? { recallThreshold: patch.recall } : {}),
      });
      active?.setThresholds({ followup: updated.followupThreshold, recall: updated.recallThreshold });
    },
    features() {
      const p = effectivePolicy();
      return { proactive: Boolean(active && p.proactive), dream: Boolean(active && p.dream) };
    },
    snapshot(running = lifeRunning) {
      const sw = deps.power.cfcSettings();
      const env = deps.installer.snapshot();
      const avail = availability();
      const legRoute = isLegacyCustom() ? deps.legacyConfig?.privateRoute : undefined;
      const route = legRoute?.provider && legRoute.model ? { provider: legRoute.provider, model: legRoute.model } : deps.homeRoute();
      return {
        enabled: sw.enabled,
        running: Boolean(running && active),
        audited: sw.audited,
        available: avail.available,
        ...(avail.reason ? { reason: avail.reason } : {}),
        followupThreshold: sw.followupThreshold,
        recallThreshold: sw.recallThreshold,
        ...(route?.provider || route?.model ? { route } : {}),
        env,
      };
    },
    dispose() { unsub(); active?.stop(); active = undefined; },
  };
}
```

Then wire into:
- `src/promptSection.ts`: add `cfcHostActive?(): boolean;` on `WorldPromptSource`.
- `src/runtime.ts` line 603: `if (world?.cfcHost && (world.cfcHostActive?.() ?? true) && world.isHome(agent.id) && !inGroup(agent.session) && step === 1)` and line 661: `const host = world && (world.cfcHostActive?.() ?? true) ? world.cfcHost : undefined;`.
- `src/console/snapshot.ts`: add `cfc?: () => unknown;` to `SnapshotDeps` and `cfc: deps.cfc?.() ?? null,` to `compute()` return object.
- `src/console/routes.ts`: add `cfcActive?()`, `cfcInstall?()`, `cfcToggle?()`, `cfcSetThresholds?()` to `ConsoleActions`, gate `/console/cfc/{clue,rollback,feedback}` with `actions.cfcActive`, and handle `POST /console/cfc/install`, `/console/cfc/toggle`, `/console/cfc/thresholds`.
- `src/index.ts`: replace static `cfc` / `cfcHost` creation with `ProfileWorlds.cfcInstallers` + `createCfcInstaller(...)` + `createWorldCfcController(...)`, calling `cfcController.reconcile(true)` in `startLife` and `cfcController.reconcile(false)` in `stopLife`. Also trigger `void installer.recheck()` once (non-blocking) when plugin loads if `config.cfc?.enabled` or `power.cfcSettings().enabled` is true so already-installed environments show `ready` immediately on startup without hitting the network!

- [ ] **Step 4: Run tests to verify they pass**

Run: `node --experimental-strip-types --test tests/cfcThresholdsAndToggle.test.ts tests/console.test.ts tests/plugin.test.ts`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/senses/cfc/controller.ts src/senses/index.ts src/promptSection.ts src/runtime.ts src/console/snapshot.ts src/console/routes.ts src/index.ts tests/cfcThresholdsAndToggle.test.ts tests/console.test.ts
git commit -m "feat(cfc): wire dynamic CfC controller and console endpoints"
```

---

### Task 6: Console Frontend UI (`client/index.js`) & Full Package Verification

**Files:**
- Modify: `client/index.js:1277-1296,1347-1357,1590-1703`
- Modify: `tests/consoleClient.test.ts`

**Interfaces:**
- Consumes: `snap.cfc` (`enabled`, `running`, `audited`, `available`, `reason`, `followupThreshold`, `recallThreshold`, `route`, `env`), `POST cfc/install`, `POST cfc/toggle`, `POST cfc/thresholds`
- Produces:
  - `Health`: read-only `VA-CfC` status row under `感官与表达`
  - `TABS`: includes `['cfc', 'VA-CfC']`
  - `VaCfc` component exported on `test.VaCfc`

- [ ] **Step 1: Write the failing test**

Append to `tests/consoleClient.test.ts` using the existing `runInNewContext` + `forWorld('fish')` harness:

```ts
test('Health shows only VA-CfC status under 感官与表达 and VA-CfC tab owns toggle, installer, and both thresholds', async () => {
  const source = await readFile('client/index.js', 'utf8');
  let loaded: { factory: (req: (n: string) => unknown) => { __test: (id: string) => Record<string, unknown> } } | undefined;
  const react = {
    createElement: (type: unknown, props: unknown, ...children: unknown[]) => ({ type, props, children }),
    useState: (v: unknown) => [typeof v === 'function' ? (v as () => unknown)() : v, () => {}],
    useEffect: () => {},
    useRef: (current: unknown) => ({ current }),
  };
  runInNewContext(source, { fetch: async () => ({ ok: true, json: async () => ({}) }), window: { __ModuleLoader__: { load: (e: typeof loaded) => { loaded = e; } } } });
  const tested = loaded!.factory(() => react).__test('fish') as {
    Health: unknown; VaCfc: unknown; View: unknown;
  };
  type El = { type: unknown; props: Record<string, unknown> | null; children: unknown[] };
  const text = (node: unknown): string => {
    if (node == null || typeof node === 'boolean') return '';
    if (Array.isArray(node)) return node.map(text).join('');
    if (typeof node !== 'object') return String(node);
    const el = node as El;
    if (typeof el.type === 'function') return text((el.type as (p: unknown) => unknown)({ ...el.props, children: el.children }));
    return text(el.children);
  };

  const cfcInstalling = {
    enabled: false, running: false, audited: false, available: true,
    followupThreshold: 0.45, recallThreshold: 0.45, route: { provider: 'deepseek', model: 'chat' },
    env: { status: 'installing', stage: '正在下载向量模型', downloadedBytes: 50, totalBytes: 100, sharedDir: '/shared/cfc' },
  };
  const healthText = text(react.createElement(tested.Health as never, { faults: [], cfc: cfcInstalling, running: true }));
  assert.match(healthText, /感官与表达/);
  assert.match(healthText, /VA-CfC/);
  assert.match(healthText, /50%/);
  assert.doesNotMatch(healthText, /追问阈值|回忆阈值|安装环境/);

  const viewText = text(react.createElement(tested.View as never, {
    snap: { worldId: 'fish', timeZone: 'UTC', now: '2026-12-16T00:00:00Z', life: null, health: [], memory: { turns: 0, windowTurns: 100, approxTokens: 0, records: 0, sessions: 0 }, cfc: cfcInstalling },
    error: null, tick: 0, refresh: () => {},
  }));
  assert.match(viewText, /VA-CfC/);

  const tabText = text(react.createElement(tested.VaCfc as never, {
    cfc: { ...cfcInstalling, env: { status: 'ready', sharedDir: '/shared/cfc' } }, running: true, refresh: () => {},
  }));
  assert.match(tabText, /开启 VA-CfC/);
  assert.match(tabText, /追问阈值/);
  assert.match(tabText, /回忆阈值/);
});
```

- [ ] **Step 2: Run test to verify it fails**

Run: `node --experimental-strip-types --test tests/consoleClient.test.ts`
Expected: FAIL (`tested.VaCfc` is undefined / `Health` does not render `VA-CfC`).

- [ ] **Step 3: Implement UI updates in `client/index.js`**

Add `cfcStatusText` helper, update `Health` to show only `VA-CfC · <status>` under `感官与表达`, update `Overview` to pass `cfc: snap.cfc` into `Health`, accelerate `Console` polling to `1500ms` while `cfc.env.status` is `'installing' | 'checking'`, add `['cfc', 'VA-CfC']` to `TABS`, and add `VaCfc` component:

```js
    function cfcStatusText(cfc) {
      if (!cfc) return ''
      var env = cfc.env || {}
      if (env.status === 'installing') {
        var pct = env.totalBytes > 0 && env.downloadedBytes >= 0 ? ' · ' + Math.min(100, Math.round(env.downloadedBytes * 100 / env.totalBytes)) + '%' : ''
        return '正在安装' + (env.stage ? ' · ' + env.stage : '') + pct
      }
      if (env.status === 'checking') return '检查环境中'
      if (env.status === 'failed') return '环境未就绪：' + (env.error || '检查或安装失败')
      if (!cfc.available) return '不可用：' + (cfc.reason || '未满足运行条件')
      if (env.status !== 'ready') return '未安装环境'
      if (!cfc.enabled) return '已关闭'
      if (cfc.running) return '运行中'
      return '已开启，世界启动后生效'
    }

    function VaCfc(props) {
      var cfc = props.cfc
      var busyState = useState(false), busy = busyState[0], setBusy = busyState[1]
      var msgState = useState(''), msg = msgState[0], setMsg = msgState[1]
      var thrMsgState = useState(''), thrMsg = thrMsgState[0], setThrMsg = thrMsgState[1]
      var auditedState = useState(Boolean(cfc && cfc.audited)), audited = auditedState[0], setAudited = auditedState[1]
      var fuState = useState(String((cfc && cfc.followupThreshold) != null ? cfc.followupThreshold : 0.45)), fu = fuState[0], setFu = fuState[1]
      var rcState = useState(String((cfc && cfc.recallThreshold) != null ? cfc.recallThreshold : 0.45)), rc = rcState[0], setRc = rcState[1]
      useEffect(function () {
        if (!cfc) return
        setAudited(Boolean(cfc.audited))
        if (cfc.followupThreshold != null) setFu(String(cfc.followupThreshold))
        if (cfc.recallThreshold != null) setRc(String(cfc.recallThreshold))
      }, [cfc && cfc.audited, cfc && cfc.followupThreshold, cfc && cfc.recallThreshold])
      if (!cfc) return h('div', { className: 'dw-pane' }, h(Card, { title: 'VA-CfC' }, h('div', { className: 'dw-muted' }, '当前世界快照未包含 VA-CfC 状态。')))
      var env = cfc.env || {}, installing = env.status === 'installing', checking = env.status === 'checking'
      var pct = env.totalBytes > 0 && env.downloadedBytes >= 0 ? Math.min(100, Math.round(env.downloadedBytes * 100 / env.totalBytes)) : null
      function runInstall(action) {
        setBusy(true); setMsg('')
        post('cfc/install', { action: action }).then(function () { setBusy(false); props.refresh() }, function (e) { setBusy(false); setMsg('操作失败：' + (e.message || e)) })
      }
      function toggle() {
        setBusy(true); setMsg('')
        post('cfc/toggle', { enabled: !cfc.enabled, audited: audited }).then(function () { setBusy(false); props.refresh() }, function (e) { setBusy(false); setMsg('切换失败：' + (e.message || e)) })
      }
      function saveThresholds(reset) {
        setBusy(true); setThrMsg('')
        var body = reset ? { followup: null, recall: null } : { followup: Number(fu), recall: Number(rc) }
        post('cfc/thresholds', body).then(function () { setBusy(false); setThrMsg(reset ? '已恢复默认 0.45' : '已保存'); props.refresh() }, function (e) { setBusy(false); setThrMsg('保存失败：' + (e.message || e)) })
      }
      return h('div', { className: 'dw-pane' },
        h(Card, { title: 'VA-CfC 总开关' },
          h('div', { className: 'dw-muted' }, '开启后统一启用情绪心境、私有内心 OS、主动表达与夜训。' + (cfc.route && cfc.route.provider && cfc.route.model ? ' 当前绑定路由：' + cfc.route.provider + ' / ' + cfc.route.model + '。' : '')),
          h('label', { style: { display: 'flex', gap: 8, alignItems: 'flex-start', marginTop: 10 } },
            h('input', { type: 'checkbox', checked: audited, disabled: busy, onChange: function (e) { setAudited(e.target.checked) } }),
            h('span', null, '我已确认当前家会话模型服务商及本机不会留存私有独白原始请求（内心 OS 仅在进程内短暂存在，不落盘、不进聊天历史）')),
          h('div', { className: 'dw-setting' },
            h('span', null, h('b', null, cfcStatusText(cfc))),
            h('button', { className: 'dw-btn primary', disabled: busy || (!cfc.enabled && (!cfc.available || env.status !== 'ready' || !audited)), onClick: toggle }, cfc.enabled ? '关闭 VA-CfC' : '开启 VA-CfC')),
          !cfc.available && cfc.reason ? h('div', { className: 'dw-bad', style: { marginTop: 6 } }, cfc.reason) : null,
          h(Status, { msg: msg })),
        h(Card, { title: '本地向量与 Python 环境' },
          KV([['共享目录', env.sharedDir || '—'], ['当前状态', cfcStatusText(cfc)]]),
          installing && pct != null ? h('div', { className: 'dw-meter' }, h('i', { style: { width: pct + '%' } })) : null,
          env.status === 'failed' && env.error ? h('div', { className: 'dw-bad', style: { marginTop: 6 } }, env.error) : null,
          h('div', { className: 'dw-setting' },
            installing
              ? h('button', { className: 'dw-btn', disabled: busy, onClick: function () { runInstall('cancel') } }, '取消安装')
              : h('button', { className: 'dw-btn primary', disabled: busy || checking, onClick: function () { runInstall(env.status === 'ready' ? 'recheck' : 'install') } }, env.status === 'ready' ? '重新检查' : env.status === 'failed' ? '重试安装' : '安装环境'))),
        h(Card, { title: '出口阈值（0.05 – 0.95，默认 0.45）' },
          h('div', { className: 'dw-block-limits' },
            h('label', null, h('span', null, '追问阈值（想再说一句）'), h('input', { type: 'text', value: fu, disabled: busy, onChange: function (e) { setFu(e.target.value) } })),
            h('label', null, h('span', null, '回忆阈值（聊起旧事线索）'), h('input', { type: 'text', value: rc, disabled: busy, onChange: function (e) { setRc(e.target.value) } }))),
          h('div', { className: 'dw-setting' },
            h('button', { className: 'dw-btn primary', disabled: busy, onClick: function () { saveThresholds(false) } }, '保存阈值'),
            h('button', { className: 'dw-btn', disabled: busy, onClick: function () { saveThresholds(true) } }, '恢复默认')),
          h(Status, { msg: thrMsg })))
    }
```

- [ ] **Step 4: Run full test suite, typecheck, and package verification**

Run:
1. `npm run typecheck`
2. `npm test`
3. `node -e "require('node:fs').mkdirSync('artifacts', { recursive: true })"`
4. `npm pack --pack-destination artifacts`
5. `npm run test:package`

Expected: All commands exit `0` with zero failures.

- [ ] **Step 5: Commit**

```bash
git add client/index.js tests/consoleClient.test.ts
git commit -m "feat(cfc): add VA-CfC console tab and senses status row"
```
