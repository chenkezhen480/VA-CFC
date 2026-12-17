# VA-CfC 控制台接管、感官一键部署与可配置阈值设计

日期：2026-12-16
状态：待审阅（Spec Review Gate）
基准分支：`dev`（`455d1c9` 接入 CfC v2 情绪状态与私有输出验证）

---

## 1. 目标与背景

将 `455d1c9` 接入的 CfC v2 从「手写 `cordis.patch.yml` 的 `config.cfc` 配置 + 手动安装 Python/下载 `Qwen/Qwen3-Embedding-0.6B` + 锁定 `@deepseek-ai/dsh-llm@0.2.1-rc.2`」，演进为面向普通用户的开箱即用方案：

1. **控制台完全接管 CfC**：在控制台顶部新增「VA-CfC」标签页，集中放置打包后的单一总开关（含隐私确认）、环境状态与一键安装按钮（含进度与失败提示）、以及可配置的 **追问阈值** 与 **回忆阈值**；「概览 → 健康 → 感官与表达」只保留 VA-CfC 当前状态一行。
2. **零前置一键本地部署**：在 `src/senses/cfc/` 下实现感官托管层与环境安装器；优先探测本机 Python，缺失时自动自举独立 Python（`uv`），创建共享虚拟环境安装 CPU 版 `torch` + `transformers`，通过官方源及国内镜像回退流式下载 `Qwen/Qwen3-Embedding-0.6B` 并校验 SHA-256。
3. **移除过度版本锁**：去掉 `src/cfc/privateOutput.ts` 中写死的 `'0.2.1-rc.2'` 版本字符串检查，跟随 `dsh-world` 本体支持的宿主范围，只校验真实能力（`runtime instanceof LlmRuntime` 且 `adapterStream` 方法存在）。
4. **保持现有内核与契约稳定**：CFC 引擎与出厂权重已随 `dsh-world` 内置（`src/cfc/*` 与 `assets/cfc/*`，无需把 `VA-CFC` 仓库发到 npm）；仅做动态启停与阈值配置所需的最小扩展，不破坏 `lib/cfc/sdk.js` 导出和既有 12 组 CfC 测试。
5. **不新增定时抽样器**：本轮保持 `src/life/memoryFlash.ts` 原有行为与手工 `POST /console/cfc/clue` 入口，不增加任何定时翻日记的调度逻辑；「由 CfC 回忆曲线自主越阈 → 抽日记转向量 → 回流 VA」的纯神经网络闭环已单独立项到 `C:\projects\va-cfc\后续规划.md`，待训练导出新权重后再接入。

---

## 2. 面向三批用户的行为说明

1. **没用过插件的新用户**
   - 默认关闭 VA-CfC，启动时不联网、不建 venv、不占用额外内存与磁盘。
   - 在顶部「VA-CfC」页点击「安装环境」后一键完成 Python、依赖与模型准备；勾选隐私告知并点开启后即开箱使用。追问阈值与回忆阈值默认均为 `0.45`。
2. **已经用过插件的老用户**
   - 已有 `<worldDir>/cfc/state.json` 原样保留并继续沿用；调整追问/回忆阈值不改变 `weightsId`，不会作废既有隐状态或投递账本。
   - 若 `cordis.patch.yml` 中配置过 `config.cfc`，在 `<worldDir>/world.json` 尚未记录 `cfc.enabled` 前沿用老配置的各项开关语义（包括 `observeOnly`、`moodPrompt`、`innerVoice`、`proactive`、`proactiveChannel`、`dream`）；一旦用户在控制台开启/关闭 VA-CfC 总开关，`world.json` 接管控制，开启时即按完整打包模式运行。
   - 若 `config.cfc.embedding` 已配置本地可用的 `modelPath` / `pythonPath` 且通过离线探针与校验，环境探测器直接识别复用，不重复下载。
3. **没用过插件、但宿主里已经有会话的用户**
   - 默认关闭，宿主已有历史会话不受影响；不因补读或检索回放生成 CfC 事件。

---

## 3. UI 与控制台交互设计

### 3.1 「概览 → 健康 → 感官与表达」状态行（`client/index.js`）

在 `Health` 组件的「感官与表达」分组内（与「听歌」并列），**仅展示 VA-CfC 当前状态**，不放置按钮或表单：

- `已关闭`
- `未安装环境`
- `正在安装：…`（显示当前阶段及下载百分比）
- `已开启，世界启动后生效`
- `运行中`
- `不可用：…` / `异常：…`（例如安装失败、启动故障、开启了旧阳台 `bridge` 等）

### 3.2 新增顶部标签页「VA-CfC」（`client/index.js`）

在控制台 `TABS` 中新增 `['cfc', 'VA-CfC']`（与 `QQ` / `微信` / `我的电脑` / `信箱` 同级）。页内仅保留 3 个核心区域：

1. **总开关与隐私确认**
   - 显示当前状态（已关闭 / 启动中 / 运行中 / 故障提示）与打包开启后的能力摘要（情绪状态跟踪、心境提示、私有内心 OS、主动表达、夜训）。
   - **隐私告知勾选框**（状态存入 `world.json`）：明确说明启用内心 OS 时，会随当前家会话的模型路由向模型服务商发送包含简短内心独白字段的请求（独白仅在进程内短暂存在，不落盘也不进聊天历史），由用户勾选确认「已核实所用模型服务商及本机不留存原始私有请求」（`audited`）。
   - **单一总开关按钮（「开启 VA-CfC」/「关闭 VA-CfC」）**：
     - 未完成环境安装或未勾选隐私确认时禁用或明确提示前置条件；开启了旧阳台 `config.bridge` 时提示冲突原因；
     - 无需用户填写 `provider` / `model` 或多个子开关，也不需要重启 DSH，开启后若生活线正在运行则立即生效，关闭后立即停止并落盘。

2. **环境状态与一键安装**
   - 展示共享安装目录（或已复用的本地路径）、Python/依赖就绪情况、模型就绪情况。
   - 状态实时展示：`未安装`、`检查中`、`正在探测 Python`、`正在安装独立 Python`、`正在安装推理依赖（torch / transformers）`、`正在下载向量模型（已下载 MB / 总 MB · XX%）`、`正在校验模型文件`、`正在离线自检`、`已就绪`、`安装失败（原因）`。
   - 提供 **「安装环境」**（或失败时 **「重试安装」**、已就绪时 **「重新检查」**）按钮；安装进行中提供 **「取消安装」** 按钮。安装中前台缩短快照轮询间隔（例如 1500ms）以刷新进度。

3. **CfC 出口阈值配置（2 个输入框）**
   - **追问阈值（`followupThreshold`）**：默认 `0.45`，允许范围 `0.05 ~ 0.95`（步长 `0.01`）。控制未收到对方回复后，主动「再说一句」的触发门槛；越低越积极，越高越克制。
   - **回忆阈值（`recallThreshold`）**：默认 `0.45`，允许范围 `0.05 ~ 0.95`（步长 `0.01`）。控制存在有效记忆碎片线索时，主动「聊起旧事」的触发门槛。
   - 提供「保存阈值」和「恢复默认（0.45）」操作；保存后立即热更新运行中的引擎（未就绪/未开启时也会持久化到 `world.json`）。

---

## 4. 目录结构与核心模块边界

### 4.1 源码组织

```text
src/
  cfc/                    # 保留现有引擎、时钟、投递账本、私有输出、夜训与 SDK（最小扩展）
    engine.ts             # 支持阈值配置与热更新 setThresholds()
    privateOutput.ts      # 移除写死的 '0.2.1-rc.2' 版本号检查，保留能力检查
    sdk.ts                # createCfcSdk 支持传入初始阈值
    world.ts              # createWorldCfc 支持传入阈值与 setThresholds()，并允许动态读取开关/路由
  senses/
    index.ts              # 统一导出感官入口（listen + cfc）
    listen_song/          # 既有听歌模块
    cfc/                  # 新增 VA-CfC 感官托管与一键安装模块
      env.ts              # 共享路径计算、已有环境/Python 探测、离线自检探针
      modelDownload.ts    # Qwen3-Embedding-0.6B HF/镜像枚举、流式下载、进度统计与 SHA-256 校验
      installer.ts        # 跨世界共享安装状态机（uv 自举 / venv / pip / 模型下载 / 取消 / 互斥）
      controller.ts       # 世界级动态 CfC 门面（连接 worldSwitch、senses 安装环境、home 路由与生命周期）
```

### 4.2 运行时落盘目录

- **跨世界共享安装目录**：`<dshHome>/worlds/.senses/cfc/`
  - `bin/`：自举拉取的单文件 `uv`（Windows 为 `uv.exe`，POSIX 为 `uv`）
  - `python/`：`uv python install 3.11` 管理的独立 Python（仅本机无可用 Python 时下载）
  - `venv/`：专用 Python 虚拟环境（`torch==2.7.1` CPU + `transformers==4.57.6`）
  - `models/Qwen3-Embedding-0.6B/`：原子就位的完整校验模型目录
  - `models/Qwen3-Embedding-0.6B.tmp/`：下载中临时目录（未完整校验前绝不视作就绪）
- **世界级隔离目录**：
  - `<worldDir>/world.json`：`cfc` 持久化设置（`enabled`、`audited`、`followupThreshold`、`recallThreshold`）
  - `<worldDir>/cfc/state.json`：原有隐状态、投递账本与夜训状态（位置与格式不变）

---

## 5. 一键环境部署流水线（`src/senses/cfc/`）

### 5.1 多世界并发互斥与状态机

- 安装器通过 `root` 上下文（或规范化后的 `<sharedCfcDir>` 进程级注册表）保证**同一时间全局只运行一个安装任务**。若第二个世界触发安装，直接附着到同一安装状态与进度，不并发踩踏同一 `venv` 或模型目录。
- 安装失败或被取消时：终止仍在运行的子进程树（Windows 使用 `taskkill /T /F`，POSIX 杀进程组），清理未完成的安装产物；保留已经校验成功的共享部分（如已校验的 `uv` 或完整单个模型文件）以便重试加速，但绝不把未完成状态写入「已就绪」。

### 5.2 Python 与推理依赖准备

1. **优先复用外部或已有环境**：
   - 若存在有效旧配置 `config.cfc.embedding.modelPath` 与 `pythonPath`，或共享目录下已存在 `venv` + `models/Qwen3-Embedding-0.6B`，先执行快速校验与探针；全部通过则直接标记 `ready`。
2. **探测系统 Python**：
   - 按平台依次探测 `py -3`、`python`、`python3`（无 shell `spawn`），执行一段短探测脚本验证版本在 `3.10 <= (major, minor) <= 3.13` 且可建立虚拟环境。
3. **本机无可用 Python 时自举 `uv`**：
   - 按当前平台架构（Windows x64/arm64、macOS arm64/x64、Linux x64/arm64）下载对应官方 `uv` 发行包（先 `github.com/astral-sh/uv/releases`，超时或连接失败自动回退预设镜像），解压至 `<shared>/bin/uv(.exe)`。
   - 通过 `uv python install 3.11`（设置 `UV_PYTHON_INSTALL_DIR=<shared>/python`，必要时切换国内 python-build 镜像环境变量）获取独立 Python 3.11，再运行 `uv venv <shared>/venv --python ...`。
4. **安装 `torch`（CPU）与 `transformers`**：
   - 使用 `uv pip install`（或系统 Python venv 时 `python -m pip install`）安装 `torch==2.7.1` 与 `transformers==4.57.6`：
     - `torch` 优先使用 `https://download.pytorch.org/whl/cpu`，失败时回退国内 PyTorch CPU 镜像（如清华/上海交大/阿里云镜像）；
     - `transformers` 及依赖优先官方源/镜像回退（如 `https://pypi.tuna.tsinghua.edu.cn/simple` / `https://mirrors.aliyun.com/pypi/simple/`）。
   - 子进程 stdout/stderr 保持只截取尾部有限字节用于进度阶段识别和失败原因提示。

### 5.3 模型下载与完整性校验（`Qwen/Qwen3-Embedding-0.6B`）

- 锁定官方 immutable revision：`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`。
- 锁定 `model.safetensors` SHA-256：`0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd`。
- **源切换与流式下载**：
  - 通过 Node.js `fetch` 请求 HF Tree API 枚举该 commit 下所有文件及其 `size` 与 `lfs.oid`（SHA-256）；优先 `https://huggingface.co`，连接错误、HTTP 5xx 或响应超时自动回退 `https://hf-mirror.com`。
  - 校验每个相对路径不包含 `..`、盘符或控制字符且类型为普通文件后，流式写入 `models/Qwen3-Embedding-0.6B.tmp/`。
  - 若 `.tmp` 中已有同名文件且长度与预期 SHA-256 匹配，则跳过直接计入已完成字节，支持失败重试续传。
  - 下载完成后逐文件校验：核对必须文件（`config.json`、`tokenizer.json`、`tokenizer_config.json`、`model.safetensors`）齐备、全部 LFS 文件 SHA-256 匹配且 `model.safetensors` 等于锁定 SHA-256。
  - 全部通过后原子重命名替换到 `models/Qwen3-Embedding-0.6B/`。

### 5.4 离线冒烟探针

- 在 `venv` 与模型均就位后，使用 `<venvPython> -B -X utf8 -u` 在 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` 下执行一次最小离线校验（加载 `AutoConfig`、快分词器 `AutoTokenizer(use_fast=True)`、`AutoModel(local_files_only=True)` 并验证结构与一次短编码输出为 128 维归一化有限向量），通过才最终置为 `ready`。

---

## 6. 持久化、动态启停与私有输出兼容

### 6.1 `worldSwitch.ts` 设置扩展

在 `WorldSettings` 中新增可选 `cfc` 对象：

```ts
cfc?: {
  enabled?: boolean;
  audited?: boolean;
  followupThreshold?: number;
  recallThreshold?: number;
};
```

- 合法性校验：阈值必须为有限数值且满足 `0.05 <= v <= 0.95`；手改 `world.json` 出现越界或非法值时安全回退默认 `0.45`，不导致插件崩溃。
- 默认值读取规则（兼容老 `config.cfc`）：
  - 若 `world.json` 未显式设置过 `cfc.enabled`，且 `config.cfc?.enabled === true`，则初始视为开启；否则默认 `false`。
  - 若 `world.json` 未显式设置过 `cfc.audited`，且 `config.cfc?.privateRoute?.audited === true`，则初始视为已确认；否则默认 `false`。
  - 若在控制台改动过任一项，写入 `world.json` 并由控制台设置覆盖。

### 6.2 移除 `'0.2.1-rc.2'` 版本锁（`src/cfc/privateOutput.ts`）

- 删除 `supportedPackageVersion` 常量与 `packageRequire('@deepseek-ai/dsh-llm/package.json').version !== supportedPackageVersion` 判断。
- `createLockedDshPrivateHost` 保持：
  - `if (!(runtime instanceof LlmRuntime)) return;`
  - `const raw = Reflect.get(LlmRuntime.prototype, 'adapterStream');`
  - `if (typeof raw !== 'function') return;`
- 对应更新 `docs/cfc-v2.md` 中的版本说明，保持文档与实际实现一致。

### 6.3 动态世界 CfC 控制器（`src/senses/cfc/controller.ts` & `src/index.ts`）

- 替换目前 `src/index.ts` 中启动期写死的 `const cfc` 与 `const cfcHost`：
  - **生命周期热启停**：
    - 当世界生活线运行中，用户在控制台打开 VA-CfC 时：校验隐私确认与向量环境均已就绪后，保存设置并立即 `start()` 创建并启动 `WorldCfc`（连带时钟、向量子进程、夜训）。
    - 用户关闭 VA-CfC 时：立即调用 `stop()` 落盘 `state.json` 停止探测点并关闭 Python 子进程，清除故障提示；保存设置 `enabled: false`。
  - **路由自动绑定**：
    - `cfcHost` 保持随插件生命周期挂载（仅在宿主具备 `adapterStream` 且未启用旧阳台 `config.bridge` 时创建），`finalOnly` 为 `true`（若老 `config.cfc.privateRoute` 显式设为 `false` 则尊重老配置）。
    - `allowsRoute(provider, model)` 在每次请求时动态判定：当前 CfC 处于激活运行态（`enabled && audited && envReady`），且 `(provider, model)` 匹配老配置显式指定的 `privateRoute`（若存在）或匹配当前家会话的 `homeAgent.options.provider` 与 `homeAgent.options.model`。
  - **`runtime.ts` 守卫**：在 `src/runtime.ts` 第 603 行增加激活态检查（如 `world.cfcHostActive?.() ?? !!world.cfcHost`），当 VA-CfC 开关关闭时，不写入 `cfcInput`、也不触发私人独白包装。
  - **控制面板动态路由**：`cfc/feedback`、`cfc/clue`、`cfc/rollback` 在 `actions` 中增加动态启用判断（例如 `cfcActive` 回调，未提供时兼容既有测试契约），控制台开启 VA-CfC 后即刻可用，关闭后即时返回 404 未开启，无需重启。

### 6.4 阈值注入与夜训隔离（`src/cfc/engine.ts`、`src/cfc/world.ts`、`src/cfc/dreamTrainer.ts`）

- `VACfCEngineV3TS` 构造函数可选传入 `{ thrFollowup?: number; thrRecall?: number }`，并新增 `setThresholds(next: { followup?: number; recall?: number })`（校验 `0.05 <= v <= 0.95`）。
- `createCfcSdk` 与 `createWorldCfc` 透传初始阈值及 `setThresholds()` 方法。
- 修改阈值时**不改变 `weightsId`**，已有 `state.json` 完整保留，下次时钟 `probe()` 立即生效。
- `dreamTrainer.ts` 继续固定基于 `factoryWeights()`（出厂阈值 `0.45`）执行留出集与金丝雀门控，不受用户运行时阈值影响。

---

## 7. 控制台 API 契约（`src/console/routes.ts` & `src/console/snapshot.ts`）

### 7.1 快照字段 `snapshot.cfc`

```ts
cfc: {
  enabled: boolean;              // 总开关（持久化意向）
  running: boolean;              // 世界运行中且 CfC 时钟已启动
  audited: boolean;              // 用户已勾选隐私确认
  available: boolean;            // 本机与插件条件允许（已启用生活线 lifeStore、未开 bridge、宿主支持 adapterStream）
  reason?: string;               // 不可用原因（如未启用生活线 / 开启了旧阳台 bridge / 宿主不支持 adapterStream）
  followupThreshold: number;     // 当前追问阈值（默认 0.45）
  recallThreshold: number;       // 当前回忆阈值（默认 0.45）
  route?: { provider?: string; model?: string }; // 当前将/正在使用的家会话模型路由（只读展示）
  env: {
    status: 'missing' | 'checking' | 'installing' | 'ready' | 'failed';
    stage?: string;              // 阶段文案：如“正在安装推理依赖”“正在下载向量模型”
    downloadedBytes?: number;
    totalBytes?: number;
    error?: string;
    sharedDir: string;
    source?: 'shared' | 'configured'; // 使用共享自举目录还是老配置指定路径
  };
}
```

### 7.2 写接口（需同源校验 + `x-dsh-world: 1`）

- `POST /console/cfc/install`
  - 可选 `{ action?: 'install' | 'recheck' | 'cancel' }`（默认 `'install'`）；
  - 触发异步安装/重检并立即返回当前 `env` 状态（或取消进行中的安装），前端轮询 `snapshot` 刷新进度；若已在安装中调用 `install` 则幂等返回当前状态。
- `POST /console/cfc/toggle`
  - 请求体 `{ enabled: boolean, audited?: boolean }`；
  - 开启时校验 `audited === true`（当前记录或本次随请求传入）、`available === true` 且 `env.status === 'ready'`；不满足返回 `400` 中文可读提示；通过后更新 `world.json` 并热启停 CfC。
- `POST /console/cfc/thresholds`
  - 请求体 `{ followup?: number | null, recall?: number | null }`（`null` 表示恢复默认 `0.45`，允许只传其中一个）；
  - 校验区间 `0.05 <= v <= 0.95`，持久化到 `world.json` 并热更新运行中的引擎；非法值返回 `400`。

---

## 8. 边界情况与错误恢复

1. **安装期间关闭世界或卸载插件**：
   - 共享环境安装绑定到进程/根上下文生命周期：关闭某个世界不强制中断其他世界共享的下载；仅当整个插件卸载（`root` 销毁 / 进程退出）或用户显式点击「取消安装」时中止 `AbortController` 并杀死子进程树。
2. **下载一半断网 / `model.safetensors` 校验不通过**：
   - 失败写进 `env.error` 并同步在「健康 → 感官与表达」提示；`.tmp` 下的损坏文件删除不复用，已完整校验的文件可保留在 `.tmp` 下重试跳过；绝不会让 `models/Qwen3-Embedding-0.6B/` 处于半残状态并标记 `ready`。
3. **主模型供应商不支持无工具或 JSON 输出异常**：
   - 沿用 `streamCfcPrivateOutput` 现有 fail-closed 机制，不透传原始私有字段，失败记录到 `faults` 面板。
4. **多世界共享**：
   - 世界 A 装完后，世界 B 的快照探测直接命中 `<dshHome>/worlds/.senses/cfc/` 显示「已就绪」，无需再次安装。
5. **同时开启了 `config.bridge`**：
   - 保持 `455d1c9` 的互斥规则，不支持同时挂载 `cfcHost`；`snapshot.cfc.available` 为 `false` 并说明原因。

---

## 9. 验证策略

1. **单元测试（全部不依赖真实公网与真实 1GB 模型）**：
   - `tests/cfcSensesEnv.test.ts`：
     - Python 探测优先命中本机可用 Python；探测不到时走 `uv` 自举分支；
     - `modelDownload`：HF 主站成功、主站失败自动回退镜像、路径穿越拒绝、SHA-256 不匹配拒绝就位并保留重试能力、进度回调准确性、原子重命名；
     - 多世界共享安装互斥与取消清理（进程信号传递、`.tmp` 状态隔离）。
   - `tests/cfcThresholdsAndToggle.test.ts`：
     - `worldSwitch` 对 `cfc` 设置持久化、非法数值回退默认、老 `config.cfc` 默认值迁移与控制台覆盖；
     - 运行时热开关（关 → 开 → 关 → 开）正确启停 `WorldCfc` 且保留 `state.json`；
     - 追问阈值与回忆阈值独立配置验证（调低触发、调高抑制），且 `dreamTrainer` 金丝雀验证不受运行时阈值影响；
     - `privateOutput` 移除 `'0.2.1-rc.2'` 版本检查后，验证仅凭 `LlmRuntime + adapterStream` 在非 `0.2.1-rc.2` 版本号下同样正常工作。
   - `tests/console.test.ts` 补充：
     - `POST /console/cfc/install`、`/console/cfc/toggle`、`/console/cfc/thresholds` 的写保护校验、参数边界和错误文案；
     - `client/index.js` 快照渲染逻辑与结构检查（`Health` 仅显示 CfC 状态，顶部 `TABS` 包含「VA-CfC」且含总开关、隐私勾选、安装区、追问/回忆两个阈值输入框）。
2. **整包与端到端回归**：
   - `npm run typecheck`
   - `npm test`
   - `npm pack --pack-destination artifacts` + `npm run test:package`
   - 如本机已备妥 `Qwen3-Embedding-0.6B`，另跑 `scripts/check-cfc-embedding.mjs` 做一次真实离线向量冒烟验证。
