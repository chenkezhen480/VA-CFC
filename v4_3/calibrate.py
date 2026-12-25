"""Stratified DeepSeek observer calibration on real CPED + DailyDialog multi-turn dialogues.

Runs the EXACT VA-CfC v4.3 observer prompt contract (innerVoice, reachLevel, vLevel, aLevel)
on ~240 stratified dialogues (160 train / 40 val / 40 test) so CfC training pulses match the
real runtime observer distribution. API key is read in-memory only and never printed or stored.
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from v4_3.corpora import CALIBRATED_PATH, fit_emotion_da_priors, load_real_dialogues

V_LEVELS = (-0.70, -0.45, -0.22, 0.00, 0.22, 0.45, 0.70)
A_LEVELS = (-0.52, -0.32, -0.15, 0.00, 0.18, 0.40, 0.62)
REACH_LEVELS = (0.00, 0.30, 0.65, 1.00)

OBSERVER_SYSTEM_PROMPT = """我刚结束一轮对话或生活时刻，现在只用 JSON 记录此刻真实的内心感受与本轮情绪增量，不向对方说话。
innerVoice 是我此刻第一人称的简短真实感受和缘由，最多 64 字，不写推理过程、计划或工具指令。
分清「嘴上的克制/礼貌/认命」与「心里的真实感受」：即使表面说「行」「没事」「别惦记」「不用抱歉」，如果这件事打断了原本计划、意味着离别/暂停、或者让人失落/发紧，innerVoice 和 vLevel 要如实反映内心的失落或紧绷，不要把懂事、认命或自我安慰误判成正向暖意。反过来，如果事情本身确实暖心、愉快或踏实，就如实给正值。
分清对方的感受和我自己的反应。innerVoice 只写我实际感受到的，平静也可以。
reachLevel（整数 0 到 3）表示这一瞬间我有多想找伴侣说话、分享或继续这段对话（仅描述此刻，不锁定后续）：
- 0：自然收尾、道晚安、让对方先忙、独处日常杂事，此时不想找伴侣也不在等回复。
- 1：随口一提或心里淡淡惦记，伴侣回不回都行。
- 2：话还悬着很想听伴侣回音，或刚遇到一件很想告诉伴侣的事。
- 3：紧要确认、很牵挂的约定，或心里很强烈想立刻跟伴侣说。
情绪增量档位定义（仅评估本轮事件带来的增量脉冲，不叠加之前已有的心情，不被嘴上的客气或克制误导）：
- vLevel（效价变化，整数 -3 到 +3）：-3 强烈失落/委屈/刺痛，-2 明显低落/难过/受挫/被打断，-1 轻微失落/遗憾/发紧，0 平常/纯事实/接受现状，+1 轻微暖意/小开心，+2 明显开心/安心/感动，+3 强烈欣喜/深切慰藉。
- aLevel（唤醒变化，整数 -3 到 +3）：-3 非常困倦/彻底放空，-2 沉静/松弛/慢下来，-1 略微平静，0 常态平稳，+1 略微提神/好奇/微紧，+2 明显兴奋/紧张/牵挂，+3 高度激动/焦灼。
日常寒暄多在 0 或 ±1；当发生明确的好消息、委屈、计划被打断、离别或被点破心事时，不要刻意压低档位，如实给 ±2 或 ±3。
只输出合法 JSON 对象，格式为 {"turns":[{"innerVoice":"...","reachLevel":0,"vLevel":0,"aLevel":0},...]}，turns 数组长度必须严格等于下面标号的对白轮次数量。"""


def _load_deepseek_key() -> str:
    env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        return env_key
    db_path = Path(r"C:\Users\17685\.cc-switch\cc-switch.db")
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT settings_config FROM providers WHERE id = '4d546385-1d1e-49b2-847d-e1ed490246a3'"
        ).fetchone()
    finally:
        conn.close()
    if not row:
        raise RuntimeError("DeepSeek API key not found in environment or cc-switch.db")
    return str(json.loads(row[0])["env"]["ANTHROPIC_AUTH_TOKEN"]).strip()


def _extract_pairs(turns: Sequence[Dict[str, str]]) -> List[Dict[str, object]]:
    """Pair alternating turns as (partner -> self) observations for speaker B."""
    if len(turns) < 2:
        return []
    pairs: List[Dict[str, object]] = []
    # Observe from the second speaker's perspective (turn 1, 3, 5, ...)
    for i in range(1, len(turns), 2):
        partner = turns[i - 1]
        self_t = turns[i]
        pairs.append(
            {
                "partner_text": partner["text"],
                "self_text": self_t["text"],
                "emotion": self_t["emotion"],
                "da": self_t["da"],
            }
        )
    return pairs[:6]


def _stratified_sample(
    dialogues: Sequence[Dict[str, object]], n_cped: int, n_dd: int, seed: int
) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    cped = [d for d in dialogues if d["source"] == "cped" and len(_extract_pairs(d["turns"])) >= 2]  # type: ignore[arg-type]
    dd = [d for d in dialogues if d["source"] == "dailydialog" and len(_extract_pairs(d["turns"])) >= 2]  # type: ignore[arg-type]

    def pick(pool: List[Dict[str, object]], k: int) -> List[Dict[str, object]]:
        buckets: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for d in pool:
            last = d["turns"][-1]  # type: ignore[index]
            buckets[f"{last['emotion']}|{last['da']}"].append(d)
        keys = sorted(buckets.keys())
        for key in keys:
            rng.shuffle(buckets[key])
        out: List[Dict[str, object]] = []
        idx = 0
        while len(out) < min(k, len(pool)):
            progressed = False
            for key in keys:
                if idx < len(buckets[key]):
                    out.append(buckets[key][idx])
                    progressed = True
                    if len(out) >= min(k, len(pool)):
                        break
            if not progressed:
                break
            idx += 1
        return out

    return pick(cped, n_cped) + pick(dd, n_dd)


def _calibrate_one(dialogue: Dict[str, object], api_key: str) -> Optional[Dict[str, object]]:
    pairs = _extract_pairs(dialogue["turns"])  # type: ignore[arg-type]
    if not pairs:
        return None
    lines = ["请站在「我」的视角，逐轮评估下面这段连续对话中每一轮结束时我的内心脉冲（不要叠加之前轮次的心情）："]
    for idx, p in enumerate(pairs, 1):
        lines.append(f"[{idx}] 对方：{p['partner_text']}\n    我：{p['self_text']}")
    user_prompt = "\n".join(lines)

    body = json.dumps(
        {
            "model": "deepseek-chat",
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": OBSERVER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")

    for attempt in range(3):
        try:
            req = urllib.request.Request(
                "https://api.deepseek.com/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            )
            with urllib.request.urlopen(req, timeout=40) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(raw["choices"][0]["message"]["content"])
            items = parsed.get("turns")
            if not isinstance(items, list) or len(items) != len(pairs):
                continue
            cal_turns = []
            for p, it in zip(pairs, items):
                vl = int(it["vLevel"])
                al = int(it["aLevel"])
                rl = int(it["reachLevel"])
                if not (-3 <= vl <= 3 and -3 <= al <= 3 and 0 <= rl <= 3):
                    raise ValueError("level out of bounds")
                cal_turns.append(
                    {
                        "emotion": p["emotion"],
                        "da": p["da"],
                        "vLevel": vl,
                        "aLevel": al,
                        "reachLevel": rl,
                        "pulse_v": V_LEVELS[vl + 3],
                        "pulse_a": A_LEVELS[al + 3],
                        "reach_impulse": REACH_LEVELS[rl],
                    }
                )
            return {
                "id": dialogue["id"],
                "source": dialogue["source"],
                "split": dialogue["split"],
                "turns": cal_turns,
            }
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return None


def run_calibration(out_path: Path = CALIBRATED_PATH, max_workers: int = 8) -> Dict[str, object]:
    api_key = _load_deepseek_key()
    quotas = {
        "train": (110, 50),  # 160 train
        "val": (28, 12),     # 40 val
        "test": (28, 12),    # 40 test
    }
    splits: Dict[str, List[Dict[str, object]]] = {}
    for split, (nc, nd) in quotas.items():
        pool = load_real_dialogues(split)
        sample = _stratified_sample(pool, nc, nd, seed=17 + len(split))
        results: List[Dict[str, object]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_calibrate_one, d, api_key) for d in sample]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    results.append(res)
        results.sort(key=lambda d: str(d["id"]))
        splits[split] = results
        print(f"[calibrate] {split}: {len(results)}/{len(sample)} calibrated", flush=True)

    # Fit priors STRICTLY on train split only (zero val/test leakage!)
    priors = fit_emotion_da_priors(splits["train"])
    payload = {
        "observer_version": "v4.3",
        "counts": {k: len(v) for k, v in splits.items()},
        "priors": priors,
        "splits": splits,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8")
    return payload


if __name__ == "__main__":
    res = run_calibration()
    print("Calibration done:", res["counts"], "priors:", len(res["priors"]))
