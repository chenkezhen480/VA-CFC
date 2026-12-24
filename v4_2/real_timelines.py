"""Extract anonymized real 1-on-1 human chat timing skeletons from public WhatsApp dyads.

Outputs ONLY relative inter-turn gaps, inter-session quiet gaps, local start hours,
and unanswered follow-up run lengths. Zero text, hashes, or absolute timestamps are kept.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

DEFAULT_OUT = Path(__file__).resolve().parent / "data" / "dyad_skeletons.json"


def _load_rows(path: Path) -> List[tuple]:
    d = json.loads(path.read_text(encoding="utf8"))
    msgs = d["messages"]
    if isinstance(msgs, dict) and "date" in msgs:
        n = len(msgs["date"])
        rows = [
            (msgs["date"][str(i)], msgs["user"][str(i)], msgs["message_type"][str(i)])
            for i in range(n)
        ]
    else:
        rows = [(v["date"], v["user"], v["message_type"]) for v in msgs.values()]
    rows = [r for r in rows if r[2] != 10 and r[0] is not None]
    rows.sort(key=lambda x: x[0])
    return rows


def _extract_dyad(path: Path, dyad_id: str, max_sessions: int = 80) -> Dict[str, object]:
    rows = _load_rows(path)
    turns = []
    for ts, u, _ in rows:
        if turns and turns[-1]["u"] == u and (ts - turns[-1]["end"]) <= 120_000:
            turns[-1]["end"] = ts
        else:
            turns.append({"start": ts, "end": ts, "u": u})

    sessions: List[Dict[str, object]] = []
    cur_gaps: List[float] = []
    cur_same_sender_gaps: List[float] = []
    cur_start_hour = 12
    if turns:
        cur_start_hour = datetime.fromtimestamp(turns[0]["start"] / 1000.0, tz=timezone.utc).hour

    followup_runs: List[int] = []
    run = 0

    for prev, cur in zip(turns, turns[1:]):
        gap_min = (cur["start"] - prev["end"]) / 60_000.0
        if gap_min < 0:
            continue
        same = cur["u"] == prev["u"]
        if same:
            run += 1
        elif run > 0:
            followup_runs.append(run)
            run = 0

        if gap_min > 30.0:
            if len(cur_gaps) >= 2:
                sessions.append({
                    "start_hour": cur_start_hour,
                    "turn_gaps_min": [round(g, 2) for g in cur_gaps[:48]],
                    "quiet_after_min": round(min(gap_min, 48 * 60.0), 1),
                    "had_same_sender_followup": bool(cur_same_sender_gaps),
                })
            cur_gaps = []
            cur_same_sender_gaps = []
            cur_start_hour = datetime.fromtimestamp(cur["start"] / 1000.0, tz=timezone.utc).hour
        else:
            cur_gaps.append(max(0.2, gap_min))
            if same and gap_min >= 2.0:
                cur_same_sender_gaps.append(round(gap_min, 2))

    # Evenly subsample sessions across the dyad's span so the file stays compact & balanced
    if len(sessions) > max_sessions:
        step = len(sessions) / max_sessions
        sessions = [sessions[int(i * step)] for i in range(max_sessions)]

    return {
        "dyad_id": dyad_id,
        "total_turns": len(turns),
        "sessions": sessions,
        "followup_run_hist": {
            "1": sum(r == 1 for r in followup_runs),
            "2": sum(r == 2 for r in followup_runs),
            "3plus": sum(r >= 3 for r in followup_runs),
        },
    }


def extract_dyad_skeletons(input_files: List[Path], out_path: Path = DEFAULT_OUT) -> Dict[str, object]:
    dyads = []
    for idx, fp in enumerate(sorted(input_files)):
        entry = _extract_dyad(fp, f"dyad-{idx + 1:02d}")
        if entry["sessions"]:
            dyads.append(entry)

    # Sort deterministically by total_turns descending, then interleave into train/val/test
    # so all 3 splits span short, medium, and long real dyads with zero dyad overlap.
    dyads.sort(key=lambda d: int(d["total_turns"]), reverse=True)
    splits: Dict[str, List[Dict[str, object]]] = {"train": [], "val": [], "test": []}
    for i, d in enumerate(dyads):
        if i % 5 == 1 and len(splits["val"]) < 3:
            splits["val"].append(d)
        elif i % 5 == 3 and len(splits["test"]) < 3:
            splits["test"].append(d)
        else:
            splits["train"].append(d)
    # Guarantee at least 3 in val and 3 in test
    while len(splits["val"]) < 3 and len(splits["train"]) > 8:
        splits["val"].append(splits["train"].pop())
    while len(splits["test"]) < 3 and len(splits["train"]) > 8:
        splits["test"].append(splits["train"].pop())

    payload = {
        "source": {
            "whatsapp_1on1": "Figshare 19785193 (Seufert et al., IEEE Access 2023, CC BY 4.0), 14 anonymized 1-on-1 dyads",
            "chinese_sms_priors": "NUS Chinese SMS Corpus (smsCorpus_zh_2015.03.09.xml, 31,465 msgs / 8,427 timestamped)",
            "privacy": "Zero message text, zero user hashes, zero absolute dates; relative timing gaps only.",
        },
        "splits": splits,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8", newline="\n")
    return payload


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m v4_2.real_timelines <dir_or_json_files...>")
    files: List[Path] = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.is_dir():
            files.extend(sorted(p.glob("*.json")))
        elif p.is_file():
            files.append(p)
    result = extract_dyad_skeletons(files)
    counts = {k: len(v) for k, v in result["splits"].items()}
    print("Wrote", DEFAULT_OUT, "splits:", counts)
