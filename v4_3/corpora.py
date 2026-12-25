"""Ingest open-licensed real multi-turn dialogue corpora (CPED + DailyDialog) for VA-CfC v4.3.

Sources:
  - CPED (Chinese Personalized and Emotional Dialogue, Apache 2.0): scutcyr/CPED CSV splits
  - DailyDialog (Li et al., IJCNLP 2017): DeepPavlov/daily_dialog HuggingFace rows API

Preserves strict source train/val/test split isolation (zero speaker/dialogue leakage).
"""
from __future__ import annotations

import csv
import io
import json
import random
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE_DIR = ROOT / "tmp" / "corpora_cache"
REAL_DIALOGUES_PATH = HERE / "data" / "real_dialogues.json"
CALIBRATED_PATH = HERE / "data" / "calibrated_dialogues.json"

CPED_URLS = {
    "train": "https://raw.githubusercontent.com/scutcyr/CPED/main/data/CPED/train_split.csv",
    "val": "https://raw.githubusercontent.com/scutcyr/CPED/main/data/CPED/valid_split.csv",
    "test": "https://raw.githubusercontent.com/scutcyr/CPED/main/data/CPED/test_split.csv",
}

DAILYDIALOG_ZIP_URLS = {
    "train": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/train.zip",
    "val": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/validation.zip",
    "test": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/test.zip",
}

DD_ACT_MAP = {"1": "inform", "2": "question", "3": "directive", "4": "commissive"}
DD_EMO_MAP = {
    "0": "no emotion",
    "1": "anger",
    "2": "disgust",
    "3": "fear",
    "4": "happiness",
    "5": "sadness",
    "6": "surprise",
}


def _clean_text(text: str, limit: int = 120) -> str:
    clean = " ".join(str(text or "").split()).strip()
    return clean[:limit]


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def normalize_cped_rows(
    rows: Iterable[Dict[str, str]],
    split: str,
    min_turns: int = 4,
    max_turns: int = 16,
    max_dialogues: Optional[int] = None,
    seed: int = 17,
) -> List[Dict[str, object]]:
    """Group CPED utterance rows into clean 2-speaker multi-turn dialogues."""
    by_id: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        did = str(row.get("Dialogue_ID") or "").strip()
        utt = _clean_text(row.get("Utterance") or "")
        spk = str(row.get("Speaker") or "").strip()
        if not did or not utt or not spk:
            continue
        by_id[did].append(
            {
                "speaker": spk,
                "emotion": str(row.get("Emotion") or "neutral").strip().lower(),
                "da": str(row.get("DA") or "other").strip().lower(),
                "sentiment": str(row.get("Sentiment") or "neutral").strip().lower(),
                "text": utt,
            }
        )

    dialogues: List[Dict[str, object]] = []
    for did, turns in by_id.items():
        speakers = {t["speaker"] for t in turns}
        if len(speakers) != 2 or len(turns) < min_turns:
            continue
        # Merge consecutive turns by the same speaker to match 1-on-1 chat alternation
        merged: List[Dict[str, str]] = []
        for t in turns:
            if merged and merged[-1]["speaker"] == t["speaker"]:
                merged[-1]["text"] = _clean_text(merged[-1]["text"] + " " + t["text"], 140)
                merged[-1]["emotion"] = t["emotion"]
                merged[-1]["da"] = t["da"]
                merged[-1]["sentiment"] = t["sentiment"]
            else:
                merged.append(dict(t))
        if len(merged) < min_turns:
            continue
        dialogues.append(
            {
                "id": f"cped:{did}",
                "source": "cped",
                "split": split,
                "turns": merged[:max_turns],
            }
        )

    dialogues.sort(key=lambda d: str(d["id"]))
    if max_dialogues is not None and len(dialogues) > max_dialogues:
        rng = random.Random(seed)
        # Stratify by final emotion so rare negative/warm arcs stay well represented
        buckets: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for d in dialogues:
            last_em = str(d["turns"][-1]["emotion"])  # type: ignore[index]
            buckets[last_em].append(d)
        picked: List[Dict[str, object]] = []
        keys = sorted(buckets.keys())
        for k in keys:
            rng.shuffle(buckets[k])
        idx = 0
        while len(picked) < max_dialogues:
            progressed = False
            for k in keys:
                if idx < len(buckets[k]):
                    picked.append(buckets[k][idx])
                    progressed = True
                    if len(picked) >= max_dialogues:
                        break
            if not progressed:
                break
            idx += 1
        dialogues = picked
    return dialogues


def normalize_dailydialog_rows(
    rows: Sequence[Dict[str, object]],
    split: str,
    min_turns: int = 4,
    max_turns: int = 16,
    max_dialogues: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Reconstruct full multi-turn DailyDialog conversations from prefix rows."""
    dialogues: List[Dict[str, object]] = []
    cur_turns: List[Dict[str, str]] = []
    cur_prefix: List[str] = []
    seq_idx = 0

    def flush() -> None:
        nonlocal seq_idx
        if len(cur_turns) >= min_turns:
            seq_idx += 1
            dialogues.append(
                {
                    "id": f"dd:{split}:{seq_idx:04d}",
                    "source": "dailydialog",
                    "split": split,
                    "turns": cur_turns[:max_turns],
                }
            )

    for row in rows:
        raw_dialog = row.get("dialog")
        if not isinstance(raw_dialog, list) or not raw_dialog:
            continue
        texts = [_clean_text(str(u), 140) for u in raw_dialog if _clean_text(str(u), 140)]
        if not texts:
            continue
        emo = str(row.get("emotion_label_text") or "no emotion").strip().lower()
        da = str(row.get("act_label_text") or "inform").strip().lower()
        if cur_prefix and len(texts) == len(cur_prefix) + 1 and texts[:-1] == cur_prefix:
            spk = "A" if (len(texts) - 1) % 2 == 0 else "B"
            cur_turns.append({"speaker": spk, "emotion": emo, "da": da, "text": texts[-1]})
            cur_prefix = texts
        else:
            flush()
            cur_turns = []
            for i, txt in enumerate(texts):
                spk = "A" if i % 2 == 0 else "B"
                is_last = i == len(texts) - 1
                cur_turns.append(
                    {
                        "speaker": spk,
                        "emotion": emo if is_last else "no emotion",
                        "da": da if is_last else "inform",
                        "text": txt,
                    }
                )
            cur_prefix = texts
    flush()

    if max_dialogues is not None and len(dialogues) > max_dialogues:
        dialogues = dialogues[:max_dialogues]
    return dialogues


def fit_emotion_da_priors(calibrated_dialogues: Sequence[Dict[str, object]]) -> Dict[str, List[float]]:
    """Aggregate calibrated (pulse_v, pulse_a, reach_impulse) by emotion|da, emotion, and da."""
    buckets: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    for d in calibrated_dialogues:
        for t in d.get("turns", []):  # type: ignore[attr-defined]
            pv = t.get("pulse_v")
            pa = t.get("pulse_a")
            rc = t.get("reach_impulse")
            if pv is None or pa is None or rc is None:
                continue
            emo = str(t.get("emotion") or "neutral").strip().lower()
            da = str(t.get("da") or "other").strip().lower()
            triple = (_clamp(float(pv), -1.0, 1.0), _clamp(float(pa), -1.0, 1.0), _clamp(float(rc), 0.0, 1.0))
            buckets[f"{emo}|{da}"].append(triple)
            buckets[f"{emo}|*"].append(triple)
            buckets[f"*|{da}"].append(triple)

    priors: Dict[str, List[float]] = {}
    for key, vals in sorted(buckets.items()):
        n = len(vals)
        priors[key] = [
            round(sum(v[0] for v in vals) / n, 4),
            round(sum(v[1] for v in vals) / n, 4),
            round(sum(v[2] for v in vals) / n, 4),
        ]
    return priors


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "va-cfc-v43-ingest"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def _fetch_dailydialog_zip(split: str, max_dialogues: int, seed: int = 17) -> List[Dict[str, object]]:
    zip_path = _download_file(DAILYDIALOG_ZIP_URLS[split], CACHE_DIR / f"dailydialog_{split}.zip")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        txt_name = next(n for n in names if n.endswith(".txt") and "act" not in n and "emotion" not in n)
        act_name = next(n for n in names if "act" in n and n.endswith(".txt"))
        emo_name = next(n for n in names if "emotion" in n and n.endswith(".txt"))
        dlg_lines = zf.read(txt_name).decode("utf-8", errors="replace").splitlines()
        act_lines = zf.read(act_name).decode("utf-8", errors="replace").splitlines()
        emo_lines = zf.read(emo_name).decode("utf-8", errors="replace").splitlines()

    dialogues: List[Dict[str, object]] = []
    for idx, (dline, aline, eline) in enumerate(zip(dlg_lines, act_lines, emo_lines)):
        utts = [_clean_text(u, 140) for u in dline.split("__eou__") if _clean_text(u, 140)]
        acts = aline.strip().split()
        emos = eline.strip().split()
        n = min(len(utts), len(acts), len(emos))
        if n < 4:
            continue
        turns = []
        for i in range(min(n, 14)):
            turns.append(
                {
                    "speaker": "A" if i % 2 == 0 else "B",
                    "emotion": DD_EMO_MAP.get(emos[i], "no emotion"),
                    "da": DD_ACT_MAP.get(acts[i], "inform"),
                    "text": utts[i],
                }
            )
        dialogues.append(
            {
                "id": f"dd:{split}:{idx:05d}",
                "source": "dailydialog",
                "split": split,
                "turns": turns,
            }
        )

    if len(dialogues) > max_dialogues:
        rng = random.Random(seed)
        buckets: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for d in dialogues:
            last_em = str(d["turns"][-1]["emotion"])  # type: ignore[index]
            buckets[last_em].append(d)
        keys = sorted(buckets.keys())
        for k in keys:
            rng.shuffle(buckets[k])
        picked: List[Dict[str, object]] = []
        i = 0
        while len(picked) < max_dialogues:
            progressed = False
            for k in keys:
                if i < len(buckets[k]):
                    picked.append(buckets[k][i])
                    progressed = True
                    if len(picked) >= max_dialogues:
                        break
            if not progressed:
                break
            i += 1
        dialogues = picked
    return dialogues


def ingest_real_corpora(out_path: Path = REAL_DIALOGUES_PATH) -> Dict[str, object]:
    """Download CPED & DailyDialog splits and write compact split-isolated real_dialogues.json."""
    cped_caps = {"train": 900, "val": 200, "test": 250}
    dd_dlg_caps = {"train": 400, "val": 100, "test": 100}

    splits: Dict[str, List[Dict[str, object]]] = {}
    for split in ("train", "val", "test"):
        csv_path = _download_file(CPED_URLS[split], CACHE_DIR / f"cped_{split}.csv")
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            cped_rows = list(csv.DictReader(fh))
        cped_dlgs = normalize_cped_rows(
            cped_rows, split=split, min_turns=4, max_turns=14, max_dialogues=cped_caps[split], seed=17
        )
        dd_dlgs = _fetch_dailydialog_zip(split, max_dialogues=dd_dlg_caps[split], seed=17)
        splits[split] = cped_dlgs + dd_dlgs

    payload = {
        "sources": {
            "cped": "scutcyr/CPED (Chinese Personalized and Emotional Dialogue, Apache 2.0)",
            "dailydialog": "roskoN/dailydialog (Li et al., IJCNLP 2017)",
        },
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8")
    return payload


_REAL_CACHE: Optional[Dict[str, object]] = None
_CAL_CACHE: Optional[Dict[str, object]] = None


def load_real_dialogues(split: str) -> List[Dict[str, object]]:
    global _REAL_CACHE
    if _REAL_CACHE is None:
        _REAL_CACHE = json.loads(REAL_DIALOGUES_PATH.read_text(encoding="utf8"))
    return list(_REAL_CACHE["splits"][split])  # type: ignore[index]


def load_calibrated_dialogues(split: str) -> Tuple[List[Dict[str, object]], Dict[str, List[float]]]:
    global _CAL_CACHE
    if _CAL_CACHE is None:
        _CAL_CACHE = json.loads(CALIBRATED_PATH.read_text(encoding="utf8"))
    return list(_CAL_CACHE["splits"][split]), dict(_CAL_CACHE["priors"])  # type: ignore[index]


if __name__ == "__main__":
    result = ingest_real_corpora()
    print("Ingested real dialogues:", result["counts"])
