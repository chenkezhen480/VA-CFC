"""Causal fixed scheduling and exponentially decaying linear baselines."""
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "results/baseline_config.json"
FIELDS = ["model", "seed", "traj_id", "ts", "v", "a", "uf", "ur"]


def timestamp(value):
    return datetime.fromisoformat(value)


def samples(trajectories, taus):
    """Yield features using events in recorded order, stopping at each probe."""
    for trajectory in trajectories:
        history = []
        clue_id = None
        expires = None
        delivered = set()
        clue_valence, clue_urgency = 0.25, 0.35
        hook_time = None
        last_sent = None
        for event in trajectory["events"]:
            now = timestamp(event["ts"])
            kind = event["type"]
            if kind == "probe":
                valid = bool(clue_id and str(clue_id).strip() and clue_id not in delivered and (not expires or now <= timestamp(expires)))
                features = [1.0, float(valid)]
                for tau in taus:
                    for group in ("self_emotional_hook", "partner_reply", "self_followup_sent",
                                  "calm_chat_closed", "time_phase_shift", "memory_fragment_spark",
                                  "partner_declared_busy", "clue_handed_off"):
                        relevant = [(time, item) for time, item in history if item["type"] == group]
                        weights = [math.exp(-max(0, (now-time).total_seconds()/60)/tau)
                                   for time, item in relevant]
                        features.extend([sum(weights),
                            sum(w * item.get("pulse_v", 0) for w, (_, item) in zip(weights, relevant)),
                            sum(w * item.get("pulse_a", 0) for w, (_, item) in zip(weights, relevant))])
                if valid:
                    features.extend([clue_valence, clue_urgency])
                else:
                    features.extend([0., 0.])
                age = (now-hook_time).total_seconds()/60 if hook_time else math.inf
                sent_age = (now-last_sent).total_seconds()/60 if last_sent else math.inf
                yield trajectory["traj_id"], event["ts"], features, (valid, age, sent_age)
                continue
            if kind in ("self_emotional_hook", "partner_reply", "calm_chat_closed",
                        "time_phase_shift", "schedule_reminder", "memory_fragment_spark"):
                if "clue_id" in event:
                    clue_id = event["clue_id"] or None
                if "expires_ts" in event:
                    expires = event["expires_ts"] or None
            if event.get("clue_valence") is not None:
                clue_valence = max(-1, min(1, float(event["clue_valence"])))
            if event.get("clue_urgency") is not None:
                clue_urgency = max(0, min(1, float(event["clue_urgency"])))
            if kind == "clue_handed_off":
                handed_id = str(event.get("clue_id") or clue_id or "").strip()
                if handed_id:
                    delivered.add(handed_id)
            if kind == "self_emotional_hook":
                hook_time, last_sent = now, None
            elif kind in ("partner_reply", "calm_chat_closed", "partner_declared_busy"):
                hook_time, last_sent = None, None
            elif kind == "self_followup_sent":
                last_sent = now
            history.append((now, event))


def fixed_scores(state, params):
    valid, age, sent_age = state
    ready = params["min_delay"] <= age <= params["max_delay"] and sent_age >= params["cooldown"]
    recall = valid and params["recall_enabled"]
    return float(ready and not recall), float(recall)


def predict(model_name, trajectories, config=None):
    if config is None:
        config = json.loads(CONFIG.read_text(encoding="utf8"))
    if model_name not in ("fixed", "exponential"):
        raise ValueError(model_name)
    params = config[model_name]
    rows = []
    for tid, ts, x, state in samples(trajectories, params.get("taus", [60])):
        if model_name == "fixed":
            v, a = "", ""
            uf, ur = fixed_scores(state, params)
        else:
            v, a, uf, ur = np.asarray(x) @ np.asarray(params["weights"])
            v, a = np.clip([v, a], -1, 1)
            uf, ur = np.clip([uf, ur], 0, 1)
        rows.append(dict(zip(FIELDS, [model_name, "na", tid, ts, v, a, uf, ur])))
    return rows


def fit_config(train, val):
    def targets(ts):
        return np.asarray([t["targets"][e["ts"]] for t in ts for e in t["events"] if e["type"] == "probe"])
    yt, yv = targets(train), targets(val)
    states = [s[3] for s in samples(train, [60])]
    val_states = [s[3] for s in samples(val, [60])]
    best = None
    for delay in (0, 5, 10, 15, 30):
        for end in (30, 60, 120, 240, 480, 1440):
            for cooldown in (15, 30, 60, 120, 240):
                for recall in (False, True):
                    p = dict(min_delay=delay, max_delay=end, cooldown=cooldown, recall_enabled=recall)
                    loss = np.mean((np.asarray([fixed_scores(s,p) for s in states])-yt[:,2:])**2)
                    if best is None or loss < best[0]:
                        best = loss, p
    fixed = best[1]
    fixed["validation_action_mse"] = float(np.mean((np.asarray([fixed_scores(s,fixed) for s in val_states])-yv[:,2:])**2))
    best = None
    for tau in (15, 60, 240, 1440):
        taus = [tau, tau*4]
        xt = np.asarray([s[2] for s in samples(train, taus)])
        xv = np.asarray([s[2] for s in samples(val, taus)])
        for penalty in (0.01, 0.1, 1., 10.):
            weights = np.linalg.solve(xt.T @ xt + penalty*np.eye(xt.shape[1]), xt.T @ yt)
            pred = xv @ weights
            pred[:,:2] = np.clip(pred[:,:2], -1, 1)
            pred[:,2:] = np.clip(pred[:,2:], 0, 1)
            loss = float(np.mean((pred-yv)**2))
            if best is None or loss < best[0]:
                best = loss, dict(taus=taus, ridge=penalty, weights=weights.tolist(), validation_mse=loss)
    config = dict(fixed=fixed, exponential=best[1],
                  method="Fixed grid minimizes train action MSE; exponential ridge fits train and selects time constants and penalty by validation joint MSE. Times in minutes. Scores clipped to valid ranges. Threshold 0.45. Scores are intrinsic pre-guard predictions. Clue validity follows reference event registration, expiration and delivered IDs.")
    return config


def fit():
    data = [json.loads(line) for line in (ROOT / "data/trajectories.jsonl").read_text(encoding="utf8").splitlines()]
    train = [t for t in data if t["split_hint"] == "train"]
    val = [t for t in data if t["split_hint"] == "val"]
    config = fit_config(train, val)
    CONFIG.write_text(json.dumps(config, indent=2), encoding="utf8")
    test = [t for t in data if t["split_hint"] == "test"]
    with (ROOT / "results/baseline_predictions.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for name in ("fixed", "exponential"):
            writer.writerows(predict(name, test, config))
    print("fixed", config["fixed"], "exponential validation MSE", config["exponential"]["validation_mse"])


if __name__ == "__main__":
    fit()
