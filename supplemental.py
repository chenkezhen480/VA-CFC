"""Refit non-recurrent baselines per scenario and compare common replay guards."""
import json
import statistics

import baselines
from evaluate import DATA, RESULTS, load_predictions, score
from learned import MODELS, SEEDS
from reference.train_va_cfc_v3_2 import AffectStateV3


def replay_guards(test):
    guards = {}
    for trajectory in test:
        state = AffectStateV3(trajectory["sleep_window_local"])
        for event in trajectory["events"]:
            if event["type"] != "probe":
                state.apply_real_event(event)
                continue
            key = trajectory["traj_id"], event["ts"]
            _, _, guards[key] = state.peek_probe(
                event["ts"], event.get("minutes_to_alarm"),
                event.get("clue_expires_ts"), event.get("alarm_running", False))
    return guards


def apply_guards(prediction, flags, weights):
    allowed = not (flags["in_sleep"] or flags["alarm_in_progress"] or flags["near_alarm"])
    follow = (allowed and not flags["partner_busy_active"] and flags["unanswered_hook_active"]
              and prediction[2] >= weights["thr_followup"])
    recall = (allowed and not follow and flags["has_valid_clue"]
              and prediction[3] >= weights["thr_recall"])
    return [*prediction[:2], int(follow), int(recall)]


def average(scores):
    return {key: statistics.mean(s[key] for s in scores) if scores[0][key] is not None else None
            for key in ("va_mae", "followup_f1", "recall_f1")}


def run():
    corpus = [json.loads(line) for line in (DATA / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()]
    weights = json.loads((DATA / "factory.json").read_text(encoding="utf-8"))
    test = [t for t in corpus if t["split_hint"] == "test"]
    targets = {(t["traj_id"], ts): y for t in test for ts, y in t["targets"].items()}
    guards = replay_guards(test)
    predictions = load_predictions([RESULTS / "generalization_predictions.csv"], targets)
    models = {name: [predictions[name, str(seed)] for seed in SEEDS] for name in MODELS}
    simple = {name: {} for name in ("fixed", "exponential")}
    support = {}
    for scenario in sorted({t["scenario_type"] for t in corpus}):
        train = [t for t in corpus if t["split_hint"] == "train" and t["scenario_type"] != scenario]
        val = [t for t in corpus if t["split_hint"] == "val" and t["scenario_type"] != scenario]
        held = [t for t in test if t["scenario_type"] == scenario]
        config = baselines.fit_config(train, val)
        for name, rows in simple.items():
            for row in baselines.predict(name, held, config):
                key = row["traj_id"], row["ts"]
                if key in rows:
                    raise ValueError(f"Duplicate held-out prediction {key}")
                rows[key] = [float(row[c]) if row[c] != "" else None for c in ("v", "a", "uf", "ur")]
        keys = [(t["traj_id"], ts) for t in held for ts in t["targets"]]
        support[scenario.split("_")[0]] = {
            "testFollowupPositives": sum(int(targets[k][2]) for k in keys),
            "testRecallPositives": sum(int(targets[k][3]) for k in keys),
            "trainFollowupPositivesRemaining": sum(int(y[2]) for t in train for y in t["targets"].values()),
            "trainRankSequencesRemaining": sum(len(t["followup_order"]) == 4 for t in train),
            "vaFollowupHitsBySeed": [sum(targets[k][2] and p[k][2] >= .45 for k in keys) for p in models["va_cfc"]],
            "vaRecallHitsBySeed": [sum(targets[k][3] and p[k][3] >= .45 for k in keys) for p in models["va_cfc"]],
        }
    models.update({name: [p] for name, p in simple.items()})
    summary = {}
    for name, group in models.items():
        if any(p.keys() != targets.keys() for p in group):
            raise ValueError(f"Incomplete probe coverage for {name}")
        gated = [{k: apply_guards(v, guards[k], weights) for k, v in p.items()} for p in group]
        summary[name] = {"raw": average([score(p, targets) for p in group]),
                         "guarded": average([score(p, targets) for p in gated])}
    return {"source": "4f972d7", "heldOut": summary, "support": support}


if __name__ == "__main__":
    (RESULTS / "supplemental.json").write_text(json.dumps(run(), indent=2, allow_nan=False), encoding="utf-8")
