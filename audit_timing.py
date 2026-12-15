"""Diagnostic simulation of factory follow-up timing, with no ground truth."""
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from reference.dsh_semantic_va_cfc_pure import PurePythonVACfCEngineV3

RESULTS = Path("results")
WEIGHTS = Path("data/factory.json")
ZONE = timezone(timedelta(hours=8))


def hook(engine, start):
    engine.on_event({"ts": start.isoformat(), "type": "self_emotional_hook",
                     "pulse_v": -0.22, "pulse_a": 0.55})


def raw_followup(engine, now):
    # No clue is registered in this experiment. Match probe's unrounded threshold.
    dt = max(0.0, (now - datetime.fromisoformat(engine.last_event_ts)).total_seconds() / 3600)
    feat = engine._raw_feat(now, 0, 0, 0, 0, 0, 0)
    return engine._step_net(feat, engine.h, dt)[2]


def simulate(hour, mode):
    start = datetime(2026, 11, 19, hour, tzinfo=ZONE)
    engine = PurePythonVACfCEngineV3(WEIGHTS)
    hook(engine, start)
    fires = []
    pending = None
    for second in range(3 * 3600 + 1):
        now = start + timedelta(seconds=second)
        if pending is not None and now >= pending:
            # The simulated acknowledgement clears the unanswered-hook flag.
            event = {"ts": now.isoformat(), "type": "self_followup_sent"}
            if mode == "closed":
                event["expectsReply"] = False
            engine.on_event(event)
            pending = None
        p = engine.probe(now.isoformat())
        if p["action"] == "followup" and pending is None:
            fires.append(second)
            if mode != "no_feedback":
                pending = now + timedelta(seconds=5)
    no_sent = PurePythonVACfCEngineV3(WEIGHTS)
    hook(no_sent, start)
    later = []
    for hours in (6, 24, 48, 72):
        now = start + timedelta(hours=hours)
        p = no_sent.probe(now.isoformat())
        uf = raw_followup(no_sent, now)
        later.append({"hours": hours, "ts": now.isoformat(), "uf": uf,
                      "pre_guard": uf >= no_sent.thr_followup,
                      "post_guard": p["action"] == "followup", "blocked_by": p["blocked_by"]})
    return {"mode": mode, "start": start.isoformat(), "first_latency_seconds": fires[0] if fires else None,
            "count_3h": len(fires), "count_first_30min": sum(s <= 1800 for s in fires),
            "fire_times": [(start + timedelta(seconds=s)).isoformat() for s in fires],
            "no_sent_probes": later}


def summarize_no_feedback(row):
    times = [datetime.fromisoformat(t) for t in row.pop("fire_times")]
    windows = []
    for time in times:
        if windows and time == windows[-1][1] + timedelta(seconds=1):
            windows[-1][1] = time
        else:
            windows.append([time, time])
    row["active_seconds_3h"] = row.pop("count_3h")
    row["active_seconds_first_30min"] = row.pop("count_first_30min")
    row["active_window_count"] = len(windows)
    row["active_windows_inclusive"] = [[a.isoformat(), b.isoformat()] for a, b in windows]
    return row


def main():
    RESULTS.mkdir(exist_ok=True)
    rows = [simulate(hour, mode) for mode in ("original", "closed", "no_feedback") for hour in range(8, 21)]
    rows = [summarize_no_feedback(row) if row["mode"] == "no_feedback" else row for row in rows]
    report = {"description": "One hook at each hour, 1-second probes for 3 hours. "
              "Original acknowledges after 5 seconds with expectsReply absent. Closed sets it false. "
              "No feedback measures eligible seconds and inclusive windows, without a sent event. "
              "No partner replies. Independent no-sent probes retain the original hook. "
              "Diagnostic only, without ground truth.", "runs": rows}
    (RESULTS / "timing.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in rows:
        print(row["mode"], row["start"], row["first_latency_seconds"],
              row.get("count_3h", row.get("active_seconds_3h")))


if __name__ == "__main__":
    main()
