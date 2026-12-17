"""VA-CfC v4 trajectory dataset builder (arc1-arc12 remapped + arc13-arc18 native reflection & unified expression)."""
from __future__ import annotations

import json
import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from v4.state import SLEEP_WINDOW_DEFAULT

ROOT = Path(__file__).resolve().parents[1]
V1_DATA = ROOT / "data" / "trajectories.jsonl"
V4_DATA = ROOT / "v4" / "data" / "trajectories_v4.jsonl"


def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S+08:00")


def _r3(x: float) -> float:
    return round(x, 3)


def _remap_legacy(row: dict) -> dict:
    """Remap a v3.2 trajectory (arc1-arc12) into v4 [v, a, expression_urge, reflection_urge] targets."""
    scen = row["scenario_type"]
    events = [dict(e) for e in row["events"]]
    new_targets: Dict[str, List[Optional[float]]] = {}
    last_event_ts: Optional[datetime] = None
    last_event_type: Optional[str] = None
    busy = False
    for ev in events:
        t = datetime.fromisoformat(ev["ts"])
        if ev["type"] != "probe":
            last_event_ts = t
            last_event_type = ev["type"]
            if ev["type"] == "partner_declared_busy":
                busy = True
            elif ev["type"] in ("partner_reply", "calm_chat_closed", "self_emotional_hook"):
                busy = False
            continue
        ts = ev["ts"]
        tv, ta, tuf, tur = row["targets"][ts]
        dt_min = (t - last_event_ts).total_seconds() / 60.0 if last_event_ts else 0.0
        zone = str(ev.get("zone", ""))

        # Unified expression target: followup positives OR clue-sharing positives
        t_expr = 1.0 if (tuf >= 0.5 or tur >= 0.5) else 0.0

        # Native reflection target consistent with v4 spontaneous reflection semantics
        if busy or last_event_type == "partner_declared_busy":
            t_refl: Optional[float] = 0.0
        elif tur >= 0.5:
            t_refl = 1.0
        elif zone == "clue_mismatch_suppress":
            t_refl = 0.0
        elif dt_min <= 35.0:
            t_refl = 0.0
        elif scen == "arc1_anxious_followup_to_fade":
            t_refl = 1.0 if zone == "faded_disappointed" else None
        elif scen in ("arc2_reply_calms_and_warms", "arc3_warm_excited_recall"):
            t_refl = None
        elif scen == "arc4_ambient_dusk_spark_recall":
            t_refl = 0.0 if dt_min <= 45.0 else None
        elif dt_min >= 90.0:
            t_refl = 1.0
        else:
            t_refl = None

        new_targets[ts] = [tv, ta, t_expr, t_refl]

    return {
        "traj_id": row["traj_id"],
        "scenario_type": scen,
        "split_hint": row["split_hint"],
        "sleep_window_local": row.get("sleep_window_local", list(SLEEP_WINDOW_DEFAULT)),
        "events": events,
        "targets": new_targets,
        "followup_order": list(row.get("followup_order", [])),
        "reflection_order": [],
    }


def _make_new_arcs(seed: int) -> List[dict]:
    rng = random.Random(seed)
    trajs: List[dict] = []
    idx = 1

    # Distinct split pulse offsets so test trajectories never duplicate train event-pulse-zone signatures
    split_specs = [
        ("arc13_spontaneous_reflection_calm", [("train", 20), ("val", 5), ("test", 5)]),
        ("arc14_reflection_to_expression", [("train", 20), ("val", 5), ("test", 5)]),
        ("arc15_reflection_low_energy_silent", [("train", 16), ("val", 4), ("test", 4)]),
        ("arc16_hook_and_reflection_coexist", [("train", 16), ("val", 4), ("test", 4)]),
        ("arc17_cooldown_and_interrupt_suppress", [("train", 16), ("val", 4), ("test", 4)]),
        ("arc18_reflection_delayed_expression", [("train", 16), ("val", 4), ("test", 4)]),
    ]

    for scen, splits in split_specs:
        for sp, count in splits:
            for k in range(count):
                tid = f"VA4-{idx:03d}"
                idx += 1
                day = 1 + (idx % 26)
                hour = rng.choice([9, 10, 11, 13, 14, 15, 16, 18, 19])
                minute = rng.randint(0, 55)
                t0 = datetime(2026, 12, day, hour, minute, 0)
                events: List[dict] = []
                targets: Dict[str, List[Optional[float]]] = {}
                r_order: List[str] = []

                if scen == "arc13_spontaneous_reflection_calm":
                    # Quiet alone time after calm chat or warm/relieving reply -> spontaneous reflection (zero clue) -> calm pulse -> cooldown
                    if k % 3 == 0:
                        p0v = _r3(rng.uniform(-0.04, 0.20))
                        p0a = _r3(rng.uniform(-0.10, 0.08))
                        events.append({"ts": _fmt(t0), "type": "calm_chat_closed", "pulse_v": p0v, "pulse_a": p0a})
                    elif k % 3 == 1:
                        p0v = _r3(rng.uniform(0.18, 0.55))
                        p0a = _r3(rng.uniform(-0.42, -0.08))
                        events.append({"ts": _fmt(t0), "type": "partner_reply", "pulse_v": p0v, "pulse_a": p0a})
                    else:
                        t_hook = t0 - timedelta(minutes=rng.randint(15, 35))
                        events.append({"ts": _fmt(t_hook), "type": "self_emotional_hook", "pulse_v": _r3(rng.uniform(-0.28, -0.14)), "pulse_a": _r3(rng.uniform(0.35, 0.58))})
                        p0v = _r3(rng.uniform(0.28, 0.55))
                        p0a = _r3(rng.uniform(-0.42, -0.18))
                        events.append({"ts": _fmt(t0), "type": "partner_reply", "pulse_v": p0v, "pulse_a": p0a})

                    t_early = t0 + timedelta(minutes=rng.randint(10, 22))
                    events.append({"ts": _fmt(t_early), "type": "probe", "zone": "spont_early"})
                    targets[_fmt(t_early)] = [_r3(p0v * 0.72), _r3(p0a * 0.70), 0.0, 0.0]

                    t_trig = t0 + timedelta(minutes=rng.randint(60, 210))
                    events.append({"ts": _fmt(t_trig), "type": "probe", "zone": "spont_reflect_due"})
                    targets[_fmt(t_trig)] = [_r3(p0v * 0.30), _r3(max(-0.12, p0a * 0.35)), 0.0, 1.0]

                    rv = _r3(rng.uniform(-0.08, 0.14))
                    ra = _r3(rng.uniform(-0.12, 0.06))
                    events.append({"ts": _fmt(t_trig), "type": "reflected", "pulse_v": rv, "pulse_a": ra, "clue_id": None, "clue_urgency": 0.0})

                    t_cool = t_trig + timedelta(minutes=rng.randint(8, 22))
                    events.append({"ts": _fmt(t_cool), "type": "probe", "zone": "post_reflect_calm_cool"})
                    targets[_fmt(t_cool)] = [_r3(rv * 0.8), _r3(ra * 0.8), 0.0, 0.0]

                    t_next = t_trig + timedelta(minutes=rng.randint(75, 190))
                    events.append({"ts": _fmt(t_next), "type": "probe", "zone": "spont_second_due"})
                    targets[_fmt(t_next)] = [_r3(rv * 0.3), _r3(ra * 0.4), 0.0, 1.0]
                    r_order = [_fmt(t_early), _fmt(t_trig), _fmt(t_cool)]

                elif scen == "arc14_reflection_to_expression":
                    # Quiet alone -> reflection -> strong warm/caring pulse (+ optional memory ref) -> expression_urge crosses -> expression_sent -> cooldown
                    p0v = _r3(rng.uniform(0.05, 0.52))
                    p0a = _r3(rng.uniform(-0.40, 0.12))
                    events.append({"ts": _fmt(t0), "type": "partner_reply", "pulse_v": p0v, "pulse_a": p0a})

                    t_early = t0 + timedelta(minutes=rng.randint(8, 20))
                    events.append({"ts": _fmt(t_early), "type": "probe", "zone": "refl_expr_early"})
                    targets[_fmt(t_early)] = [_r3(p0v * 0.78), _r3(p0a * 0.72), 0.0, 0.0]

                    t_refl = t0 + timedelta(minutes=rng.randint(58, 185))
                    events.append({"ts": _fmt(t_refl), "type": "probe", "zone": "refl_due"})
                    targets[_fmt(t_refl)] = [_r3(p0v * 0.32), _r3(p0a * 0.35), 0.0, 1.0]

                    excited = (k % 2 == 0)
                    rv = _r3(rng.uniform(0.42, 0.78) if excited else rng.uniform(-0.82, -0.28))
                    ra = _r3(rng.uniform(0.32, 0.70))
                    urg = _r3(rng.uniform(0.45, 0.88))
                    cid = f"mem-{tid}" if (k % 3 != 0) else None
                    events.append({
                        "ts": _fmt(t_refl), "type": "reflected",
                        "pulse_v": rv, "pulse_a": ra, "clue_id": cid, "clue_valence": rv, "clue_urgency": urg,
                    })

                    t_expr = t_refl + timedelta(minutes=rng.randint(4, 30))
                    events.append({"ts": _fmt(t_expr), "type": "probe", "zone": "refl_triggers_expression"})
                    targets[_fmt(t_expr)] = [_r3(rv * 0.82), _r3(ra * 0.80), 1.0, 0.0]

                    expects = (k % 3 == 1)
                    events.append({
                        "ts": _fmt(t_expr), "type": "expression_sent",
                        "pulse_v": _r3(rng.uniform(0.05, 0.18)), "pulse_a": _r3(rng.uniform(-0.28, -0.14)),
                        "clue_id": cid, "expectsReply": expects,
                    })

                    t_cool = t_expr + timedelta(minutes=rng.randint(8, 22))
                    events.append({"ts": _fmt(t_cool), "type": "probe", "zone": "post_expression_cool"})
                    targets[_fmt(t_cool)] = [_r3(rv * 0.45), _r3(0.05 if excited else -0.10), 0.0, 0.0]
                    r_order = [_fmt(t_early), _fmt(t_refl), _fmt(t_expr)]

                elif scen == "arc15_reflection_low_energy_silent":
                    # Low-energy / disappointed state -> recovers toward calm -> reflects silently -> cools down -> recovers & reflects again
                    p0v = _r3(rng.uniform(-0.58, -0.26))
                    p0a = _r3(rng.uniform(-0.46, -0.18))
                    events.append({"ts": _fmt(t0), "type": "partner_reply", "pulse_v": p0v, "pulse_a": p0a})

                    t_mid = t0 + timedelta(minutes=rng.randint(25, 42))
                    events.append({"ts": _fmt(t_mid), "type": "probe", "zone": "low_energy_not_yet"})
                    targets[_fmt(t_mid)] = [_r3(p0v * 0.55), _r3(p0a * 0.55), 0.0, 0.0]

                    t_refl = t0 + timedelta(minutes=rng.randint(80, 130))
                    events.append({"ts": _fmt(t_refl), "type": "probe", "zone": "low_energy_reflect_due"})
                    targets[_fmt(t_refl)] = [_r3(p0v * 0.25), _r3(p0a * 0.28), 0.0, 1.0]

                    rv = _r3(rng.uniform(-0.48, -0.18))
                    ra = _r3(rng.uniform(-0.52, -0.22))
                    events.append({
                        "ts": _fmt(t_refl), "type": "reflected",
                        "pulse_v": rv, "pulse_a": ra, "clue_id": None, "clue_urgency": _r3(rng.uniform(0.0, 0.15)),
                    })

                    t_after = t_refl + timedelta(minutes=rng.randint(10, 26))
                    events.append({"ts": _fmt(t_after), "type": "probe", "zone": "low_energy_stays_silent"})
                    targets[_fmt(t_after)] = [_r3(rv * 0.68), _r3(ra * 0.68), 0.0, 0.0]

                    t_recover = t_refl + timedelta(minutes=rng.randint(95, 195))
                    events.append({"ts": _fmt(t_recover), "type": "probe", "zone": "low_energy_recover_second_due"})
                    targets[_fmt(t_recover)] = [_r3(rv * 0.16), _r3(ra * 0.18), 0.0, 1.0]
                    r_order = [_fmt(t_mid), _fmt(t_refl), _fmt(t_after)]

                elif scen == "arc16_hook_and_reflection_coexist":
                    # Waiting for reply (hook) + later reflection -> unified expression_urge rises -> single expression_sent clears both
                    p0v = _r3(rng.uniform(-0.30, -0.12))
                    p0a = _r3(rng.uniform(0.32, 0.56))
                    events.append({"ts": _fmt(t0), "type": "self_emotional_hook", "pulse_v": p0v, "pulse_a": p0a})

                    t_early = t0 + timedelta(minutes=rng.randint(2, 5))
                    events.append({"ts": _fmt(t_early), "type": "probe", "zone": "coexist_too_early"})
                    targets[_fmt(t_early)] = [_r3(p0v * 0.85), _r3(p0a * 0.72), 0.0, 0.0]

                    t_refl = t0 + timedelta(minutes=rng.randint(52, 82))
                    rv = _r3(rng.uniform(-0.36, 0.35))
                    ra = _r3(rng.uniform(0.30, 0.62))
                    events.append({
                        "ts": _fmt(t_refl), "type": "reflected",
                        "pulse_v": rv, "pulse_a": ra, "clue_id": f"co-{tid}", "clue_valence": rv, "clue_urgency": _r3(rng.uniform(0.45, 0.80)),
                    })

                    t_expr = t_refl + timedelta(minutes=rng.randint(4, 15))
                    events.append({"ts": _fmt(t_expr), "type": "probe", "zone": "coexist_unified_expression"})
                    targets[_fmt(t_expr)] = [_r3(rv * 0.8), _r3(ra * 0.8), 1.0, 0.0]

                    events.append({
                        "ts": _fmt(t_expr), "type": "expression_sent",
                        "pulse_v": _r3(rng.uniform(-0.08, 0.12)), "pulse_a": _r3(rng.uniform(-0.28, -0.15)),
                        "clue_id": f"co-{tid}", "expectsReply": False,
                    })

                    t_cool = t_expr + timedelta(minutes=rng.randint(10, 25))
                    events.append({"ts": _fmt(t_cool), "type": "probe", "zone": "coexist_post_send_cool"})
                    targets[_fmt(t_cool)] = [_r3(rv * 0.35), _r3(-0.08), 0.0, 0.0]

                elif scen == "arc17_cooldown_and_interrupt_suppress":
                    # Hard negative scenarios: rapid chat, partner busy, or partner interrupting right after a strong reflection
                    mode = k % 3
                    if mode == 0:
                        # Rapid back-and-forth partner replies -> both urges stay 0
                        p1v, p1a = _r3(rng.uniform(0.10, 0.45)), _r3(rng.uniform(0.05, 0.30))
                        events.append({"ts": _fmt(t0), "type": "partner_reply", "pulse_v": p1v, "pulse_a": p1a})
                        t1 = t0 + timedelta(minutes=rng.randint(3, 10))
                        events.append({"ts": _fmt(t1), "type": "probe", "zone": "active_chat_1"})
                        targets[_fmt(t1)] = [_r3(p1v * 0.85), _r3(p1a * 0.80), 0.0, 0.0]
                        t2 = t1 + timedelta(minutes=rng.randint(4, 12))
                        p2v, p2a = _r3(rng.uniform(0.15, 0.50)), _r3(rng.uniform(-0.10, 0.25))
                        events.append({"ts": _fmt(t2), "type": "partner_reply", "pulse_v": p2v, "pulse_a": p2a})
                        t3 = t2 + timedelta(minutes=rng.randint(6, 18))
                        events.append({"ts": _fmt(t3), "type": "probe", "zone": "active_chat_2"})
                        targets[_fmt(t3)] = [_r3(p2v * 0.85), _r3(p2a * 0.75), 0.0, 0.0]
                    elif mode == 1:
                        # Partner interrupts right after a strong reflection -> both urges drop to 0
                        events.append({"ts": _fmt(t0), "type": "calm_chat_closed", "pulse_v": _r3(rng.uniform(0.0, 0.15)), "pulse_a": 0.0})
                        t1 = t0 + timedelta(minutes=rng.randint(60, 85))
                        events.append({
                            "ts": _fmt(t1), "type": "reflected",
                            "pulse_v": _r3(rng.uniform(0.40, 0.70)), "pulse_a": _r3(rng.uniform(0.40, 0.65)),
                            "clue_id": f"int-{tid}", "clue_urgency": 0.75,
                        })
                        t2 = t1 + timedelta(minutes=rng.randint(3, 10))
                        p2v, p2a = _r3(rng.uniform(0.25, 0.55)), _r3(rng.uniform(-0.20, 0.05))
                        events.append({"ts": _fmt(t2), "type": "partner_reply", "pulse_v": p2v, "pulse_a": p2a})
                        t3 = t2 + timedelta(minutes=rng.randint(5, 18))
                        events.append({"ts": _fmt(t3), "type": "probe", "zone": "interrupted_by_partner"})
                        targets[_fmt(t3)] = [_r3(p2v * 0.85), _r3(p2a * 0.75), 0.0, 0.0]
                    else:
                        # Partner declared busy even after long wait -> stays quiet
                        events.append({"ts": _fmt(t0), "type": "partner_declared_busy", "pulse_v": _r3(rng.uniform(-0.12, 0.02)), "pulse_a": _r3(rng.uniform(-0.55, -0.35))})
                        t1 = t0 + timedelta(minutes=rng.randint(25, 45))
                        events.append({"ts": _fmt(t1), "type": "probe", "zone": "busy_suppress_1"})
                        targets[_fmt(t1)] = [_r3(-0.06), _r3(-0.30), 0.0, 0.0]
                        t2 = t0 + timedelta(minutes=rng.randint(85, 125))
                        events.append({"ts": _fmt(t2), "type": "probe", "zone": "busy_suppress_2"})
                        targets[_fmt(t2)] = [_r3(-0.04), _r3(-0.20), 0.0, 0.0]

                elif scen == "arc18_reflection_delayed_expression":
                    # Reflection with warm/urgent pulse -> delayed 15-35m (still expresses) vs long 4h fade (decays below expression)
                    events.append({"ts": _fmt(t0), "type": "calm_chat_closed", "pulse_v": _r3(rng.uniform(0.05, 0.20)), "pulse_a": _r3(rng.uniform(-0.05, 0.08))})
                    t1 = t0 + timedelta(minutes=rng.randint(58, 85))
                    rv = _r3(rng.uniform(0.40, 0.72))
                    ra = _r3(rng.uniform(0.35, 0.65))
                    urg = _r3(rng.uniform(0.50, 0.85))
                    cid = f"del-{tid}"
                    events.append({
                        "ts": _fmt(t1), "type": "reflected",
                        "pulse_v": rv, "pulse_a": ra, "clue_id": cid, "clue_valence": rv, "clue_urgency": urg,
                    })
                    if k % 2 == 0:
                        # Delayed 15-35m expression still crosses, then cools down after sending
                        t_del = t1 + timedelta(minutes=rng.randint(16, 34))
                        events.append({"ts": _fmt(t_del), "type": "probe", "zone": "delayed_expr_fires"})
                        targets[_fmt(t_del)] = [_r3(rv * 0.72), _r3(ra * 0.68), 1.0, 0.0]
                        events.append({
                            "ts": _fmt(t_del), "type": "expression_sent",
                            "pulse_v": _r3(rng.uniform(0.05, 0.16)), "pulse_a": _r3(rng.uniform(-0.25, -0.12)),
                            "clue_id": cid, "expectsReply": False,
                        })
                        t_cool = t_del + timedelta(minutes=rng.randint(10, 24))
                        events.append({"ts": _fmt(t_cool), "type": "probe", "zone": "delayed_expr_cool"})
                        targets[_fmt(t_cool)] = [_r3(rv * 0.35), _r3(-0.04), 0.0, 0.0]
                    else:
                        # Thought already expressed/consumed silently -> no expression, later reflection rises again
                        t_sil = t1 + timedelta(minutes=rng.randint(12, 24))
                        events.append({"ts": _fmt(t_sil), "type": "probe", "zone": "silent_already_consumed", "expressed": _fmt(t1)})
                        targets[_fmt(t_sil)] = [_r3(rv * 0.75), _r3(ra * 0.70), 0.0, 0.0]
                        t_later = t1 + timedelta(minutes=rng.randint(95, 135))
                        events.append({"ts": _fmt(t_later), "type": "probe", "zone": "silent_later_reflect", "expressed": _fmt(t1)})
                        targets[_fmt(t_later)] = [_r3(rv * 0.30), _r3(ra * 0.25), 0.0, 1.0]

                trajs.append({
                    "traj_id": tid,
                    "scenario_type": scen,
                    "split_hint": sp,
                    "sleep_window_local": list(SLEEP_WINDOW_DEFAULT),
                    "events": events,
                    "targets": targets,
                    "followup_order": [],
                    "reflection_order": r_order,
                })
    return trajs


def build_v4_dataset(seed: int = 20261217) -> List[dict]:
    legacy = [json.loads(line) for line in V1_DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    remapped = [_remap_legacy(row) for row in legacy]
    added = _make_new_arcs(seed=seed)
    return remapped + added


def audit_v4_corpus(trajs: List[dict]) -> dict:
    ids = [t["traj_id"] for t in trajs]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate trajectory IDs")
    for t in trajs:
        evs = t["events"]
        if any(a["ts"] > b["ts"] for a, b in zip(evs, evs[1:])):
            raise ValueError(f"Unsorted events in {t['traj_id']}")
        if {e["ts"] for e in evs if e["type"] == "probe"} != set(t["targets"]):
            raise ValueError(f"Probe/target mismatch in {t['traj_id']}")

    def sig(t: dict) -> tuple:
        return tuple((e["type"], e.get("zone"), e.get("pulse_v"), e.get("pulse_a")) for e in t["events"])

    new_train_sigs = {sig(t) for t in trajs if t["traj_id"].startswith("VA4-") and t["split_hint"] == "train"}
    new_test = [t for t in trajs if t["traj_id"].startswith("VA4-") and t["split_hint"] == "test"]
    return {
        "total": len(trajs),
        "split_counts": dict(Counter(t["split_hint"] for t in trajs)),
        "scenario_counts_by_split": {
            s: dict(Counter(t["split_hint"] for t in trajs if t["scenario_type"] == s))
            for s in sorted({t["scenario_type"] for t in trajs})
        },
        "new_arc_test_signature_overlap": sum(sig(t) in new_train_sigs for t in new_test),
    }


def main() -> None:
    trajs = build_v4_dataset()
    audit = audit_v4_corpus(trajs)
    V4_DATA.parent.mkdir(parents=True, exist_ok=True)
    with V4_DATA.open("w", encoding="utf-8") as f:
        for tr in trajs:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")
    print("Wrote", V4_DATA, json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
