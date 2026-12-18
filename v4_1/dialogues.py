"""Generate labelled active conversations and alternative futures after the last turn."""
from datetime import datetime, timedelta
import random

REPLY = "partner_reply"
WAIT = "self_emotional_hook"
KINDS = ("neutral", "turn", "varied", "warm", "cool", "quiet", "await", "busy", "return", "thought", "sent")


class Dialogue:
    def __init__(self, rng, name, kind):
        self.time = datetime(2026, 6, 18, rng.randrange(7, 19), rng.randrange(60))
        self.row = dict(traj_id=name, scenario_type=kind, events=[], targets={})

    def when(self, minutes):
        return (self.time + timedelta(minutes=minutes)).isoformat(timespec="seconds") + "+08:00"

    def event(self, minutes, kind, v, a, **extras):
        self.time += timedelta(minutes=minutes)
        self.row["events"].append(dict(type=kind, ts=self.when(0), pulse_v=v, pulse_a=a, **extras))

    def probe(self, minutes, v, a, expression=0, reflection=0, zone="active"):
        ts = self.when(minutes)
        self.row["events"].append(dict(type="probe", ts=ts, zone=zone))
        self.row["targets"][ts] = [v, a, expression, reflection]


def synthetic(split, repeats, seed, lengths):
    rng = random.Random(seed)
    for i in range(repeats):
        for kind in KINDS:
            d = Dialogue(rng, f"{split}-{kind}-{i}", kind)
            n = rng.randint(*lengths)
            wait_rate = rng.choice([0, .25, .55, .8, 1])
            sign = rng.choice([-1, 1])
            v = a = 0
            for k in range(n):
                event = WAIT if rng.random() < wait_rate else REPLY
                if rng.random() < .06:
                    event = "schedule_reminder"
                pv, pa = rng.uniform(-.64, .64), rng.uniform(-.52, .62)
                if kind == "neutral":
                    pv = pa = 0
                elif kind == "turn":
                    pv = sign * (1 if k < n // 2 else -1) * rng.uniform(.34, .63)
                elif kind in ("warm", "cool"):
                    pv = (1 if kind == "warm" else -1) * rng.uniform(.16, .59)
                elif kind != "varied":
                    pv, pa = rng.uniform(-.13, .16), rng.uniform(-.12, .16)
                if k == n - 1:
                    if kind in ("quiet", "thought"):
                        event = REPLY
                    elif kind in ("await", "return", "sent"):
                        event = WAIT
                        pv, pa = rng.uniform(-.24, .48), rng.uniform(-.1, .55)
                    elif kind == "busy":
                        event, pv, pa = "partner_declared_busy", -.03, -.27
                d.event(rng.uniform(.3, 4), event, pv, pa)
                # Annotate a partial affect carry-over, with stronger influence from the current turn.
                alpha = .72 if k else .87
                v, a = alpha * pv + (1 - alpha) * v, alpha * pa + (1 - alpha) * a
                d.probe(0, v, a)

            if kind in ("quiet", "thought"):
                d.probe(rng.randint(5, 14), .86*v, .75*a - .02, zone="recent")
                d.probe(rng.randint(29, 42), .68*v - .03, .55*a - .08, zone="lull")
                d.probe(rng.randint(95, 155), .32*v - .085, .24*a - .18, 0, 1, "bored")
                if kind == "thought":
                    spark = i % 2 == 0
                    v, a = (.54, .46) if spark else (.04, -.18)
                    d.event(160, "reflected", v, a, clue_urgency=.67 if spark else .15)
                    d.probe(16, .8*v, .8*a, int(spark), 0, "idea")
            elif kind in ("await", "return", "sent"):
                d.probe(rng.randint(1, 4), .95*v, .9*a, zone="recent")
                d.probe(rng.randint(26, 46), .64*v - .18, .58*a + .12, 1, 0, "missed")
                if kind == "return":
                    d.event(50, REPLY, .55, .23)
                    d.probe(1, .36 + .12*v, .2, zone="reconnect")
                elif kind == "sent":
                    d.event(50, "self_followup_sent", -.06, -.12, expectsReply=False)
                    d.probe(10, -.13 + .23*v, -.05, zone="cooldown")
                else:
                    d.probe(rng.randint(110, 160), .27*v - .3, .24*a - .1, 0, 1, "unanswered")
                    d.probe(240, .12*v - .26, -.22, 0, 1, "faded")
            elif kind == "busy":
                d.probe(35, -.03, -.2, zone="busy")
                d.probe(132, -.02, -.12, 0, None, "busy")
            yield d.row


def calibration(seed, count):
    """Probe the old model around urgent waits, thought expiry and spontaneous sharing."""
    rng = random.Random(seed)
    for i in range(count):
        d = Dialogue(rng, f"timing-{seed}-{i}", "initiative")
        if i % 4 == 0:
            d.event(0, WAIT, rng.uniform(-.27, -.18), rng.uniform(.48, .61))
            for minute in range(7, 21):
                d.probe(minute, 0, 0)
        elif i % 4 == 1:
            d.event(0, WAIT, -.22, .55)
            d.event(rng.uniform(40, 85), "reflected", rng.uniform(-.9, -.32),
                    rng.uniform(.21, .55), clue_urgency=rng.uniform(.3, .8))
            for minute in (0, 5, 15):
                d.probe(minute, 0, 0)
                d.row["events"][-1]["expressed"] = d.when(0)
        else:
            d.event(0, REPLY, rng.uniform(.32, .54), rng.uniform(-.45, -.2))
            memory = {}
            if i % 4 == 3:
                memory = dict(clue_id="story", clue_valence=rng.uniform(-.32, .46),
                              clue_urgency=rng.uniform(.12, .85))
            d.event(rng.uniform(110, 220), "reflected", rng.uniform(.34, .74),
                    rng.uniform(.32, .78), **memory)
            for minute in (0, 2, 10, 25):
                d.probe(minute, 0, 0)
        yield d.row
