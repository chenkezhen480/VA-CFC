"""Score exported weights, with no updates or validation-based selection here."""
import json
from collections import defaultdict
from statistics import mean

import numpy as np
import torch

from reference.dsh_semantic_va_cfc_pure import PurePythonSemanticVAHead
from v4.evaluate import score_predictions
from v4.model import pack_v4
from v4.state import PurePythonVACfCEngineV4
from . import temporal, voices
from .dialogues import synthetic


def errors(pred, labels):
    p, y = np.array(pred), np.array(labels)
    v, a = np.abs(p[:, :2] - y[:, :2]).mean(axis=0)
    return dict(n=len(p), v_mae=round(float(v), 4), a_mae=round(float(a), 4),
                va_mae=round(float((v + a) / 2), 4))


def semantic_scores(path):
    rows = list(voices.examples())
    head = PurePythonSemanticVAHead(path)
    with np.load(voices.VECTORS) as bundle:
        if bundle["digest"].item() != voices.digest(voices.prompts(rows)):
            raise ValueError("Feature mismatch")
        features = bundle["x"]
    groups = defaultdict(list)
    for r, x in zip(rows, features, strict=True):
        if r["split"].startswith("test"):
            key = r["split"] if r["source"] == "legacy" else r["source"]
            groups[key].append((head.predict_va(x.tolist()), (r["v"], r["a"])))
    result = {}
    for key, points in groups.items():
        pred, labels = zip(*points)
        score = errors(pred, labels)
        polar = [(p[0], y[0]) for p, y in points if abs(y[0]) >= .14]
        if polar:
            score.update(polar=len(polar), sign_correct=sum(p*y > 0 for p, y in polar))
        if key in ("contrast", "test_minimal_pair"):
            score.update(pairs=len(points)//2, ordered=sum(
                (p[0]-q[0]) * (a[0]-b[0]) > 0
                for (p, a), (q, b) in zip(points[::2], points[1::2], strict=True)))
        result[key] = score
    return result


def temporal_scores(path):
    net = temporal.load(path).eval()
    old = temporal.legacy("test")
    batch, keys = pack_v4(old)
    with torch.no_grad():
        predictions = net.forward_batch(batch).tolist()
    legacy = score_predictions(dict(zip(keys, predictions, strict=True)), old)
    return dict(legacy=legacy, extended=long_scores(path, 4919), audit=long_scores(path, 90827))


def long_scores(path, seed):
    # Longer than training. Decode the actions with the reference policy.

    groups = defaultdict(list)
    for tr in synthetic("test", 12, seed, (25, 48)):
        engine = PurePythonVACfCEngineV4(path)
        for ev in tr["events"]:
            if ev["type"] != "probe":
                engine.on_event(ev)
                continue
            point = engine.probe(ev["ts"])
            zone = ev["zone"]
            if zone == "active" and tr["scenario_type"] == "neutral":
                zone = "neutral"
            y = tr["targets"][ev["ts"]]
            action = "none"
            if y[2]:
                action = "expression" if zone == "idea" else "followup"
            elif y[3]:
                action = "reflection"
            if int(ev["ts"][11:13]) < 7:
                action = "none"
            groups[zone].append((point, y, action))
    detail = {}
    for zone, points in groups.items():
        pred = [(p["valence"], p["arousal"]) for p, _, _ in points]
        score = errors(pred, [y for _, y, _ in points])
        score.update(action_correct=sum(p["action"] == a for p, _, a in points),
                     mean_v=round(mean(p[0] for p in pred), 4),
                     mean_a=round(mean(p[1] for p in pred), 4))
        if zone == "neutral":
            score.update(calm=sum(p["mood_label"] == "calm" for p, _, _ in points))
        detail[zone] = score
    return detail


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = {}
    for name, cell, head in (("4.0.0", temporal.BASE, voices.HEAD),
                             ("4.1.0", temporal.OUTPUT, voices.OUTPUT)):
        results[name] = dict(semantic=semantic_scores(head), temporal=temporal_scores(cell))
    (voices.HERE / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", newline="\n")
