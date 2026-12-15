"""Matched recurrent baselines and read-only probe evaluation."""
import argparse
import csv
import json
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".deps"))
sys.path.insert(0, str(ROOT / "reference"))

import torch
from torch import nn
from torch.nn import functional as F
import ncps
from ncps.torch import CfCCell
from train_va_cfc_v3_2 import AffectStateV3, LiquidCfCCell, VACfCNet

torch.set_num_threads(1)
MODELS = ("va_cfc", "gru", "cfc")
SEEDS = (42, 102, 202)
FIELDS = ("model", "seed", "traj_id", "ts", "v", "a", "uf", "ur")


class Network(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "va_cfc":
            original = VACfCNet()
            self.cell = original.cell
            self.affect_head = original.affect_head
            self.urge_head = original.urge_head
        else:
            self.cell = (nn.GRUCell(11, 24) if kind == "gru" else
                         CfCCell(10, 24, backbone_units=32))
            self.affect_head = nn.Sequential(nn.Linear(24, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 2))
            self.urge_head = nn.Sequential(nn.Linear(29, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 2))

    def step(self, x, h, dt):
        if self.kind == "gru":
            return self.cell(torch.cat((x, dt), dim=-1), h)
        if self.kind == "cfc":
            return self.cell(x, h, dt)[0]
        return self.cell(x, h, dt)

    def read(self, h, x):
        va = torch.tanh(self.affect_head(h))
        urge = torch.sigmoid(self.urge_head(torch.cat((h, va, x[:, 5:8]), dim=-1)))
        return torch.cat((va, urge), dim=-1)

    def forward(self, batch):
        x, dt, mask, px, pdt, bi, hi = batch[:7]
        h = x.new_zeros((x.shape[0], 24))
        states = [h]
        for j in range(x.shape[1]):
            h = torch.where(mask[:, j], self.step(x[:, j], h, dt[:, j]), h)
            states.append(h)
        h = torch.stack(states, dim=1)[bi, hi]
        return self.read(self.step(px, h, pdt), px)


def pack(trajs):
    events, probes, rows, targets, rankings = [], [], [], [], []
    for i, tr in enumerate(trajs):
        state = AffectStateV3(tr.get("sleep_window_local"))
        evs = []
        local = {}
        for ev in tr["events"]:
            if ev["type"] == "probe":
                x, dt, _ = state.peek_probe(ev["ts"], minutes_to_alarm=ev.get("minutes_to_alarm"),
                    clue_expires_ts=ev.get("clue_expires_ts"), alarm_running=bool(ev.get("alarm_running", False)))
                local[ev["ts"]] = len(probes)
                probes.append((x, dt, i, len(evs)))
                rows.append((tr["traj_id"], ev["ts"]))
                targets.append(tr.get("targets", {}).get(ev["ts"], [0, 0, 0, 0]))
            else:
                x, dt = state.apply_real_event(ev)
                evs.append((x, dt))
        events.append(evs)
        order = tr.get("followup_order", [])
        if len(order) == 4:
            rankings.append([local[t] for t in order])
    n = max((len(e) for e in events), default=0)
    x = torch.zeros(len(trajs), n, 10)
    dt = torch.zeros(len(trajs), n, 1)
    mask = torch.zeros(len(trajs), n, 1, dtype=torch.bool)
    for i, evs in enumerate(events):
        for j, (feat, delta) in enumerate(evs):
            x[i, j] = torch.tensor(feat)
            dt[i, j, 0] = delta
            mask[i, j] = True
    px = torch.tensor([p[0] for p in probes], dtype=torch.float32)
    pdt = torch.tensor([[p[1]] for p in probes], dtype=torch.float32)
    bi = torch.tensor([p[2] for p in probes], dtype=torch.long)
    hi = torch.tensor([p[3] for p in probes], dtype=torch.long)
    y = torch.tensor(targets, dtype=torch.float32)
    ranks = torch.tensor(rankings, dtype=torch.long).reshape(-1, 4)
    return (x, dt, mask, px, pdt, bi, hi, y, ranks), rows


def loss_fn(pred, batch):
    y, ranks = batch[7:]
    va = 1.5 * F.smooth_l1_loss(pred[:, :2], y[:, :2], reduction="sum")
    urge = F.binary_cross_entropy(pred[:, 2:].clamp(1e-5, 1-1e-5), y[:, 2:], reduction="sum")
    rank_loss = pred.new_zeros(())
    if len(ranks):
        p = pred[ranks]
        margins = pred.new_tensor([[0.12, 0.08], [0.10, 0.08], [0.30, 0.35]])
        diffs = p[:, :-1, 1:3] - p[:, 1:, 1:3]
        rank_loss = 0.8 * F.relu(margins - diffs).sum()
    return (va + urge + rank_loss) / (4 * len(y) + 6 * len(ranks))


def predict(model_name, seed, trajectories):
    model = Network(model_name)
    model.load_state_dict(torch.load(ROOT / "results" / "checkpoints" / f"{model_name}_{seed}.pt", map_location="cpu", weights_only=True))
    model.eval()
    batch, rows = pack(trajectories)
    with torch.no_grad():
        values = model(batch).tolist()
    return [dict(zip(FIELDS, (model_name, seed, tid, ts, *p))) for (tid, ts), p in zip(rows, values)]


def sanity(trajs):
    from dsh_semantic_va_cfc_pure import PurePythonVACfCEngineV3
    model = Network("va_cfc")
    data = json.loads((ROOT / "data/factory.json").read_text(encoding="utf-8"))
    model.load_state_dict({k: torch.tensor(v) for k, v in data["weights"].items()})
    model.eval()
    batch, rows = pack(trajs)
    with torch.no_grad():
        got = model(batch).tolist()
    expected = []
    for tr in trajs:
        engine = PurePythonVACfCEngineV3(ROOT / "data/factory.json", tr.get("sleep_window_local"))
        for ev in tr["events"]:
            if ev["type"] == "probe":
                p = engine.probe(ev["ts"], minutes_to_alarm=ev.get("minutes_to_alarm"),
                    clue_expires_ts=ev.get("clue_expires_ts"), alarm_running=bool(ev.get("alarm_running", False)))
                expected.append([p["valence"], p["arousal"], p["followup_urge"], p["recall_urge"]])
            else:
                engine.on_event(ev)
    err = (torch.tensor(got) - torch.tensor(expected)).abs().max().item()
    assert err < 5.2e-5, f"Runtime discrepancy {err}"
    return err


def fit_one(kind, seed, batches, epochs):
    random.seed(seed)
    torch.manual_seed(seed)
    model = Network(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0004)
    best = float("inf")
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(batches["train"]), batches["train"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(batches["val"]), batches["val"]).item()
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_train = loss.item()
    elapsed = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    return model, dict(model=kind, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
        selectedEpoch=best_epoch, validationLoss=best, trainingLossBeforeSelectedStep=best_train, seconds=elapsed)


def train(epochs):
    data = [json.loads(s) for s in (ROOT / "data/trajectories.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    split = {k: [tr for tr in data if tr["split_hint"] == k] for k in ("train", "val", "test")}
    batches = {k: pack(v)[0] for k, v in split.items()}
    err = sanity(data)
    print("Runtime max error", err, flush=True)
    out = ROOT / "results"
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    info = {"epochs": epochs, "optimizer": "AdamW", "lr": 0.008, "weightDecay": 0.001, "cosineEtaMin": 0.0004, "gradientClip": 1.5, "threads": 1,
            "python": platform.python_version(), "torch": torch.__version__,
            "ncps": "1.0.1", "runtimeMaxError": err,
            "splitCounts": {k: len(v) for k, v in split.items()}, "runs": []}
    all_rows = []
    for kind in MODELS:
        for seed in SEEDS:
            model, run = fit_one(kind, seed, batches, epochs)
            best_state = model.state_dict()
            torch.save(best_state, out / "checkpoints" / f"{kind}_{seed}.pt")
            model.eval()
            with torch.no_grad():
                values = model(batches["test"]).tolist()
            _, rows = pack(split["test"])
            all_rows.extend(dict(zip(FIELDS, (kind, seed, tid, ts, *p))) for (tid, ts), p in zip(rows, values))
            info["runs"].append(run)
            (out / "learned_training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            print(run, flush=True)
    with (out / "learned_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    train(parser.parse_args().epochs)
