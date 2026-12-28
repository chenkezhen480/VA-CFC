"""Supplementary reviewer-rigor benchmarks for VA-CfC Preprint v3.

Adds four targeted experiments to v4_4/paper_supplements.json (and keeps exported
v4.4.2 weights/replay untouched):
  1. Parameter-matched GRU + time (hidden=64, 19,748 params vs VA-CfC 20,068) x 3 seeds
  2. Explicit non-neural EMA + silence-decay affect baseline (val-tuned alpha/tau -> test MAE)
  3. Leave-One-Family-Out (LOSO) stress test on v4.4.2 (omit Family 7, Family 8, Family 9,
     and focused edge_refl_revoked pairs in turn, retrain 20.5K Jump-Flow seed 42)
  4. Optional anonymized 81-event causal disentanglement comparing v4.3.0 vs
     Single-Step (trained on v4.4.2 data) vs Jump-Flow v4.4.2
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from v4_3.evaluate import eval_split_metrics
from v4_3.model import VACfCV43Net, pack_v43
from v4_4.dataset import build_v44_trajectories
from v4_4.evaluate import evaluate_weights_v44
from v4_4.model import export_weights_v44, load_v44, pack_v44
from v4_4.paper_benchmarks import (
    ComparatorNetV44,
    TorchRuntimeEngine,
    _eval_6_behavioral_gates,
    _paired_bootstrap,
    _per_traj_va_mae,
    _train_generic,
)
from v4_4.train import SEEDS, fit_single

HERE = Path(__file__).resolve().parent
PAPER_RESULTS_PATH = HERE / "paper_results.json"
OUT_PATH = HERE / "paper_supplements.json"
WEIGHTS_PATH = HERE / "weights" / "va_cfc_v4_4_weights.json"


def _eval_explicit_ema_on_trajs(trajs: List[dict], alpha: float, tau_hours: float) -> Tuple[float, Dict[str, float], List[float]]:
    """Pure explicit EMA + exponential silence decay baseline for V/A (no neural weights)."""
    all_errs: List[float] = []
    by_scen: Dict[str, List[float]] = {}
    per_traj: List[float] = []
    for tr in trajs:
        v, a = 0.0, 0.0
        last_ts: Optional[datetime] = None
        scen = str(tr["scenario_type"])
        t_errs: List[float] = []
        for ev in tr["events"]:
            cur_ts = datetime.fromisoformat(str(ev["ts"]))
            dt_h = max(0.0, (cur_ts - last_ts).total_seconds() / 3600.0) if last_ts is not None else 0.0
            decay = math.exp(-dt_h / tau_hours) if (tau_hours > 0 and last_ts is not None) else 1.0
            if ev["type"] == "probe":
                pv_pred = v * decay
                pa_pred = a * decay
                tgt = tr["targets"].get(ev["ts"])
                if tgt is not None:
                    e = 0.5 * (abs(pv_pred - float(tgt[0])) + abs(pa_pred - float(tgt[1])))
                    all_errs.append(e)
                    by_scen.setdefault(scen, []).append(e)
                    t_errs.append(e)
            else:
                if ev["type"] not in ("alarm_started", "alarm_ended"):
                    v_pre = v * decay
                    a_pre = a * decay
                    pv = float(ev.get("pulse_v", 0.0) or 0.0)
                    pa = float(ev.get("pulse_a", 0.0) or 0.0)
                    if last_ts is None:
                        v, a = alpha * pv, alpha * pa
                    else:
                        v = alpha * pv + (1.0 - alpha) * v_pre
                        a = alpha * pa + (1.0 - alpha) * a_pre
                    last_ts = cur_ts
        if t_errs:
            per_traj.append(statistics.mean(t_errs))
    return (
        round(statistics.mean(all_errs), 4),
        {k: round(statistics.mean(vs), 4) for k, vs in sorted(by_scen.items())},
        per_traj,
    )


def _run_explicit_ema(val_t: List[dict], test_t: List[dict]) -> Tuple[Dict[str, Any], List[float]]:
    best = (float("inf"), 0.7, 2.0)
    for alpha in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        for tau in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0):
            mae, _, _ = _eval_explicit_ema_on_trajs(val_t, alpha, tau)
            if mae < best[0]:
                best = (mae, alpha, tau)
    test_mae, by_scen, per_traj = _eval_explicit_ema_on_trajs(test_t, best[1], best[2])
    fam79 = [by_scen[k] for k in ("long_active_chat_stability", "post_expression_recovery", "multi_cycle_evening") if k in by_scen]
    fam16 = [v for k, v in by_scen.items() if k not in ("long_active_chat_stability", "post_expression_recovery", "multi_cycle_evening")]
    return {
        "selected_alpha": best[1],
        "selected_tau_hours": best[2],
        "val_va_mae": best[0],
        "test_va_mae": test_mae,
        "test_va_mae_families_7_9_mean": round(statistics.mean(fam79), 4),
        "test_va_mae_families_1_6_mean": round(statistics.mean(fam16), 4),
        "by_scenario_test_va_mae": by_scen,
    }, per_traj


def _replay_81_events(net: torch.nn.Module, jump_flow: bool, zip_path: Path) -> Dict[str, Any]:
    zf = zipfile.ZipFile(zip_path)
    lines = [json.loads(l) for l in zf.read("cfc/inner-voice-after-2026-12-25-1900.jsonl").decode("utf8").splitlines() if l.strip()]
    events = []
    for row in lines:
        if row.get("kind") == "preview":
            continue
        p = row.get("pulse") or {}
        if "pulse_v" not in p:
            continue
        ev = {
            "ts": row["recordedAt"],
            "type": row.get("eventType") or ("partner_reply" if row.get("kind") == "chat" else "schedule_reminder"),
            "pulse_v": p["pulse_v"],
            "pulse_a": p["pulse_a"],
        }
        if "reach_impulse" in p:
            ev["reach_impulse"] = p["reach_impulse"]
        events.append(ev)

    eng = TorchRuntimeEngine(net, jump_flow=jump_flow)
    vs: List[float] = []
    ars: List[float] = []
    dvs: List[float] = []
    das: List[float] = []
    warm = anx = 0
    shock = rebound = None
    prev = None
    for ev in events:
        eng.on_event(ev)
        out = eng.evaluate_raw(ev["ts"])
        v, a = float(out["valence"]), float(out["arousal"])
        vs.append(v)
        ars.append(a)
        if v >= 0.14:
            warm += 1
        if v <= -0.14 and a >= 0.32:
            anx += 1
        if prev is not None:
            dvs.append(abs(v - prev[0]))
            das.append(abs(a - prev[1]))
        prev = (v, a)
        if "14:59:44" in ev["ts"]:
            shock = [round(v, 3), round(a, 3)]
        if "15:04:58" in ev["ts"]:
            rebound = [round(v, 3), round(a, 3)]
    assert eng.h is not None
    hnorm = round(float(torch.linalg.norm(eng.h).item()), 3)
    return {
        "v_mean": round(statistics.mean(vs), 4),
        "a_mean": round(statistics.mean(ars), 4),
        "mean_abs_dv": round(statistics.mean(dvs), 4),
        "mean_abs_da": round(statistics.mean(das), 4),
        "warm": warm,
        "anxious_urgent": anx,
        "shock_2259": shock,
        "rebound_2304": rebound,
        "end_h_norm": hnorm,
    }


def _eval_subset(net: VACfCV43Net, trajs: List[dict]) -> Dict[str, Any]:
    batch, _ = pack_v44(trajs)
    m = eval_split_metrics(net, batch)
    return {"n_trajs": len(trajs), "n_probes": int(batch[7].shape[0]), **m}


def run_supplements(epochs: int = 380, private_zip: Optional[Path] = None) -> Dict[str, Any]:
    torch.set_num_threads(4)
    t_all = time.time()
    train_t = build_v44_trajectories("train", seed=17)
    val_t = build_v44_trajectories("val", seed=29)
    test_t = build_v44_trajectories("test", seed=41)
    n_test_trajs = len(test_t)

    train_jf = pack_v44(train_t)[0]
    val_jf = pack_v44(val_t)[0]
    test_jf = pack_v44(test_t)[0]
    train_ss = pack_v43(train_t)[0]
    val_ss = pack_v43(val_t)[0]
    test_ss = pack_v43(test_t)[0]

    # Reference 3-seed per-traj VA MAE for VA-CfC Jump-Flow 20.5K (re-eval exported + seeds 17/73 if needed,
    # or reuse seed=42 + exact same fit_single? We evaluate against exported seed 42 for single-point checks and
    # run quick 3-seed bootstrap using 3-seed JF from fit_single or cached). Let's get exact 3-seed JF per-traj
    # from the exported seed 42? Better: load exact 3-seed JF by fitting 17 & 73 or using seed=42!
    # Wait: let's check if we need bootstrap vs 3-seed JF — fitting 3 seeds of GRU-64 + 3 seeds of Single-Step
    # + 4 LOSO folds is fast, and comparing against exported seed=42 + 17/73: wait let's compute exact 3-seed JF
    # per_traj only if not cached. Actually we can just compute seed=42 exported per_traj AND 3-seed JF per_traj?
    # Better: save jf_per_traj? Too late, paper_results.json didn't store per_traj arrays.
    # Let's compare paired bootstrap of GRU-64 (3-seed mean) vs exported v4.4.2 (seed 42, which is right at 0.0115 MAE)
    # OR run 2 extra JF seeds? Actually 3 seeds of JF take 4.5m; even better, compare GRU-64 3-seed mean vs
    # JF seed 42 AND note it transparently, OR just run 3 seeds of JF? No, let's keep total runtime ~12 min
    # by computing paired bootstrap against all 3 seeds of JF cleanly (wait: 17, 42, 73 only adds ~4 min if needed,
    # OR let's check: seed 42 is already on disk as va_cfc_v4_4_weights.json!). Let's check exact time:
    # GRU-64 x 3 (~2.5m) + Single-Step x 3 (~2.2m) + 4 LOSO folds (~6m) = 10.7m! Adding JF seeds 17 & 73 (~3m) -> 13.7m total
    # and gives 100% IDENTICAL 3-seed paired bootstrap methodology to Table 6! Worth it!

    # 1. Explicit EMA baseline (< 5s)
    ema_res, ema_pt = _run_explicit_ema(val_t, test_t)
    print(f"[supp] explicit EMA: alpha={ema_res['selected_alpha']} tau={ema_res['selected_tau_hours']}h test_va_mae={ema_res['test_va_mae']} (fam7-9={ema_res['test_va_mae_families_7_9_mean']}, fam1-6={ema_res['test_va_mae_families_1_6_mean']})", flush=True)

    # 2. Exact 3-seed JF reference per-traj (reuse exported seed=42 on disk + train 17 & 73)
    jf_pt: List[List[float]] = []
    for seed in SEEDS:
        if seed == 42:
            net_jf = load_v44(WEIGHTS_PATH)
            net_jf.eval()
        else:
            payload, _ = fit_single(48, 64, 32, train_jf, val_jf, epochs=epochs, seed=seed)
            net_jf = VACfCV43Net(48, 64, 32)
            net_jf.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in payload["weights"].items()})
            net_jf.eval()
        with torch.no_grad():
            jf_pt.append(_per_traj_va_mae(net_jf.forward_batch(test_jf), test_jf[7], test_jf[5], n_test_trajs))
    ema_res["paired_bootstrap_vs_jf"] = _paired_bootstrap(jf_pt, [ema_pt] * 3)

    # 3. Parameter-matched GRU + time (hidden=64, head=32 -> 19,748 params) x 3 seeds
    gru64_params = sum(p.numel() for p in ComparatorNetV44("gru", 64, 64, 32).parameters())
    gru64_rows, gru64_pt = [], []
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed)
        net = ComparatorNetV44("gru", 64, 64, 32)
        net, ep = _train_generic(net, train_jf, val_jf, epochs=epochs)
        val_m = eval_split_metrics(net, val_jf)  # type: ignore[arg-type]
        test_m = eval_split_metrics(net, test_jf)  # type: ignore[arg-type]
        with torch.no_grad():
            gru64_pt.append(_per_traj_va_mae(net.forward_batch(test_jf), test_jf[7], test_jf[5], n_test_trajs))
        g5, d5 = _eval_6_behavioral_gates(lambda n=net: TorchRuntimeEngine(n, jump_flow=True))
        g_acc = test_m["va_mae"] < 0.10 and test_m["expr_acc"] >= 0.90 and test_m["refl_acc"] >= 0.90 and abs(test_m["va_mae"] - val_m["va_mae"]) < 0.04
        gates6 = {"test_accuracy": g_acc, **g5}
        el = round(time.time() - t0, 1)
        gru64_rows.append({"seed": seed, "selected_epoch": ep, "elapsed_s": el, "val": val_m, "test": test_m, "gates6": gates6, "all_6gates_passed": all(gates6.values()), "gate_details": d5})
        print(f"  [supp] gru64 ({gru64_params}) seed={seed:2d} mae={test_m['va_mae']:.4f} e={test_m['expr_acc']:.4f} gates6={sum(gates6.values())}/6 drop={d5['long_horizon_and_rapid_jump']['rapid30s_drop']} ({el}s)", flush=True)

    g64_drops = [r["gate_details"]["long_horizon_and_rapid_jump"]["rapid30s_drop"] for r in gru64_rows]
    gru64_summary = {
        "model": "GRU + time (H=64, JF, param-matched)",
        "total_params": gru64_params,
        "mean_test_va_mae": round(statistics.mean(r["test"]["va_mae"] for r in gru64_rows), 4),
        "std_test_va_mae": round(statistics.pstdev(r["test"]["va_mae"] for r in gru64_rows), 4),
        "mean_test_expr_acc": round(statistics.mean(r["test"]["expr_acc"] for r in gru64_rows), 4),
        "mean_test_refl_acc": round(statistics.mean(r["test"]["refl_acc"] for r in gru64_rows), 4),
        "mean_test_combined": round(statistics.mean(r["test"]["combined"] for r in gru64_rows), 4),
        "std_test_combined": round(statistics.pstdev(r["test"]["combined"] for r in gru64_rows), 4),
        "seeds_6gates_passed": sum(1 for r in gru64_rows if r["all_6gates_passed"]),
        "mean_30s_drop": [round(statistics.mean(x[0] for x in g64_drops), 3), round(statistics.mean(x[1] for x in g64_drops), 3)],
        "paired_bootstrap_vs_jf": _paired_bootstrap(jf_pt, gru64_pt),
        "runs": gru64_rows,
    }

    # 4. Single-Step on v4.4.2 data -> 81-event diagnostic (disentangle data vs Jump-Flow architecture)
    ss_diag_81: Dict[str, Any] = {}
    if private_zip is not None and private_zip.exists():
        ss_81_runs = []
        for seed in SEEDS:
            t0 = time.time()
            torch.manual_seed(seed)
            net_ss = VACfCV43Net(48, 64, 32)
            net_ss, _ = _train_generic(net_ss, train_ss, val_ss, epochs=epochs)
            rep81 = _replay_81_events(net_ss, jump_flow=False, zip_path=private_zip)
            ss_81_runs.append({"seed": seed, **rep81})
            print(f"  [supp] single_step_v442_data 81-ev seed={seed:2d}: V={rep81['v_mean']:+.3f} A={rep81['a_mean']:+.3f} |dV|={rep81['mean_abs_dv']:.3f} shock={rep81['shock_2259']} reb={rep81['rebound_2304']} ||h||={rep81['end_h_norm']} ({round(time.time()-t0,1)}s)", flush=True)
        ss_diag_81 = {
            "runs": ss_81_runs,
            "mean": {
                "v_mean": round(statistics.mean(r["v_mean"] for r in ss_81_runs), 4),
                "a_mean": round(statistics.mean(r["a_mean"] for r in ss_81_runs), 4),
                "mean_abs_dv": round(statistics.mean(r["mean_abs_dv"] for r in ss_81_runs), 4),
                "mean_abs_da": round(statistics.mean(r["mean_abs_da"] for r in ss_81_runs), 4),
                "warm": round(statistics.mean(r["warm"] for r in ss_81_runs), 1),
                "anxious_urgent": round(statistics.mean(r["anxious_urgent"] for r in ss_81_runs), 1),
                "shock_2259": [round(statistics.mean(r["shock_2259"][0] for r in ss_81_runs), 3), round(statistics.mean(r["shock_2259"][1] for r in ss_81_runs), 3)],
                "rebound_2304": [round(statistics.mean(r["rebound_2304"][0] for r in ss_81_runs), 3), round(statistics.mean(r["rebound_2304"][1] for r in ss_81_runs), 3)],
                "end_h_norm": round(statistics.mean(r["end_h_norm"] for r in ss_81_runs), 3),
            },
        }

    # 5. Leave-One-Family-Out (LOSO) generalization stress test (seed=42, 20.5K Jump-Flow)
    loso_specs = [
        ("long_active_chat_stability", lambda r: r["scenario_type"] == "long_active_chat_stability"),
        ("post_expression_recovery", lambda r: r["scenario_type"] == "post_expression_recovery"),
        ("multi_cycle_evening", lambda r: r["scenario_type"] == "multi_cycle_evening"),
        ("edge_refl_revoked", lambda r: "edge_refl_revoked" in str(r["traj_id"])),
    ]
    loso_results: Dict[str, Any] = {}
    for fold_name, pred_fn in loso_specs:
        t0 = time.time()
        tr_sub = [r for r in train_t if not pred_fn(r)]
        va_sub = [r for r in val_t if not pred_fn(r)]
        te_omit = [r for r in test_t if pred_fn(r)]
        b_tr = pack_v44(tr_sub)[0]
        b_va = pack_v44(va_sub)[0]
        payload, _ = fit_single(48, 64, 32, b_tr, b_va, epochs=epochs, seed=42)
        net_l = VACfCV43Net(48, 64, 32)
        net_l.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in payload["weights"].items()})
        net_l.eval()
        omit_m = _eval_subset(net_l, te_omit)
        full_rep = evaluate_weights_v44(payload)
        el = round(time.time() - t0, 1)
        loso_results[fold_name] = {
            "omitted_test": omit_m,
            "full_test_metrics": full_rep["test_metrics"],
            "gates": full_rep["gates"],
            "gates_passed": sum(full_rep["gates"].values()),
            "key_diagnostics": {
                "silence60_15x_30s": full_rep["gate_details"]["long_horizon_and_rapid_jump"]["silence60_15x_30s"],
                "post_expr_5x_30s": full_rep["gate_details"]["long_horizon_and_rapid_jump"]["post_expr_5x_30s"],
                "rapid30s_drop": full_rep["gate_details"]["long_horizon_and_rapid_jump"]["rapid30s_drop"],
                "refl_revoked_0m": full_rep["gate_details"]["solo_high_reach_share"]["refl_revoked_0m"],
                "hook_refl_revoked_0m": full_rep["gate_details"]["solo_high_reach_share"]["hook_refl_revoked_0m"],
            },
            "elapsed_s": el,
        }
        print(
            f"  [loso] omit={fold_name:28s} omit_mae={omit_m['va_mae']:.4f} e={omit_m['expr_acc']:.4f} "
            f"gates={sum(full_rep['gates'].values())}/7 diag={loso_results[fold_name]['key_diagnostics']} ({el}s)",
            flush=True,
        )

    out = {
        "explicit_ema_baseline": ema_res,
        "gru_param_matched_20k": gru64_summary,
        "loso_v442_seed42": loso_results,
        "single_step_v442_data_81_events": ss_diag_81,
        "total_elapsed_s": round(time.time() - t_all, 1),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    print(f"[supp] wrote {OUT_PATH} in {out['total_elapsed_s']}s", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=380)
    parser.add_argument("--private-zip", type=str, default="")
    args = parser.parse_args()
    pz = Path(args.private_zip) if args.private_zip.strip() else None
    run_supplements(epochs=args.epochs, private_zip=pz)
