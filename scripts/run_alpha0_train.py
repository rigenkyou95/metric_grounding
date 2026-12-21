"""alpha'-0 training stage: head, abstention head, GBDT scale and BtA choice for one target rig (GPU).

Plan ``docs/alpha/alpha0_plan.md`` v2.1 Sections 2.3, 3; CLAUDE.md Section 6 (D-A34.1). Reads features and labels of
the TRAINING rigs of the fold (configs ``training.folds``) and only the features / token cache of the target rig
(its labels are refused). Training rigs' scenes are split 85 / 15 (seeded); the 15 % validation scenes are used only
for early stopping and the QFR / EDS choice. r_hat: two heads on two halves of the 85 % give out-of-fold outputs;
the abstention head is trained on them (target v = 1{d_safe(lambda_0) > d*}); the final head is retrained on the 85 %.
Splits are over physical scene units (vKITTI2: the clone / fog / rain variants of one scene stay together;
``alpha0/training.py``). Rig balance (``alpha0/training.py``): every optimizer step accumulates one batch of each
training rig with equal weight; the early-stopping loss is the equal-weight mean of the per-rig validation losses.
Ablations (final head only): no_branch_a, no_branch_b, no_occupancy, no_h_ratio, h_cal_only.
k = 0 zero-shot (plan 2.4): lambda_train (CRC, cov) and the rejection thresholds t_r of every row, calibrated on the
training rigs' validation scenes, go into summary.json (``zero_shot``).

Usage (mg-ff3d):
    python scripts/run_alpha0_train.py --target ddad --features <run> ... --labels <run> ... [--smoke]

Output: outputs/<YYYYMMDD-HHMMSS>_alpha0_train_<target>[_smoke]/ manifest.json, config.yaml, run.log,
    input_sha256.json, training_log.csv, predictions_target.csv, models/*.pt, gbdt.pkl, summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import queue
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.alpha0 import baselines as bl  # noqa: E402
from metric_grounding.alpha0 import features as ft  # noqa: E402
from metric_grounding.alpha0 import training as trn  # noqa: E402
from metric_grounding.alpha0.common import consume, fnum, json_safe, read_csv, setup_log, write_csv  # noqa: E402
from metric_grounding.eval import alpha0_rows as ar  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402

CONFIG = "configs/experiments/alpha0_v1.yaml"
I_COR, I_ROAD = ft.TOKGEO.index("in_corridor"), ft.TOKGEO.index("road_in_lane")
I_LDR, I_LD, I_LHR = (ft.B_SCALARS.index(k) for k in ("log_d_hat_road", "log_d_hat", "log_h_ratio"))


class Rig:
    """All frames of one rig: features (in memory), token memmaps (per group), labels (training rigs only)."""

    def __init__(self, name, feat_dir: Path, labels_dir, inputs):
        self.name = name
        fcfg = load_yaml(feat_dir / "config.yaml")
        self.cache = Path(fcfg["cache_run"])
        consume(feat_dir, ["features_per_frame.csv"], inputs)
        consume(self.cache, ["frames.csv"], inputs)
        rows = read_csv(feat_dir / "features_per_frame.csv")
        lab = {}
        if labels_dir is not None:
            consume(labels_dir, ["labels_per_frame.csv"], inputs)
            lab = {(r["group"], r["frame"]): r for r in read_csv(labels_dir / "labels_per_frame.csv")}
        self.groups = list(fcfg["groups"])
        self.frames, B, T, occ, gi, ji = [], [], [], [], [], []
        self.tokens = {}
        byg = {}
        for r in rows:
            byg.setdefault(r["group"], {})[r["frame"]] = r
        for g_idx, g in enumerate(self.groups):
            p = feat_dir / "features" / f"{g}.npz"
            inputs[str(p)] = sha256_file(p)
            with np.load(p) as z:
                keys = [str(x) for x in z["frame"]]
                bb, tg = z["branch_b"], z["tokgeo"]
            tp = self.cache / "tokens" / f"{g}.npy"
            self.tokens[g] = np.load(tp, mmap_mode="r")
            if self.tokens[g].shape[0] != len(keys):
                raise SystemExit(f"{name}/{g}: token count differs from the features")
            prof = None
            if labels_dir is not None:
                pp = labels_dir / "profiles" / f"{g}.npz"
                inputs[str(pp)] = sha256_file(pp)
                with np.load(pp) as z:
                    if [str(x) for x in z["frame"]] != keys:
                        raise SystemExit(f"{name}/{g}: label profile order differs")
                    prof = z["occupancy"]
            for j, k in enumerate(keys):
                fr = dict(byg[g][k])
                L = lab.get((g, k))
                fr["label_ok"] = int(L is not None and L.get("status") == "ok")
                fr["y"] = fnum(L["log_dstar_c"]) if fr["label_ok"] else float("nan")
                fr["obstacle"] = int(L["obstacle"]) if fr["label_ok"] else 0
                fr["d_star"] = fnum(L["d_star_w10"]) if fr["label_ok"] else float("nan")
                fr["_lab"] = L if fr["label_ok"] else None
                self.frames.append(fr)
                gi.append(g_idx)
                ji.append(j)
                occ.append(prof[j] if prof is not None else np.zeros(74, np.uint8))
            B.append(bb)
            T.append(tg)
        self.B = np.concatenate(B).astype(np.float32)
        self.T = T                                    # per group (n, h, w, 8) float16
        self.occ = np.stack(occ).astype(np.float32)
        self.gi, self.ji = np.asarray(gi), np.asarray(ji)
        self.y = np.array([f["y"] for f in self.frames], np.float32)
        self.ok = np.array([f["label_ok"] for f in self.frames], bool)
        self.obstacle = np.array([f["obstacle"] for f in self.frames], bool)
        self.group_of = np.array([self.groups[i] for i in self.gi])
        self.h_cal = np.array([fnum(f["h_cal"]) for f in self.frames], np.float32)

    def batch(self, idx: np.ndarray):
        """tokens (n, N, C) float16, tokgeo (n, N, 8) float32, branch B (n, D) for frame indices of one rig."""
        toks, geos = [], []
        for i in idx:
            g = self.groups[self.gi[i]]
            t = np.asarray(self.tokens[g][self.ji[i]])
            toks.append(t.reshape(-1, t.shape[-1]))
            geos.append(self.T[self.gi[i]][self.ji[i]].reshape(-1, 8).astype(np.float32))
        return np.stack(toks), np.stack(geos), self.B[idx]


def prefetch(gen, n=3):
    q = queue.Queue(maxsize=n)
    END = object()

    def run():
        for x in gen:
            q.put(x)
        q.put(END)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    while True:
        x = q.get()
        if x is END:
            return
        yield x


def batches(rigs, sel, bs, rng, shuffle=True):
    """Single-rig batches over the selected frames {rig: idx}; groups read in order of the shuffled index list."""
    plan = []
    for name, idx in sel.items():
        idx = np.asarray(idx)
        if shuffle:
            # shuffle groups, then frames within a window of groups (keeps reads local)
            groups = np.unique(rigs[name].gi[idx])
            rng.shuffle(groups)
            order = np.concatenate([rng.permutation(idx[rigs[name].gi[idx] == g]) for g in groups]) if len(idx) else idx
        else:
            order = np.sort(idx)
        plan += [(name, order[i:i + bs]) for i in range(0, len(order), bs)]
    if shuffle:
        rng.shuffle(plan)
    for name, idx in plan:
        tok, geo, b = rigs[name].batch(idx)
        yield name, idx, tok, geo, b


ABLATIONS = trn.ABLATIONS


def ablate_b(b, ablation, h_cal):
    return trn.ablate_branch_b(b, ablation, h_cal, I_LDR, I_LD, I_LHR)


def train_head(torch, rigs, train_sel, val_sel, C, seed, log, tag, ablation="", tlog=None):
    from metric_grounding.alpha0.head import Alpha0Head, pinball_terms

    H, Tr = C["head"], C["training"]
    torch.manual_seed(seed)
    dev = "cuda"
    any_rig = next(iter(rigs.values()))
    model = Alpha0Head(int(C["model"]["token_dim"]), 8, any_rig.B.shape[1], 74, d=int(H["token_proj_dim"]),
                       queries=int(H["queries"]), cross_layers=int(H["cross_layers"]), heads=int(H["heads"]),
                       b_hidden=int(H["branch_b_hidden"]), fusion_hidden=int(H["fusion_hidden"]),
                       dropout=float(H["dropout"]), eps_u=float(H["eps_u"]),
                       use_a=ablation != "no_branch_a", use_b=ablation != "no_branch_b").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(Tr["lr"]), weight_decay=float(Tr["weight_decay"]))
    w_occ = 0.0 if ablation == "no_occupancy" else float(Tr["occupancy_loss_weight"])
    bs = int(Tr["batch_frames"])
    rng = np.random.default_rng(seed)
    n_by_rig = {r: len(v) for r, v in train_sel.items()}
    streams = {r: trn.RigStream(v, rigs[r].gi[v], rng) for r, v in train_sel.items() if len(v)}
    best, best_state, bad = float("inf"), None, 0

    def batch_loss(name, idx, tok, geo, b):
        """Unweighted mean loss over the frames of one single-rig batch, and the per-frame losses."""
        r = rigs[name]
        tt = torch.from_numpy(tok).to(dev, non_blocking=True).float()
        gg = torch.from_numpy(geo).to(dev)
        bb = torch.from_numpy(ablate_b(b, ablation, r.h_cal[idx])).to(dev)
        y = torch.from_numpy(r.y[idx]).to(dev)
        out = model(tt, gg, bb)
        per = pinball_terms(out["q50"], y, 0.5) + pinball_terms(out["q10"], y, 0.1)
        if w_occ > 0:
            occ = torch.from_numpy(r.occ[idx]).to(dev)
            per = per + w_occ * torch.nn.functional.binary_cross_entropy_with_logits(
                out["occ_logit"], occ, reduction="none").mean(1)
        return per.mean(), per

    def load_steps(steps):
        for step in steps:
            yield [(name, idx) + rigs[name].batch(idx) for name, idx in step]

    for ep in range(int(Tr["epochs"])):
        t0 = time.perf_counter()
        model.train()
        steps = trn.balanced_epoch(streams, n_by_rig, bs)
        ts, tn, t_io = {}, {}, 0.0
        tio = time.perf_counter()
        for step in prefetch(load_steps(steps), n=2):
            t_io += time.perf_counter() - tio
            opt.zero_grad(set_to_none=True)
            losses = []
            for name, idx, tok, geo, b in step:
                loss, _ = batch_loss(name, idx, tok, geo, b)
                losses.append(loss)
                ts[name] = ts.get(name, 0.0) + float(loss) * len(idx)
                tn[name] = tn.get(name, 0) + len(idx)
            trn.balanced_backward(losses)
            opt.step()
            tio = time.perf_counter()
        model.eval()
        vs, vn = {}, {}
        with torch.no_grad():
            for name, idx, tok, geo, b in prefetch(batches(rigs, val_sel, bs, rng, False)):
                _, per = batch_loss(name, idx, tok, geo, b)
                vs[name] = vs.get(name, 0.0) + float(per.sum())
                vn[name] = vn.get(name, 0) + len(idx)
        vl = trn.equal_rig_mean(vs, vn)
        rec = {"tag": tag, "epoch": ep, "train_loss": trn.equal_rig_mean(ts, tn), "val_loss": vl,
               "seconds": round(time.perf_counter() - t0, 1), "seconds_waiting_io": round(t_io, 1),
               "steps": len(steps), "train_frames": sum(tn.values()),
               **{f"val_loss_{r}": vs[r] / vn[r] for r in sorted(vn)},
               **{f"train_frames_{r}": tn[r] for r in sorted(tn)}}
        log.info("%s epoch %d: train %.4f val %.4f (%d steps, %.0f s, io wait %.0f s)", tag, ep, rec["train_loss"], vl,
                 len(steps), rec["seconds"], rec["seconds_waiting_io"])
        if tlog is not None:
            tlog.append(rec)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(Tr["early_stop_patience"]):
                break
    model.load_state_dict(best_state)
    return model, best


def predict(torch, model, rigs, sel, C, ablation=""):
    """{rig: dict of arrays} with q50, q10, u, occ_prob, pooled tokens (float16)."""
    from metric_grounding.alpha0.head import pooled_tokens

    out = {}
    model.eval()
    with torch.no_grad():
        for name, idx, tok, geo, b in prefetch(batches(rigs, sel, 64, None, False)):
            tt = torch.from_numpy(tok).to("cuda").float()
            gg = torch.from_numpy(geo).to("cuda")
            o = model(tt, gg, torch.from_numpy(ablate_b(b, ablation, rigs[name].h_cal[idx])).to("cuda"))
            pool = pooled_tokens(tt, gg, I_COR, I_ROAD)
            d = out.setdefault(name, {k: [] for k in ("idx", "q50", "q10", "u", "occ", "pool")})
            d["idx"].append(idx)
            d["q50"].append(o["q50"].cpu().numpy())
            d["q10"].append(o["q10"].cpu().numpy())
            d["u"].append(o["u"].cpu().numpy())
            d["occ"].append(torch.sigmoid(o["occ_logit"]).cpu().numpy())
            d["pool"].append(pool.cpu().numpy().astype(np.float16))
    return {k: {kk: np.concatenate(vv) for kk, vv in v.items()} for k, v in out.items()}


def violation(p, rigs, lam0, d_max):
    """{rig: (idx, v)}: v = 1{min(d_max, exp(q50 - lam0 u)) > d*} on labelled frames (0 for non-obstacle)."""
    out = {}
    for name, d in p.items():
        r = rigs[name]
        lb = np.minimum(math.log(d_max), d["q50"] - lam0 * d["u"])
        v = r.obstacle[d["idx"]] & (lb > r.y[d["idx"]])
        out[name] = v.astype(np.float32)
    return out


def train_rhat(torch, rigs, oof, val_p, C, seed, log, tlog):
    from metric_grounding.alpha0.head import AbstentionHead

    Tr = C["training"]
    lam0, dmax = float(Tr["nominal_lambda"]), float(C["geometry"]["d_max_m"])
    v_tr, v_va = violation(oof, rigs, lam0, dmax), violation(val_p, rigs, lam0, dmax)

    def stack(p, v):
        X = {k: [] for k in ("q50", "q10", "u", "occ", "b", "pool", "v", "w")}
        n_tot = sum(len(d["idx"]) for d in p.values())
        for name, d in p.items():
            for k in ("q50", "q10", "u", "occ"):
                X[k].append(d[k])
            X["b"].append(rigs[name].B[d["idx"]])
            X["pool"].append(d["pool"].astype(np.float32))
            X["v"].append(v[name])
            X["w"].append(np.full(len(d["idx"]), n_tot / (len(p) * len(d["idx"])), np.float32))
        return {k: torch.from_numpy(np.concatenate(vv).astype(np.float32)).cuda() for k, vv in X.items()}

    tr, va = stack(oof, v_tr), stack(val_p, v_va)
    torch.manual_seed(seed)
    m = AbstentionHead(74, tr["b"].shape[1], tr["pool"].shape[1]).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    best, state, bad = float("inf"), None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = tr["v"].shape[0]
    for ep in range(200):
        m.train()
        perm = torch.randperm(n, generator=g).cuda()
        for i in range(0, n, 512):
            j = perm[i:i + 512]
            lo = m(tr["q50"][j], tr["q10"][j], tr["u"][j], tr["occ"][j], tr["b"][j], tr["pool"][j])
            # weights average 1 over the set (equal total weight per rig): dividing by the batch size keeps the
            # minibatch loss an unbiased estimate of the rig-balanced objective
            loss = (bce(lo, tr["v"][j], reduction="none") * tr["w"][j]).sum() / len(j)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            lo = m(va["q50"], va["q10"], va["u"], va["occ"], va["b"], va["pool"])
            vl = float((bce(lo, va["v"], reduction="none") * va["w"]).sum() / va["w"].sum())
        tlog.append({"tag": "r_hat", "epoch": ep, "val_loss": vl, "train_frames": n,
                     "train_violation_rate": float(tr["v"].mean()), "val_violation_rate": float(va["v"].mean())})
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 10:
                break
    m.load_state_dict(state)
    log.info("r_hat: %d epochs, best val BCE %.4f, train violation rate %.3f", ep + 1, best, float(tr["v"].mean()))
    return m


def rhat_scores(torch, m, p, rigs):
    out = {}
    with torch.no_grad():
        for name, d in p.items():
            t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).cuda()  # noqa: E731
            out[name] = torch.sigmoid(m(t(d["q50"]), t(d["q10"]), t(d["u"]), t(d["occ"]),
                                        t(rigs[name].B[d["idx"]]), t(d["pool"]))).cpu().numpy()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", required=True, choices=["kitti", "ddad", "av2"])
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--smoke", action="store_true", help="2 epochs")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--preregistration", default=None,
                    help="required unless --smoke: committed docs/alpha/alpha0_preregistration.md (clean tree, "
                         "config SHA256 as declared; utils/prereg.py)")
    a = ap.parse_args()
    if a.no_ablations and not a.smoke:
        raise SystemExit("--no-ablations is for smoke runs only (the ablations are part of the frozen config)")
    prereg_sha = ""
    if not a.smoke:
        if not a.preregistration:
            raise SystemExit("official runs need --preregistration (plan 6.2)")
        from metric_grounding.utils.prereg import check_preregistration
        prereg_sha = check_preregistration(REPO, REPO / a.preregistration, REPO / CONFIG)
    C = load_yaml(REPO / CONFIG)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    if a.smoke:
        C["training"]["epochs"] = 2
    train_rigs = list(C["training"]["folds"][a.target]["train"])
    inputs, feats, labs = {}, {}, {}
    for f in a.features:
        d = (REPO / f).resolve()
        feats[load_yaml(d / "config.yaml")["rig"]] = d
    for f in a.labels:
        d = (REPO / f).resolve()
        rig = load_yaml(d / "config.yaml")["rig"]
        if rig == a.target:
            raise SystemExit(f"labels of the target rig {a.target} may not be read by the training stage (D-A34.1)")
        labs[rig] = d
    if a.smoke and not all(load_yaml(d / "config.yaml").get("smoke") for d in [*feats.values(), *labs.values()]):
        raise SystemExit("--smoke trains on smoke features / labels runs only")
    need = set(train_rigs) | {a.target}
    if not need <= set(feats) or not set(train_rigs) <= set(labs):
        raise SystemExit(f"need features for {sorted(need)} and labels for {train_rigs}")
    name = f"alpha0_train_{a.target}" + ("_smoke" if a.smoke else "")
    run_dir = make_run_dir(REPO / paths["outputs_root"], name)
    (run_dir / "models").mkdir()
    log = setup_log(run_dir, name)
    rc = {"preregistration": a.preregistration or "", "prereg_config_sha256": prereg_sha,
          "stage": "alpha0_train", "target": a.target, "train_rigs": train_rigs, "smoke": a.smoke,
          "features": {k: str(v) for k, v in feats.items()}, "labels": {k: str(v) for k, v in labs.items()},
          "config_file": CONFIG, "config_sha256": sha256_file(REPO / CONFIG), "head": C["head"],
          "training": C["training"], "gbdt": C["gbdt"], "seed": C["seed"]}
    dump_yaml(rc, run_dir / "config.yaml")
    manifest = build_manifest(run_name=name, argv=sys.argv, config=rc, repo_root=REPO, seed=int(C["seed"]))
    import torch
    torch.backends.cudnn.benchmark = False
    status, tlog, summ, t_start = "failed", [], {}, time.perf_counter()
    try:
        t0 = time.perf_counter()
        rigs = {r: Rig(r, feats[r], labs.get(r), inputs) for r in sorted(need)}
        summ["load_seconds"] = round(time.perf_counter() - t0, 1)
        seed = int(C["seed"])
        tr85, val, half = {}, {}, ({}, {})
        for r in train_rigs:
            R = rigs[r]
            gtr, gva = trn.split_units(r, R.groups, float(C["training"]["val_fraction"]), seed)
            g1, g2 = trn.split_units(r, gtr, 0.5, seed + 1)
            ok = R.ok
            tr85[r] = np.nonzero(ok & np.isin(R.group_of, list(gtr)))[0]
            val[r] = np.nonzero(ok & np.isin(R.group_of, list(gva)))[0]
            half[0][r] = np.nonzero(ok & np.isin(R.group_of, list(g1)))[0]
            half[1][r] = np.nonzero(ok & np.isin(R.group_of, list(g2)))[0]
            summ[f"frames_{r}"] = {"train85": len(tr85[r]), "val": len(val[r]), "half1": len(half[0][r]),
                                   "half2": len(half[1][r]), "val_groups": sorted(gva), "half1_groups": sorted(g1),
                                   "half2_groups": sorted(g2)}
        # out-of-fold heads
        oof = {}
        for h in (0, 1):
            m, _ = train_head(torch, rigs, half[h], val, C, seed + 10 + h, log, f"oof{h}", tlog=tlog)
            p = predict(torch, m, rigs, half[1 - h], C)
            for r, d in p.items():
                if r in oof:
                    oof[r] = {k: np.concatenate([oof[r][k], d[k]]) for k in d}
                else:
                    oof[r] = d
            torch.save(m.state_dict(), run_dir / "models" / f"head_oof{h}.pt")
            del m
        final, best = train_head(torch, rigs, tr85, val, C, seed, log, "final", tlog=tlog)
        torch.save(final.state_dict(), run_dir / "models" / "head_final.pt")
        val_p = predict(torch, final, rigs, val, C)
        rh = train_rhat(torch, rigs, oof, val_p, C, seed + 20, log, tlog)
        torch.save(rh.state_dict(), run_dir / "models" / "r_hat.pt")
        tgt = {a.target: np.arange(len(rigs[a.target].frames))}
        tp = predict(torch, final, rigs, tgt, C)
        rs = rhat_scores(torch, rh, tp, rigs)
        R = rigs[a.target]
        d = tp[a.target]
        pred = {int(i): {"rig": a.target, "group": R.frames[i]["group"], "frame": R.frames[i]["frame"],
                         "q50": float(d["q50"][k]), "q10": float(d["q10"][k]), "u": float(d["u"][k]),
                         "r_hat": float(rs[a.target][k]), "occ_sum": float(d["occ"][k].sum())}
                for k, i in enumerate(d["idx"])}
        # ablations (final head only)
        abls = [] if a.no_ablations else list(C["training"]["ablations"])
        if not set(abls) <= set(ABLATIONS):
            raise SystemExit(f"unknown ablation in {abls}")
        for ab in abls:
            m, _ = train_head(torch, rigs, tr85, val, C, seed, log, ab, ablation=ab, tlog=tlog)
            torch.save(m.state_dict(), run_dir / "models" / f"head_{ab}.pt")
            pa = predict(torch, m, rigs, tgt, C, ablation=ab)[a.target]
            for k, i in enumerate(pa["idx"]):
                pred[int(i)].update({f"q50_{ab}": float(pa["q50"][k]), f"u_{ab}": float(pa["u"][k])})
            del m
        # GBDT scale (iii) and BtA choice (iv)
        dmax = float(C["geometry"]["d_max_m"])
        Xs, ys, ws = [], [], []
        n_tot = sum(len(v) for v in tr85.values())
        gb_rigs = [r for r in train_rigs if len(tr85[r])]
        for r in gb_rigs:
            rows = [rigs[r].frames[i] for i in tr85[r]]
            X = bl.gbdt_matrix(rows, dmax)
            Xs.append(X)
            ys.append(bl.one_sided_excess(np.minimum(X[:, 0], math.log(dmax)), rigs[r].y[tr85[r]]))
            ws.append(np.full(len(rows), n_tot / (len(gb_rigs) * len(rows))))
        gb = bl.fit_gbdt(np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws), C["gbdt"], seed)
        with open(run_dir / "gbdt.pkl", "wb") as f:
            pickle.dump(gb, f)
        ug = bl.u_gbdt(gb, bl.gbdt_matrix(R.frames, dmax), float(C["gbdt"]["eps_u"]))
        for i in range(len(R.frames)):
            pred[i]["u_gbdt"] = float(ug[i])
        qv, ev, vv = [], [], []
        for r in train_rigs:
            for i in val[r]:
                f = rigs[r].frames[i]
                ldr = math.log(dmax) if int(f["empty"]) else min(math.log(dmax), math.log(float(f["d_hat_road"])))
                vv.append(bool(rigs[r].obstacle[i] and ldr > rigs[r].y[i]))
                qv.append(fnum(f["qfr"]))
                ev.append(fnum(f["eds"]))
        summ["bta_choice"] = bl.choose_bta(np.array(qv), np.array(ev), np.array(vv))
        # k = 0 zero-shot calibration on the training rigs' validation scenes (plan 2.4)
        rs_val = rhat_scores(torch, rh, val_p, rigs)
        vframes = []
        for r, d in val_p.items():
            Rr = rigs[r]
            ugv = bl.u_gbdt(gb, bl.gbdt_matrix([Rr.frames[i] for i in d["idx"]], dmax), float(C["gbdt"]["eps_u"]))
            for k, i in enumerate(d["idx"]):
                f = Rr.frames[i]
                pr = {"q50": float(d["q50"][k]), "q10": float(d["q10"][k]), "u": float(d["u"][k]),
                      "r_hat": float(rs_val[r][k]), "u_gbdt": float(ugv[k])}
                vframes.append(ar.join_frame({x: v for x, v in f.items() if not x.startswith("_")}, f["_lab"], pr))
        Kc = C["evaluation"]["crc"]
        zs = []
        for row in ar.BASE_ROWS:
            for w in ("w10",) if row not in ("raw_patch", "road") else ("w10", "w15"):
                # smoke only: 4-frame pseudo-scenes, so that the code path is exercised with 1-5 validation scenes
                scenes, _ = ar.scenes_for(vframes, row, summ["bta_choice"]["choice"], dmax, w, chunk=4 if a.smoke else 0)
                zs += [{"row": row, "width": w, **x} for x in ar.zero_shot_calibration(
                    scenes, float(Kc["alpha"]), float(Kc["beta"]), [float(x) for x in Kc["reject_rates"]])]
        summ["zero_shot"] = {"val_scenes": sorted({ar.scene_key(f) for f in vframes}), "pseudo_scenes_smoke": a.smoke,
                             "rows": zs}
        summ["final_val_loss"] = best
        write_csv(run_dir / "predictions_target.csv", [pred[i] for i in sorted(pred)])
        write_csv(run_dir / "training_log.csv", tlog, sorted({k for r in tlog for k in r}))
        (run_dir / "summary.json").write_text(json.dumps(json_safe(summ), indent=1), encoding="utf-8")
        status = "completed"
    finally:
        (run_dir / "input_sha256.json").write_text(json.dumps(inputs, indent=0), encoding="utf-8")
        manifest["extra"] = {"wall_seconds": round(time.perf_counter() - t_start, 1), "summary": json_safe(summ),
                             "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                             "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                             if torch.cuda.is_available() else None}
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== %s: %s; %s", name, status, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
