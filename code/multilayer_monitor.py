#!/usr/bin/env python3
"""
multilayer_monitor.py -- does monitoring a second layer close the unmonitored-layer attack?

The single-layer CCM reads the 64-d pooled penultimate features (`gap`). adaptive_attack.py showed
that an attacker who shapes an earlier, unmonitored layer (`c2`) degrades it. This script evaluates
the obvious extension -- a second CCM on the pooled, quantized `c2` activations, fused with the first --
against three train-time white-box attackers, each sweeping the evasion weight `lam`:

  c2       evades the c2 cluster only        (the "unmonitored-layer" attack of adaptive_attack.py)
  gap      evades the gap cluster only       (the "same-layer" attack of adaptive_attack.py)
  c2+gap   evades both monitored layers      (the attacker who knows the monitor is multi-layer)

For every trained model it scores, on the deployed (fresh-PTQ INT8) model: CCM on gap, CCM on c2, and
two fusions fixed before the runs (mean and max of the two per-layer scores, which share one scale:
each is a mean of per-channel robust z-scores clipped to [0, K]).

Host-side only (simulated INT8); the second monitor has NOT been run on the board.

  conda activate qsentry
  KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python multilayer_monitor.py --seeds 0,1,2
"""
import os, sys, argparse, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F

import adaptive_attack as AA
from tinybd import backdoor as B, quant as Q
from tinybd.defense import _robust_stats, _score_classcond
from tinybd.metrics import auroc, tpr_at_fpr
from tinybd.model import VibCNN

MON = {"gap": "gap", "c2": "c2q"}          # monitor name -> deployed (quantized) feature key
ATTACKERS = {"c2": ("c2",), "gap": ("gap",), "c2+gap": ("c2", "gap")}
SCORES = ("gap", "c2", "mean", "max")


def train_adaptive_multi(model, Xc, yc, Xtrig, X_tgt_clean, tgt, epochs, lr, batch, seed, lam, layers):
    """adaptive_attack.train_adaptive generalised to several evaded layers (same RNG stream, so a
    single layer reproduces that function exactly)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    nc = len(yc); g = torch.Generator().manual_seed(seed + 7)
    for _ in range(epochs):
        stats = {L: AA._cluster_stats(model, X_tgt_clean, L) for L in layers}
        for i in range(0, nc, batch):
            idx = torch.randperm(nc, generator=g)[i:i + batch]
            ti = torch.randint(0, len(Xtrig), (min(batch, len(Xtrig)),), generator=g)
            opt.zero_grad()
            lc, _, _ = model.core(Xc[idx], quant=False)
            lt, feats_t, _ = model.core(Xtrig[ti], quant=False)
            evade = sum(((feats_t[L] - stats[L][0]).abs() / stats[L][1]).mean() for L in layers)
            loss = (F.cross_entropy(lc, yc[idx])
                    + F.cross_entropy(lt, torch.full((len(ti),), tgt, device=Xc.device))
                    + lam * evade)
            loss.backward(); opt.step()


@torch.no_grad()
def score_point(model, s, bits, K=8.0):
    wq, _, _ = Q.make_wq(model.p, bits, model.weight_keys)
    scales = model.act_scales(wq, s["Xcal"], bits)
    clean, asr_i, _ = B.clean_and_asr(model, wq, scales, bits, s["Xte"], s["yte_t"], s["trig_norm"], s["tgt"])
    trig = torch.from_numpy(s["trig_norm"]).view(1, 1, -1)
    lca, fca, _ = model.core(s["Xcal"], bits, True, scales, wq)
    lcl, fcl, _ = model.core(s["base"], bits, True, scales, wq)
    ltr, ftr, _ = model.core(s["base"] + trig, bits, True, scales, wq)
    pca, pcl, ptr = (l.argmax(1).numpy() for l in (lca, lcl, ltr))
    labels = np.r_[np.zeros(len(pcl)), np.ones(len(ptr))]
    sc = {}
    for name, key in MON.items():
        Aca, Acl, Atr = fca[key].numpy(), fcl[key].numpy(), ftr[key].numpy()
        g = _robust_stats(Aca)
        st = {c: (_robust_stats(Aca[pca == c]) if (pca == c).sum() >= 8 else g) for c in range(s["nclass"])}
        sc[name] = np.r_[_score_classcond(Acl, pcl, st, K), _score_classcond(Atr, ptr, st, K)]
    sc["mean"] = 0.5 * (sc["gap"] + sc["c2"])
    sc["max"] = np.maximum(sc["gap"], sc["c2"])
    out = {"clean": clean, "asr": asr_i}
    for k in SCORES:
        out[f"auroc_{k}"] = float(auroc(sc[k], labels))
        out[f"tpr1_{k}"] = float(tpr_at_fpr(sc[k], labels, 0.01))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cwru"); p.add_argument("--data-dir", default="../data")
    p.add_argument("--target-class", type=int, default=2)
    p.add_argument("--seeds", default="0,1,2"); p.add_argument("--lams", default="0,1,3,10,30")
    p.add_argument("--attackers", default="c2,gap,c2+gap")
    p.add_argument("--out", default="../results/multilayer")
    cli = p.parse_args()
    # same defaults as adaptive_attack.py, so the c2 / gap attackers are the models of Table (adaptive)
    a = argparse.Namespace(dataset=cli.dataset, model="vibcnn", data_dir=cli.data_dir,
                           calib_draw="representative", sig_len=1024, epochs=30, lr=2e-3, batch=128,
                           bits=8, poison_rate=0.15, target_class=cli.target_class, trig_amp=0.6,
                           trig_freq=0.11, trig_kind="burst")
    seeds = [int(x) for x in cli.seeds.split(",")]; lams = [float(x) for x in cli.lams.split(",")]
    res = {}
    for att in cli.attackers.split(","):
        rows = {lam: [] for lam in lams}
        for seed in seeds:
            s = AA.setup(a, seed)
            for lam in lams:
                model = VibCNN(n_classes=s["nclass"], seed=seed)
                train_adaptive_multi(model, s["Xtr"], s["ytr_t"], s["Xtrig"], s["X_tgt_clean"], s["tgt"],
                                     a.epochs, a.lr, a.batch, seed, lam, ATTACKERS[att])
                rows[lam].append(score_point(model, s, a.bits))
            print(f"  attacker={att} seed {seed} done", flush=True)
        table = []
        for lam in lams:
            row = {"lam": lam, "per_seed": rows[lam]}
            for k in rows[lam][0]:
                v = np.array([m[k] for m in rows[lam]], float)
                row[k] = round(float(v.mean()), 4); row[k + "_std"] = round(float(v.std()), 4)
            table.append(row)
        res[att] = table

    lines = [f"# Multi-layer CCM vs train-time adaptive attackers (dataset={cli.dataset}, vibcnn, INT8, "
             f"seeds={seeds}; mean over seeds; AUROC / TPR@1%FPR)", ""]
    for att, table in res.items():
        lines += [f"attacker evades: {att}",
                  f"{'lam':6}{'clean':8}{'ASR':8}" + "".join(f"{k:14}" for k in SCORES)]
        for r in table:
            lines.append(f"{r['lam']:<6g}{r['clean']:<8.2f}{r['asr']:<8.2f}" + "".join(
                f"{r['auroc_' + k]:.2f} / {r['tpr1_' + k]:.2f}   " for k in SCORES))
        lines.append("")
    report = "\n".join(lines); print("\n" + report)
    os.makedirs(cli.out, exist_ok=True)
    tag = f"multilayer_{cli.dataset}_vibcnn"
    open(os.path.join(cli.out, tag + ".txt"), "w").write(report)
    json.dump({"config": {**vars(a), "seeds": seeds, "lams": lams}, "results": res},
              open(os.path.join(cli.out, tag + ".json"), "w"), indent=2)
    print(f"Saved -> {os.path.abspath(cli.out)}/{tag}.{{txt,json}}")


if __name__ == "__main__":
    main()
