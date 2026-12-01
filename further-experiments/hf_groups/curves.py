"""Check the plain-mean equations of experiment_1/fewshot_mean (RESULTS.md section 2a) on public groups of updates.

The equations. Model: every update is the shared update M plus its own noise, and the noise of different updates is
independent. With E = mean |dW_i|^2, S = |M|^2 and rho = (E - S) / S, the plain mean of n updates has

    squared size  S + (E - S) / n        size relative to M:  sqrt(1 + rho / n)     (it shrinks towards |M|)
    cosine with M                        1 / sqrt(1 + rho / n)
    LoRAs for a cosine c                 rho c^2 / (1 - c^2)

Input: out/<group>/gram.npz + meta.json from gram.py / w2w.py (K[i, j] = <dW_i, dW_j>), so everything here is cheap.

What is tested, per group (whole model as one vector; rho also per module type and per layer):
  random    random subsets of n against the mean of all the others. NOTE: with S taken from all pairs, the AVERAGE over
            random subsets equals the formula by algebra (E|mean_n|^2 = S + (E - S)/n holds for any set of vectors).
            What can fail is the single subset: the spread over subsets is reported.
  few       S, E and rho from n0 updates alone, then the predicted size of the mean of all the OTHER updates against the
            measured one. This is the honest form of "the size shrinks as the formula says": it fails when the n0 are
            not like the rest.
  natural   subsets that come with the group (same recipe, same uploader, same task family, same run ...): size of
            their mean against the formula. It fails when the members of a subset share noise.
  order     windows of consecutive items (training steps of one run, upload time, task number).
  pairs     cosine between the noise parts of two updates (0 if independent) and near-copies.

Usage: python curves.py [GROUP ...] [--data DIR] [--draws 200]     writes results/<group>.json and prints a summary
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse, collections, json, time
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("groups", nargs="*")
ap.add_argument("--data", default=f"{H}/out")
ap.add_argument("--draws", type=int, default=200)
ap.add_argument("--seed", type=int, default=20261201)
args = ap.parse_args()
os.makedirs(f"{H}/results", exist_ok=True)
T0 = time.time()
C90, C99 = 0.81 / 0.19, 0.99 ** 2 / (1 - 0.99 ** 2)


def q3(x, qs=(10, 50, 90)):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.percentile(x, qs)] if len(x) else [None] * len(qs)


class G:
    """A Gram matrix with the sums the tests need."""
    def __init__(self, K):
        self.K = np.asarray(K, dtype=np.float64)
        self.N = len(self.K)
        self.d = np.diag(self.K).copy()
        self.r = self.K.sum(1)
        self.tot = self.r.sum()
        self.E = self.d.mean()
        self.S = (self.tot - self.d.sum()) / (self.N * (self.N - 1))
        self.rho = (self.E - self.S) / self.S if self.S > 0 else float("inf")

    def sub(self, idx):
        """-> n, sum of K inside idx, sum of K between idx and everything, sum of |dW|^2 in idx."""
        idx = np.asarray(idx)
        return len(idx), self.K[np.ix_(idx, idx)].sum(), self.r[idx].sum(), self.d[idx].sum()

    def stats(self, idx):
        """Mean of idx against the mean of all the others: squared sizes and inner product."""
        n, sAA, rA, dA = self.sub(idx)
        m = self.N - n
        return {"n": n, "qA": sAA / n ** 2, "ip": (rA - sAA) / (n * m), "qR": (self.tot - 2 * rA + sAA) / m ** 2, "eA": dA / n}

    def summary(self):
        S, E, N = self.S, self.E, self.N
        ok = S > 0
        return {"N": N, "E": float(E), "S": float(S), "shared_share": float(S / E), "rho": float(self.rho) if ok else None,
                "n_cos0.9": float(self.rho * C90) if ok else None, "n_cos0.99": float(self.rho * C99) if ok else None,
                "cos_of_group_mean": float(1 / np.sqrt(1 + self.rho / N)) if ok else None,
                "size_cv": float(np.std(np.sqrt(self.d)) / np.mean(np.sqrt(self.d)))}


def formula(E, S, n, m):
    """cosine and size ratio of a mean of n against a mean of m other updates."""
    a, b = S + (E - S) / n, S + (E - S) / m
    return S / np.sqrt(a * b), np.sqrt(a / b)


def test_random(g, rng, draws):
    out = {}
    n = 1
    while n <= g.N // 2:
        D = int(min(draws, max(20, 40000 // n)))
        cs, sz, q = [], [], []
        for _ in range(D):
            s = g.stats(rng.choice(g.N, n, replace=False))
            cs.append(s["ip"] / np.sqrt(s["qA"] * s["qR"])); sz.append(np.sqrt(s["qA"] / s["qR"])); q.append(s["qA"])
        fc, fs = formula(g.E, g.S, n, g.N - n)
        out[n] = {"draws": D, "cos": float(np.mean(cs)), "cos_sd": float(np.std(cs)), "cos_formula": float(fc),
                  "size": float(np.mean(sz)), "size_sd": float(np.std(sz)), "size_formula": float(fs),
                  "sq_size_over_formula": float(np.mean(q) / (g.S + (g.E - g.S) / n)),
                  "size_p10_p90_over_formula": [float(v / fs) for v in np.percentile(sz, [10, 90])],
                  "cos_p10_p90": [float(v) for v in np.percentile(cs, [10, 90])]}
        n *= 2
    return out


def test_few(g, rng, draws):
    """S and E from n0 updates alone -> rho, and the predicted size of the mean of all the others."""
    out = {}
    for n0 in (2, 4, 8, 16, 32, 64):
        if n0 > g.N // 4:
            break
        rr, ps, bad = [], [], 0
        for _ in range(draws):
            s = g.stats(rng.choice(g.N, n0, replace=False))
            S0 = (n0 * s["qA"] - s["eA"]) / (n0 - 1)          # mean over the pairs inside the subset
            pred = S0 + (s["eA"] - S0) / (g.N - n0)
            if S0 <= 0 or pred <= 0:
                bad += 1
                continue
            rr.append((s["eA"] - S0) / S0 / g.rho if np.isfinite(g.rho) else np.nan)
            ps.append(np.sqrt(pred / s["qR"]))
        out[n0] = {"rho_ratio_p10_50_90": q3(rr), "pred_size_of_rest_ratio_p10_50_90": q3(ps), "no_answer": bad / draws}
    return out


def test_natural(g, labels, min_n=4):
    out = {}
    keys = sorted({k for l in labels for k in l})
    for key in keys:
        if key in ("order", "stamp"):
            continue
        lev = collections.defaultdict(list)
        for i, l in enumerate(labels):
            if l.get(key) is not None:
                lev[str(l[key])].append(i)
        lev = {k: np.array(v) for k, v in lev.items() if len(v) >= 2}
        if len(lev) < 2 or max(len(v) for v in lev.values()) > 0.98 * g.N:
            continue
        w_sum = w_cnt = 0.0
        rows = []
        for k, idx in lev.items():
            n, sAA, rA, dA = g.sub(idx)
            w_sum += sAA - dA; w_cnt += n * (n - 1)
            if n >= min_n and n <= g.N - min_n:
                s = g.stats(idx)
                fc, fs = formula(s["eA"], g.S, n, g.N - n) if g.S > 0 else (np.nan, np.nan)
                rows.append({"level": k, "n": n, "S_within": float((sAA - dA) / (n * (n - 1))),
                             "size_over_formula": float(np.sqrt(s["qA"] / (g.S + (s["eA"] - g.S) / n))) if g.S > 0 else None,
                             "cos": float(s["ip"] / np.sqrt(s["qA"] * s["qR"])), "cos_formula": float(fc),
                             "shrink": float(np.sqrt(s["qA"] / s["eA"])), "shrink_formula": float(np.sqrt((g.S + (s["eA"] - g.S) / n) / s["eA"])) if g.S > 0 else None})
        S_w = w_sum / w_cnt
        labelled = np.concatenate(list(lev.values()))
        nl = len(labelled)
        tot_l = g.K[np.ix_(labelled, labelled)].sum() - g.d[labelled].sum()
        S_b = (tot_l - w_sum) / (nl * (nl - 1) - w_cnt) if nl * (nl - 1) > w_cnt else None
        out[key] = {"levels": len(lev), "levels_tested": len(rows), "S_within": float(S_w), "S_between": None if S_b is None else float(S_b),
                    "within_over_between": None if not S_b or S_b <= 0 else float(S_w / S_b),
                    "size_over_formula_p10_50_90": q3([r["size_over_formula"] for r in rows if r["size_over_formula"]]),
                    "cos_minus_formula_p10_50_90": q3([r["cos"] - r["cos_formula"] for r in rows]),
                    "rows": sorted(rows, key=lambda r: -r["n"])[:60]}
    return out


def test_order(g, labels):
    """Windows of consecutive items, inside each trajectory if there is a 'traj' label, else over the whole group."""
    if not any("order" in l and l.get("order") is not None for l in labels):
        return {}
    seqs = collections.defaultdict(list)
    has_traj = any(l.get("traj") for l in labels)
    for i, l in enumerate(labels):
        if l.get("order") is None or (has_traj and not l.get("traj")):
            continue
        seqs[l.get("traj") if has_traj else "all"].append((l["order"], i))
    out = {"by": "trajectory" if has_traj else "whole group", "sequences": len(seqs), "n": {}}
    n = 2
    while True:
        rs, cd, sh, shf = [], [], [], []
        for seq in seqs.values():
            idx = np.array([i for _, i in sorted(seq)])
            if n > len(idx) or n > g.N // 2:
                continue
            starts = range(0, len(idx) - n + 1, n)
            for a in list(starts)[:64]:
                s = g.stats(idx[a:a + n])
                if g.S > 0:
                    fc, _ = formula(s["eA"], g.S, n, g.N - n)
                    rs.append(np.sqrt(s["qA"] / (g.S + (s["eA"] - g.S) / n)))
                    cd.append(s["ip"] / np.sqrt(s["qA"] * s["qR"]) - fc)
                    shf.append(np.sqrt((g.S + (s["eA"] - g.S) / n) / s["eA"]))
                sh.append(np.sqrt(s["qA"] / s["eA"]))
        if not sh:
            break
        out["n"][n] = {"windows": len(sh), "size_over_formula_p10_50_90": q3(rs), "cos_minus_formula_p10_50_90": q3(cd),
                       "shrink": float(np.mean(sh)), "shrink_formula": float(np.mean(shf)) if shf else None}
        n *= 2
    return out


def test_pairs(g):
    N, K = g.N, g.K
    m = (g.r - g.d) / (N - 1)                              # <dW_i, M>, from the others
    e = g.d - 2 * m + g.S                                  # noise energy of update i
    C = K - m[:, None] - m[None, :] + g.S
    iu = np.triu_indices(N, 1)
    ok = (e[iu[0]] > 0) & (e[iu[1]] > 0)
    c = C[iu][ok] / np.sqrt(e[iu[0]][ok] * e[iu[1]][ok])
    raw = K[iu] / np.sqrt(g.d[iu[0]] * g.d[iu[1]])
    dup = raw > 0.999
    return {"noise_cos_rms": float(np.sqrt(np.mean(c ** 2))), "noise_cos_p1_50_99_99.9": q3(c, (1, 50, 99, 99.9)),
            "noise_cos_mean": float(c.mean()), "pairs_noise_cos_gt_0.2": float((c > 0.2).mean()),
            "pairs_noise_cos_gt_0.5": float((c > 0.5).mean()), "pairs_noise_cos_gt_0.9": float((c > 0.9).mean()),
            "copies_pairs_cos_gt_0.999": int(dup.sum()), "copies_items": int(len(set(iu[0][dup]) | set(iu[1][dup]))),
            "raw_cos_p1_50_99": q3(raw, (1, 50, 99)), "noise_share_of_energy_median": float(np.median(e / g.d))}


def test_within(g, labels, rng, draws, min_n=24):
    """The same tests inside each natural subset with at least min_n members (one recipe, one task, one run ...)."""
    out = {}
    for key in sorted({k for l in labels for k in l}):
        if key in ("order", "stamp"):
            continue
        lev = collections.defaultdict(list)
        for i, l in enumerate(labels):
            if l.get(key) is not None:
                lev[str(l[key])].append(i)
        lev = {k: np.array(v) for k, v in lev.items() if len(v) >= min_n}
        if not lev or max(len(v) for v in lev.values()) > 0.98 * g.N:
            continue
        rows = []
        for k, idx in sorted(lev.items(), key=lambda kv: -len(kv[1]))[:48]:
            h = G(g.K[np.ix_(idx, idx)])
            row = {"level": k, **h.summary()}
            if h.S > 0:
                n8 = 8 if h.N >= 32 else 4
                row["few_n0"] = n8
                row["few"] = test_few(h, rng, draws).get(n8)
                r = test_random(h, rng, min(draws, 100))
                row["random_n8_size_p10_p90_over_formula"] = r[8]["size_p10_p90_over_formula"] if 8 in r else None
                row["pairs_noise_cos_rms"] = test_pairs(h)["noise_cos_rms"]
            rows.append(row)
        out[key] = rows
    return out


def test_pop(pop, meta):
    """weights2weights: the curve from all rows (blocks of a random order), per level n."""
    Nall = meta["n_rows_used"]
    E = float(pop["E_mod"].sum())
    T2 = float(pop["T2_mod"].sum())
    S = (T2 - Nall * E) / (Nall * (Nall - 1))
    rho = (E - S) / S
    out = {"N": Nall, "E": E, "S": S, "rho": rho, "shared_share": S / E, "n_cos0.9": rho * C90, "n_cos0.99": rho * C99,
           "cos_of_group_mean": float(1 / np.sqrt(1 + rho / Nall)), "levels": {}}
    for n in [int(v) for v in pop["levels"]]:
        e, q, ip = pop[f"e_{n}"].sum(1), pop[f"q_{n}"].sum(1), pop[f"ip_{n}"].sum(1)
        full = np.arange(len(q)) < Nall // n                 # blocks that lie completely inside the rows used
        e, q, ip = e[full], q[full], ip[full]
        m = Nall - n
        qA, ipm, qR = q / n ** 2, (ip - q) / (n * m), (T2 - 2 * ip + q) / m ** 2
        fc, fs = formula(E, S, n, m)
        cs, sz = ipm / np.sqrt(qA * qR), np.sqrt(qA / qR)
        row = {"blocks": len(q), "cos": float(cs.mean()), "cos_sd": float(cs.std()), "cos_formula": float(fc),
               "size": float(sz.mean()), "size_sd": float(sz.std()), "size_formula": float(fs),
               "size_p10_p90_over_formula": [float(v / fs) for v in np.percentile(sz, [10, 90])]}
        if n >= 2:                                         # S, E and rho from the block alone
            eA = e / n
            S0 = (n * qA - eA) / (n - 1)
            good = S0 > 0
            pred = S0 + (eA - S0) / m
            row["rho_ratio_p10_50_90"] = q3(((eA - S0) / S0 / rho)[good])
            row["pred_size_of_rest_ratio_p10_50_90"] = q3(np.sqrt(pred[good] / qR[good]))
            row["no_answer"] = float(1 - good.mean())
        out["levels"][n] = row
    return out


def run(name):
    d = f"{args.data}/{name}"
    meta = json.load(open(f"{d}/meta.json"))
    z = np.load(f"{d}/gram.npz")
    rng = np.random.RandomState(args.seed)
    g = G(z["K_whole"])
    labels = meta["labels"]
    res = {"name": name, "what": meta.get("what"), "population": meta.get("population"), "n_dropped": len(meta.get("dropped", [])),
           "whole": g.summary(), "random": test_random(g, rng, args.draws), "few": test_few(g, rng, args.draws),
           "natural": test_natural(g, labels), "order": test_order(g, labels), "pairs": test_pairs(g),
           "within": test_within(g, labels, rng, args.draws), "type": {}, "layer": {}}
    for key, names, arr in (("type", meta["types"], z["K_type"]), ("layer", meta["layers"], z["K_layer"])):
        for k, nm in enumerate(names):
            if np.diag(arr[k]).sum() > 0:
                res[key][nm] = G(arr[k]).summary()
    if meta.get("rank"):
        res["recipes"] = dict(collections.Counter(f"r{r} a{a}" for r, a in zip(meta["rank"], meta["alpha"])).most_common(6))
    if os.path.exists(f"{d}/pop.npz"):
        res["population_curve"] = test_pop(np.load(f"{d}/pop.npz"), meta)
    json.dump(res, open(f"{H}/results/{name}.json", "w"), indent=1)
    return res


def show(res):
    w = res["whole"]
    print(f"\n=== {res['name']}: {res['what']}")
    if w["rho"] is None:
        print(f"  N {w['N']}: no shared part (S = {w['S']:.3g} <= 0)")
        return
    print(f"  N {w['N']} (dropped {res['n_dropped']}) | shared share {100 * w['shared_share']:.2f}% | rho {w['rho']:.2f} | "
          f"cosine 0.9 needs {w['n_cos0.9']:.0f}, 0.99 needs {w['n_cos0.99']:.0f} | group mean has cosine {w['cos_of_group_mean']:.4f} | "
          f"spread of sizes {100 * w['size_cv']:.0f}%")
    print("  random subsets against the mean of the others:  n | cosine measured / formula (sd over subsets) | size measured / formula (10%..90% of subsets, relative to formula)")
    for n, r in res["random"].items():
        print(f"    {int(n):5d} | {r['cos']:.4f} / {r['cos_formula']:.4f} ({r['cos_sd']:.4f}) | {r['size']:.3f} / {r['size_formula']:.3f} "
              f"({r['size_p10_p90_over_formula'][0]:.2f}..{r['size_p10_p90_over_formula'][1]:.2f})")
    print("  from n0 updates alone:  n0 | rho estimate / true (10%, median, 90%) | predicted size of the mean of the others / measured | no answer")
    for n0, r in res["few"].items():
        a, b = r["rho_ratio_p10_50_90"], r["pred_size_of_rest_ratio_p10_50_90"]
        if a[1] is not None:
            print(f"    {int(n0):5d} | {a[0]:.2f} {a[1]:.2f} {a[2]:.2f} | {b[0]:.2f} {b[1]:.2f} {b[2]:.2f} | {100 * r['no_answer']:.0f}%")
    for key, r in res["natural"].items():
        a, c = r["size_over_formula_p10_50_90"], r["cos_minus_formula_p10_50_90"]
        wb = r["within_over_between"]
        print(f"  natural subsets by {key}: {r['levels']} levels ({r['levels_tested']} tested); shared energy inside / across "
              f"{'%.2f' % wb if wb else 'n/a'}; size of the subset mean / formula {a[0] and '%.2f' % a[0]} {a[1] and '%.2f' % a[1]} {a[2] and '%.2f' % a[2]}; "
              f"cosine minus formula {c[1] and '%+.3f' % c[1]}")
    if res["order"]:
        print(f"  consecutive windows ({res['order']['by']}):  n | windows | size / formula (10%, median, 90%) | size of mean / size of one: measured, formula")
        for n, r in res["order"]["n"].items():
            a = r["size_over_formula_p10_50_90"]
            print(f"    {int(n):5d} | {r['windows']:4d} | {a[0]:.2f} {a[1]:.2f} {a[2]:.2f} | {r['shrink']:.3f}, {r['shrink_formula']:.3f}")
    p = res["pairs"]
    print(f"  pairs: noise cosine rms {p['noise_cos_rms']:.3f}, 1% / median / 99% / 99.9%: " + " / ".join(f"{v:+.3f}" for v in p["noise_cos_p1_50_99_99.9"]) +
          f"; above 0.5: {100 * p['pairs_noise_cos_gt_0.5']:.3f}% of pairs; near-copies (cosine > 0.999): {p['copies_pairs_cos_gt_0.999']} pairs, {p['copies_items']} items")
    for key, rows in res["within"].items():
        ok = [r for r in rows if r.get("rho") is not None]
        if not ok:
            continue
        print(f"  inside each subset by {key} ({len(ok)} subsets with a shared part, of {len(rows)}):  subset | N | shared share | rho | "
              f"from {ok[0]['few_n0']} alone: rho est / true, predicted size of the rest / measured (10%, median, 90%) | random 8: size / formula 10%..90% | noise cosine rms")
        for r in ok[:14]:
            f = r["few"] or {}
            a, b = f.get("rho_ratio_p10_50_90", [None] * 3), f.get("pred_size_of_rest_ratio_p10_50_90", [None] * 3)
            rs = r.get("random_n8_size_p10_p90_over_formula")
            print(f"    {r['level'][:44]:44s} | {r['N']:4d} | {100 * r['shared_share']:5.1f}% | {r['rho']:7.2f} | "
                  + (f"{a[0]:.2f} {a[1]:.2f} {a[2]:.2f}, {b[0]:.2f} {b[1]:.2f} {b[2]:.2f}" if a[1] is not None else "no answer") + " | "
                  + (f"{rs[0]:.2f}..{rs[1]:.2f}" if rs else "-") + f" | {r['pairs_noise_cos_rms']:.3f}")
    for key in ("type", "layer"):
        rr = [(k, v["rho"]) for k, v in res[key].items() if v["rho"] is not None]
        if rr:
            lo, hi = min(rr, key=lambda t: t[1]), max(rr, key=lambda t: t[1])
            print(f"  rho by {key}: {lo[1]:.2f} ({lo[0]}) to {hi[1]:.2f} ({hi[0]}), median {np.median([v for _, v in rr]):.2f}")
    if "population_curve" in res:
        pc = res["population_curve"]
        print(f"  ALL {pc['N']} rows: shared share {100 * pc['shared_share']:.2f}% | rho {pc['rho']:.2f} | cosine 0.9 needs {pc['n_cos0.9']:.0f}, "
              f"0.99 needs {pc['n_cos0.99']:.0f} | mean of all has cosine {pc['cos_of_group_mean']:.5f}")
        print("    n | blocks | cosine measured / formula | size measured / formula (10%..90%) | rho from the block alone / true | predicted size of the rest / measured")
        for n, r in pc["levels"].items():
            ex = ""
            if "rho_ratio_p10_50_90" in r and r["rho_ratio_p10_50_90"][1] is not None:
                a, b = r["rho_ratio_p10_50_90"], r["pred_size_of_rest_ratio_p10_50_90"]
                ex = f" | {a[0]:.2f} {a[1]:.2f} {a[2]:.2f} | {b[0]:.2f} {b[1]:.2f} {b[2]:.2f}"
            print(f"    {int(n):6d} | {r['blocks']:3d} | {r['cos']:.4f} / {r['cos_formula']:.4f} | {r['size']:.3f} / {r['size_formula']:.3f} "
                  f"({r['size_p10_p90_over_formula'][0]:.2f}..{r['size_p10_p90_over_formula'][1]:.2f}){ex}")


names = args.groups or sorted(n for n in os.listdir(args.data) if os.path.exists(f"{args.data}/{n}/gram.npz"))
for name in names:
    show(run(name))
print(f"\n[{time.time() - T0:.0f}s] wrote results/*.json")
