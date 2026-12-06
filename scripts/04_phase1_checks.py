"""Step 4: robustness checks behind the headline numbers (Phase 1).

  P1  Calibration at 80 / 90 / 95%: overall, calm vs stress, per trust bucket, per volatility regime.
  P2  Library baselines (MAPIE): split conformal (should match ours) and conformalized quantile regression.
  P3  Walk-forward: refit and recalibrate every month. Does retraining alone fix coverage, or is ACI needed?
  P4  Attack seeds: repeat E3 over 10 random draws of attacked days and fake posts -> mean +- std.
"""
import json
import time
import warnings

import lightgbm as lgb
import matplotlib
import matplotlib.dates
import numpy as np
import pandas as pd
from mapie.regression import ConformalizedQuantileRegressor, SplitConformalRegressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trustband.config import load_config
from trustband.conformal import online_conformal
from trustband.evaluate import coverage_by_group, coverage_stats, daily_rank_ic
from trustband.experiments import between, evaluate_attack, monthly_windows, price_only_columns, walk_forward
from trustband.features import FEATURE_SETS, build_panel
from trustband.models import fit_mean_and_scale, predict

warnings.filterwarnings("ignore", message="X does not have valid feature names")
LEVELS = [0.80, 0.90, 0.95]
N_SEEDS = 10


def band_row(te, yh, half, stress, groups: dict, **labels) -> dict:
    """Coverage summary for one band: overall, worst 20-day window, stress windows, and per group."""
    r, roll = coverage_stats(te.date, te.y, yh, half, stress, "")
    r.pop("method")
    hit = np.abs(te.y.values - yh) <= half
    out = {**labels, **r}
    for gname, g in groups.items():
        out.update({f"cov[{gname}={k}]": v for k, v in coverage_by_group(hit, g).items()})
    return out, roll


def main():
    t0 = time.time()
    cfg = load_config()
    proc, out = cfg["paths"]["processed_dir"], cfg["paths"]["results_dir"]
    per, cc, tcfg, params = cfg["periods"], cfg["conformal"], cfg["trust"], cfg["lightgbm"]
    stress = cfg["stress_windows"]
    conf_kw = dict(alpha=cc["alpha"], gamma=cc["gamma"], window=cc["window"])

    px = pd.read_pickle(proc / "prices.pkl")
    tw = pd.read_pickle(proc / "tweets_sent.pkl")
    templates = pd.read_pickle(proc / "attack_templates.pkl")
    data = build_panel(px, tw, per["train"][0], per["test"][1], tcfg)
    tr, ca, te = between(data, per["train"]), between(data, per["calibration"]), between(data, per["test"])
    models = {name: fit_mean_and_scale(tr, feats, params) for name, feats in FEATURE_SETS.items()}

    in_stress = np.zeros(len(te), bool)
    for a, b in stress.values():
        in_stress |= ((te.date >= a) & (te.date <= b)).values
    groups = {
        "period": np.where(in_stress, "stress", "calm"),
        "trust": np.select([te.has_tw.values == 0, te.trust.fillna(1).values < tcfg["gate_threshold"]],
                           ["no tweets", "low"], "high"),
        "vol": pd.qcut(te.rv20, 3, labels=["low", "mid", "high"]).astype(str).values,
    }
    print({k: pd.Series(v).value_counts().to_dict() for k, v in groups.items()})

    # ---------------- P1 + P2: calibration at three levels, ours vs MAPIE
    calib, agree, rolls = [], [], {}
    for name, feats in FEATURE_SETS.items():
        yh_c, sg_c = predict(models[name], ca, feats)
        yh, sg = predict(models[name], te, feats)
        cal_abs = np.abs(ca.y.values - yh_c)
        mapie_split = SplitConformalRegressor(models[name][0], confidence_level=LEVELS, prefit=True)
        mapie_split.conformalize(ca[feats], ca.y)
        _, pis = mapie_split.predict_interval(te[feats])
        for k, level in enumerate(LEVELS):
            a = round(1 - level, 2)
            ours_abs = online_conformal(te.date, te.y, yh, np.ones(len(te)), cal_abs, adaptive=False, alpha=a)
            mapie_half = (pis[:, 1, k] - pis[:, 0, k]) / 2
            agree.append({"features": name, "target": level, "max_abs_halfwidth_diff": float(np.max(np.abs(ours_abs - mapie_half))),
                          "coverage_ours": float(np.mean(np.abs(te.y - yh) <= ours_abs)),
                          "coverage_mapie": float(np.mean((te.y >= pis[:, 0, k]) & (te.y <= pis[:, 1, k])))})
            variants = {
                "split-abs (MAPIE)": (yh, mapie_half),
                "split-norm": (yh, online_conformal(te.date, te.y, yh, sg, cal_abs / sg_c, adaptive=False,
                                                    alpha=a, gamma=cc["gamma"], window=cc["window"])),
                "aci-norm": (yh, online_conformal(te.date, te.y, yh, sg, cal_abs / sg_c, adaptive=True,
                                                  alpha=a, gamma=cc["gamma"], window=cc["window"])),
            }
            if name == "trust":
                qms = [lgb.LGBMRegressor(objective="quantile", alpha=q, **params).fit(tr[feats], tr.y)
                       for q in (a / 2, 1 - a / 2, 0.5)]
                cqr = ConformalizedQuantileRegressor(qms, confidence_level=level, prefit=True)
                _, cpis = cqr.conformalize(ca[feats], ca.y).predict_interval(te[feats])
                lo, hi = cpis[:, 0, 0], cpis[:, 1, 0]
                variants["CQR (MAPIE)"] = ((lo + hi) / 2, (hi - lo) / 2)
            for method, (yc, half) in variants.items():
                row, roll = band_row(te, yc, half, stress, groups, features=name, method=method, target=level)
                calib.append(row)
                if name == "trust" and level == 0.90:
                    rolls[method] = roll
    calib, agree = pd.DataFrame(calib), pd.DataFrame(agree)
    print("\nP2 MAPIE agreement\n", agree.round(4).to_string(index=False))
    show = ["features", "method", "target", "coverage", "width_pct", "worst_20d_cov", "cov[period=stress]",
            "cov[trust=low]", "cov[vol=high]"]
    print("\nP1 calibration\n", calib[show].round(3).to_string(index=False))
    print(f"[{time.time() - t0:.0f}s]")

    # ---------------- P3: walk-forward refit + monthly recalibration
    wins = monthly_windows(per["train"][0], per["test"])
    wf_rows = []
    for name, feats in FEATURE_SETS.items():
        yh, sg = predict(models[name], te, feats)
        yh_c, sg_c = predict(models[name], ca, feats)
        cal_norm = np.abs(ca.y.values - yh_c) / sg_c
        wf = walk_forward(data, te, feats, params, wins, alphas=(cc["alpha"],))
        variants = {
            "fixed model / split-norm": (yh, online_conformal(te.date, te.y, yh, sg, cal_norm, adaptive=False, **conf_kw)),
            "fixed model / aci-norm": (yh, online_conformal(te.date, te.y, yh, sg, cal_norm, **conf_kw)),
            "monthly refit+recal / split-norm": (wf["yhat"], wf["half_recal"][cc["alpha"]]),
            "monthly refit / aci-norm": (wf["yhat"], online_conformal(te.date, te.y, wf["yhat"], wf["sigma"],
                                                                      wf["first_cal_scores"], **conf_kw)),
        }
        for method, (yc, half) in variants.items():
            row, roll = band_row(te, yc, half, stress, {}, features=name, method=method)
            if name == "trust" and method.startswith("monthly refit+recal"):
                rolls["monthly refit + recal"] = roll
            row["rank_ic"] = daily_rank_ic(te.assign(p=yc), "p", "y")
            wf_rows.append(row)
        print(f"  walk-forward {name} done [{time.time() - t0:.0f}s]")
    wf_df = pd.DataFrame(wf_rows)
    print("\nP3 walk-forward\n", wf_df.round(3).to_string(index=False))

    # ---------------- P4: attack seeds
    acfg = cfg["attacks"]
    pidx = pd.MultiIndex.from_frame(data[["ticker", "date"]])
    price_cols = price_only_columns(data)
    seed_rows = []
    for s in range(N_SEEDS):
        rng = np.random.default_rng(1000 + s)
        for kind in acfg["kinds"]:
            rows = evaluate_attack(kind, tw, te, ca, models, templates, rng, price_cols=price_cols, pidx=pidx,
                                   test_period=per["test"], trust_cfg=tcfg, attack_cfg=acfg, conf_kw=conf_kw,
                                   target_seed=2000 + s)
            seed_rows += [{"seed": s, **r} for r in rows]
        print(f"  attack seed {s} done [{time.time() - t0:.0f}s]")
    seeds = pd.DataFrame(seed_rows)
    seeds["width_uplift"] = seeds.width_attacked / seeds.width_clean - 1
    summ = seeds.groupby(["attack", "model"], sort=False)[
        ["width_uplift", "cov_attacked", "cov_clean", "shift_bp_attacked", "hijack_rate"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    print("\nP4 attack seeds (mean, std over", N_SEEDS, "seeds)\n", summ.round(3).to_string(index=False))

    # ---------------- outputs
    calib.to_csv(out / "p1_calibration.csv", index=False)
    agree.to_csv(out / "p2_mapie_agreement.csv", index=False)
    wf_df.to_csv(out / "p3_walk_forward.csv", index=False)
    seeds.to_csv(out / "p4_attack_seeds.csv", index=False)
    summ.to_csv(out / "p4_attack_summary.csv", index=False)
    with open(out / "phase1_meta.json", "w") as f:
        json.dump({"levels": LEVELS, "n_seeds": N_SEEDS, "group_sizes": {k: pd.Series(v).value_counts().to_dict()
                   for k, v in groups.items()}, "runtime_s": round(time.time() - t0)}, f, indent=2)
    pd.DataFrame(rolls).to_csv(out / "p1_rolling_coverage.csv")
    plot_overview(calib, rolls, stress, out / "phase1_overview.png")
    print(f"done in {time.time() - t0:.0f}s")


STYLES = {"split-abs (MAPIE)": ("static split (MAPIE)", "#c0392b"), "CQR (MAPIE)": ("CQR (MAPIE)", "#8e44ad"),
          "monthly refit + recal": ("monthly refit + recalibrate", "#7f8c8d"), "aci-norm": ("adaptive (ours)", "#1f5fbf")}


def plot_overview(calib: pd.DataFrame, rolls: dict, stress: dict, path):
    """Left: rolling 20-day coverage of 90% bands. Right: promised vs delivered coverage in stress windows."""
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 6.5})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.45), gridspec_kw={"width_ratios": [1.9, 1]})
    for key, (label, c) in STYLES.items():
        if key in rolls:
            rolls[key].plot(ax=a, color=c, lw=1.3 if key == "aci-norm" else 1.0, label=label)
    a.axhline(0.90, ls="--", c="k", lw=0.8)
    for lo, hi in stress.values():
        a.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color="grey", alpha=0.15, lw=0)
    a.set_ylabel("rolling 20-day coverage")
    a.set_xlabel("")
    a.set_title("(a) 90% bands over the test year (grey = stress windows)")
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    a.tick_params(axis="x", labelrotation=0)
    for t in a.get_xticklabels():
        t.set_horizontalalignment("center")
    d = calib[calib.features == "trust"]
    b.plot([0.79, 0.96], [0.79, 0.96], ls="--", c="k", lw=0.8)
    for key, (label, c) in STYLES.items():
        g = d[d.method == key]
        if len(g):
            b.plot(g.target, g["cov[period=stress]"], marker="o", ms=3, c=c, lw=1.1)
    b.set_xticks([0.80, 0.90, 0.95])
    b.set_xlabel("promised coverage")
    b.set_ylabel("delivered in stress windows")
    b.set_title("(b) calibration under stress")
    b.text(0.80, 0.815, "perfect calibration", rotation=24, fontsize=6, color="0.3")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, handlelength=1.6)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.4, rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=220)


if __name__ == "__main__":
    main()
