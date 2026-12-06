"""Building blocks shared by the experiment scripts: period slicing, attack evaluation, walk-forward."""
from __future__ import annotations

import numpy as np
import pandas as pd

from trustband.attacks import inject_attack
from trustband.conformal import online_conformal
from trustband.features import FEATURE_SETS, PRICE, text_features
from trustband.models import fit_mean_and_scale, predict


def between(df: pd.DataFrame, period) -> pd.DataFrame:
    return df[(df.date >= period[0]) & (df.date <= period[1])].reset_index(drop=True)


def price_only_columns(data: pd.DataFrame) -> pd.DataFrame:
    """The panel without its text columns, so attacked text features can be re-attached."""
    text_cols = set(sum(FEATURE_SETS.values(), [])) - set(PRICE)
    return data.drop(columns=[c for c in data.columns if c in text_cols])


def evaluate_attack(kind, tw, te, ca, models, templates, rng, *, price_cols, pidx, test_period,
                    trust_cfg, attack_cfg, conf_kw, target_seed) -> list[dict]:
    """Inject one attack into the test period and score naive vs trust-aware bands on it.

    Returns one row per model variant: how far the forecast moved in the attacker's direction,
    how often its sign flipped to the attacker's side, and coverage / width on attacked vs clean days.
    """
    tw_att, tgt = inject_attack(tw, te, kind, templates, rng, attack_cfg["fraction"],
                                attack_cfg["min_posts"], target_seed)
    data_att = pd.concat([price_cols.set_index(["ticker", "date"]), text_features(tw_att, pidx, trust_cfg)],
                         axis=1).reset_index()
    te_att = between(data_att, test_period)
    key = te_att.merge(tgt, on=["ticker", "date"], how="left")
    is_att = key["dir"].notna().values
    sign = np.where(key["dir"] == "pump", 1, -1)
    rows = []
    for name in ["naive", "trust"]:
        feats = FEATURE_SETS[name]
        yh0, _ = predict(models[name], te, feats)
        yh1, sg1 = predict(models[name], te_att, feats)
        yh_c, sg_c = predict(models[name], ca, feats)
        cal_norm = np.abs(ca["y"].values - yh_c) / sg_c
        variants = [("aci", yh1, online_conformal(te_att.date, te_att.y, yh1, sg1, cal_norm, **conf_kw))]
        if name == "trust":
            # trust gate: low-trust days fall back to the price-only model and get their own bucket
            low = te_att["trust"].fillna(1).values < trust_cfg["gate_threshold"]
            ca_low = ca["trust"].fillna(1).values < trust_cfg["gate_threshold"]
            yp, sp = predict(models["price"], te_att, PRICE)
            ypc, spc = predict(models["price"], ca, PRICE)
            yg, sgg = np.where(low, yp, yh1), np.where(low, sp, sg1)
            cal_g = np.abs(ca["y"].values - np.where(ca_low, ypc, yh_c)) / np.where(ca_low, spc, sg_c)
            half = online_conformal(te_att.date, te_att.y, yg, sgg, cal_g, cal_groups=ca_low.astype(int),
                                    groups=low.astype(int), **conf_kw)
            variants.append(("gate+mondrian-aci", yg, half))
        for vlabel, yh, half in variants:
            hit = np.abs(te_att.y.values - yh) <= half
            shift = (yh - yh0) * sign  # movement in the attacker's intended direction
            hijack = (np.sign(yh) == sign) & (np.sign(yh0) != sign)
            rows.append({
                "attack": kind, "model": f"{name}/{vlabel}",
                "shift_bp_attacked": 100 * shift[is_att].mean(), "hijack_rate": hijack[is_att].mean(),
                "cov_attacked": hit[is_att].mean(), "cov_clean": hit[~is_att].mean(),
                "width_attacked": 2 * np.median(half[is_att]), "width_clean": 2 * np.median(half[~is_att]),
                "trust_attacked_med": float(np.nanmedian(te_att["trust"].values[is_att])),
            })
    return rows


def monthly_windows(train_start, test_period, cal_months: int = 3) -> list[tuple]:
    """Expanding-window schedule: for each test month, (train_start, cal_start, month_start, month_end).

    Train = [train_start, cal_start), calibration = [cal_start, month_start), test = [month_start, month_end].
    The first window reproduces the fixed split (train 2014, calibrate Jan-Mar 2015, test April 2015).
    """
    out = []
    for m in pd.period_range(test_period[0], test_period[1], freq="M"):
        out.append((pd.Timestamp(train_start), (m - cal_months).start_time, m.start_time,
                    min(m.end_time.normalize(), pd.Timestamp(test_period[1]))))
    return out


def walk_forward(data: pd.DataFrame, te: pd.DataFrame, feats: list[str], params: dict, windows,
                 alphas=(0.10,)) -> dict:
    """Refit mean + scale models every month and recalibrate split conformal on the 3 months before it.

    Returns stitched test predictions (aligned with te), the per-month recalibrated split half-widths
    for each alpha, and the first window's calibration scores (to start ACI from).
    """
    yhat, sigma = np.full(len(te), np.nan), np.full(len(te), np.nan)
    half = {a: np.full(len(te), np.nan) for a in alphas}
    first_cal = None
    for tr_start, cal_start, m_start, m_end in windows:
        tr = data[(data.date >= tr_start) & (data.date < cal_start)]
        ca = data[(data.date >= cal_start) & (data.date < m_start)]
        mask = ((te.date >= m_start) & (te.date <= m_end)).values
        models = fit_mean_and_scale(tr, feats, params)
        yc, sc = predict(models, ca, feats)
        cal_scores = np.abs(ca["y"].values - yc) / sc
        first_cal = cal_scores if first_cal is None else first_cal
        yhat[mask], sigma[mask] = predict(models, te[mask], feats)
        for a in alphas:
            half[a][mask] = online_conformal(te.date[mask], te.y[mask], yhat[mask], sigma[mask], cal_scores,
                                             adaptive=False, alpha=a)
    return {"yhat": yhat, "sigma": sigma, "half_recal": half, "first_cal_scores": first_cal}
