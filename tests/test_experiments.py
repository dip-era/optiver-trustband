"""Walk-forward schedule must never let a model see the month it predicts."""
import numpy as np
import pandas as pd

import trustband.experiments as ex
from trustband.evaluate import coverage_by_group

TEST = ["2015-04-01", "2016-03-31"]


def test_monthly_windows_are_ordered_and_start_from_the_fixed_split():
    wins = ex.monthly_windows("2014-01-01", TEST)
    assert len(wins) == 12
    assert wins[0][1:3] == (pd.Timestamp("2015-01-01"), pd.Timestamp("2015-04-01"))
    assert wins[-1][3] == pd.Timestamp("2016-03-31")
    for tr_start, cal_start, m_start, m_end in wins:
        assert tr_start < cal_start < m_start <= m_end
        assert (m_start - pd.DateOffset(months=3)) == cal_start


def test_walk_forward_trains_only_on_the_past(monkeypatch):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2014-01-01", "2016-03-31")
    data = pd.DataFrame({"date": np.repeat(dates, 5), "f1": rng.normal(size=5 * len(dates))})
    data["y"] = data.f1 + rng.normal(size=len(data))
    te = ex.between(data, TEST)

    seen = []
    real_fit = ex.fit_mean_and_scale

    def spy(train, feats, params, **kw):
        seen.append(train.date.max())
        return real_fit(train, feats, params, **kw)

    monkeypatch.setattr(ex, "fit_mean_and_scale", spy)
    params = dict(n_estimators=10, min_child_samples=5, verbose=-1)
    wins = ex.monthly_windows("2014-01-01", TEST)
    out = ex.walk_forward(data, te, ["f1"], params, wins)

    for (_, cal_start, _, _), last_train_day in zip(wins, seen):
        assert last_train_day < cal_start  # calibration months and the test month are never trained on
    assert np.isfinite(out["yhat"]).all() and np.isfinite(out["half_recal"][0.10]).all()


def test_coverage_by_group():
    hit = [True, False, True, True]
    assert coverage_by_group(hit, ["a", "a", "b", "b"]) == {"a": 0.5, "b": 1.0}
