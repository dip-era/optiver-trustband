# TrustBand

**Calibrated prediction intervals that stay honest under distribution shift and adversarial text.**

TrustBand predicts a 90% range for each stock's next-day return from price history plus tweets, and keeps
that range meaningful when markets panic or when bots flood social media. It combines FinBERT sentiment,
a per-post trust score, LightGBM, and adaptive conformal prediction.

Built for the [Perceptron Hackathon 2026](https://techfest.org) (IITB–Optiver AI Innovation Lab, Techfest IIT
Bombay), Problem 10: *"Trusting a signal extracted from messy, manipulated text"*. Selected for the Round 2 finals.

![Left: rolling coverage of 90% bands over the test year. Right: promised vs delivered coverage in stress windows](results/phase1_overview.png)

## Key findings

All numbers come from `results/` and are reproduced by the four scripts below (88 US stocks, trained on
2014, tested April 2015 – March 2016, 21,924 stock-days).

1. **Standard conformal prediction breaks under distribution shift.** A textbook split-conformal 90% band
   (identical to MAPIE's) covered only **64.4%** of outcomes during the August 2015 crash. Adaptive conformal
   inference (ACI) held **85.1%** in the crash and **90.2%** overall at the same median width, and hits
   80.2 / 90.2 / 95.1% at 80 / 90 / 95% targets. Retraining the model every month does not fix the crash
   (72%): the problem is calibration lag, not a stale model.
2. **Text predicts uncertainty, not direction.** Tweet sentiment has ≈0 rank correlation with next-day
   returns (−0.016), but on the top 5% abnormal-attention days the next move is **+16%** larger than the
   stock's normal move (95% CI 10–23%), or **+20%** with trust-weighted attention (CI 12–28%).
3. **"Valid" is not "meaningful".** Injecting coordinated bot posts into 10% of stock-days inflated a naive
   fusion model's bands by **25%** (±1%, 10 seeds) while coverage stayed above 90%: the bound looked fine but
   carried a fake volatility signal. Trust-weighting cut the inflation to **2%**. Bots disguised as real users
   still caused **+19%**, which is the open problem.
4. **The raw text is hostile by default:** 55% of the 119,641 tweets come from automated clients and 40%
   are near-duplicates.

## How it works

```
tweets ──► FinBERT sentiment ──┐
       └─► per-tweet trust w ──┴─► daily text features (trust-weighted) ─┐
prices ──► price features ───────────────────────────────────────────────┴─► LightGBM: ŷ and error size σ̂(x)
                                                                                   │
                     band = ŷ ± q·σ̂(x),  q updated daily by ACI, separate q per trust bucket
                                                                                   │
                                               next day's real return ──► hit / miss ──► updates q
```

- **Leakage guard:** each tweet counts toward the first 16:00 New York close at or after it; splits are
  strictly walk-forward; FinBERT (a polarity classifier) is used instead of a chat LLM that has read later news.
- **Error-size model:** σ̂(x) is trained on out-of-fold residuals so the bands are not too narrow.
- **ACI** ([Gibbs & Candès, 2021](https://arxiv.org/abs/2106.00170)): after each day,
  α ← α + γ(0.10 − miss rate), so the band widens when it misses too often.
- **Mondrian buckets:** high- and low-trust days keep separate error histories, so coverage holds within
  suspicious days, not just on average.

## Results

**E1: coverage under regime shift** (naive fusion model, 90% target)

| Method | Overall | Aug-15 crash | Jan-16 sell-off | Worst 20 days | Median width |
| --- | --- | --- | --- | --- | --- |
| Split conformal, raw errors (= MAPIE) | 88.1% | 64.4% | 73.9% | 71.5% | 4.87% |
| Split conformal, normalised | 88.6% | 76.3% | 84.5% | 81.4% | 4.60% |
| **Adaptive conformal (ACI)** | **90.2%** | **85.1%** | **87.2%** | **85.2%** | 4.85% |

**E3: manipulation** (10% of test stock-days attacked; mean ± sd over 10 random seeds; band inflation =
median ACI band width on attacked vs clean days)

| Attacker | Naive fusion | Trust-weighted | Trust gate + Mondrian |
| --- | --- | --- | --- |
| Bot flood (new accounts, automated client, copy-paste) | +24.9 ± 1.0% (cov. 94.6%) | +2.4 ± 1.2% (90.5%) | −2.4 ± 1.6% (89.5%) |
| Stealth (aged accounts, human client, unique text) | +24.9 ± 1.2% (94.5%) | +18.5 ± 1.1% (94.0%) | +19.4 ± 1.1% (94.1%) |

**Phase 1 checks** (trust-weighted model; [`scripts/04_phase1_checks.py`](scripts/04_phase1_checks.py))

Calibration at three targets, whole test year / inside the two stress windows:

| Method | 80% target | 90% target | 95% target |
| --- | --- | --- | --- |
| Static split conformal (MAPIE) | 78.2 / 55.7% | 88.1 / 71.0% | 93.3 / 81.4% |
| Static split, normalised | 76.9 / 68.3% | 88.6 / 82.4% | 94.1 / 90.2% |
| Conformalized quantile regression (MAPIE CQR) | 79.4 / 67.0% | 89.2 / 78.7% | 94.6 / 87.6% |
| **Adaptive conformal (ACI)** | **80.2 / 74.3%** | **90.2 / 86.6%** | **95.1 / 93.4%** |

Walk-forward (refit the models every month on all earlier data; 90% target):

| Method | Overall | Aug-15 crash | Jan-16 sell-off | Median width |
| --- | --- | --- | --- | --- |
| Fixed model, static split (normalised) | 88.6% | 76.7% | 84.7% | 4.60% |
| Monthly refit + recalibrated split | 89.8% | 72.3% | 86.2% | 4.75% |
| Fixed model, ACI | 90.2% | 84.8% | 87.4% | 4.84% |
| Monthly refit, ACI | 90.3% | 81.6% | 88.3% | 4.80% |

- Our static split conformal matches MAPIE's `SplitConformalRegressor` to within 0.002 in half-width at
  all three levels (also a unit test).
- ACI keeps coverage inside groups, not only on average: 90.3% on the most volatile third of stock-days
  (static split: 78.5%), 91.1% on low-trust tweet days and 89.4% on high-trust days.
- Retraining barely changes forecast skill (daily rank IC −0.008 → −0.005); it is not what fixes coverage.

Full tables: [`results/`](results/) (`e1_e2.csv`, `e3_attack.csv`, `p1_calibration.csv`,
`p2_mapie_agreement.csv`, `p3_walk_forward.csv`, `p4_attack_seeds.csv`, `stats.json`).

## Quickstart

Python 3.10+; an NVIDIA GPU is optional (FinBERT scoring takes about a minute on an RTX 4050).

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or the CPU build
pip install -e ".[app,dev]"

python scripts/01_build_dataset.py      # downloads StockNet (~100 MB) and builds data/processed/
python scripts/02_score_sentiment.py    # FinBERT sentiment for every unique tweet
python scripts/03_run_experiments.py    # E1-E3, writes results/
python scripts/04_phase1_checks.py      # calibration levels, MAPIE baselines, walk-forward, attack seeds (~4 min)
pytest                                  # conformal, MAPIE-agreement and leakage tests
```

All settings (dates, α, γ, trust penalties, attack sizes) live in [`configs/default.yaml`](configs/default.yaml).

## Repository layout

```
configs/default.yaml     every experiment setting
src/trustband/
  data.py                StockNet loading + 16:00 ET trading-day alignment
  sentiment.py           FinBERT scoring (deduplicated)
  trust.py               per-tweet trust weights
  features.py            price and (trust-weighted) text features
  models.py              LightGBM forecast + out-of-fold error-size model
  conformal.py           split / adaptive / per-bucket conformal bands
  attacks.py             pump-and-dump injection
  experiments.py         attack evaluation + monthly walk-forward refits
  evaluate.py            coverage, width, rank correlation, bootstrap CIs
scripts/                 01 build data → 02 sentiment → 03 experiments → 04 Phase 1 checks
tests/                   synthetic coverage checks, MAPIE agreement, leakage checks
docs/abstract/           Round 1 abstract (PDF)
docs/midway/             midway progress report (HTML source + PDF)
```

## Limitations

- One market and period (88 US stocks, 2014–16); settings (γ, window, trust penalties) were fixed by hand before testing.
- ACI still under-covers inside stress windows (86.6% for a 90% target): it reacts to misses with a lag.
- The trust score is a hand-written heuristic; it fails against disguised bots (+19%).
- FinBERT was trained on news and misreads social-media hype (e.g. "short squeeze incoming" scores neutral).
- Attacks inject text only; prices are untouched, so this measures the effect of fake buzz alone.

## Roadmap

- [x] MAPIE baselines (split, CQR); calibration check at 80/90/95%; monthly walk-forward; 10 attack seeds
- [ ] Learned trust model (weak labels → LightGBM) with coordination features
- [ ] LLM-paraphrased attacks (Groq) and noisy-label tests
- [ ] FNSPID news data for a second, out-of-domain test
- [ ] Streamlit dashboard with a live "inject attack" slider

## Data and credits

- [StockNet](https://github.com/yumoxu/stocknet-dataset) — Xu & Cohen,
  [*Stock Movement Prediction from Tweets and Historical Prices*](https://aclanthology.org/P18-1183/), ACL 2018.
- [FinBERT](https://huggingface.co/ProsusAI/finbert) — Araci, [arXiv:1908.10063](https://arxiv.org/abs/1908.10063).
- Conformal prediction background: Angelopoulos & Bates, [*A Gentle Introduction to Conformal
  Prediction*](https://arxiv.org/abs/2107.07511).

Data is downloaded at run time and not redistributed here. Code is MIT-licensed.
