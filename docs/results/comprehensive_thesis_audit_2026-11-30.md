# Comprehensive Thesis Readiness Audit

**Date:** November 30, 2026
**Scope:** Full repository — statistical methodology, results consistency, data pipeline, literature library, LaTeX manuscript, and forecast-evaluation metric design (MASE vs R²)
**Method:** Six parallel audit tracks (methodology code review, numerical cross-checking, data forensics, literature verification, manuscript review, metric research), with all headline numbers re-verified against machine-readable artifacts and, where possible, the raw v1.6 CSV
**Purpose:** Determine readiness to begin final thesis writing, and produce a prioritized fix list

---

## Executive Verdict

**Not ready to write the Results narrative. Ready to write everything around it.**

The scientific culture of this project is unusually honest — the internal audit trail correctly pre-flagged several risks, and no fabrication was found anywhere. However, the three principal findings of the thesis currently rest, respectively, on: a fair-but-untested comparison, an invalid test, and solid machinery. Fixing the issues below is a bounded effort (code fixes + one re-run of the validation pipeline), after which the paper's story likely gets *stronger*: the persistence-dominance and directional-unpredictability findings are the kind that survive honest evaluation machinery.

| Dimension | Score | One-line summary |
|---|---|---|
| Data pipeline | Conditional | Structurally sound; three material defects (unit contamination, reproducibility holes, provenance errors) |
| Statistical methodology | 4 / 10 | Causal features and clean splits; but PT test, LSTM horizon, and Lee-Mykland constants are each mis-implemented |
| Results consistency | Mixed | April 9 JSON internally consistent and faithfully propagated; LSTM headline number has a checkpoint-provenance problem; stale numbers circulate in README/QUICK_REFERENCE/CLAUDE.md |
| Literature | ~80% | Notes honest and accurate (~90% spot-check); 3 misattributed bib entries, 7 unreadable cited PDFs, no crypto-IV support, no MASE source |
| Manuscript | Core solid, shell incomplete | Data tables independently reproduced from raw CSV (genuine); zero figures, unanswered RQ2, internally inconsistent abstract |

---

## URGENT — Security (resolved in this commit, action still required)

**A paid ResearchBitcoin API token was hardcoded and committed to a public repository** at `scripts/analysis/one_off/fix_methodology_issues.py:26` (verified via `git grep`). This commit removes it (replaced with `os.getenv("RESEARCH_BITCOIN_API_TOKEN")`, matching the convention used everywhere else in the pipeline).

**Still required:**
1. **Rotate the token** with ResearchBitcoin — the old value remains recoverable in git history regardless of this fix.
2. Optionally purge git history (`git filter-repo` or BFG) and force-push; note this rewrites commit hashes.
3. Proprietary raw data files (`data/raw/bitcoin_nvrv_hourly_20251015.csv`, `data/raw/bitcoin_dvol_hourly_complete.csv`), marked "PROPRIETARY, DO NOT COMMIT" in `.gitignore`, remain recoverable in git history from before commit `3cf29d4` untracked them. Decide whether history purge is warranted for these too.

---

## The Three Headline Findings — Survival Status

### 1. "Persistence beats all models (R² = 0.9949)" — SURVIVES, with caveats

Fair *as computed* for the 13 tabular models: same 8,210 test rows, same 1-hour horizon, same raw-DVOL space, and the small denormalization leak (defect C4 below) works *against* this conclusion.

Caveats:
- The README's **0.9985 persistence figure is untraceable** — no JSON, CSV, or notebook output anywhere in the repo contains it (the verifiable value on the v1.6 test set is 0.9949). Kill it.
- **No Diebold-Mariano test has ever been run** in the unified framework (DM code exists only in `deprecated/`). RelR² is a point statistic; "persistence beats model X" has never been significance-tested.
- The LSTM side of the comparison is invalid (defect C1).

### 2. "No model achieves significant directional accuracy" — INVALID as evidence

The Pesaran-Timmermann implementation has an off-by-one bug (defect C2 below): it computes the sign of the *previous period's forecast error* rather than the predicted change. Every Dir% and PT p-value in the definitive April 9 run — including this headline claim — measures error persistence, not directional skill.

Smoking gun: persistence scores Dir% = 45.8% with PT = −7.24, p = 4.5e-13. Under the canonical PT formula, persistence's predicted change is identically zero (a degenerate case). The conclusion may well be *true*, but it is currently unproven — and it is one of the paper's three stated contributions.

### 3. "Residual diagnostics reveal autocorrelation, ARCH, non-normality" — SURVIVES

Mechanically correct and numerically coherent (LB(1) = 7,105.66 reproduces exactly from the reported ACF(1) = 0.9356 at n = 8,114). One caveat: `het_arch` on residuals with level-ACF ≈ 0.94 conflates ARCH with leftover autocorrelation — needs a sentence in the thesis, not a fix.

---

## Critical Defects (must fix before writing Results)

### C1 (MAJOR) — LSTM competes at a 2-hour horizon against 1-hour baselines

`scripts/modeling/data_loader_unified.py:139-146`: the input sequence ends at row *i−1* (`X_seq = iloc[i-24:i]`) but the target sits at row *i+1* (`y_val = iloc[i+1]`) — row *i* is skipped entirely. Every tabular baseline and persistence predict *t+1* from features at *t*; the LSTM predicts *t+1* from features through *t−1*. With lag-1 autocorrelation 0.9992, one extra hour roughly doubles the irreducible error.

Consequences: the LSTM-vs-baseline model ranking is invalid as computed, and the LSTM's persistence-relative R² (−7.02) is additionally computed over different sample sizes (8,114 vs 8,210 rows — `statistical_validation.py:566-567`).

**Fix:** `y = iloc[i]` (or `X = iloc[i-23:i+1]`), then re-run.

### C2 (MAJOR) — Pesaran-Timmermann predicted direction is off by one period

`scripts/analysis/production/statistical_validation.py:57`: `predicted_dir = np.sign(y_pred[:-1] - y_true[:-1])`. The canonical PT predicted change for transition *j → j+1* is `sgn(y_pred[j+1] − y_true[j])`; the code instead computes the sign of the previous period's forecast error and compares it to the next actual change. The same bug is in `scripts/train_server_512x3_72h.py:75-76` and `notebooks/unified_model_comparison.ipynb` (source lines 210-214, contradicting its own docstring).

Additional PT issues:
- **B3:** the variance omits the V(P\*) term of PT (1992) — `statistical_validation.py:71` uses only `p*(1-p*)/n`. Conservative direction, but fix it.
- **B4:** no serial-correlation-robust inference anywhere (PT assumes i.i.d. signs; residual ACF(1) ≈ 0.94). PT-2009 correction is *asserted in the thesis* (`thesis.tex:134, 322`) but never computed.

**Fix:** implement canonical PT-1992 (see statsmodels `pesaran_timmermann` documentation for the full variance), recompute for all models, run the PT-2009/Blaskowitz-Schmidt correction.

### C3 (MAJOR) — The "definitive" LSTM R² = 0.9564 is the wrong checkpoint

The April 9 validation script loads `models/final/market_512x3.pth` (`statistical_validation.py:509`) — a checkpoint dated **January 28, 2026, trained on 720h-window normalization, dropout 0.5, multi-GPU** (per `results/cli_training/2026-01-28/` JSON and `models/README.md`) — and evaluates it through the 72h-normalized pipeline. A silent train/eval normalization mismatch that no document acknowledges. The genuine 72h-trained model (R² = 0.9406, `server_market_512x3_72h_best.pth`) exists only on the AI server; its JSONs were never synced to `results/server_training/` (directory does not exist locally).

Consequences:
- `THESIS/THESIS_BUILD_PLAN.md:158`'s explanation for the 0.9406-vs-0.9564 gap ("different denormalization or test-set construction") is contradicted by the code: both runs denormalize via `inverse_transform_target` on the identical 8,114-row test set.
- The methodology section describes the April 3 config (72h, dropout 0.4, patience 15), not the checkpoint actually evaluated.
- `thesis.tex` is internally inconsistent: Table 5 reports 0.9564 (April 9), Table 6 + abstract + conclusion report 0.9406 (April 3) — same model, two value sets in one paper.
- Only 1 of 4 LSTM feature configs is evaluated in the definitive run, so the "17 models" count is unsupported (Table 5 supports 14 + persistence; "17" only works as 13 notebook + 4 April-3 LSTM configs).

**Fix:** sync the April 3 checkpoints + JSONs from the AI server, re-evaluate all 4 feature configs under the corrected pipeline (C1/C2/C4 fixes), and regenerate every LSTM number from the new canonical run.

### C4 (MILD-MODERATE) — Denormalization self-scaling leak

All normalized models are evaluated as `ŷ·σ[t+1] + μ[t+1]` where μ, σ are 72h rolling stats **ending at t+1** — i.e., computed with the target `dvol[t+1]` inside the window (`statistical_validation.py:281-285, 361-362, 442-443`; `data_loader_unified.py:154-156, 183-185`). Every "prediction" contains a ~1/72-weight (order 1–3% total) of the actual value.

Proof the bias is real: `persistence_denormalized` R² = 0.9954 beats `persistence_raw` = 0.9949 — the difference *is* the leak. Direction: inflates every normalized model's raw R² by order +0.001–0.003; the persistence-vs-XGB gap (0.0013) is of the same order, so the headline ranking is *not* safe from this bias.

**Fix:** denormalize with rolling stats ending at *t* (last observed), as an operational forecaster would.

### C5 (MAJOR, data) — `transaction_volume` unit contamination

1,471 rows (3.58%) of v1.6 hold spent-output *counts* (5,431–122,523) instead of USD (2.65e8–1.26e11) — five orders of magnitude apart, from mixed source regimes. 1,201 of these rows are repairable from `data/archive/v1.0_2025-10-15/bitcoin_nvrv_hourly_20251015.csv`'s `volume_usd` column. This also explains the Table 1 min-value error in `tex/data_section.tex:28` (~3 orders of magnitude off) and the "BTC vs USD" unit confusion.

**Fix:** repair from archive, re-derive any downstream features, re-run models that use this feature (all of them do in some feature sets), and correct the thesis's unit claim.

### C6 (MODERATE) — "Standard Lee-Mykland" deviates from the 2008 paper

`scripts/analysis/production/standard_lee_mykland.py`:
- **Bipower window includes the tested return** (`bpv[k] = |r[k−1]|·|r[k]|`, lines 85-89): LM (2008) Definition 1 computes σ̂ from the previous K−1 returns only, precisely so a jump cannot suppress its own statistic. As implemented, jumps inflate their own σ̂ (conservative — lowers power).
- **Constants mis-calibrated** (lines 113-114): `C_n` is wrong on both terms versus the paper's formula. At n = 41,055, α = 1e-4, the effective |L| threshold is ≈ 6.52; the paper's is ≈ 7.81. The 236 detected jumps are almost certainly genuine extreme moves (expected false count < 0.01 either way), but the test is ~10²× more liberal at the nominal level.
- **K = 203** (ceil(√n), line 94) versus LM's hourly-data recommendation K = 78.
- The widely repeated "threshold β\* = 9.21" conflates the Gumbel quantile with the actual implemented cutoff (6.52). The thesis's "99.9th percentile" jump description (`tex/data_section.tex:33`) describes the *deprecated* v1.3 method (503 jumps), not v1.6's Gumbel β\*.

**Fix:** either correct to the paper's spec (recommended) or document the deviations honestly and stop calling it "standard."

### C7 (MODERATE, reproducibility) — Dataset provenance holes

- The original v1.0 feature builder is gone ("run outside of version control and no longer exists" — `docs/data/DATA_VERSIONING.md:139-141`).
- The **v1.2 → v1.2_complete_with_jumps step has no script in the repo or git history** — that undocumented step injected all 1,583 on-chain gap fills, forward-filled 112 single-hour gaps, and mixed the transaction_volume units.
- 2,016 gap-fill DVOL values (4.9%, including 339h of the Nov-2025 gap) were fetched with `save=False` (`scripts/data_collection/fill_gaps.py:87-91`) and never persisted.
- Net: ~4–5% of the final CSV is non-reconstructible from stored raw data. Required for the data-availability/reproducibility statement.

### C8 (DOCUMENTATION) — Stale and mislabeled numbers in the thesis and docs

- **HAR-RV and OLS coefficient tables** (`tex/methodology_section.tex:51-58, 72-80`) come from October 2025 CSVs (`results/csv/coefficients/`, N=37,927 era) while claiming "estimated on the v1.6 training set (24,633 obs)" — an anachronism. The April 9 HAR is a normalized-feature regression; the methodology specifies raw-level HAR. The coefficient table cannot belong to the model behind the reported R².
- **Lag-72h (0.9552) and lag-168h (0.9136) autocorrelations have no source artifact**; the only measured 168h ACF (manual_stats.ipynb: 0.910693) contradicts the cited value; the build plan's citation (`results/thesis_v2/autocorrelation_decay_v1.1.json`) is a false attribution (that file contains no ACF values).
- Correlation, VIF (">370"), and ADF (p=0.006) values in `tex/data_section.tex` match no v1.6 artifact; the VIF claim contradicts the build plan's own "max 4.26."
- `single_gpu_72h_lstm_results.md:5` labels v1.6 as "37,949 hourly observations" (v1.1 count pasted onto the v1.6 header; actual: 41,055).
- `QUICK_REFERENCE.md` is an October 2025 document (R²=0.8624, 128×2 model, 7,278 jumps, "crisis Dir 54.1% p<0.01") that contradicts every current headline number but is still linked as "thesis defense points" in the README.
- `CLAUDE.md` is a November 2025 document (37,949 rows, R²=0.9076 "state-of-the-art", 720h/multi-GPU) — superseded.
- Table 5 note "Test set: 8,211 observations" (`thesis.tex:219`) — the evaluated N is 8,210 (notebook models) / 8,114 (LSTM).
- Thesis data-section factual errors: "Glassnode" on-chain source (pipeline uses ResearchBitcoin), "BTC" transaction volume (USD for 96.4% of rows), "active addresses" (it's hourly tx count, `txs_n`), "99.9th percentile" jump threshold (Gumbel β\*).
- The DataParallel degradation figure is inconsistent (13.3% vs ~12%) and derivable from local artifacts as neither (0.8021→0.9287 gives 13.6%/15.8% depending on denominator).
- `train_R2` is `null` in the definitive JSON — the "no train R² / generalization gap" limitation is real.

---

## Metric Design: MASE vs R² — Recommendation

**Do not make MASE the headline metric. Report it alongside the econometric-standard battery.**

Findings (Hyndman & Koehler 2006; fpp3 §5.8; Hansen-Lunde 2005/2006; Patton 2011; Hansen-Lunde-Nason 2011):

- MASE (out-of-sample MAE ÷ in-sample naive MAE) carries **the same benchmark-relative information** as the persistence-relative R² already computed. They differ only in MAE vs MSE, in-sample vs out-of-sample denominator, and sign convention. Switching adds no new ranking information.
- On a near-unit-root series, MASE's denominator (mean absolute *change*) is tiny and the naive is near-optimal, so all models pile up at MASE ≳ 1 and the "1 = ties naive" threshold weakens — the same compression disease as R², plus a train→test regime confound (the test period differs in volatility from training).
- MASE is essentially absent from the econometric volatility literature; it is the M-competition/ML standard. Economics examiners expect benchmark-relative MSE + QLIKE + DM.
- The actual cure for metric compression is not a new ratio to the same benchmark: evaluate where predictability lives (ΔDVOL, multi-horizon, properly-tested direction) plus formal DM/MCS inference.

**Implementation if reported** (secondary metric):
```
q̂ = (1/(T−1)) · Σ_{t=2}^{T} |y_t − y_{t−1}|     # training split only, m = 1
MASE_h = mean(|y_{j+h} − ŷ_{j+h}|) / q̂           # per horizon h
```
- m = 1 (plain random-walk scaling — verify no diurnal cycle in DVOL first; crypto options trade 24/7)
- Denominator fixed on the training split only; state m and the scaling window explicitly
- Report the naive's *own* MASE (≈1 at h=1) as a train/test regime-shift diagnostic
- Never mix horizons in one MASE (random-walk MASE grows ≈ √h)
- **Hyndman & Koehler (2006) must be added to the library and bibliography — it currently has zero footprint in the repo** (no PDF, no bib entry, no notes, no code)

**Metric suite recommendation for the definitive re-run:**
- Headline: persistence-relative MSE skill (already implemented) + **QLIKE** (Patton 2011 — robust for positive skewed volatility targets; currently unimplemented) + **DM tests** between model pairs (currently only in deprecated code) + corrected PT-1992/2009
- Supporting: RMSE, MAE, MAPE (already computed), MASE (new, secondary)
- Missing and long-planned: multi-seed CIs, walk-forward validation

---

## Literature Library Audit

**The notes (`docs/paper_takeaways.md`, `docs/references.md`) are honest and ~90% accurate** — every claim checked matched the source PDF, and the student's own corrupt-file table was independently confirmed. Problems are in the bibliography and coverage:

### Bib entries that contradict the PDFs in hand (a referee checking these finds misattributions)
| Key | Problem | Reality |
|---|---|---|
| `tangZhou24` | Phantom authors | The PDF is **Bai & Cai (2024)**, QF 24(12) 1857–1873 |
| `vrontos21` | Wrong journal, title, co-author | Vrontos, Galakis & Vrontos, QF 21(10) 1687–1706; manuscript also mischaracterizes its methods (no SVR in the paper) |
| `yangFantazzini22` | Title is not the actual paper | Actual: "Using crypto assets pricing methods to build technical oscillators for short-term bitcoin trading" |
| `leeMykland08` | Wrong pages (2535–2563) | Actual: 2543–2577 |
| `chungEspinozaQuispe25` | Wrong first names | Jenny Espinoza, Renán Quispe |
| `zhangCucuringu24` | Wrong first names | Chao Zhang, Yihuang Zhang, Zhongmin Qian |
| `flemingKirbyOstdiek01` | Listed as SSRN working paper | Published: Journal of Finance 56(1) |

### Unreadable cited PDFs (must re-download)
Diebold-Mariano 1995 (scanned image), Blaskowitz-Herwartz 2014 (HTML captcha), Christensen-Prabhala 1998 (OCR garbage), Henriksson-Merton 1981 (**file contains a 1924 NBER trade-union volume**), Bates-Hastie-Tibshirani 2023 (file is an EUV physics paper), Engle 1982 (scanned), Ljung-Box 1978 (scanned).

### Coverage gaps (prioritized)
1. **Hyndman & Koehler (2006)** — required if MASE is discussed anywhere
2. **A crypto implied-volatility / DVOL study** — the thesis's actual subject has zero readable support; the novelty claim rests on Gunnarsson et al. (2024, in `PAPERS/AI_ML_VOL.pdf`) which is *present but never cited*
3. **Audrino & Chassot (2024, "HARd to Beat")** — present and verified readable, never cited. The single most directly relevant precedent for the persistence-dominance finding (1,445 stocks, no ML beats a properly fitted simple benchmark). Cite it.
4. **Hansen-Lunde-Nason (2011, Model Confidence Set)** — present, never cited
5. **Poon & Granger (2003)** survey — canonical IV/RV forecasting reference; absent
6. **Harvey, Leybourne & Newbold (1997)** — small-sample DM correction, needed if DM tests are run
7. **Bergmeir, Hyndman & Koo (2018)** — natural replacement for the corrupt Bates et al. CV citation; already cited inside the Bai-Cai PDF in hand
8. Housekeeping: merge `thesis.bib` (38 entries) with `docs/thesis/references.bib` (38 entries, substantially disjoint key namespaces); rename `PAPERS/` files to author-year-title (`PARAMETRIC_TEST.pdf` → `Pesaran_Timmermann_1992.pdf`, `RANKING_VOL_MODELS.pdf` → `Hansen_Lunde_2006.pdf`, etc.)

---

## Manuscript Audit (`THESIS/thesis/`)

**What's verified genuine:** every cell of Table 1 (summary stats) and Table 2 (correlations) reproduces exactly from the raw v1.6 CSV; all 15 Table 5 rows match the April 9 JSON cell-for-cell; residual diagnostics match; 236 jumps and the 9.21 Gumbel quantile verify by direct count; compiles cleanly to 25 pages with zero undefined citations (38 bib entries, 35 used).

**What's missing or broken:**
- **Zero figures.** `figures/` is empty; the build plan calls for 10 (DVOL series with split boundaries; persistence-vs-models bar chart — "THE central visual argument"; autocorrelation decay; LSTM predictions vs actual; residual ACF; directional accuracy with PT markers; feature-set comparison; correlation heatmap; jump timeline with crisis events; residual histogram). ~5 adaptable from `results/visualizations/` (~50 PNGs across 10 subdirs), ~5 new.
- **RQ2 (jump-aware training) is asked in the Introduction and never answered in Results.** The data exists (normal-regime R² 0.9425 vs jump-regime 0.6908; jump Dir 54.76%, N=43, p=0.53) — write the subsection (build plan §6.6).
- Missing tables: residual-diagnostics cross-family comparison (data already in the JSON); jump-aware decomposition; MAE/MAPE columns for Table 5 (promised at `methodology_section.tex:105`, present in the JSON, never reported).
- The fuller literature review (~2,300 words, 7 subsections, with a research-gap synthesis) sits unmerged in `docs/thesis/literature_review.tex` — merge material, not a drop-in (disjoint key namespace; two attribution conflicts to resolve against the PDFs; its claims need spot-checking).
- Title page is all placeholders (`[Author Name]`, `name here` ×2, "Month day, 2026").
- Abstract is ~340 words mixing April 9 and April 3 numbers (internally inconsistent); target 150–250 words, single run.
- "Seventeen models" appears at 6 locations without a supporting count in the definitive run.
- "All models use 72-hour normalization" (Table 5 note) is false for persistence (raw by construction) and for the LSTM checkpoint's *training* (720h — see C3).
- "All seventeen models fail the same diagnostics" overgeneralizes — diagnostics exist for 4 models in the JSON.
- PT-2009 robustness asserted at `thesis.tex:134, 322` but never computed.
- Cosmetics: `\usepackage{lipsum}` leftover, fancyhdr headheight warning, 3 unused bib entries, tables lack `\label`/in-text `\ref`.

---

## Verified Solid (no action needed)

- **No input-side look-ahead anywhere.** Every rolling normalization (backward-looking, `min_periods=1` partial rows cut in the LSTM path), every lag (`dvol_lag_X == dvol.shift(k)` exactly, all rows, all three lags), and every jump-derived feature traced line-by-line. The two full-sample leaky z-score columns from v1.1–v1.5 were removed in v1.6.
- **Strictly temporal split, consistent arithmetic across pipelines:** 41,055 → 24,633 / 8,211 / 8,211; only train batches shuffle; val/test `shuffle=False`; test evaluated once at the end.
- **Dataset structural integrity:** 41,055 × 19; perfect hourly grid (0 gaps, 0 duplicates); claimed DVOL moments exact; DVOL and on-chain features same-hour aligned with 0 mismatches against every stored raw file; expected NaN pattern only; jumps 151/42/43 across train/val/test; event sanity (FTX/Luna/SVB detected).
- **No DataParallel bug in the definitive run** (single-GPU config, raw model loaded and `.eval()`-ed).
- Residual diagnostics mechanically correct (LB/ARCH-LM/JB/SW with proper df handling, seeded Shapiro subsample).
- The persistence-vs-13-tabular-models comparison is fair as computed (same rows, horizon, raw space).

---

## Recommended Sequence

### Fix-first (before writing Results — one bounded code sprint + one GPU re-run)
1. ~~Remove hardcoded API token~~ (done in this commit); **rotate token with ResearchBitcoin**; decide on history purge
2. Fix PT-1992 formula + variance (C2); fix LSTM horizon (C1); fix denormalization to stats ending at *t* (C4)
3. Repair `transaction_volume` units from the v1.0 archive (C5)
4. Correct or honestly document Lee-Mykland deviations (C6)
5. Sync April 3 checkpoints + JSONs from the AI server; re-evaluate all 4 LSTM feature configs under the corrected pipeline (C3)
6. Re-run `scripts/analysis/production/statistical_validation.py` → **new canonical JSON**; add DM tests, QLIKE, MASE (secondary), PT-2009 correction, 3–5 seeds
7. Regenerate every table from the new run; retire 0.9985, QUICK_REFERENCE, CLAUDE.md, and October-2025 coefficient numbers

### Write-now (unaffected by the re-run)
- Merge the literature review; resolve Bai-Cai/Vrontos attributions against the PDFs; add Hyndman-Koehler, Audrino-Chassot, MCS, 1–2 crypto-IV papers; fix the 7 bib entries
- Draft Introduction and Methodology prose
- Build the 10 figures (5 adaptable now)
- Fill the title page; decide journal vs thesis format mode (currently a hybrid: report class + JPE-style bibliography + signature lines)
- Fix data-section factual errors (ResearchBitcoin, USD, tx-count, Gumbel β\*)

---

## Audit Provenance

This audit was conducted on 2026-11-30 as six parallel tracks: (1) statistical methodology code review, (2) numerical consistency cross-check across all documents and result artifacts, (3) data pipeline forensics with direct CSV verification (pure-Python; no pandas available in the environment), (4) literature library verification against the PDFs themselves, (5) web research on forecast-accuracy metric design, (6) LaTeX manuscript review with independent recomputation of Tables 1–2 from the raw data. Line numbers were verified by reading; unverifiable claims are flagged as such in the source tracks. Machine-readable references: `results/analysis/statistical_validation_results.json` (April 9, 2026 run), `results/diagnostics/v16_audit/metrics.json`, `data/processed/bitcoin_lstm_features_v1.6_final.csv`.
