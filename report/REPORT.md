# When is there enough evidence to stop trusting a sensor?
STAT 841 Project 2 (sensor reliability under drift), Release 2.0 starter kit.

**Short answer.** Audits can show *that* the sensors have drifted, but not *which* sensor to trust next, and that second question is what the weights need. The evidence arrives one batch late, and sensor reliability is unstable from batch to batch. With 30 audits per batch, a rule that responds strongly to the audits (EABR, below) ends up within ±0.01 balanced accuracy (BA) of the baselines. In the last batch it is hurt by feedback that points the wrong way. Most of the remaining errors cannot be fixed by any global sensor weighting. The same 210 labels are worth far more when used to refit the classifier (mean BA 0.80 vs 0.61).

---

## 1. Reliability, weighting rule and timing

### 1.1 Definition of reliability
For sensor *s* (its fixed 8-feature logistic classifier) in the current period,

  r_s = (1/6) Σ_c P(sensor s predicts ≠ c | y = c),

the **class-balanced error**. Every class counts equally. A change in class frequencies therefore leaves r_s unchanged when the within-class errors stay the same. Lower r_s means a more reliable sensor. The predictions are the sensor's arg-max labels, which are stored *before* the audited labels are revealed.

### 1.2 Weighting rule: Evidence-Adaptive Balanced Reliability (EABR)
The implementation is `project2_sensor_drift/student.py`.

| Step | What it does | Why |
|---|---|---|
| Evidence | Audit batch *b*, of age *a* (0 = most recent), adds g^a·#class-c labels to n_c and g^a·#errors to k_sc, with g = 0.5. | **Disagreeing past errors.** Older audits are down-weighted, so recent ones dominate, but older ones still add sample size. |
| Prior | Each class error r_sc ~ Beta(m·μ_sc, m·(1−μ_sc)), where μ_sc is the source-holdout error. | The source errors are the initial weights' reliability. |
| **Adaptive pull strength (distinctive part)** | m is the MAP empirical-Bayes value: it maximizes Σ_{s,c seen} log BetaBinomial(k_sc | n_c, mμ_sc, m(1−μ_sc)), plus a log-normal prior on m centred at 5 (sd 1 on the log scale). The grid runs from 0.5 to 500. | **What supports an update.** If the audits agree with the source, the likelihood favours large m and the weights stay near their initial values. If the audits disagree with the source more than binomial noise allows, it favours small m. With little evidence the likelihood is flat and m stays near 5, the supplied baseline's fixed value. |
| Missing classes | A class with n_c = 0 gets no direct update. Its prior mean is shifted on the logit scale by the sensor's evidence-weighted drift from the classes that were seen, shrunk by m: δ_s = Σ_seen n_c(logit r̃_sc − logit μ_sc)/(Σ n_c + m). | A class that has not been audited still borrows the sensor's overall degradation. Its error is not frozen at the source value. |
| Posterior | r̂_sc = (m·μ'_sc + k_sc)/(m + n_c), then r̂_s = mean over the six classes. | Class-balanced, as in 1.1. |
| Weights | w_s ∝ max(log[(K−1)(1−r̂_s)/r̂_s], 0), K = 6, floored at 5% of the largest weight. | This is the optimal weighted-vote weight for independent K-class experts. A sensor at chance (r = 5/6) gets only the floor, so it is reduced but never discarded for good. |

### 1.3 Pseudocode (chronological run)
```
fit 16 sensor classifiers + reliability on batches 1-2   # source errors μ (16×6)
history ← []
for t = 3 … 10:
    w ← EABR(μ, history)            # uses only labels from batches < t
    predict every observation of batch t with Σ_s w_s · p_s(x)   # committed
    if t ≤ 9:
        reveal 30 audited labels of batch t
        history.append(labels, sensor predictions made BEFORE reveal)
        # first used when predicting batch t+1

EABR(μ, history):
    n_c, k_sc ← discounted counts (g = 0.5 per batch of age)
    m ← argmax_m  betabinomial-loglik(k | n, m, μ) + logN(log m; log 5, 1)   # m = 5 if no history
    prior μ' ← μ;  for unseen classes: μ'_sc ← expit(logit μ_sc + δ_s)
    r̂_s ← mean_c (m μ'_sc + k_sc)/(m + n_c)
    w_s ← max(log(5(1−r̂_s)/r̂_s), 0), floored at 0.05·max, normalised
```
In the development controls the same function is called with an empty history (*before feedback*) and with one 30-label audit from the same batch (*after feedback*).

### 1.4 What was chosen, and when
- The settings g = 0.5, m₀ = 5, the log-sd of 1, the 5% floor and the log-odds mapping were fixed a priori. They are not tuned, because development provides only one audit batch.
- **Fixed-strength ablation.** m was chosen on development before the chronological run, with the rule "best mean after-feedback BA across the three controls". The grid {1, 2, 5, 10, 20, 50} gave a flat curve (0.5994–0.5999), and the winner was **m = 20**.
- **Disclosure.** During early exploration I computed an *oracle* diagnostic with batch 3–10 labels: how well the ensemble could do if it knew each batch's true sensor errors. It showed that much sharper weights would help in batches 8–9. None of the settings above were changed after seeing it. That diagnostic is reported only as an interpretation aid (Section 4).
- **Predictions.** The control predictions were written and committed before the controls were run. They are in `report/predictions.md` (commit `3619f4c`).

---

## 2. Development controls
Sensors are fitted on batch 1. Each control uses batch 2 data and 30 audited distinct originals. There are 3 seeds, and evaluation excludes every copy of an audited original.

| Control | EABR before | EABR after | Audited-loss after | Uniform | Fixed all-sensor | Updated all-sensor |
|---|---|---|---|---|---|---|
| Unchanged | 0.597 | 0.595 | 0.597 | 0.597 | 0.723 | 0.944 |
| Class mix | 0.608 | 0.605 | 0.609 | 0.609 | 0.730 | 0.972 |
| Sensor-1 permutation | 0.594 | 0.592 | 0.594 | 0.593 | 0.541 | 0.869 |

Response diagnostics (mean of 3 seeds):

| Control | EB m | Sensor-1 true balanced error | Sensor-1 weight ×16 (before → after) | L1 weight change | Spearman(r̂, true error) |
|---|---|---|---|---|---|
| Unchanged | 0.90 | 0.565 | 1.09 → 0.92 | 0.16 | 0.81 |
| Class mix | 0.58 | 0.556 | 1.09 → 0.87 | 0.25 | 0.87 |
| Sensor-1 permutation | 0.93 | **0.829** (+0.26 measured) | 1.09 → **0.61** | 0.18 | 0.80 |

![controls](figures/controls.png)

**Comparison with the predictions in `predictions.md`:**
- **Class mix.**
  - *Prediction:* BA within ±0.02, weight change about the same as in the unchanged control. *Result:* BA ✔ (−0.003).
  - The weight change was somewhat larger (L1 0.25 vs 0.16). This is because the audit draws different originals, not because class-0 sensors gained weight.
  - *Prediction:* about 15 class-0 audits. *Result:* ✘. The runner audits 30 **distinct originals**, so the class make-up of the audits follows the distinct originals in the resample (7–11 class-0 audits), not the 50% share of class 0 among the 1,000 rows.
  - *Prediction:* class 5 would be missing. *Result:* ✔ in 2 of 3 seeds, and borrowing was applied there.
- **Sensor-1 permutation.**
  - The predicted rise in error was confirmed. The measured error went from 0.565 to 0.829 (chance is 0.833).
  - The weight fell by 44%, compared with 15% in the unchanged control, so the response was in the predicted direction.
  - *Prediction:* the weight would drop "near the floor". *Result:* ✘. Two things prevented it. First, the batch-1→2 drift already makes every sensor look poor (unchanged mean error ≈ 0.5), so 0.83 against 0.5 is a smaller log-odds gap than 0.83 against 0.25. Second, the error estimate is r̂ ≈ 0.60 rather than 0.83, because classes 2, 3 and 5 had at most 1–3 audits each and are pulled toward the prior.
  - *Prediction:* BA gain ≤ 0.02. *Result:* −0.002. One sensor in 16 does not matter here.
- **Unchanged control.** EB chose m ≈ 0.9, well below 5. It correctly detected that batch 2 differs from batch 1. The change did not help accuracy.

The controls show why weighting cannot help in development. The ensemble's recall on classes 0 and 3 in batch 2 is ≈ 0.01 and 0.00, and **no sensor** has recall above 0.24 or 0.04 on those classes. When the failure is shared by every sensor, reweighting cannot fix it. Refitting on the 30 audited labels can (0.94).

---

## 3. Chronological comparison (primary result)
Training uses batches 1–2. Each batch is predicted, then 30 of its labels are revealed for use from the next batch, for 210 labels in total. The table shows mean balanced accuracy over the 3 audit seeds. The seed SD is ≤ 0.007 for every weighting method, so the methods differ by less than the seed noise until batch 10.

| Method | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | Mean 3–10 | Mean 7–10 |
|---|---|---|---|---|---|---|---|---|---|---|
| **EABR** | .854 | .809 | .842 | .695 | .580 | .349 | .436 | .342 | .613 | .427 |
| Ablation: fixed m = 20 | .854 | .808 | .839 | .698 | .568 | .349 | .431 | .374 | .615 | .430 |
| Audited-loss (m = 5, softmax β = 3) | .854 | .809 | .842 | .695 | .584 | .349 | .432 | .362 | .616 | .432 |
| Source-weighted | .854 | .805 | .835 | .699 | .566 | .348 | .425 | .376 | .613 | .429 |
| Uniform | .848 | .808 | .843 | .700 | .562 | .348 | .426 | .393 | .616 | .432 |
| Fixed all-sensor | .864 | .840 | .919 | .751 | .578 | .576 | .673 | .475 | .709 | .575 |
| Updated all-sensor | .864 | .849 | .971 | .759 | .718 | .756 | .801 | .663 | .798 | .734 |

![chronological](figures/chronological_ba.png)

### 3.1 Focused ablation: adaptive m vs fixed m = 20
Paired difference, EABR minus the fixed-m version (the same audits are used for both):

| Seed | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| 841 | +.003 | .000 | .000 | +.013 | .000 | +.005 | **−.033** |
| 842 | .000 | +.008 | −.003 | +.006 | +.001 | +.005 | **−.032** |
| 843 | .000 | .000 | −.007 | +.014 | .000 | +.005 | **−.032** |

- The adaptive pull wins in batch 7 (+0.011) and batch 9 (+0.005) in all three seeds.
- It loses in batch 10 by −0.032 in all three seeds.
- Net effect: −0.002 over batches 3–10, i.e. no gain.
- Extra one-component ablations (mean BA over batches 3–10):
  - no recency discount: 0.616
  - no missing-class borrowing: 0.614
  - baseline softmax mapping: 0.613
  - None differs from EABR (0.613) by more than 0.003. Borrowing mattered only in batches 4–6, where class 5 is absent from both the batch and the audits.

### 3.2 Sensor-weight trajectories
![weights](figures/weight_trajectories.png)

EABR does respond:
- Sensor 6 falls to 0.09× uniform by batch 10.
- Sensors 1, 9 and 10 fall to about 0.4×.
- Sensors 3, 4, 12, 15 and 16 rise to 1.4–1.8×.

The fixed-m = 20 version stays within about 0.75–1.2× uniform throughout. The entropy ratio of EABR's weights declines from 0.999 to 0.952. Its weights are therefore still far from concentrated on a few sensors.

### 3.3 Did the evidence arrive soon enough?
![evidence](figures/evidence_diagnostics.png)

- **Left panel.** The EB pull strength falls from 5 to about 1.6 after one audit, then to 0.8 by batch 10. The audits show clearly that the source errors no longer describe the sensors: true mean balanced error rises from 0.36 in batch 3 to 0.73 in batch 8. EABR follows that evidence rather than holding on to the initial weights.
- **Right panel.** The key test is whether the estimate ranks sensors correctly *for the batch being predicted*. The Spearman correlation between EABR's r̂ and the true errors is 0.5–0.78 for batches 3–7. It falls to 0.40 at batch 8 and to **0.04 at batch 10**.
- **The limit is the lag, not the label count.** An oracle that knew batch t−1's *true* errors exactly would rank batch 10's sensors at ρ = −0.06. A model whose evidence is always one batch behind cannot do better than that, so more labels per batch would not help in batch 10.

### 3.4 Per-class recalls (mean over seeds; NaN = class absent)
![recall](figures/per_class_recall.png)

Class 5 is absent from batches 3–5. Every ensemble method collapses on classes 0 and 1 in batches 8–9 (recall 0.00), and EABR has the same collapse. The common-mode check (`results/analysis/common_mode.csv`, evaluation-only) shows why:
- **Batch 8, classes 0 and 1.** Only sensors 3 and 12 recognize class 0 (recall 0.97 and 1.00). Only sensors **1, 9 and 10** recognize class 1 (recall 1.00), and the other sensors outvote them. Sensors 1, 9 and 10 are exactly the ones EABR down-weighted to about 0.4–0.6× for poor *average* reliability. Down-weighting "unreliable" sensors removed the only sensors that could recognize class 1. One global vector of 16 weights cannot express "trust sensor 3 when it says class 0, and sensor 10 when it says class 1". That would need class-conditional (confusion-matrix) weights, which the `weights()` interface does not allow.
- **Batch 9, class 5.** 99% of rows are wrong for *every* sensor (best sensor recall 0.01). No weighting, however sharp, can recover them.

The updated all-sensor classifier keeps classes 0 and 1 above 0.9 in batches 8–9 because it learns new decision boundaries, not new weights.

---

## 4. Conclusions

1. **Did the evidence arrive soon enough?** Partly. After the first audit (30 labels) the drift was already detectable: EB m fell from 5 to about 1.6. Per-sensor rankings were moderately predictive up to batch 7. But predictive reliability changes on the same time scale as the one-batch feedback lag. When the weights could finally have been sharp (batches 8–10), the past evidence was a weak (batch 8, ρ = 0.40) or useless (batch 10, ρ ≈ 0) guide to the batch being predicted.
2. **Weak and misleading feedback: batch 10.** By batch 10 EABR had its strongest evidence: 210 labels, m = 0.78 and the sharpest weights. It gave the most weight to sensor 12 (1.8×), the best sensor in both batch 8 and batch 9, and to sensors 3, 4, 15 and 16. It cut sensor 6 to 0.09×, since sensor 6 was the worst sensor in batches 8 and 9. In batch 10:
   - sensors 3 and 4 remained the best;
   - sensor 12 fell to 11th of 16 and sensor 16 to 14th;
   - sensor 6 rose to 4th best;
   - the ranking correlation with batch 9 is −0.06. EABR scored 0.342 BA, worse than the fixed-m version (0.374) and uniform weights (0.393), in all three seeds. Confident adaptation turned feedback that was accurate when collected into the wrong guide for the next batch.
3. **Weak feedback in development.** With a single 30-label audit, classes 2, 3 and 5 had 0–3 labels each. Even a sensor whose error was known to have jumped from 0.56 to 0.83 lost only 44% of its weight, and that was appropriate given the uncertainty. Retaining near-initial weights was also the right outcome in the class-mix control, where nothing about within-class reliability had changed.
4. **Is a different response to evidence useful?** Not here. Compared with a fixed-strength rule, the adaptive pull wins small (+0.005 to +0.013 in batches 7 and 9) and loses large (−0.032 in batch 10). Over batches 3–10 the net is zero. The supplied audited-loss baseline, uniform weights and EABR are statistically indistinguishable.
5. **What would help.** The binding limits are not the stabilization strength. They are:
   - failures shared across sensors, which no weighting can fix;
   - class-specific competence, which global weights cannot express;
   - the one-batch lag.

   The same 210 labels give +0.18 BA when used to refit the all-sensor classifier. For this dataset, "when to stop trusting a sensor" matters less than "when to stop trusting the decision boundaries".

**Limitations.**
- The beta-binomial likelihood treats the 16 sensors as independent on the same audited rows, so EB m is somewhat overconfident (smaller than a fully correlated model would give).
- Seeds vary only the audit stream, not the physical experiment.
- The development split provides one audit step, so it cannot tune the temporal settings g or m₀.

---

## 5. Reproducing
```
python run.py --project 2 --split development --include-student --output results/dev_eabr
python run.py --project 2 --split test --include-student --output results/test_eabr
# focused ablation (m chosen on development grid 1,2,5,10,20,50 → 20)
P2_FIXED_M=20  python run.py --project 2 --split test --include-student --output results/test_fixedm20
# extra ablations: P2_DISCOUNT=1 | P2_NO_BORROW=1 | P2_MAPPING=softmax3
python analysis_p2.py          # diagnostics (some evaluation-only, clearly marked)
python make_report_figures.py  # report/figures/*.png
python make_report_tables.py   # tables in this report
```
Per-batch weights for every method are in `results/test_*/sensor_weights.csv`. Diagnostics are in `results/analysis/`.
