# Predictions recorded before running the development controls

Method: Evidence-Adaptive Balanced Reliability (EABR), `project2_sensor_drift/student.py`.
Sensors are fitted on batch 1; each control draws 30 audited labels from batch 2.

**A. Class-mix control** (500 class-0 draws and 100 per other class, sampled from the same within-class pools).
- Within-class sensor errors are unchanged by construction. Reliability is class-balanced, so the
  *expected* weight change should match the unchanged control. Any extra change should come only from
  sampling noise.
- Class 0 is now about half the sample, so about 15 of the 30 audits are class 0 and about 3 come from each
  other class. Class 5 has only 5 originals in batch 2, so it is likely to be missing or nearly
  missing from the audits. Missing-class borrowing should apply there.
- Expected: after-feedback balanced accuracy within about ±0.02 of before-feedback, and a weight change of
  similar size to the unchanged control. If overall (unbalanced) error had been used, the weights would
  have tilted toward sensors that are good on class 0. We do not expect that here.

**B. Sensor-1 permutation control.**
- Sensor 1's features are no longer tied to the label, so its error should rise toward chance (about 0.83).
  The size of that rise is measured, not assumed.
- With 30 audits, a jump from about 0.25 source error to about 0.8 is strong evidence. Empirical Bayes should
  choose a smaller m than in the unchanged control, and sensor 1's weight should fall close to the floor
  (5% of the largest weight).
- The other 15 sensors are unchanged, so their weights should move as in the unchanged control.
- Expected effect on balanced accuracy: a small gain from feedback (≤ 0.02), because one sensor in
  16 carries only about 6% of the weight even before feedback.

**Unchanged control.** Batch 2 already differs from batch 1 (real drift). Expect a moderate EB m and
modest weight changes. We expect no large accuracy change, because the sensor classifiers stay fixed.
