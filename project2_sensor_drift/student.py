"""Return 16 nonnegative sensor weights, with positive sum.

source_class_errors: 16 by 6, estimated on source validation observations.
history: list of dicts with y (audited labels) and predictions
(16 by number audited, stored BEFORE those labels were revealed).
An empty history means no target labels are available. Classes are 0,...,5.
Only these labels may influence the weights. The runner normalizes weights.

Method: Evidence-Adaptive Balanced Reliability (EABR)
----------------------------------------------------
Reliability of sensor s is its CLASS-BALANCED error
    r_s = (1/6) * sum_c P(sensor s predicts != c | y = c, current period),
so a change in class frequencies alone does not change r_s.

1. Evidence. Every past audit batch b (age a_b = 0 for the most recent) adds
   discounted counts  n_c += g^a_b * #{audited labels of class c}  and
   k_sc += g^a_b * #{those that sensor s got wrong}.  The discount g = 0.5 is
   how disagreeing past errors are handled: older audits count half as much
   per batch, so they lose out to recent ones while still adding sample size.
2. Prior. Each class error has a Beta prior with mean equal to the source
   holdout error mu_sc and strength m pseudo-observations.
3. Adaptive pull strength (the distinctive component). m is chosen by
   maximum a posteriori empirical Bayes: maximize the beta-binomial
   likelihood of the audit counts given the source means, plus a
   log-normal prior on m centered at m0 = 5 (the supplied baseline's value).
   If audits agree with the source, the likelihood favors large m (stay near
   the initial weights); if they disagree strongly, it favors small m. With
   weak evidence the likelihood is flat and m stays near m0.
4. Missing classes. A class with no audited labels gets no direct update;
   its prior mean is moved by the sensor's evidence-weighted logit drift
   estimated from the observed classes, shrunk by m. Observed classes keep
   their own counts.
5. Weights. Posterior mean class errors are averaged over the six classes
   (equal weight) and mapped by the weighted-voting log-odds rule
       w_s = max(log((K-1)(1 - r_s) / r_s), 0),   K = 6,
   floored at 5% of the largest weight so that no sensor is discarded
   permanently. A sensor at chance error (5/6) gets the floor.

Environment variables select the ablations (defaults = full method):
    P2_FIXED_M   : use a fixed prior strength instead of empirical Bayes.
    P2_DISCOUNT  : recency discount g (default 0.5; 1 = no forgetting).
    P2_NO_BORROW : '1' disables missing-class drift borrowing.
    P2_MAPPING   : 'logodds' (default) or 'softmax3' (baseline mapping).
"""
import os
import numpy as np
from scipy.special import betaln, expit, logit

K = 6
M0 = 5.0              # center of the prior on m (the supplied baseline's value)
LOG_M_SD = 1.0        # sd of log m prior
M_GRID = np.exp(np.linspace(np.log(0.5), np.log(500.0), 121))
EPS = 0.01            # clip for probabilities
FLOOR = 0.05          # floor, relative to the largest weight

LAST = {}             # diagnostics from the most recent call (for reporting)


def _config():
    fixed = os.environ.get('P2_FIXED_M')
    return dict(fixed_m=float(fixed) if fixed else None,
                discount=float(os.environ.get('P2_DISCOUNT', '0.5')),
                borrow=os.environ.get('P2_NO_BORROW', '0') != '1',
                mapping=os.environ.get('P2_MAPPING', 'logodds'))


def discounted_counts(history, discount):
    """n: (6,) discounted audited count per class; k: (16, 6) discounted errors."""
    n = np.zeros(K); k = np.zeros((16, K))
    for age, h in enumerate(reversed(history)):
        g = discount ** age
        y = np.asarray(h['y']); pred = np.asarray(h['predictions'])
        for c in range(K):
            mask = y == c
            n[c] += g * mask.sum()
            k[:, c] += g * np.sum(pred[:, mask] != c, axis=1)
    return n, k


def eb_strength(mu, n, k):
    """MAP prior strength m: beta-binomial likelihood plus log-normal prior."""
    seen = n > 0
    if not seen.any():
        return M0, np.nan
    mu_s = mu[:, seen]; n_s = np.broadcast_to(n[seen], mu_s.shape); k_s = k[:, seen]
    best, best_val = M0, -np.inf
    for m in M_GRID:
        a, b = m * mu_s, m * (1 - mu_s)
        ll = np.sum(betaln(a + k_s, b + n_s - k_s) - betaln(a, b))
        val = ll - 0.5 * ((np.log(m) - np.log(M0)) / LOG_M_SD) ** 2
        if val > best_val:
            best, best_val = m, val
    return float(best), float(best_val)


def reliability(source_class_errors, history, cfg=None):
    """Posterior mean class-balanced error per sensor and diagnostics."""
    cfg = cfg or _config()
    mu = np.clip(np.asarray(source_class_errors, float), EPS, 1 - EPS)
    n, k = discounted_counts(history, cfg['discount'])
    m = cfg['fixed_m'] if cfg['fixed_m'] is not None else eb_strength(mu, n, k)[0]
    seen = n > 0
    prior = mu.copy()
    drift = np.zeros(16)
    if cfg['borrow'] and seen.any() and (~seen).any():
        # Sensor-level logit drift from observed classes (Jeffreys-smoothed),
        # weighted by evidence and shrunk toward zero by the prior strength m.
        raw = np.clip((k[:, seen] + 0.5) / (n[seen] + 1.0), EPS, 1 - EPS)
        shift = logit(raw) - logit(mu[:, seen])
        drift = (shift * n[seen]).sum(1) / (n[seen].sum() + m)
        prior[:, ~seen] = expit(logit(mu[:, ~seen]) + drift[:, None])
    post = (m * prior + k) / (m + n)
    return post.mean(1), dict(m=m, n=n, post=post, drift=drift)


def map_weights(r, mapping='logodds'):
    if mapping == 'softmax3':
        w = np.exp(-3 * (r - r.min()))
        return w / w.sum()
    r = np.clip(r, EPS, 1 - EPS)
    w = np.maximum(np.log((K - 1) * (1 - r) / r), 0.0)
    if w.max() <= 0:
        return np.ones(16) / 16
    w = np.maximum(w, FLOOR * w.max())
    return w / w.sum()


def weights(source_class_errors, history):
    cfg = _config()
    r, info = reliability(source_class_errors, history, cfg)
    w = map_weights(r, cfg['mapping'])
    LAST.clear(); LAST.update(info, r=r, w=w)
    return w
