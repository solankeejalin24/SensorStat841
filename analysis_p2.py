"""Diagnostics for the EABR report: reliability trajectories, chosen m,
predictiveness of past audits, control-level sensor-1 error change.
Uses saved runner outputs plus recomputed sensor predictions (no new labels)."""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from p2 import setup, probabilities, controls
from common import load, ROOT, FOLDERS, SEEDS
sys.path.insert(0, str(ROOT / FOLDERS[2]))
import student as S

OUT = ROOT / 'results' / 'analysis'; OUT.mkdir(parents=True, exist_ok=True)
cfg = dict(fixed_m=None, discount=0.5, borrow=True, mapping='logodds')

def true_err(pred, y):
    return np.array([[np.mean(pred[s, y == c] != c) if np.any(y == c) else np.nan for c in range(6)] for s in range(16)])

# ---------- development controls ----------
d1 = load(2, 'batch1.npz'); d2 = load(2, 'batch2.npz')
models, se_dev, _ = setup(d1['X'], d1['y'])
rows = []
for seed in SEEDS:
    for name, X, y, orig in controls(d2['X'], d2['y'], seed):
        f = np.load(ROOT / 'results/dev_eabr' / f'control_{name}_{seed}.npz')
        preds = f['pre_audit_sensor_predictions']; audit = f['audit_positions']; mask = f['evaluation_mask']
        hist = [{'y': y[audit], 'predictions': preds[:, audit]}]
        r, info = S.reliability(se_dev, hist, cfg)
        te = true_err(preds[:, mask], y[mask])
        w0 = S.map_weights(se_dev.clip(.01, .99).mean(1)); w1 = S.map_weights(r)
        rows.append(dict(seed=seed, control=name, m=info['m'],
                         audited_class_counts=' '.join(map(str, np.bincount(y[audit], minlength=6))),
                         sensor1_source_err=se_dev[0].mean(), sensor1_true_balanced_err=np.nanmean(te[0]),
                         sensor1_est_err=r[0], sensor1_w_before=w0[0], sensor1_w_after=w1[0],
                         max_abs_weight_change=np.abs(w1 - w0).max(),
                         weight_L1_change=np.abs(w1 - w0).sum(),
                         spearman_est_vs_true=spearmanr(r, np.nanmean(te, 1))[0]))
pd.DataFrame(rows).to_csv(OUT / 'control_diagnostics.csv', index=False)

# ---------- chronological ----------
Xs = np.column_stack([d1['X'], d2['X']]); ys = np.r_[d1['y'], d2['y']]
models, se, _ = setup(Xs, ys)
streams = json.loads((ROOT / FOLDERS[2] / 'data' / 'audit_streams.json').read_text())
B = {t: load(2, f'batch{t}.npz') for t in range(3, 11)}
P = {t: probabilities(models, B[t]['X']).argmax(2) for t in B}
TE = {t: np.nanmean(true_err(P[t], B[t]['y']), 1) for t in B}   # evaluation-only
np.save(OUT / 'true_balanced_sensor_error.npy', np.array([TE[t] for t in B]))
rows = []; traj = []
for seed in SEEDS:
    hist = []
    for t in B:
        for tag, c in [('eabr', cfg), ('fixed_m20', dict(cfg, fixed_m=20.0))]:
            r, info = S.reliability(se, hist, c)
            w = S.map_weights(r)
            rows.append(dict(seed=seed, batch=t, rule=tag, m=info['m'], labels=30 * len(hist),
                             classes_seen=int((info['n'] > 0).sum()),
                             spearman_est_vs_true=spearmanr(r, TE[t])[0],
                             mean_est_err=r.mean(), mean_true_err=TE[t].mean(),
                             weight_entropy_ratio=float(-(w * np.log(w)).sum() / np.log(16))))
            traj.append(dict(seed=seed, batch=t, rule=tag, **{f'r_{s+1}': r[s] for s in range(16)},
                             **{f'w_{s+1}': w[s] for s in range(16)}))
        if t < 10:
            a = np.array(streams[str(seed)][str(t)])
            hist.append({'y': B[t]['y'][a], 'predictions': P[t][:, a]})
pd.DataFrame(rows).to_csv(OUT / 'chronological_diagnostics.csv', index=False)
pd.DataFrame(traj).to_csv(OUT / 'reliability_trajectories.csv', index=False)
# Is last batch's TRUE reliability predictive of the next? (evaluation-only ceiling on lagged evidence)
stab = [dict(batch=t, spearman_prev_true_vs_true=spearmanr(TE[t - 1], TE[t])[0],
             spearman_source_vs_true=spearmanr(se.mean(1), TE[t])[0]) for t in range(4, 11)]
pd.DataFrame(stab).to_csv(OUT / 'lagged_predictiveness.csv', index=False)
print(pd.DataFrame(rows).groupby(['rule', 'batch'])[['m', 'spearman_est_vs_true', 'mean_est_err', 'mean_true_err', 'weight_entropy_ratio']].mean().round(3))
print(pd.DataFrame(stab).round(3))
print(pd.read_csv(OUT / 'control_diagnostics.csv').round(3).to_string())

# ---------- common-mode failure check (evaluation-only) ----------
cm = []
for t in B:
    y = B[t]['y']
    for c in range(6):
        if not np.any(y == c): continue
        rec = (P[t][:, y == c] == c).mean(1)
        cm.append(dict(batch=t, cls=c, best_sensor_recall=rec.max(), n_sensors_recall_over_half=int((rec > .5).sum()),
                       share_rows_no_sensor_correct=float(np.mean(~(P[t][:, y == c] == c).any(0)))))
cm = pd.DataFrame(cm); cm.to_csv(OUT / 'common_mode.csv', index=False)
print(cm[cm.batch.isin([8, 9, 10])].round(2).to_string())
mdev, _, _ = setup(d1['X'], d1['y']); pd2 = probabilities(mdev, d2['X']).argmax(2)
for c in range(6):
    rec = (pd2[:, d2['y'] == c] == c).mean(1); print('dev batch2 class', c, 'best sensor recall', rec.max().round(2), 'sensors>0.5', (rec > .5).sum())

# ---------- oracle weights (evaluation-only; uses each batch's TRUE errors) ----------
from scipy.special import softmax
from common import metrics
orc = []
for t in B:
    Q = probabilities(models, B[t]['X']); y = B[t]['y']
    for tag, w in [('uniform', np.ones(16) / 16), ('true_errors_logodds_map', S.map_weights(TE[t])),
                   ('true_errors_softmax20', softmax(-20 * TE[t]))]:
        orc.append(dict(batch=t, weights=tag, balanced_accuracy=metrics(
            y, np.einsum('s,snc->nc', w, Q).argmax(1), range(6))['balanced_accuracy']))
orc = pd.DataFrame(orc); orc.to_csv(OUT / 'oracle_weights.csv', index=False)
print(orc.pivot(index='weights', columns='batch', values='balanced_accuracy').round(3).to_string())
