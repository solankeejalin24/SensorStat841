"""Figures for the Project 2 report (reads results/ written by run.py and analysis_p2.py)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import ROOT
R = ROOT / 'results'; F = ROOT / 'report' / 'figures'; F.mkdir(parents=True, exist_ok=True)
C = dict(eabr='#257de0', fixed_m20='#f47230', audited_loss='#00b894', uniform='#6a4ce2')
GREY, INK, INK2 = '#8a8a8a', '#191919', '#666666'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.grid': True, 'grid.alpha': .18, 'lines.linewidth': 2})
batches = range(3, 11)

def ba(folder, method):
    d = pd.read_csv(R / folder / 'metrics.csv'); d = d[d.method == method]
    g = d.groupby('batch').balanced_accuracy; return g.mean().values, g.min().values, g.max().values

# 1. chronological balanced accuracy
fig, ax = plt.subplots(figsize=(7.5, 4))
series = [('EABR (adaptive m)', 'test_eabr', 'student', C['eabr'], '-', 'o'),
          ('Ablation: fixed m = 20', 'test_fixedm20', 'student', C['fixed_m20'], '-', 's'),
          ('Audited-loss baseline', 'test_eabr', 'audited_loss', C['audited_loss'], '-', '^'),
          ('Uniform ensemble', 'test_eabr', 'uniform', C['uniform'], '-', 'D'),
          ('Updated all-sensor', 'test_eabr', 'updated_all_sensor', INK, '--', None),
          ('Fixed all-sensor', 'test_eabr', 'fixed_all_sensor', GREY, ':', None)]
for lab, fo, me, col, ls, mk in series:
    m, lo, hi = ba(fo, me)
    ax.plot(batches, m, ls, color=col, marker=mk, ms=5, label=lab)
    if mk: ax.fill_between(batches, lo, hi, color=col, alpha=.15, lw=0)
ax.set(xlabel='Chronological batch (labels from batch t first used at t+1)', ylabel='Balanced accuracy',
       ylim=(.3, 1), title='Chronological comparison (mean over 3 audit seeds; band = seed range)')
ax.legend(fontsize=7.5, ncol=2, loc='lower left', frameon=False)
fig.tight_layout(); fig.savefig(F / 'chronological_ba.png', dpi=170); plt.close(fig)

# 2. weight trajectories (seed-averaged): EABR vs fixed m
t = pd.read_csv(R / 'analysis' / 'reliability_trajectories.csv')
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, rule, title in zip(axes, ['eabr', 'fixed_m20'], ['EABR (adaptive m)', 'Ablation: fixed m = 20']):
    W = t[t.rule == rule].groupby('batch')[[f'w_{s}' for s in range(1, 17)]].mean().values * 16
    im = ax.imshow(W.T, cmap='RdBu', vmin=0, vmax=2, aspect='auto', origin='lower')
    ax.set(xticks=range(8), xticklabels=list(batches), yticks=range(16), yticklabels=range(1, 17),
           xlabel='Batch predicted', title=title); ax.grid(False)
axes[0].set_ylabel('Sensor')
cb = fig.colorbar(im, ax=axes, shrink=.85); cb.set_label('Weight × 16 (1 = uniform)')
fig.savefig(F / 'weight_trajectories.png', dpi=170, bbox_inches='tight'); plt.close(fig)

# 3. evidence diagnostics: m, and whether the estimated ranking predicts the batch
d = pd.read_csv(R / 'analysis' / 'chronological_diagnostics.csv')
lag = pd.read_csv(R / 'analysis' / 'lagged_predictiveness.csv')
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
e = d[d.rule == 'eabr'].groupby('batch').m
axes[0].plot(batches, e.mean(), '-o', color=C['eabr'], ms=5, label='EABR: empirical-Bayes m')
axes[0].fill_between(batches, e.min(), e.max(), color=C['eabr'], alpha=.15, lw=0)
axes[0].axhline(20, color=C['fixed_m20'], label='Ablation: fixed m = 20'); axes[0].axhline(5, color=GREY, ls=':', label='Prior centre / audited-loss (5)')
axes[0].set(yscale='log', xlabel='Batch predicted', ylabel='Prior strength m (pseudo-labels per class)', title='Pull toward source errors')
axes[0].legend(fontsize=7, frameon=False, loc='lower left')
for rule, col, lab in [('eabr', C['eabr'], 'EABR estimate'), ('fixed_m20', C['fixed_m20'], 'Fixed m = 20 estimate')]:
    s = d[d.rule == rule].groupby('batch').spearman_est_vs_true.mean()
    axes[1].plot(batches, s.values, '-o', color=col, ms=5, label=lab)
axes[1].plot(lag.batch, lag.spearman_prev_true_vs_true, '--', color=INK, label='True error of batch t−1 (oracle lag)')
axes[1].plot(lag.batch, lag.spearman_source_vs_true, ':', color='#6a4ce2', label='Source errors only (no audits)')
axes[1].axhline(0, color=GREY, lw=1)
axes[1].set(xlabel='Batch predicted', ylabel='Spearman ρ with true sensor error', ylim=(-.4, 1), title='Does past evidence rank sensors correctly?')
axes[1].legend(fontsize=7, frameon=False, loc='lower left')
fig.tight_layout(); fig.savefig(F / 'evidence_diagnostics.png', dpi=170); plt.close(fig)

# 4. controls
cd = pd.read_csv(R / 'analysis' / 'control_diagnostics.csv')
dm = pd.read_csv(R / 'dev_eabr' / 'metrics.csv')
ctrls = ['unchanged', 'class_mix', 'sensor_permutation']
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
x = np.arange(3); wd = .2
for j, (me, ph, lab, col) in enumerate([('student', 'before_feedback', 'EABR before feedback', '#9fc4ef'),
                                       ('student', 'after_feedback', 'EABR after feedback', C['eabr']),
                                       ('audited_loss', 'after_feedback', 'Audited-loss after', C['audited_loss']),
                                       ('updated_all_sensor', 'after_feedback', 'Updated all-sensor', INK)]):
    v = [dm[(dm.control == c) & (dm.method == me) & (dm.phase == ph)].balanced_accuracy.mean() for c in ctrls]
    axes[0].bar(x + (j - 1.5) * wd, v, wd - .02, color=col, label=lab)
axes[0].set(xticks=x, xticklabels=['Unchanged', 'Class mix', 'Sensor-1 perm.'], ylabel='Balanced accuracy', ylim=(0, 1.25), title='Development controls')
axes[0].legend(fontsize=7, frameon=False, loc='upper left', ncol=2)
for c, col, mk in zip(ctrls, [GREY, C['fixed_m20'], C['eabr']], ['o', 's', '^']):
    s = cd[cd.control == c]
    axes[1].scatter(s.sensor1_true_balanced_err, s.sensor1_w_after * 16, color=col, marker=mk, s=40, label=c.replace('_', ' '))
axes[1].axhline(cd.sensor1_w_before.iloc[0] * 16, color=INK2, ls=':', lw=1, label='Sensor-1 weight before feedback')
axes[1].set(xlabel='Sensor-1 true balanced error on evaluated rows', ylabel='Sensor-1 weight × 16 after feedback',
            title='Response to the permuted sensor', ylim=(0, 1.3))
axes[1].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(F / 'controls.png', dpi=170); plt.close(fig)

# 5. per-class recall heatmap (seed mean)
d = pd.read_csv(R / 'test_eabr' / 'metrics.csv'); fx = pd.read_csv(R / 'test_fixedm20' / 'metrics.csv')
fx = fx[fx.method == 'student'].assign(method='fixed_m20')
d = pd.concat([d, fx]).replace({'student': 'eabr'})
meths = ['eabr', 'fixed_m20', 'audited_loss', 'uniform', 'fixed_all_sensor', 'updated_all_sensor']
fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.3), sharex=True, sharey=True, constrained_layout=True)
for ax, me in zip(axes.flat, meths):
    M = d[d.method == me].groupby('batch')[[f'recall_{c}' for c in range(6)]].mean().values
    im = ax.imshow(M.T, cmap='Blues', vmin=0, vmax=1, aspect='auto', origin='lower')
    for (i, j), v in np.ndenumerate(M):
        ax.text(i, j, '—' if np.isnan(v) else ('1' if round(v, 2) >= 1 else f'{v:.2f}'[1:]), ha='center', va='center', fontsize=7.5,
                color='white' if (not np.isnan(v) and v > .6) else INK)
    ax.set(xticks=range(8), xticklabels=list(batches), title={'eabr': 'EABR', 'fixed_m20': 'Fixed m = 20', 'audited_loss': 'Audited-loss', 'uniform': 'Uniform', 'fixed_all_sensor': 'Fixed all-sensor', 'updated_all_sensor': 'Updated all-sensor'}[me]); ax.grid(False)
axes[0, 0].set(yticks=range(6), yticklabels=[f'class {c}' for c in range(6)])
for ax in axes[1]: ax.set_xlabel('Batch')
fig.colorbar(im, ax=axes, shrink=.8).set_label('Recall (— = class absent)')
fig.savefig(F / 'per_class_recall.png', dpi=170, bbox_inches='tight'); plt.close(fig)
print('figures in', F)
