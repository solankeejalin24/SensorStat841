"""Print the tables used in report/REPORT.md (reads results/)."""
import json, numpy as np, pandas as pd
pd.set_option('display.width', 250); R = 'results/'
d = pd.read_csv(R + 'test_eabr/metrics.csv').replace({'student': 'EABR'})
abl = {'abl_fixed_m20': 'test_fixedm20', 'abl_no_discount': 'test_nodiscount',
       'abl_no_borrow': 'test_noborrow', 'abl_softmax3': 'test_softmax3'}
for k, v in abl.items():
    x = pd.read_csv(R + v + '/metrics.csv'); d = pd.concat([d, x[x.method == 'student'].assign(method=k)])
tab = d.groupby(['method', 'batch']).balanced_accuracy.mean().unstack()
tab['mean3-10'] = tab.mean(1); tab['mean7-10'] = tab[[7, 8, 9, 10]].mean(1)
print('== chronological BA (seed mean)'); print(tab.round(3).to_string())
print('== seed sd'); print(d.groupby(['method', 'batch']).balanced_accuracy.std().unstack().round(3).to_string())
a = d[d.method == 'EABR'].set_index(['seed', 'batch']).balanced_accuracy
b = d[d.method == 'abl_fixed_m20'].set_index(['seed', 'batch']).balanced_accuracy
print('== EABR - fixed m20 per seed/batch'); print((a - b).unstack('batch').round(3).to_string())
for m in ['EABR', 'abl_fixed_m20', 'audited_loss', 'uniform', 'updated_all_sensor', 'fixed_all_sensor']:
    print('== recalls', m); print(d[d.method == m].groupby('batch')[[f'recall_{c}' for c in range(6)]].mean().round(2).to_string())
c = pd.read_csv(R + 'dev_eabr/metrics.csv').replace({'student': 'EABR'})
print('== controls'); print(c.groupby(['control', 'method', 'phase']).balanced_accuracy.mean().unstack().round(4).to_string())
print(c[c.method.isin(['EABR'])].groupby(['control', 'phase'])[[f'recall_{k}' for k in range(6)]].mean().round(3).to_string())
print(pd.read_csv(R + 'analysis/control_diagnostics.csv').to_string())
x = pd.read_csv(R + 'analysis/chronological_diagnostics.csv')
print(x.groupby(['rule', 'batch'])[['m', 'classes_seen', 'spearman_est_vs_true', 'weight_entropy_ratio']].mean().round(3).to_string())
s = json.load(open('project2_sensor_drift/data/audit_streams.json'))
for seed in ['841', '842', '843']:
    print(seed, [np.bincount(np.load(f'project2_sensor_drift/data/batch{t}.npz')['y'][s[seed][str(t)]], minlength=6).tolist() for t in range(3, 10)])
