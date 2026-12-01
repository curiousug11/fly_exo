"""Benchmark job B (cuML, GPU): supervised random-forest classifier.

Same inputs/standardisation as bench_torch.py. Train = tr (normal, 0) + ava (500 anomalous, 1).
cuML RF has no class_weight, so anomalies are replicated to balance classes (n_normal/n_anom copies).
Fixed defaults: 300 trees, max_depth 16, max_features sqrt, n_bins 128. Score = P(anomalous).
Outputs out/scores_rf.npz: rf_seed{k}__{va,te,ate}.
"""
import numpy as np, time, os
from cuml.ensemble import RandomForestClassifier
os.makedirs('out', exist_ok=True); t0 = time.time()
F = np.load('fly_inputs.npz'); S = {k: F[k].astype(np.float32) for k in F.files}
mu, sd = S['tr'].mean(0), S['tr'].std(0) + 1e-8
S = {k: ((v - mu) / sd).astype(np.float32) for k, v in S.items()}
rep = int(round(len(S['tr']) / len(S['ava'])))
X = np.concatenate([S['tr'], np.repeat(S['ava'], rep, axis=0)])
y = np.concatenate([np.zeros(len(S['tr'])), np.ones(len(S['ava']) * rep)]).astype(np.int32)
print('train', X.shape, 'anomaly copies', rep, flush=True)
out = {}
for seed in range(3):
    rf = RandomForestClassifier(n_estimators=300, max_depth=16, max_features='sqrt', n_bins=128, random_state=seed)
    rf.fit(X, y)
    for nm in ['va', 'te', 'ate']:
        out[f'rf_seed{seed}__{nm}'] = np.asarray(rf.predict_proba(S[nm]))[:, 1].astype(np.float32)
    print(f'rf seed {seed} done t={time.time()-t0:.0f}s', flush=True)
np.savez_compressed('out/scores_rf.npz', **out)
print('ALL DONE', time.time() - t0)
