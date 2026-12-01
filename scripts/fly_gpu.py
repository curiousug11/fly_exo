"""Fly Bloom Filter novelty detection (Dasgupta et al. 2018 PNAS) on per-spectrum z-scored spectra - GPU.

Input fly_inputs.npz: tr/va/te (normal) and ava/ate (anomalous) per-spectrum z-scored, float32 (N,256).
Circuit:
  PN  : optional per-channel standardisation with TRAIN stats (chan_std)
  KC  : m Kenyon cells, each sums s randomly chosen PNs (binary sparse weights)
  APL : winner-take-all, top k = round(frac*m) KCs active
  MBON: w_j = (1-eps)^{c_j}, c_j = # normal training spectra activating KC j; novelty = mean_{active} w_j
Also exact kNN distance baseline (Euclidean, k=1,5,10) in the same PN space.
Outputs out/fly_scores.npz: per (config, seed, eps) val/test scores; out/knn_scores.npz.
"""
import numpy as np, torch, itertools, time, json, os
os.makedirs('out', exist_ok=True)
dev = 'cuda'
F = np.load('fly_inputs.npz')
raw = {k: torch.tensor(F[k], device=dev) for k in ['tr', 'va', 'te', 'ava', 'ate']}
EVAL = ['va', 'te', 'ava', 'ate']
EPS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
t0 = time.time()

def pn_space(chan_std):
    if not chan_std:
        return raw
    mu, sd = raw['tr'].mean(0), raw['tr'].std(0) + 1e-8
    return {k: (v - mu) / sd for k, v in raw.items()}

def tags(Z, M, k, chunk=8192):
    return torch.cat([torch.topk(Z[i:i+chunk] @ M, k, dim=1).indices for i in range(0, len(Z), chunk)])

out = {}; meta = []
for chan_std in [True, False]:
    S = pn_space(chan_std); d = S['tr'].shape[1]
    for m, s, frac in itertools.product([2560, 10240, 40960], [6, 26, 64], [0.01, 0.05]):
        k = max(1, round(frac * m))
        for seed in range(3):
            g = torch.Generator(device=dev).manual_seed(1000 * seed + 7)
            pick = torch.rand(d, m, generator=g, device=dev).argsort(0)[:s]   # s PN inputs per KC
            M = torch.zeros(d, m, device=dev); M.scatter_(0, pick, 1.0)
            cnt = torch.bincount(tags(S['tr'], M, k).flatten(), minlength=m).double()
            T = {nm: tags(S[nm], M, k) for nm in EVAL}
            for eps in EPS:
                w = (1 - eps) ** cnt
                key = f'c{int(chan_std)}_m{m}_s{s}_f{frac}_seed{seed}_e{eps}'
                for nm in EVAL:
                    out[f'{key}__{nm}'] = w[T[nm]].mean(1).float().cpu().numpy()
                meta.append(dict(key=key, chan_std=chan_std, m=m, s=s, frac=frac, seed=seed, eps=eps))
        print(f'chan_std={chan_std} m={m} s={s} frac={frac} done t={time.time()-t0:.0f}s', flush=True)
np.savez_compressed('out/fly_scores.npz', **out)
json.dump(meta, open('out/fly_meta.json', 'w'))

# kNN baseline
knn = {}
for chan_std in [True, False]:
    S = pn_space(chan_std); tr = S['tr']; trn = (tr ** 2).sum(1)
    for nm in EVAL:
        Z = S[nm]; ds = []
        for i in range(0, len(Z), 4096):
            z = Z[i:i+4096]
            d2 = (z ** 2).sum(1, keepdim=True) + trn[None] - 2 * z @ tr.T
            ds.append(torch.topk(d2, 10, dim=1, largest=False).values.clamp_min(0).sqrt())
        ds = torch.cat(ds).cpu().numpy()
        for kk in [1, 5, 10]:
            knn[f'c{int(chan_std)}_k{kk}__{nm}'] = ds[:, kk-1]
np.savez_compressed('out/knn_scores.npz', **knn)
print('ALL DONE', time.time() - t0, torch.cuda.get_device_name())
