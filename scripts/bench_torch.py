"""Benchmark job A (torch, GPU): unsupervised Fly Bloom Filter (50k KCs) + supervised MLP classifier.

fly_inputs.npz: per-spectrum z-scored float32 arrays
  tr  (78,180 normal, train)   va (9,772 normal, val - threshold calibration only)
  te  (9,773 normal, test)     ava (500 anomalous -> SUPERVISED TRAIN anomalies)   ate (500 anomalous, test)
All models: per-channel standardisation with TRAIN-NORMAL mean/std.
Fly (fixed a-priori defaults, normals only): m=50,000, s=6 PNs/KC, 5% active, eps=0.3.
MLP (fixed defaults, no early stopping): 256-512-256-1 ReLU, dropout 0.1, Adam 1e-3, batch 512, 30 epochs,
     BCE with pos_weight = n_normal/n_anom. Trained on tr (label 0) + ava (label 1).
Outputs out/scores_torch.npz: {model}_seed{k}__{va,te,ate}.
"""
import numpy as np, torch, torch.nn as nn, time, os
os.makedirs('out', exist_ok=True); dev = 'cuda'; t0 = time.time()
F = np.load('fly_inputs.npz')
S = {k: torch.tensor(F[k], device=dev) for k in ['tr', 'va', 'te', 'ava', 'ate']}
mu, sd = S['tr'].mean(0), S['tr'].std(0) + 1e-8
S = {k: (v - mu) / sd for k, v in S.items()}
EVAL = ['va', 'te', 'ate']; out = {}

# ---------------- Fly Bloom Filter ----------------
M_KC, S_IN, FRAC, EPS = 50_000, 6, 0.05, 0.3
K = round(FRAC * M_KC); d = S['tr'].shape[1]
def topk_idx(Z, M, chunk=2048):
    return [torch.topk(Z[i:i+chunk] @ M, K, dim=1).indices for i in range(0, len(Z), chunk)]
for seed in range(3):
    g = torch.Generator(device=dev).manual_seed(1000 * seed + 7)
    pick = torch.rand(d, M_KC, generator=g, device=dev).argsort(0)[:S_IN]
    M = torch.zeros(d, M_KC, device=dev); M.scatter_(0, pick, 1.0)
    cnt = torch.zeros(M_KC, dtype=torch.float64, device=dev)
    for t in topk_idx(S['tr'], M):                       # one unsupervised pass over normal spectra
        cnt += torch.bincount(t.flatten(), minlength=M_KC).double()
    w = (1 - EPS) ** cnt
    for nm in EVAL:
        out[f'fly_seed{seed}__{nm}'] = torch.cat([w[t].mean(1) for t in topk_idx(S[nm], M)]).float().cpu().numpy()
    print(f'fly seed {seed} done t={time.time()-t0:.0f}s', flush=True)

# ---------------- supervised MLP ----------------
Xtr = torch.cat([S['tr'], S['ava']]); ytr = torch.cat([torch.zeros(len(S['tr'])), torch.ones(len(S['ava']))]).to(dev)
pos_w = torch.tensor(len(S['tr']) / len(S['ava']), device=dev)
for seed in range(3):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.1), nn.Linear(512, 256), nn.ReLU(),
                        nn.Dropout(0.1), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    for ep in range(30):
        net.train(); perm = torch.randperm(len(Xtr), device=dev); tot = 0.0
        for i in range(0, len(Xtr), 512):
            b = perm[i:i+512]; opt.zero_grad()
            loss = lossf(net(Xtr[b]).squeeze(1), ytr[b]); loss.backward(); opt.step(); tot += loss.item() * len(b)
        if ep % 10 == 9: print(f'mlp seed {seed} epoch {ep+1} train loss {tot/len(Xtr):.4f}', flush=True)
    net.eval()
    with torch.no_grad():
        for nm in EVAL:
            out[f'mlp_seed{seed}__{nm}'] = net(S[nm]).squeeze(1).cpu().numpy()   # logit = anomaly score
np.savez_compressed('out/scores_torch.npz', **out)
print('ALL DONE', time.time() - t0, torch.cuda.get_device_name())
