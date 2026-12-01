"""Supervised fly-circuit variants (torch, GPU). Same data/protocol as bench_torch.py's MLP.

Train = tr (78,180 normal, y=0) + ava (500 anomalous, y=1); val normals only for thresholds; fixed 30 epochs.
Per-channel standardisation with train-normal stats. 50,000 KCs, 6 PN inputs/KC, top 5% active (K=2,500).
  flyread : PN->KC fixed random binary; KC code binary (top-K = 1); LEARNED linear KC->MBON readout
            (dopamine-style plasticity at KC->MBON synapses only).
  flyfull : PN->KC weights LEARNED on the fixed 6-input sparsity mask (init 1); WTA keeps top-K graded
            activations; learned linear KC->MBON readout; trained end-to-end (not biological).
Loss: BCEWithLogits, pos_weight = 78,180/500; Adam lr 1e-3; batch 512. KC code scaled by 1/sqrt(K).
Outputs out/scores_flytrained.npz: {variant}_seed{k}__{va,te,ate} (logit = anomaly score).
"""
import numpy as np, torch, torch.nn as nn, time, os
os.makedirs('out', exist_ok=True); dev = 'cuda'; t0 = time.time()
F = np.load('fly_inputs.npz')
S = {k: torch.tensor(F[k], device=dev) for k in ['tr', 'va', 'te', 'ava', 'ate']}
mu, sd = S['tr'].mean(0), S['tr'].std(0) + 1e-8
S = {k: (v - mu) / sd for k, v in S.items()}
M_KC, S_IN, K = 50_000, 6, 2_500; d = 256; SC = K ** -0.5
Xtr = torch.cat([S['tr'], S['ava']]); ytr = torch.cat([torch.zeros(len(S['tr'])), torch.ones(len(S['ava']))]).to(dev)
pos_w = torch.tensor(len(S['tr']) / len(S['ava']), device=dev)

class Fly(nn.Module):
    def __init__(self, seed, learn_proj):
        super().__init__()
        g = torch.Generator(device=dev).manual_seed(1000 * seed + 7)          # same wiring seeds as unsupervised fly
        pick = torch.rand(d, M_KC, generator=g, device=dev).argsort(0)[:S_IN]
        mask = torch.zeros(d, M_KC, device=dev); mask.scatter_(0, pick, 1.0)
        self.register_buffer('mask', mask)
        self.P = nn.Parameter(torch.ones(d, M_KC, device=dev), requires_grad=learn_proj)
        self.learn_proj = learn_proj
        self.readout = nn.Linear(M_KC, 1).to(dev); nn.init.zeros_(self.readout.weight)
    def forward(self, x):
        a = x @ (self.mask * self.P)
        idx = torch.topk(a, K, dim=1).indices
        win = torch.zeros_like(a).scatter_(1, idx, 1.0)
        h = win * a if self.learn_proj else win            # graded winners (trainable) vs binary tag (fixed)
        return self.readout(h * SC).squeeze(1)

out = {}
for variant, learn in [('flyread', False), ('flyfull', True)]:
    for seed in range(3):
        torch.manual_seed(seed); net = Fly(seed, learn)
        opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-3)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        for ep in range(30):
            net.train(); perm = torch.randperm(len(Xtr), device=dev); tot = 0.0
            for i in range(0, len(Xtr), 512):
                b = perm[i:i+512]; opt.zero_grad()
                loss = lossf(net(Xtr[b]), ytr[b]); loss.backward(); opt.step(); tot += loss.item() * len(b)
            if ep % 10 == 9: print(f'{variant} seed {seed} epoch {ep+1} loss {tot/len(Xtr):.4f} t={time.time()-t0:.0f}s', flush=True)
        net.eval()
        with torch.no_grad():
            for nm in ['va', 'te', 'ate']:
                out[f'{variant}_seed{seed}__{nm}'] = torch.cat([net(S[nm][i:i+2048]) for i in range(0, len(S[nm]), 2048)]).cpu().numpy()
        np.savez_compressed('out/scores_flytrained.npz', **out)   # checkpoint after every run
print('ALL DONE', time.time() - t0, torch.cuda.get_device_name())
