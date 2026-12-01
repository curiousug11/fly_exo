"""Supervised fly variants on frozen AE latents (torch, GPU). 3 seeds.
AE for seed k = ae_models/ae_seed{k}.pt from ae_fly.py (256-512-256-128-32 GELU, trained on normals only), frozen.
Latents per-channel standardised with train-normal latent stats. Fly: 50,000 KCs, 6 PN inputs/KC (d=32),
top 5% (K=2,500), wiring seed 1000*seed+7. Train = tr (78,180 normal) + ava (500 anomalous), BCE pos_weight,
Adam 1e-3, batch 512, 30 epochs, KC code scaled 1/sqrt(K), readout init 0.
  flyread : fixed random binary PN->KC, binary top-K code, learned KC->MBON readout.
  flyfull : PN->KC strengths learned on the fixed mask (init 1), graded winners, end-to-end.
Outputs out/scores_aeflytrained.npz: {variant}_seed{k}__{va,te,ate}, loss_{variant}_seed{k}.
"""
import numpy as np, torch, torch.nn as nn, time, os
os.makedirs('out', exist_ok=True); dev = 'cuda'; t0 = time.time()
F = np.load('fly_inputs.npz')
S = {k: torch.tensor(F[k], device=dev) for k in ['tr', 'va', 'te', 'ava', 'ate']}
mu, sd = S['tr'].mean(0), S['tr'].std(0) + 1e-8
S = {k: (v - mu) / sd for k, v in S.items()}
M_KC, S_IN, K = 50_000, 6, 2_500; SC = K ** -0.5

class AE(nn.Module):
    def __init__(s, d=256, h=(512, 256, 128), z=32):
        super().__init__(); enc, dec, a = [], [], d
        for w in h: enc += [nn.Linear(a, w), nn.GELU()]; a = w
        enc += [nn.Linear(a, z)]; a = z
        for w in reversed(h): dec += [nn.Linear(a, w), nn.GELU()]; a = w
        dec += [nn.Linear(a, d)]
        s.enc, s.dec = nn.Sequential(*enc), nn.Sequential(*dec)

class Fly(nn.Module):
    def __init__(self, seed, learn_proj, d):
        super().__init__()
        g = torch.Generator(device=dev).manual_seed(1000 * seed + 7)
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
        h = win * a if self.learn_proj else win
        return self.readout(h * SC).squeeze(1)

out = {}
for seed in range(3):
    ae = AE().to(dev); ae.load_state_dict(torch.load(f'ae_models/ae_seed{seed}.pt', map_location=dev)); ae.eval()
    with torch.no_grad():
        Z = {k: torch.cat([ae.enc(v[i:i+8192]) for i in range(0, len(v), 8192)]) for k, v in S.items()}
    zmu, zsd = Z['tr'].mean(0), Z['tr'].std(0) + 1e-8
    Z = {k: (v - zmu) / zsd for k, v in Z.items()}
    Xtr = torch.cat([Z['tr'], Z['ava']]); ytr = torch.cat([torch.zeros(len(Z['tr'])), torch.ones(len(Z['ava']))]).to(dev)
    pos_w = torch.tensor(len(Z['tr']) / len(Z['ava']), device=dev)
    for variant, learn in [('flyread', False), ('flyfull', True)]:
        torch.manual_seed(seed); net = Fly(seed, learn, Xtr.shape[1])
        opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-3)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w); hist = []
        for ep in range(30):
            net.train(); perm = torch.randperm(len(Xtr), device=dev); tot = 0.0
            for i in range(0, len(Xtr), 512):
                b = perm[i:i+512]; opt.zero_grad()
                loss = lossf(net(Xtr[b]), ytr[b]); loss.backward(); opt.step(); tot += loss.item() * len(b)
            hist.append(tot / len(Xtr))
            if ep % 10 == 9: print(f'{variant} seed {seed} epoch {ep+1} loss {tot/len(Xtr):.4f} t={time.time()-t0:.0f}s', flush=True)
        out[f'loss_{variant}_seed{seed}'] = np.array(hist)
        net.eval()
        with torch.no_grad():
            for nm in ['va', 'te', 'ate']:
                out[f'{variant}_seed{seed}__{nm}'] = torch.cat([net(Z[nm][i:i+2048]) for i in range(0, len(Z[nm]), 2048)]).cpu().numpy()
        np.savez_compressed('out/scores_aeflytrained.npz', **out)
print('ALL DONE', time.time() - t0, torch.cuda.get_device_name())
