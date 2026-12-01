"""APL (winner-take-all active fraction) sweep for the three fly variants. 3 seeds.
Usage: python apl_sweep.py {latent|spectrum}
frac in {1,2,3,5,7,10}%; m=50,000 KCs; 6 PN inputs/KC; K=round(frac*m); wiring seed 1000*seed+7 (CUDA generator, as in all earlier scripts).
Input 'spectrum': per-spectrum z-score + per-channel train standardisation (256-d).
Input 'latent'  : frozen AE seed k (ae_models/ae_seed{k}.pt) 32-d latent, per-channel train standardisation.
  fly     : unsupervised counting pass over train normals, eps=0.3, novelty = mean MBON weight over active KCs
  flyread : fixed binary PN->KC, binary top-K code, learned KC->MBON readout
  flyfull : PN->KC strengths learned on fixed mask (init 1), graded winners, end-to-end
Supervised: tr (78,180 normal) + ava (500 anom), BCE pos_weight, Adam 1e-3, batch 512, 30 epochs, code scaled 1/sqrt(K), readout init 0.
Outputs out/scores_apl_{input}.npz: {model}_f{pct}_seed{k}__{va,te,ate}, loss_{model}_f{pct}_seed{k}; checkpoint after every config.
"""
import numpy as np, torch, torch.nn as nn, time, os, sys
INP = sys.argv[1]; os.makedirs('out', exist_ok=True); dev = 'cuda'; t0 = time.time()
F = np.load('fly_inputs.npz')
S = {k: torch.tensor(F[k], device=dev) for k in ['tr', 'va', 'te', 'ava', 'ate']}
mu, sd = S['tr'].mean(0), S['tr'].std(0) + 1e-8
S = {k: (v - mu) / sd for k, v in S.items()}
M_KC, S_IN, EPS = 50_000, 6, 0.3; PCTS = [1, 2, 3, 5, 7, 10]; EV = ['va', 'te', 'ate']
OUTF = f'out/scores_apl_{INP}.npz'

class AE(nn.Module):
    def __init__(s, d=256, h=(512, 256, 128), z=32):
        super().__init__(); enc, dec, a = [], [], d
        for w in h: enc += [nn.Linear(a, w), nn.GELU()]; a = w
        enc += [nn.Linear(a, z)]; a = z
        for w in reversed(h): dec += [nn.Linear(a, w), nn.GELU()]; a = w
        dec += [nn.Linear(a, d)]
        s.enc, s.dec = nn.Sequential(*enc), nn.Sequential(*dec)

def wiring(d, seed):
    g = torch.Generator(device=dev).manual_seed(1000 * seed + 7)
    pick = torch.rand(d, M_KC, generator=g, device=dev).argsort(0)[:S_IN]
    M = torch.zeros(d, M_KC, device=dev); M.scatter_(0, pick, 1.0); return M

def fly_unsup(Z, K, seed):
    M = wiring(Z['tr'].shape[1], seed)
    tk = lambda X: [torch.topk(X[i:i+2048] @ M, K, dim=1).indices for i in range(0, len(X), 2048)]
    cnt = torch.zeros(M_KC, dtype=torch.float64, device=dev)
    for t in tk(Z['tr']): cnt += torch.bincount(t.flatten(), minlength=M_KC).double()
    w = (1 - EPS) ** cnt
    return {nm: torch.cat([w[t].mean(1) for t in tk(Z[nm])]).float().cpu().numpy() for nm in EV}

class Fly(nn.Module):
    def __init__(self, d, K, seed, learn):
        super().__init__(); self.register_buffer('mask', wiring(d, seed)); self.K = K
        self.P = nn.Parameter(torch.ones(d, M_KC, device=dev), requires_grad=learn); self.learn = learn
        self.readout = nn.Linear(M_KC, 1).to(dev); nn.init.zeros_(self.readout.weight)
    def forward(self, x):
        a = x @ (self.mask * self.P); idx = torch.topk(a, self.K, dim=1).indices
        win = torch.zeros_like(a).scatter_(1, idx, 1.0); h = win * a if self.learn else win
        return self.readout(h * self.K ** -0.5).squeeze(1)

def fly_sup(Z, K, seed, learn):
    Xtr = torch.cat([Z['tr'], Z['ava']]); ytr = torch.cat([torch.zeros(len(Z['tr'])), torch.ones(len(Z['ava']))]).to(dev)
    pos_w = torch.tensor(len(Z['tr']) / len(Z['ava']), device=dev)
    torch.manual_seed(seed); net = Fly(Xtr.shape[1], K, seed, learn)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-3); lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    for ep in range(30):
        net.train(); perm = torch.randperm(len(Xtr), device=dev); tot = 0.0
        for i in range(0, len(Xtr), 512):
            b = perm[i:i+512]; opt.zero_grad(); loss = lossf(net(Xtr[b]), ytr[b]); loss.backward(); opt.step(); tot += loss.item() * len(b)
    net.eval()
    with torch.no_grad():
        return {nm: torch.cat([net(Z[nm][i:i+2048]) for i in range(0, len(Z[nm]), 2048)]).cpu().numpy() for nm in EV}, tot / len(Xtr)

out = {}
def put(key, sc):
    for nm, v in sc.items(): out[f'{key}__{nm}'] = v
    np.savez_compressed(OUTF, **out)

INPUTS = {}
for seed in range(3):
    if INP == 'spectrum': INPUTS[seed] = S; continue
    ae = AE().to(dev); ae.load_state_dict(torch.load(f'ae_models/ae_seed{seed}.pt', map_location=dev)); ae.eval()
    with torch.no_grad(): Z = {k: torch.cat([ae.enc(v[i:i+8192]) for i in range(0, len(v), 8192)]) for k, v in S.items()}
    zmu, zsd = Z['tr'].mean(0), Z['tr'].std(0) + 1e-8; INPUTS[seed] = {k: (v - zmu) / zsd for k, v in Z.items()}
for p in PCTS:
    K = round(p / 100 * M_KC)
    for seed in range(3): put(f'fly_f{p}_seed{seed}', fly_unsup(INPUTS[seed], K, seed))
print(f'[{INP}] unsup all fracs done t={time.time()-t0:.0f}s', flush=True)
for p in PCTS:
    K = round(p / 100 * M_KC)
    for v, learn in [('flyread', False), ('flyfull', True)]:
        for seed in range(3):
            sc, L = fly_sup(INPUTS[seed], K, seed, learn); out[f'loss_{v}_f{p}_seed{seed}'] = np.array(L); put(f'{v}_f{p}_seed{seed}', sc)
        print(f'[{INP}] {v} frac={p}% done final loss {L:.4f} t={time.time()-t0:.0f}s', flush=True)
print('ALL DONE', time.time() - t0, torch.cuda.get_device_name())
