"""KC-count sweep, general: python kc_sweep2.py INPUT MODELS SIZES TAG
INPUT in {spectrum, latent}; MODELS comma list of {fly,flyread,flyfull}; SIZES comma list of KC counts.
Identical logic to kc_sweep_latent.py: 6 PN inputs/KC, top 5% active, eps=0.3, wiring seed 1000*seed+7 (CUDA generator);
supervised = tr + ava, BCE pos_weight, Adam 1e-3, batch 512, 30 epochs, code scaled 1/sqrt(K), readout init 0.
Latent = frozen AE seed k, per-channel train standardisation. Eval/top-k chunk 1024 rows (memory at 250k KCs).
Output out/scores_kc_{TAG}.npz: {model}_{input}_m{m}_seed{k}__{va,te,ate}, loss_{model}_{input}_m{m}_seed{k}.
"""
import numpy as np, torch, torch.nn as nn, time, os, sys
INP, MODELS, SIZES, TAG = sys.argv[1], sys.argv[2].split(','), [int(x) for x in sys.argv[3].split(',')], sys.argv[4]
os.makedirs('out', exist_ok=True); dev = 'cuda'; t0 = time.time(); OUTF = f'out/scores_kc_{TAG}.npz'
F = np.load('fly_inputs.npz')
S = {k: torch.tensor(F[k], device=dev) for k in ['tr', 'va', 'te', 'ava', 'ate']}
mu, sd = S['tr'].mean(0), S['tr'].std(0) + 1e-8
S = {k: (v - mu) / sd for k, v in S.items()}
S_IN, FRAC, EPS, CH = 6, 0.05, 0.3, 1024; EV = ['va', 'te', 'ate']

class AE(nn.Module):
    def __init__(s, d=256, h=(512, 256, 128), z=32):
        super().__init__(); enc, dec, a = [], [], d
        for w in h: enc += [nn.Linear(a, w), nn.GELU()]; a = w
        enc += [nn.Linear(a, z)]; a = z
        for w in reversed(h): dec += [nn.Linear(a, w), nn.GELU()]; a = w
        dec += [nn.Linear(a, d)]
        s.enc, s.dec = nn.Sequential(*enc), nn.Sequential(*dec)

def wiring(d, m, seed):
    g = torch.Generator(device=dev).manual_seed(1000 * seed + 7)
    pick = torch.rand(d, m, generator=g, device=dev).argsort(0)[:S_IN]
    M = torch.zeros(d, m, device=dev); M.scatter_(0, pick, 1.0); return M

def fly_unsup(Z, m, seed):
    M = wiring(Z['tr'].shape[1], m, seed); K = round(FRAC * m)
    tk = lambda X: [torch.topk(X[i:i+CH] @ M, K, dim=1).indices for i in range(0, len(X), CH)]
    cnt = torch.zeros(m, dtype=torch.float64, device=dev)
    for t in tk(Z['tr']): cnt += torch.bincount(t.flatten(), minlength=m).double()
    w = (1 - EPS) ** cnt
    return {nm: torch.cat([w[t].mean(1) for t in tk(Z[nm])]).float().cpu().numpy() for nm in EV}

class Fly(nn.Module):
    def __init__(self, d, m, seed, learn):
        super().__init__(); self.register_buffer('mask', wiring(d, m, seed)); self.K = round(FRAC * m)
        self.P = nn.Parameter(torch.ones(d, m, device=dev), requires_grad=learn); self.learn = learn
        self.readout = nn.Linear(m, 1).to(dev); nn.init.zeros_(self.readout.weight)
    def forward(self, x):
        a = x @ (self.mask * self.P); idx = torch.topk(a, self.K, dim=1).indices
        win = torch.zeros_like(a).scatter_(1, idx, 1.0); h = win * a if self.learn else win
        return self.readout(h * self.K ** -0.5).squeeze(1)

def fly_sup(Z, m, seed, learn):
    Xtr = torch.cat([Z['tr'], Z['ava']]); ytr = torch.cat([torch.zeros(len(Z['tr'])), torch.ones(len(Z['ava']))]).to(dev)
    pos_w = torch.tensor(len(Z['tr']) / len(Z['ava']), device=dev)
    torch.manual_seed(seed); net = Fly(Xtr.shape[1], m, seed, learn)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-3); lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    for ep in range(30):
        net.train(); perm = torch.randperm(len(Xtr), device=dev); tot = 0.0
        for i in range(0, len(Xtr), 512):
            b = perm[i:i+512]; opt.zero_grad(); loss = lossf(net(Xtr[b]), ytr[b]); loss.backward(); opt.step(); tot += loss.item() * len(b)
    net.eval()
    with torch.no_grad():
        return {nm: torch.cat([net(Z[nm][i:i+CH]) for i in range(0, len(Z[nm]), CH)]).cpu().numpy() for nm in EV}, tot / len(Xtr)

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
for m in SIZES:
    for v in MODELS:
        for seed in range(3):
            key = f'{v}_{INP}_m{m}_seed{seed}'
            if v == 'fly': put(key, fly_unsup(INPUTS[seed], m, seed))
            else:
                sc, L = fly_sup(INPUTS[seed], m, seed, v == 'flyfull'); out[f'loss_{key}'] = np.array(L); put(key, sc)
        print(f'[{TAG}] {INP} {v} m={m} done t={time.time()-t0:.0f}s', flush=True)
print(f'[{TAG}] DONE', time.time() - t0, torch.cuda.get_device_name(), flush=True)
