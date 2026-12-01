"""AE latent -> Fly Bloom Filter (unsupervised, normals only). 3 seeds.
Inputs fly_inputs.npz (per-spectrum z-scored): tr, va, te (normals), ava, ate (anomalies).
All inputs per-channel standardised with TRAIN-normal mean/std (project convention).
AE: 256-512-256-128-32-128-256-512-256, GELU, linear latent/output, MSE, AdamW 1e-3 wd 1e-4,
    batch 256, 100 epochs, cosine annealing per step (eta_min 1e-6). Trained on tr only; no early stopping.
Fly (benchmark defaults): m=50,000 KCs, 6 PNs/KC, top 5% active, eps=0.3, wiring seed 1000*seed+7.
Latent standardised per channel with train-latent stats before the fly.
Outputs out/scores_aefly.npz: {fly_latent, ae_recon, fly_raw}_seed{k}__{va,te,ate}; latents; loss curves; AE weights.
"""
import numpy as np, torch, torch.nn as nn, time, os, math
os.makedirs('out', exist_ok=True); dev = 'cuda'; t0 = time.time()
F = np.load('fly_inputs.npz')
S = {k: torch.tensor(F[k], device=dev) for k in ['tr', 'va', 'te', 'ava', 'ate']}
mu, sd = S['tr'].mean(0), S['tr'].std(0) + 1e-8
S = {k: (v - mu) / sd for k, v in S.items()}
EVAL = ['va', 'te', 'ate', 'ava']; out = {}
LAT, EPOCHS, BS, LR, WD = 32, 100, 256, 1e-3, 1e-4
M_KC, S_IN, FRAC, EPS = 50_000, 6, 0.05, 0.3; K = round(FRAC * M_KC)

class AE(nn.Module):
    def __init__(s, d=256, h=(512, 256, 128), z=LAT):
        super().__init__(); enc, dec, a = [], [], d
        for w in h: enc += [nn.Linear(a, w), nn.GELU()]; a = w
        enc += [nn.Linear(a, z)]; a = z
        for w in reversed(h): dec += [nn.Linear(a, w), nn.GELU()]; a = w
        dec += [nn.Linear(a, d)]
        s.enc, s.dec = nn.Sequential(*enc), nn.Sequential(*dec)
    def forward(s, x): return s.dec(s.enc(x))

def fly(Ztr, Zev, seed):
    d = Ztr.shape[1]; g = torch.Generator(device=dev).manual_seed(1000 * seed + 7)
    pick = torch.rand(d, M_KC, generator=g, device=dev).argsort(0)[:S_IN]
    M = torch.zeros(d, M_KC, device=dev); M.scatter_(0, pick, 1.0)
    tk = lambda Z: [torch.topk(Z[i:i+2048] @ M, K, dim=1).indices for i in range(0, len(Z), 2048)]
    cnt = torch.zeros(M_KC, dtype=torch.float64, device=dev)
    for t in tk(Ztr): cnt += torch.bincount(t.flatten(), minlength=M_KC).double()
    w = (1 - EPS) ** cnt
    return {nm: torch.cat([w[t].mean(1) for t in tk(Z)]).float().cpu().numpy() for nm, Z in Zev.items()}

for seed in range(3):
    torch.manual_seed(seed); net = AE().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    n = len(S['tr']); spe = math.ceil(n / BS)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * spe, eta_min=1e-6)
    hist = []
    for ep in range(EPOCHS):
        net.train(); perm = torch.randperm(n, device=dev); tot = 0.0
        for i in range(0, n, BS):
            b = S['tr'][perm[i:i+BS]]; opt.zero_grad()
            loss = ((net(b) - b) ** 2).mean(); loss.backward(); opt.step(); sch.step(); tot += loss.item() * len(b)
        net.eval()
        with torch.no_grad(): vl = ((net(S['va']) - S['va']) ** 2).mean().item()
        hist.append((tot / n, vl))
        if ep % 10 == 9 or ep == 0:
            print(f'seed {seed} ep {ep+1} train {tot/n:.3e} val {vl:.3e} lr {sch.get_last_lr()[0]:.2e} t={time.time()-t0:.0f}s', flush=True)
    out[f'loss_seed{seed}'] = np.array(hist)
    torch.save(net.state_dict(), f'out/ae_seed{seed}.pt')
    with torch.no_grad():
        Z = {k: net.enc(v) for k, v in S.items()}
        for nm in EVAL:
            out[f'ae_recon_seed{seed}__{nm}'] = ((net(S[nm]) - S[nm]) ** 2).mean(1).cpu().numpy()
            out[f'latent_seed{seed}__{nm}'] = Z[nm].cpu().numpy()
        zmu, zsd = Z['tr'].mean(0), Z['tr'].std(0) + 1e-8
        Zs = {k: (v - zmu) / zsd for k, v in Z.items()}
        for nm, s in fly(Zs['tr'], {k: Zs[k] for k in EVAL}, seed).items(): out[f'fly_latent_seed{seed}__{nm}'] = s
        for nm, s in fly(S['tr'], {k: S[k] for k in EVAL}, seed).items(): out[f'fly_raw_seed{seed}__{nm}'] = s
    print(f'seed {seed} done t={time.time()-t0:.0f}s', flush=True)
np.savez_compressed('out/scores_aefly.npz', **out)
print('ALL DONE', time.time() - t0, torch.cuda.get_device_name())
