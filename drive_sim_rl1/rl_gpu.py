"""rl1 PPO update server (CUDA python 3.12; no sim imports). Reads one JSON command per stdin line, answers one JSON line on stdout.
  {"cmd": "init", "ckpt": path, "seed": k}              -> resume from ckpt if it exists (head + optimizer + RNG), else zero-init head
  {"cmd": "update", "batch": npz, "head_out": pt, "ckpt": path, "it": i, "actor_on": 0/1}
       batch: x (N,67) tf u lp r ep (episode id per decision; every episode is complete, its last decision is terminal)
       -> GAE (gamma 0.99, lambda 0.95 per 0.4 s decision), PPO clip 0.2, 4 epochs, minibatch 1024, KL to the r2 reference N(0, SIG0) (beta 0.03),
          critic Huber; writes the new head state_dict (cpu) to head_out and the full checkpoint (head, optimizer, RNG, it) to ckpt.
  {"cmd": "quit"}"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import rl_head

DEV = torch.device('cuda')
GAMMA, LAM, CLIP, EPOCHS, MB, BETA = 0.99, 0.95, 0.2, 4, 1024, 0.03
head = opt = None


def say(d):
    sys.stdout.write(json.dumps(d) + '\n'); sys.stdout.flush()


def init(c):
    global head, opt
    torch.manual_seed(int(c['seed'])); torch.cuda.manual_seed(int(c['seed']))
    head = rl_head.RLHead().to(DEV)
    opt = torch.optim.Adam([dict(params=list(head.actor.parameters()) + [head.log_std], lr=3e-4), dict(params=head.critic.parameters(), lr=1e-3)])
    it = 0
    if c.get('ckpt') and os.path.exists(c['ckpt']):
        C = torch.load(c['ckpt'], map_location='cpu', weights_only=False)
        head.load_state_dict(C['head']); opt.load_state_dict(C['opt']); torch.set_rng_state(C['rng_cpu']); torch.cuda.set_rng_state(C['rng_cuda']); it = C['it']
    return dict(ok=1, it=it, head={k: v.detach().cpu() for k, v in head.state_dict().items()})


def update(c):
    t0 = time.time(); B = np.load(c['batch'])
    x = torch.from_numpy(B['x']).float().to(DEV); tf = torch.from_numpy(B['tf']).float().to(DEV); u = torch.from_numpy(B['u']).float().to(DEV)
    lpo = torch.from_numpy(B['lp']).float().to(DEV); r = B['r'].astype(np.float64); ep = B['ep']
    with torch.no_grad():
        v = head.value(x, tf).cpu().numpy().astype(np.float64)
    N = len(r); adv = np.zeros(N); last = 0.0
    for i in range(N - 1, -1, -1):
        term = i == N - 1 or ep[i + 1] != ep[i]
        nv = 0.0 if term else v[i + 1]; last = 0.0 if term else last
        delta = r[i] + GAMMA * nv - v[i]; last = delta + GAMMA * LAM * last; adv[i] = last
    ret = adv + v
    A = torch.from_numpy((adv - adv.mean()) / (adv.std() + 1e-8)).float().to(DEV); R = torch.from_numpy(ret).float().to(DEV)
    on = float(c.get('actor_on', 1)); st = dict(pg=[], vf=[], kl_ref=[], approx_kl=[], clipfrac=[])
    for _ in range(EPOCHS):
        perm = torch.randperm(N, device=DEV)
        for k in range(0, N, MB):
            ii = perm[k:k + MB]
            mu = head.mu(x[ii]); sd = head.std(); lp = rl_head.logp(mu, sd, u[ii]); ratio = (lp - lpo[ii]).exp()
            pg = -torch.min(ratio * A[ii], ratio.clamp(1 - CLIP, 1 + CLIP) * A[ii]).mean()
            kl = rl_head.kl_to_ref(mu, sd).mean()
            vf = F.smooth_l1_loss(head.value(x[ii], tf[ii]), R[ii])
            loss = on * (pg + BETA * kl) + 0.5 * vf
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 0.5); opt.step()
            with torch.no_grad():
                st['pg'].append(float(pg)); st['vf'].append(float(vf)); st['kl_ref'].append(float(kl))
                st['approx_kl'].append(float((lpo[ii] - lp).mean())); st['clipfrac'].append(float(((ratio - 1).abs() > CLIP).float().mean()))
    with torch.no_grad():
        mu_all = head.mu(x); vv = head.value(x, tf)
        ev = float(1 - ((R - vv).var() / (R.var() + 1e-8)))
    sd = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    torch.save(sd, c['head_out'] + '.tmp'); os.replace(c['head_out'] + '.tmp', c['head_out'])
    torch.save(dict(head=sd, opt=opt.state_dict(), rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(), it=c['it']), c['ckpt'] + '.tmp')
    os.replace(c['ckpt'] + '.tmp', c['ckpt'])
    return dict(ok=1, it=c['it'], n=N, grad_steps=EPOCHS * ((N + MB - 1) // MB), **{k: round(float(np.mean(v)), 5) for k, v in st.items()},
                mu_abs=round(float(mu_all.abs().mean()), 4), mu_mean=round(float(mu_all.mean()), 4), std=round(float(head.std()), 4), expl_var=round(ev, 3),
                adv_raw_std=round(float(adv.std()), 4), sec=round(time.time() - t0, 2))


if __name__ == '__main__':
    for line in sys.stdin:
        c = json.loads(line)
        try:
            if c['cmd'] == 'quit':
                say(dict(ok=1)); break
            if c['cmd'] == 'init':
                out = init(c); torch.save(out.pop('head'), c['head_out']); say(out)
            elif c['cmd'] == 'update':
                say(update(c))
        except Exception as e:
            import traceback
            say(dict(ok=0, error=repr(e), trace=traceback.format_exc()[-1500:]))
