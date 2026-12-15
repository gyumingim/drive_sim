"""rl2 (from rl1) PPO update server (CUDA python 3.12; no sim imports). Reads one JSON command per stdin line, answers one JSON line on stdout.
  {"cmd": "init", "ckpt": path, "seed": k}              -> resume from ckpt if it exists (head + optimizer + RNG), else zero-init head
  {"cmd": "update", "batch": npz, "head_out": pt, "ckpt": path, "it": i, "actor_on": 0/1}
       batch: x (N,69) tf u a gz lp r ep (episode id per decision; every episode is complete, its last decision is terminal)
       -> GAE (gamma 0.99, lambda 0.95 per 0.4 s decision), PPO clip 0.2, 4 epochs, minibatch 1024, KL to the r2 reference: u N(0, SIG0) beta 0.03, gate Bern(P0) beta 0.01 (in-zone decisions),
          critic Huber; writes the new head state_dict (cpu) to head_out and the full checkpoint (head, optimizer, RNG, it) to ckpt.
  {"cmd": "quit"}"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import rl_head

DEV = torch.device(os.environ.get('RL_DEV', 'cuda'))   # rl2: RL_DEV=cpu (tiny MLP; keeps the GPU free for the control fine-tunes)
CUDA = DEV.type == 'cuda'
if not CUDA:
    torch.set_num_threads(2)
GAMMA, LAM, CLIP, EPOCHS, MB, BETA, BETA_G = 0.99, 0.95, 0.2, 4, 2048, 0.03, 0.01
head = opt = None


def say(d):
    sys.stdout.write(json.dumps(d) + '\n'); sys.stdout.flush()


def init(c):
    global head, opt
    torch.manual_seed(int(c['seed']))
    if CUDA:
        torch.cuda.manual_seed(int(c['seed']))
    head = rl_head.RLHead().to(DEV)
    opt = torch.optim.Adam([dict(params=list(head.actor.parameters()) + [head.log_std], lr=3e-4), dict(params=head.critic.parameters(), lr=1e-3)])
    it = 0
    if c.get('ckpt') and os.path.exists(c['ckpt']):
        C = torch.load(c['ckpt'], map_location='cpu', weights_only=False)
        head.load_state_dict(C['head']); opt.load_state_dict(C['opt']); torch.set_rng_state(C['rng_cpu']); it = C['it']
        if CUDA and C.get('rng_cuda') is not None:
            torch.cuda.set_rng_state(C['rng_cuda'])
    return dict(ok=1, it=it, head={k: v.detach().cpu() for k, v in head.state_dict().items()})


def update(c):
    t0 = time.time(); B = np.load(c['batch'])
    x = torch.from_numpy(B['x']).float().to(DEV); tf = torch.from_numpy(B['tf']).float().to(DEV); u = torch.from_numpy(B['u']).float().to(DEV)
    lpo = torch.from_numpy(B['lp']).float().to(DEV); r = B['r'].astype(np.float64); ep = B['ep']
    ga = torch.from_numpy(B['a']).float().to(DEV); gz = torch.from_numpy(B['gz']).float().to(DEV)
    with torch.no_grad():
        v = head.value(x, tf).cpu().numpy().astype(np.float64)
    N = len(r); adv = np.zeros(N); last = 0.0
    for i in range(N - 1, -1, -1):
        term = i == N - 1 or ep[i + 1] != ep[i]
        nv = 0.0 if term else v[i + 1]; last = 0.0 if term else last
        delta = r[i] + GAMMA * nv - v[i]; last = delta + GAMMA * LAM * last; adv[i] = last
    ret = adv + v
    A = torch.from_numpy((adv - adv.mean()) / (adv.std() + 1e-8)).float().to(DEV); R = torch.from_numpy(ret).float().to(DEV)
    on = float(c.get('actor_on', 1)); st = dict(pg=[], vf=[], kl_ref=[], kl_gate=[], approx_kl=[], clipfrac=[])
    for _ in range(EPOCHS):
        perm = torch.randperm(N, device=DEV)
        for k in range(0, N, MB):
            ii = perm[k:k + MB]
            mu, lg = head.out(x[ii]); sd = head.std(); lp = rl_head.logp(mu, sd, lg, u[ii], ga[ii], gz[ii]); ratio = (lp - lpo[ii]).exp()
            pg = -torch.min(ratio * A[ii], ratio.clamp(1 - CLIP, 1 + CLIP) * A[ii]).mean()
            kl = rl_head.kl_to_ref(mu, sd).mean()
            klg = (gz[ii] * rl_head.kl_gate(lg)).sum() / gz[ii].sum().clamp(min=1.0)
            vf = F.smooth_l1_loss(head.value(x[ii], tf[ii]), R[ii])
            loss = on * (pg + BETA * kl + BETA_G * klg) + 0.5 * vf
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 0.5); opt.step()
            with torch.no_grad():
                st['pg'].append(float(pg)); st['vf'].append(float(vf)); st['kl_ref'].append(float(kl)); st['kl_gate'].append(float(klg))
                st['approx_kl'].append(float((lpo[ii] - lp).mean())); st['clipfrac'].append(float(((ratio - 1).abs() > CLIP).float().mean()))
    with torch.no_grad():
        mu_all, lg_all = head.out(x); vv = head.value(x, tf)
        pw = torch.sigmoid(lg_all); zm = gz > 0
        pw_zone = float(pw[zm].mean()) if zm.any() else 0.0; det_wait = float((lg_all[zm] > 0).float().mean()) if zm.any() else 0.0
        ev = float(1 - ((R - vv).var() / (R.var() + 1e-8)))
    sd = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    torch.save(sd, c['head_out'] + '.tmp'); os.replace(c['head_out'] + '.tmp', c['head_out'])
    torch.save(dict(head=sd, opt=opt.state_dict(), rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state() if CUDA else None, it=c['it']), c['ckpt'] + '.tmp')
    os.replace(c['ckpt'] + '.tmp', c['ckpt'])
    return dict(ok=1, it=c['it'], n=N, grad_steps=EPOCHS * ((N + MB - 1) // MB), **{k: round(float(np.mean(v)), 5) for k, v in st.items()},
                mu_abs=round(float(mu_all.abs().mean()), 4), mu_mean=round(float(mu_all.mean()), 4), std=round(float(head.std()), 4), p_wait_zone=round(pw_zone, 4), det_wait_zone=round(det_wait, 4), n_zone=int(zm.sum()), expl_var=round(ev, 3),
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
