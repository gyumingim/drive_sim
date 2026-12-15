"""cyc13 'seconds stopped' feature (ego-observable only).
Per observed car token: time (s) since that car was first SEEN stopped (|v| < THR) and has stayed stopped at the same place
in every observation since (position match < MATCH m between consecutive observations). A car first seen already stopped
starts at 0 (the ego cannot know how long it stood before). Ego: time since the ego's own |v| fell below THR.
Fed to the network as min(age, CLIP) / CLIP. The same update rule is used
  - offline on stored training samples (consecutive samples of one episode, every 2 sim steps -> dt 0.2 s), and
  - online while driving (every sim step, dt 0.1 s) -> identical definition, only the sampling of the stream differs.
Inputs are the perceived object list the student already sees (sim.observe(perceived=True): world-frame x, y, yaw, v)."""
import numpy as np

THR = 0.25      # stopped = |v| < 0.25 m/s (same threshold as the sim's stop-sign rule)
MATCH = 0.3     # m; a stopped car moves < 0.05 m between samples
CLIP = 10.0     # s
DT_SAMPLE = 0.2  # gen_s / gen_g / gen_data store every 2 steps of sim.DT 0.1


def step(prev, cars, cm, ego_v, dt):
    """prev: None or dict(cars (K,4), cm (K,), age (K,), ego_v, ego_age). Returns the new state dict."""
    cars = np.asarray(cars, np.float32); cm = np.asarray(cm, np.float32)
    st = (cm > 0) & (np.abs(cars[:, 3]) < THR)
    age = np.zeros(len(cars), np.float32); ego_age = 0.0
    if prev is not None:
        pst = (prev['cm'] > 0) & (np.abs(prev['cars'][:, 3]) < THR)
        if st.any() and pst.any():
            D = np.hypot(cars[:, None, 0] - prev['cars'][None, :, 0], cars[:, None, 1] - prev['cars'][None, :, 1])
            D[~st, :] = np.inf; D[:, ~pst] = np.inf
            j = D.argmin(1); ok = D[np.arange(len(cars)), j] < MATCH
            age[ok] = prev['age'][j[ok]] + dt
        if abs(ego_v) < THR and abs(prev['ego_v']) < THR:
            ego_age = prev['ego_age'] + dt
    return dict(cars=cars, cm=cm, age=age, ego_v=float(ego_v), ego_age=float(ego_age))


def feats(state):
    return np.minimum(state['age'], CLIP) / CLIP, min(state['ego_age'], CLIP) / CLIP


def online(w, cars, cm, ego_v):
    """Update the per-world state once per sim time (cached if called twice at the same t). Returns (car feat (K,), ego feat)."""
    t = float(getattr(w, 't', getattr(w, 'step_i', 0) * 0.1))
    s = getattr(w, '_sa13', None)
    if s is not None and abs(s['t'] - t) < 1e-9 and len(s['cars']) == len(cars):
        return feats(s)
    prev = s if (s is not None and 0 < t - s['t'] < 1.0 and len(s['cars']) == len(cars)) else None
    ns = step(prev, cars, cm, ego_v, (t - s['t']) if prev is not None else 0.0); ns['t'] = t
    w._sa13 = ns
    return feats(ns)


def offline(cars, cm, ego, episode, dt=DT_SAMPLE):
    """Vectorised over episodes: samples of one episode are contiguous and in time order (gen_* layout).
    Returns car feat (N,K) float16 and ego feat (N,) float16 (already clipped / normalised)."""
    N, K = cm.shape
    newep = np.r_[True, episode[1:] != episode[:-1]]
    start = np.maximum.accumulate(np.where(newep, np.arange(N), 0))
    pos = np.arange(N) - start
    age = np.zeros((N, K), np.float32); eage = np.zeros(N, np.float32)
    v = np.abs(cars[..., 3]); st = (cm > 0) & (v < THR); est = np.abs(ego[:, 3]) < THR
    order = np.argsort(pos, kind='stable'); ps = pos[order]
    bnd = np.r_[0, np.where(np.diff(ps) != 0)[0] + 1, N]
    for b0, b1 in zip(bnd[:-1], bnd[1:]):
        if ps[b0] == 0:
            continue
        rows = order[b0:b1]; pr = rows - 1
        e_ok = est[rows] & est[pr]; eage[rows[e_ok]] = eage[pr[e_ok]] + dt
        m = st[rows].any(1) & st[pr].any(1)
        if not m.any():
            continue
        r, p = rows[m], pr[m]
        D = np.hypot(cars[r, :, None, 0] - cars[p, None, :, 0], cars[r, :, None, 1] - cars[p, None, :, 1])
        D[~st[r][:, :, None].repeat(K, 2)] = np.inf
        D[~st[p][:, None, :].repeat(K, 1)] = np.inf
        j = D.argmin(2); ok = np.take_along_axis(D, j[..., None], 2)[..., 0] < MATCH
        a = np.take_along_axis(age[p], j, 1) + dt
        age[r] = np.where(ok, a, 0.0)
    return (np.minimum(age, CLIP) / CLIP).astype(np.float16), (np.minimum(eage, CLIP) / CLIP).astype(np.float16)
