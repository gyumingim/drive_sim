"""rl2: RL action head on top of the FROZEN r2 student (pure torch, no sim imports -> usable by the CUDA python 3.12 trainer).
Two action parts, decided every 0.4 s:
  u    : 1-D Gaussian longitudinal speed offset (m/s) applied to r2's waypoint plan (rl.apply_u), everywhere in normal driving (as rl1).
  gate : Bernoulli 'wait' (1) / 'go' (0), ONLY in the junction approach zone of unsignalized maps (rl.gate_zone: ego front between
         28 m before and 1.5 m past the junction box entry). wait -> hold plan (zero waypoints: the controller brakes / stays stopped).
Zero-init: mu == 0 and the gate logit == GATE_B0 (-3, p_wait 0.047) for every input -> the deterministic policy (mu, wait iff logit > 0)
is exactly r2. Input x = [LayerNorm(h0) of the frozen student (64), v/10, plan_len/10, cum1/5, d_box/20 (clipped -1..2), in_zone] (69).
Critic: x + time fraction (70)."""
import math
import torch
import torch.nn as nn

FEAT = 69
SIG0 = 0.25           # exploration std of u at start (also the reference N(0, SIG0) for the KL term)
LOGSTD_MIN, LOGSTD_MAX = math.log(0.08), math.log(0.5)
UMAX = 3.0
GATE_B0 = -3.0        # initial wait logit (p 0.047); reference Bernoulli for the gate KL
P0 = 1.0 / (1.0 + math.exp(-GATE_B0))


class RLHead(nn.Module):
    def __init__(self, hid=128):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(FEAT, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 2))
        nn.init.zeros_(self.actor[-1].weight); nn.init.zeros_(self.actor[-1].bias)
        with torch.no_grad():
            self.actor[-1].bias[1] = GATE_B0
        self.log_std = nn.Parameter(torch.tensor([math.log(SIG0)]))
        self.critic = nn.Sequential(nn.Linear(FEAT + 1, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))

    def out(self, x):
        o = self.actor(x)
        return o[..., 0], o[..., 1]          # mu, gate logit

    def mu(self, x):
        return self.out(x)[0]

    def std(self):
        return self.log_std.clamp(LOGSTD_MIN, LOGSTD_MAX).exp()

    def value(self, x, tf):
        return self.critic(torch.cat([x, tf.unsqueeze(-1)], -1)).squeeze(-1)


def logp_u(mu, std, u):
    return -0.5 * ((u - mu) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)


def logp_gate(logit, a):
    """log Bernoulli(a | sigmoid(logit)), a in {0 go, 1 wait}."""
    return -torch.nn.functional.binary_cross_entropy_with_logits(logit, a, reduction='none')


def logp(mu, std, logit, u, a, gz):
    """joint log-prob: gate term only in the zone (gz = 1); the u term only when the car goes (a = 0)."""
    return gz * logp_gate(logit, a) + (1 - a) * logp_u(mu, std, u)


def kl_to_ref(mu, std):
    """KL( N(mu, std) || N(0, SIG0) ) : the frozen r2 reference (offset 0)."""
    return torch.log(SIG0 / std) + (std ** 2 + mu ** 2) / (2 * SIG0 ** 2) - 0.5


def kl_gate(logit):
    p = torch.sigmoid(logit).clamp(1e-6, 1 - 1e-6)
    return p * torch.log(p / P0) + (1 - p) * torch.log((1 - p) / (1 - P0))
