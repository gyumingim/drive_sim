"""rl1: RL action head on top of the FROZEN r2 student (pure torch, no sim imports -> usable by the CUDA python 3.12 trainer).
Action = 1-D longitudinal speed offset u (m/s) applied to r2's waypoint plan (rl.apply_u). Policy N(mu(x), sigma), mu zero-initialised -> mean
policy == r2 exactly. Input x = [LayerNorm(h0) of the frozen student (64, its own plan-head LN), v/10, plan_len/10, cum1/5] (67).
Critic: x + time fraction (68)."""
import math
import torch
import torch.nn as nn

FEAT = 67
SIG0 = 0.3            # exploration std at start (also the 'r2 reference policy' N(0, SIG0) for the KL term)
LOGSTD_MIN, LOGSTD_MAX = math.log(0.08), math.log(0.5)
UMAX = 3.0


class RLHead(nn.Module):
    def __init__(self, hid=128):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(FEAT, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))
        nn.init.zeros_(self.actor[-1].weight); nn.init.zeros_(self.actor[-1].bias)   # mu == 0 -> identical to r2
        self.log_std = nn.Parameter(torch.tensor([math.log(SIG0)]))
        self.critic = nn.Sequential(nn.Linear(FEAT + 1, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))

    def mu(self, x):
        return self.actor(x).squeeze(-1)

    def std(self):
        return self.log_std.clamp(LOGSTD_MIN, LOGSTD_MAX).exp()

    def value(self, x, tf):
        return self.critic(torch.cat([x, tf.unsqueeze(-1)], -1)).squeeze(-1)


def logp(mu, std, u):
    return -0.5 * ((u - mu) / std) ** 2 - torch.log(std) - 0.5 * math.log(2 * math.pi)


def kl_to_ref(mu, std):
    """KL( N(mu, std) || N(0, SIG0) ) : the frozen r2 reference policy (mean offset 0)."""
    return torch.log(SIG0 / std) + (std ** 2 + mu ** 2) / (2 * SIG0 ** 2) - 0.5
