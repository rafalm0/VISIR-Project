"""Policy network: score every candidate edge with the same small MLP (DESIGN.md, Section 2).

Input  : features  (batch, K, F)  per-candidate feature table (K = out-degree, padded)
         mask      (batch, K)     True for navigable candidates
Output : logits    (batch, K)     masked logits (-inf for invalid candidates)
         value     (batch,)       state-value estimate (used by PPO only)

Why this architecture
* The number and order of outgoing edges change from node to node; scoring each candidate
  with a SHARED network makes the policy independent of both (permutation equivariant).
* The value head pools the candidates' hidden vectors with a masked mean, which is again
  independent of the number and order of candidates.
* Invalid actions get logit -inf, so their probability is exactly 0 (invalid action masking).
* Residual policy learning (Silver et al. 2018; Johannink et al. 2019): with mpc_prior=True
      logit(e) = network(features(e)) - beta * est_excess_cost(e)
  The second term is the MPC preference (est_excess_cost = 0 for MPC's choice, > 0 otherwise)
  with a learnable sharpness beta. The network's last layer starts at zero, so the initial
  policy IS (a softened) MPC and training only has to learn CORRECTIONS to MPC.
* Trust in the plan: the prior is in fact a blend of two model-based controllers,
      logit(e) = network(features(e)) - beta * [ (1 - alpha) * est_excess_cost(e) + alpha * plan_excess_cost(e) ]
  est_excess_cost rates the edges with the weather the ship sees now (MPC), plan_excess_cost with
  the weather of the ship's plan (the departure weather; made again only when blocked: the
  baseline, features.py). alpha = plan_trust is one learnable number kept in [0, 1] (project()
  after every gradient step): 0 = MPC (the starting point), 1 = follow the plan. With full visibility MPC is the better controller; when the ship sees little,
  the plan is, and training can move alpha accordingly.
  A third controller enters the blend in the same way when the ship has a forecast: MPC on the
  forecast, rated by forecast_excess_cost (features.py), with its own weight forecast_trust. The three weights
  (MPC with persistence, plan, forecast) are non-negative and sum to 1.
* The same idea for the critic (value_prior=True, used by PPO):
      V(s) = network(s) - min_e est_total_cost(e)
  The second term is MPC's own estimate of the remaining cost (in reward units; rewards are
  minus costs). The value network starts at zero and only has to learn by how much that
  estimate is wrong. Without it the critic's errors (several per cent of a voyage's cost) are far
  larger than the differences between actions (around 0.1 %), and the advantages are noise.
"""
import math

import torch
from torch import nn

from features import FEATURE_NAMES

EST_EXCESS = FEATURE_NAMES.index("est_excess_cost")
EST_TOTAL = FEATURE_NAMES.index("est_total_cost")
PLAN_EXCESS = FEATURE_NAMES.index("plan_excess_cost")
FORECAST_EXCESS = FEATURE_NAMES.index("forecast_excess_cost")


class EdgeScoringPolicy(nn.Module):
    def __init__(self, n_features, hidden=64, mpc_prior=True, beta_init=200.0, value_prior=False):
        super().__init__()
        self.mpc_prior = mpc_prior
        self.value_prior = value_prior
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.score = nn.Linear(hidden, 1)          # one logit per candidate edge
        self.value = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        if mpc_prior:
            nn.init.zeros_(self.score.weight)          # start exactly at the MPC prior
            nn.init.zeros_(self.score.bias)
            self.log_beta = nn.Parameter(torch.tensor(math.log(beta_init)))
            self.plan_trust = nn.Parameter(torch.tensor(0.0))      # alpha: 0 = MPC, 1 = departure plan
            self.forecast_trust = nn.Parameter(torch.tensor(0.0))  # 0 = ignore the forecast, 1 = MPC on the forecast
        if value_prior:
            nn.init.zeros_(self.value[-1].weight)      # start exactly at MPC's estimate
            nn.init.zeros_(self.value[-1].bias)

    def forward(self, features, mask):
        hidden = self.encoder(features)                                  # (B, K, H)
        logits = self.score(hidden).squeeze(-1)                          # (B, K)
        if self.mpc_prior:
            plan, forecast = self.plan_trust, self.forecast_trust
            prior = ((1 - plan - forecast) * features[..., EST_EXCESS] + plan * features[..., PLAN_EXCESS]
                     + forecast * features[..., FORECAST_EXCESS])
            logits = logits - torch.exp(self.log_beta) * prior
        logits = logits.masked_fill(~mask, float("-inf"))
        weights = mask.unsqueeze(-1).float()
        pooled = (hidden * weights).sum(1) / weights.sum(1).clamp(min=1.0)
        value = self.value(pooled).squeeze(-1)                            # (B,)
        if self.value_prior:
            mpc_estimate = features[..., EST_TOTAL].masked_fill(~mask, float("inf")).min(dim=1).values
            value = value - mpc_estimate
        return logits, value


    @torch.no_grad()
    def project(self):
        """Keep plan_trust and forecast_trust non-negative with a sum of at most 1; call after every
        optimiser step (projected gradient)."""
        if self.mpc_prior:
            self.plan_trust.clamp_(0.0, 1.0)
            self.forecast_trust.clamp_(0.0, 1.0)
            total = self.plan_trust + self.forecast_trust
            if total > 1.0:
                self.plan_trust.div_(total)
                self.forecast_trust.div_(total)


def load_weights(model, state_dict):
    """Load network weights. A checkpoint trained before the plan and forecast inputs and their trust
    weights were added gets zero weights for the new inputs and trust 0, so it behaves as before."""
    state_dict = dict(state_dict)
    first_layer = "encoder.0.weight"
    saved = state_dict[first_layer]
    n_new = model.encoder[0].in_features - saved.shape[1]
    if n_new > 0:
        state_dict[first_layer] = torch.cat([saved, torch.zeros(saved.shape[0], n_new)], dim=1)
    if model.mpc_prior:
        state_dict.setdefault("plan_trust", torch.tensor(0.0))
        state_dict.setdefault("forecast_trust", torch.tensor(0.0))
    model.load_state_dict(state_dict)


def pad_batch(tables, masks):
    """Stack variable-length candidate tables into padded tensors (padding is masked out)."""
    k_max = max(len(m) for m in masks)
    n_features = tables[0].shape[1]
    features = torch.zeros(len(tables), k_max, n_features)
    mask = torch.zeros(len(tables), k_max, dtype=torch.bool)
    for i, (table, m) in enumerate(zip(tables, masks)):
        features[i, :len(m)] = torch.as_tensor(table)
        mask[i, :len(m)] = torch.as_tensor(m)
    return features, mask


class NetworkPolicy:
    """Wraps the network as a controller with the same interface as policies.py."""

    def __init__(self, model, name="network", greedy=True):
        self.model = model
        self.name = name
        self.greedy = greedy

    def start(self, env):
        pass

    @torch.no_grad()
    def act(self, obs, env):
        features, mask = pad_batch([obs["features"]], [obs["mask"]])
        logits, _ = self.model(features, mask)
        if self.greedy:
            return int(torch.argmax(logits[0]))
        return int(torch.distributions.Categorical(logits=logits[0]).sample())
