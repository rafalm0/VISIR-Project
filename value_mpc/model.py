"""The learned correction of MPC's cost-to-go: a small network shared by all candidate edges.

MPC with persistence rates a candidate edge e by  estimate(e) = cost_now(e) + J_now(head(e)).
The network predicts, for every shortlisted edge, its ADVANTAGE over MPC's own choice e0:

    advantage(e) = how much more (+) or less (-) the voyage will cost if e is sailed instead of e0,
                   beyond what the estimates already say, in per cent of the reference cost.

The learned controller then minimises   excess(e) + lam * advantage(e)   (controllers.LearnedValueMPC),
where excess(e) = estimate(e) - estimate(e0). By construction advantage(e0) = 0, and the last
layer starts at zero, so an untrained network, or lam = 0, is exactly MPC with persistence.

One multilayer perceptron (features -> 64 -> 64 -> 1, tanh) is applied to each edge's feature row;
the edge's output minus the output for e0 is the advantage, limited to +-ADVANTAGE_LIMIT.
`use` selects the feature groups the network may look at (the ablation without history).
"""
import numpy as np
import torch
from torch import nn

from features import GROUPS, N_FEATURES, NAMES

ALL_GROUPS = ("now", "history", "time", "place")
ADVANTAGE_LIMIT = 25.0        # per cent of the reference cost (the shortlist reaches 25 % above MPC's choice)


class ValueCorrection(nn.Module):
    def __init__(self, groups=ALL_GROUPS, hidden=64):
        super().__init__()
        self.groups = tuple(groups)
        self.register_buffer("use", torch.tensor(np.flatnonzero(np.isin(GROUPS, self.groups))))
        self.register_buffer("mean", torch.zeros(len(self.use)))
        self.register_buffer("scale", torch.ones(len(self.use)))
        self.net = nn.Sequential(nn.Linear(len(self.use), hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def set_scaling(self, tables, mask):
        """Standardise the inputs with the mean and spread of the training rows."""
        rows = torch.as_tensor(tables)[torch.as_tensor(mask)][:, self.use]
        self.mean.copy_(rows.mean(dim=0))
        self.scale.copy_(rows.std(dim=0).clamp_min(1e-6))

    def forward(self, tables):
        """tables [..., n_edges, N_FEATURES] with MPC's choice in row 0 -> advantage [..., n_edges] in per cent."""
        raw = self.net((tables[..., self.use] - self.mean) / self.scale).squeeze(-1)
        relative = raw - raw[..., :1]
        return ADVANTAGE_LIMIT * torch.tanh(relative / ADVANTAGE_LIMIT)

    def advantage(self, table):
        """NumPy in, NumPy out, for one decision."""
        with torch.no_grad():
            return self(torch.as_tensor(table)).numpy()


def save_model(model, path, **extra):
    torch.save({"groups": model.groups, "hidden": model.net[0].out_features, "state": model.state_dict(),
                "features": NAMES, **extra}, path)


def load_model(path):
    saved = torch.load(path, weights_only=False)
    if saved["features"] != NAMES:
        raise ValueError(f"{path} was trained with another feature list")
    model = ValueCorrection(saved["groups"], saved["hidden"])
    model.load_state_dict(saved["state"])
    model.eval()
    return model
