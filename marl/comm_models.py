"""Communication-based actor models for BenchMARL (DS 677 project, VMAS Navigation).

Both policies receive the same information, the observations of the agents within the
communication radius, and differ only in how they combine it:

    CommGcn  Kipf & Welling (2017) propagation D^-1/2 (A + I) D^-1/2 over the communication graph.
             variant="residual" (default): per-agent encoder e = act(x W_e + b_e), then
                 h = e + act(A_norm e W_g + b_g), then a linear output layer. The residual
                 connection is the one K&W use for deeper models (their Appendix B).
             variant="plain": h = act(A_norm x W_1 + b_1), a node-wise hidden layer, then the
                 output layer. Two linked agents with no other links (or three agents all linked
                 to each other) then get identical embeddings, hence identical actions.
    NbrMlp   MLP on [own observation, neighbour observations nearest first (zero when absent),
             one presence flag per neighbour slot], with two hidden layers.

The communication graph links agents i != j whose distance is at most `comm_radius`.
Positions are the first two entries of each VMAS Navigation observation
([pos(2), vel(2), pos - goal(2), lidar(12)]).

`drop_prob` removes each undirected link independently at every forward pass. It is 0
during training; setting it on a trained policy gives the edge-dropping perturbation study.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Type

import torch
from tensordict import TensorDictBase
from torch import nn

from benchmarl.models.common import Model, ModelConfig

POS_SLICE = slice(0, 2)


class _CommModel(Model):
    """Shared plumbing: BenchMARL arguments, checks and the communication graph."""

    def __init__(self, hidden: int, comm_radius: float, drop_prob: float,
                 activation_class: Type[nn.Module], **kwargs):
        super().__init__(
            input_spec=kwargs.pop("input_spec"),
            output_spec=kwargs.pop("output_spec"),
            agent_group=kwargs.pop("agent_group"),
            input_has_agent_dim=kwargs.pop("input_has_agent_dim"),
            n_agents=kwargs.pop("n_agents"),
            centralised=kwargs.pop("centralised"),
            share_params=kwargs.pop("share_params"),
            device=kwargs.pop("device"),
            action_spec=kwargs.pop("action_spec"),
            model_index=kwargs.pop("model_index"),
            is_critic=kwargs.pop("is_critic"),
        )
        self.hidden = hidden
        self.comm_radius = float(comm_radius)
        self.drop_prob = float(drop_prob)
        self.drop_generator: Optional[torch.Generator] = None
        self.obs_dim = self.input_leaf_spec.shape[-1]
        self.output_features = self.output_leaf_spec.shape[-1]
        self.act = activation_class()

    def _perform_checks(self):
        super()._perform_checks()
        if len(self.in_keys) != 1:
            raise ValueError(f"{type(self).__name__} expects one input key, got {self.in_keys}")
        if not self.input_has_agent_dim or self.centralised:
            raise ValueError(f"{type(self).__name__} is a decentralised policy with communication: "
                             "it needs input with the agent dimension and centralised=False")
        if not self.share_params:
            raise ValueError(f"{type(self).__name__} supports shared parameters only "
                             "(experiment.share_policy_params=True)")
        if self.input_leaf_spec.shape[-2] != self.n_agents or self.input_leaf_spec.shape[-1] < 2:
            raise ValueError(f"Unexpected observation spec {self.input_leaf_spec.shape}")
        if not self.output_has_agent_dim or self.output_leaf_spec.shape[-2] != self.n_agents:
            raise ValueError(f"Unexpected output spec {self.output_leaf_spec.shape}")

    def comm_graph(self, obs: torch.Tensor):
        """Adjacency (..., n, n) of agents within comm_radius (no self-loops, after random
        link dropping) and the pairwise distances (..., n, n)."""
        pos = obs[..., POS_SLICE]
        dist = (pos.unsqueeze(-2) - pos.unsqueeze(-3)).norm(dim=-1)
        n = obs.shape[-2]
        eye = torch.eye(n, dtype=torch.bool, device=obs.device)
        adj = (dist <= self.comm_radius) & ~eye
        if self.drop_prob > 0:
            u = torch.rand(adj.shape, device=obs.device, generator=self.drop_generator)
            u = torch.triu(u, diagonal=1)
            u = u + u.transpose(-1, -2)          # one draw per undirected link
            adj = adj & (u >= self.drop_prob)
        return adj, dist

    def _forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        tensordict.set(self.out_key, self.forward_obs(tensordict.get(self.in_key)))
        return tensordict


class CommGcn(_CommModel):
    """Kipf & Welling (2017) propagation over the communication graph (see module docstring)."""

    def __init__(self, variant: str = "residual", **kwargs):
        super().__init__(**kwargs)
        if variant not in ("residual", "plain"):
            raise ValueError(f"variant must be 'residual' or 'plain', got {variant}")
        self.variant = variant
        h = self.hidden
        if variant == "residual":
            self.enc = nn.Linear(self.obs_dim, h, device=self.device)
            self.gcn = nn.Linear(h, h, bias=False, device=self.device)
        else:
            self.gcn = nn.Linear(self.obs_dim, h, bias=False, device=self.device)
            self.post = nn.Linear(h, h, device=self.device)
        self.gcn_bias = nn.Parameter(torch.zeros(h, device=self.device))
        self.head = nn.Linear(h, self.output_features, device=self.device)

    @staticmethod
    def normalized_adjacency(adj: torch.Tensor) -> torch.Tensor:
        """D^-1/2 (A + I) D^-1/2 for a batch of adjacency matrices."""
        n = adj.shape[-1]
        a_hat = adj.to(torch.float32) + torch.eye(n, device=adj.device)
        d_inv_sqrt = a_hat.sum(-1).pow(-0.5)
        return d_inv_sqrt.unsqueeze(-1) * a_hat * d_inv_sqrt.unsqueeze(-2)

    def forward_obs(self, obs: torch.Tensor) -> torch.Tensor:
        a_norm = self.normalized_adjacency(self.comm_graph(obs)[0])
        if self.variant == "residual":
            e = self.act(self.enc(obs))
            h = e + self.act(a_norm @ self.gcn(e) + self.gcn_bias)
        else:
            h = self.act(a_norm @ self.gcn(obs) + self.gcn_bias)
            h = self.act(self.post(h))
        return self.head(h)


class NbrMlp(_CommModel):
    """MLP on [own obs, neighbour obs (nearest first, zero-padded), presence flags]."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        n_slots = self.n_agents - 1
        in_features = self.obs_dim * (1 + n_slots) + n_slots
        h = self.hidden
        self.mlp = nn.Sequential(
            nn.Linear(in_features, h, device=self.device), self.act,
            nn.Linear(h, h, device=self.device), self.act,
            nn.Linear(h, self.output_features, device=self.device),
        )

    def neighbour_input(self, obs: torch.Tensor) -> torch.Tensor:
        adj, dist = self.comm_graph(obs)
        n, f = obs.shape[-2], obs.shape[-1]
        d = dist.masked_fill(~adj, float("inf"))                      # self and non-neighbours -> inf
        d_sorted, order = d.sort(dim=-1)
        order, present = order[..., : n - 1], torch.isfinite(d_sorted[..., : n - 1])
        rows = obs.unsqueeze(-3).expand(*obs.shape[:-2], n, n, f)     # rows[..., i, j] = obs_j
        nbrs = torch.gather(rows, -2, order.unsqueeze(-1).expand(*order.shape, f))
        nbrs = nbrs * present.unsqueeze(-1)
        return torch.cat([obs, nbrs.flatten(-2), present.to(obs.dtype)], dim=-1)

    def forward_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.neighbour_input(obs))


@dataclass
class CommGcnConfig(ModelConfig):
    hidden: int = 256
    comm_radius: float = 1.0
    drop_prob: float = 0.0
    variant: str = "residual"
    activation_class: Type[nn.Module] = nn.Tanh

    @staticmethod
    def associated_class():
        return CommGcn


@dataclass
class NbrMlpConfig(ModelConfig):
    hidden: int = 256
    comm_radius: float = 1.0
    drop_prob: float = 0.0
    activation_class: Type[nn.Module] = nn.Tanh

    @staticmethod
    def associated_class():
        return NbrMlp


def set_drop_prob(module: nn.Module, p: float, generator: Optional[torch.Generator] = None) -> int:
    """Set the link-drop probability (and the random generator for the drops) on every
    communication model inside `module`; returns how many models were set."""
    count = 0
    for m in module.modules():
        if isinstance(m, _CommModel):
            m.drop_prob = float(p)
            m.drop_generator = generator
            count += 1
    return count
