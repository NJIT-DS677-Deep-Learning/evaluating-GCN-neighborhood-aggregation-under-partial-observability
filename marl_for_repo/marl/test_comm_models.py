"""Checks for comm_models.py on synthetic observations, using models built by BenchMARL itself."""
import os
import sys
import tempfile

import torch
from benchmarl.algorithms import IppoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comm_models import CommGcn, CommGcnConfig, NbrMlp, NbrMlpConfig, set_drop_prob  # noqa: E402


def build(model_cfg):
    cfg = ExperimentConfig.get_from_yaml()
    cfg.sampling_device = cfg.train_device = cfg.buffer_device = "cpu"
    cfg.max_n_iters = 1
    cfg.on_policy_collected_frames_per_batch = 600
    cfg.on_policy_n_envs_per_worker = 6
    cfg.on_policy_minibatch_size = 300
    cfg.on_policy_n_minibatch_iters = 1
    cfg.evaluation_episodes = 4
    cfg.render = False
    cfg.loggers = []
    cfg.save_folder = tempfile.mkdtemp()
    exp = Experiment(task=VmasTask.NAVIGATION.get_from_yaml(), algorithm_config=IppoConfig.get_from_yaml(),
                     model_config=model_cfg, critic_model_config=MlpConfig.get_from_yaml(), seed=0, config=cfg)
    models = [m for m in exp.policy.modules() if isinstance(m, (CommGcn, NbrMlp))]
    assert len(models) == 1, models
    return exp, models[0]


def obs_at(positions, feat=18, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(len(positions), feat, generator=g)
    x[:, :2] = torch.tensor(positions, dtype=torch.float32)
    return x


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


def n_params(m):
    return sum(p.numel() for p in m.parameters())


torch.manual_seed(0)
exp_g, gcn = build(CommGcnConfig(comm_radius=1.0))
_, gcnp = build(CommGcnConfig(comm_radius=1.0, variant="plain"))
exp_m, nbr = build(NbrMlpConfig(comm_radius=1.0))
print(f"actor params: GCN residual {n_params(gcn)}, GCN plain {n_params(gcnp)}, NbrMlp {n_params(nbr)}; "
      f"out features {gcn.output_features}")
models = (gcn, gcnp, nbr)
label = {id(gcn): "GCN residual", id(gcnp): "GCN plain", id(nbr): "NbrMlp"}

# 1. shapes with different batch dimensions
for model in models:
    for bs in [(), (5,), (4, 7)]:
        out = model.forward_obs(torch.randn(*bs, 3, 18))
        check(f"{label[id(model)]} output shape for batch {bs}", out.shape == (*bs, 3, model.output_features))

# 2. adjacency from positions: 0 and 1 are 0.5 apart, 2 is far away
x = obs_at([(0, 0), (0.5, 0), (3, 0)])
adj, dist = gcn.comm_graph(x)
check("adjacency links only agents 0 and 1",
      adj.tolist() == [[False, True, False], [True, False, False], [False, False, False]])
check("radius is inclusive", gcn.comm_graph(obs_at([(0, 0), (1.0, 0), (5, 0)]))[0][0, 1].item())

# 3. GCN normalisation D^-1/2 (A+I) D^-1/2
a = CommGcn.normalized_adjacency(adj)
expected = torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
check("normalised adjacency matches hand computation", torch.allclose(a, expected))
x = obs_at([(0, 0), (0.6, 0), (1.2, 0)])                    # path graph 0-1-2: degrees (with self) 2, 3, 2
a = CommGcn.normalized_adjacency(gcn.comm_graph(x)[0])
s6 = 1 / 6 ** 0.5
check("normalised adjacency of a path graph", torch.allclose(a, torch.tensor(
    [[0.5, s6, 0.0], [s6, 1 / 3, s6], [0.0, s6, 0.5]]), atol=1e-6))

# 4. with every link dropped both GCNs are per-agent networks
xb = torch.randn(10, 3, 18) * 0.3          # agents close together: all linked before dropping
e = gcn.act(gcn.enc(xb))
per_agent = {id(gcn): gcn.head(e + gcn.act(gcn.gcn(e) + gcn.gcn_bias)),
             id(gcnp): gcnp.head(gcnp.act(gcnp.post(gcnp.act(gcnp.gcn(xb) + gcnp.gcn_bias))))}
for model in (gcn, gcnp):
    model.drop_prob = 1.0
    check(f"{label[id(model)]} with drop_prob=1 equals its per-agent network",
          torch.allclose(model.forward_obs(xb), per_agent[id(model)], atol=1e-6))
    model.drop_prob = 0.0
    check(f"{label[id(model)]} with links differs from its per-agent network",
          not torch.allclose(model.forward_obs(xb), per_agent[id(model)], atol=1e-4))

# 5. why the residual variant: linked agents of equal degree collapse in the plain GCN
x = obs_at([(0, 0), (0.5, 0), (0.25, 0.4)])                 # all three within the radius of each other
out_p, out_r = gcnp.forward_obs(x), gcn.forward_obs(x)
check("plain GCN gives three fully linked agents identical outputs",
      torch.allclose(out_p[0], out_p[1], atol=1e-6) and torch.allclose(out_p[0], out_p[2], atol=1e-6))
check("residual GCN keeps them apart", not torch.allclose(out_r[0], out_r[1], atol=1e-4))

# 6. neighbour input: nearest neighbour first, zero padding and presence flags
x = obs_at([(0, 0), (0.9, 0), (0.3, 0)])          # all within radius; for agent 0, agent 2 is nearer
inp = nbr.neighbour_input(x)
check("NbrMlp input width = 3*18 + 2", inp.shape == (3, 56))
check("agent 0 slots: agent 2 then agent 1", torch.equal(inp[0, :18], x[0]) and torch.equal(inp[0, 18:36], x[2])
      and torch.equal(inp[0, 36:54], x[1]) and inp[0, 54:].tolist() == [1, 1])
x = obs_at([(0, 0), (0.5, 0), (3, 0)])
inp = nbr.neighbour_input(x)
check("agent 0 sees agent 1 then a zero slot", torch.equal(inp[0, 18:36], x[1])
      and inp[0, 36:54].abs().sum() == 0 and inp[0, 54:].tolist() == [1, 0])
check("isolated agent 2 gets two zero slots", inp[2, 18:54].abs().sum() == 0 and inp[2, 54:].tolist() == [0, 0])

# 7. permutation equivariance (no dropping)
xb = torch.randn(20, 3, 18)
perm = torch.tensor([2, 0, 1])
for model in models:
    check(f"{label[id(model)]} is permutation-equivariant",
          torch.allclose(model.forward_obs(xb[:, perm]), model.forward_obs(xb)[:, perm], atol=1e-5))

# 8. link dropping: symmetric, at the requested rate, only removes links, reproducible with a generator
gcn.drop_prob = 0.3
xb = torch.randn(20000, 3, 18) * 0.2            # nearly all pairs within the radius
adj_full = (torch.cdist(xb[..., :2], xb[..., :2]) <= 1.0) & ~torch.eye(3, dtype=torch.bool)
adj_drop, _ = gcn.comm_graph(xb)
check("dropped adjacency is symmetric", torch.equal(adj_drop, adj_drop.transpose(-1, -2)))
check("dropping never adds links", not (adj_drop & ~adj_full).any())
rate = 1 - adj_drop.sum().item() / adj_full.sum().item()
check(f"drop rate {rate:.3f} is close to 0.3", abs(rate - 0.3) < 0.01)
g = torch.Generator()
set_drop_prob(gcn, 0.3, g.manual_seed(7))
a1 = gcn.comm_graph(xb)[0]
state = torch.get_rng_state()
set_drop_prob(gcn, 0.3, g.manual_seed(7))
a2 = gcn.comm_graph(xb)[0]
check("drops are reproducible from the generator and leave the global RNG alone",
      torch.equal(a1, a2) and torch.equal(state, torch.get_rng_state()))

# 9. set_drop_prob reaches the model inside the BenchMARL policy
check("set_drop_prob finds the GCN in the policy", set_drop_prob(exp_g.policy, 0.5) == 1 and gcn.drop_prob == 0.5)
set_drop_prob(exp_g.policy, 0.0)
check("set_drop_prob resets the generator", gcn.drop_generator is None and gcn.drop_prob == 0.0)

# 10. gradients reach every parameter
for model in models:
    model.zero_grad()
    model.forward_obs(torch.randn(8, 3, 18) * 0.4).pow(2).sum().backward()
    check(f"{label[id(model)]}: every parameter gets a gradient",
          all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))
print("ALL CHECKS PASSED")
