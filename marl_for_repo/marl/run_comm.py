"""Train IPPO on VMAS Navigation (3 agents) with one actor model, then run the link-dropping sweep.

    python run_comm.py --model gcn --seed 0        # K&W GCN with residual connection
    python run_comm.py --model nbr_mlp --seed 0    # MLP on own + neighbour observations
    python run_comm.py --model mlp --seed 0        # reference: own observation only, no communication
    python run_comm.py --model gcn_plain --seed 0  # optional ablation: K&W GCN without the residual

Training uses BenchMARL's tuned VMAS settings (fine_tuned/vmas/conf/config.yaml): 60,000 frames per
iteration from 600 environments, minibatch 4,096, 45 epochs, gamma 0.9, lr 5e-5. The critic is
BenchMARL's standard MLP on the agent's own observation for every model, so only the actor differs.

After training, the final policy is evaluated with deterministic actions while each communication
link is dropped with probability p, for every p in --drop_probs. Every p and every model sees the
same starting positions (paired comparison). Results go to <out>/<model>_r<radius>_s<seed>/results.json,
next to BenchMARL's own CSV logs and the trained policy (policy.pt).

To rerun only the sweep on a saved policy:
    python run_comm.py --model gcn --seed 0 --load_policy results/gcn_r1.0_s0/policy.pt --out results_eval
"""
import argparse
import json
import math
import os
import time

import torch
from benchmarl.algorithms import IppoConfig
from benchmarl.environments import VmasTask
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models.mlp import MlpConfig
from torchrl.envs.utils import ExplorationType, set_exploration_type

from comm_models import CommGcnConfig, NbrMlpConfig, set_drop_prob

GOAL_SLICE = slice(4, 6)   # pos - goal inside the Navigation observation


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["mlp", "nbr_mlp", "gcn", "gcn_plain"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--radius", type=float, default=1.0, help="communication radius (lidar range is 0.35)")
    p.add_argument("--frames", type=int, default=10_000_000)
    p.add_argument("--drop_probs", default="0,0.25,0.5,0.75,1")
    p.add_argument("--sweep_episodes", type=int, default=1000)
    p.add_argument("--out", default="results")
    p.add_argument("--load_policy", default=None, help="skip training and evaluate this policy.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # BenchMARL's tuned VMAS settings; override only for quick tests
    p.add_argument("--frames_per_batch", type=int, default=60_000)
    p.add_argument("--n_envs", type=int, default=600)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--eval_interval", type=int, default=120_000)
    p.add_argument("--eval_episodes", type=int, default=200)
    return p.parse_args()


def build_experiment(args, run_dir):
    cfg = ExperimentConfig.get_from_yaml()
    cfg.sampling_device = cfg.train_device = cfg.buffer_device = args.device
    cfg.gamma = 0.9
    cfg.lr = 5e-5
    cfg.max_n_iters = None
    cfg.max_n_frames = args.frames
    cfg.on_policy_collected_frames_per_batch = args.frames_per_batch
    cfg.on_policy_n_envs_per_worker = args.n_envs
    cfg.on_policy_minibatch_size = args.minibatch
    cfg.on_policy_n_minibatch_iters = args.epochs
    cfg.evaluation = True
    cfg.evaluation_interval = args.eval_interval
    cfg.evaluation_episodes = args.eval_episodes
    cfg.render = False
    cfg.loggers = ["csv"]
    cfg.create_json = True
    cfg.save_folder = run_dir

    if args.model == "mlp":
        actor = MlpConfig.get_from_yaml()
    elif args.model == "nbr_mlp":
        actor = NbrMlpConfig(comm_radius=args.radius)
    else:
        actor = CommGcnConfig(comm_radius=args.radius,
                              variant="plain" if args.model == "gcn_plain" else "residual")

    return Experiment(
        task=VmasTask.NAVIGATION.get_from_yaml(),
        algorithm_config=IppoConfig.get_from_yaml(),
        model_config=actor,
        critic_model_config=MlpConfig.get_from_yaml(),
        seed=args.seed,
        config=cfg,
    )


@torch.no_grad()
def evaluate(exp, p, episodes, radius, goal_tol, seed):
    """Deterministic evaluation of the trained policy with link-drop probability p.
    Only the first episode in each environment counts (steps after its first `done` are masked)."""
    env = exp.test_env
    device = next(exp.policy.parameters()).device
    gen = torch.Generator(device=device)
    n_set = set_drop_prob(exp.policy, p, gen)
    stats = {k: [] for k in ("ret", "succ", "steps", "coll", "conn")}
    for r in range(math.ceil(episodes / env.batch_size[0])):
        env.set_seed(seed + r)           # VMAS keeps its own RNG: same starting positions for every p and model
        gen.manual_seed(seed + r)        # link drops use their own random stream
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            td = env.rollout(max_steps=exp.max_steps, policy=exp.policy,
                             auto_cast_to_device=True, break_when_any_done=False)
        td = td.to("cpu")
        done = td["next", "done"].squeeze(-1).long()                           # (E, T)
        valid = (done.cumsum(1) - done) == 0                                    # first episode only
        rew = td["next", "agents", "reward"].squeeze(-1)                       # (E, T, n)
        stats["ret"].append((rew * valid.unsqueeze(-1)).sum(1).mean(-1))       # mean over agents
        goal_dist = td["next", "agents", "observation"][..., GOAL_SLICE].norm(dim=-1)
        stats["succ"].append(((goal_dist < goal_tol).all(-1) & valid).any(1).float())
        stats["steps"].append(valid.sum(1).float())
        hits = (td["next", "agents", "info", "agent_collisions"].squeeze(-1) < 0) & valid.unsqueeze(-1)
        stats["coll"].append(hits.sum(1).float().mean(-1))
        pos = td["agents", "observation"][..., :2]
        dist = (pos.unsqueeze(-2) - pos.unsqueeze(-3)).norm(dim=-1)            # (E, T, n, n)
        n = dist.shape[-1]
        linked = ((dist <= radius) & ~torch.eye(n, dtype=torch.bool)).float().sum((-1, -2)) / (n * (n - 1))
        stats["conn"].append((linked * valid).sum(1) / valid.sum(1))
    set_drop_prob(exp.policy, 0.0, None)
    s = {k: torch.cat(v)[:episodes] for k, v in stats.items()}
    summary = {
        "drop_prob": p, "comm_models_set": n_set, "episodes": int(s["ret"].numel()),
        "return_mean": s["ret"].mean().item(), "return_se": _se(s["ret"]),
        "success_rate": s["succ"].mean().item(), "success_se": _se(s["succ"]),
        "episode_steps_mean": s["steps"].mean().item(),
        "collision_steps_per_agent": s["coll"].mean().item(),
        "frac_pairs_in_radius": s["conn"].mean().item(),
    }
    return summary, s


def _se(x):
    return (x.std() / math.sqrt(x.numel())).item() if x.numel() > 1 else float("nan")


def read_curve(folder, name):
    path = os.path.join(folder, os.path.basename(folder), "scalars", f"{name}.csv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [[int(float(a)), float(b)] for a, b in (line.strip().split(",") for line in f if line.strip())]


def main():
    args = parse_args()
    run_dir = os.path.abspath(os.path.join(args.out, f"{args.model}_r{args.radius}_s{args.seed}"))
    os.makedirs(run_dir, exist_ok=True)
    t0 = time.time()
    exp = build_experiment(args, run_dir)
    actor_params = sum(p.numel() for p in exp.policy.parameters())
    print(f"model={args.model} seed={args.seed} radius={args.radius} actor_params={actor_params} "
          f"device={args.device}", flush=True)
    if args.load_policy:
        exp.policy.load_state_dict(torch.load(args.load_policy, map_location=args.device))
        print(f"loaded {args.load_policy}; skipping training", flush=True)
    else:
        exp.run()
        torch.save(exp.policy.state_dict(), os.path.join(run_dir, "policy.pt"))
    train_time = time.time() - t0

    probs = [float(x) for x in args.drop_probs.split(",")] if args.model != "mlp" else [0.0]
    goal_tol = float(exp.task.config.get("agent_radius", 0.1))
    sweep, base = [], None
    for p in probs:
        res, per_ep = evaluate(exp, p, args.sweep_episodes, args.radius, goal_tol, seed=10_000)
        if base is None:
            base = per_ep
        # paired differences from the first drop probability (same start states, episode by episode)
        for k, name in (("ret", "return"), ("coll", "collision_steps"), ("steps", "episode_steps")):
            d = per_ep[k] - base[k]
            res[f"{name}_delta_vs_p{probs[0]:g}"] = d.mean().item()
            res[f"{name}_delta_se"] = _se(d)
        res["per_episode"] = {k: [round(v, 4) for v in per_ep[k].tolist()] for k in ("ret", "succ", "steps", "coll")}
        sweep.append(res)
        print(json.dumps({k: v for k, v in res.items() if k != "per_episode"}), flush=True)

    folder = str(exp.folder_name)
    frames = dict(read_curve(folder, "counters_total_frames"))
    curve = [[frames.get(it), v] for it, v in read_curve(folder, "eval_reward_episode_reward_mean")]
    out = {"args": vars(args), "actor_params": actor_params, "train_time_s": train_time,
           "total_time_s": time.time() - t0, "eval_curve_frames_return": curve, "sweep": sweep,
           "benchmarl_folder": folder}
    name = "results_eval.json" if args.load_policy else "results.json"
    with open(os.path.join(run_dir, name), "w") as f:
        json.dump(out, f, indent=1)
    print(f"saved {os.path.join(run_dir, name)} in {out['total_time_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
