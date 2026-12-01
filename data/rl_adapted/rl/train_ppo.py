"""PPO fine-tuning of the BC/DAgger policy (DESIGN.md, Section 4).

    python data/rl_adapted/rl/train_ppo.py [--config config_sailboat.yaml] --iterations 150 --workers 3

Proximal Policy Optimisation (Schulman et al. 2017), written out step by step:

1. Rollouts: sail `departures_per_iteration` random training departures (both directions,
   `rollouts_per_direction` times each: loading a departure's weather is the slow part, sampling
   another voyage in it is cheap) with the CURRENT policy, sampling actions from its masked softmax. Store for every step
   the observation, action, log-probability, value estimate and reward
   (reward = -cost of the edge / cost_ref, minus a penalty if the episode is truncated;
   cost = CO2 for the ferry, sailing time for the sailboat).
2. Advantages: generalised advantage estimation (GAE),
       delta_t = r_t + gamma * V(s_{t+1}) - V(s_t),   A_t = sum_k (gamma*lambda)^k delta_{t+k}
   with gamma = 1 (the objective is the total cost of the voyage) and V = 0 after the end.
   Returns R_t = A_t + V(s_t) are the value targets.
   The critic starts from MPC's estimate of the remaining cost (model.py, value_prior); the log
   reports its explained variance, 1 - Var(R - V) / Var(R).
3. Update: several epochs of minibatch gradient steps on
       L = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) + c_v (V - R)^2 - c_e * entropy,
   ratio = pi_new(a|s) / pi_old(a|s). Clipping keeps each update close to the data-collecting
   policy, which makes the method stable.
4. Every `eval_every` iterations the greedy policy is evaluated on the validation weeks and
   the checkpoint with the best gap closed vs MPC is kept (runs/ppo.pt).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find common.py next to this file
from common import DIRECTIONS, RUNS, add_config_argument

import argparse
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
import torch

from env import RoutingEnv
from evaluation import episodes_for_split, load_controllers, load_model, rollout_network, save_model, summary_row
from features import N_FEATURES
from model import EdgeScoringPolicy, pad_batch



# ---------------------------------------------------------------- 1. rollouts (in worker processes)
_worker = {}


def _init_worker(hidden, mpc_prior, value_prior, rollouts_per_direction):
    _worker["env"] = RoutingEnv()
    _worker["model"] = EdgeScoringPolicy(N_FEATURES, hidden, mpc_prior=mpc_prior, value_prior=value_prior)
    _worker["directions"] = [d for d in DIRECTIONS for _ in range(rollouts_per_direction)]


@torch.no_grad()
def _rollout_departure(task):
    """Sample episodes (every direction, rollouts_per_direction times) for one departure with the given policy weights."""
    atd, numpy_state, seed = task
    env, model = _worker["env"], _worker["model"]
    # weights travel as NumPy arrays (torch's shared-memory transfer needs sockets, see main)
    model.load_state_dict({k: torch.from_numpy(v) for k, v in numpy_state.items()})
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    episodes = []
    for direction in _worker["directions"]:
        obs, info = env.reset(atd, direction)
        if not obs["mask"].any():              # no navigable edge at departure (sailboat becalmed): no voyage
            continue
        steps, terminated, truncated = [], False, False
        while not (terminated or truncated):
            features, mask = pad_batch([obs["features"]], [obs["mask"]])
            logits, value = model(features, mask)
            dist = torch.distributions.Categorical(logits=logits[0])
            action = int(torch.multinomial(dist.probs, 1, generator=generator))
            steps.append(dict(features=obs["features"], mask=obs["mask"], action=action,
                              logprob=float(dist.log_prob(torch.tensor(action))), value=float(value[0])))
            obs, reward, terminated, truncated, info = env.step(action)
            steps[-1]["reward"] = reward
        episodes.append(dict(atd=atd, direction=direction, steps=steps, cost=info["cost"],
                             reached_port=bool(terminated)))
    return episodes


# ---------------------------------------------------------------- 2. advantages
def add_advantages(episode, gamma, lam):
    """Generalised advantage estimation for one finished episode (value 0 after the end)."""
    steps = episode["steps"]
    next_value, advantage = 0.0, 0.0
    for step in reversed(steps):
        delta = step["reward"] + gamma * next_value - step["value"]
        advantage = delta + gamma * lam * advantage
        step["advantage"] = advantage
        step["return"] = advantage + step["value"]
        next_value = step["value"]


# ---------------------------------------------------------------- 3. PPO update
def ppo_update(model, optimiser, steps, args, rng):
    advantages = np.array([s["advantage"] for s in steps])
    returns_all = np.array([s["return"] for s in steps])
    explained_variance = 1.0 - np.var(advantages) / (np.var(returns_all) + 1e-12)   # return - value = advantage
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)   # normalise per batch
    stats = []
    model.train()
    for epoch in range(args.update_epochs):
        order = rng.permutation(len(steps))
        for start in range(0, len(order), args.minibatch):
            idx = order[start:start + args.minibatch]
            features, mask = pad_batch([steps[i]["features"] for i in idx], [steps[i]["mask"] for i in idx])
            actions = torch.tensor([steps[i]["action"] for i in idx])
            old_logprob = torch.tensor([steps[i]["logprob"] for i in idx])
            adv = torch.tensor(advantages[idx], dtype=torch.float32)
            returns = torch.tensor([steps[i]["return"] for i in idx], dtype=torch.float32)

            logits, values = model(features, mask)
            dist = torch.distributions.Categorical(logits=logits)
            logprob = dist.log_prob(actions)
            ratio = torch.exp(logprob - old_logprob)
            policy_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv).mean()
            value_loss = ((values - returns) ** 2).mean()
            entropy = dist.entropy().mean()
            loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy

            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimiser.step()
            model.project()                    # keeps plan_trust in [0, 1]
            stats.append((float(policy_loss.detach()), float(value_loss.detach()), float(entropy.detach()),
                          float(((ratio - 1).abs() > args.clip).float().mean())))
    model.eval()
    return (*np.mean(stats, axis=0), explained_variance)


def main():
    ap = argparse.ArgumentParser()
    add_config_argument(ap)
    ap.add_argument("--init", default="mpc",
                    help="'mpc' = untrained residual network (exactly the MPC policy), or a checkpoint path "
                         "such as runs/bc_dagger.pt")
    ap.add_argument("--hidden", type=int, default=64, help="network width when --init mpc")
    ap.add_argument("--beta-init", type=float, default=2000.0,
                    help="initial sharpness of the MPC prior when --init mpc (higher = sampling closer to MPC)")
    ap.add_argument("--out", default="ppo.pt", help="checkpoint file name in runs/")
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--departures-per-iteration", type=int, default=24)
    ap.add_argument("--rollouts-per-direction", type=int, default=1,
                    help="sampled voyages per direction of every loaded departure")
    ap.add_argument("--update-epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--plan-trust-init", type=float, default=0.0,
                    help="starting value of plan_trust when --init mpc: 0 = MPC, 1 = follow the departure plan")
    ap.add_argument("--trust-lr", type=float, default=1e-2,
                    help="learning rate of plan_trust and forecast_trust (model.py)")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--entropy-coef", type=float, default=1e-3)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.init == "mpc":
        model = EdgeScoringPolicy(N_FEATURES, args.hidden, mpc_prior=True, beta_init=args.beta_init,
                                  value_prior=True)                           # policy = MPC, critic = MPC's estimate
        with torch.no_grad():
            model.plan_trust.fill_(args.plan_trust_init)                      # 0 = MPC, 1 = the departure plan
        ckpt = {"hidden": args.hidden, "mpc_prior": True, "value_prior": True}
    else:
        model, ckpt = load_model(args.init)
    model.eval()
    # The trust weights are single numbers that summarise all voyages, not network weights: they get their
    # own, larger learning rate so that they can cross their range [0, 1] within a few iterations.
    trust = [model.plan_trust, model.forecast_trust] if ckpt.get("mpc_prior", True) else []
    others = [p for p in model.parameters() if all(p is not t for t in trust)]
    optimiser = torch.optim.Adam([{"params": others, "lr": args.lr}, {"params": trust, "lr": args.trust_lr}])
    hidden, mpc_prior = ckpt["hidden"], ckpt.get("mpc_prior", True)
    worker_args = (hidden, mpc_prior, ckpt.get("value_prior", False), args.rollouts_per_direction)

    train_atds = sorted({atd for atd, _ in episodes_for_split("train")})
    val_eps = episodes_for_split("val")
    controllers = load_controllers()

    def validate(iteration):
        val = rollout_network(model.state_dict(), val_eps, hidden, args.workers, mpc_prior=mpc_prior)
        return dict(iteration=iteration, **{f"val_{k}": v for k, v in summary_row(val, controllers).items()})

    log = [dict(validate(0), kind="val")]
    best = log[0]["val_gap_closed_vs_mpc"]
    save_model(model, RUNS / args.out, {"iteration": 0, "val": log[0], "init": args.init})
    print(f"start (from {args.init}): val gap closed vs MPC {best:.4f}", flush=True)

    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=worker_args) as pool:
        for iteration in range(1, args.iterations + 1):
            atds = rng.choice(train_atds, size=args.departures_per_iteration, replace=False)
            # Plain NumPy copies of the weights: torch tensors sent to worker processes use
            # shared memory over a socket, which is not permitted in every environment.
            state = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
            tasks = [(atd, state, int(rng.integers(1 << 30))) for atd in atds]
            episodes = [e for part in pool.imap_unordered(_rollout_departure, tasks) for e in part]
            for episode in episodes:
                add_advantages(episode, args.gamma, args.lam)
            steps = [s for e in episodes for s in e["steps"]]
            policy_loss, value_loss, entropy, clip_frac, explained = ppo_update(model, optimiser, steps, args, rng)
            row = dict(iteration=iteration, kind="train", n_steps=len(steps),
                       train_mean_cost=float(np.mean([e["cost"] for e in episodes])),
                       train_reached_port=float(np.mean([e["reached_port"] for e in episodes])),
                       policy_loss=policy_loss, value_loss=value_loss, entropy=entropy, clip_fraction=clip_frac,
                       critic_explained_variance=explained,
                       beta=float(torch.exp(model.log_beta.detach())) if mpc_prior else np.nan,
                       plan_trust=float(model.plan_trust.detach()) if mpc_prior else np.nan,
                       forecast_trust=float(model.forecast_trust.detach()) if mpc_prior else np.nan,
                       minutes=(time.time() - t0) / 60)
            log.append(row)
            if iteration % args.eval_every == 0 or iteration == args.iterations:
                v = dict(validate(iteration), kind="val")
                log.append(v)
                if v["val_gap_closed_vs_mpc"] > best:
                    best = v["val_gap_closed_vs_mpc"]
                    save_model(model, RUNS / args.out, {"iteration": iteration, "val": v, "init": args.init})
                print(f"iter {iteration}: {row['minutes']:.1f} min, entropy {entropy:.3f}, critic EV {explained:.3f}, "
                      f"beta {row['beta']:.1f}, plan trust {row['plan_trust']:.3f}, forecast trust {row['forecast_trust']:.3f}, val gap closed vs MPC {v['val_gap_closed_vs_mpc']:.4f} "
                      f"(best {best:.4f}), vs baseline {v['val_gap_closed_vs_baseline']:.4f}, "
                      f"arrived {v['val_reached_port']:.3f}", flush=True)
            pd.DataFrame(log).to_csv(RUNS / args.out.replace(".pt", "_log.csv"), index=False)
    print(f"best validation gap closed vs MPC: {best:.4f} -> {RUNS / args.out}")


if __name__ == "__main__":
    main()
