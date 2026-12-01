# RL ship routing on VISIR-2 edge weights — design and theory

Scope (agreed): **ferry only** (`unizd_Ferry`, Tyrrhenian graph, Porto Torres ⇄ Toulon), one
engine load **χ = 0.7**, forcing **waves + currents (`Fcu-wa`)**, both directions, the 365
daily 03:00 UTC departures of 2022. Objective: **least CO₂**. The RL layer only *reads* the
exported weights (`data/rl_adapted/…`); VISIR-2 itself is not modified.

**Information model (decided):** the agent does not have perfect knowledge of the weather along
the route. At each node it observes the *current* weather snapshot on all edges and nothing
about the future (persistence); the true time-dependent weights drive the actual sailing
times and CO₂. The MPC baseline gets exactly the same information. Local-window and
noisy-forecast observation models are deferred (Section 7).

---

## 1. The problem VISIR solves, and why RL needs a different one

VISIR-2 represents the sea as a directed graph G = (V, E): 2,768 nodes, 114,836 edges,
at most 48 edges per node. For a departure time t₀ and every edge e, it precomputes on a
time grid τ_j = t₀ + j·Δτ (Δτ = 30 min, j = 0…40, i.e. 20 h):

* `time_h[e, j]` — hours needed to sail e when entering it at τ_j (NaN = not navigable),
* `co2_t[e, j]` — tonnes of CO₂ emitted on that edge.

Entering edge e at elapsed time t uses column j(t) = min(⌊t/Δτ⌋, 40). Beyond 20 h the
last weather state is assumed to persist (a few stormy voyages last up to ~40 h). This is
a **time-dependent shortest-path problem**. VISIR solves it with a time-dependent
Dijkstra, which is exact when the edge delays are FIFO (entering later never means
arriving earlier). We re-implemented that solver (`oracle.py`); it reproduces all 624
checked VISIR routes node for node.

**Consequence for RL:** with perfect knowledge of the future weather, Dijkstra is already
optimal, so an RL agent cannot beat it there. RL becomes meaningful when the decision
maker does **not** know the future weather. That is the realistic case — a ship knows the
present sea state (and a forecast that degrades with lead time) — and it is the one we
study.

## 2. Formulation: a POMDP with a privileged oracle

**State** s = (v, t, d): current node v, elapsed time t since departure, and departure
date d (which fixes the true future weather W_d).

**Action** a ∈ A(v): the outgoing edges of v that are navigable now
(`time_h[e, j(t)]` finite). Invalid edges are removed by **action masking**.

**Transition** (deterministic, given the true weather):
v′ = head(e), t′ = t + time_h[e, j(t)].

**Reward** r = − co2_t[e, j(t)] / C_ref(d), where C_ref is the CO₂ of the least-distance
route for that departure, so that rewards are comparable across seasons. Reaching the
arrival port ends the episode. A leg cap (e.g. 60 legs) or t > 48 h truncates it with a
penalty.

**Observation** o(s), i.e. what the ship is assumed to know: the *current* weather
snapshot (column j(t) of the weights for **all** edges), and nothing about later columns.
The agent is therefore partially informed. The true process is an MDP over (v, t, W_d),
but the agent sees only (v, t, W_d[:, j(t)]), which makes the problem a **POMDP**. Later
variants can add a noisy forecast window (Section 7).

**Oracle**: time-dependent Dijkstra on the true weights (perfect information). It is the
upper bound and the "expert" whose decisions we imitate. It is *privileged*: it uses
information the agent does not have (asymmetric, or privileged-expert, imitation).

### Features per candidate edge (keeps the policy small and readable)

For each candidate edge e = (v → u), with j = j(t):

| feature | meaning |
|---|---|
| `co2_now = co2_t[e, j]`, `time_now = time_h[e, j]` | cost of the edge under the current weather |
| `ctg_co2(u)` | **cost-to-go**: least CO₂ from u to the port if the current weather persisted. One backward Dijkstra on the reversed graph with weights `co2_t[:, j]` (SciPy, ~6 ms). |
| `est_total = co2_now + ctg_co2(u)` | snapshot estimate of the remaining CO₂ if e is taken |
| `dist_to_go(u)`, bearing change, edge length | geometry (weather independent) |
| global: t, legs so far, CO₂ so far, j | progress, and how stale the snapshot will be |

The policy scores every candidate edge with the same small MLP and takes a masked softmax
over the candidates. Because the network is shared across edges, neither the out-degree
(≤ 48) nor the edge order matters.

## 3. Receding horizon / MPC — yes, and it is the key baseline

**Model predictive control (MPC)**, also called receding-horizon control, works as
follows: at each decision step, optimise the whole remaining trajectory under a *model* of
the future, apply only the first action, observe, and re-optimise. In routing terms: at
every node, recompute the best route to the port with the weather model you have, sail one
edge, and repeat.

With the **persistence model** (future weather = current snapshot), the MPC policy is

  π_MPC(s) = argmin over e ∈ A(v) of `est_total(e)`  (= `co2_now` + `ctg_co2(head(e))`).

This is *certainty-equivalent MPC*: a deterministic forecast is used as if it were true.
It is the natural "smart, non-learning" controller with the same information as the agent.

The methods differ in the information they use and in how often they re-plan:

| method | information used | re-planning | role |
|---|---|---|---|
| least-distance route | none (geometry) | never | lower reference |
| initial-condition plan | snapshot at departure | never (open loop) | already computed |
| **MPC with persistence** | current snapshot | every node (closed loop) | strongest non-learning baseline |
| **RL agent** | current snapshot (same as MPC) | every node | learned correction of MPC |
| oracle | true future weather | — | upper bound |

**Why the agent can beat MPC.** MPC assumes the weather will not change. The RL policy
gets the same snapshot features as MPC, but it is trained on outcomes under the *true*,
evolving weather. It can therefore learn systematic corrections: hedging (staying close to
alternatives while a storm builds), anticipating diurnal or frontal changes from t, j and
the cost structure, and avoiding routes that look cheap now but tend to deteriorate. In
that sense it is a *learned receding-horizon controller*: MPC supplies the structure, and
learning corrects the model error.

**Interpreting results:** if the RL agent does not beat MPC-persistence, it has learned
nothing beyond its input features. The headline metric is therefore the **gap closed**

  G = (C_IC − C_agent) / (C_IC − C_oracle)  (and the same with MPC as the reference),

where 0 means no better than the reference and 1 means as good as perfect information.
(You earlier excluded "replanning at each node" as a *baseline*. It is listed here because
it is exactly the MPC reference; it only needs an evaluation loop and is kept separate.)

## 4. Learning: behaviour cloning, DAgger, then PPO

1. **Behaviour cloning (BC).** For each training departure, walk the oracle's least-CO₂
   route. At every visited state, record the agent's observation o(s) and use the oracle's
   next edge as the label. Train the policy with cross-entropy over the masked candidates.
   This imitates a privileged expert from limited information: the policy learns "what the
   perfect-information captain would do, given only what I can see".
2. **DAgger (dataset aggregation).** BC suffers from *covariate shift*: once the agent
   deviates from the expert, it reaches states the expert never visited. DAgger rolls out
   the current policy, asks the oracle for the best next edge *from the states the agent
   actually reaches* (one time-dependent Dijkstra from (v, t)), adds those labels, and
   retrains. A few rounds usually suffice.
3. **PPO fine-tuning** (proximal policy optimisation: clipped surrogate objective,
   generalised advantage estimation, value baseline). It starts from the BC/DAgger policy
   and directly optimises the true objective, episode CO₂ under the true weather. Action
   masking sets the logits of non-navigable edges to −∞.

BC/DAgger alone is already a strong, cheap learner. PPO is what makes it *reinforcement*
learning, and it can exceed the imitation target, because the expert's decisions are not
always the best choice for an agent that cannot see the future.

## 5. Data and evaluation protocol

* Episodes: 365 departures × 2 directions = 730 (χ = 0.7, Fcu-wa).
* **Split by whole ISO weeks** (seeded random assignment, about 70 / 15 / 15 % for train /
  validation / test). Weather is correlated over several days, so a day-by-day random split
  would leak information; week blocks avoid that while keeping every season in all splits.
* Metrics on the test weeks, per direction:
  * mean CO₂, and mean gap closed vs IC and vs MPC;
  * share of departures better or worse than MPC;
  * worst cases;
  * time, as a secondary metric;
  * success rate (reaching the port within the leg cap).
* Everything is evaluated with the same transition rule as VISIR's `trackMetrics`
  (validated to ≤ 6e-7).

## 6. Code layout (readable, small modules; `data/rl_adapted/rl/`)

| file | content |
|---|---|
| `DESIGN.md` | this document |
| `env.py` | `RoutingEnv` (Gymnasium API): reset(departure, direction), step(edge), masks, rewards |
| `features.py` | snapshot cost-to-go (SciPy backward Dijkstra) and the per-edge feature table |
| `policies.py` | distance, initial-condition, re-plan-when-blocked, MPC-persistence and oracle controllers on the same env |
| `model.py` | edge-scoring MLP with masked softmax and value head (PyTorch) |
| `train_bc.py` | behaviour cloning + DAgger |
| `train_ppo.py` | PPO fine-tuning |
| `evaluate.py` | runs all controllers on a split; produces tables and figures |
| `splits.py` | week-block split |
| `config.yaml`, `config_sailboat.yaml` | one file per experiment (ferry is the default; `--config config_sailboat.yaml` selects the sailboat): data set, objective (CO₂ or time), ports, baseline to beat, episode limits, output directory |
| `common.py` | thread settings, paths, config loading, name of the cost being minimised (imported first by every script) |
| `test_env.py` | consistency test: stored routes replayed in the env reproduce cost and time (and infeasible routes are found blocked) |
| `run_controllers.py` | runs distance / IC / MPC / oracle on all voyages (`runs/controllers.parquet`) |
| `plot_vs_plan.py` | savings of every method relative to the baseline to beat (figure + table) |
| `evaluation.py` | parallel rollouts of a network, gap-closed metrics, checkpoint I/O |
| `run_visibility_sweep.py`, `visibility_summary.py`, `test_visibility.py` | Section 12: controllers over a grid of visibilities; tables and figure; consistency test of the believed weather map |
| `tune_trust.py`, `run_visibility_training.sh`, `run_visibility_ppo_series.sh` | Section 12: line search of the trust in the plan; line search + PPO (or imitation) + test at given visibilities; the series that was run |
| `forecast.py`, `run_forecast_sweep.py`, `forecast_summary.py`, `test_forecast.py` | Section 13: the forecast with timing error and the compiled planner on it; MPC on the forecast over a grid of noise levels; tables and figure; consistency test |
| `run_forecast_training.sh`, `run_forecast_series.sh` | Section 13: line search of the trust in the forecast + PPO + test at given noise levels; the whole series |
| `report/` | interactive results page: `export_traces.py` (decision-by-decision traces of a few test voyages), `build_report.py` (reads all result files and writes one self-contained `visir_rl_report.html`), `template.html` / `report.css` / `report.js` (text, layout, charts and route player), `test_page.js` (automated check of the page) |

Dependencies: a separate environment `visir-rl` (PyTorch CPU, Gymnasium, NumPy/SciPy/
pandas; Numba for Section 13), so that the pinned VISIR environment stays untouched. Readability takes priority
over speed; the data loader stays the simple one (`rl_data.py`), and speed-ups are deferred.

## 7. Possible extensions (not in the first version)

* A noisy forecast window instead of the bare snapshot (forecast error growing with lead time).
* Engine load per leg as part of the action, with an arrival deadline (constrained
  routing, analogous to RT-RELiQ). The oracle then needs a resource-constrained
  shortest-path solver.
* Other χ values and the `Fwa` forcing as extra training data (more episodes, same dynamics).

## 8. Results (ferry, χ = 0.7, Fcu-wa; first version, Nov 2026)

### Changes made during implementation (and why)

* **Action mask = physics only.** An edge is masked only if it cannot be sailed now (non-finite
  time/CO₂ in the current column). Whether the port is reachable from the edge's head under the
  current snapshot is a 0/1 *feature* (`head_reachable`), because the oracle may legitimately use
  edges that reopen later. Unreachable cost-to-go values are capped at 5 × the reference.
* **No look-ahead in normalisation.** Rewards and features are scaled by the snapshot CO₂/time/
  distance estimate *at departure*, not by any quantity computed with the true future weather.
* **Residual policy on top of MPC** (Silver et al. 2018; Johannink et al. 2019):
  logit(e) = network(features(e)) − β · est_excess_cost(e), with the network's last layer initialised
  to zero. The untrained network is therefore exactly MPC (verified: identical decisions on all 112
  validation voyages), and learning only has to find corrections.
* **PPO starts from MPC, not from BC.** BC/DAgger ended below MPC on validation (below), so PPO was
  initialised with the pure MPC policy (β₀ = 2,000, which gives a sampling entropy of ~0.4 nats).

### Numbers (held-out test weeks: 55 departures × 2 directions = 110 voyages)

| method | extra CO₂ vs oracle | gap closed vs departure-time plan | gap closed vs MPC [95 % CI] | better / worse than MPC |
|---|---|---|---|---|
| least distance | 1.43 % | −0.54 | −3.90 | 7 % / 93 % |
| departure-time plan (open loop) | 0.93 % | 0 | −2.17 | 15 % / 81 % |
| **MPC with persistence** | **0.30 %** | **0.68** | 0 | — |
| imitation (BC, best validation round) | 0.31 % | 0.67 | −0.04 [−0.17, 0.06] | 17 % / 20 % |
| **PPO (best validation checkpoint)** | **0.30 %** | **0.68** | −0.0001 [−0.004, 0.003] | 1 % / 1 % |
| oracle (perfect information) | 0 | 1 | 1 | 89 % / 0 % |

All methods reach the port on every voyage. On all 730 voyages of the year, MPC closes 61 %
(Toulon → Porto Torres) and 66 % (Porto Torres → Toulon) of the gap between the departure-time
plan and the oracle.

### Savings against the baseline to beat (departure-time plan)

The baseline to beat is the **departure-time plan**: Dijkstra on the weather known at departure,
followed without re-planning. The oracle is the realistic upper bound, not a target.
Per voyage, saving = (CO₂_plan − CO₂_method) / CO₂_plan (`plot_vs_plan.py` → `runs/savings_vs_departure_plan.csv`).

| voyages | method | mean saving vs plan [95 % CI] | median | better / worse than plan | t CO₂ saved |
|---|---|---|---|---|---|
| test (110) | PPO | 0.61 % [0.40, 0.86] | 0.23 % | 81 % / 16 % | 8.7 |
| test (110) | MPC (persistence) | 0.61 % [0.40, 0.86] | 0.23 % | 81 % / 15 % | 8.7 |
| test (110) | imitation (BC) | 0.60 % | 0.24 % | 80 % / 16 % | 8.6 |
| test (110) | oracle (upper bound) | 0.90 % [0.65, 1.20] | 0.46 % | 98 % / 0 % | 12.8 |
| test (110) | least distance | −0.50 % | −0.31 % | 29 % / 71 % | −6.9 |
| year (730) | MPC (persistence) | 0.95 % [0.70, 1.19] | 0.31 % | 88 % / 11 % | 111.8 |
| year (730) | oracle (upper bound) | 1.48 % [1.23, 1.76] | 0.52 % | 99 % / 0 % | 172.2 |

PPO therefore beats the baseline clearly (CI excludes 0) and recovers ~68 % of the achievable saving on
the test weeks (65 % for MPC over the whole year). Savings are heavy-tailed: a few rough-weather departures
give most of the tonnes saved (maximum single-voyage saving 8.7 % on test, 27.8 % over the year).

### Interpretation

1. **Closed-loop re-planning is what matters.** Re-planning at every node on the current weather
   (certainty-equivalent MPC) recovers about two thirds of the value of perfect information. The
   remaining room is small: 0.3 % CO₂ on average.
2. **Imitating the privileged oracle does not help.** On validation states MPC already picks the
   oracle's edge 82.9 % of the time, and the BC network agrees equally often (82.9 %). The oracle's
   remaining decisions depend on future weather that is not in the observation, so identical-looking
   states carry conflicting labels; DAgger, which adds more such labels, made it worse
   (validation gap closed vs MPC −0.07 after BC, −0.14 … −0.23 after DAgger rounds).
3. **PPO converges to MPC.** Two runs (learning rate 1e-4 / 150 iterations, 1e-3 / 200 iterations)
   never improved on MPC by more than +0.0008 on validation; larger steps produced occasional
   clearly worse policies (down to −0.07). In both runs PPO *increased* β (2,000 → 2,070 / 2,930), i.e.
   it learned to follow MPC more sharply. With only the current-weather snapshot as information,
   MPC appears to be (close to) the best achievable policy for this route and these 254 training
   departures.
4. **Where RL could add value** (Section 7): richer information (a forecast window — then the
   agent can learn how much to trust it), decisions MPC does not make (engine load per leg with an
   arrival deadline), or longer/more weather-exposed routes (the sailboat case) where the
   persistence error is larger.

Figures: `runs/` → results summary (`test_summary.csv`), and the figures saved with the report
(gap closed per method; learning curves; example voyage 26 Jul 2022, Porto Torres → Toulon,
where MPC and PPO take the same route, 14.6 t CO₂, vs 16.0 t for the departure-time plan and
14.3 t for the oracle).

## 9. How to reproduce

```bash
cd /home/rafael/Projects/VISIR-Project
PY=/home/rafael/.claude-science/conda/envs/visir-rl/bin/python      # PyTorch CPU, gymnasium, scipy, pandas
C=""                                   # ferry (config.yaml); for the sailboat: C="--config config_sailboat.yaml"
$PY data/rl_adapted/rl/splits.py $C                                    # week-block split -> splits.csv
$PY data/rl_adapted/rl/test_env.py $C --cases 20                       # env consistency test
$PY data/rl_adapted/rl/run_controllers.py $C --workers 3               # distance / plan / MPC / oracle (ferry ~6 min, sailboat ~12 min)
$PY data/rl_adapted/rl/train_bc.py $C --rounds 4 --workers 3           # BC + DAgger (ferry ~15 min, sailboat ~75 min)
$PY data/rl_adapted/rl/train_ppo.py $C --init mpc --lr 1e-3 --iterations 200 --out ppo_lr1e-3.pt   # (ferry ~22 min, sailboat ~100 min)
$PY data/rl_adapted/rl/evaluate.py $C --ppo-checkpoint ppo_lr1e-3.pt   # held-out test evaluation
$PY data/rl_adapted/rl/plot_vs_plan.py $C                              # savings vs the baseline to beat
```
Outputs go to `runs/` (ferry) or `runs_sailboat/` (sailboat). Each script sets one computational thread per
process and `KMP_AFFINITY=disabled` (see `common.py`). The sailboat additionally needs its baseline table once:
`python data/rl_adapted/run_baselines.py --graph-dir data/rl_adapted/Aegean_nu05_inv015_T06 --workers 3`
(VISIR environment, ~50 min), and `python data/rl_adapted/check_weight_files.py --graph-dir ...` checks every weight file.

## 10. Sailboat (First 36.7, Monemvasia ⇄ Marmaris; Nov 2026)

The same pipeline, run with `--config config_sailboat.yaml`. Only what differs from the ferry is described here.

### Set-up

* **Data.** Aegean graph (2,874 nodes, 156,162 edges, up to 80 outgoing edges per node), weight set
  `unige_First_367__P000__Fcu-wi-le` (currents + wind + leeway), 365 departures at 03:00 UTC, both directions.
  Weights cover 60 h in 30-minute columns. All 1,460 exported files (four forcing sets) were checked
  one by one (`check_weight_files.py`): complete, consistent, and bit-identical between consecutive
  departures at equal valid times.
* **Objective: sailing time.** A sailboat emits no CO₂, so "cost" is hours (`objective: time`).
  Reward = −(time on the edge) / (snapshot time estimate at departure).
* **Blocked edges.** Between 16 % and 36 % of all (edge, time) entries are not navigable: the boat
  cannot sail that heading in that wind (too close to the wind, or no wind). The action mask removes
  them; if no edge is navigable at the current node the episode ends ("stuck"; VISIR has no waiting).
* **Oracle.** VISIR's time-dependent Dijkstra, re-implemented and checked against 110 VISIR routes
  (identical node sequences) and against Table 11 of the paper (23 of 24 cells; the remaining one, 276
  vs 275 failed least-distance routes, is also what the paper's own published routes give).
  It is exact only when leaving later never means arriving earlier (FIFO). The sailboat weights
  occasionally violate this: on 1 of 724 voyages MPC is 0.12 h faster than the "oracle". Read
  "oracle" as "VISIR with perfect information", a practical upper bound.

### The baseline to beat needs one change

The plan computed on the departure weather and followed without re-planning (the ferry's baseline)
usually cannot be completed by the sailboat: the wind turns and the next planned edge is no longer
navigable. Over the year it reaches the port on 159 of 730 voyages (21.8 %); the least-distance route
on 137 (18.8 %). The oracle finds a route on 724 (on the other 6 the boat cannot leave the port).

The baseline is therefore `replan_when_blocked` (`policies.ReplanWhenBlockedPolicy`): **follow the
departure-time plan; only when its next edge cannot be sailed, plan again from the current node on
the current weather, and continue.** This is event-triggered re-planning: it uses new information
only when forced to. On the 159 voyages where the strict plan can be completed it is exactly that
plan. It reaches the port on all 724 solvable voyages. MPC, by contrast, re-plans at every node.

Failed voyages have no time. Means and savings below use voyages that arrive; pooled "gap closed"
values count a failure as 3 × the departure estimate (`evaluation.cost_with_failures`).

### Controllers over the whole year (724 solvable voyages)

| method | reaches port | mean time | above oracle | saving vs baseline [95 % CI] |
|---|---|---|---|---|
| least distance | 137 / 730 | — | — | — |
| departure-time plan, never re-planned | 159 / 730 | — | — | — |
| **baseline: plan re-planned when blocked** | 724 / 730 | 43.9 h | 8.9 % | 0 |
| **MPC with persistence** | 724 / 730 | 42.2 h | 4.7 % | 3.6 % [3.3, 4.0] |
| oracle | 724 / 730 | 40.2 h | 0 | 7.8 % [7.3, 8.2] |

MPC is faster than the baseline on 84 % of voyages and slower on 16 %; over the year it saves 1,262 h
of the 2,721 h that the oracle would save. Unlike the ferry (MPC within 0.3 % of the oracle),
**MPC leaves a 4.7 % gap to the oracle**: there is room for learning.

### Learning

Same settings as the ferry (residual network on the MPC prior, 254 / 56 / 55 departures by ISO week).

| imitation round | states | validation gap closed vs MPC | better / worse than MPC |
|---|---|---|---|
| 0 (behaviour cloning) | 20,514 | −0.370 | 22 % / 78 % |
| 1 (DAgger) | 50,635 | −0.126 | 24 % / 74 % |
| 2 | 75,760 | −0.037 | 44 % / 50 % |
| 3 | 97,735 | −0.031 | 41 % / 54 % |
| 4 | 120,293 | **+0.027** | 46 % / 47 % |

* **DAgger works here.** Cloning the oracle's own routes is clearly worse than MPC; relabelling the
  states the network actually reaches improves every round, and round 4 is the first (slightly)
  above MPC. The curve had not flattened after 4 rounds. On validation states along the oracle's
  routes, MPC picks the oracle's edge in 70.2 % of 4,411 decisions and the imitation network in 72.9 %
  (ferry: 82.9 % for both).
* **PPO from the MPC initialisation** (β₀ = 2,000, sampling entropy ≈ 0.38 nats): learning rate 1e-4
  leaves the policy at MPC for 130 iterations (best +0.007 at iteration 150); 1e-3 reaches +0.009 at
  iteration 20 and then degrades (−0.04 … −0.10). Selected by validation: 1e-3, iteration 20.
* **PPO from the imitation network** (the originally planned BC → PPO; learning rate 1e-4, 150
  iterations): never improved on its starting point (validation between −0.108 and −0.005 after the
  start; the kept checkpoint is the imitation network itself).

### Held-out test weeks (110 voyages; every closed-loop method reaches the port on all of them)

| method | mean time | above oracle | saving vs baseline [95 % CI] | gap closed vs baseline [95 % CI] | gap closed vs MPC [95 % CI] |
|---|---|---|---|---|---|
| baseline: plan re-planned when blocked | 42.70 h | 7.04 % | 0 | 0 | −0.79 [−1.10, −0.51] |
| MPC with persistence | 41.38 h | 3.88 % | 2.74 % [1.93, 3.58] | 0.44 [0.34, 0.53] | 0 |
| PPO (best validation checkpoint) | 41.39 h | 3.89 % | 2.74 % [1.93, 3.57] | 0.44 [0.33, 0.53] | −0.002 [−0.007, 0.000] |
| **imitation (BC + 4 DAgger rounds)** | **41.21 h** | **3.47 %** | **3.12 % [2.35, 3.93]** | **0.50 [0.41, 0.57]** | **+0.10 [−0.001, 0.21]** |
| oracle | 39.72 h | 0 | 6.25 % [5.33, 7.26] | 1 | 1 |

The strict departure-time plan arrives on 27 of these 110 voyages, the least-distance route on 20.
By direction, the saving against the baseline is larger eastbound (Monemvasia → Marmaris: MPC 4.1 %,
imitation 4.3 %, oracle 7.7 %) than westbound (1.4 %, 1.9 %, 4.8 %).

### Interpretation

1. **Every closed-loop method beats the baseline clearly**: 2.7 % (MPC, PPO) to 3.1 % (imitation) less
   sailing time, of the 6.3 % that perfect information would give.
2. **Imitation is the best learned policy and the only one ahead of MPC**, by 0.17 h per voyage on
   average (faster on 55, slower on 41, equal on 14 of 110). The evidence is suggestive, not firm: the
   bootstrap interval of the gap closed vs MPC just reaches zero, a paired t-test gives p = 0.07 and a
   Wilcoxon signed-rank test p = 0.02.
3. **PPO again adds nothing**: from MPC it stays at MPC, from the imitation network it gets worse.
   With about 1,800 sampled steps per iteration and an outcome that depends on unseen future wind,
   the policy-gradient signal is too noisy to find the small corrections that DAgger's direct labels provide.
4. **Why the sailboat differs from the ferry.** The ferry's costs change smoothly with the weather, so
   a persistence forecast is almost as good as the truth. For the sailboat a wind shift opens and
   closes edges, and the oracle's choice differs from MPC's in 30 % of decisions; some of that is
   predictable from what the agent sees (time since departure, where the open edges are).
5. **Next steps.** More DAgger rounds (the validation curve was still rising); a second seed and the
   other three forcing sets as extra training data to tighten the comparison with MPC; a forecast
   window in the observation (Section 7).

## 11. Interactive results page

`report/visir_rl_report.html` is a single file that opens in any browser without an internet connection: results
tables, the theory of Sections 1-5 written for an optimal-control audience, interactive charts, the visibility
and forecast experiments (Sections 12 and 13 here; Sections 4 and 5 of the page), and a route
player that steps through test voyages and shows, at every node, the candidate edges, MPC's estimate, the
oracle's choice and the networks' probabilities. All numbers on the page are read from the result files.

```bash
PY=/home/rafael/.claude-science/conda/envs/visir-rl/bin/python
$PY data/rl_adapted/rl/report/export_traces.py                                 # ferry traces    (~2 min)
$PY data/rl_adapted/rl/report/export_traces.py --config config_sailboat.yaml   # sailboat traces (~3 min)
$PY data/rl_adapted/rl/report/build_report.py                                  # -> report/visir_rl_report.html
```
The page and the trace files are generated outputs and are ignored by git (`git add -f` the page to share it).

## 12. Visibility: how far the ship sees the weather (Nov 30 2026)

Sections 1-11 assume the ship sees the current weather on the whole graph. `--visibility v` (0..1; config key
`visibility`, default 1) makes that range a parameter, on every script.

### Model

* The ship sees the **current** weather on every edge whose tail node is within `v x span` of its position, where
  `span` is the largest great-circle distance between two graph nodes (ferry graph 386 nm, sailboat graph 309 nm).
  `v = 1`: everywhere (the previous setting). `v = 0`: only the edges leaving its own node.
* Outside that range it keeps the **last weather it knew**: the departure weather, overwritten wherever the ship has
  since been in range. This believed map (`SnapshotFeatures.believed_cost`) replaces "the current snapshot" in every
  feature; the cost-to-go tables are recomputed at every node (one or two backward Dijkstras, about 10 ms each).
* Unchanged: the true transition and cost, the oracle, the candidate edges' own current cost and the action mask, and
  the ferry's baseline (open-loop departure plan). The sailboat's baseline re-plans, when blocked, on the believed map.
* The alternative "beyond the range the ship knows only geometry" was not implemented.
* Results of `v < 1` go to `<output_dir>/visibility_<v>/`; `splits.csv` and the sweep stay in the base directory.
* `test_visibility.py` checks the believed map against an independent reconstruction (haversine distances, a
  "last seen column" per edge) and the new feature against the baseline controller. It found one bug during
  development: by rounding, the ship's own node was sometimes outside a range of exactly 0.

### What was added to the learning side, and why

1. **Feature 14, `plan_excess_cost`**: `est_excess_cost` computed with the weather of the ship's plan instead of the
   believed weather. The plan is the baseline's: made on the departure weather, and made again on the believed map
   only when its preferred edge cannot be sailed (never for the ferry). 0 marks the baseline's edge. Old 13-feature
   checkpoints are loaded with zero weights on it (`model.load_weights`), which reproduces their results exactly.
2. **Trust in the plan, `plan_trust` = alpha in [0, 1]**: the prior of the policy is
   `-beta * [(1 - alpha) * est_excess_cost + alpha * plan_excess_cost]`; alpha = 0 is MPC, alpha = 1 is the baseline
   plan. Kept in [0, 1] by projection after each gradient step. Old checkpoints have alpha = 0.
3. **Line search (`tune_trust.py`)**: alpha in {0, 0.25, 0.5, 0.75, 1} is sailed on the validation weeks with the
   untrained network; the best is saved as `blend.pt` (method "blend") and is the start of PPO.
4. **PPO changes (`train_ppo.py`)**. The first PPO never left MPC, at any visibility. Its critic, learned from scratch,
   was wrong by several per cent of a voyage's cost (value loss 0.006-0.056 in reward units in the first iterations
   at v = 0, 0.0012 at the end of the ferry's 200-iteration run), while two reasonable edges differ by about 0.1 %.
   Now (a) the critic is `V = network - min_e est_total_cost(e)`, i.e. it starts from MPC's own estimate and explains
   about 98 % of the return variance from the first iteration (minimum 90 %); (b) every loaded departure is sailed
   `--rollouts-per-direction 4` times (about 3,000 decisions per iteration); (c) alpha has its own learning rate
   (`--trust-lr 1e-2`); (d) training starts from `blend.pt`.
   Started from MPC instead (ferry, v = 0, 20-40 iterations, beta 500 or 2000), PPO improved on MPC by a validation gap
   closed of about 0.09-0.10 but moved alpha only to 0.1-0.2 and stayed below the plan.
5. Imitation (BC + DAgger) was not run at limited visibility (user decision: MPC and PPO first, imitation optional).
   `run_visibility_training.sh <config> imitation <v...>` runs it if wanted.

### Whole year, non-learning controllers (`run_visibility_sweep.py`, 730 voyages per vessel)

Ferry (baseline = departure plan, never re-planned):

| visibility | MPC reaches port | MPC above oracle | baseline above oracle | MPC saving vs baseline [95 %] | MPC legs per voyage |
|---|---|---|---|---|---|
| 0 | 99.7 % | 2.09 % | 1.58 % | -0.50 % [-0.65, -0.35] | 18.3 |
| 0.02 | 100.0 % | 1.53 % | 1.67 % | +0.08 % [-0.05, 0.23] | 18.2 |
| 0.05 | 100.0 % | 0.99 % | 1.67 % | +0.60 % [0.43, 0.77] | 16.3 |
| 0.1 | 100.0 % | 0.69 % | 1.67 % | +0.87 % [0.69, 1.06] | 15.8 |
| 0.2 | 100.0 % | 0.66 % | 1.67 % | +0.90 % [0.65, 1.12] | 15.7 |
| 0.35 | 100.0 % | 0.61 % | 1.67 % | +0.93 % [0.68, 1.17] | 15.8 |
| 0.5 | 100.0 % | 0.59 % | 1.67 % | +0.95 % [0.70, 1.19] | 15.8 |
| 0.75 | 100.0 % | 0.59 % | 1.67 % | +0.95 % [0.70, 1.19] | 15.8 |
| 1 | 100.0 % | 0.59 % | 1.67 % | +0.95 % [0.70, 1.19] | 15.8 |

Sailboat (724 voyages with a route; baseline = plan re-planned when blocked):

| visibility | MPC reaches port | MPC above oracle | baseline above oracle | MPC saving vs baseline [95 %] | MPC legs per voyage |
|---|---|---|---|---|---|
| 0 | 99.0 % | 14.38 % | 13.05 % | -1.36 % [-1.95, -0.83] | 50.6 |
| 0.02 | 99.9 % | 9.31 % | 10.70 % | +1.08 % [0.71, 1.45] | 51.0 |
| 0.05 | 99.9 % | 6.57 % | 9.82 % | +2.75 % [2.41, 3.10] | 41.2 |
| 0.1 | 99.9 % | 5.29 % | 9.49 % | +3.61 % [3.28, 3.94] | 39.9 |
| 0.2 | 99.9 % | 4.98 % | 9.37 % | +3.78 % [3.43, 4.12] | 40.2 |
| 0.35 | 99.9 % | 4.75 % | 9.06 % | +3.72 % [3.37, 4.06] | 40.6 |
| 0.5 | 99.9 % | 4.70 % | 9.06 % | +3.77 % [3.40, 4.11] | 40.4 |
| 0.75 | 100.0 % | 4.66 % | 8.86 % | +3.62 % [3.26, 3.97] | 40.2 |
| 1 | 100.0 % | 4.66 % | 8.85 % | +3.62 % [3.25, 3.97] | 40.2 |

The first full sailboat sweep stopped making progress after all files had been read (cause not found); the script now
stores each finished departure in `visibility_sweep_parts/`, prints progress, and stops with a message if no departure
finishes for 15 minutes, so a run can simply be started again.

### Test weeks (110 voyages), all methods

"Ahead of MPC" = mean over voyages of 100 x (cost_MPC - cost) / cost_oracle. Intervals: bootstrap over departure days.

Ferry:

| visibility | method | reaches port | above oracle | saving vs baseline [95 %] | ahead of MPC, points [95 %] | PPO ahead of blend [95 %] |
|---|---|---|---|---|---|---|
| 0 | baseline (plan) | 100.0 % | 0.93 % | 0 | +0.55 [0.35, 0.75] |  |
| 0 | MPC | 100.0 % | 1.48 % | -0.53 % [-0.74, -0.35] | 0 |  |
| 0 | blend | 100.0 % | 1.02 % | -0.09 % [-0.17, -0.01] | +0.45 [0.31, 0.62] |  |
| 0 | PPO | 100.0 % | 0.99 % | -0.05 % [-0.11, -0.01] | +0.49 [0.30, 0.70] | +0.04 [-0.06, 0.13] |
| 0.02 | baseline (plan) | 100.0 % | 0.93 % | 0 | +0.24 [0.06, 0.42] |  |
| 0.02 | MPC | 100.0 % | 1.17 % | -0.24 % [-0.42, -0.07] | 0 |  |
| 0.02 | blend | 100.0 % | 1.00 % | -0.07 % [-0.17, 0.04] | +0.17 [0.03, 0.29] |  |
| 0.02 | PPO | 100.0 % | 0.94 % | -0.01 % [-0.11, 0.09] | +0.23 [0.12, 0.34] | +0.06 [-0.00, 0.13] |
| 0.05 | baseline (plan) | 100.0 % | 0.93 % | 0 | -0.34 [-0.52, -0.19] |  |
| 0.05 | MPC | 100.0 % | 0.59 % | +0.32 % [0.18, 0.49] | 0 |  |
| 0.05 | blend | 100.0 % | 0.59 % | +0.33 % [0.20, 0.50] | +0.01 [-0.06, 0.07] |  |
| 0.05 | PPO | 100.0 % | 0.58 % | +0.33 % [0.19, 0.51] | +0.01 [-0.05, 0.06] | +0.00 [-0.02, 0.03] |
| 0.1 | baseline (plan) | 100.0 % | 0.93 % | 0 | -0.56 [-0.85, -0.34] |  |
| 0.1 | MPC | 100.0 % | 0.37 % | +0.54 % [0.33, 0.80] | 0 |  |
| 0.1 | blend | 100.0 % | 0.37 % | +0.54 % [0.33, 0.80] | +0.00 [0.00, 0.00] |  |
| 0.1 | PPO | 100.0 % | 0.37 % | +0.54 % [0.33, 0.80] | +0.00 [0.00, 0.00] | +0.00 [0.00, 0.00] |
| 1 | baseline (plan) | 100.0 % | 0.93 % | 0 | -0.63 [-0.91, -0.40] |  |
| 1 | MPC | 100.0 % | 0.30 % | +0.61 % [0.39, 0.86] | 0 |  |
| 1 | PPO | 100.0 % | 0.30 % | +0.61 % [0.39, 0.86] | -0.00 [-0.00, 0.00] |  |
| 1 | imitation | 100.0 % | 0.31 % | +0.60 % [0.39, 0.85] | -0.01 [-0.04, 0.02] |  |

Sailboat:

| visibility | method | reaches port | above oracle | saving vs baseline [95 %] | ahead of MPC, points [95 %] | PPO ahead of blend [95 %] |
|---|---|---|---|---|---|---|
| 0 | baseline (plan) | 99.1 % | 9.48 % | 0 | +1.18 [0.01, 2.34] |  |
| 0 | MPC | 100.0 % | 10.65 % | -1.10 % [-2.00, -0.15] | 0 |  |
| 0 | blend | 99.1 % | 9.59 % | -0.11 % [-0.69, 0.47] | +1.06 [0.20, 1.90] |  |
| 0 | PPO | 99.1 % | 9.49 % | -0.01 % [-0.48, 0.49] | +1.16 [0.11, 2.14] | +0.10 [-0.42, 0.67] |
| 0.02 | baseline (plan) | 100.0 % | 8.35 % | 0 | -1.09 [-1.85, -0.31] |  |
| 0.02 | MPC | 100.0 % | 7.26 % | +0.91 % [0.23, 1.57] | 0 |  |
| 0.02 | blend | 100.0 % | 7.26 % | +0.91 % [0.23, 1.57] | +0.00 [0.00, 0.00] |  |
| 0.02 | PPO | 100.0 % | 7.26 % | +0.91 % [0.23, 1.57] | +0.00 [0.00, 0.00] | +0.00 [0.00, 0.00] |
| 0.05 | baseline (plan) | 100.0 % | 7.96 % | 0 | -3.27 [-4.37, -2.30] |  |
| 0.05 | MPC | 100.0 % | 4.68 % | +2.75 % [2.05, 3.50] | 0 |  |
| 0.05 | blend | 100.0 % | 4.68 % | +2.75 % [2.05, 3.50] | +0.00 [0.00, 0.00] |  |
| 0.05 | PPO | 100.0 % | 4.68 % | +2.75 % [2.05, 3.50] | +0.00 [0.00, 0.00] | +0.00 [0.00, 0.00] |
| 1 | baseline (plan) | 100.0 % | 7.04 % | 0 | -3.16 [-4.21, -2.13] |  |
| 1 | MPC | 100.0 % | 3.88 % | +2.74 % [1.89, 3.57] | 0 |  |
| 1 | PPO | 100.0 % | 3.89 % | +2.74 % [1.88, 3.56] | -0.01 [-0.02, 0.00] |  |
| 1 | imitation | 100.0 % | 3.47 % | +3.12 % [2.34, 3.89] | +0.40 [-0.01, 0.83] |  |

Trust in the plan, line search -> after PPO. Ferry: 0: 0.75 -> 0.94 (PPO iteration 25); 0.02: 0.50 -> 0.48 (PPO iteration 25); 0.05: 0.25 -> 0.17 (PPO iteration 30); 0.1: 0.00 -> 0.00 (PPO iteration 0).
Sailboat: 0: 0.75 -> 0.87 (PPO iteration 20); 0.02: 0.00 -> 0.00 (PPO iteration 0); 0.05: 0.00 -> 0.00 (PPO iteration 0). "PPO iteration 0" means that no later iteration was better on the
validation weeks, so the kept checkpoint is the starting point (blend = MPC when alpha = 0).

### Reading

* **MPC needs to see roughly 15-40 nm.** Nearly all of its saving is there once the range is about a tenth of the
  graph. With less it deteriorates, and with v = 0 it is worse than the baseline on both vessels.
* **Why**: MPC is certainty-equivalent on a patchwork map. An edge is rated by (fresh cost of the edge) + (old
  cost-to-go from its end); the two parts are not comparable, so the ranking reflects the age of the information.
  Consistent with this, MPC sails more and shorter legs at v = 0 (tables above). The departure plan is consistent
  with itself because all its numbers are equally old.
* **Learned trust tracks visibility**: high at v = 0, intermediate at v = 0.02 (ferry), zero from v = 0.05 (ferry
  0.25 -> 0.17 with no measurable effect) and from v = 0.02 (sailboat).
* **Where the learned methods pay off**: only below that threshold, and against MPC, not against the plan. At v = 0
  the plan stays the best method (ferry: PPO is 0.05 % behind it, interval excludes zero; sailboat: level). At
  v = 0.02 (ferry) PPO is level with the plan and ahead of MPC.
* **What PPO's gradient training adds to the line search** is positive but not distinguishable from zero in any
  setting (last column of the test tables).
* Caveats: one training run per setting (PPO runs are not bit-reproducible: the order in which worker results
  arrive changes the minibatches); 20-30 PPO iterations; the sailboat's baseline, blend and PPO each fail to finish
  one of 110 test voyages at v = 0 (MPC finishes all), and averages are over voyages that every method completes.

### How to reproduce

```bash
PY=/home/rafael/.claude-science/conda/envs/visir-rl/bin/python
$PY data/rl_adapted/rl/test_visibility.py [--config config_sailboat.yaml]                 # consistency test
$PY data/rl_adapted/rl/run_visibility_sweep.py [--config config_sailboat.yaml] --workers 3  # ferry ~13 min, sailboat ~45 min
PYTHON=$PY data/rl_adapted/rl/run_visibility_ppo_series.sh                               # line search + PPO + test, ~2.5 h, restart-safe
$PY data/rl_adapted/rl/visibility_summary.py [--config config_sailboat.yaml]              # visibility_year.csv, visibility_test.csv, fig_visibility.png
for v in 0 0.02 0.05 0.1; do $PY data/rl_adapted/rl/report/export_traces.py --visibility $v; done                               # ferry
for v in 0 0.02 0.05;     do $PY data/rl_adapted/rl/report/export_traces.py --config config_sailboat.yaml --visibility $v; done  # sailboat
$PY data/rl_adapted/rl/report/build_report.py                                             # page with Section 4 (visibility) and the player's visibility selector
```

## 13. A forecast with noise: which controller copes with an unreliable forecast (Dec 1 2026)

Visibility is 1 here (the ship sees the current weather everywhere). In addition it receives a forecast, and the
forecast's error is the parameter: `--forecast-noise sigma` on every script (config key `forecast_noise`; not set =
no forecast, the setting of Sections 1-12). Results go to `<output_dir>/forecast_<sigma>/`.

### Model (`forecast.py`)

* The forecast shows **real weather at the wrong time**. For the edge `e` and the weather column `j` (30 min steps),
  with `now` the current column:

      forecast[e, j] = truth[e, now + (j - now) * (1 + sigma * eps(e))]      (rounded, kept inside the record)

  `eps` is a smooth random field over the sea with mean 0 and variance 1: sqrt(1/2) x one standard normal value for
  the whole basin + sqrt(1/2) x six plane waves with wavelengths 0.5-2 x the graph's span, random directions and
  phases. Neighbouring edges therefore have almost the same error. The field is redrawn every 6 hours
  (`forecast_refresh_h`), as if a new forecast were issued, with a seed made from departure, port and issue time, so
  that every method and every sigma sees the same fields; sigma only scales them.
* The forecast agrees with what the ship sees now, and its timing error grows in proportion to the lead time.
  sigma = 0: the true future. sigma = 0.25: a 10-hour forecast is typically 2.5 h early or late. sigma = 1: the typical
  error equals the lead time. Where `1 + sigma * eps < 0` (a growing part of the sea from about sigma = 2) the
  forecast shows past weather as the future. Columns before the departure or after the end of the record are
  replaced by the first or last column.
* Unchanged: the true costs, the oracle, the baseline and MPC with persistence (none of them uses the forecast).
* Design choices made on the way. (a) The forecast is anchored at the current time, not at its issue time, so it
  never contradicts the weather the ship sees. (b) The error is not clamped at "no change": with the clamped version `max(0, 1 + sigma * eps)` the ferry's MPC on
  the forecast stayed well ahead of MPC with persistence up to sigma = 4 on a 62-voyage subset, so the forecast never
  became unreliable enough to matter. (c) Two
  planners were tried and dropped (a time-expanded backward cost-to-go table, with and without interpolation): 1.7-1.9 %
  above the oracle for the sailboat at sigma = 0, and slow.

### What was added

1. **MPC on the forecast** (`policies.MPCForecastPolicy`, method `mpc_forecast`): at every node, the least-cost route
   to the port on the forecast, and its first edge. The search is the oracle's time-dependent Dijkstra
   (`oracle.tdep_dijkstra`, same rules) compiled with **Numba** (new dependency of `visir-rl`; about 1 ms per plan
   instead of about 70 ms). With sigma = 0 its first edge equals the oracle's at every decision checked (96 ferry, 216
   sailboat decisions; `test_forecast.py`).
2. **Feature 15, `forecast_excess_cost`**: 0 for the edge the forecast's plan takes, `est_excess_cost + 0.02` for every
   other candidate (`FORECAST_MARGIN`), and equal to 0 everywhere when there is no forecast. Old checkpoints load
   with zero weights on it; the full-visibility test results of both vessels are reproduced exactly with the new code
   (660 and 770 rows identical).
3. **Trust in the forecast, `forecast_trust` = alpha_f** in the policy's prior:
   `-beta * [(1 - alpha_p - alpha_f) * est_excess + alpha_p * plan_excess + alpha_f * forecast_excess]`.
   alpha_f = 0 is MPC with persistence, alpha_f = 1 is MPC on the forecast; in between, the forecast's edge is taken
   unless MPC with persistence rates it more than `0.02 * alpha_f / (1 - alpha_f)` (in units of the reference cost)
   worse than its own best edge.
4. **Line search** (`tune_trust.py --trust forecast`, formerly `tune_plan_trust.py`; output `trust_search.csv`):
   alpha_f in {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1} on the validation weeks -> `blend.pt` (method "blend").
5. **PPO** from the blend, as in Section 12 (`--trust-lr 1e-2` now applies to both trusts): ferry 30 iterations at
   sigma = 1, 2, 4, 8; sailboat 20 iterations at sigma = 1, 2, 4. Imitation was not run.

### Whole year: MPC on the forecast (`run_forecast_sweep.py`)

Ferry (730 voyages with a route; baseline 1.67 % and MPC with persistence 0.59 % above the oracle at every noise level, 15.8 legs per voyage):

| noise | reaches port | MPC forecast above oracle [95 %] | saving vs baseline [95 %] | ahead of MPC persistence, points [95 %] | legs per voyage |
|---|---|---|---|---|---|
| 0 | 100.0 % | 0.00 % [0.00, 0.00] | +1.48 % [1.24, 1.76] | +0.59 [0.42, 0.82] | 15.6 |
| 0.25 | 100.0 % | 0.07 % [0.06, 0.08] | +1.42 % [1.17, 1.69] | +0.52 [0.35, 0.76] | 15.8 |
| 0.5 | 100.0 % | 0.19 % [0.14, 0.25] | +1.31 % [1.08, 1.57] | +0.40 [0.25, 0.62] | 15.9 |
| 1 | 100.0 % | 0.36 % [0.27, 0.48] | +1.15 % [0.92, 1.41] | +0.23 [0.05, 0.45] | 16.0 |
| 2 | 100.0 % | 0.66 % [0.53, 0.80] | +0.88 % [0.67, 1.11] | -0.07 [-0.26, 0.17] | 16.3 |
| 4 | 100.0 % | 1.01 % [0.85, 1.17] | +0.54 % [0.35, 0.76] | -0.42 [-0.62, -0.18] | 16.9 |
| 8 | 100.0 % | 1.42 % [1.20, 1.67] | +0.16 % [-0.03, 0.38] | -0.84 [-1.09, -0.57] | 17.5 |

Sailboat (724 voyages with a route; baseline 8.85 % and MPC with persistence 4.66 % above the oracle at every noise level, 40.2 legs per voyage):

| noise | reaches port | MPC forecast above oracle [95 %] | saving vs baseline [95 %] | ahead of MPC persistence, points [95 %] | legs per voyage |
|---|---|---|---|---|---|
| 0 | 100.0 % | 0.00 % [-0.01, 0.00] | +7.76 % [7.29, 8.24] | +4.66 [4.31, 5.01] | 40.9 |
| 0.25 | 100.0 % | 0.91 % [0.81, 1.03] | +6.94 % [6.49, 7.38] | +3.74 [3.43, 4.04] | 40.8 |
| 0.5 | 100.0 % | 1.79 % [1.62, 1.96] | +6.16 % [5.73, 6.58] | +2.86 [2.57, 3.14] | 40.7 |
| 1 | 100.0 % | 3.10 % [2.85, 3.36] | +4.99 % [4.60, 5.40] | +1.56 [1.28, 1.85] | 40.8 |
| 2 | 100.0 % | 4.89 % [4.54, 5.24] | +3.37 % [2.98, 3.77] | -0.24 [-0.55, 0.07] | 41.2 |
| 4 | 100.0 % | 7.10 % [6.65, 7.55] | +1.40 % [1.00, 1.79] | -2.44 [-2.82, -2.07] | 42.8 |
| 8 | 100.0 % | 9.21 % [8.67, 9.76] | -0.54 % [-1.01, -0.06] | -4.56 [-5.04, -4.09] | 44.6 |

At sigma = 0 the mean is marginally below the oracle: VISIR's search is not exactly optimal on weights that violate
first-in-first-out, and re-planning at every node sometimes finds a slightly better route (largest difference on a
voyage: 0.033 t for the ferry).

### Line search of the trust in the forecast (validation weeks; gap closed vs MPC with persistence; bold = chosen)

Ferry:

| noise \ alpha | 0 | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | 1 |
|---|---|---|---|---|---|---|---|
| 0 | 0.000 | +0.776 | +0.964 | **+1.001** | +1.001 | +1.001 | +1.001 |
| 0.25 | 0.000 | +0.596 | +0.760 | **+0.809** | +0.809 | +0.809 | +0.809 |
| 0.5 | 0.000 | +0.339 | +0.571 | **+0.611** | +0.611 | +0.611 | +0.611 |
| 1 | 0.000 | +0.045 | +0.266 | **+0.279** | +0.279 | +0.279 | +0.279 |
| 2 | **0.000** | -0.054 | -0.113 | -0.069 | -0.069 | -0.069 | -0.069 |
| 4 | **0.000** | -0.436 | -0.802 | -0.972 | -0.994 | -0.994 | -0.994 |
| 8 | **0.000** | -0.702 | -1.292 | -1.452 | -1.452 | -1.452 | -1.452 |

Sailboat:

| noise \ alpha | 0 | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | 1 |
|---|---|---|---|---|---|---|---|
| 0 | 0.000 | +0.370 | +0.681 | +0.936 | +0.996 | **+1.003** | +1.003 |
| 0.25 | 0.000 | +0.210 | +0.530 | +0.711 | +0.777 | **+0.781** | +0.781 |
| 0.5 | 0.000 | +0.200 | +0.383 | +0.511 | +0.622 | **+0.626** | +0.626 |
| 1 | 0.000 | +0.133 | +0.254 | +0.377 | **+0.411** | +0.397 | +0.397 |
| 2 | 0.000 | +0.094 | **+0.137** | +0.036 | +0.016 | +0.011 | +0.011 |
| 4 | **0.000** | -0.041 | -0.120 | -0.183 | -0.306 | -0.330 | -0.330 |
| 8 | **0.000** | -0.021 | -0.270 | -0.552 | -0.697 | -0.720 | -0.720 |

### Test weeks (110 voyages; every method reaches the port on all of them)

"Ahead of X" = mean over voyages of 100 x (cost_X - cost) / cost_oracle. Intervals: bootstrap over departure days.
The baseline and MPC with persistence do not depend on the noise and are listed once.

Ferry:

| noise | method | above oracle | saving vs baseline [95 %] | ahead of MPC persistence [95 %] | ahead of MPC forecast [95 %] | PPO ahead of blend [95 %] |
|---|---|---|---|---|---|---|
| all | baseline (plan) | 0.93 % | 0 | -0.63 [-0.91, -0.40] | -0.93 [-1.27, -0.66] |  |
| all | MPC persistence | 0.30 % | +0.61 % [0.39, 0.86] | 0 | -0.30 [-0.39, -0.22] |  |
| 0 | MPC forecast | 0.00 % | +0.90 % [0.65, 1.20] | +0.30 [0.22, 0.39] | 0 |  |
| 0 | blend | 0.00 % | +0.90 % [0.65, 1.20] | +0.30 [0.22, 0.39] | 0.00 [0.00, 0.00] |  |
| 0.25 | MPC forecast | 0.04 % | +0.85 % [0.60, 1.16] | +0.25 [0.18, 0.34] | 0 |  |
| 0.25 | blend | 0.04 % | +0.85 % [0.60, 1.16] | +0.25 [0.18, 0.34] | 0.00 [0.00, 0.00] |  |
| 0.5 | MPC forecast | 0.13 % | +0.77 % [0.52, 1.07] | +0.16 [0.08, 0.25] | 0 |  |
| 0.5 | blend | 0.13 % | +0.77 % [0.52, 1.07] | +0.16 [0.08, 0.25] | 0.00 [0.00, 0.00] |  |
| 1 | MPC forecast | 0.24 % | +0.67 % [0.43, 0.97] | +0.06 [-0.04, 0.16] | 0 |  |
| 1 | blend | 0.44 % | +0.47 % [-0.02, 0.89] | -0.14 [-0.57, 0.13] | -0.20 [-0.60, 0.00] |  |
| 1 | PPO | 0.42 % | +0.49 % [0.04, 0.89] | -0.12 [-0.51, 0.13] | -0.18 [-0.55, 0.01] | +0.02 [-0.01, 0.06] |
| 2 | MPC forecast | 0.42 % | +0.48 % [0.26, 0.78] | -0.12 [-0.24, -0.02] | 0 |  |
| 2 | blend | 0.30 % | +0.61 % [0.39, 0.86] | 0.00 [0.00, 0.00] | +0.12 [0.02, 0.24] |  |
| 2 | PPO | 0.30 % | +0.61 % [0.39, 0.86] | 0.00 [0.00, 0.00] | +0.12 [0.02, 0.24] | 0.00 [0.00, 0.00] |
| 4 | MPC forecast | 0.58 % | +0.33 % [0.13, 0.59] | -0.29 [-0.42, -0.17] | 0 |  |
| 4 | blend | 0.30 % | +0.61 % [0.39, 0.86] | 0.00 [0.00, 0.00] | +0.29 [0.17, 0.42] |  |
| 4 | PPO | 0.30 % | +0.61 % [0.39, 0.86] | 0.00 [0.00, 0.00] | +0.29 [0.17, 0.42] | 0.00 [0.00, 0.00] |
| 8 | MPC forecast | 0.89 % | +0.02 % [-0.21, 0.30] | -0.59 [-0.84, -0.39] | 0 |  |
| 8 | blend | 0.30 % | +0.61 % [0.39, 0.86] | 0.00 [0.00, 0.00] | +0.59 [0.39, 0.84] |  |
| 8 | PPO | 0.30 % | +0.61 % [0.39, 0.86] | 0.00 [0.00, 0.00] | +0.59 [0.39, 0.84] | 0.00 [0.00, 0.00] |

Sailboat:

| noise | method | above oracle | saving vs baseline [95 %] | ahead of MPC persistence [95 %] | ahead of MPC forecast [95 %] | PPO ahead of blend [95 %] |
|---|---|---|---|---|---|---|
| all | baseline (plan) | 7.04 % | 0 | -3.16 [-4.21, -2.13] | -7.04 [-8.57, -5.74] |  |
| all | MPC persistence | 3.88 % | +2.74 % [1.89, 3.57] | 0 | -3.88 [-4.73, -3.12] |  |
| 0 | MPC forecast | 0.00 % | +6.26 % [5.26, 7.35] | +3.88 [3.12, 4.73] | 0 |  |
| 0 | blend | 0.00 % | +6.26 % [5.26, 7.35] | +3.88 [3.12, 4.73] | 0.00 [0.00, 0.00] |  |
| 0.25 | MPC forecast | 0.78 % | +5.55 % [4.58, 6.58] | +3.10 [2.44, 3.82] | 0 |  |
| 0.25 | blend | 0.78 % | +5.55 % [4.58, 6.58] | +3.10 [2.44, 3.82] | 0.00 [0.00, 0.00] |  |
| 0.5 | MPC forecast | 1.47 % | +4.92 % [3.95, 5.93] | +2.40 [1.84, 3.04] | 0 |  |
| 0.5 | blend | 1.47 % | +4.92 % [3.95, 5.93] | +2.40 [1.84, 3.04] | 0.00 [0.00, 0.00] |  |
| 1 | MPC forecast | 2.44 % | +4.03 % [3.08, 5.02] | +1.44 [0.74, 2.14] | 0 |  |
| 1 | blend | 2.47 % | +4.00 % [3.09, 4.98] | +1.41 [0.77, 2.06] | -0.03 [-0.27, 0.22] |  |
| 1 | PPO | 2.47 % | +4.00 % [3.09, 4.98] | +1.41 [0.77, 2.06] | -0.03 [-0.27, 0.22] | 0.00 [0.00, 0.00] |
| 2 | MPC forecast | 4.05 % | +2.55 % [1.70, 3.45] | -0.17 [-0.85, 0.49] | 0 |  |
| 2 | blend | 3.57 % | +3.01 % [2.08, 3.96] | +0.30 [-0.24, 0.88] | +0.48 [-0.02, 0.97] |  |
| 2 | PPO | 3.57 % | +3.01 % [2.08, 3.96] | +0.30 [-0.24, 0.88] | +0.48 [-0.02, 0.97] | 0.00 [0.00, 0.00] |
| 4 | MPC forecast | 5.96 % | +0.89 % [0.11, 1.68] | -2.08 [-2.98, -1.24] | 0 |  |
| 4 | blend | 3.88 % | +2.74 % [1.89, 3.57] | 0.00 [0.00, 0.00] | +2.08 [1.24, 2.98] |  |
| 4 | PPO | 3.89 % | +2.74 % [1.88, 3.57] | -0.01 [-0.05, 0.04] | +2.07 [1.23, 2.97] | -0.01 [-0.05, 0.04] |
| 8 | MPC forecast | 7.91 % | -0.98 % [-2.16, 0.10] | -4.03 [-4.89, -3.19] | 0 |  |
| 8 | blend | 3.88 % | +2.74 % [1.89, 3.57] | 0.00 [0.00, 0.00] | +4.03 [3.19, 4.89] |  |

Trust in the forecast, line search -> after PPO. Ferry: 0: 0.50; 0.25: 0.50; 0.5: 0.50; 1: 0.50 -> 0.25 (PPO iteration 10); 2: 0.00 -> 0.00 (PPO iteration 0); 4: 0.00 -> 0.00 (PPO iteration 0); 8: 0.00 -> 0.00 (PPO iteration 0).
Sailboat: 0: 0.90; 0.25: 0.90; 0.5: 0.90; 1: 0.75 -> 0.75 (PPO iteration 0); 2: 0.25 -> 0.25 (PPO iteration 0); 4: 0.00 -> 0.00 (PPO iteration 5); 8: 0.00. "PPO iteration 0": no later iteration was better on the validation weeks, so the kept
network is the blend.

### Reading

* **A forecast is worth planning on while its timing error is below about one lead time.** For sigma <= 1 MPC on the
  forecast is ahead of MPC with persistence over the whole year on both vessels; at sigma = 2 they are level; from
  sigma = 4 the forecast does harm, and at sigma = 8 MPC on the forecast is as bad as the departure plan (ferry) or
  worse (sailboat).
* **Why the cross-over is there.** In this error model MPC with persistence is the special case `1 + sigma * eps = 0`
  everywhere: a timing error of exactly one lead time. A forecast with noise sigma has a timing error of
  `sigma * |eps|` lead times, about 0.8 sigma on average. The two models are about equally wrong, in size, slightly
  above sigma = 1. That the measured cross-over is somewhat later is consistent with the error being smooth in space
  (weather that is early or late over a whole region still ranks neighbouring routes correctly); this was not tested
  separately.
* **MPC is fairly robust to a bad model**: only the first edge of each plan is sailed, where the forecast error is
  smallest, and the plan is made again at the next node.
* **One tuned number follows the better MPC.** The chosen trust is high for sigma <= 1 and zero from sigma = 2 (ferry)
  or 4 (sailboat). On the test weeks the blend equals the better of the two MPCs except in three settings: sailboat
  sigma = 2 (ahead of both, intervals include zero), sailboat sigma = 1 (0.03 points behind MPC on the forecast) and
  ferry sigma = 1.
* **Ferry, sigma = 1: mixing two plans can be worse than either.** The blend is 0.44 % above the oracle, MPC on the
  forecast 0.24 %, MPC with persistence 0.30 %. The whole difference is one voyage of 110 (2022-12-23, Porto Torres ->
  Toulon): the forecast's edge was rated more than 2 % of the reference cost worse by persistence at five nodes, the
  blend changed from one plan to the other and back, and emitted 17.46 t in 23 legs against 14.34 t (MPC on the
  forecast, 20 legs) and 14.47 t (MPC with persistence, 12 legs). On the 112 validation voyages every alpha_f >= 0.5
  sailed exactly like MPC on the forecast, so the line search could not see this.
* **PPO added nothing to the blend.** In five of the seven runs no iteration beat the start on the validation weeks; in
  the other two the kept network is within the noise of the blend (last column of the test tables). Where
  alpha_f > 0 the starting policy is almost deterministic (entropy 0.002-0.08 nats), so PPO explores little, and the two
  trusts drift from update to update; the sailboat's validation result swung between +0.14 and -1.48 (gap closed vs
  MPC) within ten iterations at sigma = 2. One extra run with a softer prior (ferry, sigma = 2, beta = 300, alpha_f
  starting at 0.25, entropy 0.7 falling to 0.1, 40 iterations; `forecast_2.00/ppo_soft.pt`) raised alpha_f to 0.62,
  i.e. MPC on the forecast, and never beat MPC with persistence on validation (best -0.05).
* Limits: only timing errors (the forecast always shows weather that occurs on that edge at some time); the trust is
  tuned at a known sigma; one draw of the noise fields; one training run per setting; limited visibility and a forecast
  were not combined; the route player does not show forecast voyages.

### How to reproduce

```bash
PY=/home/rafael/.claude-science/conda/envs/visir-rl/bin/python          # needs numba (pip install numba)
$PY data/rl_adapted/rl/test_forecast.py [--config config_sailboat.yaml]                    # consistency test
$PY data/rl_adapted/rl/run_forecast_sweep.py [--config config_sailboat.yaml] --workers 3   # ferry ~13 min, sailboat ~27 min
PYTHON=$PY data/rl_adapted/rl/run_forecast_series.sh       # sweeps + line search + PPO + test, restart-safe; about 5 h in sequence
$PY data/rl_adapted/rl/forecast_summary.py [--config config_sailboat.yaml]   # forecast_year.csv, forecast_test.csv, forecast_trust.csv, fig_forecast.png
$PY data/rl_adapted/rl/report/build_report.py              # page with Section 5 (forecast)
```
The series was actually run as three parallel jobs (ferry; sailboat sigma 1-2; sailboat sigma 4 and the remaining
line searches) with `run_forecast_training.sh`, which took about 2 h after the sweeps.

## References (for the report)

* Mannarini et al. (2024), *VISIR-2: ship weather routing in Python*, GMD 17, 4355–4382.
* Bertsekas, *Dynamic Programming and Optimal Control* (MPC/rollout, certainty equivalence).
* Rawlings, Mayne & Diehl, *Model Predictive Control: Theory, Computation, and Design*.
* Ross, Gordon & Bagnell (2011), *A reduction of imitation learning and structured prediction to no-regret online learning* (DAgger), AISTATS.
* Schulman et al. (2017), *Proximal Policy Optimization Algorithms*, arXiv:1707.06347.
* Silver, Allen, Tenenbaum & Kaelbling (2018), *Residual policy learning*, arXiv:1812.06298.
* Johannink et al. (2019), *Residual reinforcement learning for robot control*, ICRA.
* Huang & Ontañón (2022), *A closer look at invalid action masking in policy gradient algorithms*, FLAIRS.
* Orda & Rom (1990), *Shortest-path and minimum-delay algorithms in networks with time-dependent edge-length*, JACM (time-dependent shortest paths, FIFO).
