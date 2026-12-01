# Weather routing under an uncertain future: a learned cost-to-go inside MPC

Second trial of the course project (reinforcement learning for optimal control) on the ship
weather-routing model VISIR-2 (Mannarini et al., *Geosci. Model Dev.* 17, 4355-4382, 2024).
The first trial (`data/rl_adapted/rl/`) is left untouched; this folder shares no code with it and
only reads the data it exported (graph, time-dependent edge weights, stored routes) and a copy of
its split into training, validation and test weeks (`split.csv`).

**System.** A First 36.7 sailboat between Monemvasia and Marmaris (Aegean Sea), both directions,
one departure per day of 2022, least sailing time. VISIR-2 gives a graph (2,874 nodes, 156,162
directed edges) and, for each departure, the time needed to sail every edge in every half hour of
the following 60 hours (currents, wind and leeway included); an edge is closed when the wind does
not allow that heading.

**Question.** VISIR-2 plans with the whole weather record of the voyage. A ship that knows only
the weather up to now must re-plan as it goes. How much does it lose, and can learning from past
voyages recover part of that loss?

## 1. The control problem

| | |
|---|---|
| state | the node the ship is at, the elapsed time, and the weather maps it has seen so far |
| action | one of the edges leaving the node that is open in the present weather (no "wait") |
| dynamics | the ship moves to the head of the edge; the time advances by the edge's sailing time in the weather column in which the edge is entered, `column = min(last, int(60 t // 30))` (VISIR's rule) |
| disturbance | the weather: a new map of edge times every half hour, unknown in advance |
| objective | total sailing time to the arrival port |
| constraints | closed edges cannot be sailed; a voyage is abandoned after 150 legs or 120 hours |
| information | the present weather map everywhere and the earlier maps of the voyage; never a later map |

The information rule is enforced in code: controllers see the weather only through
`simulate.ShipKnowledge`, which raises an error when asked for a weather column later than the
present (`tests/test_no_future.py` also checks that the learned controller's inputs are identical,
bit for bit, when the future is replaced by noise).

## 2. Controllers (`controllers.py`)

| controller | what it does |
|---|---|
| myopic rule | each decision in isolation: the edge with the best speed made good towards the port |
| departure plan, re-planned when blocked | the operators' baseline: least-time route planned in port on the departure weather; planned again, on the weather of that moment, only when its next edge is closed |
| MPC, weather assumed to persist | at every node, plan the rest of the voyage as if the present weather stayed, sail the first edge: `argmin_e cost_now(e) + J_now(head(e))` with `J_now` the cost-to-go table of the present map |
| MPC on the trend | the same on a map extrapolated linearly from the change over the last hours (no learning) |
| MPC on a forecast | the same on a statistical forecast learned from the training days: the present weather fades, with the lead time, into the usual weather of that hour and season (`climatology.py`); the memory of the present is chosen by routing cost on the validation weeks (`tune_forecast.py`) |
| MPC + learned correction | `argmin_e cost_now(e) + J_now(head(e)) + lam * advantage(e)`: a small network corrects MPC's estimate (Section 3) |
| oracle | VISIR's time-dependent search with the true future weather: a bound, not a competitor |
| rollout bound | knows the future only through the true cost of "sail edge e, then let MPC finish"; takes the best e. One step of policy improvement over MPC with exact values: the bound for a network trained on rollout targets |

**Why deciding each step in isolation fails.** Over the whole year the myopic rule is
10.3 % above the oracle and does not reach the port on 0.4 % of the voyages; MPC, which
looks to the end of the voyage at every node, is 4.7 % above it. The fastest edge now can lead
to a place from which the way on is slow or closed, which only a look ahead reveals.

## 3. The learned component

MPC's only error is its guess of the future weather. The learned term sits exactly there:
a correction of MPC's estimate for each candidate edge, trained on what the solver says the
voyage really cost.

* **Features** (`features.py`, 27 per candidate edge, four groups): what MPC uses now; how the
  cost-to-go and the edge's cost changed over the last 3 and 6 hours; hour of the day and day of
  the year; position.
* **Targets** (`make_dataset.py`), computed with the true future weather for every shortlisted
  edge of every recorded state:
  *hindsight* `Q*(e)` = time of e + best time from its head with perfect foresight (optimistic);
  *rollout* `Q_MPC(e)` = time of e + time MPC with persistence really needs from its head
  (choosing the edge with the smallest `Q_MPC` is the rollout algorithm: one step of policy
  improvement over MPC).
* **Model** (`model.py`): one multilayer perceptron (27 -> 64 -> 64 -> 1) applied to each edge;
  its output relative to MPC's own choice is the predicted advantage, in per cent of a reference
  voyage time. An untrained network, or `lam = 0`, is exactly MPC (`tests/test_controllers.py`).
* **Training** (`learn.py`): states visited by MPC on the training weeks, then three rounds in
  which the best controller so far sails the training weeks and the states it visits are added
  (DAgger-style aggregation).
* **Chosen by the decision, not by the loss**: checkpoint, round and `lam` are those with the
  lowest sailing time on the validation weeks (`validate.py`).

## 4. Results

Intervals are 95 % bootstrap intervals over departure days. "Ahead of MPC" is
100 x (MPC time - time) / oracle time, averaged over voyages.

### 4.1 The new code reproduces the first trial (`check_first_trial.py`)

All 730 voyages of the three shared controllers (departure plan, MPC with persistence, oracle)
have the same route and the same sailing time as in the first trial (largest difference 0).

### 4.2 Controllers without learning, whole year (724 voyages with a route; `run_controllers.py`)

| controller | reaches the port | above the oracle [95 %] | saving vs departure plan | ahead of MPC, points [95 %] |
|---|---|---|---|---|
| myopic rule | 99.6 % | 10.33 % [9.63, 11.02] | -1.66 % | -5.67 [-6.41, -4.92] |
| departure plan, re-planned when blocked | 100.0 % | 8.85 % [8.26, 9.46] | 0.00 % | -4.20 [-4.63, -3.75] |
| MPC on the 3 h trend, extrapolated 1.5 h | 100.0 % | 6.11 % [5.68, 6.57] | +2.31 % | -1.45 [-1.75, -1.15] |
| MPC on the 6 h trend, extrapolated 3 h | 99.9 % | 8.32 % [7.75, 8.89] | +0.32 % | -3.68 [-4.06, -3.29] |
| MPC, weather assumed to persist | 100.0 % | 4.66 % [4.30, 5.00] | +3.62 % | 0 |

Re-planning at every node with the present weather halves the loss of the departure plan.
Extrapolating the recent trend makes MPC worse, the more so the further it extrapolates.

### 4.3 Held-out test weeks (110 voyages, sailed once; `final_test.py`)

| controller | reaches the port | above the oracle [95 %] | saving vs departure plan | ahead of MPC, points [95 %] |
|---|---|---|---|---|
| myopic rule | 99.1 % | 10.80 % [9.01, 12.77] | -3.76 % | -6.90 [-9.02, -5.05] |
| departure plan, re-planned when blocked | 100.0 % | 7.04 % [5.74, 8.57] | 0 | -3.16 [-4.21, -2.13] |
| MPC on the 3 h trend, extrapolated 1.5 h | 100.0 % | 4.62 % [3.77, 5.55] | +2.05 % | -0.74 [-1.38, -0.12] |
| MPC on the forecast from the usual weather | 100.0 % | 3.85 % [3.08, 4.71] | +2.78 % | +0.02 [-0.52, 0.53] |
| MPC, weather assumed to persist | 100.0 % | 3.88 % [3.12, 4.72] | +2.74 % | 0 |
| MPC + learned correction, hindsight targets | 100.0 % | 3.75 % [2.98, 4.71] | +2.89 % | +0.13 [-0.33, 0.64] |
| MPC + learned correction, hindsight targets, no history features | 100.0 % | 3.59 % [2.78, 4.52] | +3.03 % | +0.29 [-0.13, 0.72] |
| MPC + learned correction, rollout targets | 100.0 % | 3.46 % [2.70, 4.32] | +3.14 % | +0.42 [0.00, 0.81] |
| bound: one-step improvement of MPC with the future known | 100.0 % | 1.76 % [1.40, 2.14] | +4.64 % | +2.12 [1.60, 2.72] |

Chosen on the validation weeks: hindsight targets, round 2, `lam` = 0.25;
rollout targets, round 3, `lam` = 0.25; no history features, round 0, `lam` = 0.25;
forecast memory 6 h (anomaly form). The selected networks all use the smallest weight tried
(`lam` = 0.25); with the full correction (`lam` = 1) every network of every round was worse than MPC on the
validation weeks (`runs/figures/weight_of_the_correction.png`).

### 4.4 All voyages a controller was not fitted on (`crossfit_*.py`, `summarise_learning.py`)

110 test voyages give wide intervals. For a tighter answer the training weeks were divided into 5
groups; each group was sailed by a network (or with a climatology) fitted without it, with the
settings chosen on the validation weeks. Together with the test weeks this gives 612 voyages.

| controller | voyages | n | ahead of MPC, points [95 %] | better / worse / same |
|---|---|---|---|---|
| learned correction, rollout targets | test weeks | 110 | +0.42 [0.00, 0.81] | 57 / 47 / 6 |
| learned correction, rollout targets | training weeks, cross-fitted | 502 | +0.23 [0.02, 0.46] | 228 / 260 / 14 |
| learned correction, rollout targets | pooled | 612 | +0.26 [0.06, 0.47] | 285 / 307 / 20 |
| learned correction, hindsight targets | test weeks | 110 | +0.13 [-0.33, 0.64] | 42 / 66 / 2 |
| learned correction, hindsight targets | training weeks, cross-fitted | 502 | +0.18 [-0.02, 0.41] | 232 / 263 / 7 |
| learned correction, hindsight targets | pooled | 612 | +0.17 [-0.03, 0.37] | 274 / 329 / 9 |
| learned correction, hindsight targets, no history | test weeks | 110 | +0.29 [-0.13, 0.72] | 56 / 46 / 8 |
| learned correction, hindsight targets, no history | training weeks, cross-fitted | 502 | +0.11 [-0.09, 0.34] | 231 / 258 / 13 |
| learned correction, hindsight targets, no history | pooled | 612 | +0.14 [-0.05, 0.34] | 287 / 304 / 21 |
| MPC on the forecast from the usual weather | test weeks | 110 | +0.02 [-0.52, 0.53] | 51 / 59 / 0 |
| MPC on the forecast from the usual weather | training weeks, cross-fitted | 502 | -0.15 [-0.52, 0.24] | 221 / 281 / 0 |
| MPC on the forecast from the usual weather | pooled | 612 | -0.12 [-0.46, 0.21] | 272 / 340 / 0 |

### 4.5 How predictable is the weather from what the ship knows? (`forecast_skill.py`)

Root-mean-square error of the edge speed [knots] on validation days, by lead time (closed edges
count as speed 0):

| speed predicted by | 1 h | 3 h | 6 h | 12 h | 24 h | 36 h |
|---|---|---|---|---|---|---|
| persistence (the present speed) | 1.53 | 2.04 | 2.69 | 3.30 | 3.72 | 3.91 |
| the usual speed of that hour and season | 2.81 | 2.77 | 3.00 | 2.99 | 3.03 | 3.01 |
| blend of the two (memory 24 h) | 1.46 | 1.89 | 2.47 | 2.81 | 2.97 | 2.98 |

## 5. Reading

* **MPC with persistence is hard to improve without knowledge of the future.** The best learned
  controller (rollout targets) is ahead of it by 0.26 points [0.06, 0.47] on the 612 voyages it was
  not fitted on: a real but small gain, about 6 % of MPC's distance to the oracle. With
  hindsight targets the gain is 0.17 points [-0.03, 0.37], not distinguishable from zero.
* **The history features do not help**: without them the gain is 0.14 points [-0.05, 0.34],
  the same within the intervals. Neither does a forecast built from the usual weather
  (-0.12 points [-0.46, 0.21]) or the extrapolated trend (worse than MPC).
* **Why.** The edge speeds of a sailboat change quickly and irregularly: one hour ahead, persistence
  is already wrong by 1.5 knots (edges open and close with the wind direction), and from about 12
  hours on it is no better than the usual weather of the season. Blending the two improves the
  prediction by 5 to 25 %, which is not enough to change which first edge is best.
* **What knowing more would be worth.** If the true outcome of "this edge, then MPC" were known, one
  step of policy improvement would bring MPC from 3.88 % to 1.76 % above the oracle on the test
  weeks (107 voyages better, 0 worse). The networks are trained on exactly these outcomes
  but must predict them from the present; they recover about a tenth of that margin.
* The first trial measured the other side of this: with a forecast whose timing error stays below
  about one lead time, MPC on the forecast clearly beats MPC with persistence
  (`data/rl_adapted/rl/DESIGN.md`, Section 13).

Limits: one year of weather (254 training days); one training run per setting; three learned
variants were compared, and the interval of the best one is not corrected for that; the weather
records of consecutive days overlap (a training day's record reaches 36 hours into the following
days), which the climatology avoids by using only the first 24 hours of each record, while the
training targets do use the whole record; hindsight targets are optimistic by construction.

## 6. How to run

Environment: Python 3.11 with numpy, scipy, pandas, pyarrow, pyyaml, numba, torch, matplotlib, pytest
(here: the conda environment `visir-rl`). All commands from the repository root; outputs go to
`value_mpc/runs/` (ignored by git). Times are for 8 cores and data on a slow external disk.

```bash
PY=python                                              # the interpreter of that environment
$PY -m pytest value_mpc/tests                          # 24 tests, 40 s
$PY value_mpc/run_controllers.py --workers 4           # controllers without learning, whole year (18 min)
$PY value_mpc/check_first_trial.py                     # regression against the first trial
$PY value_mpc/learn.py --rounds 3 --workers 5          # hindsight targets: data, training, validation (100 min)
$PY value_mpc/learn.py --tag rollout --target rollout --rounds 3 --workers 3            # rollout targets (60 min)
$PY value_mpc/learn.py --tag no_history --groups now time place --states-from full --rounds 3   # ablation (20 min)
$PY value_mpc/climatology.py --folds 5                 # usual weather of the training days (10 min)
$PY value_mpc/tune_forecast.py                         # memory of the forecast, on the validation weeks (8 min)
$PY value_mpc/final_test.py --workers 6                # the test weeks, once (5 min)
$PY value_mpc/crossfit_forecast.py                     # cross-fitted evaluations on the training weeks
$PY value_mpc/crossfit_learned.py --name rollout --target rollout --epochs 20 --lam 0.25 \
    --data rollout_round0 rollout_round1 rollout_round2 rollout_round3
$PY value_mpc/crossfit_learned.py --name hindsight --data full_round0 --epochs 40 --lam 0.25
$PY value_mpc/crossfit_learned.py --name no_history --data full_round0 --groups now time place --epochs 20 --lam 0.25
$PY value_mpc/summarise_learning.py                    # out_of_sample.csv, where_it_helps.csv
$PY value_mpc/forecast_skill.py                        # forecast_skill.csv
$PY value_mpc/figures.py                               # runs/figures/*.png
```

## 7. Files

| file | content |
|---|---|
| `config.yaml`, `common.py` | data set, ports, limits; thread settings and paths |
| `data.py` | graph, weather of one departure, data split |
| `planner.py` | compiled searches: cost-to-go on one map, VISIR's time-dependent search, MPC rollout, search on the statistical forecast |
| `simulate.py` | what the ship may know (`ShipKnowledge`), the state of a voyage, sailing a voyage |
| `controllers.py` | all controllers of Section 2 |
| `evaluate.py` | summary tables and bootstrap intervals |
| `features.py`, `model.py` | inputs and network of the learned correction |
| `make_dataset.py`, `train.py`, `validate.py`, `learn.py` | targets from the solver, regression, closed-loop validation, the whole procedure |
| `climatology.py`, `tune_forecast.py`, `forecast_skill.py` | the usual weather, the forecast controller's memory, how good such forecasts are |
| `run_controllers.py`, `check_first_trial.py`, `final_test.py` | whole-year run, regression check, test weeks |
| `crossfit_forecast.py`, `crossfit_learned.py`, `summarise_learning.py` | cross-fitted evaluation on the training weeks, pooled tables |
| `figures.py` | result figures |
| `export_page_data.py`, `build_page.py`, `site/` | one-page website (not built yet) |
| `tests/` | planner against SciPy and against VISIR's stored routes; the rollout against the MPC voyage; `lam` = 0 equals MPC; no input depends on the future |
| `split.csv` | departure -> train / val / test (whole weeks), copied from the first trial |
