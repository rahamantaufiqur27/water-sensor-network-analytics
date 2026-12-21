# Methods

What each module under `src/sensornet/` computes and where its constants are
set. Results are in the README. Sensor records are assumed to be on a
15-minute step (`DAY = 96` in `features.py`).

## 1. Placement (`placement.py`)

**Scenarios (`simulate_scenarios`).** One scenario is an injection node and a
start hour. By default every junction is both an injection point and a
candidate sensor location. Each run starts with no other sources and zero
initial quality (inner function `fresh`). Defaults: `start_hours=(0, 12)`,
`injection_hours=12.0`, `mass_rate_kg_per_min=0.1`, `threshold_mg_per_l=0.1`,
`horizon_hours=48.0`, `report_minutes=15`. For scenario `a` and node `i`:

    time  d_ai = hours from the start to the first report at which the
                 concentration at i is >= threshold
    mass  d_ai = sum over reports up to that time and over all junctions j
                 of  quality_j * demand_j * dt        (kg, dt = report step)

Both are `inf` if node `i` never reaches the threshold within the horizon.
Demand comes from one hydraulic run, with negative values set to zero. An
undetected scenario is charged `D_a`: `horizon_hours` for time, the mass
consumed by the end of the horizon for mass.

**Evaluation (`evaluate`, `criticality`).** For a sensor set `S`, the impact
of scenario `a` is the minimum of `d_ai` over `i` in `S`, or `D_a` if that is
not finite. `mean_impact` is the unweighted mean over scenarios. Criticality
of sensor `s` is `mean_impact(S without s) - mean_impact(S)`.

**Exact model (`solve_optimal`).** `s_i` = 1 if node `i` gets a sensor, `x_ai`
= 1 if scenario `a` is first detected at `i`, `u_a` = 1 if `a` is undetected,
`c_i` is the installation cost and `A` the number of scenarios:

    minimize    sum_a ( sum_i d_ai x_ai + D_a u_a ) / A
    subject to  sum_i x_ai + u_a = 1      for every scenario a
                x_ai <= s_i               for every detecting pair (a, i)
                sum_i c_i s_i <= budget

`s` is binary; `x` and `u` are continuous in [0, 1], and `x_ai` exists only
where `d_ai` is finite. Solved with `scipy.optimize.milp` (HiGHS),
`time_limit=120.0` s. Costs default to 1 per node (`_costs`). `proven_optimal`
is true only for solver status 0.

**Baselines.** `solve_greedy` repeatedly adds the affordable node with the
largest mean impact reduction per unit cost. `random_baseline` (`trials=200`,
`seed=0`) adds nodes in random order while they fit the budget and reports
the mean, 10th and 90th percentile of `mean_impact`.

**Assumptions and failure modes.**

- A sensor responds at the first report at or above the threshold. Detection
  times are multiples of the report step; sensor error is not modelled.
- Mass is integrated on the report step, not the quality timestep.
  `tests/test_placement.py` allows 5 percent over the injected mass for this.
- If the time limit is hit, a feasible solution is returned with
  `proven_optimal` false; if there is none, `RuntimeError` is raised.
- Criticality removes one sensor at a time without re-optimizing the rest.

## 2. Fault versus event

**Records (`data.py`).** `CHANNELS` maps USGS parameter codes to channels:
00010 temperature, 00095 conductance, 00300 dissolved oxygen, 00400 pH, 63680
turbidity. `parse_station` drops the no-data value and takes the median
within each 15-minute bin. `clean` interpolates interior gaps
(`max_gap_steps=8`, two hours). `load_stations` keeps a station when at least
`min_complete=0.85` of its rows have all five channels.

**Disturbances (`inject.py`).** The scale of channel `c` (`channel_scales`) is

    sigma_c = max( 1.4826 * MAD(x_c - rolling 24-hour median of x_c), floor_c )

with `SCALE_FLOOR` = temperature 0.05, conductance 2.0, dissolved oxygen 0.05,
pH 0.02, turbidity 0.3. `inject_fault` draws a magnitude `k` uniformly from 4
to 12, one channel and a sign. `spike` shifts 1 to 3 samples by
`k * sigma_c`; `stuck` repeats the previous value for 8 to 23 hours; `drift`
ramps linearly to `k * sigma_c` over 8 to 23 hours and stays there; `offset`
shifts the rest of the record by `k * sigma_c`; `glitch` shifts one sample on
every channel, each with its own sign.

`inject_event` draws `k` uniformly from 3 to 10 and picks 2 to 4 channels
with `EVENT_WEIGHTS` (temperature 0.3, pH 0.8, others 1.0). The unit shape
(`event_shape`) rises linearly over 2 to 6 samples, holds for 1 to 5 hours,
then decays as `exp(-t / decay)` with `decay` of 1 to 4 hours. Each channel's
amplitude is `k * sigma_c` times a factor from 0.6 to 1.0. `EVENT_SIGN` sets
the direction: conductance and turbidity up, dissolved oxygen down,
temperature and pH either way. Modified channels are clipped at
`LOWER_BOUND` (temperature -1.0, others 0.0).

**Features (`features.py`).** `standardize` uses past data only:

    r_t  = x_t - median of the last 96 samples
    z_t  = r_t / max( 1.4826 * median|r| over the 672 samples ending at t-96, floor_c )
    e_t  = x_t - x_(t-1)
    dz_t = e_t / max( 1.4826 * median|e| over the 672 samples ending at t-96, floor_c / 4 )

`window_features` summarizes the last `WINDOW = 96` samples. Eight
per-channel statistics (`PER_CHANNEL`) are each reduced to the largest,
second-largest and mean across channels: maximum `|z|`, share of samples with
`|z| > 3.0`, maximum `|dz|`, count of `|dz| > 6.0`, longest run of identical
raw readings, shift in median `z` between the first and last 8 samples,
linear trend in `z`, and longest run with `|z| > 3.0`. Six joint features
describe how many channels exceed or step together, how far apart their
onsets are, and the ratio of the two largest `|z|`, for 30 features in
total. `threshold_alarm` is true when any channel has `|z| > 4.0` (`level`)
for 2 (`run`) consecutive readings in the window.

**Dataset and model (`classify.py`).** `build_dataset` draws, per station,
`per_class=150` windows each of normal, event and fault (fault types in
rotation). A sample is `HISTORY + WINDOW` = 864 gap-free samples; a draw is
retried up to 20 times, then skipped. The disturbance starts 8 to 72 samples
(2 to 18 hours) before the window ends. `make_model` is a
`RandomForestClassifier` with `n_estimators=300`, `min_samples_leaf=2`,
`class_weight="balanced"`. `cross_validate` uses `GroupKFold` by station with
`min(5, stations)` splits and needs at least two stations. `scan` scores a
record every `step=4` samples, skipping windows that contain a gap.

**Assumptions and failure modes.**

- Labels are simulated. "Normal" windows are unmodified records and may hold
  unlabelled storms or instrument problems (README).
- Records must carry the five named channels; the constants are keyed by name.
- Where recent variability is below `floor_c`, scores are in units of the
  floor. Missing scores count as 0 in `window_features` and `threshold_alarm`.
- `clean` also fills the first eight samples of a gap longer than two hours;
  only the remainder stays empty.

## 3. Scheduling (`schedule.py`)

Inputs per sensor `i` (`REQUIRED` columns): fault probability `p_i`,
criticality `c_i`, service time `t_i` in hours. `y_id` = 1 when sensor `i` is
serviced on day `d` (`d = 0 .. D-1`):

    maximize    sum_i sum_d  p_i * c_i * (D - d) * y_id
    subject to  sum_d y_id <= 1                      for every sensor
                sum_i t_i * y_id <= crews * hours    for every day

`optimize_schedule` solves this with `scipy.optimize.milp`; defaults are
`crews=1`, `hours_per_day=8.0`, `days=5`, `time_limit=60.0` s. A sensor with
`t_i > hours_per_day` is fixed to zero and listed under `unschedulable`.
`risk_removed_fraction` divides the objective by `D * sum_i p_i * c_i`, the
value of servicing every sensor on day 0. `rank_schedule` sorts by one column
in descending order and places each sensor on the first day with room.

**Assumptions and failure modes.**

- Daily capacity is pooled across crews. Jobs are not assigned to individual
  crews, so a day can fit in total yet not divide into single shifts.
- `_check` validates only the column names and that `p_fault` lies in [0, 1].
  Negative or missing criticality and service times are not caught.
- `p_i` and `c_i` are taken as given. In the README study the fault
  probabilities are fixed illustrative values, not classifier output.
