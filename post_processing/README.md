# MCIT Post-Processing

Post-processing starts **after accurate event timestamps have already been obtained**.

In the full internal system, everything before this stage is treated as a private black box:
raw image capture, pose inference, time alignment/correction, and event-time extraction
are all upstream and intentionally not included here.

The following private parts are intentionally **not published as source code**:
- raw image / camera acquisition
- pose inference
- pose-time alignment and correction
- event-time extraction from pose and runtime state

The post-processing stage begins with trial-level event timestamps as input and provides:
- reaction time / motor time / response time calculation
- grouped summary statistics
- CSV / JSON / Excel export

## Scope

The expected workflow is:

1. A private black-box system produces accurate event timestamps for each trial.
2. The post-processing package reads those timestamps.
3. The package computes derived metrics and exports analysis artifacts.

## Input format

Use either CSV or JSON.

Supply an authorized event-timestamp file using the schema below.

Recommended columns / fields:

- `trial_id`
- `group`
  Accepted values include `in`, `no_in`, `inference`, `congruent`, `incongruent`
- `mode`
  Optional. If `group` is omitted, the code infers the group with `21/22 -> in` and `1/2/11/12 -> no_in`
- `outcome`
  Expected values: `Correct`, `Exceed`, `Misstep`, `Overtime`
- `t_stim_onset_sec`
- `t_boundary_cross_sec`
- `t_cone_touch_sec`
- `t_back_center_sec`

Optional metadata fields:

- `player_id`
- `stage`
- `pattern_label`
- `max_trip`
- `run_order`
- `show_plus_time_sec`
- `max_hr_bpm`

## Derived metrics

The post-processing code computes:

- `reaction_time_sec = t_boundary_cross_sec - t_stim_onset_sec`
- `action_goto_time_sec = t_cone_touch_sec - t_boundary_cross_sec`
- `action_back_time_sec = t_back_center_sec - t_cone_touch_sec`
- `motor_time_sec = t_back_center_sec - t_boundary_cross_sec`
- `response_time_sec = t_back_center_sec - t_stim_onset_sec`

For `Overtime` trials, the exported logic follows the private runtime convention:
- `reaction_time_sec = response_time_sec`
- `motor_time_sec = 0`
- `response_time_sec = reaction_time_sec`

## Usage

First, set up the conda environment.

```powershell
pip install -r requirements.txt
```

Run from the `post_processing/` directory and substitute the path to your input file.

```powershell
python start.py --input path/to/event_times.csv --output-dir outputs
```

Generated outputs:

- `trial_metrics.csv`
- `summary.json`
- `analysis.xlsx`

## Notes

- This repository is intended to document the **post-processing method only**.
- The upstream event-time extraction pipeline remains a private black box.
