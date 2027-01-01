from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import openpyxl


OUTCOME_CORRECT = "Correct"
OUTCOME_EXCEED = "Exceed"
OUTCOME_MISSTEP = "Misstep"
OUTCOME_OVERTIME = "Overtime"

GROUP_IN = "in"
GROUP_NO_IN = "no_in"

GROUP_LABELS = {
    GROUP_IN: "Incongruent (Inference)",
    GROUP_NO_IN: "Congruent (No inference)",
}

FIELD_ALIASES = {
    "trial_id": ["trial_id", "trial", "trial_index", "trial_no", "trial_number"],
    "group": ["group", "condition_group", "trial_group"],
    "mode": ["mode", "direction", "direction_code"],
    "outcome": ["outcome", "trial_outcome", "cone_matched"],
    "run_order": ["run_order", "order", "order_index"],
    "show_plus_time_sec": ["show_plus_time_sec", "show_plus_time", "show_plus_sec"],
    "max_hr_bpm": ["max_hr_bpm", "max_hr", "heart_rate_max"],
    "player_id": ["player_id", "participant_id", "subject_id"],
    "stage": ["stage", "selected_stage", "test_stage"],
    "pattern_label": ["pattern_label", "pattern_mode", "pattern_name"],
    "max_trip": ["max_trip", "maxtrip"],
    "t_stim_onset_sec": [
        "t_stim_onset_sec",
        "t_stim_onset",
        "stim_onset_time_sec",
    ],
    "t_boundary_cross_sec": [
        "t_boundary_cross_sec",
        "t_boundary_cross",
        "boundary_cross_time_sec",
    ],
    "t_cone_touch_sec": [
        "t_cone_touch_sec",
        "t_cone_touch",
        "cone_touch_time_sec",
    ],
    "t_back_center_sec": [
        "t_back_center_sec",
        "t_back_center",
        "back_center_time_sec",
    ],
}


@dataclass
class TrialEventRecord:
    trial_id: str
    group: str
    mode: int | None
    outcome: str
    run_order: int | None = None
    show_plus_time_sec: float | None = None
    max_hr_bpm: int | None = None
    player_id: str | None = None
    stage: str | None = None
    pattern_label: str | None = None
    max_trip: int | None = None
    t_stim_onset_sec: float | None = None
    t_boundary_cross_sec: float | None = None
    t_cone_touch_sec: float | None = None
    t_back_center_sec: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialMetrics:
    trial_id: str
    group: str
    group_label: str
    mode: int | None
    outcome: str
    run_order: int | None
    show_plus_time_sec: float | None
    max_hr_bpm: int | None
    player_id: str | None
    stage: str | None
    pattern_label: str | None
    max_trip: int | None
    t_stim_onset_sec: float | None
    t_boundary_cross_sec: float | None
    t_cone_touch_sec: float | None
    t_back_center_sec: float | None
    reaction_time_sec: float | None
    action_goto_time_sec: float | None
    action_back_time_sec: float | None
    motor_time_sec: float | None
    response_time_sec: float | None


def _first_value(mapping: dict[str, Any], names: list[str]) -> Any:
    for name in names:
        if name not in mapping:
            continue
        value = mapping[name]
        if value is None:
            continue
        if isinstance(value, str) and value.strip() == "":
            continue
        return value
    return None


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def _to_int(value: Any) -> int | None:
    number = _to_float(value)
    if number is None:
        return None
    return int(round(number))


def _normalize_group(raw_group: Any, raw_mode: Any) -> str:
    if raw_group is not None:
        group_text = str(raw_group).strip().lower()
        if group_text in {"in", "inference", "incongruent", "interference"}:
            return GROUP_IN
        if group_text in {"no_in", "no inference", "congruent", "no-interference", "no_interference"}:
            return GROUP_NO_IN

    mode = _to_int(raw_mode)
    if mode in {21, 22}:
        return GROUP_IN
    if mode in {1, 2, 11, 12}:
        return GROUP_NO_IN
    return GROUP_NO_IN


def _normalize_outcome(raw_outcome: Any) -> str:
    if raw_outcome is None:
        return ""
    text = str(raw_outcome).strip().lower()
    mapping = {
        "correct": OUTCOME_CORRECT,
        "exceed": OUTCOME_EXCEED,
        "misstep": OUTCOME_MISSTEP,
        "overtime": OUTCOME_OVERTIME,
    }
    return mapping.get(text, str(raw_outcome).strip())


def _safe_delta(start_sec: float | None, end_sec: float | None) -> float | None:
    if start_sec is None or end_sec is None:
        return None
    delta = float(end_sec) - float(start_sec)
    if not math.isfinite(delta) or delta < 0:
        return None
    return delta


def _stats(values: list[float]) -> tuple[float, float]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return 0.0, 0.0
    if len(clean) == 1:
        return clean[0], 0.0
    return statistics.fmean(clean), statistics.pstdev(clean)


def read_trial_records(input_path: str | Path) -> list[TrialEventRecord]:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            rows = payload.get("trials", [])
        elif isinstance(payload, list):
            rows = payload
        else:
            raise ValueError("JSON input must be a list of trial objects or an object with a 'trials' key.")
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

    records: list[TrialEventRecord] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Trial #{index} is not a mapping object.")

        trial_id = _first_value(row, FIELD_ALIASES["trial_id"])
        if trial_id is None:
            trial_id = str(index)

        raw_group = _first_value(row, FIELD_ALIASES["group"])
        raw_mode = _first_value(row, FIELD_ALIASES["mode"])
        mode = _to_int(raw_mode)
        group = _normalize_group(raw_group, raw_mode)
        outcome = _normalize_outcome(_first_value(row, FIELD_ALIASES["outcome"]))

        used_keys = set()
        for aliases in FIELD_ALIASES.values():
            for alias in aliases:
                if alias in row:
                    used_keys.add(alias)

        records.append(
            TrialEventRecord(
                trial_id=str(trial_id),
                group=group,
                mode=mode,
                outcome=outcome,
                run_order=_to_int(_first_value(row, FIELD_ALIASES["run_order"])),
                show_plus_time_sec=_to_float(_first_value(row, FIELD_ALIASES["show_plus_time_sec"])),
                max_hr_bpm=_to_int(_first_value(row, FIELD_ALIASES["max_hr_bpm"])),
                player_id=_first_value(row, FIELD_ALIASES["player_id"]),
                stage=_first_value(row, FIELD_ALIASES["stage"]),
                pattern_label=_first_value(row, FIELD_ALIASES["pattern_label"]),
                max_trip=_to_int(_first_value(row, FIELD_ALIASES["max_trip"])),
                t_stim_onset_sec=_to_float(_first_value(row, FIELD_ALIASES["t_stim_onset_sec"])),
                t_boundary_cross_sec=_to_float(_first_value(row, FIELD_ALIASES["t_boundary_cross_sec"])),
                t_cone_touch_sec=_to_float(_first_value(row, FIELD_ALIASES["t_cone_touch_sec"])),
                t_back_center_sec=_to_float(_first_value(row, FIELD_ALIASES["t_back_center_sec"])),
                extra={k: v for k, v in row.items() if k not in used_keys},
            )
        )
    return records


def compute_trial_metrics(records: list[TrialEventRecord]) -> list[TrialMetrics]:
    results: list[TrialMetrics] = []
    for record in records:
        reaction_time = _safe_delta(record.t_stim_onset_sec, record.t_boundary_cross_sec)
        action_goto_time = _safe_delta(record.t_boundary_cross_sec, record.t_cone_touch_sec)
        action_back_time = _safe_delta(record.t_cone_touch_sec, record.t_back_center_sec)
        motor_time = _safe_delta(record.t_boundary_cross_sec, record.t_back_center_sec)
        response_time = _safe_delta(record.t_stim_onset_sec, record.t_back_center_sec)

        if record.outcome == OUTCOME_OVERTIME:
            reaction_time = response_time or reaction_time
            action_goto_time = 0.0 if reaction_time is not None else None
            action_back_time = 0.0 if reaction_time is not None else None
            motor_time = 0.0 if reaction_time is not None else None
            response_time = reaction_time

        results.append(
            TrialMetrics(
                trial_id=record.trial_id,
                group=record.group,
                group_label=GROUP_LABELS.get(record.group, record.group),
                mode=record.mode,
                outcome=record.outcome,
                run_order=record.run_order,
                show_plus_time_sec=record.show_plus_time_sec,
                max_hr_bpm=record.max_hr_bpm,
                player_id=record.player_id,
                stage=record.stage,
                pattern_label=record.pattern_label,
                max_trip=record.max_trip,
                t_stim_onset_sec=record.t_stim_onset_sec,
                t_boundary_cross_sec=record.t_boundary_cross_sec,
                t_cone_touch_sec=record.t_cone_touch_sec,
                t_back_center_sec=record.t_back_center_sec,
                reaction_time_sec=reaction_time,
                action_goto_time_sec=action_goto_time,
                action_back_time_sec=action_back_time,
                motor_time_sec=motor_time,
                response_time_sec=response_time,
            )
        )
    return results


def build_summary(trials: list[TrialMetrics]) -> dict[str, Any]:
    groups: dict[str, list[TrialMetrics]] = {}
    for trial in trials:
        groups.setdefault(trial.group, []).append(trial)

    by_group: dict[str, Any] = {}
    for group_name, group_trials in groups.items():
        correct_trials = [trial for trial in group_trials if trial.outcome == OUTCOME_CORRECT]
        reaction_values = [trial.reaction_time_sec for trial in correct_trials if trial.reaction_time_sec is not None]
        motor_values = [trial.motor_time_sec for trial in correct_trials if trial.motor_time_sec is not None]
        response_values = [trial.response_time_sec for trial in correct_trials if trial.response_time_sec is not None]

        mean_rt, stdev_rt = _stats(reaction_values)
        mean_mt, stdev_mt = _stats(motor_values)
        mean_resp, stdev_resp = _stats(response_values)

        total_trials = len(group_trials)
        correct_count = len(correct_trials)
        accuracy = (correct_count / total_trials * 100.0) if total_trials else 0.0

        by_group[group_name] = {
            "group_label": GROUP_LABELS.get(group_name, group_name),
            "trial_count": total_trials,
            "correct_count": correct_count,
            "accuracy_percent": accuracy,
            "mean_reaction_time_sec": mean_rt,
            "stdev_reaction_time_sec": stdev_rt,
            "mean_motor_time_sec": mean_mt,
            "stdev_motor_time_sec": stdev_mt,
            "mean_response_time_sec": mean_resp,
            "stdev_response_time_sec": stdev_resp,
        }

    first = trials[0] if trials else None
    return {
        "metadata": {
            "player_id": first.player_id if first else None,
            "stage": first.stage if first else None,
            "pattern_label": first.pattern_label if first else None,
            "max_trip": first.max_trip if first else None,
        },
        "trial_count": len(trials),
        "groups": by_group,
    }


def write_outputs(
    trials: list[TrialMetrics],
    summary: dict[str, Any],
    output_dir: str | Path,
    workbook_name: str = "analysis.xlsx",
) -> dict[str, str]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    trials_csv_path = out_dir / "trial_metrics.csv"
    summary_json_path = out_dir / "summary.json"
    workbook_path = out_dir / workbook_name

    default_headers = [
        "trial_id",
        "group",
        "group_label",
        "mode",
        "outcome",
        "run_order",
        "show_plus_time_sec",
        "max_hr_bpm",
        "player_id",
        "stage",
        "pattern_label",
        "max_trip",
        "t_stim_onset_sec",
        "t_boundary_cross_sec",
        "t_cone_touch_sec",
        "t_back_center_sec",
        "reaction_time_sec",
        "action_goto_time_sec",
        "action_back_time_sec",
        "motor_time_sec",
        "response_time_sec",
    ]

    with trials_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        headers = list(asdict(trials[0]).keys()) if trials else default_headers
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for trial in trials:
            writer.writerow(asdict(trial))

    summary_json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    workbook = openpyxl.Workbook()
    summary_sheet = workbook.active
    summary_sheet.title = "Summary"

    metadata = summary.get("metadata", {})
    summary_sheet.append(["player_id", metadata.get("player_id")])
    summary_sheet.append(["stage", metadata.get("stage")])
    summary_sheet.append(["pattern_label", metadata.get("pattern_label")])
    summary_sheet.append(["max_trip", metadata.get("max_trip")])
    summary_sheet.append(["trial_count", summary.get("trial_count", 0)])
    summary_sheet.append([])
    summary_sheet.append([
        "group",
        "group_label",
        "trial_count",
        "correct_count",
        "accuracy_percent",
        "mean_reaction_time_sec",
        "stdev_reaction_time_sec",
        "mean_motor_time_sec",
        "stdev_motor_time_sec",
        "mean_response_time_sec",
        "stdev_response_time_sec",
    ])
    for group_name, group_summary in summary.get("groups", {}).items():
        summary_sheet.append([
            group_name,
            group_summary.get("group_label"),
            group_summary.get("trial_count"),
            group_summary.get("correct_count"),
            round(group_summary.get("accuracy_percent", 0.0), 6),
            round(group_summary.get("mean_reaction_time_sec", 0.0), 6),
            round(group_summary.get("stdev_reaction_time_sec", 0.0), 6),
            round(group_summary.get("mean_motor_time_sec", 0.0), 6),
            round(group_summary.get("stdev_motor_time_sec", 0.0), 6),
            round(group_summary.get("mean_response_time_sec", 0.0), 6),
            round(group_summary.get("stdev_response_time_sec", 0.0), 6),
        ])

    trials_sheet = workbook.create_sheet("Trials")
    trial_rows = [asdict(trial) for trial in trials]
    if trial_rows:
        headers = list(trial_rows[0].keys())
        trials_sheet.append(headers)
        for row in trial_rows:
            trials_sheet.append([row.get(header) for header in headers])
    else:
        trials_sheet.append(["message"])
        trials_sheet.append(["No trials found"])

    workbook.save(workbook_path)
    return {
        "trial_metrics_csv": str(trials_csv_path),
        "summary_json": str(summary_json_path),
        "workbook": str(workbook_path),
    }
