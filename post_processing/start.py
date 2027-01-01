import argparse
from pathlib import Path

from event_postprocess import build_summary, compute_trial_metrics, read_trial_records, write_outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Public post-processing pipeline. "
            "Input is a CSV or JSON file that already contains accurate event timestamps."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the event-timestamp CSV or JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for generated CSV/JSON/XLSX outputs.",
    )
    parser.add_argument(
        "--workbook-name",
        default="analysis.xlsx",
        help="Filename for the exported Excel workbook.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    records = read_trial_records(input_path)
    trials = compute_trial_metrics(records)
    summary = build_summary(trials)
    outputs = write_outputs(trials, summary, args.output_dir, args.workbook_name)

    print(f"Processed {len(trials)} trial(s) from {input_path}")
    for label, path in outputs.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
