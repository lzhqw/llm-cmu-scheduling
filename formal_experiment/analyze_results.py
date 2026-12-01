"""Recompute the paper's scheduling tables and prediction accuracy figure."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from formal_experiment.data_types import TraceRequest
from formal_experiment.utils import (
    canonical_json_bytes, experiment_path, iter_jsonl, read_json, resolve_log_path,
)

ROOT = Path(__file__).resolve().parent
TABLE_METRICS = ("latency", "ttft", "p99", "clearance", "output_tokens_per_second")


def request_metrics(path, run_metadata, horizon, *, verify_trace=True):
    """Validate one request log and compute the five paper metrics."""
    import numpy as np

    assert horizon > 0, "nonpositive horizon"
    latencies, ttfts = [], []
    seen = set()
    requests_hasher = hashlib.sha256() if verify_trace else None
    first_arrival, last_finish, generated = math.inf, 0., 0
    for line_number, row in enumerate(iter_jsonl(path), 1):
        rid = row["request_id"]
        assert isinstance(rid, str) and rid and rid not in seen, (
            f"{path.name}:{line_number}: missing or duplicate request ID {rid}"
        )
        seen.add(rid)
        times = [row[key] for key in (
            "arrival_time", "submit_time", "first_admission_time", "first_output_time", "finish_time",
        )]
        assert all(isinstance(t, (int, float)) and math.isfinite(t) for t in times), (
            f"{rid}: incomplete or nonfinite request times"
        )
        arrival, submit, admitted, output, finish = times
        assert 0 <= arrival <= submit <= admitted <= output <= finish, f"{rid}: request time order is invalid"
        assert arrival <= horizon, f"{rid}: arrival exceeds recorded horizon"
        assert (type(row["output_tokens"]) is int and row["output_tokens"] > 0
                and type(row["generated_tokens"]) is int
                and row["generated_tokens"] == row["output_tokens"]), f"{rid}: incomplete output token count"
        assert row["finish_reason"] == "length", f"{rid}: unexpected finish reason"
        if requests_hasher is not None:
            for key in ("prompt_tokens", "prompt_seed", "preemption_count", "readmission_count"):
                assert type(row[key]) is int and row[key] >= 0, f"{rid}: invalid {key}"
            assert row["prompt_tokens"] > 0, f"{rid}: invalid prompt_tokens"
            assert math.isfinite(row["cost"]) and row["cost"] > 0, f"{rid}: invalid cost"
            original = TraceRequest(
                request_id=rid, arrival_time=float(arrival), prompt_tokens=row["prompt_tokens"],
                output_tokens=row["output_tokens"], cost=float(row["cost"]), prompt_seed=row["prompt_seed"],
                class_id=str(row["class_id"]) if row.get("class_id") is not None else None,
                observed_mean_o=row.get("observed_mean_o"),
                observed_second_moment_o=row.get("observed_second_moment_o"),
            ).to_dict()
            requests_hasher.update(canonical_json_bytes(original) + b"\n")

        latencies.append(finish - arrival)
        ttfts.append(output - arrival)
        first_arrival, last_finish = min(first_arrival, arrival), max(last_finish, finish)
        generated += row["generated_tokens"]

    count = len(seen)
    assert count > 0 and last_finish > 0, "empty cell or nonpositive finish time"
    for key in ("request_count", "submitted_request_count", "completed_request_count"):
        assert count == run_metadata[key], f"{path}: {key} is {run_metadata[key]}, found {count} requests"
    assert run_metadata["unfinished_request_count"] == 0, "unfinished requests"
    if requests_hasher is not None:
        assert requests_hasher.hexdigest() == run_metadata["trace_metadata"]["trace_requests_hash"], "trace request hash mismatch"
    return {
        "count": count,
        "latency": float(np.mean(latencies)),
        "ttft": float(np.mean(ttfts)),
        "p99": float(np.quantile(latencies, .99)),
        "clearance": last_finish - first_arrival,
        "output_tokens_per_second": generated / last_finish,
    }


def paper_tables():
    """Print the two published scheduling tables from the archived per-request logs."""
    runs = ROOT / "runs"
    synthetic = runs / "semi-synthetic"
    prediction = runs / "prediction"

    seeds = (11, 17, 23, 29, 31, 37, 43, 47)
    policies = {"cmu": "c-mu", "svf_oracle": "SVF", "mc_sf_oracle": "MC-SF",
                "wait_fractional_paced_safe": "WAIT-frac", "vllm_default": "vLLM"}
    lines = []
    for section, tasks, columns in (
        ("6.3", [synthetic / f"seed-{seed}" for seed in seeds], TABLE_METRICS),
        ("6.4", [prediction / "prediction"], TABLE_METRICS[:-1]),
    ):
        lines.append(f"Section {section}")
        header = "Policy | Average latency (s) | Mean TTFT (s) | P99 latency (s) | Clearance (s)"
        lines.append(header + (" | Output tokens/s" if section == "6.3" else ""))
        for policy, label in policies.items():
            if section == "6.4" and policy == "wait_fractional_paced_safe":
                continue
            records = []
            for task in tasks:
                path = resolve_log_path(task / "final" / policy / "requests.jsonl")
                meta = read_json(path.with_name("run_meta.json"))
                if meta["status"] != "complete" or meta["policy"] != policy:
                    raise ValueError(f"{path}: expected a completed {policy} run")
                trace = meta["trace_metadata"]
                if trace["request_count"] != meta["request_count"]:
                    raise ValueError(f"{path}: trace and run disagree on request count")
                records.append(request_metrics(path, meta, trace["duration_seconds"], verify_trace=False))
            row = [label]
            for column in columns:
                values = [record[column] for record in records]
                precision = 1 if column in ("clearance", "output_tokens_per_second") else 3
                cell = f"{statistics.mean(values):,.{precision}f}"
                if section == "6.3" and column in ("latency", "clearance"):
                    cell += f" +/- {statistics.stdev(values):,.{precision}f}"
                row.append(cell)
            lines.append(" | ".join(row))
        lines.append("")
    return "\n".join(lines).rstrip()


def summarize_experiment(config_path, check_steps=False):
    """Recompute all configured final runs and aggregate generated seeds."""
    from formal_experiment.run_experiment import load_experiment
    from formal_experiment.validation import read_completed_run

    root, config = load_experiment(config_path)
    run_id = config["run_id"]
    rows, failures, generated = [], [], {}
    for task in config["tasks"]:
        paths = {"run_id": run_id, "task_id": task["id"]}
        task_dir = experiment_path(root, "task_dir", **paths)
        try:
            state = read_json(task_dir / "state.json")
            if state["status"] != "complete":
                raise ValueError("task incomplete")
            assert state["config"] == config and state["task"] == task, "config differs from the executed task"
            assert state["completed_policies"] == list(task["policies"]), "policy order/matrix incomplete"

            if check_steps:
                previous_dir = experiment_path(root, "stage_dir", run_id=run_id, task_id="reference", stage="p2")
                for stage in ("p0", "p1", "p2"):
                    stage_dir = experiment_path(root, "stage_dir", stage=stage, **paths)
                    calibration_policy = read_json(stage_dir / "calibration.json").get("policy", "vllm_default")
                    read_completed_run(
                        experiment_path(root, "policy_records_dir", stage=stage, policy_name=calibration_policy, **paths),
                        trace_path=stage_dir / "trace.jsonl.gz",
                        parameters_path=previous_dir / "parameters.json",
                        engine_config=config["engine"], policy_name=calibration_policy, full=True,
                    )
                    previous_dir = stage_dir

            final_dir = experiment_path(root, "stage_dir", stage="final", **paths)
            p2_dir = experiment_path(root, "stage_dir", stage="p2", **paths)
            for policy in task["policies"]:
                output = experiment_path(root, "policy_records_dir", stage="final", policy_name=policy, **paths)
                run_metadata = read_completed_run(
                    output, trace_path=final_dir / "trace.jsonl.gz",
                    parameters_path=p2_dir / "parameters.json", engine_config=config["engine"],
                    policy_name=policy, full=check_steps,
                )
                trace = run_metadata["trace_metadata"]
                metrics = request_metrics(
                    resolve_log_path(output / "requests.jsonl"), run_metadata, trace["duration_seconds"],
                )
                row = {"task": task["id"], "scenario": task["scenario"], "policy": policy, **metrics}
                rows.append(row)
                if trace.get("rate_model") is not None:
                    generated.setdefault((task["scenario"], policy), []).append(row)
        except (ValueError, KeyError, OSError, AssertionError, TypeError) as error:
            failures.append(f"{task['id']}: {error}")

    if failures:
        raise ValueError("\n".join(failures))

    run_dir = experiment_path(root, "run_dir", run_id=run_id)
    with (run_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("task", "scenario", "policy", "count", *TABLE_METRICS))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"Experiment: {run_id}; {len(config['tasks'])} tasks; {len(rows)} policy runs.",
        "Times are in seconds on the replay clock recorded in run_meta.json.",
        "",
        "task | policy | average latency | mean TTFT | P99 latency | clearance | output tokens/s",
    ]
    for row in rows:
        values = [f"{row[metric]:.6f}" for metric in TABLE_METRICS]
        lines.append(" | ".join([row["task"], row["policy"], *values]))
    if generated:
        lines.extend([
            "",
            "Generated seeds: mean across repetitions. Latency and clearance include sample standard deviations.",
            "P99 latency is computed within each repetition.",
        ])
        for (scenario, policy), entries in generated.items():
            parts = []
            for metric in TABLE_METRICS:
                values = [row[metric] for row in entries]
                value = f"{statistics.mean(values):.6f}"
                if metric in ("latency", "clearance") and len(values) > 1:
                    value += f" +/- {statistics.stdev(values):.6f}"
                parts.append(f"{metric}={value}")
            lines.append(f"{scenario} | {policy} (n={len(entries)}): " + "  ".join(parts))
    (run_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "status": "passed",
        "run_id": run_id,
        "completed_runs": len(rows),
        "step_logs_checked": check_steps,
    }


def plot_prediction_accuracy(prediction_path, output_path):
    """Plot held-out predictions using the paper's 32,768-token prefill chunk."""
    import numpy as np
    from sklearn.metrics import r2_score

    from formal_experiment.policies._service_work import tilde_m

    output_path = Path(output_path)
    if output_path.suffix.lower() != ".pdf":
        raise ValueError("prediction figure output must be a .pdf file")

    chunk_tokens = 32_768
    actual, predicted = [], []
    for row in iter_jsonl(prediction_path):
        prompt = row["input_length"]
        output = row["output_length"]
        output_squared = output**2
        mean = row["observed_mean_o"]
        second = row["observed_second_moment_o"]
        actual.append((output, output_squared, tilde_m(prompt, output, output_squared, chunk_tokens)))
        predicted.append((mean, second, tilde_m(prompt, mean, second, chunk_tokens)))
    if len(actual) < 2:
        raise ValueError("prediction accuracy needs at least two held-out requests")

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    scores = r2_score(actual, predicted, multioutput="raw_values")
    _draw_prediction_figure(actual, predicted, scores, output_path)
    return {
        "count": len(actual),
        "r2": dict(zip(("O", "O2", "m_tilde"), scores.tolist())),
        "output": str(output_path),
    }


def _draw_prediction_figure(actual, predicted, scores, output_path):
    from matplotlib import rc_context
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from matplotlib.figure import Figure

    panels = (
        ("(a) Output\n" + r"length $O$", 1, 10**5, 1),
        ("(b) Squared output\n" + r"length $O^2$", 1, 10**10, 2),
        ("(c) Cumulative KV\n" + r"occupancy $\widetilde{m}$", 1, 10**10, 2),
    )
    blue = LinearSegmentedColormap.from_list("paper_blue", [
        "#eaf0f7", "#d6e1ee", "#c1d2e5", "#a7bfd8", "#83a2c4",
        "#5f86b0", "#46709c", "#375e88", "#254a70",
    ])
    with rc_context({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "axes.labelpad": 2, "pdf.fonttype": 42, "ps.fonttype": 42,
    }):
        figure = Figure(figsize=(6.5, 2.55), layout="constrained")
        axes = figure.subplots(1, 3)
        figure.get_layout_engine().set(w_pad=.025, h_pad=.04, wspace=.025)
        collections = []
        for ax, (title, low, high, tick_step), data, estimates, score in zip(
            axes, panels, actual.T, predicted.T, scores,
        ):
            if min(data.min(), estimates.min()) < low or max(data.max(), estimates.max()) > high:
                raise ValueError(f"{title} contains values outside the paper's plot range [{low}, {high}]")
            log_low, log_high = math.log10(low), math.log10(high)
            density = ax.hexbin(
                data, estimates, xscale="log", yscale="log", gridsize=65,
                extent=(log_low, log_high, log_low, log_high),
                mincnt=1, cmap=blue, linewidths=0, rasterized=True,
            )
            if int(density.get_array().sum()) != len(data):
                raise ValueError(f"{title} could not bin every held-out request")
            collections.append(density)
            ax.plot([low, high], [low, high], "--", color="#d24a3b", linewidth=1, label=r"$y=x$")
            ax.set(xlim=(low, high), ylim=(low, high), xlabel="Actual")
            ax.set_title(title, pad=6)
            ax.set_aspect("equal", adjustable="box")
            ticks = [10.**power for power in range(round(log_low), round(log_high) + 1, tick_step)]
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.tick_params(labelsize=8.5, pad=2)
            ax.legend(
                loc="lower right", bbox_to_anchor=(.99, .015), title=f"$R^2={score:.3f}$",
                title_fontsize=8.5, fontsize=9, alignment="right", frameon=False, borderpad=.15,
                borderaxespad=.2, labelspacing=.35, handlelength=1.5, handletextpad=.5,
            )
        axes[0].set_ylabel("Predicted")
        max_density = max(density.get_array().max() for density in collections)
        norm = LogNorm(vmin=1, vmax=max(2, max_density))
        for density in collections:
            density.set_norm(norm)
        colorbar = figure.colorbar(collections[0], ax=axes, shrink=.60, pad=.018, fraction=.03, aspect=25)
        colorbar.ax.tick_params(labelsize=8.5, pad=2)
        colorbar.set_label("Requests per hexagon", fontsize=9, labelpad=3)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=1200)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("paper-tables", help="recompute the published tables from archived request logs")
    summary = commands.add_parser("summarize", help="recompute every task in the selected config")
    summary.add_argument("--config", type=Path, default=ROOT / "semi-synthetic.json")
    summary.add_argument("--check", action="store_true", help="also validate all calibration and policy step logs")
    figure = commands.add_parser("prediction-figure", help="plot the paper's MLP prediction accuracy")
    figure.add_argument("--predictions", type=Path, required=True, help="held-out predictions in JSONL or JSONL.gz")
    figure.add_argument("--output", type=Path, required=True, help="output PDF path")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "paper-tables":
        print(paper_tables())
        return 0
    if args.command == "prediction-figure":
        result = plot_prediction_accuracy(args.predictions, args.output)
    else:
        result = summarize_experiment(args.config, check_steps=args.check)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
