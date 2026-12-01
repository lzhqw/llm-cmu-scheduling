# Asymptotic Optimality of cμ-Rule for LLM Inference Scheduling under Memory Constraint

This source release implements the scheduling policies and GPU experiments in Sections 6.3 and 6.4. The archived request logs in this release reproduce both scheduling tables. Run the commands below from the directory containing `formal_experiment/`.

## Environment

Use a Linux GPU machine with `uv` installed and network access to ModelScope. The setup script downloads Llama 3.1 8B Instruct into `formal_experiment/Model/Llama-3.1-8B-Instruct/`.

```bash
bash formal_experiment/environment/build_environment.sh
source formal_experiment/.venv/bin/activate
```

## Workload inputs

To regenerate the workloads and recalibrate the policies from raw data, download the raw JSONL files into `formal_experiment/data/` using the filenames listed below. The data manifest records the source revision. [Qwen-Bailian dataset at that revision](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912)

| Section | Configuration | Required inputs |
| --- | --- | --- |
| 6.3 · Semi-synthetic To-B | `semi-synthetic.json` | `qwen_traceB_blksz_16.jsonl` |
| 6.4 · Mixed production trace | `prediction.json` | The To-B file above, plus `qwen_traceA_blksz_16.jsonl`, `qwen_thinking_blksz_16.jsonl`, and `qwen_coder_blksz_16.jsonl` |

To regenerate the Section 6.4 workload, train the output-length predictor and prepare the replay input.

```bash
python -m formal_experiment.prepare_output_prediction --config formal_experiment/prediction.json
```

## Run an experiment

Select the configuration, calibrate the reference, and run its tasks. For Section 6.3, the runner automatically calibrates the WAIT interval for each task.

```bash
config=formal_experiment/semi-synthetic.json  # Use formal_experiment/prediction.json for Section 6.4.
python -m formal_experiment.run_experiment --config "$config" --reference-only &&
python -m formal_experiment.run_experiment --config "$config"
```

To submit through Slurm, use array indices 0–7 for the eight Section 6.3 seeds or index 0 for the single Section 6.4 workload.

```bash
array=0-7  # Set to 0 for Section 6.4.
sbatch --wait --array=0 formal_experiment/jobs/run_experiment.sbatch "$config" --reference-only &&
sbatch --array="$array" formal_experiment/jobs/run_experiment.sbatch "$config"
```

## Reproduce the scheduling results in Sections 6.3 and 6.4

From the repository root, run the following command on a CPU with Python and NumPy installed. It reads the archived request logs and prints both scheduling tables.

```bash
python -m formal_experiment.analyze_results paper-tables
```

The completed GPU runs are in `formal_experiment/runs/semi-synthetic/` (Section 6.3, eight seeds and five policies) and `formal_experiment/runs/prediction/` (Section 6.4, one trace and four policies). Each directory includes the original `metrics.csv` and `summary.txt`.

## Mean `schedule()` time on an NVIDIA H800 (ms/call)

| Setting | cμ | SVF | MC-SF | WAIT-frac | vLLM (native) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Semi-synthetic To-B | 0.9997 | 1.0018 | 1.0078 | 0.9127 | 0.7349 |
| Real To-B (predicted output moments) | 0.9255 | 0.9307 | 0.9097 | Not run | 0.6695 |

## Files

| Path inside `formal_experiment/` | Purpose |
| --- | --- |
| `policies/`, `scheduler_adapter.py` | Scheduling decisions and vLLM integration |
| `generate_trace.py`, `prepare_output_prediction.py` | Trace generation and output-length prediction |
| `run_experiment.py`, `calibration.py`, `evaluate_policy.py` | Reference calibration, task execution and policy replay |
| `analyze_results.py` | Metrics and figures from experiment outputs |
| `runs/` | Final request logs, run metadata, and scheduling results for Sections 6.3 and 6.4 |
| `data/source_manifest.json`, `data/LICENSE` | Trace filenames, dataset revision and dataset license |
| `environment/`, `jobs/` | Environment setup and Slurm launcher |
