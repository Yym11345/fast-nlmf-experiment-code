# Fast NLMF and Fast NLMF-BP experiments

Source code for *Fractional-Order Error-Adaptive Learning: A Route to Faster Neural Network Training*.

**Use v1.0.1 for Tables 3 and 6A.** This release replaces the output-error power rule previously labelled FAL-BP in v1.0.0 with the online, parameter-wise Wang update. It also adds the 100 matched two-hidden-layer timing runs. The earlier 30-run timing tasks remain available separately.

## Getting started

Use Python 3.13 from the repository or extracted ZIP root. The pinned packages were tested with CPython 3.13.9. All commands below use paths relative to that root.

```sh
python -m pip install -r requirements.txt
python experiments/check_updates.py
```

The short check compares NumPy and compiled Wang updates at all three depths, including final weights and biases. It also checks each method's first crossing on one matched timing group. The first call includes Numba compilation. No archived data or results are needed.

## Table 3 · Fixed-budget MLPs

Choose one command. The first reconstructs the whole table, including the reference levels. The shorter second command trains Wang FAL-BP alone.

```sh
python experiments/table3_all.py --run > table3.csv
python experiments/table3_falbp.py --run > table3_falbp.csv
```

Each command prints CSV to standard output. The full run processes 2,400 trajectories of 100,000 samples and may take substantial time. Each method within a run receives the same inputs, targets and initial parameters.

| Hidden layers | Runs | Target | Methods |
| --- | ---: | ---: | --- |
| 1 | 300 | −19 dB | NLMS-BP, NLMF-BP, Fast NLMF-BP, Wang FAL-BP |
| 2 and 3 | 100 each | −15 dB | The same four plus momentum SGD and Adam |

- The one-hidden-layer inputs use seeds 0 through 299. The deeper tasks use separate streams for the first and second 50,000 observations and share the input and noise draws across depths within each run.
- The core methods use a step size of 0.001. The rates for Wang FAL-BP, momentum SGD and Adam are 0.0003, 0.00003 and 0.00001. The fractional base order is 0.95.
- The online adaptation of [Wang et al. (2017)](https://doi.org/10.1016/j.neunet.2017.02.007), Eqs. (20) and (24), uses tanh hidden layers and a linear readout. Each ordinary gradient of the half-squared error is multiplied by `(parameter - c)**(1 - alpha) / Gamma(2 - alpha)`. The minimum `c` spans all active weights and biases before the update. The update excludes padding and has no layer-energy denominator.
- [wang_kernel.py](experiments/wang_kernel.py) and [falbp_wang.py](experiments/falbp_wang.py) return pre-update squared errors. The compatibility adapters in [falbp.py](experiments/falbp.py) retain the original trainers' half-squared error convention.

The first complete trailing window of 500 errors whose mean is at or below the threshold determines `samples_to_target` on the ensemble curve. The value includes the window's last sample. The column `n_reached` counts individual runs that reach the target. The terminal level uses the mean of the last 10,000 ensemble errors before conversion to dB. Drift compares this level to the preceding 10,000 samples. Gap subtracts the arithmetic mean of the three core terminal levels in dB at the same depth. The Wang-only command uses saved scalar reference levels solely for Gap. The full command computes them directly from the paired runs.

## Table 6A · CPU time to target

```sh
python experiments/run_matched_timing.py --out build/matched
python experiments/measure_time_to_target.py --out build/base
```

Use a new output directory for each run. The first command runs 100 matched groups on a 4–16–16–1 network with μ = 0.001, α = 0.95 and ε = 1e−6. The second runs the original 30 groups per task for linear identification, one hidden layer and two hidden layers at the base settings.

The matched command regenerates the first 100,000 samples locally. An untimed compiled pass locates the first complete 500-sample trailing window at or below −15 dB separately for each method. After three warm-up rounds of 2,000 samples, the single-threaded NumPy trainers run once per group and method in balanced order (seed 2028). Timing includes initialization, prediction, error recording and updates through the crossing sample. Data generation, locating the crossing and verification are outside the timer.

The matched output includes `protocol.json`, training prefixes, `per_run.csv`, `method_summary.csv`, `paired_runs.csv` and `paired_summary.csv`. The speed comparison takes quartiles of within-group baseline-to-Fast ratios. Check the sample counts and method order for reproducibility. Elapsed times vary with hardware and system load.

### Optional long-run check

The matched command alone measures time to target. To also verify the steady-state criteria at 350,000 and 400,000 samples and cross-check all 300 first crossings, generate the three core methods' long runs first. This takes longer and requires about 1 GB of free disk space for the replay.

```sh
python experiments/replay_m2_core.py --out build/m2-core
python experiments/run_matched_timing.py --steady-dir build/m2-core --out build/matched-checked
```

## Other experiments

| Experiment | Script or entry point |
| --- | --- |
| Linear and tanh identification | `experiments/sweep_fairness_linear.py` and `python experiments/activation_function.py 0.55` |
| Linear sensitivity to the base order | `python experiments/alpha_sensitivity.py full` |
| Two-hidden-layer normalisation | `python experiments/run_normalisation_ablation.py --out build/normalisation` |
| ETTh1 MLP and LSTM | `experiments/mlp_real_baselines.py` and `experiments/lstm.py` |
| Per-update timing | `experiments/benchmark_runtime.py` |
| Shared MSE statistics | `scripts/paper_metrics.py` |

For ETTh1, first run `python experiments/fetch_etth1.py` to download and verify the original CSV from [Haoyi Zhou et al.'s ETT repository](https://github.com/zhouhaoyi/ETDataset). The older MLP trainer and sweep scripts include diagnostic modes with other budgets, streams and smoothing conventions. Use the dedicated commands above for Tables 3 and 6A. The package contains code and documentation only.
