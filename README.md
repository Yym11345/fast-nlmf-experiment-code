# Fast NLMF and Fast NLMF-BP experiments

Source code for *Fractional-Order Error-Adaptive Learning: A Route to Faster Neural Network Training*.

This source tree combines the [v1.0.1 experiments](https://github.com/Yym11345/fast-nlmf-experiment-code/releases/tag/v1.0.1) with the long runs in Table 3B and the order sweeps in Figure 6. The additional scripts use the same NumPy data generator and Numba update kernels. The fixed-budget comparison uses the parameter-wise Wang update, including biases.

## Getting started

Use Python 3.13 from the repository or extracted ZIP root. The pinned packages were tested with CPython 3.13.9. All commands below use paths relative to that root.

```sh
python -m pip install -r requirements.txt
python experiments/check_updates.py
```

The short check compares NumPy and compiled Wang updates at all three depths, including final weights and biases. It also checks each method's first crossing on one matched timing group. The first call includes Numba compilation. No archived data or results are needed.

## Tables 1 and 2 · Base settings

Run the commands from the repository root. The synthetic tasks generate their own observations. The ETTh1 scripts use a local copy of the upstream data. The download command checks its SHA-256 digest.

~~~sh
python experiments/sweep_fairness_linear.py
python experiments/activation_function.py 0.55
python experiments/mlp_synth_baselines.py
python experiments/mlp_deep_synth.py
python experiments/fetch_etth1.py
python experiments/mlp_real_baselines.py
python scripts/manuscript_tables.py 2
~~~

The first two training commands correspond to Figure 3. The next two produce the synthetic MLP curves for Figure 4. The ETTh1 MLP corresponds to Figure 5a. To inspect selected tasks, append the option --tasks followed by any of linear, tanh, M1, M2, M3 or ETTh1 to the last command.

The summary reads the ensemble curves under experiments/results. It doubles the stored half-squared prediction errors for the MLPs, averages full trailing windows of 500 samples (1,000 for the ETTh1 MLP) and uses the last 10% of samples for terminal MSE. It computes these quantities in linear units before converting to dB. NR denotes no crossing. Diagnostic plots from the trainers may use different smoothing.

The base synthetic MLP setting uses a step size of 0.0001 and a base order of 0.95. The one-hidden-layer network uses 300 runs of 100,000 samples. Both deeper networks use 100 runs of 50,000 samples per depth. The separate comparison below uses a different step size and budget from the first update.

## Table 3A · Fixed-budget MLPs

Choose one command. The first reconstructs the fixed-budget comparison, including the reference levels. The shorter second command trains Wang FAL-BP alone.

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

The first complete trailing window of 500 errors whose mean is at or below the threshold determines `samples_to_target` on the ensemble curve. The value includes the window's last sample. The column `n_reached` counts individual runs that reach the target. The terminal level uses the mean of the last 10,000 ensemble errors before conversion to dB. Drift compares this level to the preceding 10,000 samples. Gap subtracts the arithmetic mean of the three core terminal levels in dB at the same depth. Only the full comparison computes the reference and gap, directly from its paired runs. The Wang-only command reports the crossing, terminal MSE and drift.

## Table 3B and Section 5.3.4 · Long-run checks

Run these commands from the repository root. Each command generates its inputs and starts from the initial parameters. Use fresh output directories. These are full CPU experiments.

~~~sh
python experiments/run_depths.py --depth 1 --out results/M1
python experiments/run_depths.py --depth 2 --out results/M2
python experiments/run_depths.py --depth 3 --out results/M3
python experiments/run_mlp_orders.py --task M3-long --out results/long --workers 4
python scripts/manuscript_tables.py 3B
~~~

The last command prints the three rows of Table 3B. It uses the first ensemble crossings in the shared 100,000-sample prefix and computes 100 × (1 − Fast count / baseline count). A blank follow-up field denotes an untested depth.

The first three commands each produce summary.csv through 400,000 observations. The last command regenerates depth 3 through 500,000 observations and writes checkpoints.csv. The two depth-3 runs share the same first 400,000 observations. Use all 300 runs at depth 1 and all 100 at each deeper setting for the table. The reduced sets omit the first five runs at depth 1 or the first ten at depths 2 and 3, which were used for step-size screening.

At each checkpoint N, average the final N/10 pre-update squared errors over runs and samples before converting to dB. Compute each method's gap from the mean of the three terminal dB values. Drift is the dB change from the preceding window of the same length, scaled by 10000/(N/10). All three core methods must have absolute drift at most 0.05 dB per 10,000 samples and absolute gap at most 0.35 dB at both checkpoints. Assess 350,000 and 400,000 together. Assess the depth-3 follow-up at 450,000 and 500,000 separately. The final span is the maximum minus minimum of the three terminal dB levels at the last checkpoint for that depth.

## Table 4 and Figure 5b · One-step forecasting

After fetching ETTh1, run the following command.

~~~sh
python experiments/lstm.py
~~~

The trainer writes experiments/results/table4.csv. For each seed and method, it selects the lower validation MSE at epochs 60 and 70, then takes the corresponding test MSE and MAE. It reports means and sample standard deviations across seeds 42–46 in units of 0.001. The validation target for each seed is its NLMS LSTM's epoch-70 validation MSE. The file gives attainment counts and the median and range of first crossing epochs among seeds that reach the target. Blank epoch fields mean that no seed reached it. The other checkpoint summaries are diagnostics.

## Figure 6 and Section 5.5 · MLP order sweeps

~~~sh
python experiments/run_mlp_orders.py --task M2-alpha --out results/alpha2 --workers 4
python experiments/run_mlp_orders.py --task M3-alpha --out results/alpha3 --workers 4
python experiments/plot_mlp_orders.py
~~~

The plotting command reads the two ensemble.csv files above and saves Fig6.pdf in the repository root. Each sweep uses the same 100 paired groups across six orders, a common step size of 0.001 and a 100,000-sample budget. The reduced set uses the last 90 groups. This comparison measures initial target attainment. Use the separate long-run checks for terminal drift.

## Section 5.6 · CPU time to target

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

## Additional commands

| Protocol | Command |
| --- | --- |
| Section 5.2, alternate tanh base order | python experiments/activation_function.py 0.50 |
| Section 5.3.1, two-hidden-layer normalisation | python experiments/run_normalisation_ablation.py --out build/normalisation |
| Section 5.6, per-update cost | python experiments/benchmark_runtime.py |

Run the ETTh1 download before benchmarking the recurrent model. The per-update benchmark includes initialisation. Use its median time column. The matched timing scripts above measure time through each run's first crossing.

The repository contains code and documentation. Generated datasets, training curves, tables, plots and run logs stay local.
