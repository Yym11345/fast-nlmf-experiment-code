# Fast NLMF and Fast NLMF-BP experiments

Experiment source code for *Fractional-Order Error-Adaptive Learning: A Route to Faster Neural Network Training*. This release contains the experiment implementations and the shared MSE statistics. Run commands from the extracted package root.

```sh
python -m pip install -r requirements.txt
```

Use Python 3.13. The dependency versions were pinned for Python 3.13.9.

| Experiment | Script or entry point |
| --- | --- |
| Linear and Tanh identification | `experiments/sweep_fairness_linear.py` and `experiments/activation_function.py 0.55` |
| Synthetic MLPs | `experiments/mlp_synth_baselines.py`, `experiments/mlp_deep_synth.py`, and the fixed-budget and original FAL-BP implementations in `run_mu1e3.py`, `sweep_fairness_deep_baselines.py`, `sweep_falbp_plain.py` and `falbp.py` |
| Two-hidden-layer normalisation | `python experiments/run_normalisation_ablation.py --out build/normalisation` |
| ETTh1 MLP and LSTM | `experiments/mlp_real_baselines.py` and `experiments/lstm.py` |
| Linear sensitivity to the base order | `python experiments/alpha_sensitivity.py full` |
| Paired CPU time to target | `python experiments/measure_time_to_target.py --out build/timing` |
| Three core methods through 400,000 samples | `python experiments/replay_m2_core.py --out build/m2-core` |

For the ETTh1 experiments, first run `python experiments/fetch_etth1.py` to download and verify the original CSV from [Haoyi Zhou et al.'s ETT repository](https://github.com/zhouhaoyi/ETDataset). Synthetic inputs are generated within the scripts from the recorded seeds. Section 5 of the paper gives the reported settings. Some original scripts also expose legacy diagnostic or sweep modes.

The commands generate new outputs. Full runs can take substantial time. CPU timings depend on the machine. The code package supplies no archived result files.
