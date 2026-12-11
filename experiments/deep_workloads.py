"""Historical deep paired inputs and atomic archive writes."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from mlp_deep_synth import make_student_init, make_teacher, teacher_output, train_mlp_deep

N, PREFIX = 100_000, 50_000
DEPTHS = (2, 3)


def deep_input():
    original = np.random.RandomState(0)
    extension = np.random.RandomState(1)
    for run in range(100):
        x_prefix = original.randn(PREFIX, 4)
        noise_prefix = np.sqrt(1e-5) * original.randn(PREFIX)
        x_extra = extension.randn(N-PREFIX, 4)
        noise_extra = np.sqrt(1e-5) * extension.randn(N-PREFIX)
        x = np.concatenate((x_prefix, x_extra))
        for depth in DEPTHS:
            teacher = make_teacher(original, depth, 4, 16)
            init = make_student_init(original, depth, 4, 16)
            desired = np.concatenate((teacher_output(x_prefix, teacher, depth) + noise_prefix,
                                      teacher_output(x_extra, teacher, depth) + noise_extra))
            widths = np.array([4] + [16]*depth + [1])
            weights = np.zeros((depth+1, 16, 16))
            bias = np.zeros((depth+1, 16))
            for layer, (w, b) in enumerate(init):
                weights[layer, :w.shape[0], :w.shape[1]] = w
                bias[layer, :len(b)] = b
            yield run, depth, x, desired, weights, bias, widths, init


def atomic_npz(path, **arrays):
    temporary = path.with_suffix(".pending.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)
