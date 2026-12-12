"""Compatibility imports for online Wang FAL-BP in the synthetic MLPs.

For the fixed-budget comparison use table3_falbp.py. The MLP adapters
preserve the trainers' half-squared error convention. train_numpy returns
the full squared error and final layer parameters.
"""
from falbp_wang import train_mlp_deep_falbp_plain, train_mlp_falbp_plain, train_numpy

train_mlp_falbp = train_mlp_falbp_plain

__all__ = ["train_numpy", "train_mlp_falbp", "train_mlp_falbp_plain",
           "train_mlp_deep_falbp_plain"]
