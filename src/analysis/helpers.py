"""Some additional helper functions for analyzing systems."""

import random
import numpy as np

import pandas as pd

from analysis.ib import ib_encoder_to_point
from misc import util


def alt_encoders_to_df(
    encoders: np.ndarray, meaning_dists: np.ndarray, prior: np.ndarray
) -> pd.DataFrame:
    """Convert an array of alternative encoders (to the original emergent ones) to a dataframe.

    Args:
        encoders: an array of shape `(num_beta, num_meanings, num_words)`

        meaning_dists: the meaning distributions p(y|x) that characterize the domain

        prior: the prior over meanigns p(x) that characterizes the domain

    Returns:
        a pd.DataFrame with columns ["complexity", "accuracy", "distortion", "mse", "run"]
    """
    return util.points_to_df(
        points=[
            (
                *ib_encoder_to_point(
                    prior, meaning_dists, encoders[i]
                ),  # comp, acc, distortion
                None,  # mse
                i,  # run
            )
            for i in range(len(encoders))
        ],
        columns=["complexity", "accuracy", "distortion", "mse", "run"],
    )


def finite_sample_encoder(encoder: np.ndarray, num_samples: int) -> np.ndarray:
    """Construct a corrupted version of an emergent encoder via finite sampling.

    Args:
        encoder: the encoder to treat as the 'ground truth' from which a new encoder will be constructed via finite samples.

        num_samples: the number of samples to use for reconstruction. With enough samples the original encoder is reconstructed.

    Returns:
        the approximated encoder via finite sampling
    """
    sampled_encoder = []
    for row in encoder:
        # sample
        indices = random.choices(
            population=range(len(row)),
            weights=row,
            k=num_samples,
        )
        # count
        sampled_row = np.zeros_like(row)
        for idx in indices:
            sampled_row[idx] += 1
        # normalize
        sampled_row /= sampled_row.sum()
        sampled_encoder.append(sampled_row)

    return np.stack(sampled_encoder)

def measure_synonymy(encoder: np.ndarray) -> tuple[float]:

    # 1. Marginals and active filtering
    P_m = np.ones(encoder.shape[0]) / encoder.shape[0]
    P_w = np.dot(P_m, encoder)
    active_idx = np.where(P_w > 1e-4)[0]
    
    # 2. Posterior P(M|W)
    S_act = encoder[:, active_idx]
    P_w_act = P_w[active_idx]
    P_M_W = (S_act * P_m[:, np.newaxis]) / P_w_act[np.newaxis, :]
    P_M_W_norm = P_M_W / P_M_W.sum(axis=0, keepdims=True)
    
    # 3. Stable Vectorized JSD
    P_safe = np.clip(P_M_W_norm, 1e-15, 1.0)
    P_safe /= P_safe.sum(axis=0, keepdims=True)
    
    M = 0.5 * (P_safe[:, :, np.newaxis] + P_safe[:, np.newaxis, :])
    kl_p = np.sum(P_safe[:, :, np.newaxis] * np.log2(P_safe[:, :, np.newaxis] / M), axis=0)
    kl_q = np.sum(P_safe[:, np.newaxis, :] * np.log2(P_safe[:, np.newaxis, :] / M), axis=0)
    jsd_mat = np.clip(0.5 * (kl_p + kl_q), 0.0, 1.0)
    
    triu = jsd_mat[np.triu_indices(len(active_idx), k=1)]
    syn_pairs = np.sum(triu < 0.01)
    tot_pairs = len(triu)

    active_signals = len(active_idx)
    mean_jsd = np.mean(triu)
    syn_pairs_fraction = syn_pairs/tot_pairs

    return active_signals, mean_jsd, syn_pairs_fraction

