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

def measure_synonymy(encoder: np.ndarray, p_w_threshold: float = 1e-3) -> tuple[float]:
    num_meanings = encoder.shape[0]
    P_m = np.ones(num_meanings) / num_meanings
    
    # 1. Compute marginal word probabilities P(W)
    P_w = np.dot(P_m, encoder)
    
    # 2. Filter out truly active words
    active_idx = np.where(P_w > p_w_threshold)[0]
    n_active = len(active_idx)
    
    # Edge case: If fewer than 2 active words, synonymy is undefined/zero
    if n_active < 2:
        return n_active, 1.0, 0.0
    
    # 3. Compute Bayes posterior P(M|W) safely without uniform clipping
    S_act = encoder[:, active_idx]
    P_w_act = P_w[active_idx]
    
    # P(M|W) = P(W|M) * P(M) / P(W)
    P_M_W = (S_act * P_m[:, np.newaxis]) / P_w_act[np.newaxis, :]
    
    # Ensure exact column normalization
    col_sums = P_M_W.sum(axis=0, keepdims=True)
    col_sums[col_sums == 0] = 1.0  # Safeguard against zero columns
    P_M_W = P_M_W / col_sums
    
    # 4. Numerically stable JSD (base 2)
    # Mask zeros in log2 to avoid log(0) without corrupting distribution shapes
    M = 0.5 * (P_M_W[:, :, np.newaxis] + P_M_W[:, np.newaxis, :])
    
    # P * log2(P / M) handling zeros cleanly
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio_p = np.where(P_M_W[:, :, np.newaxis] > 0, P_M_W[:, :, np.newaxis] / M, 1.0)
        ratio_q = np.where(P_M_W[:, np.newaxis, :] > 0, P_M_W[:, np.newaxis, :] / M, 1.0)
        
        kl_p = np.sum(np.where(P_M_W[:, :, np.newaxis] > 0, P_M_W[:, :, np.newaxis] * np.log2(ratio_p), 0.0), axis=0)
        kl_q = np.sum(np.where(P_M_W[:, np.newaxis, :] > 0, P_M_W[:, np.newaxis, :] * np.log2(ratio_q), 0.0), axis=0)
    
    jsd_mat = np.clip(0.5 * (kl_p + kl_q), 0.0, 1.0)
    
    # Extract upper triangle
    triu_indices = np.triu_indices(n_active, k=1)
    triu_jsd = jsd_mat[triu_indices]
    
    syn_pairs = np.sum(triu_jsd < 0.01)
    tot_pairs = len(triu_jsd)
    
    mean_jsd = float(np.mean(triu_jsd))
    syn_pairs_fraction = float(syn_pairs / tot_pairs) if tot_pairs > 0 else 0.0

    return n_active, mean_jsd, syn_pairs_fraction