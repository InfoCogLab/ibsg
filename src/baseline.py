"""Generate a baseline by randomly permuting the emergent encoders. This script is basically a copy of measure.py but targets permutations of the emergent encoders instead of the encoders."""


import hydra
import os

import numpy as np
import pandas as pd

from omegaconf import DictConfig

from analysis import helpers
from analysis.simulation_measuring import (
    get_optimal_encoders_eu,
    measure_encoders,
)
from game.game import Game
from misc import util, vis
from tqdm import tqdm

from scipy.special import softmax

def permute_encoder_random(encoder: np.ndarray) -> np.ndarray:
    """Randomly permute the indices of the meanings M in a (M,W) stochastic matrix."""
    return encoder[np.random.permutation(encoder.shape[0])]


def sweep_tau(
    g: Game,
    trajectory_encoders: dict,
    trajectory_decoders: dict,
    steps_recorded: list,
    optimal_encoders: np.ndarray,
    betas: np.ndarray,
    curve_data: pd.DataFrame,
    taus = np.logspace(0, 2, 10),
) -> tuple:

    all_traj_data = []
    all_fitted = []

    for tau in tqdm(taus, desc="annealing tau for permutations"):
        # Permute encoders
        trajectory_encoders_permuted = dict(
            run_0=np.array(
                [permute_encoder_softmax(enc, np.arange(len(g.universe)), tau) 
                for enc in trajectory_encoders["run_0"]]
            )
        )

        # Get all measurements

        optima_eus: list[float] = get_optimal_encoders_eu(g, optimal_encoders)
        measurement = measure_encoders(
            g,
            trajectory_encoders_permuted,
            trajectory_decoders,
            steps_recorded,
            optimal_encoders,
            betas,
            curve_data,
            optima_eus,
        )
        traj_data: pd.DataFrame = measurement.trajectory_dataframe
        fitted_optima: np.ndarray = measurement.fitted_encoders

        traj_data["tau"] = tau

        all_traj_data.append(traj_data)
        all_fitted.append(fitted_optima)

    return pd.concat(all_traj_data), np.array(all_fitted)

def permute_encoder_softmax(pW_M: np.ndarray, meanings: np.ndarray, tau: float) -> np.ndarray:
    """
    Permute the rows of a stochastic matrix based on a conditional softmax distribution,
    sampling without replacement.
    
    Args:
        encoder (np.ndarray): A stochastic matrix where rows sum to 1.
        meanings (list or np.ndarray): A list of meanings corresponding to the rows.
        tau (float): The temperature parameter controlling randomness.
    
    Returns:
        np.ndarray: A new stochastic matrix with permuted rows.
    """
    n = len(meanings)  # Number of meanings
    
    # Initialize variables for permutation
    available_indices = list(range(n))  # Indices not yet selected
    permuted_matrix = np.zeros_like(pW_M)  # Resultant permuted matrix
    
    for i, m in enumerate(meanings):
        # Compute distances only for remaining indices
        distances = np.array([(m - meanings[j]) ** 2 for j in available_indices])
        
        # Compute softmax probabilities for available meanings
        probabilities = softmax(1/tau *-distances)
        
        # Sample a new index from the available indices based on the probabilities
        sampled_idx = np.random.choice(available_indices, p=probabilities)
        
        # Assign the corresponding row to the permuted matrix
        permuted_matrix[i] = pW_M[sampled_idx]
        
        # Remove the sampled index from available indices
        available_indices.remove(sampled_idx)
    
    return permuted_matrix

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(config: DictConfig):
    util.set_seed(config.seed)
    g = Game.from_hydra(config)

    # helper function to load the right files
    cwd = os.getcwd()
    fps = config.filepaths
    fullpath = lambda fn: os.path.join(cwd, fn)

    ##########################################################################
    # Load
    ##########################################################################

    trajectory_encoders: dict[str, np.ndarray] = np.load(
        fps.trajectory_encoders_save_fn
    )
    trajectory_decoders: dict[str, np.ndarray] = np.load(
        fps.trajectory_decoders_save_fn
    )    
    steps_recorded: dict[str, np.ndarray] = np.load(fps.steps_recorded_save_fn)

    # Optimal Data
    betas = np.load(util.get_bound_fn(config, "betas"))
    optimal_encoders = np.load(util.get_bound_fn(config, "encoders"))  # ordered by beta
    curve_fn = util.get_bound_fn(config, "ib")
    curve_data = pd.read_csv(curve_fn)    

    traj_data, fitted_optima = sweep_tau(
        g,
        trajectory_encoders, 
        trajectory_decoders, 
        steps_recorded, 
        optimal_encoders, 
        betas,
        curve_data,
        # taus=,
    )

    ##########################################################################
    # Write data
    ##########################################################################

    util.save_points_df(
        fullpath(fps.permuted_trajectory_points_save_fn), 
        traj_data,
    )

    # Save fitted optima for a trajectory to npz binary
    np.savez_compressed(
        fps.permuted_nearest_optimal_save_fn,
        **{f"run_{run_i}": encs for run_i, encs in enumerate(fitted_optima)},
    )
    print(f"Saved all fitted optima across rounds and runs to {os.path.join(os.getcwd(), fps.permuted_nearest_optimal_save_fn)}")


if __name__ == "__main__":
    main()