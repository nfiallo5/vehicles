"""
src/loading/dataset.py

Train/test split for the truck-assignment classifiers (Bloque B, Tarea #4).

Reuses data/episodes/episode_vehicles.parquet (see build_scenarios.py /
scenarios.py). Splitting is done by `episode_id`, not by row: vehicles in
the same episode share one synthetic truck fleet and one jointly-optimal
labeling (the labeler solves all vehicles in an episode together, see
labeler.py), so a row-level random split would put some vehicles from an
episode in train and others in test -- leaking that episode's specific
fleet realization across the split. Grouping by episode_id keeps every
episode entirely on one side.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

TEST_SIZE = 0.2
RANDOM_STATE = 42

# Matches N_TRUCKS_RANGE=(1, 4) in scenarios.py -- the max fleet size any
# episode can have, so cap_truck_1..cap_truck_4 is a fixed-width feature set.
FLEET_CAP_SLOTS = 4


def train_test_split_by_episode(
    vehicles_df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group-split `vehicles_df` by `episode_id`. Returns (train_df, test_df)."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(vehicles_df, groups=vehicles_df["episode_id"]))
    return vehicles_df.iloc[train_idx].copy(), vehicles_df.iloc[test_idx].copy()


def add_fleet_features(vehicles_df: pd.DataFrame, episodes_df: pd.DataFrame) -> pd.DataFrame:
    """Join per-episode fleet info onto each vehicle row.

    `clase` + `canton` alone don't say anything about *what the vehicle is
    being fit into* -- CAMION_1 in an episode with capacities [3.2, 6.9, 7.4,
    3.3] and CAMION_1 in [9.0, 9.0] look identical without this. Adds
    `n_trucks` and one capacity column per truck slot (`cap_truck_1..4`,
    padded with 0.0 for episodes with fewer than FLEET_CAP_SLOTS trucks --
    "this truck doesn't exist" is a valid, informative value, not a missing
    one). This is not leakage: fleet capacities are part of the problem
    instance, known before any assignment is made.
    """
    caps = pd.DataFrame(
        episodes_df["truck_capacities"]
        .apply(lambda caps: (list(caps) + [0.0] * FLEET_CAP_SLOTS)[:FLEET_CAP_SLOTS])
        .tolist(),
        columns=[f"cap_truck_{i + 1}" for i in range(FLEET_CAP_SLOTS)],
        index=episodes_df.index,
    )
    fleet = pd.concat([episodes_df[["episode_id", "n_trucks"]], caps], axis=1)
    return vehicles_df.merge(fleet, on="episode_id", how="left", validate="many_to_one")
