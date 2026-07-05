from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cloudpulse.config import NUMERIC_COLUMNS, USER_COL


@dataclass
class SpikeConfig:
    user_id: str
    start_timestamp: pd.Timestamp
    duration_minutes: int
    cpu_multiplier: float = 1.8
    memory_multiplier: float = 1.6
    disk_multiplier: float = 1.8
    network_multiplier: float = 1.7


def inject_spike(df: pd.DataFrame, config: SpikeConfig) -> tuple[pd.DataFrame, pd.Index]:
    output = df.copy()
    end_timestamp = config.start_timestamp + pd.Timedelta(minutes=config.duration_minutes - 1)
    mask = (
        (output[USER_COL] == config.user_id)
        & (output["Timestamp"] >= config.start_timestamp)
        & (output["Timestamp"] <= end_timestamp)
    )
    impacted = output.index[mask]
    if len(impacted) == 0:
        return output, impacted

    output.loc[impacted, "CPU_Usage"] *= config.cpu_multiplier
    output.loc[impacted, "Memory_Usage"] *= config.memory_multiplier
    output.loc[impacted, "Disk_IO"] *= config.disk_multiplier
    output.loc[impacted, "Network_IO"] *= config.network_multiplier

    # Cap simulated values to realistic dashboard range.
    output.loc[impacted, NUMERIC_COLUMNS] = output.loc[impacted, NUMERIC_COLUMNS].clip(lower=0, upper=100)
    output.loc[impacted, "Simulated_Spike"] = 1
    output["Simulated_Spike"] = output.get("Simulated_Spike", 0).fillna(0).astype(int)
    return output, impacted


def inject_random_spikes(
    df: pd.DataFrame,
    n_spikes: int = 5,
    duration_minutes: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    output = df.copy()
    output["Simulated_Spike"] = 0
    users = output[USER_COL].unique().tolist()

    for _ in range(n_spikes):
        user_id = str(rng.choice(users))
        user_data = output[output[USER_COL] == user_id]
        if user_data.empty:
            continue
        start_row = user_data.sample(1, random_state=int(rng.integers(0, 1_000_000))).iloc[0]
        config = SpikeConfig(
            user_id=user_id,
            start_timestamp=pd.Timestamp(start_row["Timestamp"]),
            duration_minutes=duration_minutes,
            cpu_multiplier=float(rng.uniform(1.5, 2.4)),
            memory_multiplier=float(rng.uniform(1.3, 2.0)),
            disk_multiplier=float(rng.uniform(1.4, 2.2)),
            network_multiplier=float(rng.uniform(1.4, 2.5)),
        )
        output, _ = inject_spike(output, config)
    return output
