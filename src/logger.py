from dataclasses import asdict
from pathlib import Path

import numpy as np


class DataLogger:
    def __init__(self, controller_type: str, scenario: str):
        self.controller_type = controller_type
        self.scenario = scenario
        self.rows = []

    def log(self, state, command, env_info, control):
        row = {}
        row.update(asdict(state))
        row.update(
            {
                "v_ref": command.v_ref,
                "x_ref": command.x_ref,
                "body_height_ref": command.body_height_ref,
                "ground_z": env_info.ground_z,
                "ground_slope": env_info.ground_slope,
                "disturbance_force_x": env_info.disturbance_force_x,
                "tau_wheel": control.tau_wheel,
                "tau_knee": control.tau_knee,
                "tau_hip": control.tau_hip,
            }
        )
        self.rows.append(row)

    def save(self, output_path, metadata=None):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        if not self.rows:
            raise RuntimeError("No log data to save.")

        keys = self.rows[0].keys()
        data = {key: np.array([row[key] for row in self.rows]) for key in keys}
        data["controller_type"] = np.array(self.controller_type)
        data["scenario"] = np.array(self.scenario)
        if metadata:
            for key, value in metadata.items():
                data[key] = np.array(value)
        np.savez(output_path, **data)
