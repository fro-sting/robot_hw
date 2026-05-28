import math
from typing import Dict, Tuple

import numpy as np


def terrain_height(x: float) -> float:
    return 0.02 * math.sin(2.0 * math.pi * x / 1.5) + 0.01 * math.sin(
        2.0 * math.pi * x / 0.5
    )
    # return 0.04 * math.sin(2.0 * math.pi * x / 1.8) + 0.02 * math.sin(
    #     2.0 * math.pi * x / 0.6
    # )


def ground_height(x: float) -> float:
    return terrain_height(x)


def ground_slope(x: float) -> float:
    eps = 1e-3
    return (ground_height(x + eps) - ground_height(x - eps)) / (2.0 * eps)


def generate_hfield_xml(
    length: float = 30.0,
    width: float = 1.0,
    nx: int = 801,
    ny: int = 5,
    base_depth: float = 0.08,
) -> Tuple[str, str, Dict]:
    xs = np.linspace(0.0, length, nx)
    heights = np.array([terrain_height(float(x)) for x in xs], dtype=float)
    z_min = float(np.min(heights))
    z_max = float(np.max(heights))
    z_range = max(z_max - z_min, 1e-9)

    normalized = (heights - z_min) / z_range
    elevation = np.tile(normalized, (ny, 1))
    elevation_text = " ".join(f"{value:.8f}" for value in elevation.ravel())

    asset_xml = (
        f'<hfield name="terrain" nrow="{ny}" ncol="{nx}" '
        f'size="{length / 2.0:.6f} {width / 2.0:.6f} {z_range:.6f} {base_depth:.6f}" '
        f'elevation="{elevation_text}"/>'
    )
    geom_xml = (
        f'<geom name="terrain_geom" type="hfield" hfield="terrain" '
        f'pos="{length / 2.0:.6f} 0 {z_min:.6f}" '
        f'friction="1.2 0.1 0.01" condim="3"/>'
    )
    terrain_info = {
        "length": length,
        "width": width,
        "nx": nx,
        "ny": ny,
        "base_depth": base_depth,
        "z_min": z_min,
        "z_max": z_max,
        "z_range": z_range,
    }
    return asset_xml, geom_xml, terrain_info
