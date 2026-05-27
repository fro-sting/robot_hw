from .controller_base import BaseController
from .controller_classic import ClassicController
from .controller_mpc import MPCController
from .controller_rl import RLController


def make_controller(controller_type: str, config: dict) -> BaseController:
    if controller_type == "classic":
        return ClassicController(config)
    if controller_type == "mpc":
        return MPCController(config)
    if controller_type == "rl":
        return RLController(config)
    raise ValueError(f"Unknown controller type: {controller_type}")
