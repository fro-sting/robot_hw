from .state import Command, ControlOutput, EnvInfo, RobotState


class BaseController:
    def __init__(self, config: dict):
        self.config = config

    def reset(self):
        pass

    def update_command(self, command: Command, dt: float):
        pass

    def compute_control(
        self,
        state: RobotState,
        command: Command,
        env_info: EnvInfo,
        dt: float,
    ) -> ControlOutput:
        raise NotImplementedError
