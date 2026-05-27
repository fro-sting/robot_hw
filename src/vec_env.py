import multiprocessing as mp
import traceback
from typing import List, Optional

import numpy as np

from .rl_task import WheelLegRLTask


def _worker_loop(conn, config, model_path, scenario, dt, duration, seed):
    task = None
    try:
        task = WheelLegRLTask(
            config=config,
            model_path=model_path,
            scenario=scenario,
            dt=dt,
            duration=duration,
            seed=seed,
        )
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send(("ok", task.reset()))
            elif cmd == "step":
                result = task.step(data)
                done = result.terminated or result.truncated
                obs = task.reset() if done else result.obs
                conn.send(
                    (
                        "ok",
                        {
                            "obs": obs,
                            "reward": result.reward,
                            "done": done,
                            "terminated": result.terminated,
                            "truncated": result.truncated,
                            "episode_step": result.info.get("episode_step", 0),
                        },
                    )
                )
            elif cmd == "close":
                conn.send(("ok", None))
                break
            else:
                raise ValueError(f"Unknown worker command: {cmd}")
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        if task is not None:
            task.close()
        conn.close()


class SubprocVecTask:
    def __init__(
        self,
        num_envs: int,
        config: dict,
        model_path: str,
        scenario: str,
        dt: float,
        duration: float,
        seed: Optional[int] = None,
    ):
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.num_envs = int(num_envs)
        self.closed = False
        ctx = mp.get_context("spawn")
        self.conns: List = []
        self.processes: List[mp.Process] = []

        base_seed = 0 if seed is None else int(seed)
        for env_id in range(self.num_envs):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(
                    child_conn,
                    config,
                    model_path,
                    scenario,
                    dt,
                    duration,
                    base_seed + env_id,
                ),
            )
            proc.daemon = True
            proc.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.processes.append(proc)

    def reset(self) -> np.ndarray:
        for conn in self.conns:
            conn.send(("reset", None))
        return np.stack([self._recv(conn) for conn in self.conns]).astype(np.float32)

    def step(self, actions) -> tuple:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape[0] != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} actions, got {actions.shape[0]}")
        for conn, action in zip(self.conns, actions):
            conn.send(("step", action))
        results = [self._recv(conn) for conn in self.conns]
        obs = np.stack([result["obs"] for result in results]).astype(np.float32)
        rewards = np.asarray([result["reward"] for result in results], dtype=np.float32)
        dones = np.asarray([result["done"] for result in results], dtype=bool)
        return obs, rewards, dones, results

    def close(self):
        if self.closed:
            return
        for conn in self.conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for conn in self.conns:
            try:
                self._recv(conn)
            except (BrokenPipeError, EOFError):
                pass
            conn.close()
        for proc in self.processes:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
        self.closed = True

    def _recv(self, conn):
        status, payload = conn.recv()
        if status == "error":
            raise RuntimeError(payload)
        return payload
