from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def mlp(input_dim: int, hidden_sizes: Iterable[int], output_dim: int) -> nn.Sequential:
    layers = []
    last_dim = input_dim
    for hidden_dim in hidden_sizes:
        layers.append(nn.Linear(last_dim, hidden_dim))
        layers.append(nn.Tanh())
        last_dim = hidden_dim
    layers.append(nn.Linear(last_dim, output_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes=(64, 64),
        initial_log_std: float = -0.5,
    ):
        super().__init__()
        self.actor = mlp(obs_dim, hidden_sizes, action_dim)
        self.critic = mlp(obs_dim, hidden_sizes, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(initial_log_std)))

    def distribution(self, obs: torch.Tensor) -> Normal:
        mean = torch.tanh(self.actor(obs))
        std = torch.exp(self.log_std).expand_as(mean)
        return Normal(mean, std)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def step(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            dist = self.distribution(obs)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(axis=-1)
            value = self.value(obs)
        return torch.clamp(action, -1.0, 1.0), log_prob, value

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.tanh(self.actor(obs))


class RunningMeanStd:
    def __init__(self, shape, epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        norm = (x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-8)
        return np.clip(norm, -clip, clip).astype(np.float32)

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {"mean": self.mean, "var": self.var, "count": np.array(self.count)}

    def load_state_dict(self, state: Dict[str, np.ndarray]):
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(np.asarray(state["count"]))

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        self.mean = new_mean
        self.var = m_2 / total_count
        self.count = total_count


class RolloutBuffer:
    def __init__(self, size: int, obs_dim: int, action_dim: int):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((size, action_dim), dtype=np.float32)
        self.log_probs = np.zeros(size, dtype=np.float32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.values = np.zeros(size, dtype=np.float32)
        self.advantages = np.zeros(size, dtype=np.float32)
        self.returns = np.zeros(size, dtype=np.float32)
        self.ptr = 0
        self.size = size

    def add(self, obs, action, log_prob, reward, done, value):
        if self.ptr >= self.size:
            raise RuntimeError("RolloutBuffer is full.")
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = float(done)
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_returns_and_advantages(self, last_value: float, gamma: float, gae_lambda: float):
        last_gae = 0.0
        for step in reversed(range(self.ptr)):
            if step == self.ptr - 1:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = self.values[step + 1]
            delta = self.rewards[step] + gamma * next_value * next_non_terminal - self.values[step]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[step] = last_gae
        self.returns[: self.ptr] = self.advantages[: self.ptr] + self.values[: self.ptr]
        adv = self.advantages[: self.ptr]
        self.advantages[: self.ptr] = (adv - adv.mean()) / (adv.std() + 1e-8)

    def batches(self, minibatch_size: int, rng: np.random.Generator):
        indices = np.arange(self.ptr)
        rng.shuffle(indices)
        for start in range(0, self.ptr, minibatch_size):
            yield indices[start : start + minibatch_size]


class PPOTrainer:
    def __init__(self, obs_dim: int, action_dim: int, config: dict, seed: int = 0, device: str = "cpu"):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.config = config
        self.device = torch.device(device)
        ppo_cfg = config.get("ppo", {})
        hidden_sizes = tuple(ppo_cfg.get("hidden_sizes", [64, 64]))
        initial_log_std = float(ppo_cfg.get("initial_log_std", -0.5))
        self.model = ActorCritic(
            obs_dim,
            action_dim,
            hidden_sizes,
            initial_log_std=initial_log_std,
        ).to(self.device)
        self.obs_rms = RunningMeanStd(obs_dim)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(ppo_cfg.get("learning_rate", 3e-4)),
        )

    def tensor(self, array) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def normalized_obs_tensor(self, obs) -> torch.Tensor:
        return self.tensor(self.obs_rms.normalize(obs))

    def collect_rollout(self, task, rollout_steps: int):
        obs = task.reset()
        buffer = RolloutBuffer(rollout_steps, obs.shape[0], 3)
        episode_returns = []
        episode_lengths = []
        episode_return = 0.0
        episode_length = 0

        for _ in range(rollout_steps):
            self.obs_rms.update(obs)
            obs_norm = self.normalized_obs_tensor(obs).unsqueeze(0)
            action_t, log_prob_t, value_t = self.model.step(obs_norm)
            action = action_t.squeeze(0).cpu().numpy()
            result = task.step(action)
            done = result.terminated or result.truncated

            buffer.add(
                self.obs_rms.normalize(obs),
                action,
                float(log_prob_t.item()),
                result.reward,
                done,
                float(value_t.item()),
            )
            episode_return += result.reward
            episode_length += 1

            obs = result.obs
            if done:
                episode_returns.append(episode_return)
                episode_lengths.append(episode_length)
                obs = task.reset()
                episode_return = 0.0
                episode_length = 0

        with torch.no_grad():
            last_value = float(self.model.value(self.normalized_obs_tensor(obs).unsqueeze(0)).item())
        if episode_length > 0:
            episode_returns.append(episode_return)
            episode_lengths.append(episode_length)
        ppo_cfg = self.config.get("ppo", {})
        buffer.compute_returns_and_advantages(
            last_value=last_value,
            gamma=float(ppo_cfg.get("gamma", 0.99)),
            gae_lambda=float(ppo_cfg.get("gae_lambda", 0.95)),
        )
        return buffer, episode_returns, episode_lengths

    def collect_rollout_vec(self, vec_task, rollout_steps: int):
        num_envs = vec_task.num_envs
        per_env_steps = int(np.ceil(rollout_steps / num_envs))
        total_steps = per_env_steps * num_envs
        obs_batch = vec_task.reset()
        obs_dim = obs_batch.shape[1]
        action_dim = 3

        obs_store = np.zeros((per_env_steps, num_envs, obs_dim), dtype=np.float32)
        action_store = np.zeros((per_env_steps, num_envs, action_dim), dtype=np.float32)
        log_prob_store = np.zeros((per_env_steps, num_envs), dtype=np.float32)
        reward_store = np.zeros((per_env_steps, num_envs), dtype=np.float32)
        done_store = np.zeros((per_env_steps, num_envs), dtype=np.float32)
        value_store = np.zeros((per_env_steps, num_envs), dtype=np.float32)

        episode_returns = []
        episode_lengths = []
        running_returns = np.zeros(num_envs, dtype=np.float32)
        running_lengths = np.zeros(num_envs, dtype=np.int32)

        for step in range(per_env_steps):
            self.obs_rms.update(obs_batch)
            obs_norm = self.obs_rms.normalize(obs_batch)
            obs_t = self.tensor(obs_norm)
            action_t, log_prob_t, value_t = self.model.step(obs_t)
            actions = action_t.cpu().numpy()
            next_obs, rewards, dones, _ = vec_task.step(actions)

            obs_store[step] = obs_norm
            action_store[step] = actions
            log_prob_store[step] = log_prob_t.cpu().numpy()
            reward_store[step] = rewards
            done_store[step] = dones.astype(np.float32)
            value_store[step] = value_t.cpu().numpy()

            running_returns += rewards
            running_lengths += 1
            for env_id, done in enumerate(dones):
                if done:
                    episode_returns.append(float(running_returns[env_id]))
                    episode_lengths.append(int(running_lengths[env_id]))
                    running_returns[env_id] = 0.0
                    running_lengths[env_id] = 0
            obs_batch = next_obs

        with torch.no_grad():
            last_values = self.model.value(self.tensor(self.obs_rms.normalize(obs_batch))).cpu().numpy()
        advantages, returns = self._compute_vec_gae(
            rewards=reward_store,
            dones=done_store,
            values=value_store,
            last_values=last_values,
        )

        for env_id in range(num_envs):
            if running_lengths[env_id] > 0:
                episode_returns.append(float(running_returns[env_id]))
                episode_lengths.append(int(running_lengths[env_id]))

        buffer = RolloutBuffer(total_steps, obs_dim, action_dim)
        buffer.obs[:total_steps] = obs_store.reshape(total_steps, obs_dim)
        buffer.actions[:total_steps] = action_store.reshape(total_steps, action_dim)
        buffer.log_probs[:total_steps] = log_prob_store.reshape(total_steps)
        buffer.rewards[:total_steps] = reward_store.reshape(total_steps)
        buffer.dones[:total_steps] = done_store.reshape(total_steps)
        buffer.values[:total_steps] = value_store.reshape(total_steps)
        buffer.advantages[:total_steps] = advantages.reshape(total_steps)
        buffer.returns[:total_steps] = returns.reshape(total_steps)
        buffer.ptr = total_steps
        return buffer, episode_returns, episode_lengths, total_steps

    def _compute_vec_gae(self, rewards, dones, values, last_values):
        ppo_cfg = self.config.get("ppo", {})
        gamma = float(ppo_cfg.get("gamma", 0.99))
        gae_lambda = float(ppo_cfg.get("gae_lambda", 0.95))
        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_gae = np.zeros(rewards.shape[1], dtype=np.float32)
        for step in reversed(range(rewards.shape[0])):
            if step == rewards.shape[0] - 1:
                next_values = last_values
            else:
                next_values = values[step + 1]
            next_non_terminal = 1.0 - dones[step]
            delta = rewards[step] + gamma * next_values * next_non_terminal - values[step]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[step] = last_gae
        returns = advantages + values
        flat_adv = advantages.reshape(-1)
        advantages = ((advantages - flat_adv.mean()) / (flat_adv.std() + 1e-8)).astype(np.float32)
        return advantages, returns.astype(np.float32)

    def update(self, buffer: RolloutBuffer):
        ppo_cfg = self.config.get("ppo", {})
        clip_ratio = float(ppo_cfg.get("clip_ratio", 0.2))
        value_coef = float(ppo_cfg.get("value_coef", 0.5))
        entropy_coef = float(ppo_cfg.get("entropy_coef", 0.01))
        max_grad_norm = float(ppo_cfg.get("max_grad_norm", 0.5))
        train_epochs = int(ppo_cfg.get("train_epochs", 10))
        minibatch_size = int(ppo_cfg.get("minibatch_size", 256))

        losses = []
        for _ in range(train_epochs):
            for idx in buffer.batches(minibatch_size, self.rng):
                obs = self.tensor(buffer.obs[idx])
                actions = self.tensor(buffer.actions[idx])
                old_log_probs = self.tensor(buffer.log_probs[idx])
                advantages = self.tensor(buffer.advantages[idx])
                returns = self.tensor(buffer.returns[idx])

                dist = self.model.distribution(obs)
                log_probs = dist.log_prob(actions).sum(axis=-1)
                entropy = dist.entropy().sum(axis=-1).mean()
                values = self.model.value(obs)
                ratio = torch.exp(log_probs - old_log_probs)
                unclipped = ratio * advantages
                clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = 0.5 * torch.square(returns - values).mean()
                loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                self.optimizer.step()

                losses.append(
                    {
                        "loss": float(loss.item()),
                        "policy_loss": float(policy_loss.item()),
                        "value_loss": float(value_loss.item()),
                        "entropy": float(entropy.item()),
                    }
                )
        return losses

    def behavior_clone(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        train_epochs: int,
        batch_size: int,
    ):
        obs = np.asarray(obs, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        losses = []
        indices = np.arange(obs.shape[0])
        for _ in range(int(train_epochs)):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), int(batch_size)):
                idx = indices[start : start + int(batch_size)]
                obs_t = self.tensor(obs[idx])
                target_t = self.tensor(actions[idx])
                pred = torch.tanh(self.model.actor(obs_t))
                loss = torch.square(pred - target_t).mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    float(self.config.get("ppo", {}).get("max_grad_norm", 0.5)),
                )
                self.optimizer.step()
                losses.append(float(loss.item()))
        return losses

    def save(self, path: str, extra: dict = None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "obs_rms": self.obs_rms.state_dict(),
            "config": self.config,
            "obs_dim": self.model.actor[0].in_features,
            "action_dim": self.model.actor[-1].out_features,
        }
        if extra:
            checkpoint.update(extra)
        torch.save(checkpoint, path)


def load_policy_checkpoint(path: str, device: str = "cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    hidden_sizes = tuple(config.get("ppo", {}).get("hidden_sizes", [64, 64]))
    initial_log_std = float(config.get("ppo", {}).get("initial_log_std", -0.5))
    obs_dim = int(checkpoint.get("obs_dim", 18))
    action_dim = int(checkpoint.get("action_dim", 3))
    model = ActorCritic(
        obs_dim,
        action_dim,
        hidden_sizes,
        initial_log_std=initial_log_std,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    obs_rms = RunningMeanStd(obs_dim)
    if "obs_rms" in checkpoint:
        obs_rms.load_state_dict(checkpoint["obs_rms"])
    return model, obs_rms, checkpoint
