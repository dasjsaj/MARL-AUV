from __future__ import annotations

"""
Gymnasium 风格的 AUV6DOF 多智能体环境封装。

该层只做两件事：
- 提供标准 Gym API（reset/step/seed/render/close）；
- 把归一化动作映射到物理力/力矩，再调用底层 world.step()。
"""

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .scenario_v2 import AUV6DOFScenario, ObservationConfig, ResetConfig, RewardConfig


class AUV6DOFGymEnv(gym.Env):
    """AUV6DOF 任务的 Gym 主环境。"""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        cfg = {} if cfg is None else dict(cfg)
        merged_cfg = dict(self.config)
        merged_cfg.update(cfg)

        reward_cfg_dict = dict(self.config["reward"])
        reward_cfg_dict.update(dict(merged_cfg.get("reward", {})))
        reward_cfg = RewardConfig(**reward_cfg_dict)
        obs_cfg_dict = dict(self.config["obs"])
        obs_cfg_dict.update(dict(merged_cfg.get("obs", {})))
        obs_cfg = ObservationConfig(**obs_cfg_dict)
        reset_cfg_dict = dict(self.config["reset"])
        reset_cfg_dict.update(dict(merged_cfg.get("reset", {})))
        # Stage split is handled by DI env wrapper; scenario reset config
        # only accepts curriculum_stage.
        reset_cfg_dict.pop("train_curriculum_stage", None)
        reset_cfg_dict.pop("eval_curriculum_stage", None)
        reset_cfg = ResetConfig(**reset_cfg_dict)
        auv_model_cfg = dict(self.config.get("auv_model", {}))
        auv_model_cfg.update(dict(merged_cfg.get("auv_model", {})))

        self.n_agent = int(merged_cfg["n_agent"])
        self.episode_length = int(merged_cfg["episode_length"])
        self.boundary_limit = float(merged_cfg["boundary_limit"])
        self.dt = float(merged_cfg["dt"])
        self.action_control_mode = str(merged_cfg.get("action_control_mode", "tau6")).strip().lower()
        if self.action_control_mode not in {"tau6", "velocity3"}:
            self.action_control_mode = "tau6"
        self.action_smoothing = float(np.clip(float(merged_cfg.get("action_smoothing", 0.0)), 0.0, 1.0))
        self.max_action_delta = float(max(0.0, merged_cfg.get("max_action_delta", 0.0)))
        self.velocity_command_gain = float(max(0.0, merged_cfg.get("velocity_command_gain", 1.0)))
        self.attitude_damping_gain = float(max(0.0, merged_cfg.get("attitude_damping_gain", 0.12)))
        self.rate_damping_gain = float(max(0.0, merged_cfg.get("rate_damping_gain", 0.10)))
        self._seed = 0


    def step(self, action: np.ndarray):
        """执行一步仿真并返回 Gym 五元组。"""
        action = np.asarray(action, dtype=np.float64)
        if action.shape == (self.action_dim,):
            action = np.repeat(action[None, :], self.n_agent, axis=0)
        if action.shape != (self.n_agent, self.action_dim):
            raise ValueError(
                f"action shape must be ({self.n_agent}, {self.action_dim}), got {action.shape}"
            )

        # Map normalized policy actions to executable 6DOF control.
        if self.action_control_mode == "velocity3":
            tau_actions = self._velocity_action_to_tau(action)
        else:
            action = self._smooth_action(action)
            tau_actions = self._scale_action_to_tau(action)
        for i, agent in enumerate(self.world.agents):
            agent.action.u = tau_actions[i].astype(np.float32)

        metrics = self.world.step()
        reward_n = np.asarray([self.scenario.reward(agent, self.world) for agent in self.world.agents], dtype=np.float32)

        self._step_count += 1
        self._episode_return += float(np.sum(reward_n))
        terminated = False
        truncated = self._step_count >= self.episode_length

        obs = self._build_obs()
        info: Dict[str, Any] = dict(metrics)
        info["per_agent_reward"] = reward_n.tolist()
        info["reward_terms_mean"] = self.scenario.get_last_reward_terms_mean()
        info["target_position"] = (
            self.world.targets[0].state.p_pos.tolist() if self.world.targets else [0.0, 0.0, 0.0]
        )
        info["target_velocity"] = (
            self.world.targets[0].state.p_vel.tolist() if self.world.targets else [0.0, 0.0, 0.0]
        )
        return obs, reward_n, terminated, truncated, info

    def render(self):
        """返回可视化所需的关键位姿数据。"""
        return {
            "agent_positions": [agent.state.p_pos.copy() for agent in self.world.agents],
            "target_positions": [target.state.p_pos.copy() for target in self.world.targets],
        }

    def close(self) -> None:
        """释放环境资源（当前实现无额外句柄）。"""
        return None
