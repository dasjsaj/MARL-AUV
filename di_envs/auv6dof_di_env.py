from __future__ import annotations

"""
DI-engine BaseEnv adapter for the AUV6DOF Gym environment.

This wrapper keeps the lower Gym environment clean and focuses on DI-engine
contract responsibilities:
- reset/step API conversion to BaseEnvTimestep
- optional continuous/discrete action branch switch
- unified observation keys: agent_state/global_state/(optional action_mask)
- reward scalarization and episode metric accumulation
- standardized artifact output under cfg.artifact_dir
"""

import csv
import json
import os
from pathlib import Path
import time
from collections import deque
from typing import Any, Dict, List

import gymnasium as gym
import numpy as np
from easydict import EasyDict

from ding.envs import BaseEnv, BaseEnvTimestep
from ding.utils import ENV_REGISTRY

from .action_codebook import build_discrete_action_codebook

try:
    from Tracking.auv6dof.gym_env import AUV6DOFGymEnv
    from Tracking.auv6dof.dynamics import rotation_zyx
except Exception:  # pragma: no cover
    from auv6dof.gym_env import AUV6DOFGymEnv
    from auv6dof.dynamics import rotation_zyx


class RunningMeanStd:
    """Welford's online algorithm for running mean/variance of observations."""

    def __init__(self, shape: tuple, clip: float = 10.0) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4
        self.clip = float(clip)

    def update(self, x: np.ndarray) -> None:
        """Update with a batch of shape (batch, *shape) or (*shape,)."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == len(self.mean.shape):
            x = x[np.newaxis]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = m2 / tot_count
        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip(
            (x.astype(np.float64) - self.mean) / np.sqrt(self.var + 1e-8),
            -self.clip,
            self.clip,
        ).astype(np.float32)


@ENV_REGISTRY.register("auv6dof_di")
class AUV6DOFDIEnv(BaseEnv):
    """
    DI-engine adapter for AUV 6DOF multi-agent target tracking tasks.
    """

    config = dict(
        reward=dict(
            version="v2_fast_converge",
        ),
        obs=dict(
            include_target_velocity=True,
            include_relative_velocity=True,
            include_target_rel_body=True,
            include_relative_velocity_body=True,
            include_los_unit_body=True,
            include_prev_action=True,
            use_attitude_sin_cos=True,
            include_boundary_margin=True,
            normalize_physical=True,
        ),
        reset=dict(
            curriculum_stage="auto",
            train_curriculum_stage="auto",
            eval_curriculum_stage="medium",
        ),
    )

    @classmethod
    def default_config(cls) -> EasyDict:
        return EasyDict(cls.config)


    def close(self) -> None:
        if (not self._is_evaluator) and len(self._episode_rewards) > 0:
            self._save_rewards()
        if self._is_evaluator:
            self._save_eval_detail_raw()
            self._save_eval_detail()
        if self._env is not None:
            self._env.close()
        self._env = None
        self._init_flag = False

    def __repr__(self) -> str:
        return "DI-engine AUV6DOF Env"

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def action_space(self):
        return self._action_space

    @property
    def reward_space(self):
        return self._reward_space

    @staticmethod
    def create_collector_env_cfg(cfg: dict) -> List[dict]:
        cfg = EasyDict(cfg)
        collector_env_num = int(cfg.pop("collector_env_num"))
        cfg.is_evaluator = False
        return [EasyDict(cfg) for _ in range(collector_env_num)]

    @staticmethod
    def create_evaluator_env_cfg(cfg: dict) -> List[dict]:
        cfg = EasyDict(cfg)
        evaluator_env_num = int(cfg.pop("evaluator_env_num"))
        cfg.is_evaluator = True
        return [EasyDict({**cfg, "evaluator_id": idx}) for idx in range(evaluator_env_num)]
