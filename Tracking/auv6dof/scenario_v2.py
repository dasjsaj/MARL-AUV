from __future__ import annotations

"""
AUV6DOF scenario with curriculum reset, richer observation features, and
reward shaping designed for faster and more stable MARL convergence.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .dynamics import Agent, Landmark, Target, UniformCurrent3D, World, build_auv6_params, rotation_zyx


class AUV6DOFScenario:
    def __init__(
        self,
        self.n_agent = int(n_agent)
        self.n_target = int(n_target)
        self.n_landmark = int(n_landmark)
        self.boundary_limit = float(boundary_limit)
        self.reward_config = reward_config if reward_config is not None else RewardConfig()
        self.obs_config = obs_config if obs_config is not None else ObservationConfig()
        self.reset_config = reset_config if reset_config is not None else ResetConfig()
        auv_model = {} if auv_model is None else dict(auv_model)
        self.auv_model_profile = str(auv_model.get("profile", "remus100_mss")).strip() or "remus100_mss"
        overrides = auv_model.get("overrides", {})
        self.auv_model_overrides = dict(overrides) if isinstance(overrides, dict) else {}

        self._prev_target_distance: Dict[int, float] = {}
        self._prev_centroid_distance: float = 0.0
        self._prev_action_norm: Dict[int, np.ndarray] = {}
        self._last_reward_terms: Dict[int, Dict[str, float]] = {}
        self._tracking_error_history: Dict[int, List[float]] = {}
        self._lost_steps: Dict[int, int] = {}
        self._reset_count: int = 0
        # Cache centroid terms once per world step so all agents share the same
        # centroid progress signal. This avoids per-agent update order bias.
        self._centroid_step_time: Optional[float] = None
        self._centroid_step_terms: Dict[str, float] = {}
        self._centroid_step_agent_count: int = 0

    def _agent_index(self, agent: Agent) -> int:
        if agent.name.startswith("agent "):
            try:
                return int(agent.name.split(" ")[1])
            except Exception:
                pass
        return max(0, min(self.n_agent - 1, id(agent) % max(1, self.n_agent)))

    def _random_unit_vector(self) -> np.ndarray:
        vec = np.random.normal(0.0, 1.0, size=3).astype(np.float64)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-9:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64)
        return vec / norm

    def _effective_stage(self) -> str:
        stage = str(self.reset_config.curriculum_stage).strip().lower()
        if stage != "auto":
            return stage
        if self._reset_count < int(self.reset_config.auto_easy_episodes):
            return "easy"
        if self._reset_count < int(self.reset_config.auto_medium_episodes):
            return "medium"
        return "hard"

    def _stage_profile(self, stage: str) -> Dict[str, Tuple[float, float] | float]:
        if stage == "legacy":
            return {
                "target_pos_bound": (0.8660254, 0.8660254),
                "agent_radius": (0.0, 0.0),
                "target_speed": (0.0173205, 0.0173205),
                "min_init_separation": 0.0,
            }
        if stage == "hard":
            return {
                "target_pos_bound": (0.45, 0.75),
                "agent_radius": (0.4, 0.7),
                "target_speed": self.reset_config.hard_target_speed_range,
                "min_init_separation": 0.06,
            }
        if stage == "medium":
            return {
                "target_pos_bound": (0.25, 0.55),
                "agent_radius": (0.25, 0.45),
                "target_speed": self.reset_config.medium_target_speed_range,
                "min_init_separation": 0.09,
            }
        # easy by default — agents start very close to target so policy
        # can discover positive reward early in training.
        return {
            "target_pos_bound": (0.05, 0.20),
            "agent_radius": (0.08, 0.20),
            "target_speed": self.reset_config.easy_target_speed_range,
            "min_init_separation": 0.10,
        }

