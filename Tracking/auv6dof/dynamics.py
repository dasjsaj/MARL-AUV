from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np


def wrap_angle(angle: float) -> float:
    """将角度归一化到 [-pi, pi) 区间。"""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotation_zyx(phi: float, theta: float, psi: float) -> np.ndarray:
    """按 ZYX 欧拉角构造从体坐标到惯性坐标的旋转矩阵。"""
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_theta, s_theta = np.cos(theta), np.sin(theta)
    c_psi, s_psi = np.cos(psi), np.sin(psi)

    rz = np.array([[c_psi, -s_psi, 0.0], [s_psi, c_psi, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[c_theta, 0.0, s_theta], [0.0, 1.0, 0.0], [-s_theta, 0.0, c_theta]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, c_phi, -s_phi], [0.0, s_phi, c_phi]])
    return rz @ ry @ rx


def euler_rate_map_zyx(phi: float, theta: float, eps: float = 1e-6) -> np.ndarray:
    """把角速度 [p,q,r] 映射成欧拉角速度 [phi_dot,theta_dot,psi_dot]。"""
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_theta, s_theta = np.cos(theta), np.sin(theta)
    if abs(c_theta) < eps:
        c_theta = float(np.copysign(eps, c_theta if c_theta != 0.0 else 1.0))
    t_theta = s_theta / c_theta
    return np.array(
        [
            [1.0, s_phi * t_theta, c_phi * t_theta],
            [0.0, c_phi, -s_phi],
            [0.0, s_phi / c_theta, c_phi / c_theta],
        ],
        dtype=np.float64,
    )



def build_auv6_params(profile: str = "remus100_mss", overrides: Optional[Mapping[str, Any]] = None) -> AUV6Params:
    """
    Build AUV6Params by profile name plus optional field overrides.
    Supported profiles:
      - remus100_mss (default)
      - legacy_fast
    """
    key = str(profile).strip().lower()
    if key in {"remus100_mss", "remus100", "mss_remus100"}:
        base = dict(_REMUS100_MSS_DEFAULTS)
    elif key in {"legacy_fast", "legacy"}:
        base = dict(_LEGACY_FAST_DEFAULTS)
    else:
        raise ValueError(f"Unknown auv profile: {profile}")

    if overrides:
        valid_keys = set(_LEGACY_FAST_DEFAULTS.keys())
        unknown = [k for k in overrides.keys() if k not in valid_keys]
        if unknown:
            raise ValueError(f"Unknown auv param override keys: {unknown}")
        for k, v in overrides.items():
            base[k] = float(v)
    return AUV6Params(**base)



class EntityState:
    def __init__(self) -> None:
        self.p_pos: Optional[np.ndarray] = None
        self.p_vel: Optional[np.ndarray] = None
        self.p_w: Optional[float] = None


class Entity:
    def __init__(self) -> None:
        self.name = ""
        self.size = 0.001
        self.movable = False
        self.collide = True
        self.color = None
        self.max_speed = 0.05
        self.state = EntityState()


class AgentState(EntityState):
    def __init__(self) -> None:
        super().__init__()
        self.p_com = False
        self.u = 0.0
        self.v = 0.0
        self.w = 0.0
        self.p = 0.0
        self.q = 0.0
        self.phi = 0.0
        self.theta = 0.0
        self.psi = 0.0
        self.p_w = 0.0


class Action:
    def __init__(self) -> None:
        self.u = np.zeros(6, dtype=np.float32)


class Agent(Entity):
    def __init__(self) -> None:
        super().__init__()
        self.movable = True
        self.silent = False
        self.u_range = 1.0
        self.state = AgentState()
        self.action = Action()
        self.em = None
        self.u_noise = None
        self.initial_mass = 1.0
        self.control_mode6 = "tau6"
        self.current3d = UniformCurrent3D()
        self.auv6_params = AUV6Params()
        self.goal = None

    @property
    def mass(self) -> float:
        return self.initial_mass


class TargetState(EntityState):
    def __init__(self) -> None:
        super().__init__()
        self.p_vel = np.zeros(3, dtype=np.float64)


class Target(Entity):
    def __init__(self) -> None:
        super().__init__()
        self.movable = True
        self.state = TargetState()


class Landmark(Entity):

    def get_collision_force(self, entity_a: Entity, entity_b: Entity) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], bool]:
        if (not entity_a.collide) or (not entity_b.collide):
            return None, None, False
        if entity_a is entity_b:
            return None, None, False

        delta_pos = np.asarray(entity_a.state.p_pos) - np.asarray(entity_b.state.p_pos)
        dist = float(np.linalg.norm(delta_pos))
        dist = max(dist, 1e-9)
        dist_min = float(entity_a.size + entity_b.size)
        k = self.contact_margin
        penetration = np.logaddexp(0.0, -(dist - dist_min) / k) * k
        force = self.contact_force * (delta_pos / dist) * penetration
        force_a = force if entity_a.movable else None
        force_b = -force if entity_b.movable else None
        collided = dist < dist_min
        return force_a, force_b, collided
