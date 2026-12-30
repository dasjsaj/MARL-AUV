from __future__ import annotations

"""
Discrete action codebook helpers shared by DI-engine wrappers.

Design goals:
1. Start from a Cartesian product over per-dimension discrete levels.
2. Keep deterministic behavior (same inputs -> same codebook).
3. Support medium-size default codebooks (e.g., 64/125) for MARL discrete policies.
4. Always include the all-zero action to preserve a neutral control option.
"""

from itertools import product
from typing import Tuple

import numpy as np


def _build_levels(discrete_level: int) -> np.ndarray:
    level = max(2, int(discrete_level))
    if level == 3:
        return np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    return np.linspace(-1.0, 1.0, num=level, dtype=np.float32)


def _select_indices(full_size: int, target_size: int) -> np.ndarray:
    """
    Deterministically choose target_size indices from [0, full_size).
    """
    target_size = max(1, min(int(target_size), int(full_size)))
    idx = np.round(np.linspace(0, full_size - 1, num=target_size)).astype(np.int64)
    idx = np.unique(idx)
    if idx.size == target_size:
        return idx

    missing = target_size - idx.size
    existing = set(idx.tolist())
    fill = [i for i in range(full_size) if i not in existing][:missing]
    out = np.concatenate([idx, np.asarray(fill, dtype=np.int64)], axis=0)
    out.sort()
    return out


def build_discrete_action_codebook(
    action_dim: int,
    *,
    discrete_level: int = 3,
    codebook_size: int = 125,
    action_scale: float = 1.0,
) -> Tuple[np.ndarray, int]:
    """
    Build a deterministic action codebook and return:
    - action_map: shape (num_actions, action_dim), dtype float32
    - full_size: full Cartesian action set size before sub-sampling
    """
    action_dim = max(1, int(action_dim))
    levels = _build_levels(discrete_level)
    full = np.asarray(list(product(levels.tolist(), repeat=action_dim)), dtype=np.float32)
    full_size = int(full.shape[0])

    target = int(codebook_size)
    if target <= 0 or target >= full_size:
        selected = full
    else:
        idx = _select_indices(full_size, target)
        selected = full[idx]

    # Ensure neutral action exists.
    zero_action = np.zeros((1, action_dim), dtype=np.float32)
    has_zero = np.any(np.all(np.isclose(selected, zero_action), axis=1))
    if not has_zero:
        if selected.shape[0] >= max(1, target):
            selected = selected.copy()
            selected[0] = zero_action[0]
        else:
            selected = np.concatenate([zero_action, selected], axis=0)

    selected = (selected * float(action_scale)).astype(np.float32)
    return selected, full_size

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import random
import rl_utils

def onehot_from_logits(logits, eps=0.01):
    '''
    生成最优动作的独热（one-hot）形式，使用 epsilon-贪婪策略
    Args:
        logits: [batch_size, num_actions] 的动作 logits
        eps: 随机动作的概率阈值
    Returns:
        actions: [batch_size, num_actions] 的独热编码动作
    '''
    # 1. 最优动作（argmax）
    argmax_acs = (logits == logits.max(dim=1, keepdim=True)[0]).float()

    # 2. 随机动作（修正索引方式）
    batch_size, num_actions = logits.shape
    rand_indices = torch.randint(0, num_actions, (batch_size,))  # 直接生成随机索引
    rand_acs = torch.eye(num_actions, device=logits.device)[rand_indices]  # 正确索引方式

    # 3. Epsilon-贪婪选择
    mask = (torch.rand(batch_size, device=logits.device) > eps).float().unsqueeze(1)  # [batch_size, 1]
    return mask * argmax_acs + (1 - mask) * rand_acs


def sample_gumbel(shape, eps=1e-20, tens_type=torch.FloatTensor):
    """从Gumbel(0,1)分布中采样"""
    U = torch.autograd.Variable(tens_type(*shape).uniform_(), requires_grad=False)
    return -torch.log(-torch.log(U + eps) + eps)


def gumbel_softmax_sample(logits, temperature):
    """ 从Gumbel-Softmax分布中采样"""
    y = logits + sample_gumbel(logits.shape, tens_type=type(logits.data)).to(logits.device)
    return F.softmax(y / temperature, dim=1)


def gumbel_softmax(logits, temperature=1.0):
    """从Gumbel-Softmax分布中采样,并进行离散化"""
    y = gumbel_softmax_sample(logits, temperature)
    y_hard = onehot_from_logits(y)
    y = (y_hard.to(logits.device) - y).detach() + y
    # 返回一个y_hard的独热量,但是它的梯度是y,我们既能够得到一个与环境交互的离散动作,又可以
    # 正确地反传梯度
    return y

def explore_with_noise(action,episode,total_episodes, noise_scale=0.2,explore=True):
    """
    为连续动作空间添加探索噪声episodes
    """
    # 保持tensor在原来的设备上
    if not isinstance(action, torch.Tensor):
        action = torch.FloatTensor(action)
    min_noise_scale = 0.01
    if explore:
        progress = min(1.0, episode / total_episodes)
        current_noise_scale = max(min_noise_scale, noise_scale - (noise_scale - min_noise_scale) * progress)
        # print(current_noise_scale)
        noise = torch.randn_like(action) * current_noise_scale
        action = action + noise
        action = torch.clamp(action, -1, 1)
    return action

def convert_to_numpy(data):
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    elif isinstance(data, list):
        # 处理列表中可能包含张量的情况
        converted = []
        for item in data:
            if isinstance(item, torch.Tensor):
                converted.append(item.detach().cpu().numpy())
            else:
                converted.append(item)
        return np.array(converted)
    else:
        return np.array(data)

