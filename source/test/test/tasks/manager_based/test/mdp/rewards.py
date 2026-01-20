# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.envs import ManagerBasedEnv


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = math_utils.wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


# --- Event Func ---
def randomize_obstacle_2_presence(env: ManagerBasedEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg):
    """Obstacle_2를 50% 확률로 생성하거나 숨김"""
    # 1. 장애물 객체 가져오기 (Scene에 등록된 이름 사용)
    obstacle = env.scene[asset_cfg.name]
    root_states = obstacle.data.default_root_state[env_ids].clone()
    is_active = (torch.rand(len(env_ids), device=env.device) > 0.5).unsqueeze(1)
    random_yaw = torch.rand(len(env_ids), device=env.device) * 2 * torch.pi
    # 2. 나타날 위치(On)와 숨길 위치(Off) 정의
    on_pos = torch.tensor([0.0, 0.0, 0.0], device=env.device)
    off_pos = torch.tensor([0.0, 0.0, -5.0], device=env.device)

    # 3. rand_samples 대신 50% 확률로 On/Off 위치를 선택
    # is_active가 True면 on_pos, False면 off_pos 선택
    toggle_samples = torch.where(is_active, on_pos, off_pos)

    
    # 3. 위치 변경
    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + toggle_samples
    orientations = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).repeat(len(env_ids), 1)
    # orientations = math_utils.quat_from_euler_xyz(torch.zeros(len(env_ids), device=env.device), torch.zeros(len(env_ids), device=env.device), random_yaw)
    
    obstacle.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)


def is_collision(env: ManagerBasedRLEnv, threshold: float = 1.0) -> torch.Tensor:
    """Check if the robot is in collision with any obstacle."""
    contact_matrix = env.scene.sensors["contact_sensor"].data.force_matrix_w
    force_magnitudes = torch.norm(contact_matrix, dim=-1)
    return torch.any(torch.any(force_magnitudes > threshold, dim=2), dim=1)


def is_success(env: ManagerBasedRLEnv, threshold: float = 0.2) -> torch.Tensor:
    """목적지 도달 시 큰 보상"""
    robot_pos = env.scene["robot"].data.root_pos_w[:, :2]
    goal_pos = env.scene["goal"].data.root_pos_w[:, :2]
    distance = torch.norm(goal_pos - robot_pos, dim=-1)
    return (distance < threshold)


# --- Observation Func ---
def get_relative_goal_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """로봇 기준 목적지의 상대적 거리와 각도 계산"""
    robot_pos = env.scene["robot"].data.root_pos_w[:, :2]
    goal_pos = env.scene["goal"].data.root_pos_w[:, :2]
    robot_quat = env.scene["robot"].data.root_quat_w
    
    # 1. 상대 거리 (L2 Norm)
    relative_vec = goal_pos - robot_pos
    distance = torch.norm(relative_vec, dim=-1, keepdim=True) / 3.0
    
    # 2. 로봇 헤딩 기준 상대 각도
    _, _, yaw = math_utils.euler_xyz_from_quat(robot_quat)
    angle_to_goal = torch.atan2(relative_vec[:, 1], relative_vec[:, 0])
    heading_error = math_utils.wrap_to_pi(angle_to_goal - yaw).unsqueeze(1) / torch.pi
    
    # (num_envs, 2) 반환: [거리, 각도오차]
    return torch.cat([distance, heading_error], dim=-1)


def occupancy_grid_map(env: ManagerBasedRLEnv) -> torch.Tensor:
    """
    Generate 16x16 occupancy grid map (1.6m x 1.6m) centered on the robot.
    
    Returns:
        torch.Tensor: Shape (num_envs, 256) - flattened occupancy grid (1=occupied, 0=free)
    """
    # 그리드 설정
    grid_size = 16  # 16x16 그리드
    map_size = 1.6  # 1.6m x 1.6m
    cell_size = map_size / grid_size  # 각 셀의 크기 (0.1m)
    
    # 로봇 데이터 가져오기 (위치 및 회전)
    robot_data = env.scene["robot"].data
    robot_pos = robot_data.root_pos_w[:, :2]  # (num_envs, 2)
    robot_quat = robot_data.root_quat_w        # (num_envs, 4)
    num_envs = robot_pos.shape[0]

    # 로봇의 Yaw(헤딩) 각도 계산
    _, _, heading = math_utils.euler_xyz_from_quat(robot_quat)  # (num_envs,)
    cos_h = torch.cos(heading).unsqueeze(1) # (num_envs, 1)
    sin_h = torch.sin(heading).unsqueeze(1) # (num_envs, 1)
    
    # 로컬 격자 좌표 생성 (로봇 기준 0,0 중심)
    grid_coords = torch.linspace(-map_size/2 + cell_size/2, map_size/2 - cell_size/2, grid_size, device=robot_pos.device)
    x_local, y_local = torch.meshgrid(grid_coords, grid_coords, indexing='ij')
    x_local = x_local.flatten()  # (256,)
    y_local = y_local.flatten()  # (256,)

    # 로봇 회전에 따른 격자 포인트 회전 (2D Rotation Matrix 적용)
    # x' = x*cos - y*sin
    # y' = x*sin + y*cos
    # (num_envs, 1) * (256,) -> (num_envs, 256)
    x_rotated = cos_h * x_local - sin_h * y_local
    y_rotated = sin_h * x_local + cos_h * y_local
    
    rotated_grid_points = torch.stack([x_rotated, y_rotated], dim=-1) # (num_envs, 256, 2)

    # 회전된 포인트를 월드 좌표로 변환 (위치 더하기)
    world_points = rotated_grid_points + robot_pos.unsqueeze(1)  # (num_envs, 256, 2)
    
    # 점유지도 초기화
    occupancy_map = torch.zeros(num_envs, grid_size * grid_size, device=robot_pos.device, dtype=torch.float32)
    
    # 장애물 정보
    obstacles = [
        {"name": "obstacle_1", "type": "cylinder", "radius": 0.4},
        {"name": "obstacle_2", "type": "box", "size": (0.4, 0.4)},
        {"name": "obstacle_3", "type": "cylinder", "radius": 0.2},
        {"name": "obstacle_4", "type": "box", "size": (0.4, 0.4)},
    ]
    HEIGHT_THRESHOLD = -1.0
    
    # Scene에 등록된 모든 엔티티 키 리스트 가져오기
    scene_keys = env.scene.keys()  # 또는 env.scene.entities.keys()
    
    for obstacle in obstacles:
        # 수정 포인트 1: .keys()를 사용하여 멤버십 체크
        if obstacle["name"] not in scene_keys:
            continue
            
        obs_entity = env.scene[obstacle["name"]]
        
        # XFormPrim인 경우와 Articulation인 경우를 모두 대응하는 방법
        if hasattr(obs_entity, "data"):
            # Articulation 타입인 경우 (예: 로봇)
            obs_pos = obs_entity.data.root_pos_w
        else:
            # XFormPrim/AssetBase 타입인 경우 (단순 장애물)
            # positions shape: (num_envs, 3)
            obs_pos, _ = obs_entity.get_world_poses()
        # 2. Z축 높이를 기준으로 '맵 표시 여부' 마스크 생성
        
        # obs_pos_z shape: [num_envs]
        obs_pos_z = obs_pos[:, 2]
        # 땅 위에 있는 장애물만 True (shape: [num_envs])
        is_above_ground = obs_pos_z > HEIGHT_THRESHOLD
        obs_pos = obs_pos[:, :2]


        if obstacle["type"] == "cylinder":
            radius = obstacle["radius"]
            dist = torch.norm(world_points - obs_pos.unsqueeze(1), dim=-1)
            occupied = dist <= radius
        elif obstacle["type"] == "box":
            size_x, size_y = obstacle["size"]
            half_size_x, half_size_y = size_x / 2, size_y / 2
            diff = world_points - obs_pos.unsqueeze(1)
            occupied = (torch.abs(diff[:, :, 0]) <= half_size_x) & (torch.abs(diff[:, :, 1]) <= half_size_y)
        occupied = occupied & is_above_ground.unsqueeze(1)
        
        # 수정 포인트 2: 비트 OR (|) 대신 torch.max() 사용 (실수형 텐서 호환)
        occupancy_map = torch.max(occupancy_map, occupied.float())
        
    return occupancy_map * 2.0 - 1.0


# --- Reward Func ---
class progress_reward(ManagerTermBase):
    """Reward for making progress towards the target."""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        # initialize the base class
        super().__init__(cfg, env)
        # create history buffer
        self.potentials = torch.zeros(env.num_envs, device=env.device)
        self.prev_potentials = torch.zeros_like(self.potentials)

    def reset(self, env_ids: torch.Tensor):
        # extract the used quantities (to enable type-hinting)
        asset: Articulation = self._env.scene["robot"]
        # compute projection of current heading to desired heading vector
        target_pos = self._env.scene["goal"].data.root_pos_w[env_ids, :3]
        # target_pos = torch.tensor(self.cfg.params["target_pos"], device=self.device)
        to_target_pos = target_pos - asset.data.root_pos_w[env_ids, :3]
        # reward terms
        self.potentials[env_ids] = -torch.norm(to_target_pos, p=2, dim=-1) / self._env.step_dt
        self.prev_potentials[env_ids] = self.potentials[env_ids]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        # extract the used quantities (to enable type-hinting)
        asset: Articulation = env.scene[asset_cfg.name]
        # compute vector to target
        target_pos = env.scene["goal"].data.root_pos_w[:, :3]
        to_target_pos = target_pos - asset.data.root_pos_w[:, :3]
        to_target_pos[:, 2] = 0.0
        # update history buffer and compute new potential
        self.prev_potentials[:] = self.potentials[:]
        self.potentials[:] = -torch.norm(to_target_pos, p=2, dim=-1) / env.step_dt

        return self.potentials - self.prev_potentials
