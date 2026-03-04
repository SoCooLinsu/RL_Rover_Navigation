# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, DeformableObject, RigidObject
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.sensors import RayCaster
import omni.physx
import carb


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# --- Event Func ---
def get_terrain_heights_usd(env, positions):
    """
    USD 메쉬 지형에 레이캐스팅을 수행하여 높이를 구합니다.
    
    Args:
        env: 환경 객체 (사용되지 않으나 인터페이스 통일을 위해 유지)
        positions: (N, 3) 텐서. 월드 좌표계의 (x, y, z) - z는 무시됨
    Returns:
        heights: (N,) 텐서. 바닥 높이
    """
    # 1. PhysX 쿼리 인터페이스 가져오기
    qi = omni.physx.get_physx_scene_query_interface()
    
    # 2. 텐서 데이터를 CPU로 이동 (PhysX 쿼리는 보통 CPU 루프에서 호출)
    # GPU 텐서라면 cpu().numpy()로 변환이 필요합니다.
    pos_np = positions.cpu().numpy()
    
    heights = []
    
    # 3. 각 로봇의 위치에 대해 레이캐스팅 수행
    # 월드 스캔 데이터이므로 높은 곳(예: 100m)에서 아래로 쏘는 것이 안전합니다.
    ray_start_height = 100.0
    ray_dist = 200.0 # 충분히 긴 거리
    ray_dir = carb.Float3(0, 0, -1) # 아래쪽 방향
    
    for i in range(len(pos_np)):
        x, y = pos_np[i][0], pos_np[i][1]
        origin = carb.Float3(x, y, ray_start_height)
        
        # Raycast 수행 (가장 가까운 충돌 지점 찾기)
        hit = qi.raycast_closest(origin, ray_dir, ray_dist)
        
        if hit["hit"]:
            # 충돌한 지점의 Z 좌표 저장
            heights.append(hit["position"][2])
        else:
            # 바닥을 못 찾았을 경우 (구멍 난 지형 등), 기본값 0.0 또는 안전한 높이 반환
            heights.append(0.0) 

    # 4. 결과를 다시 텐서로 변환하여 원래 디바이스로 보냄
    return torch.tensor(heights, device=positions.device, dtype=positions.dtype)


def reset_root_state_uniform_terrain(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset the asset root state to a random position and velocity uniformly within the given ranges.

    This function randomizes the root position and velocity of the asset.

    * It samples the root position from the given ranges and adds them to the default root position, before setting
      them into the physics simulation.
    * It samples the root orientation from the given ranges and sets them into the physics simulation.
    * It samples the root velocity from the given ranges and sets them into the physics simulation.

    The function takes a dictionary of pose and velocity ranges for each axis and rotation. The keys of the
    dictionary are ``x``, ``y``, ``z``, ``roll``, ``pitch``, and ``yaw``. The values are tuples of the form
    ``(min, max)``. If the dictionary does not contain a key, the position or velocity is set to zero for that axis.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    # get default root state
    root_states = asset.data.default_root_state[env_ids].clone()

    # poses
    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + rand_samples[:, 0:3]

    terrain_heights = get_terrain_heights_usd(env, positions[:, :2])
    positions[:, 2] = root_states[:, 2] + env.scene.env_origins[env_ids, 2] + terrain_heights

    orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientations_delta)
    # velocities
    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    velocities = root_states[:, 7:13] + rand_samples

    # set into the physics simulation
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)


def reset_root_state_uniform_obstacle(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset the asset root state to a random position and velocity uniformly within the given ranges.

    This function randomizes the root position and velocity of the asset.

    * It samples the root position from the given ranges and adds them to the default root position, before setting
      them into the physics simulation.
    * It samples the root orientation from the given ranges and sets them into the physics simulation.
    * It samples the root velocity from the given ranges and sets them into the physics simulation.

    The function takes a dictionary of pose and velocity ranges for each axis and rotation. The keys of the
    dictionary are ``x``, ``y``, ``z``, ``roll``, ``pitch``, and ``yaw``. The values are tuples of the form
    ``(min, max)``. If the dictionary does not contain a key, the position or velocity is set to zero for that axis.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    # get default root state
    root_states = asset.data.default_root_state[env_ids].clone()

    # Obstacle On/Off
    is_active = (torch.rand(len(env_ids), device=env.device) > 2.0).unsqueeze(1)
    on_pos = torch.tensor([0.0, 0.0, 0.0], device=env.device)
    off_pos = torch.tensor([0.0, 0.0, -5.0], device=env.device)
    toggle_samples = torch.where(is_active, on_pos, off_pos)

    # poses
    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    positions = root_states[:, 0:3] + env.scene.env_origins[env_ids] + rand_samples[:, 0:3] + toggle_samples
    orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientations_delta)
    # velocities
    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    velocities = root_states[:, 7:13] + rand_samples

    # set into the physics simulation
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)


def reset_root_state_uniform_avoid(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset the asset root state to a random position and velocity uniformly within the given ranges.

    This function randomizes the root position and velocity of the asset.

    * It samples the root position from the given ranges and adds them to the default root position, before setting
      them into the physics simulation.
    * It samples the root orientation from the given ranges and sets them into the physics simulation.
    * It samples the root velocity from the given ranges and sets them into the physics simulation.

    The function takes a dictionary of pose and velocity ranges for each axis and rotation. The keys of the
    dictionary are ``x``, ``y``, ``z``, ``roll``, ``pitch``, and ``yaw``. The values are tuples of the form
    ``(min, max)``. If the dictionary does not contain a key, the position or velocity is set to zero for that axis.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    # get default root state
    root_states = asset.data.default_root_state[env_ids].clone()

    avoid_names = ["obstacle_1", "obstacle_2", "obstacle_3"]
    avoid_objects = [env.scene[name] for name in avoid_names if name in env.scene.keys()]

    # poses
    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    candidate_pos = root_states[:, 0:3] + rand_samples[:, 0:3]

    margin = 0.6  # 충돌을 피하기 위한 최소 거리 (로봇 반지름 + 장애물 반지름 + 여유)
    max_attempts = 10  # 재시도 횟수 (성능을 위해 적절히 조절)
    # Obstacle avoid
    for attempt in range(max_attempts):
        # 모든 장애물과의 거리 체크를 위한 마스크 (True: 안전함)
        is_safe = torch.ones(len(env_ids), dtype=torch.bool, device=asset.device)
        
        for obs in avoid_objects:
            # 1. 장애물의 현재 월드 좌표 가져오기
            obs_pos_w = obs.data.root_pos_w[env_ids, 0:3]
            
            # 2. 땅 위에 있는 장애물인지 확인 (Z값 체크)
            # is_active: [num_envs] 형태의 True/False 마스크
            is_active = obs_pos_w[:, 2] > -1.0
            
            # 3. 상대 좌표 및 거리 계산
            obs_pos_rel = obs_pos_w - env.scene.env_origins[env_ids]
            dist = torch.norm(candidate_pos[:, 0:2] - obs_pos_rel[:, 0:2], p=2, dim=-1)
            
            # 4. 논리 조건 결합:
            # (거리가 충분히 멀거나) OR (장애물이 현재 활성화 상태가 아니거나)
            # 이 조건이 만족되어야 해당 장애물로부터 안전한 것입니다.
            is_safe &= (dist > margin) | (~is_active)
        
        # 모든 장애물로부터 안전한 환경 확인
        if torch.all(is_safe):
            break
            
        # 안전하지 않은 환경(is_safe == False)에 대해서만 다시 샘플링
        unsafe_indices = (~is_safe).nonzero(as_tuple=True)[0]
        if len(unsafe_indices) > 0:
            new_samples = math_utils.sample_uniform(
                ranges[:3, 0], ranges[:3, 1], (len(unsafe_indices), 3), device=asset.device
            )
            candidate_pos[unsafe_indices] = root_states[unsafe_indices, 0:3] + new_samples
    ############################

    positions = candidate_pos + env.scene.env_origins[env_ids]
    orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientations_delta)
    # velocities
    range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device)

    velocities = root_states[:, 7:13] + rand_samples

    # set into the physics simulation
    asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_velocity_to_sim(velocities, env_ids=env_ids)


def is_collision(env: ManagerBasedRLEnv, threshold: float = 1.0) -> torch.Tensor:
    """Check if the robot is in collision with anything."""
    base_contact = env.scene.sensors["contact_sensor_base"].data.net_forces_w
    rocker_l_contact = env.scene.sensors["contact_sensor_rocker_l"].data.net_forces_w
    rocker_r_contact = env.scene.sensors["contact_sensor_rocker_r"].data.net_forces_w

    base_hit = torch.any(torch.any(torch.norm(base_contact, dim=-1) > threshold, dim=2), dim=1)
    rocker_l_hit = torch.any(torch.any(torch.norm(rocker_l_contact, dim=-1) > threshold, dim=2), dim=1)
    rocker_r_hit = torch.any(torch.any(torch.norm(rocker_r_contact, dim=-1) > threshold, dim=2), dim=1)

    return base_hit | rocker_l_hit | rocker_r_hit


def is_success(env: ManagerBasedRLEnv, command_name: str, threshold: float, heading_threshold: float = 0.1, vel_threshold: float = 1.0) -> torch.Tensor:
    """
    Determine whether the target has been reached.

    This function checks if the rover is within a certain threshold distance from the target.
    If the target is reached, a scaled reward is returned based on the remaining time steps.
    """

    # Accessing the target's position
    target = env.command_manager.get_command(command_name)
    target_position = target[:, :2]

    angle = env.command_manager.get_command(command_name)[:, 3]

    # Calculating the distance and determining if the target is reached
    distance = torch.norm(target_position, p=2, dim=-1)

    # 3. 로봇의 조인트 속도 확인 (정지 여부)
    # "robot"은 SceneCfg에서 정의한 로봇의 이름이어야 합니다.
    joint_vel = env.scene["robot"].data.joint_vel
    joint_vel_norm = torch.norm(joint_vel, p=2, dim=-1) # 모든 조인트 속도의 합계 수준 확인

    return torch.where((distance < threshold) & (torch.abs(angle) < heading_threshold) & (joint_vel_norm < vel_threshold), True, False)


# --- Observation Func ---
def distance_to_target_obs(env: ManagerBasedRLEnv, command_name: str):
    """Calculate the euclidean distance to the target."""
    target = env.command_manager.get_command(command_name)
    target_position = target[:, :2]
    distance: torch.Tensor = torch.norm(target_position, p=2, dim=-1)
    return distance.unsqueeze(-1)


def angle_to_target_obs(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Calculate the angle to the target."""

    # Get vector(x,y) from rover to target, in base frame of the rover.
    target_vector_b = env.command_manager.get_command(command_name)[:, :2]

    # Calculate the angle between the rover's heading [1, 0] and the vector to the target.
    angle = torch.atan2(target_vector_b[:, 1], target_vector_b[:, 0])

    return angle.unsqueeze(-1)


def angle_diff_obs(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Calculate the angle difference between the rover's heading and the target."""
    # Get the angle to the target
    heading_angle_diff = env.command_manager.get_command(command_name)[:, 3]

    return heading_angle_diff.unsqueeze(-1)


def occupancy_grid_map_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """
    장애물의 위치와 회전을 모두 고려하여 로봇 중심의 16x16 점유지도를 생성합니다.
    """
    grid_size = 16
    map_size = 1.6
    cell_size = map_size / grid_size
    
    # 로봇 데이터 가져오기
    robot_data = env.scene["robot"].data
    robot_pos = robot_data.root_pos_w[:, :2]  # (num_envs, 2)
    robot_quat = robot_data.root_quat_w
    num_envs = robot_pos.shape[0]

    # 로봇의 Yaw(헤딩) 각도 및 회전 행렬 성분
    _, _, robot_heading = math_utils.euler_xyz_from_quat(robot_quat)
    cos_rh = torch.cos(robot_heading).unsqueeze(1)
    sin_rh = torch.sin(robot_heading).unsqueeze(1)
    
    # 로컬 격자 좌표 생성 및 로봇 회전 반영
    grid_coords = torch.linspace(-map_size/2 + cell_size/2, map_size/2 - cell_size/2, grid_size, device=robot_pos.device)
    x_local, y_local = torch.meshgrid(grid_coords, grid_coords, indexing='ij')
    x_local, y_local = x_local.flatten(), y_local.flatten()

    x_rotated = cos_rh * x_local - sin_rh * y_local
    y_rotated = sin_rh * x_local + cos_rh * y_local
    world_points = torch.stack([x_rotated, y_rotated], dim=-1) + robot_pos.unsqueeze(1) # (num_envs, 256, 2)
    
    occupancy_map = torch.zeros(num_envs, grid_size * grid_size, device=robot_pos.device, dtype=torch.float32)
    
    obstacles = [
        {"name": "obstacle_1", "type": "cylinder", "radius": 0.3},
        {"name": "obstacle_2", "type": "box", "size": (0.4, 0.4)},
        {"name": "obstacle_3", "type": "box", "size": (0.4, 0.4)},
        {"name": "obstacle_4", "type": "box", "size": (0.4, 0.4)},
    ]
    HEIGHT_THRESHOLD = -1.0 # 지면 위 장애물 판단 기준
    scene_keys = env.scene.keys()
    
    for obstacle in obstacles:
        if obstacle["name"] not in scene_keys:
            continue
            
        obs_entity = env.scene[obstacle["name"]]
        
        # 장애물 위치 및 회전 데이터 추출
        if hasattr(obs_entity, "data"):
            obs_pos_w = obs_entity.data.root_pos_w
            obs_quat_w = obs_entity.data.root_quat_w
        else:
            obs_pos_w, obs_quat_w = obs_entity.get_world_poses()
        
        # 활성화 여부 (Z축 기준)
        is_active = obs_pos_w[:, 2] > HEIGHT_THRESHOLD # (num_envs,)
        obs_pos = obs_pos_w[:, :2].unsqueeze(1)        # (num_envs, 1, 2)
        
        # 그리드 포인트와 장애물 중심 간의 상대 거리 벡터
        # diff: (num_envs, 256, 2)
        diff = world_points - obs_pos

        if obstacle["type"] == "cylinder":
            # 원통은 회전에 무관하므로 거리만 계산
            dist = torch.norm(diff, dim=-1)
            occupied = dist <= obstacle["radius"]
            
        elif obstacle["type"] == "box":
            # 상자는 회전을 고려해야 함 (역회전 변환 적용)
            _, _, obs_heading = math_utils.euler_xyz_from_quat(obs_quat_w)
            cos_oh = torch.cos(obs_heading).unsqueeze(1) # (num_envs, 1)
            sin_oh = torch.sin(obs_heading).unsqueeze(1) # (num_envs, 1)
            
            # 월드 좌표상의 차이를 장애물의 로컬 좌표계로 회전 변환
            # x_l = dx * cos(theta) + dy * sin(theta)
            # y_l = -dx * sin(theta) + dy * cos(theta)
            local_x = diff[:, :, 0] * cos_oh + diff[:, :, 1] * sin_oh
            local_y = -diff[:, :, 0] * sin_oh + diff[:, :, 1] * cos_oh
            
            half_x, half_y = obstacle["size"][0] / 2, obstacle["size"][1] / 2
            occupied = (torch.abs(local_x) <= half_x) & (torch.abs(local_y) <= half_y)

        # 현재 환경에서 장애물이 땅 위에 있는 경우에만 점유로 인정
        occupied = occupied & is_active.unsqueeze(1)
        occupancy_map = torch.max(occupancy_map, occupied.float())
        
    return occupancy_map * 2.0 - 1.0


def rover_height_scan(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, offset: float = 0.0) -> torch.Tensor:
    """Height scan from the given sensor w.r.t. the sensor's frame.

    The provided offset (Defaults to 0.5) is subtracted from the returned values.
    """
    # extract the used quantities (to enable type-hinting)
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    # height scan: height = sensor_height - hit_point_z - offset
    return torch.nan_to_num(sensor.data.pos_w[:, 2].unsqueeze(1) - sensor.data.ray_hits_w[..., 2] - offset, nan=sensor.cfg.max_distance - offset, neginf = sensor.cfg.max_distance / 2.0 - offset)


# --- Reward Func ---
def angle_to_goal_reward(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """
    Calculate the angle to the goal.

    This function computes the angle between the rover's heading direction and the direction
    towards the goal. A reward is given based on the cosine of this angle.
    """
    # Get vector(x,y) from rover to target, in base frame of the rover.
    target_vector_b = env.command_manager.get_command(command_name)[:, :2]
    distance = torch.norm(target_vector_b, p=2, dim=-1)
    angle_b = env.command_manager.get_command(command_name)[:, 3]

    angle_reward = torch.exp(-1.0 * distance) * torch.exp(-1.0 * torch.abs(angle_b))

    # Return the cosine of the angle, normalized by the maximum episode length.
    return angle_reward


def wheel_velocity_difference_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """
    2륜 로봇의 좌우 바퀴 속도 차이에 대해 패널티를 부여합니다.
    """
    # 1. 조인트 속도 데이터 가져오기 (num_envs, num_joints)
    joint_vel = env.scene["robot"].data.joint_vel
    
    # 2. 좌/우 바퀴 속도 직접 추출
    left_vel = joint_vel[:, 0]
    right_vel = joint_vel[:, 1]
    
    # 3. 속도 차이의 절대값 계산
    vel_diff = torch.abs(left_vel - right_vel)
    
    # 4. 데드존 설정 (예: 0.1 rad/s 이내의 차이는 무시)
    # 주차를 위해 미세하게 꺾는 것은 허용하고, 마구 도는 것만 차단합니다.
    threshold = 0.1
    penalty = torch.clamp(vel_diff - threshold, min=0.0)
    
    return penalty


def stopping_reward(env: ManagerBasedRLEnv, command_name: str, threshold: float = 0.2) -> torch.Tensor:
    """목표 지점 근처에서 속도가 낮을수록 보상을 줍니다."""
    command = env.command_manager.get_command(command_name)
    distance = torch.norm(command[:, :2], p=2, dim=-1)
    
    # 조인트 속도 가져오기
    joint_vel = env.scene["robot"].data.joint_vel
    vel_norm = torch.norm(joint_vel, p=2, dim=-1)

    # 0.2m 이내일 때, 속도가 0에 가까울수록 높은 보상 (최대 1.0)
    # exp(-속도) 함수를 쓰면 속도가 낮을 때 보상이 급격히 커집니다.
    stop_rew = torch.exp(-0.5 * vel_norm)
    
    return torch.where(distance < threshold, stop_rew, torch.zeros_like(distance))


def rover_power_consumption(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        # extract the used quantities (to enable type-hinting)
        asset: Articulation = env.scene[asset_cfg.name]
        # return power = torque * velocity (here actions: joint torques)
        return torch.sum(torch.abs(env.action_manager.action * asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=-1)


class progress_reward(ManagerTermBase):
    """Reward for making progress towards the target."""

    def __init__(self, env: ManagerBasedRLEnv, cfg: RewardTermCfg):
        # initialize the base class
        super().__init__(cfg, env)
        # create history buffer
        self.potentials = torch.zeros(env.num_envs, device=env.device)
        self.prev_potentials = torch.zeros_like(self.potentials)

    def reset(self, env_ids: torch.Tensor):
        target = self._env.command_manager.get_command("pose_command")
        to_target_pos = target[env_ids, :3]
        to_target_pos[:, 2] = 0.0
        # reward terms
        self.potentials[env_ids] = -torch.norm(to_target_pos, p=2, dim=-1) / self._env.step_dt
        self.prev_potentials[env_ids] = self.potentials[env_ids]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        target = env.command_manager.get_command("pose_command")
        to_target_pos = target[:, :3]
        to_target_pos[:, 2] = 0.0
        # update history buffer and compute new potential
        self.prev_potentials[:] = self.potentials[:]
        self.potentials[:] = -torch.norm(to_target_pos, p=2, dim=-1) / env.step_dt

        return self.potentials - self.prev_potentials
