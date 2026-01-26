import argparse
import time
import matplotlib.pyplot as plt
import numpy as np
import torch

from isaaclab.app import AppLauncher

# 1. 앱 런처 설정
parser = argparse.ArgumentParser(description="랜덤 액션 기반 점유 지도 실시간 시각화")
parser.add_argument("--num_envs", type=int, default=1, help="환경 개수")
parser.add_argument("--task", type=str, default="Template-Test-v0", help="태스크 이름")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""시뮬레이션 앱 실행 후 임포트"""
import gymnasium as gym
import isaaclab_tasks
from isaaclab_tasks.utils import parse_env_cfg
import test.tasks  # 사용자 프로젝트 패키지


# --- 스레드 안전 시각화 클래스 ---
class OccupancyVisualizer:
    def __init__(self, grid_size=16):
        plt.ion() 
        self.grid_size = grid_size
        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        
        # cmap='gray_r': 1(점유)=검정, 0(비점유)=흰색
        self.im = self.ax.imshow(
            np.zeros((self.grid_size, self.grid_size)), 
            cmap='gray_r', vmin=0, vmax=1, origin='lower'
        )
        
        self.ax.invert_xaxis()
        self.ax.set_title('Occupancy Map & Goal Info')
        self.ax.plot(self.grid_size/2 - 0.5, self.grid_size/2 - 0.5, 'ro', markersize=10, label='Robot')
        
        # --- 실시간 정보를 표시할 텍스트 객체 추가 ---
        self.info_text = self.ax.text(
            0.05, 0.95, '', 
            transform=self.ax.transAxes, 
            color='blue', fontsize=12, fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.7)
        )
        self.ax.legend(loc='upper right')
    
    def update(self, occupancy_map, goal_info=None, env_idx=0):
        try:
            # 점유 지도 업데이트
            grid_data = occupancy_map[env_idx].detach().cpu().numpy().reshape(self.grid_size, self.grid_size)
            self.im.set_data(grid_data)
            
            # --- 골 정보(거리, 각도) 업데이트 ---
            if goal_info is not None:
                dist = goal_info[env_idx, 0].item()
                angle = goal_info[env_idx, 1].item()
                angle_diff = goal_info[env_idx, 2].item()
                l_vel = goal_info[env_idx, 3].item()
                r_vel = goal_info[env_idx, 4].item()
                self.info_text.set_text(f"Goal Distance: {dist:.2f}m\nGoal Angle: {angle:.1f}rad\nGoal diff: {angle_diff:.1f}rad\nl_w_vel: {l_vel:.1f}rad/s\nr_w_vel: {r_vel:.1f}rad/s")
            
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
        except Exception as e:
            pass

def main():
    # 환경 설정 및 생성
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(args_cli.task, cfg=env_cfg)
    
    visualizer = OccupancyVisualizer(grid_size=16)
    
    obs, _ = env.reset()
    update_interval = 0.05  # 0.05초마다 시각화 업데이트
    last_update = time.time()

    print(f"[INFO]: 로봇이 랜덤하게 움직입니다. 점유 지도의 변화를 확인하세요.")

    while simulation_app.is_running():
        with torch.inference_mode():
            # --- 랜덤 액션 생성 (random_agent.py 방식) ---
            # 0.0 ~ 1.0 사이의 랜덤한 제어 입력 생성
            # actions = torch.rand(env.action_space.shape, device=env.unwrapped.device) * 20.0

            # --- 제자리 회전 액션 생성 ---
            # 첫 번째 바퀴(왼쪽)는 1.0, 두 번째 바퀴(오른쪽)는 -1.0
            # actions = torch.ones(env.action_space.shape, device=env.unwrapped.device)
            # actions[:, 0] = 2.0
            # actions[:, 1] = -2.0

            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            
            # 환경 스텝 진행
            obs, _, terminated, truncated, _ = env.step(actions)
            
            # --- 시각화 업데이트 ---
            if time.time() - last_update > update_interval:
                if isinstance(obs, dict):
                    full_obs = obs["policy"]
                else:
                    full_obs = obs

                # 1. 앞의 2개: goal_info (거리, 각도)
                goal_info = full_obs[:, :5]
                # 2. 뒤의 256개: occupancy_map
                occ_map = full_obs[:, 5:]

                visualizer.update(occ_map, goal_info=goal_info)
                last_update = time.time()

            # 로봇이 뒤집히거나 벽에 박아서 종료되면 리셋
            if terminated.any() or truncated.any():
                env.reset()

    env.close()


if __name__ == "__main__":
    main()
