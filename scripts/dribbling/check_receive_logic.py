"""Check the receive task: the pass arrives, and the touch logic scores it.

With a robot standing still (zero actions), prints where the pass goes and
how fast it arrives, then what the receive state reports as it passes or
hits the feet.

Run with: uv run python scripts/dribbling/check_receive_logic.py
"""

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.dribbling.mdp import ReceiveCommand
from mjlab.tasks.registry import load_env_cfg


def main() -> None:
  cfg = load_env_cfg("Mjlab-Receive-Flat-Booster-K1")
  cfg.scene.num_envs = 512
  cfg.events.pop("push_robot", None)
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.reset()
  rx = env.command_manager.get_term("ball_velocity")
  assert isinstance(rx, ReceiveCommand)
  ball = env.scene["ball"]
  zero = torch.zeros(512, env.action_manager.total_action_dim, device=env.device)
  env.step(zero)
  start = rx.ball_pos_b.clone()
  speed0 = ball.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
  print(
    f"[launch] ball start in robot frame: x {start[:, 0].min():.2f}.."
    f"{start[:, 0].max():.2f} m, y {start[:, 1].min():.2f}..{start[:, 1].max():.2f}"
    f" m; launch speed {speed0.min():.2f}..{speed0.max():.2f} m/s"
  )
  arrival = torch.zeros(512, device=env.device)
  arrived = torch.zeros(512, dtype=torch.bool, device=env.device)
  closest_y = torch.zeros(512, device=env.device)
  names = env.reward_manager.active_terms
  total = torch.zeros(len(names), device=env.device)
  for _ in range(200):
    env.step(zero)
    speed = ball.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
    now = ~arrived & (rx.ball_pos_b[:, :2].norm(dim=-1) < 0.35)
    arrival = torch.where(now, speed, arrival)
    closest_y = torch.where(now, rx.ball_pos_b[:, 1], closest_y)
    arrived |= now
    total += env.reward_manager._step_reward.mean(dim=0) * env.step_dt
  print(
    f"[arrive] reached the robot: {arrived.float().mean():.0%}; arrival speed "
    f"mean {arrival[arrived].mean():.2f} (want 1.0..2.0), lateral offset at "
    f"arrival {closest_y[arrived].min():.2f}..{closest_y[arrived].max():.2f} m"
  )
  print(
    f"[touch]  a foot touched: {(rx.touch_count > 0).float().mean():.0%}; "
    f"leg touched: {rx.leg_touch.float().mean():.0%}; first-touch inside score "
    f"mean {rx.first_medial[rx.touch_count > 0].mean():.2f}; side latch "
    f"{rx.side.float().mean():.0%}; settled {rx.settled.float().mean():.0%}; "
    f"blind now {rx.blind.float().mean():.0%}"
  )
  shown = {n: round(total[i].item(), 2) for i, n in enumerate(names)}
  print(f"[reward] per episode so far (standing still): {shown}")
  term = env.curriculum_manager.get_term_cfg("receive")
  print(
    f"[stages] {len(term.params['stages'])} stages; event params now: "
    f"{env.event_manager.get_term_cfg('launch_pass').params}"
  )
  env.close()


if __name__ == "__main__":
  main()
