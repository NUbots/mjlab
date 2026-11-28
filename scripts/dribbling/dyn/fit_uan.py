"""Fit a whole-body actuator network (after JOGA's WB-UAN) that corrects mjlab's
joint targets so that its motion matches recorded NUSim (or hardware) motion.

  uv run python scripts/dribbling/dyn/fit_uan.py <out dir> <nubots log>... \
      [--iters 1500] [--envs 2048]

Each episode replays a recorded window of joint commands in mjlab from the
recorded state (NUSim's true torso pose and velocity, joint feedback, ball),
warmed up over three recorded steps. The network sees a short history of the
simulated joint positions and velocities, gyro and gravity, and the recorded
(uncorrected) targets, and outputs a correction to every joint target. PPO
rewards agreement with the recorded joint trajectories and torso orientation.
The mjlab configuration is the dribble's training one, with the actuator delay
fixed at its best replay fit (15 ms) unless MJLAB_K1_DELAY_LAG says otherwise.
The last 15% of the recording is held out and reported with and without the
network.
"""

import os
import sys
from dataclasses import asdict

import numpy as np
import torch
from tensordict import TensorDict

from mjlab.rl.runner import MjlabOnPolicyRunner as OnPolicyRunner

os.environ.setdefault("MJLAB_K1_DELAY_LAG", "3,3")
sys.path.insert(0, "scripts/dribbling/dyn")
import dynrec  # noqa: E402

import mjlab.tasks  # noqa: E402, F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402

TASK = "Mjlab-Dribble-Flat-Booster-K1"
LENGTH = 25
WARM = 3
HIST = 3
J = 22
ACTION_SCALE = 0.1  # rad of target correction per unit of action
SIGMA_Q = 0.02  # rad, leg joint tracking reward width
SIGMA_ARMS = 0.06  # rad, arm and head tracking reward width
SIGMA_ORI = 3.0  # deg, torso orientation reward width


class ReplayEnv:
  """Recorded-command replay as an RSL-RL VecEnv; the action corrects targets."""

  def __init__(self, data: dict, starts: np.ndarray, num_envs: int):
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = num_envs
    cfg.curriculum = {}
    cfg.episode_length_s = 36000.0
    cfg.terminations = {}
    # Nominal model: no randomized gains, encoder bias, CoM or friction.
    cfg.events = {}
    self.base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    self.cfg = self.base.cfg
    self.num_envs = num_envs
    self.num_actions = J
    self.device = torch.device(self.base.device)
    self.max_episode_length = LENGTH
    self.episode_length_buf = torch.zeros(
      num_envs, dtype=torch.long, device=self.device
    )
    self.robot = self.base.scene["robot"]
    self.ball = self.base.scene["ball"]
    term = self.base.action_manager.get_term("joint_pos")
    self.scale, self.offset = term._scale, term._offset
    self.origin = self.base.scene.env_origins
    dev = self.device
    f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)  # noqa: E731
    v_w, w_w = dynrec.root_velocity(data)
    self.D = {
      k: f(data[k]) for k in ("q", "dq", "q_cmd", "pos", "quat", "ball", "ball_v")
    }
    self.D["v_w"], self.D["w_w"] = f(v_w), f(w_w)
    self.starts = torch.tensor(starts, device=dev)
    self.k = torch.zeros(num_envs, dtype=torch.long, device=dev)
    self.hist = torch.zeros(num_envs, HIST, 3 * J + 6, device=dev)
    self.correct = True
    self.extras: dict = {}

  # Recorded state and commands.

  def _put_state(self, k: torch.Tensor) -> None:
    D, n = self.D, len(k)
    pos = D["pos"][k].clone()
    pos[:, :2] += self.origin[:, :2]
    root = torch.cat([pos, D["quat"][k], D["v_w"][k], D["w_w"][k]], 1)
    self.robot.write_root_state_to_sim(root)
    self.robot.write_joint_state_to_sim(D["q"][k], D["dq"][k])
    bp = D["ball"][k].clone()
    bp[:, :2] += self.origin[:, :2]
    unit = torch.tensor([1.0, 0, 0, 0], device=self.device).expand(n, 4)
    self.ball.write_root_link_pose_to_sim(torch.cat([bp, unit], 1))
    bv = torch.zeros(n, 6, device=self.device)
    bv[:, :3] = D["ball_v"][k]
    self.ball.write_root_link_velocity_to_sim(bv)

  def _apply(self, target: torch.Tensor) -> None:
    self.base.step((target - self.offset) / self.scale)

  def _frame(self) -> torch.Tensor:
    r = self.robot.data
    q_cmd = self.D["q_cmd"][self.k]
    return torch.cat(
      [
        r.joint_pos,
        r.joint_vel * 0.1,
        q_cmd,
        r.root_link_ang_vel_b * 0.25,
        r.projected_gravity_b,
      ],
      1,
    )

  def _begin(self) -> None:
    idx = torch.randint(0, len(self.starts), (self.num_envs,), device=self.device)
    s = self.starts[idx]
    for w in range(WARM, 0, -1):
      self._put_state(s - w)
      self._apply(self.D["q_cmd"][s - w])
    self._put_state(s)
    self.k = s.clone()
    self.episode_length_buf.zero_()
    f = self._frame()
    self.hist = f.unsqueeze(1).repeat(1, HIST, 1)

  # VecEnv interface.

  @property
  def unwrapped(self) -> ManagerBasedRlEnv:
    return self.base

  def get_observations(self) -> TensorDict:
    obs = self.hist.flatten(1)
    return TensorDict({"uan": obs}, batch_size=[self.num_envs])

  def reset(self) -> tuple[TensorDict, dict]:
    self._begin()
    return self.get_observations(), {}

  def step(self, actions: torch.Tensor):
    delta = actions.clamp(-3.0, 3.0) * ACTION_SCALE if self.correct else 0.0 * actions
    self._apply(self.D["q_cmd"][self.k] + delta)
    self.k = self.k + 1
    self.episode_length_buf += 1
    r = self.robot.data
    q_err = r.joint_pos - self.D["q"][self.k]
    dot = (r.root_link_quat_w * self.D["quat"][self.k]).sum(1).abs().clamp(max=1.0)
    ori_err = torch.rad2deg(2 * torch.acos(dot))
    rew_q = torch.exp(-(q_err[:, 10:] ** 2).mean(1) / SIGMA_Q**2)
    rew_arms = torch.exp(-(q_err[:, :10] ** 2).mean(1) / SIGMA_ARMS**2)
    rew_ori = torch.exp(-((ori_err / SIGMA_ORI) ** 2))
    rew = (
      rew_q
      + 0.2 * rew_arms
      + 0.5 * rew_ori
      - 0.05 * (delta**2).mean(1) / ACTION_SCALE**2
    )
    self.last_q_err = q_err
    self.last_ori_err = ori_err
    done = self.episode_length_buf >= LENGTH
    extras = {
      "time_outs": done.clone(),
      "log": {
        "/uan/leg_rms": (q_err[:, 10:] ** 2).mean().sqrt(),
        "/uan/ori_err_deg": ori_err.mean(),
      },
    }
    if bool(done.all()):
      self._begin()
    else:
      self.hist = torch.cat([self.hist[:, 1:], self._frame().unsqueeze(1)], 1)
    return self.get_observations(), rew, done.long(), extras

  def close(self) -> None:
    self.base.close()


@torch.inference_mode()
def evaluate(env: ReplayEnv, policy, starts: np.ndarray, correct: bool) -> dict:
  env.starts = torch.tensor(starts, device=env.device)
  env.correct = correct
  obs, _ = env.reset()
  q_rms, ori = [], []
  with torch.no_grad():
    for _ in range(LENGTH):
      a = policy(obs) if correct else torch.zeros(env.num_envs, J, device=env.device)
      obs, _, _, _ = env.step(a)
      q_rms.append(env.last_q_err[:, 10:].pow(2).mean().sqrt().item())
      ori.append(env.last_ori_err.median().item())
  return {
    "leg_rms_200ms": q_rms[9],
    "leg_rms_500ms": q_rms[-1],
    "ori_200ms": ori[9],
    "ori_500ms": ori[-1],
  }


def main() -> None:
  args = sys.argv[1:]
  opts = {"--iters": 1500, "--envs": 2048}
  for key in list(opts):
    if key in args:
      i = args.index(key)
      opts[key] = int(args[i + 1])
      del args[i : i + 2]
  out, logs = args[0], args[1:]
  os.makedirs(out, exist_ok=True)
  data = dynrec.load(logs)
  starts = dynrec.windows(data, LENGTH + WARM + 1, stride=5) + WARM
  cut = int(0.85 * len(data["t_cmd"]))
  train = starts[starts + LENGTH < cut]
  held = starts[starts > cut]
  print(
    f"UAN {len(data['t_cmd'])} records: {len(train)} training and {len(held)} held-out windows"
  )
  env = ReplayEnv(data, train, opts["--envs"])
  agent = asdict(load_rl_cfg(TASK))
  agent["obs_groups"] = {"actor": ("uan",), "critic": ("uan",)}
  agent["num_steps_per_env"] = LENGTH
  agent["max_iterations"] = opts["--iters"]
  agent["save_interval"] = 100
  agent["algorithm"]["entropy_coef"] = 0.0
  agent["algorithm"].pop("symmetry_cfg", None)
  agent["algorithm"]["class_name"] = "PPO"
  agent["clip_actions"] = None
  agent["actor"]["distribution_cfg"] = {
    "class_name": "GaussianDistribution",
    "init_std": 0.1,
  }
  agent["logger"] = "tensorboard"
  runner = OnPolicyRunner(env, agent, log_dir=out, device="cuda:0")
  runner.learn(num_learning_iterations=opts["--iters"], init_at_random_ep_len=False)
  policy = runner.get_inference_policy(device="cuda:0")
  for name, s in (("training", train), ("held-out", held)):
    base = evaluate(env, policy, s, correct=False)
    fit = evaluate(env, policy, s, correct=True)
    print(f"RESULT {name}: without the network {base}")
    print(f"RESULT {name}: with the network    {fit}")
  torch.save(runner.alg.actor.state_dict(), os.path.join(out, "uan_actor.pt"))


if __name__ == "__main__":
  main()
