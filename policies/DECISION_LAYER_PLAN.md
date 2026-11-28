# Learned decision layer for K1 team soccer: plan (2026-11-27)

Goal: a policy that decides what each robot does (which skill, which command) in a real
match: 3v3, 5v5 and uneven teams (5v4 after a send-off or penalty), coordinated with
teammates, and obeying the GameController referee. The ball skills stay in the student
(`policies/k1_student_v1`); the decision layer sits on top and later both are fine-tuned
together.

## 1. What already exists and must be respected

`~/test3v3_5v5` (the Booster 3v3/5v5 agent) fixes the match interface:

- **Inputs per team:** team-view ground truth, i.e. the 2D pose of every robot (own and
  opponent) and the ball, in the team frame (own goal at x = -7, +x attacks, 14 × 9 m
  field); and the GameController v19 JSON on `/soccer/game_controller` (`state`,
  `setPlay`, `kickingTeam`, `secondaryTime`, `stopped`, scores, per-player `penalty` and
  `secsTillUnpenalised`, `playersPerTeam`, `secsRemaining`).
- **Outputs per robot:** a `RobotCommand` whose intent is `MoveIntent(vx, vy, vyaw)`,
  `KickIntent(direction, power, ball_x, ball_y)`, `StopIntent` or `NoopIntent`. In the
  Booster sim these go to boosteros' own walk and automatic kick (`set_velocity`,
  `SoccerKickManager`), not to our joint-level policies.
- **Coordination:** one agent per team sees everything and commands all its robots
  (centralised). The behaviour tree assigns roles (chaser, supporter, goalkeeper,
  defender) and has been tuned with CMA-ES over full matches.

Consequence: the decision layer must output **intents**, not student one-hots directly,
so the same trained policy can drive (a) boosteros walk/kick in the Booster sim and
(b) our walk + student skills in mjlab and on the real robot, through two small adapters.

## 2. Architecture

```
GameController JSON ─┐
team-view poses ─────┼─► features ─► [ decision policy, shared weights, one copy ─► intent per robot
(own, mates, opps,   │                per robot, 5 Hz ]                          │
 ball, ball history) ┘                                                            ▼
                                                     adapter: boosteros  |  walk + student (50 Hz)
```

- **One policy, run once per robot, shared weights.** Each copy sees the world from its
  robot's point of view. Teams of any size work because teammates and opponents enter
  as **sets** (each entity a small vector: relative position, velocity, heading,
  penalised flag), pooled by attention, so 3, 4 or 5 per side is the same network.
- **Communication.** Centralised like the current agent: every copy reads the team's
  shared view. To also work with per-robot communication (NUbots-style UDP team packets,
  `messageBudget`), teammate entries are trained with random delay (0-1 s) and dropout,
  plus a small learned "intent" vector each robot broadcasts (who is going for the ball).
- **Referee.** The GameController fields are part of the input (state one-hot, set play
  one-hot, our kick or theirs, secondary time, own penalty, score difference, time
  left). Hard rules stay hard-coded outside the policy as a safety layer, exactly like the
  behaviour tree's `SafetyGuards`: not PLAYING or `stopped` → stop; penalised → stop;
  fallen → get up. The policy learns what to do *within* the rules (READY positioning,
  keeping distance at the opponent's set play, kick-off).
- **Action (hybrid):** a choice among {move, dribble, kick, pass, receive, stop} plus its
  continuous parameters (target velocity or kick direction and power). One categorical
  head + one Gaussian head; PPO in a parameterised action space (Hausknecht & Stone
  2016; HierKick 2026 uses the same 5 Hz-over-50 Hz split).

## 3. Two simulators (the key to making it affordable)

A 5v5 match in full physics is 10 humanoids running 50 Hz policies; learning team play
needs hundreds of millions of decisions. So, as DeepMind's football work and RoboCup
teams do, train mostly in a fast abstract sim, then finish in physics:

1. **Abstract sim (GPU, PyTorch, thousands of matches in parallel).** Robots are 2D
   bodies with the walk's measured speed and turn limits; the ball rolls with friction;
   each skill is a model measured from the real policies: kick exit velocity and aim
   error from `check_kick_accuracy`, dribble speed and ball loss from
   `check_dribble_speed` and the figure-8, receive success vs pass speed, time to set
   up a kick, fall probability. Includes a full GameController referee: kick-off, goals,
   out of bounds → throw-in / goal kick / corner, `stopped`, penalties (pushing, leaving
   the field) that remove a player for 30 s, half time, the READY/SET sequence.
2. **mjlab full physics** with the real walk + student, fewer matches in parallel, for
   fine-tuning the decision layer and then, with it fixed, a light fine-tune of the
   student on the states the game actually produces (MESSI's adapter step).
3. **Booster sim** (Docker, `test3v3_5v5/tools/training`) for the final check against
   the tuned behaviour tree under the official rules and boosteros skills.

## 4. Curriculum

Each stage starts from the previous policy; team sizes and situations are randomised
within a stage so nothing is learnt for one formation only.

| Stage | Situation | Opponent | Passes when |
|---|---|---|---|
| 0 | Port the behaviour tree's decisions into the abstract sim | — | Its 3v3 results match the Booster sim's roughly |
| 1 | 1v0: random robot and ball, score | none | Scores > 95% within 60 s |
| 2 | 1v1 and 1 + goalkeeper | scripted (behaviour tree) | Beats it |
| 3 | 2v2, 3v3 | behaviour tree, then self-play league | Beats the BT in 3v3 |
| 4 | 3v3 to 5v5, uneven (5v4, 4v3), penalties removing players mid-game | league of past selves + BT | Still wins when a man down against the BT |
| 5 | Full GameController: READY positioning, kick-offs, set plays, `stopped` | league | No rule penalties in 100 matches |
| 6 | Communication noise: delays, dropout, per-robot view | league | Little loss against stage 5 |
| 7 | mjlab physics with walk + student; then student fine-tune | league | Holds its abstract-sim win rate |
| 8 | Booster sim with boosteros adapter vs tuned BT | BT | Wins the series |

Self-play uses a league (current policy against a pool of past snapshots plus the
behaviour tree), so it does not collapse into beating only itself.

## 5. Reward

Sparse: goal +1 / conceded -1. Shaped early and annealed away: ball moving towards the
opponent goal, possession, ball closer to the goal than the opponents' defenders, minus
falls, minus rule penalties, minus every robot chasing the ball at once (spacing), minus
switching intent every step.

## 6. What is needed first (not yet started)

- Skill models measured from the current policies (most numbers already exist in
  `policies/BENCHMARKS.md` and `CONTROLLER_INTERFACE.md`).
- **Walking is outside the student.** The walk is a separate policy with its own input
  and gains. In physics stages the adapter switches walk ↔ student (gains included);
  later, a ball-skill-interface walk could be distilled into the student as skill 7.
- Boosteros' kick in the Booster sim is not our kick: its skill model is measured
  separately from that sim.

## 7. Open choices (defaults chosen; change if wanted)

- Primary target: the Booster sim competition (boosteros intents) **and** the real robot
  (student); intents keep both open.
- Centralised team view as in the current agent, trained robust to per-robot comms.
- READY positioning learnt in stage 5; until then the behaviour tree's `ReadyStance`.
