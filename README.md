# High-Speed Pass-and-Return Manoeuvres in CARLA

An autonomous car keeps a constant target speed on a highway, swerves around three or
four slower cars driving in two lanes in turn, and returns to its own lane. A learned
model chooses the shape of every swerve. Speed rises from 20 to 150 km/h as training
succeeds.

> Research code for simulation only. It has no safety braking and must not be used in a
> real vehicle.

## Method

![System architecture]([main/fig1_architecture.png](https://github.com/USFJUM/High-Speed-Pass-and-Return-Manoeuvres-in-CARLA/blob/main/fig1_architecture.png))

*Figure 1. System architecture. Only the curve selector is trained.*

### 1. Task
The road is the highway of CARLA `Town04_Opt`. The slow cars drive at 60 % of the ego
speed, in the ego lane and the lane beside it in turn. An episode succeeds when every car
is passed, the ego car is back in its lane and there was no collision.

![Manoeuvre scenario](docs/figures/fig4_scenario.png)

*Figure 2. Pass-and-return around three cars at 80 km/h. Illustration from the passing rule
and the default 2.5 s curve with ideal tracking, not a CARLA recording.*

### 2. When to swerve: a rule (`planner/passing.py`)
The car changes lane when a car ahead in its target lane is closer than a distance that
grows with the closing speed, and no car is beside it in the other lane. It returns after
all cars are behind.

### 3. Which curve: Bezier DQN (`planner/bezier.py`, `planner/bezier_agent.py`)
The lateral position over travelled distance is a **quintic Bezier curve**. It starts at
the car's offset and heading and ends on the lane centre.

- **Candidates:** 15 curves (durations 2, 2.5, 3, 4 and 5 s, three shapes each). Above
  115 km/h only curves of 3 s or more are allowed.
- **Filter:** curves that exceed 4 m/s² lateral acceleration or hit a predicted car
  position are removed. If none is left, a default curve is driven.
- **Selector:** a small network (9 features, two layers of 64) scores the other curves.
- **Reward:** penalties for tracking error, lateral acceleration, jerk and duration, and
  an extra penalty for a collision. Each manoeuvre is one terminal transition.

![Bezier candidates](docs/figures/fig3_bezier_candidates.png)

*Figure 3. The 15 candidates for a 3.5 m lane change on a straight road without other cars.*

The nine features describe the speed, the start state, the road curvature and the shape of
the curve. They do not include other cars: the filter alone handles predicted collisions.
Because each manoeuvre is one terminal transition, the selector learns a one-step value
(a contextual bandit), with no discount factor or target network.

### 4. Following the curve (`planner/tracker.py`)
An adaptive tracker predicts the car's state after the steering delay, adds curve and
road curvature as feed-forward, corrects lateral and heading error, and learns how
strongly the car really turns. A simpler tracker (`bezier.track` and `bezier.respond`)
and an MPC (`planner/mpc.py`) are also included.

### 5. Speed curriculum (`planner/curriculum.py`)
Training starts at 20 km/h. Five successes in a row add 10 km/h and five failures in a
row remove 10 km/h, between 20 and 150 km/h.

![Training method](docs/figures/fig2_training.png)

*Figure 4. Two-stage training and the learning loop of the curve selector.*

### 6. Other components
The project started as a hybrid planner: a ResNet-18 encoder (pretrained on Waymo data),
a LiDAR bird's-eye view, a Double DQN that selects a goal, and Q-guided A*
(`planner/models.py`, `agent.py`, `road.py`). With `rule_pass = True` (default) the rule
decides the lane, so **only the Bezier DQN is trained**. Car positions come from the
simulator, not from perception.

![Imitation pretraining](docs/figures/fig5_imitation_pretraining.png)

*Figure 5. Encoder pretraining: starting from ImageNet weights, the encoder was trained by imitation on
the Waymo End-to-End driving dataset in Google Colab (`train_waymo.py`), then frozen. With the default rule, the encoder does not affect steering. The optional
neural driver (`drive.py`) also uses its features.*

## Installation
```
pip install -r requirements.txt
```
Install the `carla` Python package that matches your simulator, and set `CARLA_EXE` to
your `CarlaUE4.exe` (or edit `planner/config.py`).

## Usage
| Goal | Command |
|---|---|
| Train the curve selector without CARLA | `python train_pass.py` |
| Train in CARLA from the start | `python main.py` |
| Continue CARLA training | `python continue_training.py` |
| Evaluate and record a trace | `python continue_training.py --eval --trace` |
| Interactive visual test (20-150 km/h) | `python vision_test.py` |
| Plot the speed level | `python plot_curriculum.py` |

The curve learns in CARLA only when a Bezier checkpoint exists, so run `train_pass.py`
first. Checkpoints are described in [checkpoints/README.md](checkpoints/README.md).

## Project layout
```
planner/      road model, curves, trackers, CARLA environment, training loop
docs/figures/ figures used in this README
tests/        logic tests that run without CARLA
protos/       Waymo Open Dataset message definitions (Apache 2.0)
*waymo*, wod_e2e.py   optional imitation pretraining of the encoder
```

## Tests
```
python tests/test_bezier.py
python tests/test_highway.py
python tests/test_logic.py      # needs torch
```

## Limitations
- No benchmark results in CARLA are reported for the current version.
- There is no safety braking, and off-road driving is not penalised.
- The decision to pass is rule-based, and perception of other cars is ground truth.
- Tracking error grows at high speed, limited by tyre grip and road curvature.
- The simulator without CARLA is a simplified vehicle model.
