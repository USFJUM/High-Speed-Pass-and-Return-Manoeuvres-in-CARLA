"""CARLA training: Double DQN + Q-guided A*.

VS Code Run button (no arguments): uses the settings below, and continues
automatically if carla_dqn.pt and carla_encoder.pt are in checkpoints/.
With arguments (python main.py --eval ...): they are passed on unchanged.
"""
import sys

from planner import runner
from planner.menu import training_args

# ------------------------------ Settings ------------------------------
EPISODES = 2000
TARGET_SPEED = 0      # 0 = training levels 20..150, or a fixed 20, 30 ... 150
SCENARIO = None       # None = ask with numbers, or "all" / a name in planner/env.py
FRONT_CARS = None     # None = ask, or a number of cars driving in front
SIM_SPEED = 1.0       # 1 = real time, 0 = as fast as the PC can
# ----------------------------------------------------------------------


def default_args():
    ckpt = runner.CHECKPOINTS
    args = ["--episodes", str(EPISODES), "--speed", str(TARGET_SPEED),
            "--sim-speed", str(SIM_SPEED)]
    found = [(ckpt / n).is_file() for n in ("carla_dqn.pt", "carla_encoder.pt")]
    if all(found):
        print("CARLA checkpoints found: CONTINUING training.")
        args.append("--resume")
    elif any(found):
        raise SystemExit(f"Only one of carla_dqn.pt / carla_encoder.pt is in {ckpt}. "
                         "Copy both (or remove both to start fresh).")
    else:
        il = any((ckpt / n).is_file()
                 for n in ("waymo_imitation.pt", "waymo_imitation_latest.pt"))
        print(f"No CARLA checkpoints in {ckpt}.")
        print("IL (Waymo) checkpoint: " + ("found." if il else
              "NOT found, the camera encoder would be random."))
        try:
            answer = input("Start a NEW CARLA training? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "y":
            raise SystemExit("Nothing started.")
    if any((ckpt / n).is_file() for n in ("bezier_dqn_carla.pt", "bezier_dqn.pt")):
        args.append("--bezier")
    else:
        print("No Bezier checkpoint: running without Bezier (python train_bezier.py).")
    return args + training_args(SCENARIO, FRONT_CARS)


def main():
    runner.main(sys.argv[1:] or default_args())


if __name__ == "__main__":
    main()
