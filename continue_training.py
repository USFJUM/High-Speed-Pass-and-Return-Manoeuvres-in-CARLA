"""Continue CARLA training from the saved checkpoints.

Run from VS Code, or add options to override the settings for one run:
    python continue_training.py --episodes 20
"""
import sys

from planner import runner
from planner.menu import training_args

# ------------------------------ Settings ------------------------------
EPISODES = 4800       # ADDITIONAL episodes in this run
TARGET_SPEED = 0      # 0 = training levels 20..150, or a fixed 20, 30 ... 150
SCENARIO = None       # None = ask with numbers, or "all" / a name in planner/env.py
FRONT_CARS = None     # None = ask, or a number of cars driving in front
USE_BEZIER = True
SHOW_VIEW = False     # True opens the driving window (more GPU)
SIM_SPEED = 1.0       # 1 = real time, 0 = as fast as the PC can
DRIVER_MODE = "off"   # steering/pedal network: "off", "train" or "use"
# ----------------------------------------------------------------------


def main():
    ckpt = runner.CHECKPOINTS
    missing = [n for n in ("carla_dqn.pt", "carla_encoder.pt") if not (ckpt / n).is_file()]
    if missing:
        raise SystemExit(f"Cannot continue. Missing in {ckpt}: {', '.join(missing)}\n"
                         "Copy your checkpoints there, or run main.py for a new training.")
    args = ["--resume", "--episodes", str(EPISODES), "--speed", str(TARGET_SPEED),
            "--sim-speed", str(SIM_SPEED), "--driver", DRIVER_MODE]
    if USE_BEZIER:
        if not any((ckpt / n).is_file() for n in ("bezier_dqn_carla.pt", "bezier_dqn.pt")):
            raise SystemExit("No Bezier checkpoint. Run train_bezier.py, "
                             "or set USE_BEZIER = False.")
        args.append("--bezier")
    if SHOW_VIEW:
        args.append("--view")
    args += training_args(SCENARIO, FRONT_CARS, sys.argv[1:])
    args += sys.argv[1:]          # later options win over the settings above

    print("Continuing CARLA training:", " ".join(args))
    print("Press Ctrl+C to stop; the models are saved during shutdown.")
    if runner.main(args):
        print("Training finished. Checkpoints saved.")
    else:
        print("Training interrupted. Checkpoints were saved during shutdown.")


if __name__ == "__main__":
    main()
