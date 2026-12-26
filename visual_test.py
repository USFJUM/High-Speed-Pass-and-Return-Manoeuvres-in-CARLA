"""Watch the trained models drive. No training. C: change view, ESC: quit.

Neural driver: Camera + ego history -> IL encoder (Waymo) -> goal -> Q-guided A*
-> Bezier DQN curve -> neural network outputs steering and pedals.
"""
import torch

from planner import runner
from planner.env import SCENARIOS
from planner.mpc import install_mpc


def check_models():
    needed = ["carla_encoder.pt", "carla_dqn.pt"]
    if not (runner.CHECKPOINTS / "bezier_dqn_carla.pt").exists():
        needed.append("bezier_dqn.pt")
    missing = [n for n in needed if not (runner.CHECKPOINTS / n).exists()]
    if missing:
        raise SystemExit(f"Missing in checkpoints/: {', '.join(missing)}")
    saved = torch.load(runner.CHECKPOINTS / "carla_encoder.pt", map_location="cpu")
    print("IL encoder :", "Waymo pretrained" if saved["pretrained"]
          else "WARNING: NOT pretrained on Waymo (random weights)")
    print("Goal DQN   : carla_dqn.pt")
    carla_bezier = (runner.CHECKPOINTS / "bezier_dqn_carla.pt").exists()
    print("Bezier DQN :", "bezier_dqn_carla.pt" if carla_bezier else
          "bezier_dqn.pt (simple-simulator pretraining only)")


def ask(title, options):
    for number, name in enumerate(options, 1):
        print(f"{number}) {name}")
    while True:
        answer = input(f"{title} [1]: ").strip() or "1"
        if answer in [str(n) for n in range(1, len(options) + 1)]:
            return options[int(answer) - 1]


if __name__ == "__main__":
    controller = ask("Controller", ["neural driver", "MPC", "simple tracker"])
    scenario = ask("Scenario", ["all", *SCENARIOS])
    town = ask("Map", ["Town04_Opt", "Town06_Opt"])
    speed = ask("Speed km/h (0 = random)",
                ["0", *map(str, range(20, 151, 10))])
    argv = ["--eval", "--view", "--bezier", "--speed", speed,
            "--scenario", scenario, "--town", town, "--episodes", "100"]
    if controller == "neural driver":
        goal = "dqn" if (runner.CHECKPOINTS / "goal_dqn_ready").exists() else "rule"
        argv += ["--driver", "use", "--goal", goal]
        if ask("Safety brake backup", ["on", "off"]) == "off":
            argv.append("--no-safety")
    else:
        check_models()
        if controller == "MPC":
            install_mpc()
    runner.main(argv)
