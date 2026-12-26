"""Numbered questions before training starts. Enter = default."""
from .config import Config
from .env import SCENARIOS


def _ask(question, default, low, high):
    while True:
        try:
            answer = input(f"{question} [{default}]: ").strip()
        except EOFError:
            return default
        if not answer:
            return default
        if answer.isdigit() and low <= int(answer) <= high:
            return int(answer)
        print(f"Type a number from {low} to {high}.")


def training_args(scenario=None, front_cars=None, given=()):
    """Runner options. A setting that is None (and not in `given`) is asked."""
    args = []
    if "--scenario" not in given:
        if scenario is None and len(SCENARIOS) == 1:
            scenario = next(iter(SCENARIOS))
        if scenario is None:
            names = ["all", *SCENARIOS]
            print("Select the manoeuvre to train:")
            for number, name in enumerate(names):
                print(f"  {number}) {name}")
            scenario = names[_ask("Number", 0, 0, len(names) - 1)]
        args += ["--scenario", scenario]
    if "--front-cars" not in given:
        if front_cars is None:
            front_cars = _ask("How many cars drive in front (0-12)",
                              Config.front_cars, 0, 12)
        args += ["--front-cars", str(front_cars)]
    return args
