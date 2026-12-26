"""Training speed levels: 20, 30 ... 150 km/h.

5 successes in a row: one level up. 5 failures in a row: one level down.
The level is saved, so training continues where it stopped (delete the .json file in
checkpoints/ to start again from 20). Every episode is written to results/<name>.csv."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UP_AFTER, DOWN_AFTER = 5, 5
COLUMNS = ["episode", "speed_kmh", "front_kmh", "result", "success", "wins", "losses",
           "next_level"]


class Curriculum:
    def __init__(self, cfg, name, fresh=False):
        self.cfg = cfg
        self.state_path = ROOT / "checkpoints" / f"{name}.json"
        self.log_path = ROOT / "results" / f"{name}.csv"
        self.state_path.parent.mkdir(exist_ok=True)
        self.log_path.parent.mkdir(exist_ok=True)
        self.level, self.wins, self.losses, self.episode = cfg.levels[0], 0, 0, 0
        if fresh:
            self.log_path.unlink(missing_ok=True)
        elif self.state_path.exists():
            self.__dict__.update(json.loads(self.state_path.read_text()))

    def record(self, result, success):
        """Count one episode, move the level, save. Returns the line to print."""
        levels, speed = self.cfg.levels, self.level
        i = levels.index(speed)
        self.episode += 1
        self.wins, self.losses = (self.wins + 1, 0) if success else (0, self.losses + 1)
        wins, losses = self.wins, self.losses
        if wins >= UP_AFTER:
            self.level, self.wins = levels[min(i + 1, len(levels) - 1)], 0
        elif losses >= DOWN_AFTER:
            self.level, self.losses = levels[max(i - 1, 0)], 0
        front = round(speed * self.cfg.front_share)
        new_file = not self.log_path.exists()
        with self.log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(COLUMNS)
            writer.writerow([self.episode, speed, front, result, int(success), wins, losses,
                             self.level])
        self.state_path.write_text(json.dumps(
            {k: getattr(self, k) for k in ("level", "wins", "losses", "episode")}))
        count = f"wins {wins}/{UP_AFTER}" if success else f"fails {losses}/{DOWN_AFTER}"
        return (f"Episode {self.episode} | speed {speed} | front {front} | "
                f"{'SUCCESS' if success else 'FAIL (' + result + ')'} | {count} | "
                f"next level {self.level}")

    def status(self):
        return (f"LEVEL {self.level} km/h  wins {self.wins}/{UP_AFTER}  "
                f"fails {self.losses}/{DOWN_AFTER}")
