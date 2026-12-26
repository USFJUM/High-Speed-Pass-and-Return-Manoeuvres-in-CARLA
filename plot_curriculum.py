"""Chart of the speed level during training:  python plot_curriculum.py  (needs matplotlib)"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/curriculum_carla.csv")
rows = list(csv.DictReader(path.open(encoding="utf-8")))
x = [int(r["episode"]) for r in rows]
plt.step(x, [int(r["speed_kmh"]) for r in rows], where="post", label="speed level")
for ok, colour, label in (("1", "green", "success"), ("0", "red", "fail")):
    part = [r for r in rows if r["success"] == ok]
    plt.scatter([int(r["episode"]) for r in part], [int(r["speed_kmh"]) for r in part],
                s=10, c=colour, label=label)
plt.xlabel("episode")
plt.ylabel("km/h")
plt.legend()
plt.grid(True)
plt.show()
