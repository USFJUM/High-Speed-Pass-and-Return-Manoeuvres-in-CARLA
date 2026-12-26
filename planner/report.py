import csv

FIELDS = ["episode", "scenario", "result", "success", "seconds", "mean_kmh", "max_kmh",
          "min_ttc_s", "passed", "lane_changes", "safety_brake_pct", "max_lat_accel",
          "plan_ms", "expanded", "reward", "epsilon", "loss", "gpu_mb",
          "torch_allocated_mb", "torch_reserved_mb", "gpu_status", "other_road_s", "model_pct", "override_pct",
          "offroad_s", "target_kmh"]


def print_report(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("No results in", path)
        return
    print(f"\nResults: {path}")
    print(f"{'scenario':12s} {'runs':>4} {'success%':>8} {'crash%':>6} {'offroad%':>8} "
          f"{'km/h':>5} {'max':>4} {'minTTC':>6} {'brake%':>6} {'reward':>7} {'GPU MB':>6} "
          f"{'net%':>5} {'safety%':>7}")
    for name in sorted({r["scenario"] for r in rows}) + ["all"]:
        g = [r for r in rows if name in ("all", r["scenario"])]
        mean = lambda key: sum(float(r[key]) for r in g) / len(g)
        crash = 100 * sum(r["result"] == "collision" for r in g) / len(g)
        offroad = 100 * sum(float(r.get("offroad_s") or 0) > 0 for r in g) / len(g)
        gpu_values = [int(r["gpu_mb"]) for r in g if int(r["gpu_mb"]) >= 0]
        gpu_text = f"{max(gpu_values):6d}" if gpu_values else "   n/a"
        print(f"{name:12s} {len(g):4d} {100 * mean('success'):8.1f} {crash:6.1f} "
              f"{offroad:8.1f} {mean('mean_kmh'):5.0f} {max(float(r['max_kmh']) for r in g):4.0f} {min(float(r['min_ttc_s']) for r in g):6.1f} "
              f"{mean('safety_brake_pct'):6.1f} {mean('reward'):7.1f} {gpu_text} "
              f"{sum(float(r.get('model_pct') or 0) for r in g) / len(g):5.0f} "
              f"{sum(float(r.get('override_pct') or 0) for r in g) / len(g):7.1f}")
