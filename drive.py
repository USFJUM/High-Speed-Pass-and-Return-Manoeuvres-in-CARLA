"""Neural driver: check the teacher, train, train the planner, test.

    python drive.py expert                 1) is the teacher good enough? (no learning)
    python drive.py train                  2) train the driver (run again to continue)
    python drive.py plan                   3) train goal DQN + Bezier DQN with the driver
    python drive.py test --view            4) test
Add:  --episodes N  --batches N  --batch-size N  --speed 150  --scenario pass_return
"""
import argparse

from planner import runner

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["expert", "train", "plan", "test"])
    p.add_argument("--speed", default="0",
                   choices=["0", *map(str, range(20, 151, 10))])
    args, rest = p.parse_known_args()

    checkpoints = runner.CHECKPOINTS
    if not any((checkpoints / n).exists() for n in ("bezier_dqn.pt", "bezier_dqn_carla.pt")):
        print("Bezier DQN not found: pretraining it first (CPU, a few minutes)...")
        import train_bezier
        train_bezier.main()
    ready = checkpoints / "goal_dqn_ready"          # written after "plan"
    goal = ["--goal", "dqn" if ready.exists() else "rule"]
    base = ["--bezier", "--speed", args.speed]

    if args.mode == "expert":
        from planner.mpc import install_mpc
        install_mpc()
        # the teacher alone: rule goals + MPC + safety pedals
        runner.Planner.rule_goals = True
        runner.main([*base, "--eval", "--episodes", "10000", *rest], teacher_only=True)
    elif args.mode == "train":
        runner.main([*base, "--driver", "train", "--eval", *goal,
                     "--episodes", "1000", *rest])
    elif args.mode == "plan":
        if not (checkpoints / "driver_latest.pt").exists():
            raise SystemExit("Train the driver first:  python drive.py train")
        resume = ["--resume"] if (checkpoints / "carla_dqn.pt").exists() else []
        finished = runner.main([*base, "--driver", "use", "--goal", "dqn", *resume,
                                "--episodes", "10000", *rest])
        if finished:                        # not after Ctrl+C: run "plan" again
            ready.write_text("goal DQN trained with the neural driver\n")
    else:
        runner.main([*base, "--driver", "use", "--eval", *goal, "--episodes", "10000", *rest])
