import argparse
import json
from .experiment import experiment


def main():
    parser = argparse.ArgumentParser(description="Run AetherSentinel controlled experiments")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(experiment(args.steps, args.seeds), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
