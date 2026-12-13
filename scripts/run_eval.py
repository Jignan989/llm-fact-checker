"""Run one experiment and write config, resumable predictions, and metrics."""
import json
import logging

from factcheck.config import config_from_args, parser_for
from factcheck.evaluate import run_answers, run_fever


def main() -> None:
    parser = parser_for(__doc__)
    parser.add_argument("--name", default="dev")
    parser.add_argument("--benchmark", choices=("fever", "factscore", "custom"), default="fever")
    parser.add_argument("--mode", choices=("gold", "retrieval"), default="retrieval")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = config_from_args(args)
    metrics = (run_fever(config, args.name, mode=args.mode) if args.benchmark == "fever"
               else run_answers(config, args.name, benchmark=args.benchmark, limit=args.limit))
    print(json.dumps(metrics, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
