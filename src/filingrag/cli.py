import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(prog="filing-rag")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("eval-retrieval", help="score retrieval against the labelled evidence pages")
    gen = sub.add_parser("eval-answers", help="answer numeric questions with a local model and grade them")
    gen.add_argument("--split", choices=("dev", "test"), default="test")
    ask = sub.add_parser("ask", help="answer one question with page citations")
    ask.add_argument("question")
    args = parser.parse_args()
    if args.command == "eval-retrieval":
        from .evaluate import run

        print(json.dumps(run(), indent=2))
    elif args.command == "eval-answers":
        from pathlib import Path

        from .generate import run

        name = "answers.jsonl" if args.split == "test" else "answers_dev.jsonl"
        print(json.dumps(run(args.split, Path("results") / name), indent=2))
    else:
        from .generate import ask_one

        ask_one(args.question)


if __name__ == "__main__":
    main()
