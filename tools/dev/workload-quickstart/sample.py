"""Send three sample requests through the installed capture SDK."""

import os
from argparse import ArgumentParser

from openai import OpenAI

import sr_eval
from provider import SAMPLE_QUESTIONS


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("port", nargs="?", type=int, help="Simulator port")
    parser.add_argument("--base-url", help="OpenAI-compatible URL for a local model")
    parser.add_argument("--model", default="quickstart-fixed")
    args = parser.parse_args()
    if args.base_url is None and args.port is None:
        parser.error("provide a simulator port or --base-url")
    base_url = args.base_url or f"http://127.0.0.1:{args.port}/v1"
    api_key = os.environ.get("OPENAI_API_KEY", "quickstart")
    if not os.environ.get("SR_EVAL_TOKEN"):
        raise SystemExit(
            "Copy the ingest token from your project's Configure capture panel."
        )
    sr_eval.init(
        capture_content=True, tags={"task": "arithmetic", "source": "quickstart"}
    )
    try:
        with sr_eval.wrap_openai(OpenAI(base_url=base_url, api_key=api_key)) as client:
            for question in SAMPLE_QUESTIONS:
                answer = client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": question}],
                )
                print(question, answer.choices[0].message.content)
        if not sr_eval.flush() or sr_eval.status()["delivered"] != len(
            SAMPLE_QUESTIONS
        ):
            raise SystemExit(f"Capture delivery failed: {sr_eval.status()}")
        print("Three replayable traces are ready in the Dashboard inbox.")
    finally:
        sr_eval.close()


if __name__ == "__main__":
    main()
