"""Run a live provider check using only the sample PDF and a temporary index."""

import argparse
import getpass
import os
from tempfile import TemporaryDirectory

import providers
import rag


def main():
    parser = argparse.ArgumentParser(
        description="Live API calls may incur charges. Uses the included fictional PDF."
    )
    parser.add_argument("provider", choices=list(providers.MODELS))
    parser.add_argument("--model", help="Optional cloud chat model ID")
    args = parser.parse_args()
    provider = args.provider
    source = "Local" if provider == "Groq" else provider
    key = ""
    if provider != "Ollama":
        key = os.getenv(provider.upper() + "_API_KEY") or getpass.getpass(
            f"{provider} API key: "
        )
    cfg = providers.Config(
        provider, args.model or providers.MODELS[provider], source, key.strip()
    )
    with TemporaryDirectory() as tmp:
        db = rag.connect(tmp)
        try:
            rag.ingest(
                "Coffee-brief.pdf", (rag.ROOT / "Coffee-brief.pdf").read_bytes(), cfg
            )
            result = rag.ask("When does Jaipur open?", 3, cfg)
            if (
                len(result["sources"]) != 3
                or not result["input"]
                or not result["output"]
            ):
                raise SystemExit("Check retrieval and provider usage fields.")
            print(
                result["llm"],
                result["input"],
                "input tokens,",
                result["output"],
                "output tokens",
            )
            print(result["answer"])
            print("Compare with page 3. The expected month is October.")
        except rag.DocumentError as exc:
            raise SystemExit(str(exc)) from None
        finally:
            db.close()


if __name__ == "__main__":
    main()
