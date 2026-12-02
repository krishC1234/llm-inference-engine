"""Interactive command-line interface for text generation."""
from llm_engine.config import DEFAULT_MODEL
from llm_engine.generation import generate_cached
from llm_engine.model.runner import ModelRunner
from llm_engine.sampling.sampler import SamplingParams


def main():
    print(f"Loading {DEFAULT_MODEL} ...")
    runner = ModelRunner.load(DEFAULT_MODEL)
    print("Ready. Enter a prompt ('quit' to exit).\n")

    while True:
        prompt = input("prompt> ").strip()
        if prompt.lower() in {"quit", "exit", ""}:
            break

        params = SamplingParams(
            temperature=0.0,
            max_tokens=2000,
            stop_token_id=runner.tokenizer.eos_token_id,
        )

        print(generate_cached(runner, prompt, params))


if __name__ == "__main__":
    main()
