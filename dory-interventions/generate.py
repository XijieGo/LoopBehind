"""Generate one continuous completion with the forced prompt-tail protocol."""

import argparse
import json
import os
from urllib.request import Request, urlopen

from transformers import PreTrainedTokenizerFast


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=("l1-kv2", "l2-kv1"))
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    model = os.environ.get("MODEL") or "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if len(ids) < 2:
        parser.error("The formatted prompt must contain at least two tokens.")
    body = {
        "model": f"dory-{args.condition}",
        "prompt": ids[:-1],
        "max_tokens": args.max_new_tokens + 1,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": -1,
        "seed": 20261102,
        "add_special_tokens": False,
        "skip_special_tokens": False,
        "return_token_ids": True,
        "vllm_xargs": {"rw_force_last_prompt_id": ids[-1]},
    }
    port = os.environ.get("PORT") or "8000"
    request = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=300) as response:
        generated = json.load(response)["choices"][0]["token_ids"]
    if not generated or generated[0] != ids[-1]:
        raise SystemExit("The server did not return the forced prompt token.")
    print(tokenizer.decode(generated[1:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
