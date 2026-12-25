"""Run or smoke-test one local Krillion adapter bundle with a pinned base model."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time

BUNDLE = Path(__file__).resolve().parent
SMOKE = ("Name a fruit with a pit.", "Name a musical instrument made of wood.",
         "Name a city in Italy.", "Name an animal with a shell.")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python play.py "prompt" or python play.py --smoke')
    os.environ["HF_HUB_OFFLINE"] = "1"
    info = json.loads((BUNDLE / "manifest.json").read_text())
    for filename, checksum in info["files"].items():
        if digest(BUNDLE / filename) != checksum:
            raise SystemExit(f"Failed checksum for {filename}")

    from huggingface_hub import snapshot_download
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
    from prompts import list_messages, messages, parse_final_list

    base = snapshot_download(info["base_model"], revision=info["revision"], local_files_only=True)
    model, tok = load(base, adapter_path=str(BUNDLE / "adapter"))
    settings = info["decoding"]
    style = settings["style"]
    sampler = make_sampler(temp=settings["temp"], top_p=settings["top_p"])
    smoke = sys.argv[1] == "--smoke"
    times = []
    for prompt in SMOKE if smoke else [sys.argv[1]]:
        start = time.monotonic()
        chat = list_messages(prompt) if style == "list" else messages(prompt, style)
        tokens = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=True)
        raw = generate(model, tok, prompt=tokens, max_tokens=settings["max_tokens"],
                       sampler=sampler, verbose=False)
        answer = next(iter(parse_final_list(raw)), "")
        elapsed = time.monotonic() - start
        if not answer or elapsed > 20:
            raise SystemExit("Empty submission or exceeded 20 seconds")
        times.append(round(elapsed, 4))
        if not smoke:
            print(answer)
    if smoke:
        result = {"seconds": times, "manifest_sha256": digest(BUNDLE / "manifest.json")}
        with (BUNDLE / "smoke.json").open("x") as stream:
            json.dump(result, stream, indent=2)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
