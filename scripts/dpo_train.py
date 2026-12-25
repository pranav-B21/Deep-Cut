"""MLX LoRA DPO / SimPO (+ optional NLL anchor) trainer for Krillion gem preference learning."""

import argparse
import json
import math
import random
import time
from pathlib import Path

from krillion.generation import prompt_ids


def encode_pair(tokenizer, row: dict, *, thinking: bool = False) -> tuple[list[int], list[int], list[int]]:
    prefix = prompt_ids(tokenizer, row["prompt"], row["style"], thinking=thinking)
    if not isinstance(prefix, list):
        prefix = list(prefix["input_ids"] if hasattr(prefix, "__getitem__") and not isinstance(prefix, tuple) else prefix)
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    chosen = tokenizer.encode(row["chosen"], add_special_tokens=False) + eos
    rejected = tokenizer.encode(row["rejected"], add_special_tokens=False) + eos
    return prefix, chosen, rejected


def seq_logprob(model, prefix: list[int], completion: list[int], *, average: bool = False):
    import mlx.core as mx
    from mlx.nn.losses import cross_entropy

    tokens = mx.array([prefix + completion])
    logits = model(tokens[:, :-1])[:, len(prefix) - 1:, :].astype(mx.float32)
    targets = tokens[:, len(prefix):]
    logps = -cross_entropy(logits, targets, reduction="none").squeeze(0)
    return mx.mean(logps) if average else mx.sum(logps)


def pair_batch_logprobs(model, prefixes, completions, *, average: bool = False):
    """Compute sequence logprobs for a padded batch of (prefix, completion) pairs."""
    import mlx.core as mx
    from mlx.nn.losses import cross_entropy

    seqs = [p + c for p, c in zip(prefixes, completions, strict=True)]
    max_len = max(len(s) for s in seqs)
    pad_id = 0
    inputs = mx.array([s + [pad_id] * (max_len - len(s)) for s in seqs])
    logits = model(inputs[:, :-1]).astype(mx.float32)
    targets = inputs[:, 1:]
    tok_logps = -cross_entropy(logits, targets, reduction="none")

    # Mask covers only completion positions: [len(p)-1, len(p)+len(c)-1)
    mask_rows = []
    lengths = []
    for p, c in zip(prefixes, completions, strict=True):
        start = len(p) - 1
        end = start + len(c)
        row = [0.0] * (max_len - 1)
        for j in range(start, end):
            row[j] = 1.0
        mask_rows.append(row)
        lengths.append(max(1, len(c)))
    mask = mx.array(mask_rows, dtype=mx.float32)
    total = mx.sum(tok_logps * mask, axis=1)
    if average:
        return total / mx.array(lengths, dtype=mx.float32)
    return total


def dpo_simpo_loss(
    chosen_logp,
    rejected_logp,
    ref_chosen_logp,
    ref_rejected_logp,
    *,
    algo: str = "dpo",
    beta: float = 0.1,
    simpo_gamma: float = 0.5,
    sft_weight: float = 0.15,
    chosen_avg_logp=None,
    anchor_mask=None,
):
    """Preference loss plus an optional NLL anchor on the chosen completion.

    `anchor_mask` (1.0 / 0.0 per pair) limits the anchor to some pairs. The anchor is summed over anchored pairs and
    divided by the batch size, so each anchored pair carries the same weight whatever the mix; with every pair
    anchored (or no mask) it equals the old mean.
    """
    import mlx.core as mx
    import mlx.nn as nn

    if algo == "simpo":
        margin = beta * (chosen_logp - rejected_logp - simpo_gamma)
    else:
        chosen_delta = chosen_logp - ref_chosen_logp
        rejected_delta = rejected_logp - ref_rejected_logp
        margin = beta * (chosen_delta - rejected_delta)
    pref_loss = mx.mean(nn.softplus(-margin))
    if sft_weight > 0.0:
        per_pair = chosen_avg_logp if chosen_avg_logp is not None else chosen_logp
        if anchor_mask is None:
            nll = -mx.mean(per_pair)
        else:
            nll = -mx.sum(per_pair * anchor_mask) / per_pair.shape[0]
        total_loss = pref_loss + sft_weight * nll
    else:
        total_loss = pref_loss
    acc = mx.mean((margin > 0).astype(mx.float32))
    return total_loss, pref_loss, acc, mx.mean(margin)


def _cache_kv(layer):
    if hasattr(layer, "keys_and_values"):
        return layer.keys_and_values()
    return layer.state


def precompute_ref_logprobs(model, encoded_pairs, *, batch_size: int = 64, average: bool = False):
    """Group pairs by prompt prefix and reuse the prompt KV cache for 15x faster ref logprobs."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    by_prefix: dict[tuple[int, ...], set[tuple[int, ...]]] = {}
    for p, c, r in encoded_pairs:
        pt = tuple(p)
        bucket = by_prefix.setdefault(pt, set())
        bucket.add(tuple(c))
        bucket.add(tuple(r))

    def total(logits, targets, lengths):
        logits = logits.astype(mx.float32)
        taken = mx.take_along_axis(logits, targets[..., None], axis=-1).squeeze(-1)
        mask = mx.arange(targets.shape[1]) < mx.array(lengths)[:, None]
        return mx.where(mask, taken - mx.logsumexp(logits, axis=-1), 0.0).sum(axis=1)

    lookup: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    t0 = time.monotonic()
    items = list(by_prefix.items())
    for idx_p, (pt, comp_set) in enumerate(items, 1):
        prefix = list(pt)
        comps = sorted(comp_set, key=len)
        cache = make_prompt_cache(model)
        model(mx.array([prefix[:-1]]), cache=cache)
        mx.eval([v for layer in cache for v in _cache_kv(layer)])
        for start in range(0, len(comps), batch_size):
            chunk = comps[start:start + batch_size]
            lengths = [len(c) for c in chunk]
            n = lengths[-1]
            x = mx.array([[prefix[-1]] + list(c) + [0] * (n - len(c)) for c in chunk])
            batch = make_prompt_cache(model)
            for src, dst in zip(cache, batch, strict=True):
                dst.update_and_fetch(
                    *(mx.broadcast_to(v, (len(chunk), *v.shape[1:])) for v in _cache_kv(src))
                )
            logits = model(x[:, :-1], cache=batch)
            vals = total(logits, x[:, 1:], lengths).tolist()
            for c, v in zip(chunk, vals, strict=True):
                lookup[(pt, c)] = float(v) / max(1, len(c)) if average else float(v)
        mx.clear_cache()
        if idx_p % 100 == 0 or idx_p == len(items):
            print(f"  ref logprobs [{idx_p}/{len(items)} prompts] {time.monotonic() - t0:.1f}s", flush=True)

    ref_chosen = [lookup[(tuple(p), tuple(c))] for p, c, _ in encoded_pairs]
    ref_rejected = [lookup[(tuple(p), tuple(r))] for p, _, r in encoded_pairs]
    return ref_chosen, ref_rejected


def check_lora_flags(args, init_cfg: dict) -> list[str]:
    """Explicit --lora-* flags that disagree with the init adapter's adapter_config.json."""
    lp = init_cfg.get("lora_parameters", {})
    out = []
    for flag, have in (("lora_layers", init_cfg.get("num_layers")), ("lora_rank", lp.get("rank")),
                       ("lora_scale", lp.get("scale"))):
        given = getattr(args, flag)
        if given is not None and have is not None and float(given) != float(have):
            out.append(f"--{flag.replace('_', '-')} {given} != {have}")
    if args.lora_keys:
        keys = [k.strip() for k in args.lora_keys.split(",") if k.strip()]
        if lp.get("keys") is not None and sorted(keys) != sorted(lp["keys"]):
            out.append(f"--lora-keys {keys} != {lp['keys']}")
    return out


def save_adapter(model, out_dir: Path, config: dict):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    out_dir.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), weights)
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, required=True, help="JSONL produced by prepare_dpo.py")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--init-adapter", type=Path, help="Optional existing LoRA adapter to continue from")
    ap.add_argument("--algo", choices=["dpo", "simpo"], default="dpo")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--simpo-gamma", type=float, default=0.5)
    ap.add_argument("--sft-weight", type=float, default=0.15, help="RPO/NLL anchor weight on chosen answer")
    ap.add_argument("--steps", type=int, default=200, help="Optimizer update steps")
    ap.add_argument("--batch-size", type=int, default=4, help="Pairs per microbatch")
    ap.add_argument("--grad-accum", type=int, default=4, help="Microbatches per optimizer step")
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    # LoRA flags: defaults 16 / 16 / 20.0 / mlx_lm's default keys for a fresh adapter. With --init-adapter the LoRA
    # layout is read from the init adapter's adapter_config.json; passing a conflicting flag is an error.
    ap.add_argument("--lora-layers", type=int)
    ap.add_argument("--lora-rank", type=int)
    ap.add_argument("--lora-scale", type=float)
    ap.add_argument("--lora-keys", help="Optional comma-separated module keys for LoRA")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=0, help="Optional cap on training pairs (0 = all)")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.output.exists():
        ap.error(f"Output directory already exists: {args.output}")
    init_cfg = None
    if args.init_adapter:
        init_cfg = json.loads((args.init_adapter / "adapter_config.json").read_text())
        conflicts = check_lora_flags(args, init_cfg)
        if conflicts:
            ap.error("LoRA flags conflict with --init-adapter config: " + "; ".join(conflicts))
        if init_cfg.get("model") and init_cfg["model"] != args.model:
            print(f"warning: --model {args.model} differs from the init adapter's model {init_cfg['model']}", flush=True)
    else:
        args.lora_layers = 16 if args.lora_layers is None else args.lora_layers
        args.lora_rank = 16 if args.lora_rank is None else args.lora_rank
        args.lora_scale = 20.0 if args.lora_scale is None else args.lora_scale

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    rng = random.Random(args.seed)
    mx.random.seed(args.seed)

    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if args.max_pairs > 0:
        rows = rows[:args.max_pairs]
    if not rows:
        ap.error("No preference pairs found")
    anchors = [1.0 if r.get("anchor", True) else 0.0 for r in rows]
    print(f"{len(rows)} pairs, {int(sum(anchors))} with the SFT anchor", flush=True)

    t0 = time.monotonic()
    model, tokenizer = load(args.model, adapter_path=str(args.init_adapter) if args.init_adapter else None)
    encoded = [encode_pair(tokenizer, r, thinking=args.thinking) for r in rows]

    average = args.algo == "simpo"
    if args.algo == "dpo":
        import hashlib
        cache_key = hashlib.sha256(
            f"{args.model}|{args.init_adapter}|{args.data.resolve()}|{len(encoded)}|{args.thinking}".encode()
        ).hexdigest()[:16]
        cache_dir = args.data.parent / "ref_cache"
        cache_path = cache_dir / f"{cache_key}.json"
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text())
            ref_chosen, ref_rejected = cached["ref_chosen"], cached["ref_rejected"]
            print(f"Loaded cached reference logprobs from {cache_path} ({len(ref_chosen)} pairs)", flush=True)
        else:
            print(f"Precomputing reference logprobs for {len(encoded)} pairs...", flush=True)
            ref_chosen, ref_rejected = precompute_ref_logprobs(
                model, encoded, batch_size=64, average=False
            )
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({"ref_chosen": ref_chosen, "ref_rejected": ref_rejected}))
            print(f"Reference logprobs ready & cached at {cache_path} in {time.monotonic() - t0:.1f}s", flush=True)
    else:
        ref_chosen = [0.0] * len(encoded)
        ref_rejected = [0.0] * len(encoded)

    if args.init_adapter is None:
        model.freeze()
        lora_params = {"rank": args.lora_rank, "dropout": 0.0, "scale": args.lora_scale}
        if args.lora_keys:
            lora_params["keys"] = [k.strip() for k in args.lora_keys.split(",") if k.strip()]
        linear_to_lora_layers(model, args.lora_layers, lora_params)
        adapter_cfg = {
            "fine_tune_type": "lora",
            "model": args.model,
            "num_layers": args.lora_layers,
            "lora_parameters": lora_params,
            "algo": args.algo,
            "beta": args.beta,
            "sft_weight": args.sft_weight,
            "data": str(args.data),
            "seed": args.seed,
        }
    else:
        # The LoRA layers were built by mlx_lm.load from the init adapter's config (num_layers, rank, scale, keys,
        # dropout), and the reference log-probs above came from that same model, so the reference is the init
        # adapter, not the bare base. Only the LoRA matrices are trained; base weights stay frozen.
        model.freeze()
        n_lora = 0
        for _, module in model.named_modules():
            if hasattr(module, "lora_a"):
                module.unfreeze(keys=["lora_a", "lora_b"], recurse=False, strict=False)
                n_lora += 1
        print(f"Continuing from {args.init_adapter}: {n_lora} LoRA modules, num_layers={init_cfg['num_layers']}, "
              f"lora_parameters={init_cfg['lora_parameters']} (dropout inactive: model stays in eval mode)",
              flush=True)
        adapter_cfg = dict(init_cfg)
        adapter_cfg.update({
            "adapter_path": str(args.output), "init_adapter": str(args.init_adapter), "algo": args.algo,
            "beta": args.beta, "sft_weight": args.sft_weight, "data": str(args.data), "seed": args.seed,
            "steps": args.steps, "learning_rate": args.learning_rate, "anchor_pairs": int(sum(anchors)),
        })

    if args.grad_checkpoint:
        from mlx_lm.tuner.trainer import grad_checkpoint
        for layer in model.layers:
            grad_checkpoint(layer)

    def lr_for_step(step: int) -> float:
        warmup = max(1, int(0.1 * args.steps))
        if step < warmup:
            return args.learning_rate * (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return args.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    optimizer = optim.AdamW(learning_rate=args.learning_rate)

    def microbatch_loss(model, prefixes, chosens, rejecteds, rc, rr, am):
        cl = pair_batch_logprobs(model, prefixes, chosens, average=average)
        rl = pair_batch_logprobs(model, prefixes, rejecteds, average=average)
        if not average and args.sft_weight > 0.0:
            lengths = mx.array([max(1, len(c)) for c in chosens], dtype=mx.float32)
            c_avg = cl / lengths
        else:
            c_avg = cl
        loss, pref_loss, acc, margin = dpo_simpo_loss(
            cl, rl, rc, rr,
            algo=args.algo, beta=args.beta, simpo_gamma=args.simpo_gamma,
            sft_weight=args.sft_weight, chosen_avg_logp=c_avg, anchor_mask=am,
        )
        return loss, (pref_loss, acc, margin)

    loss_and_grad = nn.value_and_grad(model, microbatch_loss)

    order = list(range(len(encoded)))
    cursor = len(order)

    def next_indices(n: int) -> list[int]:
        nonlocal cursor
        out = []
        while len(out) < n:
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            out.append(order[cursor])
            cursor += 1
        return out

    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "train_log.jsonl"
    train_start = time.monotonic()

    for step in range(1, args.steps + 1):
        optimizer.learning_rate = lr_for_step(step - 1)
        acc_grads = None
        losses, prefs, accs, margins = [], [], [], []

        for _ in range(args.grad_accum):
            idxs = next_indices(args.batch_size)
            prefixes = [encoded[i][0] for i in idxs]
            chosens = [encoded[i][1] for i in idxs]
            rejecteds = [encoded[i][2] for i in idxs]
            rc = mx.array([ref_chosen[i] for i in idxs], dtype=mx.float32)
            rr = mx.array([ref_rejected[i] for i in idxs], dtype=mx.float32)
            am = mx.array([anchors[i] for i in idxs], dtype=mx.float32)

            (loss, (pref, acc, margin)), grads = loss_and_grad(model, prefixes, chosens, rejecteds, rc, rr, am)
            mx.eval(loss, pref, acc, margin, grads)
            losses.append(float(loss.item()))
            prefs.append(float(pref.item()))
            accs.append(float(acc.item()))
            margins.append(float(margin.item()))

            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                mx.eval(acc_grads)

        acc_grads = tree_map(lambda g: g / float(args.grad_accum), acc_grads)
        clipped_grads, grad_norm = optim.clip_grad_norm(acc_grads, max_norm=args.grad_clip)
        optimizer.update(model, clipped_grads)
        mx.eval(model.trainable_parameters(), optimizer.state, grad_norm)
        mx.clear_cache()

        entry = {
            "step": step,
            "loss": round(sum(losses) / len(losses), 4),
            "pref_loss": round(sum(prefs) / len(prefs), 4),
            "acc": round(sum(accs) / len(accs), 4),
            "margin": round(sum(margins) / len(margins), 4),
            "grad_norm": round(float(grad_norm.item()), 4),
            "lr": float(optimizer.learning_rate),
            "seconds": round(time.monotonic() - train_start, 1),
        }
        with log_path.open("a") as lf:
            lf.write(json.dumps(entry) + "\n")
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(
                f"step {step:4d}/{args.steps} | loss={entry['loss']:.4f} pref={entry['pref_loss']:.4f} "
                f"acc={entry['acc']:.3f} margin={entry['margin']:+.3f} gnorm={entry['grad_norm']:.2f} "
                f"t={entry['seconds']:.1f}s",
                flush=True,
            )
        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            save_adapter(model, args.output / f"step_{step}", adapter_cfg)

    save_adapter(model, args.output, adapter_cfg)
    print(f"Saved adapter to {args.output} in {time.monotonic() - train_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
