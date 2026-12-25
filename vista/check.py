"""Compare this machine with results saved on the Mac. Run through check.sh.

1 the GPU does 4-bit matrix maths and gradients  2 loss on the pick8 validation examples (Mac training log: 4.219)
3 a few real training steps lower the loss  4 the 84 dev prompts, greedy, with rft_dc_first (dcfirst_greedy_dev84)
"""
import json
import sys
import time
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import yaml
from mlx_lm import load
from mlx_lm.tuner.datasets import CacheDataset, load_dataset
from mlx_lm.tuner.trainer import default_loss, evaluate, iterate_batches
from mlx_lm.tuner.utils import linear_to_lora_layers

from krillion.generation import generate
from scripts.dev_control import DEFAULT_MODEL, load_dev, score, summarize

ROOT = Path(__file__).resolve().parent.parent
main = Path(sys.argv[1])
problems = []


def report(name, mac, here, allowed):
    ok = abs(mac - here) <= allowed
    print(f"{'ok  ' if ok else 'BAD '} {name}: Mac {mac:.3f}, here {here:.3f} (allowed difference {allowed:.3f})", flush=True)
    if not ok:
        problems.append(name)


print("== 1. GPU")
assert mx.default_device() == mx.gpu, "MLX fell back to the CPU"
print("MLX", mx.__version__, mx.device_info())
layer = nn.QuantizedLinear(512, 512, bits=4)
x = mx.random.normal((8, 512))
grad = mx.grad(lambda v: (layer(v) ** 2).sum())(x)
on_cpu = mx.grad(lambda v: (mx.quantized_matmul(v, layer.weight, layer.scales, layer.biases, bits=4, group_size=64,
                                                stream=mx.cpu) + layer.bias).square().sum())(x)
assert mx.allclose(grad, on_cpu, rtol=1e-2, atol=1e-2).item(), "GPU and CPU disagree on 4-bit gradients"
print("ok   4-bit maths and gradients match the CPU")

print("== 2. loss before training")
cfg = yaml.safe_load((ROOT / "configs/lora_7b4_rft_clean657.yaml").read_text())
model, tok = load(DEFAULT_MODEL)
data = types.SimpleNamespace(data=str(main / ".worktrees/pick8/data/sft/pick8/folds/fold_a"), train=True, test=False,
                             mask_prompt=True)
train_set, valid_set, _ = load_dataset(data, tok)
np.random.seed(cfg["seed"])
report("validation loss", 4.219, evaluate(model, CacheDataset(valid_set), cfg["batch_size"], cfg["val_batches"],
                                          cfg["max_seq_length"]), 0.02)

print("== 3. ten training steps, not kept")
mx.random.seed(cfg["seed"])
model.freeze()
linear_to_lora_layers(model, cfg["num_layers"], cfg["lora_parameters"])
model.train()
opt = optim.Adam(learning_rate=float(cfg["learning_rate"]))
step = nn.value_and_grad(model, default_loss)
losses, start = [], time.time()
for i, batch in zip(range(10), iterate_batches(CacheDataset(train_set), cfg["batch_size"], cfg["max_seq_length"], loop=True)):
    (loss, _), grads = step(model, *batch)
    opt.update(model, grads)
    mx.eval(model.parameters(), opt.state, loss)
    losses.append(loss.item())
print("losses", " ".join(f"{v:.2f}" for v in losses), f"· {(time.time() - start) / 10:.1f} s a step")
if not (np.isfinite(losses).all() and np.mean(losses[-3:]) < np.mean(losses[:3])):
    print("BAD  training did not lower the loss")
    problems.append("training")
del model, opt, step, grads
mx.clear_cache()

print("== 4. 84 dev prompts, greedy, rft_dc_first")
model, tok = load(DEFAULT_MODEL, adapter_path=str(main / "adapters/rft_dc_first_it100"))
keys, prompts, sheets = load_dev(None, 0)
rows, texts, start = {}, {}, time.time()
for pos in range(0, len(keys), 32):
    out = generate(model, tok, prompts[pos:pos + 32], "list", 1, 0.0, 80, completion_batch_size=32)
    for key, group in zip(keys[pos:pos + 32], out):
        texts[key] = group[0][0]
        rows[key] = score([texts[key]], sheets[key])
print(f"{time.time() - start:.0f} s (Mac 27 s)")
saved = json.loads((ROOT / "results/dcfirst_greedy_dev84.summary.json").read_text())
now = summarize(rows)
for field in ("valid@1", "deepcut+@1"):
    report(field, saved["metrics"][field][0], now[field][0], 3 / 84 + 1e-9)   # rounding differs between GPUs
same = sum(rows[k]["valid@1"] == saved["by_prompt"][k]["valid@1"]
           and rows[k]["deepcut+@1"] == saved["by_prompt"][k]["deepcut+@1"] for k in keys)
print(f"{same} of 84 prompts scored the same as on the Mac")
if same < 76:
    problems.append("prompts that agree")
misses = main / ".worktrees/rft-rare-dc/results/dcfirst_greedy_dev84.misses.jsonl"
if misses.exists():
    old = [json.loads(line) for line in misses.open()]
    print(f"{sum(texts[r['key']] == r['raw'] for r in old)} of {len(old)} saved Mac outputs are identical word for word")
(main / ".vista/check_outputs.json").write_text(json.dumps(texts, indent=1))

print("CHECK FAILED: " + ", ".join(problems) if problems else "CHECK OK")
sys.exit(bool(problems))
