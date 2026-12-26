# Running this project on TACC Vista

The training code is MLX. The same code, adapters and 4-bit weights are meant to run on the Mac's Apple GPU and on Vista's
NVIDIA GPU: MLX has a CUDA build for ARM Linux, and picks the GPU by itself. That build needs glibc 2.35, so on Vista
everything runs in an Ubuntu container through `run.sh`.

| Script | Where | What it does |
|---|---|---|
| `copy_to_vista.sh` | Mac, once | Copies the project to `$WORK`. Dry run first, resumable. |
| `setup.sh` | Vista GPU node, once | Fixes paths, moves data to `$SCRATCH`, installs packages, downloads the 7B model. |
| `check.sh` | Vista GPU node | Tests the GPU and compares with two results saved on the Mac. |
| `github_key.sh` | Vista, once | Makes a key for this GitHub repo only. |
| `run.sh` | Vista GPU node | Runs any command in the container: `bash vista/run.sh python scripts/compare.py`. |

- Data, adapters and pools live in `$SCRATCH/krillion-bot`. Files unused for 10 days can be deleted there: copy results to `$WORK`.
- Code moves between the two machines through GitHub. Data, weights and keys never do.
