# Modern Splash (≥ 1.3.1): how a checkpoint gets served now

Splash 1.3.1 (2026-10-09) removed Splash-package loading. There is no
package format anymore — the engine serves checkpoints. This document is
the map `converter.prep` is built from; the source of truth is upstream
`incoai/splash`, chiefly `install/families.py`, `install/models.py`, and
`docs/models.md`. Re-check those when upstream moves.

## Families

A target's family is found from the checkpoint's own configuration —
tensor shapes and config fields — never from its repository or directory
name. Each family has a released DFlash2 draft the engine selects
automatically, a chat format, and sampling defaults a request gets for
any field it leaves out.

| Family | Draft (auto-selected) | Sampling (temp / top_p / top_k) | Vision |
|---|---|---|---|
| Qwen3.8-27B | `incoai/Qwen3.8-27B-DFlash2` | 1.0 / 0.95 / 20 | yes |
| Qwen3.6-35B-A3B | `incoai/Qwen3.6-35B-A3B-DFlash2` | 1.0 / 0.95 / 20 | yes |
| Qwen3.5-122B-A10B (incl. its fine-tune Ornith-1.5-122B) | `incoai/Ornith-1.5-122B-DFlash2` | 1.0 / 0.95 / 20 | yes |
| Qwen3.8-Flash-Next | `incoai/Qwen3.8-Flash-Next-DFlash2` | 1.0 / 0.95 / 20 | yes |
| Flint | `incoai/Flint-DFlash2` | 1.0 / 0.95 / 20 | no — text only |

The two MoE families (`qwen3_5_moe_text`) are told apart by size.
Fine-tunes belong to their base model's family.

## What the engine loads

- **MLX targets**: a checkpoint whose `config.json` declares
  `quantization` (mode / bits / group size) in a format it loads —
  e.g. `mlx-community/Qwen3.8-27B-4bit`. NVFP4 and FP8 checkpoints of the
  supported families also load.
- **GGUF targets**: identified by the GGUF header's derived config. A
  GGUF holding most of its values unquantized is refused — quantize
  first.
- **Not** raw BF16 safetensors. Convert a BF16 fine-tune with mlx-lm:

  ```bash
  python -m mlx_lm convert --hf-path /path/to/bf16 \
      --mlx-path /path/to/mlx-4bit -q --q-bits 4 --q-group-size 64
  ```

  (4-bit / group 64 matches the quantization of the families' own MLX
  releases.) `converter.prep check --convert` runs exactly this and
  re-checks the output.

- Serving a local directory:
  `splash serve --model local/NAME --model-dir /path/to/checkpoint`,
  or `--model owner/repo` for a Hub checkpoint.

## Sampling: the problem the package format couldn't solve

The legacy package had nowhere to carry `generation_config.json`, so a
packaged model's recommended sampling silently vanished. The modern
route keeps the checkpoint's own files: a `generation_config.json` in the
checkpoint is the model's own statement, and the family's defaults
(above) cover whatever a request leaves out. `converter.prep` reports
the effective sampling and where it came from, so a fine-tune shipping
the wrong generation config is visible before it is served, not after.

## Legacy packages under modern Splash

The installer keeps a redirect for the frozen formats
(`install/models.py`, `PACKAGE_REPLACEMENTS`): a `splash-packed-q4`
package is replaced by `mlx-community/Qwen3.8-27B-4bit`, a
`splash-packed-q4-moe` package by `mlx-community/Qwen3.6-35B-A3B-4bit`.
Note what that means: upstream substitutes the *base* MLX model — a
fine-tune's weights are not carried over. To serve a fine-tune on modern
Splash, prep its own MLX/GGUF checkpoint; do not ship it a package.

Packages still load where the runtime is Splash 1.3.0 — today, that is
LM Studio's Splash backend. See the README's legacy route for building
and verifying them.
