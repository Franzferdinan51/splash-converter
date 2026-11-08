# splash-converter

Tools for getting a fine-tuned checkpoint served by
[Splash](https://github.com/incoai/splash) — on the modern engine, and on
the last runtime that still loads Splash packages.

This is the maintained fork (upstream
[publicExcess/splash-converter](https://github.com/publicExcess/splash-converter)
is archived as deprecated). It keeps the original BF16 → `splash-packed-q4`
converter working and verified, and adds the prep tool for where Splash
actually went.

## Where Splash went (read this first)

- **Splash 1.3.1 (2026-10-09) removed Splash-package loading.** The engine
  now serves MLX and GGUF checkpoints directly: it identifies a target's
  family from the checkpoint's own config, auto-selects the family's
  DFlash2 draft, and applies per-family sampling defaults. Its installer
  maps each legacy package format to an MLX substitute
  (`splash-packed-q4` → `mlx-community/Qwen3.8-27B-4bit`,
  `splash-packed-q4-moe` → `mlx-community/Qwen3.6-35B-A3B-4bit`).
- **Packages still load in LM Studio** — its Splash backend is 1.3.0, the
  last package-capable engine. That is the legacy route's audience: if you
  serve fine-tunes through LM Studio, packages built here still work
  there today. They are a frozen format, though: any LM Studio backend
  bump past 1.3.0 ends them, and the upstream CLI/app (≥ 1.3.1) refuses
  them outright.
- So: **new work targets the modern route; the legacy route is maintained
  for LM Studio serving and for the packages already published.**

## Route 1 — modern Splash (≥ 1.3.1): `converter.prep`

```bash
python -m converter.prep check --source /path/to/checkpoint
python -m converter.prep check --source /path/to/bf16 --convert   # BF16 -> MLX 4-bit, then re-check
python -m converter.prep check --source /path/to/checkpoint --out splash-prep.json
```

Given a checkpoint directory, it reports the family the engine will find
(from config facts, never the directory name), the DFlash2 draft it will
be paired with, whether the layout loads as-is (MLX-quantized / GGUF) or
needs conversion (a BF16 checkpoint — the exact `mlx_lm convert` command
is printed, and `--convert` runs it), and the sampling the model will
actually run with — its own `generation_config.json` where the checkpoint
carries one, family defaults otherwise. Run it against a legacy package
directory and it says so, with the MLX substitute upstream maps it to.
Full detail: `docs/MODERN_SPLASH.md`.

## Route 2 — legacy packages (LM Studio / Splash ≤ 1.3.0)

Convert a Qwen3.8-27B-architecture BF16 checkpoint into a
`splash-packed-q4` package.

Splash documented the package *shape* but shipped no converter, so the
byte-level layout — section offsets, tile-major packing order, the
quantization rule, the norm conventions — was worked out from the engine
source and verified against the one reference package that exists.
Originally built to package
[Swift-Qwen3.8-27B](https://huggingface.co/ukisai/Swift-Qwen3.8-27b);
the result is at
[SiliconSpecies/Swift-Qwen3.8-27B-Splash](https://huggingface.co/SiliconSpecies/Swift-Qwen3.8-27B-Splash).
This fork's builds include the Arete-27B Splash packages
([Duckets/Arete-27B-Splash](https://huggingface.co/Duckets/Arete-27B-Splash),
[Duckets/Arete-27B-Uncensored-Splash](https://huggingface.co/Duckets/Arete-27B-Uncensored-Splash)).

```bash
python -m converter.build layers    --source /path/to/bf16 --out output/pkg/target
python -m converter.build head      --source /path/to/bf16 --out output/pkg/target
python -m converter.build embedding --source /path/to/bf16 --out output/pkg/target
python -m converter.package assemble --out output/pkg --swift /path/to/bf16 \
    --reference /path/to/an/existing/splash/package      # draft/ + vision/ are reused
python -m converter.package verify   --root output/pkg
```

Needs `numpy`. A full 64-layer conversion takes ~3 minutes; every file is
validated as it is produced and the build stops at the first failure.

### Scope

- **Works**: any checkpoint with the Qwen3.8-27B layout (64 layers, hidden 5120,
  48 GDN + 16 full-attention), schema 3 / `splash-packed-q4`.
- **Not implemented**: schema 4 / `splash-packed-q4-moe`. Upstream froze the
  format before it mattered; MoE fine-tunes (Qwen3.6-35B-A3B) go the modern
  route instead — Splash ≥ 1.3.1 serves them natively as MLX/GGUF.
- `draft/` and `vision/` are byte-copied from an existing package — this converts the
  target model, not the DFlash 2 drafter or the vision tower.

### Two things that will bite you

**Every bf16 norm section stores γ + 1**, including `query-norm` and `key-norm`.
`gdn-norm` is the lone exception and stores γ unchanged. Getting the attention norms wrong
leaves the model fluent while destroying multi-step reasoning (17×23 → 196, √169 → 5), and
**per-section error metrics will not show it** — the section contains exactly what you
intended to write; the intent was wrong. Cost: 27.5 points of task accuracy, invisible to
five separate numerical checks.

**The format has nowhere to carry `generation_config.json`.** The installer accepts exactly
five tokenizer files, and Splash deliberately kept sampling out of the package. So a packaged
model silently loses its recommended sampling on the API surface. (One more
reason new work goes the modern route: a checkpoint keeps its own
generation_config, and modern Splash applies it.) `converter/sampling_proxy.py`
is a ~50-line workaround for clients that cannot send the values themselves.

### The quantization rule

Per group of 64 input elements of one output row, derived by decoding the reference package
and confirmed bit-exact against the checkpoint it was built from:

```
mn, mx  = group min, max          maxabs = max(|mn|, |mx|)
k       = round(15 * maxabs / (mx - mn))     integer grid position of zero
|s|     = bf16(maxabs / k)
s       = +|s| if mn+mx < 0 else -|s|        sign points away from the anchor
b       = mn   if mn+mx < 0 else mx          anchor = dominant extreme
c       = clip(round((w - b) / s), 0, 15)
```

Sixteen codes span fifteen intervals of `[mn, mx]`; `k` places zero exactly on an integer
code. Dequantization is `w = c·s + b`. Reproduces the reference package's own biases
bit-for-bit and its scales bit-for-bit given `k`; the residual disagreement is tie-breaking
at exact `.5` boundaries and is fidelity-neutral.

## Verification

`tests/` (73 tests) checks against ground truth rather than self-consistency:

- Byte-identity against a verbatim C++ port of the engine's own `packSlab` reference.
- A layer rebuilt from the base checkpoint is byte-compared to the shipped reference file —
  this is what localises a wrong transform to a single section.
- A decode path that shares no index logic with the packer (scalar `struct` offset reads).
- Loader- and installer-equivalent whole-package checks, ported from Splash
  1.3.0's `WeightStore.cpp` and `install/legacy.py`, and validated against
  the reference package before being trusted.
- Norm conventions are checked against the reference package, not against our own source.

Tests skip cleanly when `refs/` (a reference package and a checkpoint) are absent:
expect 10 passed / 63 skipped without refs.

A port can drift, so there is also the engine itself:
`scripts/verify_with_engine.py --root output/pkg --splash-tree ~/splash-1.3.0`
runs Splash 1.3.0's real `install/legacy.py` validator (manifest + artifact
sizes, full hash check by default) against a package. Get the tree with
`git clone --branch 1.3.0 --depth 1 https://github.com/incoai/splash ~/splash-1.3.0`.

## Docs

`docs/MODERN_SPLASH.md` — the modern route: families, drafts, sampling, and
what the engine accepts. `docs/SPLASH_FORMAT_SPEC.md` — the legacy format as
measured: headers, section tables, packing order, the encoder rule.
`docs/TENSOR_MAPPING.md` — source tensor → destination section, per
layer type. `docs/SWIFT_COMPATIBILITY.md` — the source-side compatibility analysis.

## Credits

Original converter by **publicExcess**, who reverse-engineered the package
format from the engine source. This fork maintains it past upstream's
deprecation and adds the modern-route prep tooling.

Apache 2.0, matching Splash. Unofficial and unaffiliated.
