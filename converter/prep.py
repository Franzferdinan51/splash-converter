"""Prep a checkpoint for MODERN Splash (>= 1.3.1): family, draft, sampling.

Why this exists: Splash 1.3.1 (2026-10-09) removed Splash-package loading.
The engine now serves MLX and GGUF checkpoints directly, identifies a
target's family from the checkpoint's own configuration (never its repo
name), auto-selects the family's DFlash2 draft, and applies the family's
sampling defaults to any request field a client leaves out. The old
package format could not even carry `generation_config.json`; the modern
route can, because the checkpoint keeps its own files.

This tool answers, for a local checkpoint directory, the questions the
modern engine will ask of it:

- Which family does its config describe (install/families.py, Splash 1.6.0)?
- Which DFlash2 draft will the engine pair with it?
- Is it in a form the engine loads as-is (MLX-quantized / GGUF), or does
  it still need conversion (a BF16 checkpoint)?
- What sampling will it actually run with — its own generation_config,
  or the family defaults?

It writes nothing unless asked: the report goes to stdout, and
`--out PATH` also writes the machine-readable sidecar (splash-prep.json)
that a later packaging step can consume.

Family facts below mirror incoai/splash install/families.py at 1.6.0,
plus the Inkling-2-Mini family upstream added on main since
(re-checked 2026-11-27), and
the format redirect in install/models.py (PACKAGE_REPLACEMENTS). If
upstream moves, re-check those two files — they are the source of truth.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

# --- upstream facts (incoai/splash @ 1.6.0) ---------------------------------

# install/families.py: name -> (draft_repo, (temperature, top_p, top_k), vision)
FAMILIES = {
    "Qwen3.8-27B": ("incoai/Qwen3.8-27B-DFlash2", (1.0, 0.95, 20), True),
    "Qwen3.6-35B-A3B": ("incoai/Qwen3.6-35B-A3B-DFlash2", (1.0, 0.95, 20), True),
    "Qwen3.5-122B-A10B": ("incoai/Ornith-1.5-122B-DFlash2", (1.0, 0.95, 20), True),
    "Qwen3.8-Flash-Next": ("incoai/Qwen3.8-Flash-Next-DFlash2", (1.0, 0.95, 20), True),
    "Flint": ("incoai/Flint-DFlash2", (1.0, 0.95, 20), False),
    # Added upstream after the 1.6.0 snapshot this table mirrors (current
    # install/families.py on main, re-checked 2026-11-27). Inkling 2's own
    # sampling is temp 1.0 / top_p 1.0 / top_k 0 (INKLING2_SAMPLING, from
    # its GGUF release), NOT the Qwen numbers.
    "Inkling-2-Mini": ("incoai/Inkling-2-Mini-DFlash2", (1.0, 1.0, 0), True),
}

# install/models.py: legacy package format -> the MLX model upstream
# substitutes for it. A package directory is reported, never converted.
PACKAGE_REPLACEMENTS = {
    "splash-packed-q4": "mlx-community/Qwen3.8-27B-4bit",
    "splash-packed-q4-moe": "mlx-community/Qwen3.6-35B-A3B-4bit",
}


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _text_config(config):
    """The language-model config, whether nested (VL) or flat."""
    if isinstance(config.get("text_config"), dict):
        return config["text_config"]
    return config


def _total_params(source):
    """Total parameter count from the safetensors index, or None."""
    index = os.path.join(source, "model.safetensors.index.json")
    if not os.path.exists(index):
        single = os.path.join(source, "model.safetensors")
        if os.path.exists(single):
            try:
                import struct

                with open(single, "rb") as f:
                    (n,) = struct.unpack("<Q", f.read(8))
                    header = json.loads(f.read(n))
                return sum(v["data_offsets"][1] - v["data_offsets"][0]
                           for k, v in header.items() if k != "__metadata__") // 2
            except Exception:
                return None
        return None
    try:
        idx = _load_json(index)
        # The index gives file spans, not element counts; use shard sizes of
        # BF16 as a size-class estimate only (bytes / 2 bytes per param).
        total_bytes = 0
        for name in set(idx["weight_map"].values()):
            total_bytes += os.path.getsize(os.path.join(source, name))
        return total_bytes // 2
    except Exception:
        return None


def detect_family(config, source):
    """(family_name, facts, confidence) from config facts alone.

    Mirrors the engine's stance: family comes from the configuration the
    checkpoint describes, never from its directory or repo name.
    """
    text = _text_config(config)
    archs = list(dict.fromkeys(
        str(a) for a in (config.get("architectures") or [])
        + (text.get("architectures") or [])))
    model_type = str(text.get("model_type") or config.get("model_type") or "")
    layers = text.get("num_hidden_layers")
    hidden = text.get("hidden_size")
    experts = text.get("num_experts") or text.get("n_routed_experts")
    joined = " ".join(archs + [model_type]).lower()

    facts = {
        "architectures": archs,
        "model_type": model_type,
        "num_hidden_layers": layers,
        "hidden_size": hidden,
        "num_experts": experts,
    }

    if "flint" in joined:
        return "Flint", facts, "architecture"
    if "flash" in joined and "next" in joined:
        return "Qwen3.8-Flash-Next", facts, "architecture"
    if "inkling" in joined:
        # Inkling 2 is an MoE (128 experts, 24 layers, ~26B): without this
        # architecture check it falls into the MoE size-class branch below
        # and comes out as Qwen3.6-35B-A3B with the wrong draft.
        return "Inkling-2-Mini", facts, "architecture"

    if experts:
        # MoE families are told apart by size (docs/models.md).
        params = _total_params(source)
        facts["approx_params"] = params
        if layers == 40 or (params and params < 60e9):
            return "Qwen3.6-35B-A3B", facts, "moe size class (40 layers / ~35B)"
        if params and params > 90e9:
            return "Qwen3.5-122B-A10B", facts, "moe size class (~122B)"
        return None, facts, "moe, size class unclear"

    if layers == 64 and hidden == 5120:
        return "Qwen3.8-27B", facts, "64 layers, hidden 5120, dense"
    return None, facts, "no family match"


def detect_format(source):
    """(kind, detail): what the directory is, in the engine's terms."""
    manifest_path = os.path.join(source, "manifest.json")
    if os.path.exists(manifest_path):
        try:
            manifest = _load_json(manifest_path)
            name = (manifest.get("format") or {}).get("name")
        except Exception:
            name = None
        if name in PACKAGE_REPLACEMENTS:
            return "legacy-package", name
        return "unknown-manifest", name
    names = os.listdir(source)
    if any(n.endswith(".gguf") for n in names):
        return "gguf", next(n for n in names if n.endswith(".gguf"))
    config_path = os.path.join(source, "config.json")
    if os.path.exists(config_path):
        config = _load_json(config_path)
        if isinstance(config.get("quantization"), dict):
            return "mlx-quantized", config["quantization"]
        if any(n.endswith(".safetensors") for n in names):
            return "bf16-checkpoint", "safetensors, no quantization declared"
    return "unknown", "no config.json / weights found"


def read_sampling(source, family):
    """The sampling a request actually gets: generation_config wins,
    family defaults fill the gaps (server behaviour, families.py)."""
    defaults = FAMILIES[family][1] if family in FAMILIES else (1.0, 0.95, 20)
    sampling = {
        "temperature": defaults[0],
        "top_p": defaults[1],
        "top_k": defaults[2],
        "source": "family defaults",
    }
    gen_path = os.path.join(source, "generation_config.json")
    if os.path.exists(gen_path):
        try:
            gen = _load_json(gen_path)
            for key in ("temperature", "top_p", "top_k"):
                if isinstance(gen.get(key), (int, float)) and gen[key]:
                    sampling[key] = gen[key]
                    sampling["source"] = "generation_config.json"
        except Exception:
            pass
    return sampling


def check(source, convert_to=None, log=print):
    if not os.path.isdir(source):
        raise SystemExit(f"not a directory: {source}")
    kind, detail = detect_format(source)

    report = {"source": os.path.abspath(source), "format": kind}

    if kind == "legacy-package":
        report["legacy_format"] = detail
        report["modern_substitute"] = PACKAGE_REPLACEMENTS[detail]
        log(f"format:    legacy Splash package ({detail})")
        log("verdict:   loads ONLY in LM Studio's Splash backend <= 1.3.0.")
        log(f"           modern Splash (>= 1.3.1) substitutes {PACKAGE_REPLACEMENTS[detail]}")
        log("           for this format. To serve the fine-tune itself on modern")
        log("           Splash, prep its MLX or GGUF checkpoint instead.")
        return report

    config_path = os.path.join(source, "config.json")
    if not os.path.exists(config_path):
        log(f"format:    {kind} ({detail})")
        log("verdict:   no config.json — not a servable checkpoint directory.")
        report["family"] = None
        return report

    config = _load_json(config_path)
    family, facts, why = detect_family(config, source)
    report["facts"] = facts
    report["family"] = family

    if family is None:
        log(f"facts:     {facts}")
        log("verdict:   no Splash family matches this configuration.")
        log("           modern Splash serves the families listed in")
        log("           install/families.py; this checkpoint is not one of them.")
        return report

    draft_repo, _, vision = FAMILIES[family]
    sampling = read_sampling(source, family)
    report.update({
        "draft_repo": draft_repo,
        "vision": vision,
        "sampling": sampling,
    })

    log(f"family:    {family}  (by {why})")
    log(f"draft:     {draft_repo} (auto-selected by the engine)")
    log(f"vision:    {'yes' if vision else 'no — text only'}")
    log(f"sampling:  temp {sampling['temperature']} / top_p {sampling['top_p']} / "
        f"top_k {sampling['top_k']}  ({sampling['source']})")

    if kind == "mlx-quantized":
        log(f"format:    MLX quantized {detail}")
        log("verdict:   loads in modern Splash as-is.")
        report["serve"] = f"splash serve --model {source}"
    elif kind == "gguf":
        log(f"format:    GGUF ({detail})")
        log("verdict:   loads in modern Splash as-is (a mostly-unquantized")
        log("           GGUF is refused by the engine; this check does not")
        log("           read tensor types).")
        report["serve"] = f"splash serve --model {source}"
    elif kind == "bf16-checkpoint":
        out = convert_to or (source.rstrip("/") + "-mlx-4bit")
        cmd = [sys.executable, "-m", "mlx_lm", "convert",
               "--hf-path", source, "--mlx-path", out,
               "-q", "--q-bits", "4", "--q-group-size", "64"]
        report["convert_command"] = " ".join(cmd)
        report["convert_out"] = out
        log("format:    BF16 checkpoint — the engine loads MLX/GGUF targets,")
        log("           not raw BF16. Convert with mlx-lm (4-bit, group 64 —")
        log("           the quantization the family's own MLX release uses):")
        log(f"             {' '.join(cmd)}")
        log("verdict:   convert, then re-run this check on the output.")
    else:
        log(f"format:    {kind} ({detail})")
        log("verdict:   unrecognized layout — see docs/MODERN_SPLASH.md.")
    return report


def convert(source, out, log=print):
    """Run the mlx-lm conversion this check prescribes."""
    cmd = [sys.executable, "-m", "mlx_lm", "convert",
           "--hf-path", source, "--mlx-path", out,
           "-q", "--q-bits", "4", "--q-group-size", "64"]
    log("running: " + " ".join(cmd))
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise SystemExit(f"mlx_lm convert failed ({proc.returncode}) — "
                         "is mlx-lm installed for this python?")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="converter.prep")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="family / draft / format / sampling report")
    c.add_argument("--source", required=True)
    c.add_argument("--out", help="also write the JSON sidecar here")
    c.add_argument("--convert", action="store_true",
                   help="if the source is a BF16 checkpoint, run the "
                        "mlx-lm conversion and check the result")
    args = p.parse_args(argv)

    report = check(args.source)
    if args.convert and report.get("convert_command"):
        out_dir = convert(args.source, report["convert_out"])
        print("--- converted; checking the result ---")
        report = check(out_dir)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
            f.write("\n")
        print(f"sidecar:   {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
