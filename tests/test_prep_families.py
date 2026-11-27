"""Tests for converter/prep.py family detection.

The regression that earned this file: on 2026-11-27 prep identified
Tess-4.5-26B-A3B — an Inkling-2-Mini fine-tune (Inkling2Loop arch,
128 experts, 24 layers) — as Qwen3.6-35B-A3B "by moe size class" and
paired it with the Qwen3.6 DFlash2 draft. Upstream added the
Inkling-2-Mini family to install/families.py after the 1.6.0 snapshot
the fork's table mirrored; detection must key on the architecture
before any MoE size-class fallback.

Run:  .venv/bin/python -m tests.test_prep_families
"""

from __future__ import annotations

import sys
import unittest

from converter.prep import FAMILIES, detect_family

INKLING_CONFIG = {
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "text_config": {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop_text",
        "num_hidden_layers": 24,
        "hidden_size": 2816,
        "num_experts": 128,
    },
}

QWEN36_MOE_CONFIG = {
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "model_type": "qwen3_5_moe",
    "text_config": {
        "model_type": "qwen3_5_moe_text",
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "num_experts": 256,
    },
}

QWEN38_DENSE_CONFIG = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "text_config": {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 64,
        "hidden_size": 5120,
    },
}


class TestInklingFamily(unittest.TestCase):
    def test_inkling_detected_by_architecture(self):
        family, facts, why = detect_family(INKLING_CONFIG, "/nonexistent")
        self.assertEqual(family, "Inkling-2-Mini")
        self.assertEqual(why, "architecture")
        self.assertEqual(facts["num_experts"], 128)

    def test_inkling_family_row_matches_upstream(self):
        draft, sampling, vision = FAMILIES["Inkling-2-Mini"]
        self.assertEqual(draft, "incoai/Inkling-2-Mini-DFlash2")
        # INKLING2_SAMPLING upstream: temp 1.0 / top_p 1.0 / top_k 0 —
        # deliberately NOT the Qwen defaults (1.0 / 0.95 / 20).
        self.assertEqual(sampling, (1.0, 1.0, 0))
        self.assertTrue(vision)


class TestNoRegressions(unittest.TestCase):
    def test_qwen36_moe_still_by_size_class(self):
        family, _facts, _why = detect_family(QWEN36_MOE_CONFIG, "/nonexistent")
        self.assertEqual(family, "Qwen3.6-35B-A3B")
        self.assertEqual(FAMILIES[family][0], "incoai/Qwen3.6-35B-A3B-DFlash2")

    def test_qwen38_dense_still_matches(self):
        family, _facts, _why = detect_family(QWEN38_DENSE_CONFIG, "/nonexistent")
        self.assertEqual(family, "Qwen3.8-27B")

    def test_unknown_config_still_no_match(self):
        family, _facts, _why = detect_family(
            {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
             "num_hidden_layers": 32, "hidden_size": 4096},
            "/nonexistent")
        self.assertIsNone(family)


if __name__ == "__main__":
    sys.exit(unittest.main())
