#!/usr/bin/env python3
"""Unit tests for SHD v4 fixed-length framing (T_in = 124), padded-tail masking,
and centered zero-mean positional encoding in `scripts/attention_on_delays/`.

Runs with pure Python stdlib (testing `v4_framing.py` and `readout_patch.py` text
transforms), and also exercises `attention_readout.py` when numpy + torch are available.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import readout_patch  # noqa: E402
import v4_framing  # noqa: E402

try:
    import numpy as np
    import torch
    import attention_readout as ar
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _VariableLengthDataset:
    def __init__(self, lengths: list[int], channels: int = 140) -> None:
        self.lengths = lengths
        self.channels = channels

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, idx: int):
        t = self.lengths[idx]
        frames = [[1.0 if (step + ch) % 7 == 0 else 0.0 for ch in range(self.channels)]
                  for step in range(t)]
        return frames, idx % 20


class V4FixedLengthFramingTest(unittest.TestCase):
    def setUp(self) -> None:
        v4_framing.reset_pending_lengths()

    def test_constant_t_in_124_across_train_val_and_test(self) -> None:
        train_ds = v4_framing.FixedLengthDataset(_VariableLengthDataset([23, 65, 100, 124]),
                                                 v4_framing.V4_FIXED_T_IN)
        val_ds = v4_framing.FixedLengthDataset(_VariableLengthDataset([31, 77, 105]),
                                               v4_framing.V4_FIXED_T_IN)
        test_ds = v4_framing.FixedLengthDataset(_VariableLengthDataset([40, 84, 95, 105]),
                                                v4_framing.V4_FIXED_T_IN)
        for ds, expected_valid in ((train_ds, [23, 65, 100, 124]),
                                   (val_ds, [31, 77, 105]),
                                   (test_ds, [40, 84, 95, 105])):
            v4_framing.reset_pending_lengths()
            for i in range(len(ds)):
                frames, _label = ds[i]
                self.assertEqual(len(frames), 124)
                # Trailing padded rows must be all zero
                for t in range(expected_valid[i], 124):
                    self.assertTrue(all(v == 0.0 for v in frames[t]))
            valid, t_in = v4_framing.pop_batch_lengths(len(ds))
            self.assertEqual(t_in, 124)
            self.assertEqual(valid, expected_valid)
            self.assertEqual(v4_framing.pending_length_count(), 0)

    def test_mask_padded_steps_zeroes_padded_tail_at_max_delay_25(self) -> None:
        # Simulate T_in = 124, max_delay = 25 -> delay_growth = 24, T_h = 148
        t_in, delay_growth = 124, 24
        t_h = t_in + delay_growth
        raw_lengths = [30, 80, 124]
        valid_t_h = [min(l + delay_growth, t_h) for l in raw_lengths]
        # Synthetic firing across all timesteps including padded tails
        spikes = [[[1.0, 2.0] for _ in raw_lengths] for _ in range(t_h)]
        masked = v4_framing.mask_padded_steps_list(spikes, valid_t_h)
        for b, vlen in enumerate(valid_t_h):
            for t in range(vlen):
                self.assertEqual(masked[t][b], [1.0, 2.0])
            for t in range(vlen, t_h):
                self.assertEqual(masked[t][b], [0.0, 0.0])

    def test_readout_patch_injects_v4_fixed_t_in_and_masking(self) -> None:
        self.assertEqual(readout_patch.V4_FIXED_T_IN, 124)
        fake_snn = (
            "from utils import set_seed\n"
            "class SnnDelays:\n"
            "    def __init__(self, config):\n"
            "        super().__init__(config)\n\n"
            "        self.config = config\n"
            "    def forward(self, x):\n"
            "        # Finally, we apply same transforms for the output layer\n"
            "        x = x.permute(1,2,0)\n"
            "                out = self.blocks[-1][1][0].v_seq\n\n"
            "        return out\n"
        )
        patched_snn = readout_patch.patch_text(fake_snn)
        self.assertIn("mask_padded_steps", patched_snn)
        self.assertIn("centered_position", patched_snn)
        self.assertIn("pop_batch_lengths", patched_snn)

        fake_datasets = (
            "def SHD_dataloaders(config):\n"
            "  train_loader = DataLoader(train_dataset, num_workers=0)\n"
            "  test_loader = DataLoader(test_dataset, num_workers=0)\n"
            "def SSC_dataloaders(config):\n"
            "  pass\n"
        )
        patched_ds = readout_patch.patch_datasets_text(fake_datasets)
        self.assertIn("FixedLengthDataset", patched_ds)
        self.assertEqual(patched_ds.count("IndexRecorder("), 2)

    @unittest.skipUnless(HAS_TORCH, "numpy/torch not installed in this environment")
    def test_centered_positional_code_zero_mean_and_masked_readout(self) -> None:
        for t_steps in (1, 17, 100, 124, 148):
            pos = ar.positional_code(t_steps, centered=True)
            self.assertEqual(pos.shape, (t_steps, 32))
            self.assertLess(float(np.abs(pos.mean(axis=0)).max()), 1e-6)

        module = ar.AttentionReadout(16, 20, seed=5400001, centered_position=True)
        t_h = 148
        valid_lengths = torch.tensor([54, 104, 148], dtype=torch.long)
        s = torch.ones((t_h, 3, 16), dtype=torch.float32)
        masked = ar.mask_padded_steps(s, valid_lengths)
        for b, vlen in enumerate(valid_lengths.tolist()):
            if vlen < t_h:
                self.assertEqual(float(masked[vlen:, b].abs().sum()), 0.0)
        out = module(s, valid_lengths=valid_lengths)
        self.assertEqual(tuple(out.shape), (3, 20))
        self.assertTrue(bool(torch.isfinite(out).all()))


if __name__ == "__main__":
    unittest.main()
