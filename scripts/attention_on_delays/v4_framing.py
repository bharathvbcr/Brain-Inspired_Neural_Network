"""SHD v4 fixed-length framing and padding-length tracking for the Python delay-SNN harness.

Under v1–v3 (`AMENDMENT_2026-11-11`), `pad_sequence_collate` padded each batch to its longest
member, so `T_in` varied from 89 to 124 across training batches and 84 to 105 across unshuffled
class-sorted test batches, and trailing padded steps fired at 1.9–8.5% under `max_delay = 25`.

In v4, every train, validation, and test sample is framed to constant `V4_FIXED_T_IN = 124`
steps before collation, while each sample's true unpadded length is recorded so downstream
`mask_padded_steps` zeroes trailing padded steps and prevents padded-tail firing.
"""

from __future__ import annotations

from collections import deque

V4_FIXED_T_IN = 124

_PENDING_LENGTHS: deque[tuple[int, int]] = deque()


def reset_pending_lengths() -> None:
    """Clear any recorded sample lengths (useful in tests)."""
    _PENDING_LENGTHS.clear()


def pending_length_count() -> int:
    return len(_PENDING_LENGTHS)


def pad_or_truncate_frames(frames, target_t: int = V4_FIXED_T_IN):
    """Pad (with trailing zeros) or truncate a `[T, C]` array/sequence to `[target_t, C]`.

    Returns `(fixed_frames, valid_len)` where `valid_len = min(original_T, target_t)`.
    Supports numpy arrays, PyTorch tensors, and plain Python nested lists.
    """
    if target_t < 1:
        raise ValueError(f"target_t must be >= 1, got {target_t}")
    orig_t = len(frames)
    valid_len = min(orig_t, target_t)
    if orig_t == target_t:
        return frames, valid_len
    if orig_t > target_t:
        return frames[:target_t], valid_len
    pad_t = target_t - orig_t
    # numpy.ndarray or torch.Tensor
    if hasattr(frames, "shape") and hasattr(frames, "dtype"):
        mod = type(frames).__module__
        if mod.startswith("torch"):
            import torch
            pad = torch.zeros((pad_t, *frames.shape[1:]), dtype=frames.dtype, device=frames.device)
            return torch.cat([frames, pad], dim=0), valid_len
        import numpy as np
        pad = np.zeros((pad_t, *frames.shape[1:]), dtype=frames.dtype)
        return np.concatenate([frames, pad], axis=0), valid_len
    # Plain Python sequence of rows
    n_cols = len(frames[0]) if orig_t > 0 else 0
    pad = [[0.0] * n_cols for _ in range(pad_t)]
    return list(frames) + pad, valid_len


class FixedLengthDataset:
    """Dataset wrapper that frames every sample to constant `t_in` (default 124) steps
    and records each fetched sample's `(valid_len, t_in)` for padding masking."""

    def __init__(self, inner, t_in: int = V4_FIXED_T_IN) -> None:
        if t_in < 1:
            raise ValueError(f"fixed_t_in must be >= 1, got {t_in}")
        self.inner = inner
        self.t_in = int(t_in)

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, index: int):
        item = self.inner[index]
        frames, rest = item[0], item[1:]
        fixed, valid_len = pad_or_truncate_frames(frames, self.t_in)
        _PENDING_LENGTHS.append((valid_len, self.t_in))
        return (fixed, *rest)


def pop_batch_lengths(batch_size: int) -> tuple[list[int], int]:
    """Pop `batch_size` recorded `(valid_len, t_in)` entries for the current batch."""
    if len(_PENDING_LENGTHS) < batch_size:
        raise RuntimeError(
            f"expected {batch_size} recorded sample lengths, only {len(_PENDING_LENGTHS)} pending"
        )
    entries = [_PENDING_LENGTHS.popleft() for _ in range(batch_size)]
    t_ins = {t_in for _, t_in in entries}
    if len(t_ins) != 1:
        raise RuntimeError(f"mixed fixed_t_in values in one batch: {sorted(t_ins)}")
    return [valid for valid, _ in entries], next(iter(t_ins))


def mask_padded_steps_list(s: list[list[list[float]]], valid_lengths: list[int]) -> list[list[list[float]]]:
    """Pure-Python reference for zeroing trailing padded steps on `[T, batch, hidden]`."""
    t_steps = len(s)
    out = []
    for t in range(t_steps):
        row = []
        for b, vec in enumerate(s[t]):
            if t < valid_lengths[b]:
                row.append(list(vec))
            else:
                row.append([0.0] * len(vec))
        out.append(row)
    return out
