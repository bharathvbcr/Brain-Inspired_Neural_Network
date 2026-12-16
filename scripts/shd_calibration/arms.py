"""Eight-arm extension of the matched SHD BPTT instrument (G5/G6 + attention).

Arms:
    Base:      ff+fixed, ff+alif, rec+fixed, rec+alif
    Attention: ff+fixed+attn, ff+alif+attn, rec+fixed+attn, rec+alif+attn

Mirrors `binn-learn/src/shd_matched_arms.rs` and `binn-learn/src/shd_attention.rs`
for the default `ReadoutVariant` (`SHDWGT3` container). Non-default readout
variants (`no_position`, `qk_norm`, `SHDWGT4`) are deliberately out of scope.

`model.loss_and_gradient` stays the untouched ff+fixed reference. This module
implements the general form and **must** reproduce it bit-identically at
`ff+fixed` — that is Gate F at the algebra level, checked by `selftest()`.
With `W_a = 0`, every `+attn` arm must also reproduce its base arm bit-identically.

Forward
    u_h(t)  = alpha * u_h(t-1) * (1 - s_h(t-1))          # detached reset
              + sum_c w_in[h,c] * count_c(t)
              + sum_j w_rec[h,j] * s_j(t-1)              # recurrent arms only
    a_h(t)  = rho * a_h(t-1) + s_h(t-1)                  # alif arms only
    th_h(t) = THRESHOLD + beta_a * a_h(t)                # alif arms only
    s_h(t)  = 1[u_h(t) >= th_h(t)]

Attention read-out (`+attn` arms only, additive on top of rate read-out)
    z_0(t)  = W_e^T s(t) + pos(t)                        # W_e: [hidden, d_model]
    for each block in 0..layers:
        q, k, v = W_q z(t), W_k z(t), W_v z(t)           # each [d_model, d_model]
        A       = softmax_row(q k^T / sqrt(d_model))     # [T, T]
        z(t)   <- z(t) + W_o (A v)(t)                    # residual
    pooled  = mean_t z_L(t)                              # [d_model]
    logits += W_a pooled                                 # W_a: [n_classes, d_model]

Backward (reset stays detached, matching the shipped reference)
    ds_j(t) = direct_spike_j
              + sum_h du_next_h * w_rec[h,j]             # recurrent arms only
              + ds_attn[t, j]                            # attention arms only
              + da_next_j                                # alif arms only
    g_j(t)  = ds_j(t) * surrogate'(u_j(t) - th_j(t))
    du_h(t) = g_h(t) + alpha * (1 - s_h(t)) * du_next_h
    da_h(t) = -beta_a * g_h(t) + rho * da_next_h         # alif arms only

    grad_w_in [h,c] += du_h(t) * count_c(t)
    grad_w_rec[h,j] += du_h(t) * s_j(t-1)                # zero diagonal enforced

With `recurrent=False, adaptive=False, attention=False` every guarded term
drops out and the expressions collapse term-for-term onto
`model.loss_and_gradient`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
import time

import numpy as np

from .data import Contract, FramedSample, frame_events, read_event_cache, write_json_atomic
from .model import (
    ADAM_EPS,
    BETA1,
    BETA2,
    Forward,
    Gradient,
    PHYSICAL_TAU_MS,
    THRESHOLD,
    WEIGHT_MAGIC,
    Weights,
    _frame_matrix,
    load_orders,
    load_weights,
    one_cycle_lr,
    surrogate_derivative,
)

# Matches binn-learn/src/shd_alif.rs DEFAULT_TAU_A / DEFAULT_BETA_A, and
# rho = exp(-1/tau_a) as computed at shd_alif.rs:271.
DEFAULT_TAU_A = np.float32(20.0)
DEFAULT_BETA_A = np.float32(0.18)

# Matches binn-learn/src/shd_attention.rs constants.
ATTENTION_MIN_CYCLES = np.float32(1.0)
ATTENTION_MAX_CYCLES = np.float32(64.0)
DEFAULT_ATTENTION_DIM = 32
DEFAULT_ATTENTION_LAYERS = 1

WEIGHT_MAGIC_V2 = b"SHDWGT2\0"
WEIGHT_MAGIC_V3 = b"SHDWGT3\0"
WEIGHT_MAGIC_V4 = b"SHDWGT4\0"

BASE_ARMS = ("ff+fixed", "ff+alif", "rec+fixed", "rec+alif")
ATTENTION_ARMS = (
    "ff+fixed+attn",
    "ff+alif+attn",
    "rec+fixed+attn",
    "rec+alif+attn",
)
ARMS = BASE_ARMS + ATTENTION_ARMS


@dataclass(frozen=True)
class Arm:
    recurrent: bool
    adaptive: bool
    attention: bool = False

    @property
    def label(self) -> str:
        base = f"{'rec' if self.recurrent else 'ff'}+{'alif' if self.adaptive else 'fixed'}"
        return f"{base}+attn" if self.attention else base

    @property
    def code(self) -> int:
        return int(self.recurrent) | (int(self.adaptive) << 1) | (int(self.attention) << 2)

    @staticmethod
    def from_code(code: int) -> "Arm":
        if code < 0 or code > 0b111:
            raise ValueError(f"unknown arm code {code} in weight file")
        return Arm(
            recurrent=bool(code & 1),
            adaptive=bool(code & 2),
            attention=bool(code & 4),
        )

    @staticmethod
    def from_label(label: str) -> "Arm":
        mapping = {
            "ff+fixed": Arm(False, False, False),
            "ff+alif": Arm(False, True, False),
            "rec+fixed": Arm(True, False, False),
            "rec+alif": Arm(True, True, False),
            "ff+fixed+attn": Arm(False, False, True),
            "ff+alif+attn": Arm(False, True, True),
            "rec+fixed+attn": Arm(True, False, True),
            "rec+alif+attn": Arm(True, True, True),
        }
        if label not in mapping:
            raise ValueError(f"unknown arm {label!r}; expected one of {ARMS}")
        return mapping[label]


@dataclass
class AttentionBlock:
    """One attention block; all four matrices are [d_model, d_model] float32, row-major [out, in]."""

    w_q: np.ndarray
    w_k: np.ndarray
    w_v: np.ndarray
    w_o: np.ndarray

    @staticmethod
    def zeros(d_model: int) -> "AttentionBlock":
        return AttentionBlock(
            w_q=np.zeros((d_model, d_model), dtype=np.float32),
            w_k=np.zeros((d_model, d_model), dtype=np.float32),
            w_v=np.zeros((d_model, d_model), dtype=np.float32),
            w_o=np.zeros((d_model, d_model), dtype=np.float32),
        )

    def copy(self) -> "AttentionBlock":
        return AttentionBlock(
            w_q=self.w_q.copy(),
            w_k=self.w_k.copy(),
            w_v=self.w_v.copy(),
            w_o=self.w_o.copy(),
        )

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (self.w_q, self.w_k, self.w_v, self.w_o)


@dataclass
class AttentionParams:
    """Parameters of the time-axis attention read-out (default ReadoutVariant)."""

    w_e: np.ndarray  # [hidden, d_model]
    blocks: list[AttentionBlock]
    w_a: np.ndarray  # [n_classes, d_model]

    @property
    def hidden(self) -> int:
        return int(self.w_e.shape[0])

    @property
    def d_model(self) -> int:
        return int(self.w_e.shape[1])

    @property
    def layers(self) -> int:
        return len(self.blocks)

    @property
    def n_classes(self) -> int:
        return int(self.w_a.shape[0])

    def copy(self) -> "AttentionParams":
        return AttentionParams(
            w_e=self.w_e.copy(),
            blocks=[block.copy() for block in self.blocks],
            w_a=self.w_a.copy(),
        )

    def arrays(self) -> list[np.ndarray]:
        """Canonical parameter order matching Rust `AttentionParams::iter_all`."""
        result: list[np.ndarray] = [self.w_e]
        for block in self.blocks:
            result.extend(block.arrays())
        result.append(self.w_a)
        return result

    def check_shapes(self, hidden: int, n_classes: int) -> None:
        d = self.d_model
        if d < 2 or d % 2 != 0:
            raise ValueError(f"attention d_model must be even and >= 2, got {d}")
        if len(self.blocks) == 0:
            raise ValueError("attention layers must be >= 1")
        if self.w_e.shape != (hidden, d):
            raise ValueError(f"attention w_e shape {self.w_e.shape} != ({hidden}, {d})")
        for idx, block in enumerate(self.blocks):
            for name, mat in (
                ("w_q", block.w_q),
                ("w_k", block.w_k),
                ("w_v", block.w_v),
                ("w_o", block.w_o),
            ):
                if mat.shape != (d, d):
                    raise ValueError(
                        f"attention block {idx} {name} shape {mat.shape} != ({d}, {d})"
                    )
        if self.w_a.shape != (n_classes, d):
            raise ValueError(f"attention w_a shape {self.w_a.shape} != ({n_classes}, {d})")


@dataclass
class AttentionGradient:
    w_e: np.ndarray
    blocks: list[AttentionBlock]
    w_a: np.ndarray

    @staticmethod
    def zeros_like(params: AttentionParams) -> "AttentionGradient":
        return AttentionGradient(
            w_e=np.zeros_like(params.w_e),
            blocks=[AttentionBlock.zeros(params.d_model) for _ in params.blocks],
            w_a=np.zeros_like(params.w_a),
        )

    def arrays(self) -> list[np.ndarray]:
        result: list[np.ndarray] = [self.w_e]
        for block in self.blocks:
            result.extend(block.arrays())
        result.append(self.w_a)
        return result

    def add_assign(self, other: "AttentionGradient") -> None:
        self.w_e += other.w_e
        for dst, src in zip(self.blocks, other.blocks, strict=True):
            dst.w_q += src.w_q
            dst.w_k += src.w_k
            dst.w_v += src.w_v
            dst.w_o += src.w_o
        self.w_a += other.w_a

    def scale(self, factor: np.float32) -> None:
        self.w_e *= factor
        for block in self.blocks:
            block.w_q *= factor
            block.w_k *= factor
            block.w_v *= factor
            block.w_o *= factor
        self.w_a *= factor

    def sum_squares(self) -> float:
        return sum(float(np.sum(arr * arr, dtype=np.float64)) for arr in self.arrays())

    def finite(self) -> bool:
        return all(bool(np.all(np.isfinite(arr))) for arr in self.arrays())


@dataclass
class AttentionCache:
    z: list[np.ndarray]
    q: list[np.ndarray]
    k: list[np.ndarray]
    v: list[np.ndarray]
    a: list[np.ndarray]
    c: list[np.ndarray]
    pooled: np.ndarray


@dataclass
class ArmWeights:
    """`Weights` plus optional recurrent and attention blocks."""

    base: Weights
    w_rec: np.ndarray | None = None
    tau_a: np.float32 = DEFAULT_TAU_A
    beta_a: np.float32 = DEFAULT_BETA_A
    attn: AttentionParams | None = None

    @property
    def hidden(self) -> int:
        return self.base.hidden

    @property
    def n_inputs(self) -> int:
        return self.base.n_inputs

    @property
    def n_classes(self) -> int:
        return self.base.n_classes

    def enforce_zero_diagonal(self) -> None:
        if self.w_rec is not None:
            np.fill_diagonal(self.w_rec, np.float32(0.0))


@dataclass
class ArmGradient:
    base: Gradient
    w_rec: np.ndarray | None = None
    attn: AttentionGradient | None = None

    @staticmethod
    def zeros_like(weights: ArmWeights) -> "ArmGradient":
        return ArmGradient(
            base=Gradient(
                np.zeros_like(weights.base.w_in),
                np.zeros_like(weights.base.w_out),
                np.zeros_like(weights.base.b_out),
            ),
            w_rec=None if weights.w_rec is None else np.zeros_like(weights.w_rec),
            attn=None if weights.attn is None else AttentionGradient.zeros_like(weights.attn),
        )

    def add_assign(self, other: "ArmGradient") -> None:
        self.base.w_in += other.base.w_in
        self.base.w_out += other.base.w_out
        self.base.b_out += other.base.b_out
        if self.w_rec is not None and other.w_rec is not None:
            self.w_rec += other.w_rec
        if self.attn is not None and other.attn is not None:
            self.attn.add_assign(other.attn)

    def scale(self, factor: np.float32) -> None:
        self.base.w_in *= factor
        self.base.w_out *= factor
        self.base.b_out *= factor
        if self.w_rec is not None:
            self.w_rec *= factor
        if self.attn is not None:
            self.attn.scale(factor)

    def norm(self) -> float:
        total = (
            float(np.sum(self.base.w_in * self.base.w_in, dtype=np.float64))
            + float(np.sum(self.base.w_out * self.base.w_out, dtype=np.float64))
            + float(np.sum(self.base.b_out * self.base.b_out, dtype=np.float64))
        )
        if self.w_rec is not None:
            total += float(np.sum(self.w_rec * self.w_rec, dtype=np.float64))
        if self.attn is not None:
            total += self.attn.sum_squares()
        return math.sqrt(total)

    def finite(self) -> bool:
        if not self.base.finite():
            return False
        if self.w_rec is not None and not bool(np.all(np.isfinite(self.w_rec))):
            return False
        if self.attn is not None and not self.attn.finite():
            return False
        return True


def _read_exact(handle, nbytes: int, path: Path) -> bytes:
    data = handle.read(nbytes)
    if len(data) != nbytes:
        raise ValueError(f"truncated weight file {path}: expected {nbytes} bytes, got {len(data)}")
    return data


def _read_f32_array(handle, count: int, path: Path) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.float32)
    raw = _read_exact(handle, count * 4, path)
    return np.frombuffer(raw, dtype="<f4").copy()


def load_arm_weights(path: Path) -> tuple[ArmWeights, Arm]:
    """Load SHDWGT1, SHDWGT2, or SHDWGT3 binary weight containers.

    Mirrors `binn-learn/src/shd_matched_arms.rs::ArmWeights::load`.
    `SHDWGT4` (non-default `ReadoutVariant`) is intentionally unsupported.
    """
    with path.open("rb") as handle:
        magic = _read_exact(handle, 8, path)
        if magic == WEIGHT_MAGIC:
            base = load_weights(path)
            return ArmWeights(base=base), Arm.from_label("ff+fixed")
        if magic == WEIGHT_MAGIC_V4:
            raise ValueError(
                f"SHDWGT4 non-default readout variant container in {path} is not supported"
            )
        if magic not in (WEIGHT_MAGIC_V2, WEIGHT_MAGIC_V3):
            raise ValueError(f"bad matched-weight magic {magic!r} in {path}")

        attentive = magic == WEIGHT_MAGIC_V3
        n_inputs, hidden, n_classes, arm_code = struct.unpack(
            "<IIII", _read_exact(handle, 16, path)
        )
        arm = Arm.from_code(arm_code)
        if arm.attention != attentive:
            container = "SHDWGT3" if attentive else "SHDWGT2"
            raise ValueError(
                f"{path} declares arm {arm.label} but was written in the {container} container"
            )
        tau_a, beta_a = struct.unpack("<ff", _read_exact(handle, 8, path))
        w_in = _read_f32_array(handle, hidden * n_inputs, path).reshape(hidden, n_inputs)
        w_out = _read_f32_array(handle, n_classes * hidden, path).reshape(n_classes, hidden)
        b_out = _read_f32_array(handle, n_classes, path)
        w_rec = (
            _read_f32_array(handle, hidden * hidden, path).reshape(hidden, hidden)
            if arm.recurrent
            else None
        )

        attn: AttentionParams | None = None
        if attentive:
            d_model, layers = struct.unpack("<II", _read_exact(handle, 8, path))
            if d_model < 2 or d_model % 2 != 0:
                raise ValueError(f"attention d_model must be even and >= 2, got {d_model}")
            if layers == 0:
                raise ValueError("attention layers must be >= 1")
            w_e = _read_f32_array(handle, hidden * d_model, path).reshape(hidden, d_model)
            blocks: list[AttentionBlock] = []
            for _ in range(layers):
                w_q = _read_f32_array(handle, d_model * d_model, path).reshape(d_model, d_model)
                w_k = _read_f32_array(handle, d_model * d_model, path).reshape(d_model, d_model)
                w_v = _read_f32_array(handle, d_model * d_model, path).reshape(d_model, d_model)
                w_o = _read_f32_array(handle, d_model * d_model, path).reshape(d_model, d_model)
                blocks.append(AttentionBlock(w_q=w_q, w_k=w_k, w_v=w_v, w_o=w_o))
            w_a = _read_f32_array(handle, n_classes * d_model, path).reshape(n_classes, d_model)
            attn = AttentionParams(w_e=w_e, blocks=blocks, w_a=w_a)
            attn.check_shapes(hidden, n_classes)

    weights = ArmWeights(
        base=Weights(w_in=w_in, w_out=w_out, b_out=b_out),
        w_rec=w_rec,
        tau_a=np.float32(tau_a),
        beta_a=np.float32(beta_a),
        attn=attn,
    )
    weights.enforce_zero_diagonal()
    return weights, arm


def save_arm_weights(path: Path, weights: ArmWeights, arm: Arm) -> None:
    """Write SHDWGT1 (`ff+fixed`), SHDWGT2, or SHDWGT3 binary weight containers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    base = weights.base
    if arm == Arm(False, False, False):
        with path.open("wb") as handle:
            handle.write(WEIGHT_MAGIC)
            handle.write(struct.pack("<III", base.n_inputs, base.hidden, base.n_classes))
            handle.write(np.asarray(base.w_in, dtype="<f4").tobytes())
            handle.write(np.asarray(base.w_out, dtype="<f4").tobytes())
            handle.write(np.asarray(base.b_out, dtype="<f4").tobytes())
        return
    if arm.recurrent and weights.w_rec is None:
        raise ValueError(f"arm {arm.label} requires w_rec")
    if arm.attention and weights.attn is None:
        raise ValueError(f"arm {arm.label} requires attn")
    if not arm.attention and weights.attn is not None:
        raise ValueError(f"arm {arm.label} must not carry attn")
    magic = WEIGHT_MAGIC_V3 if arm.attention else WEIGHT_MAGIC_V2
    with path.open("wb") as handle:
        handle.write(magic)
        handle.write(struct.pack("<IIII", base.n_inputs, base.hidden, base.n_classes, arm.code))
        handle.write(struct.pack("<ff", float(weights.tau_a), float(weights.beta_a)))
        handle.write(np.asarray(base.w_in, dtype="<f4").tobytes())
        handle.write(np.asarray(base.w_out, dtype="<f4").tobytes())
        handle.write(np.asarray(base.b_out, dtype="<f4").tobytes())
        if arm.recurrent:
            w_rec = weights.w_rec.copy()
            np.fill_diagonal(w_rec, np.float32(0.0))
            handle.write(np.asarray(w_rec, dtype="<f4").tobytes())
        if arm.attention and weights.attn is not None:
            weights.attn.check_shapes(base.hidden, base.n_classes)
            handle.write(struct.pack("<II", weights.attn.d_model, weights.attn.layers))
            for arr in weights.attn.arrays():
                handle.write(np.asarray(arr, dtype="<f4").tobytes())


def positional_encoding(t_steps: int, d_model: int) -> np.ndarray:
    """Fixed sinusoidal positional encoding over normalised time u = t / (T - 1).

    Mirrors `binn-learn/src/shd_attention.rs::positional_code`.
    """
    if t_steps <= 0:
        raise ValueError("positional_encoding needs at least one timestep")
    if d_model < 2 or d_model % 2 != 0:
        raise ValueError(f"attention d_model must be even and >= 2, got {d_model}")
    pairs = d_model // 2
    if t_steps > 1:
        u = np.arange(t_steps, dtype=np.float32) / np.float32(t_steps - 1)
    else:
        u = np.zeros(t_steps, dtype=np.float32)
    ratio = np.float32(ATTENTION_MAX_CYCLES / ATTENTION_MIN_CYCLES)
    if pairs > 1:
        exponents = np.arange(pairs, dtype=np.float32) / np.float32(pairs - 1)
    else:
        exponents = np.zeros(pairs, dtype=np.float32)
    # Rust/LLVM folds `64.0_f32.powf(exponent)` to `exp2f(6.0_f32 * exponent)`,
    # and libm `sinf`/`cosf` are 0.5-ULP rounded (matching float64 trig cast to
    # float32). Using the same path avoids ~1-ULP phase drift amplified by 64*TAU.
    cycles = ATTENTION_MIN_CYCLES * np.exp2(
        np.log2(ratio, dtype=np.float32) * exponents, dtype=np.float32
    )
    tau_cycles = np.float32(2.0 * math.pi) * cycles
    phases = (u[:, None] * tau_cycles[None, :]).astype(np.float64)
    pos = np.zeros((t_steps, d_model), dtype=np.float32)
    pos[:, 0::2] = np.sin(phases).astype(np.float32)
    pos[:, 1::2] = np.cos(phases).astype(np.float32)
    return pos


def attention_forward(params: AttentionParams, spikes: np.ndarray) -> AttentionCache:
    """Multi-layer residual self-attention over the time axis.

    Mirrors `binn-learn/src/shd_attention.rs::attention_forward` for default
    `ReadoutVariant`.
    """
    t_steps, hidden = spikes.shape
    if hidden != params.hidden:
        raise ValueError(f"attention spikes hidden {hidden} != params hidden {params.hidden}")
    d = params.d_model
    score_scale = np.float32(1.0 / math.sqrt(float(d)))

    z_current = positional_encoding(t_steps, d) + spikes @ params.w_e
    z_list: list[np.ndarray] = [z_current]
    q_list: list[np.ndarray] = []
    k_list: list[np.ndarray] = []
    v_list: list[np.ndarray] = []
    a_list: list[np.ndarray] = []
    c_list: list[np.ndarray] = []

    for block in params.blocks:
        q = z_current @ block.w_q.T
        k = z_current @ block.w_k.T
        v = z_current @ block.w_v.T
        scores = (q @ k.T) * score_scale
        scores_max = np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores - scores_max, dtype=np.float32)
        a = exp_scores / np.sum(exp_scores, axis=1, keepdims=True, dtype=np.float32)
        c = a @ v
        z_next = z_current + c @ block.w_o.T

        q_list.append(q)
        k_list.append(k)
        v_list.append(v)
        a_list.append(a)
        c_list.append(c)
        z_list.append(z_next)
        z_current = z_next

    pooled = np.mean(z_list[-1], axis=0, dtype=np.float32)
    return AttentionCache(
        z=z_list,
        q=q_list,
        k=k_list,
        v=v_list,
        a=a_list,
        c=c_list,
        pooled=pooled,
    )


def attention_backward(
    params: AttentionParams,
    cache: AttentionCache,
    spikes: np.ndarray,
    d_logits: np.ndarray,
) -> tuple[AttentionGradient, np.ndarray]:
    """Analytical backward pass for the multi-layer residual attention read-out.

    Mirrors `binn-learn/src/shd_attention.rs::attention_gradient`.
    """
    t_steps = spikes.shape[0]
    d = params.d_model
    score_scale = np.float32(1.0 / math.sqrt(float(d)))

    grad_w_a = np.outer(d_logits, cache.pooled).astype(np.float32, copy=False)
    d_pooled = params.w_a.T @ d_logits
    d_stream = np.broadcast_to(
        (d_pooled / np.float32(t_steps))[None, :], (t_steps, d)
    ).copy()

    block_grads: list[AttentionBlock] = [AttentionBlock.zeros(d) for _ in params.blocks]
    for layer in range(params.layers - 1, -1, -1):
        block = params.blocks[layer]
        z_in = cache.z[layer]
        q = cache.q[layer]
        k = cache.k[layer]
        v = cache.v[layer]
        a = cache.a[layer]
        c = cache.c[layer]

        d_input = d_stream.copy()
        grad_w_o = d_stream.T @ c
        d_context = d_stream @ block.w_o

        d_a = d_context @ v.T
        shift = np.sum(a * d_a, axis=1, keepdims=True, dtype=np.float32)
        d_scores = a * (d_a - shift) * score_scale

        d_v = a.T @ d_context
        d_q = d_scores @ k
        d_k = d_scores.T @ q

        grad_w_q = d_q.T @ z_in
        grad_w_k = d_k.T @ z_in
        grad_w_v = d_v.T @ z_in

        d_input = d_input + d_q @ block.w_q + d_k @ block.w_k + d_v @ block.w_v
        block_grads[layer] = AttentionBlock(
            w_q=grad_w_q,
            w_k=grad_w_k,
            w_v=grad_w_v,
            w_o=grad_w_o,
        )
        d_stream = d_input

    ds_attn = d_stream @ params.w_e.T
    grad_w_e = spikes.T @ d_stream
    return AttentionGradient(w_e=grad_w_e, blocks=block_grads, w_a=grad_w_a), ds_attn


def loss_and_gradient(
    weights: ArmWeights,
    sample: FramedSample,
    arm: Arm,
    _capture: dict | None = None,
) -> tuple[Forward, ArmGradient]:
    if sample.n_inputs != weights.n_inputs:
        raise ValueError("sample/model input mismatch")
    if arm.recurrent and weights.w_rec is None:
        raise ValueError(f"arm {arm.label} requires w_rec")
    if arm.attention and weights.attn is None:
        raise ValueError(f"arm {arm.label} requires attn")
    base = weights.base
    hidden = base.hidden
    steps = sample.valid_steps
    alpha = np.exp(np.float32(-sample.dt_ms / PHYSICAL_TAU_MS), dtype=np.float32)
    rho = np.exp(np.float32(-1.0) / weights.tau_a, dtype=np.float32)
    beta_a = weights.beta_a

    frame_matrix = _frame_matrix(sample)
    drive = frame_matrix @ base.w_in.T

    membrane = np.zeros((steps, hidden), dtype=np.float32)
    spikes = np.zeros_like(membrane)
    thresholds = np.zeros_like(membrane)
    previous_spikes = np.zeros((steps, hidden), dtype=np.float32)

    previous_u = np.zeros(hidden, dtype=np.float32)
    previous_s = np.zeros(hidden, dtype=np.float32)
    adaptation = np.zeros(hidden, dtype=np.float32)

    for time_index in range(steps):
        current = alpha * previous_u * (np.float32(1.0) - previous_s) + drive[time_index]
        if arm.recurrent:
            current = current + weights.w_rec @ previous_s
        if arm.adaptive:
            adaptation = rho * adaptation + previous_s
            threshold = THRESHOLD + beta_a * adaptation
        else:
            threshold = THRESHOLD
        spike = (current >= threshold).astype(np.float32)
        membrane[time_index] = current
        spikes[time_index] = spike
        thresholds[time_index] = threshold
        previous_spikes[time_index] = previous_s
        previous_u = current
        previous_s = spike

    rates = np.mean(spikes, axis=0, dtype=np.float32)
    logits = base.b_out + base.w_out @ rates
    attn_cache: AttentionCache | None = None
    if arm.attention and weights.attn is not None:
        attn_cache = attention_forward(weights.attn, spikes)
        logits = logits + weights.attn.w_a @ attn_cache.pooled

    maximum = np.max(logits)
    probabilities = np.exp(logits - maximum, dtype=np.float32)
    probabilities /= np.sum(probabilities, dtype=np.float32)
    loss = float(-np.log(max(float(probabilities[sample.label]), 1e-30)))
    prediction = int(np.argmax(logits))
    probabilities[sample.label] -= np.float32(1.0)

    grad_w_out = probabilities[:, None] * rates[None, :]
    grad_b_out = probabilities.copy()
    direct_spike = (base.w_out.T @ probabilities) / np.float32(steps)

    grad_attn: AttentionGradient | None = None
    ds_attn: np.ndarray | None = None
    if arm.attention and weights.attn is not None and attn_cache is not None:
        grad_attn, ds_attn = attention_backward(weights.attn, attn_cache, spikes, probabilities)

    du_all = np.zeros((steps, hidden), dtype=np.float32)
    du_next = np.zeros(hidden, dtype=np.float32)
    da_next = np.zeros(hidden, dtype=np.float32)
    grad_w_rec = (
        np.zeros((hidden, hidden), dtype=np.float32) if arm.recurrent else None
    )

    for time_index in range(steps - 1, -1, -1):
        ds = direct_spike
        if arm.recurrent:
            ds = ds + weights.w_rec.T @ du_next
        if arm.attention and ds_attn is not None:
            ds = ds + ds_attn[time_index]
        if arm.adaptive:
            ds = ds + da_next
        surrogate = surrogate_derivative(membrane[time_index] - thresholds[time_index])
        gated = ds * surrogate
        du = gated + alpha * (np.float32(1.0) - spikes[time_index]) * du_next
        if arm.adaptive:
            da_next = -beta_a * gated + rho * da_next
        if arm.recurrent:
            grad_w_rec += np.outer(du, previous_spikes[time_index])
        du_all[time_index] = du
        du_next = du

    grad_w_in = du_all.T @ frame_matrix
    if grad_w_rec is not None:
        np.fill_diagonal(grad_w_rec, np.float32(0.0))
    if _capture is not None:
        _capture["thresholds"] = thresholds
        _capture["previous_spikes"] = previous_spikes
        _capture["direct_spike"] = direct_spike
        if ds_attn is not None:
            _capture["ds_attn"] = ds_attn
        if attn_cache is not None:
            _capture["attn_cache"] = attn_cache
        _capture["d_logits"] = probabilities

    return (
        Forward(membrane, spikes, rates, logits, loss, prediction),
        ArmGradient(Gradient(grad_w_in, grad_w_out, grad_b_out), grad_w_rec, grad_attn),
    )


class ArmAdam:
    """Coupled L2 Adam across base, optional recurrent, and optional attention blocks.

    Mirrors `binn-learn/src/shd_matched_arms.rs::ArmAdam`.
    """

    def __init__(self, weights: ArmWeights):
        self.base_first = [
            np.zeros_like(weights.base.w_in),
            np.zeros_like(weights.base.w_out),
            np.zeros_like(weights.base.b_out),
        ]
        self.base_second = [np.zeros_like(v) for v in self.base_first]
        self.rec_first = None if weights.w_rec is None else np.zeros_like(weights.w_rec)
        self.rec_second = None if weights.w_rec is None else np.zeros_like(weights.w_rec)
        self.attn_first = (
            None
            if weights.attn is None
            else [np.zeros_like(arr) for arr in weights.attn.arrays()]
        )
        self.attn_second = (
            None
            if weights.attn is None
            else [np.zeros_like(arr) for arr in weights.attn.arrays()]
        )
        self.step = 0

    def _update_array(
        self,
        value: np.ndarray,
        grad: np.ndarray,
        first: np.ndarray,
        second: np.ndarray,
        lr: np.float32,
        decay: np.float32,
        correction1: np.float32,
        correction2: np.float32,
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        effective = grad + decay * value
        new_first = BETA1 * first + (np.float32(1.0) - BETA1) * effective
        new_second = BETA2 * second + (np.float32(1.0) - BETA2) * effective * effective
        update = lr * (new_first / correction1) / (
            np.sqrt(new_second / correction2, dtype=np.float32) + ADAM_EPS
        )
        value -= update
        return new_first, new_second, float(np.sum(update * update, dtype=np.float64)), update.size

    def update(
        self, weights: ArmWeights, gradient: ArmGradient, lr: float, weight_decay: float
    ) -> float:
        self.step += 1
        lr32 = np.float32(lr)
        wd32 = np.float32(weight_decay)
        correction1 = np.float32(1.0 - float(BETA1) ** self.step)
        correction2 = np.float32(1.0 - float(BETA2) ** self.step)

        squared = 0.0
        count = 0
        base_values = [weights.base.w_in, weights.base.w_out, weights.base.b_out]
        base_grads = [gradient.base.w_in, gradient.base.w_out, gradient.base.b_out]
        for index, (value, grad) in enumerate(zip(base_values, base_grads, strict=True)):
            decay = np.float32(0.0) if index == 2 else wd32
            self.base_first[index], self.base_second[index], sq, sz = self._update_array(
                value,
                grad,
                self.base_first[index],
                self.base_second[index],
                lr32,
                decay,
                correction1,
                correction2,
            )
            squared += sq
            count += sz

        if (
            weights.w_rec is not None
            and gradient.w_rec is not None
            and self.rec_first is not None
            and self.rec_second is not None
        ):
            self.rec_first, self.rec_second, sq, sz = self._update_array(
                weights.w_rec,
                gradient.w_rec,
                self.rec_first,
                self.rec_second,
                lr32,
                wd32,
                correction1,
                correction2,
            )
            squared += sq
            count += sz

        if (
            weights.attn is not None
            and gradient.attn is not None
            and self.attn_first is not None
            and self.attn_second is not None
        ):
            for index, (value, grad) in enumerate(
                zip(weights.attn.arrays(), gradient.attn.arrays(), strict=True)
            ):
                self.attn_first[index], self.attn_second[index], sq, sz = self._update_array(
                    value,
                    grad,
                    self.attn_first[index],
                    self.attn_second[index],
                    lr32,
                    wd32,
                    correction1,
                    correction2,
                )
                squared += sq
                count += sz

        weights.enforce_zero_diagonal()
        return math.sqrt(squared / max(1, count))


def evaluate_arm(
    weights: ArmWeights, samples: list[FramedSample], arm: Arm
) -> dict[str, float | int]:
    correct = 0
    predictions = np.zeros(weights.n_classes, dtype=np.int64)
    unit_rates = np.zeros(weights.hidden, dtype=np.float64)
    for sample in samples:
        forward, _ = loss_and_gradient(weights, sample, arm)
        correct += int(forward.prediction == sample.label)
        predictions[forward.prediction] += 1
        unit_rates += forward.rates
    unit_rates /= max(1, len(samples))
    return {
        "accuracy": correct / max(1, len(samples)),
        "classes_predicted": int(np.count_nonzero(predictions)),
        "majority_prediction": float(np.max(predictions) / max(1, len(samples))),
        "mean_firing_rate": float(np.mean(unit_rates)),
        "silent_fraction": float(np.mean(unit_rates <= 1e-6)),
        "saturated_fraction": float(np.mean(unit_rates >= 0.95)),
    }


def train_cell_arm(
    train_events: Path,
    test_events: Path,
    contract: Contract,
    geometry: str,
    weights_path: Path,
    orders_path: Path,
    epochs: int,
    output: Path,
    max_train: int | None = None,
    max_test: int | None = None,
) -> dict[str, object]:
    started = time.monotonic()
    train = [
        frame_events(sample, contract, geometry)
        for sample in read_event_cache(train_events, max_train)
    ]
    test = [
        frame_events(sample, contract, geometry)
        for sample in read_event_cache(test_events, max_test)
    ]
    weights, arm = load_arm_weights(weights_path)
    orders = load_orders(orders_path)
    if len(orders) < epochs or orders.shape[1] != len(train):
        raise ValueError("epoch order shape mismatch")
    batch_size = 256
    total_steps = epochs * math.ceil(len(train) / batch_size)
    optimizer = ArmAdam(weights)
    loss_sum = gradient_norm_sum = update_rms_sum = 0.0
    sample_count = optimizer_steps = non_finite = 0
    global_step = 0
    for epoch in range(epochs):
        for start in range(0, len(train), batch_size):
            indices = orders[epoch, start : start + batch_size]
            gradient = ArmGradient.zeros_like(weights)
            for index in indices:
                forward, sample_gradient = loss_and_gradient(weights, train[int(index)], arm)
                if not math.isfinite(forward.loss) or not sample_gradient.finite():
                    non_finite += 1
                    raise FloatingPointError(
                        f"non-finite training value at optimizer step {global_step}"
                    )
                loss_sum += forward.loss
                sample_count += 1
                gradient.add_assign(sample_gradient)
            scale = np.float32(1 / len(indices))
            gradient.scale(scale)
            gradient_norm_sum += gradient.norm()
            update_rms_sum += optimizer.update(
                weights, gradient, one_cycle_lr(global_step, total_steps), 1e-5
            )
            optimizer_steps += 1
            global_step += 1
    evaluation = evaluate_arm(weights, test, arm)
    cell_pass = (
        evaluation["accuracy"] >= 0.80
        and evaluation["classes_predicted"] == weights.n_classes
        and evaluation["majority_prediction"] < 0.30
        and evaluation["silent_fraction"] <= 0.95
        and evaluation["saturated_fraction"] <= 0.05
        and non_finite == 0
    )
    payload: dict[str, object] = {
        "schema": "shd-cal-cell-v1",
        "backend": "python",
        "arm": arm.label,
        "contract": contract.id,
        "geometry": geometry,
        "hidden": weights.hidden,
        "epochs": epochs,
        "n_train": len(train),
        "n_test": len(test),
        **evaluation,
        "mean_loss": loss_sum / max(1, sample_count),
        "mean_gradient_norm": gradient_norm_sum / max(1, optimizer_steps),
        "mean_update_rms": update_rms_sum / max(1, optimizer_steps),
        "non_finite_events": non_finite,
        "mechanical_status": "COMPLETE",
        "scientific_status": "CELL_PASS" if cell_pass else "CELL_FAIL",
        "wall_secs": time.monotonic() - started,
    }
    if weights.attn is not None:
        payload["attn_dim"] = weights.attn.d_model
        payload["attn_layers"] = weights.attn.layers
    write_json_atomic(output, payload)
    return payload


def parity_payload_arm(weights_path: Path, sample: FramedSample) -> dict[str, object]:
    """Single-sample forward, gradient, and Adam update payload matching `shd-instrument parity`."""
    weights, arm = load_arm_weights(weights_path)
    forward, gradient = loss_and_gradient(weights, sample, arm)
    ArmAdam(weights).update(weights, gradient, 1e-3, 1e-5)
    payload: dict[str, object] = {
        "frame_hash": sample.fingerprint(),
        "valid_steps": sample.valid_steps,
        "dt_ms": float(sample.dt_ms),
        "loss": forward.loss,
        "prediction": forward.prediction,
        "membrane": forward.membrane.ravel().tolist(),
        "spikes": forward.spikes.ravel().tolist(),
        "rates": forward.rates.tolist(),
        "logits": forward.logits.tolist(),
        "grad_w_in": gradient.base.w_in.ravel().tolist(),
        "grad_w_out": gradient.base.w_out.ravel().tolist(),
        "grad_b_out": gradient.base.b_out.tolist(),
        "updated_w_in": weights.base.w_in.ravel().tolist(),
        "updated_w_out": weights.base.w_out.ravel().tolist(),
        "updated_b_out": weights.base.b_out.tolist(),
        "arm": arm.label,
    }
    if arm.recurrent and gradient.w_rec is not None and weights.w_rec is not None:
        payload["grad_w_rec"] = gradient.w_rec.ravel().tolist()
        payload["updated_w_rec"] = weights.w_rec.ravel().tolist()
    if arm.attention and weights.attn is not None:
        payload["attn_dim"] = weights.attn.d_model
        payload["attn_layers"] = weights.attn.layers
    return payload


# --------------------------------------------------------------------------
# selftest: Gate F algebra check + finite-difference gradcheck + naive backward
# --------------------------------------------------------------------------


def _numeric_gradient(weights, sample, arm, which, index, eps=1e-3, layer=0):
    """Central difference on one scalar entry.

    Meaningful for `w_out`, `b_out`, and every attention parameter (`w_e`,
    `w_q`, `w_k`, `w_v`, `w_o`, `w_a`): all of those reach the loss smoothly
    with the spike train held fixed. `w_in` / `w_rec` reach the loss only
    through a hard threshold, whose finite difference is zero almost everywhere
    — those paths are covered by `_naive_backward` instead.
    """

    def perturbed(delta):
        base = Weights(
            weights.base.w_in.copy(), weights.base.w_out.copy(), weights.base.b_out.copy()
        )
        rec = None if weights.w_rec is None else weights.w_rec.copy()
        attn = None if weights.attn is None else weights.attn.copy()
        if which in ("w_in", "w_out", "b_out", "w_rec"):
            target = {"w_in": base.w_in, "w_out": base.w_out, "b_out": base.b_out, "w_rec": rec}[
                which
            ]
        else:
            assert attn is not None
            if which == "w_e":
                target = attn.w_e
            elif which == "w_a":
                target = attn.w_a
            else:
                target = getattr(attn.blocks[layer], which)
        target[index] = np.float32(target[index] + delta)
        forward, _ = loss_and_gradient(
            ArmWeights(base, rec, weights.tau_a, weights.beta_a, attn), sample, arm
        )
        return forward.loss

    return (perturbed(eps) - perturbed(-eps)) / (2 * eps)


def _naive_attention_backward(
    params: AttentionParams,
    cache: AttentionCache,
    spikes: np.ndarray,
    d_logits: np.ndarray,
) -> tuple[AttentionGradient, np.ndarray]:
    """Deliberately slow scalar-loop attention backward in float64."""
    t_steps, hidden = spikes.shape
    d = params.d_model
    score_scale = 1.0 / math.sqrt(float(d))

    grad_w_a = np.zeros_like(params.w_a, dtype=np.float64)
    d_pooled = np.zeros(d, dtype=np.float64)
    for c_idx in range(params.n_classes):
        err = float(d_logits[c_idx])
        for j in range(d):
            grad_w_a[c_idx, j] = err * float(cache.pooled[j])
            d_pooled[j] += err * float(params.w_a[c_idx, j])

    d_stream = np.zeros((t_steps, d), dtype=np.float64)
    for t in range(t_steps):
        for j in range(d):
            d_stream[t, j] = d_pooled[j] / float(t_steps)

    block_grads: list[AttentionBlock] = []
    for layer in range(params.layers - 1, -1, -1):
        block = params.blocks[layer]
        z_in = cache.z[layer]
        q = cache.q[layer]
        k = cache.k[layer]
        v = cache.v[layer]
        a = cache.a[layer]
        c = cache.c[layer]

        d_input = d_stream.copy()
        grad_w_o = np.zeros((d, d), dtype=np.float64)
        d_context = np.zeros((t_steps, d), dtype=np.float64)
        for t in range(t_steps):
            for o in range(d):
                err = d_stream[t, o]
                for i in range(d):
                    grad_w_o[o, i] += err * float(c[t, i])
                    d_context[t, i] += err * float(block.w_o[o, i])

        d_a = np.zeros((t_steps, t_steps), dtype=np.float64)
        for t in range(t_steps):
            for s in range(t_steps):
                acc = 0.0
                for j in range(d):
                    acc += d_context[t, j] * float(v[s, j])
                d_a[t, s] = acc

        d_scores = np.zeros((t_steps, t_steps), dtype=np.float64)
        for t in range(t_steps):
            shift = 0.0
            for s in range(t_steps):
                shift += float(a[t, s]) * d_a[t, s]
            for s in range(t_steps):
                d_scores[t, s] = float(a[t, s]) * (d_a[t, s] - shift) * score_scale

        d_v = np.zeros((t_steps, d), dtype=np.float64)
        d_q = np.zeros((t_steps, d), dtype=np.float64)
        d_k = np.zeros((t_steps, d), dtype=np.float64)
        for t in range(t_steps):
            for s in range(t_steps):
                w = float(a[t, s])
                ds_val = d_scores[t, s]
                for j in range(d):
                    d_v[s, j] += w * d_context[t, j]
                    d_q[t, j] += ds_val * float(k[s, j])
                    d_k[s, j] += ds_val * float(q[t, j])

        grad_w_q = np.zeros((d, d), dtype=np.float64)
        grad_w_k = np.zeros((d, d), dtype=np.float64)
        grad_w_v = np.zeros((d, d), dtype=np.float64)
        for t in range(t_steps):
            for o in range(d):
                eq = d_q[t, o]
                ek = d_k[t, o]
                ev = d_v[t, o]
                for i in range(d):
                    zi = float(z_in[t, i])
                    grad_w_q[o, i] += eq * zi
                    grad_w_k[o, i] += ek * zi
                    grad_w_v[o, i] += ev * zi
                    d_input[t, i] += (
                        eq * float(block.w_q[o, i])
                        + ek * float(block.w_k[o, i])
                        + ev * float(block.w_v[o, i])
                    )

        block_grads.append(
            AttentionBlock(w_q=grad_w_q, w_k=grad_w_k, w_v=grad_w_v, w_o=grad_w_o)
        )
        d_stream = d_input

    block_grads.reverse()
    ds_attn = np.zeros((t_steps, hidden), dtype=np.float64)
    grad_w_e = np.zeros((hidden, d), dtype=np.float64)
    for t in range(t_steps):
        for h in range(hidden):
            acc = 0.0
            sp = float(spikes[t, h])
            for j in range(d):
                acc += d_stream[t, j] * float(params.w_e[h, j])
                if sp != 0.0:
                    grad_w_e[h, j] += sp * d_stream[t, j]
            ds_attn[t, h] = acc

    return AttentionGradient(w_e=grad_w_e, blocks=block_grads, w_a=grad_w_a), ds_attn


def _naive_backward(
    weights,
    sample,
    arm,
    forward,
    thresholds,
    previous_spikes,
    direct_spike,
    ds_attn=None,
):
    """Deliberately slow scalar-loop backward, independent of the vectorised one.

    Written to be obviously correct rather than fast. Its job is to catch the
    realistic bug class in the vectorised path: a transposed `w_rec`, a
    mis-indexed `s(t-1)` in the recurrent outer product, an adaptation trace
    that carries with the wrong sign, or a mis-indexed `ds_attn(t)`.
    """
    hidden = weights.hidden
    steps = sample.valid_steps
    alpha = float(np.exp(np.float32(-sample.dt_ms / PHYSICAL_TAU_MS), dtype=np.float32))
    rho = float(np.exp(np.float32(-1.0) / weights.tau_a, dtype=np.float32))
    beta_a = float(weights.beta_a)

    grad_w_in = np.zeros_like(weights.base.w_in, dtype=np.float64)
    grad_w_rec = np.zeros((hidden, hidden), dtype=np.float64) if arm.recurrent else None
    du_next = np.zeros(hidden, dtype=np.float64)
    da_next = np.zeros(hidden, dtype=np.float64)

    for t in range(steps - 1, -1, -1):
        du = np.zeros(hidden, dtype=np.float64)
        da = np.zeros(hidden, dtype=np.float64)
        for h in range(hidden):
            ds = float(direct_spike[h])
            if arm.recurrent:
                for j in range(hidden):
                    ds += float(du_next[j]) * float(weights.w_rec[j, h])
            if arm.attention and ds_attn is not None:
                ds += float(ds_attn[t, h])
            if arm.adaptive:
                ds += float(da_next[h])
            surrogate = float(
                surrogate_derivative(
                    np.float32(forward.membrane[t, h] - thresholds[t, h])
                )
            )
            gated = ds * surrogate
            du[h] = gated + alpha * (1.0 - float(forward.spikes[t, h])) * float(du_next[h])
            if arm.adaptive:
                da[h] = -beta_a * gated + rho * float(da_next[h])
            for channel, count in sample.frames[t]:
                grad_w_in[h, channel] += du[h] * float(count)
            if arm.recurrent:
                for j in range(hidden):
                    grad_w_rec[h, j] += du[h] * float(previous_spikes[t, j])
        du_next = du
        da_next = da

    if grad_w_rec is not None:
        np.fill_diagonal(grad_w_rec, 0.0)
    return grad_w_in, grad_w_rec


def _make_test_attention(
    rng: np.random.Generator,
    hidden: int,
    n_classes: int,
    d_model: int = 8,
    layers: int = 2,
    zero_w_a: bool = False,
) -> AttentionParams:
    w_e = (rng.standard_normal((hidden, d_model)) * 0.25).astype(np.float32)
    blocks = [
        AttentionBlock(
            w_q=(rng.standard_normal((d_model, d_model)) * 0.25).astype(np.float32),
            w_k=(rng.standard_normal((d_model, d_model)) * 0.25).astype(np.float32),
            w_v=(rng.standard_normal((d_model, d_model)) * 0.25).astype(np.float32),
            w_o=(rng.standard_normal((d_model, d_model)) * 0.20).astype(np.float32),
        )
        for _ in range(layers)
    ]
    w_a = (
        np.zeros((n_classes, d_model), dtype=np.float32)
        if zero_w_a
        else (rng.standard_normal((n_classes, d_model)) * 0.25).astype(np.float32)
    )
    return AttentionParams(w_e=w_e, blocks=blocks, w_a=w_a)


def selftest(verbose: bool = True) -> bool:
    """Gate F algebra + W_a=0 identity + finite-diff + naive-backward checks."""
    from .model import loss_and_gradient as reference_loss_and_gradient

    rng = np.random.default_rng(11)
    hidden, n_inputs, steps, n_classes = 24, 40, 30, 20
    frames = [
        [(int(c), np.float32(1.0)) for c in rng.choice(n_inputs, 6, replace=False)]
        for _ in range(steps)
    ]
    sample = FramedSample(
        label=7,
        frames=frames,
        n_inputs=n_inputs,
        dt_ms=np.float32(10.0),
        original_events=0,
        retained_events=0,
        clipped_events=0,
        first_time_s=np.float32(0.0),
        last_time_s=np.float32(1.0),
    )
    base = Weights(
        rng.standard_normal((hidden, n_inputs)).astype(np.float32) * np.float32(0.30),
        rng.standard_normal((n_classes, hidden)).astype(np.float32) * np.float32(0.30),
        np.zeros(n_classes, dtype=np.float32),
    )
    w_rec = rng.standard_normal((hidden, hidden)).astype(np.float32) * np.float32(0.05)
    np.fill_diagonal(w_rec, np.float32(0.0))
    attn = _make_test_attention(rng, hidden, n_classes, d_model=8, layers=2, zero_w_a=False)
    attn_zero_wa = attn.copy()
    attn_zero_wa.w_a.fill(np.float32(0.0))

    ok = True

    # --- Gate F: ff+fixed must be bit-identical to the shipped reference ---
    reference_forward, reference_gradient = reference_loss_and_gradient(base, sample)
    arm_forward, arm_gradient = loss_and_gradient(
        ArmWeights(base, None), sample, Arm.from_label("ff+fixed")
    )
    checks = {
        "membrane": (reference_forward.membrane, arm_forward.membrane),
        "spikes": (reference_forward.spikes, arm_forward.spikes),
        "rates": (reference_forward.rates, arm_forward.rates),
        "logits": (reference_forward.logits, arm_forward.logits),
        "grad_w_in": (reference_gradient.w_in, arm_gradient.base.w_in),
        "grad_w_out": (reference_gradient.w_out, arm_gradient.base.w_out),
        "grad_b_out": (reference_gradient.b_out, arm_gradient.base.b_out),
    }
    for name, (expected, observed) in checks.items():
        identical = np.array_equal(expected, observed)
        ok &= identical
        if verbose:
            print(f"  gate-F ff+fixed {name:11s} {'BIT-IDENTICAL' if identical else 'DIFFERS'}")
    if verbose:
        print(f"  gate-F loss identical: {reference_forward.loss == arm_forward.loss}")
    ok &= reference_forward.loss == arm_forward.loss

    # --- W_a = 0 bit-identity: <base>+attn with W_a=0 matches <base> ---
    for base_label in BASE_ARMS:
        base_arm = Arm.from_label(base_label)
        attn_arm = Arm.from_label(f"{base_label}+attn")
        rec = w_rec.copy() if base_arm.recurrent else None
        base_fwd, base_grad = loss_and_gradient(ArmWeights(base, rec), sample, base_arm)
        attn_fwd, attn_grad = loss_and_gradient(
            ArmWeights(base, rec, attn=attn_zero_wa.copy()), sample, attn_arm
        )
        wa_checks = [
            np.array_equal(base_fwd.membrane, attn_fwd.membrane),
            np.array_equal(base_fwd.spikes, attn_fwd.spikes),
            np.array_equal(base_fwd.rates, attn_fwd.rates),
            np.array_equal(base_fwd.logits, attn_fwd.logits),
            base_fwd.loss == attn_fwd.loss,
            np.array_equal(base_grad.base.w_in, attn_grad.base.w_in),
            np.array_equal(base_grad.base.w_out, attn_grad.base.w_out),
            np.array_equal(base_grad.base.b_out, attn_grad.base.b_out),
        ]
        if base_arm.recurrent:
            wa_checks.append(np.array_equal(base_grad.w_rec, attn_grad.w_rec))
        identical = all(wa_checks)
        ok &= identical
        if verbose:
            print(
                f"  W_a=0 identity {attn_arm.label:14s} "
                f"{'BIT-IDENTICAL' if identical else 'DIFFERS'}"
            )

    # --- readout & attention gradients: exact, validated by finite differences ---
    for label in ARMS:
        arm = Arm.from_label(label)
        weights = ArmWeights(
            base,
            w_rec.copy() if arm.recurrent else None,
            attn=attn.copy() if arm.attention else None,
        )
        _, gradient = loss_and_gradient(weights, sample, arm)
        worst = 0.0
        probes: list[tuple[str, tuple[int, ...], int]] = [
            ("w_out", (3, 5), 0),
            ("w_out", (11, 2), 0),
            ("b_out", (4,), 0),
        ]
        if arm.attention and gradient.attn is not None:
            for which, layer, arr in (
                ("w_a", 0, gradient.attn.w_a),
                ("w_e", 0, gradient.attn.w_e),
                ("w_o", 1, gradient.attn.blocks[1].w_o),
                ("w_q", 0, gradient.attn.blocks[0].w_q),
                ("w_k", 0, gradient.attn.blocks[0].w_k),
                ("w_v", 1, gradient.attn.blocks[1].w_v),
            ):
                best_idx = tuple(int(i) for i in np.unravel_index(int(np.argmax(np.abs(arr))), arr.shape))
                probes.append((which, best_idx, layer))
        for which, index, layer in probes:
            if which in ("w_out", "b_out"):
                analytic = {"w_out": gradient.base.w_out, "b_out": gradient.base.b_out}[which][
                    index
                ]
            else:
                assert gradient.attn is not None
                if which == "w_a":
                    analytic = gradient.attn.w_a[index]
                elif which == "w_e":
                    analytic = gradient.attn.w_e[index]
                else:
                    analytic = getattr(gradient.attn.blocks[layer], which)[index]
            probe_eps = 5e-3 if arm.attention else 1e-3
            numeric = _numeric_gradient(
                weights, sample, arm, which, index, eps=probe_eps, layer=layer
            )
            denominator = max(abs(float(analytic)), abs(float(numeric)), 1e-6)
            worst = max(worst, abs(float(analytic) - numeric) / denominator)
        passed = worst < 5e-2
        ok &= passed
        if verbose:
            print(
                f"  finite-diff readout {label:14s} worst {worst:.2e}  "
                f"{'PASS' if passed else 'FAIL'}"
            )

    # --- hidden-path & attention gradients: vectorised vs independent scalar-loop backward ---
    def deviation(expected, observed):
        expected = np.asarray(expected, dtype=np.float64)
        observed = np.asarray(observed, dtype=np.float64)
        denominator = max(
            float(np.linalg.norm(expected)), float(np.linalg.norm(observed)), 1e-12
        )
        return float(np.linalg.norm(expected - observed) / denominator)

    for label in ARMS:
        arm = Arm.from_label(label)
        weights = ArmWeights(
            base,
            w_rec.copy() if arm.recurrent else None,
            attn=attn.copy() if arm.attention else None,
        )
        capture: dict = {}
        forward, gradient = loss_and_gradient(weights, sample, arm, capture)
        naive_ds_attn = None
        worst = 0.0
        if arm.attention and weights.attn is not None and gradient.attn is not None:
            naive_attn_grad, naive_ds_attn = _naive_attention_backward(
                weights.attn, capture["attn_cache"], forward.spikes, capture["d_logits"]
            )
            worst = max(worst, deviation(naive_ds_attn, capture["ds_attn"]))
            for exp_arr, obs_arr in zip(
                naive_attn_grad.arrays(), gradient.attn.arrays(), strict=True
            ):
                worst = max(worst, deviation(exp_arr, obs_arr))
        naive_w_in, naive_w_rec = _naive_backward(
            weights,
            sample,
            arm,
            forward,
            capture["thresholds"],
            capture["previous_spikes"],
            capture["direct_spike"],
            ds_attn=naive_ds_attn,
        )
        worst = max(worst, deviation(naive_w_in, gradient.base.w_in))
        if arm.recurrent:
            worst = max(worst, deviation(naive_w_rec, gradient.w_rec))
        passed = worst < 1e-5
        ok &= passed
        if verbose:
            print(
                f"  naive-backward xcheck {label:14s} rel dev {worst:.2e}  "
                f"{'PASS' if passed else 'FAIL'}"
            )

    # --- arms must actually differ from the baseline ---
    baseline, baseline_grad = loss_and_gradient(
        ArmWeights(base, None), sample, Arm.from_label("ff+fixed")
    )
    for label in ("ff+alif", "rec+fixed", "rec+alif"):
        arm = Arm.from_label(label)
        forward, _ = loss_and_gradient(
            ArmWeights(base, w_rec.copy() if arm.recurrent else None), sample, arm
        )
        differs = not np.array_equal(baseline.spikes, forward.spikes)
        ok &= differs
        if verbose:
            print(f"  arm {label:14s} changes spiking: {differs}")

    attn_fwd, attn_grad = loss_and_gradient(
        ArmWeights(base, None, attn=attn.copy()), sample, Arm.from_label("ff+fixed+attn")
    )
    attn_differs = (
        not np.array_equal(baseline.logits, attn_fwd.logits)
        and not np.array_equal(baseline_grad.base.w_in, attn_grad.base.w_in)
    )
    ok &= attn_differs
    if verbose:
        print(f"  arm {'ff+fixed+attn':14s} changes logits/grad_w_in: {attn_differs}")

    return bool(ok)


if __name__ == "__main__":
    import sys

    print("=== arms.py selftest ===")
    sys.exit(0 if selftest() else 1)
