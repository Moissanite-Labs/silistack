"""262K-vocab CPU-PLE (Per-Layer Embedding) async double-buffered DMA layout & pure-Python reference."""

from __future__ import annotations

import dataclasses
import math
import struct
from typing import Sequence

from .errors import PleContractError


def align_up(n: int, align: int) -> int:
    """Align integer `n` upward to power-of-two `align`."""
    if align <= 0 or (align & (align - 1)) != 0:
        raise PleContractError("BAD_ALIGN", f"Alignment must be positive power of 2, got {align}")
    return (int(n) + (align - 1)) & ~(align - 1)


def bf16_bits_from_f32(val: float) -> int:
    """IEEE-754 float32 -> bfloat16 uint16 bits with round-to-nearest-even."""
    u = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (u & 0x7FFFFFFF) > 0x7F800000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    lsb = (u >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    return ((u + rounding_bias) >> 16) & 0xFFFF


def f32_from_bf16_bits(bits: int) -> float:
    """Convert bfloat16 uint16 bits to exact float32 value."""
    u = (int(bits) & 0xFFFF) << 16
    return struct.unpack("<f", struct.pack("<I", u))[0]


@dataclasses.dataclass(frozen=True)
class PleLayoutSpec:
    """Contract and memory/DMA geometry for CPU-pinned Per-Layer Embeddings."""

    vocab_size: int = 262144
    num_layers: int = 35
    ple_dim: int = 256
    max_batch: int = 16
    dtype_bytes: int = 2
    alignment: int = 256
    pcie_bandwidth_gb_s: float = 16.0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.num_layers <= 0 or self.ple_dim <= 0 or self.max_batch <= 0:
            raise PleContractError("BAD_PLE_DIMS", "PLE dimensions and max_batch must be positive")
        if self.dtype_bytes not in (2, 4):
            raise PleContractError("BAD_PLE_DTYPE", f"dtype_bytes must be 2 (BF16) or 4 (FP32), got {self.dtype_bytes}")
        if self.alignment <= 0 or (self.alignment & (self.alignment - 1)) != 0:
            raise PleContractError("BAD_PLE_ALIGN", f"alignment must be power of 2, got {self.alignment}")
        if not math.isfinite(self.pcie_bandwidth_gb_s) or self.pcie_bandwidth_gb_s <= 0.0:
            raise PleContractError("BAD_PCIE_BW", f"Invalid PCIe bandwidth: {self.pcie_bandwidth_gb_s}")

    @property
    def row_elems(self) -> int:
        return self.num_layers * self.ple_dim

    @property
    def bytes_per_token(self) -> int:
        return self.row_elems * self.dtype_bytes

    @property
    def table_bytes(self) -> int:
        return self.vocab_size * self.bytes_per_token

    @property
    def stage_bank_bytes(self) -> int:
        return align_up(self.max_batch * self.bytes_per_token, self.alignment)

    @property
    def total_stage_bytes(self) -> int:
        return 2 * self.stage_bank_bytes

    @property
    def bank_offsets(self) -> tuple[int, int]:
        return (0, self.stage_bank_bytes)

    @property
    def embed_scale(self) -> float:
        return math.sqrt(float(self.ple_dim))

    def transfer_bytes(self, batch_size: int) -> int:
        if batch_size <= 0 or batch_size > self.max_batch:
            raise PleContractError("BAD_BATCH", f"batch_size={batch_size} out of [1, {self.max_batch}]")
        return batch_size * self.bytes_per_token

    def dma_time_us(self, batch_size: int) -> float:
        """Estimated H2D PCIe DMA transfer time in microseconds."""
        n_bytes = float(self.transfer_bytes(batch_size))
        bw_bytes_per_s = float(self.pcie_bandwidth_gb_s) * 1.0e9
        return (n_bytes / bw_bytes_per_s) * 1.0e6

    def layer_slice_byte_offset(self, token_slot: int, layer_idx: int) -> int:
        if token_slot < 0 or token_slot >= self.max_batch:
            raise PleContractError("BAD_SLOT", f"token_slot={token_slot} out of [0, {self.max_batch})")
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise PleContractError("BAD_LAYER", f"layer_idx={layer_idx} out of [0, {self.num_layers})")
        return (token_slot * self.row_elems + layer_idx * self.ple_dim) * self.dtype_bytes

    def to_dict(self) -> dict[str, object]:
        return {
            "vocab_size": self.vocab_size,
            "num_layers": self.num_layers,
            "ple_dim": self.ple_dim,
            "max_batch": self.max_batch,
            "dtype_bytes": self.dtype_bytes,
            "alignment": self.alignment,
            "row_elems": self.row_elems,
            "bytes_per_token": self.bytes_per_token,
            "table_bytes": self.table_bytes,
            "stage_bank_bytes": self.stage_bank_bytes,
            "total_stage_bytes": self.total_stage_bytes,
            "bank_offsets": list(self.bank_offsets),
            "embed_scale": self.embed_scale,
            "dma_b1_us": self.dma_time_us(1),
            "dma_bmax_us": self.dma_time_us(self.max_batch),
        }


GEMMA4_262K_PLE_SPEC = PleLayoutSpec(
    vocab_size=262144,
    num_layers=35,
    ple_dim=256,
    max_batch=16,
    dtype_bytes=2,
    alignment=256,
    pcie_bandwidth_gb_s=16.0,
)


@dataclasses.dataclass(frozen=True)
class PleDmaEnvelope:
    """Descriptor emitted on every async host-to-device ping-pong PLE DMA submission."""

    step_idx: int
    bank_idx: int
    batch_size: int
    stage_offset_bytes: int
    transfer_bytes: int
    estimated_dma_us: float


class CpuPleHostTable:
    """Pure-Python CPU-resident BF16 PLE table supporting sparse 262K backing without multi-GiB RAM."""

    def __init__(self, spec: PleLayoutSpec = GEMMA4_262K_PLE_SPEC, *, pad_token_id: int | None = 0) -> None:
        if spec.dtype_bytes != 2:
            raise PleContractError("UNSUPPORTED_DTYPE", "CpuPleHostTable requires BF16 (dtype_bytes=2)")
        self.spec = spec
        self.pad_token_id = pad_token_id
        self._rows_bf16: dict[int, bytes] = {}
        self._zero_row = bytes(spec.bytes_per_token)

    def set_row_f32(self, token_id: int, values_f32: Sequence[float]) -> None:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise PleContractError("BAD_TOKEN_ID", f"token_id must be int, got {type(token_id).__name__}")
        if token_id < 0 or token_id >= self.spec.vocab_size:
            raise PleContractError("TOKEN_OOB", f"token_id={token_id} out of [0, {self.spec.vocab_size})")
        if len(values_f32) != self.spec.row_elems:
            raise PleContractError("BAD_ROW_LEN", f"Expected {self.spec.row_elems} floats, got {len(values_f32)}")
        buf = bytearray(self.spec.bytes_per_token)
        for i, v in enumerate(values_f32):
            bits = bf16_bits_from_f32(float(v))
            struct.pack_into("<H", buf, i * 2, bits)
        self._rows_bf16[token_id] = bytes(buf)

    def get_row_bf16_bytes(self, token_id: int) -> bytes:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise PleContractError("BAD_TOKEN_ID", f"token_id must be int, got {type(token_id).__name__}")
        if token_id < 0 or token_id >= self.spec.vocab_size:
            raise PleContractError("TOKEN_OOB", f"token_id={token_id} out of [0, {self.spec.vocab_size})")
        if self.pad_token_id is not None and token_id == self.pad_token_id:
            return self._zero_row
        return self._rows_bf16.get(token_id, self._zero_row)

    def lookup_layer_sync_f32(self, token_ids: Sequence[int], layer_idx: int) -> list[list[float]]:
        """Synchronous reference lookup for layer `layer_idx` scaled by sqrt(ple_dim)."""
        if layer_idx < 0 or layer_idx >= self.spec.num_layers:
            raise PleContractError("BAD_LAYER", f"layer_idx={layer_idx} out of [0, {self.spec.num_layers})")
        if not token_ids or len(token_ids) > self.spec.max_batch:
            raise PleContractError("BAD_BATCH", f"batch size {len(token_ids)} out of [1, {self.spec.max_batch}]")
        scale = self.spec.embed_scale
        dim = self.spec.ple_dim
        off_b = layer_idx * dim * 2
        out: list[list[float]] = []
        for tid in token_ids:
            row_b = self.get_row_bf16_bytes(tid)
            vals = [f32_from_bf16_bits(struct.unpack_from("<H", row_b, off_b + j * 2)[0]) * scale for j in range(dim)]
            out.append(vals)
        return out


class AsyncDoubleBufferedPleStreamer:
    """Ping-pong double-buffered CPU-to-device PLE staging controller."""

    def __init__(self, table: CpuPleHostTable) -> None:
        self.table = table
        self.spec = table.spec
        self._banks: list[bytearray] = [
            bytearray(self.spec.stage_bank_bytes),
            bytearray(self.spec.stage_bank_bytes),
        ]
        self._bank_step: list[int | None] = [None, None]
        self._bank_batch: list[int] = [0, 0]
        self._bank_in_flight: list[bool] = [False, False]
        self._total_bytes_dma = 0
        self._total_submissions = 0

    def submit_gather(self, step_idx: int, token_ids: Sequence[int]) -> PleDmaEnvelope:
        """Gather token batch into pinned ping-pong bank `step_idx & 1` and queue async DMA."""
        if step_idx < 0:
            raise PleContractError("BAD_STEP", f"step_idx must be >= 0, got {step_idx}")
        bsz = len(token_ids)
        if bsz <= 0 or bsz > self.spec.max_batch:
            raise PleContractError("BAD_BATCH", f"batch size {bsz} out of [1, {self.spec.max_batch}]")
        bank_idx = step_idx & 1
        if self._bank_in_flight[bank_idx]:
            raise PleContractError(
                "DMA_BANK_HAZARD",
                f"Ping-pong bank {bank_idx} still busy from step {self._bank_step[bank_idx]} before step {step_idx}",
            )
        bank_buf = self._banks[bank_idx]
        stride = self.spec.bytes_per_token
        for b, tid in enumerate(token_ids):
            row_b = self.table.get_row_bf16_bytes(tid)
            start = b * stride
            bank_buf[start : start + stride] = row_b
        self._bank_step[bank_idx] = step_idx
        self._bank_batch[bank_idx] = bsz
        self._bank_in_flight[bank_idx] = True
        xfer = self.spec.transfer_bytes(bsz)
        self._total_bytes_dma += xfer
        self._total_submissions += 1
        return PleDmaEnvelope(
            step_idx=step_idx,
            bank_idx=bank_idx,
            batch_size=bsz,
            stage_offset_bytes=self.spec.bank_offsets[bank_idx],
            transfer_bytes=xfer,
            estimated_dma_us=self.spec.dma_time_us(bsz),
        )

    def await_layer(self, step_idx: int, layer_idx: int) -> list[list[float]]:
        """Wait for bank readiness on `step_idx` and read scaled FP32 embeddings for `layer_idx`."""
        if layer_idx < 0 or layer_idx >= self.spec.num_layers:
            raise PleContractError("BAD_LAYER", f"layer_idx={layer_idx} out of [0, {self.spec.num_layers})")
        bank_idx = step_idx & 1
        if not self._bank_in_flight[bank_idx] or self._bank_step[bank_idx] != step_idx:
            raise PleContractError(
                "DMA_STEP_MISSING",
                f"Step {step_idx} (bank {bank_idx}) was not submitted or already retired",
            )
        bsz = self._bank_batch[bank_idx]
        bank_buf = self._banks[bank_idx]
        scale = self.spec.embed_scale
        dim = self.spec.ple_dim
        out: list[list[float]] = []
        for b in range(bsz):
            base = self.spec.layer_slice_byte_offset(b, layer_idx)
            vals = [f32_from_bf16_bits(struct.unpack_from("<H", bank_buf, base + j * 2)[0]) * scale for j in range(dim)]
            out.append(vals)
        return out

    def release_step(self, step_idx: int) -> None:
        """Retire completed step so ping-pong bank `step_idx & 1` can be reused."""
        bank_idx = step_idx & 1
        if not self._bank_in_flight[bank_idx] or self._bank_step[bank_idx] != step_idx:
            raise PleContractError("DMA_RELEASE_MISMATCH", f"Cannot release unowned step {step_idx} on bank {bank_idx}")
        self._bank_in_flight[bank_idx] = False
        self._bank_step[bank_idx] = None
        self._bank_batch[bank_idx] = 0

    @property
    def stats(self) -> dict[str, int]:
        return {
            "total_submissions": self._total_submissions,
            "total_bytes_dma": self._total_bytes_dma,
            "stage_bytes": self.spec.total_stage_bytes,
        }


def verify_async_double_buffer_parity(
    table: CpuPleHostTable,
    batches: Sequence[Sequence[int]],
) -> dict[str, object]:
    """Run pipelined 2-step async ping-pong gather vs synchronous reference and verify 0-ULP parity."""
    if not batches:
        raise PleContractError("EMPTY_BATCHES", "batches must be non-empty")
    streamer = AsyncDoubleBufferedPleStreamer(table)
    envelopes: list[PleDmaEnvelope] = []
    max_abs_diff = 0.0

    # Prime step 0 into bank 0
    envelopes.append(streamer.submit_gather(0, batches[0]))
    for step_idx, batch in enumerate(batches):
        # Overlap next step's DMA submission into opposite bank while current bank executes
        if step_idx + 1 < len(batches):
            envelopes.append(streamer.submit_gather(step_idx + 1, batches[step_idx + 1]))
        for l_idx in range(table.spec.num_layers):
            async_vecs = streamer.await_layer(step_idx, l_idx)
            sync_vecs = table.lookup_layer_sync_f32(batch, l_idx)
            for row_a, row_s in zip(async_vecs, sync_vecs):
                for va, vs in zip(row_a, row_s):
                    diff = abs(va - vs)
                    if diff > max_abs_diff:
                        max_abs_diff = diff
        streamer.release_step(step_idx)

    return {
        "steps": len(batches),
        "max_abs_diff": max_abs_diff,
        "total_bytes_dma": streamer.stats["total_bytes_dma"],
        "stage_bytes": streamer.stats["stage_bytes"],
        "envelopes": len(envelopes),
        "status": "PASS" if max_abs_diff == 0.0 else "FAIL",
    }
