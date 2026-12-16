"""ABI adapters. C and Python share only witness data and the buffer layout."""

import ctypes as ct
from fractions import Fraction
from pathlib import Path

ISAS = ("scalar", "avx2", "avx512f", "auto")
LIB = Path(__file__).resolve().parents[1] / "build" / "libkv.so"


class Rat(ct.Structure):
    _fields_ = [("n", ct.c_int64), ("d", ct.c_int64)]


def _flatten(items):
    for x in items:
        if isinstance(x, list):
            yield from _flatten(x)
        else:
            f = Fraction(x)
            if not (abs(f.numerator) < 1 << 63 and f.denominator < 1 << 63):
                raise ValueError("rational outside native replay range")
            yield Rat(f.numerator, f.denominator)


def _fields(obj, keys):
    return [obj[k] for k in keys.split()]


def _replay(function, dimensions, items):
    fields = list(_flatten(items))
    data = (Rat * len(fields))(*fields)
    if function(*dimensions, data, len(data)) != 1:
        raise ValueError(f"{function.__name__} rejected witness")


def _mla(lib, x, y):
    first, pos = x["heads"][0], x.get("position")
    dims = (len(x["heads"]), len(x["hidden"]), len(first["wo"]), len(first["uk"]),
            len(first["wo"][0]), len(x["cache"]), int(pos is not None))
    fields = [x["hidden"], x["cache"]]
    for head in x["heads"]:
        fields.extend(_fields(head, "wq uk uv wo alpha"))
    if pos is not None:
        fields.extend(_fields(pos, "query_rotation key_rotations queries keys"))
    fields.extend(_fields(y, "logits output absorbed_keys fused_values content_fraction total_fraction"))
    if pos is not None:
        fields.extend(_fields(y, "coupled naive gaps decoupled"))
    _replay(lib.check_mla, dims, fields)


def _spectrum(lib, x, y):
    dims = (len(x["K"]), len(x["K"][0]), len(x["sigma"]), x["rank"], len(x["queries"]))
    fields = _fields(x, "K U V sigma queries") + _fields(
        y, "gram_spectrum truncation total_energy tail_energy capture logit_squared bound_squared slack")
    _replay(lib.check_spectrum, dims, fields)


def _quant(lib, x, y):
    for group, report in zip(x["groups"], y["groups"], strict=True):
        for key in ("K", "V"):
            claim = report[key]
            fields = [group[key], *_fields(group, "rotation step zero")]
            fields.extend(_fields(claim, "mean codes reconstruction raw_codes"))
            fields.extend(_fields(claim["sse"], "raw omitted centered calibrated"))
            fields.extend(_fields(claim, "offset_energy cross mse_gain code_change fitted_step"))
            _replay(lib.check_quant, (len(group[key]), len(group["zero"]), x["bits"]), fields)

    for head, claim in zip(x["heads"], y["heads"], strict=True):
        index = head["group"]
        group, report = x["groups"][index], y["groups"][index]
        fields = [group["K"], group["V"], report["K"]["reconstruction"],
                  report["V"]["reconstruction"], head["query"], head["alpha"], claim["exact"],
                  claim["scores"]["centered"], claim["value"], claim["value_error"]]
        dims = (len(group["K"]), len(head["query"]))
        _replay(lib.check_head, dims, fields)
        fields = [*_fields(group, "K rotation step zero"), report["K"]["mean"],
                  report["K"]["fitted_step"], head["query"], claim["exact"]]
        names = "centered raw calibrated bf16 centered_bf16"
        fields.extend(_fields(claim["scores"], names))
        for row in _fields(claim["relative"], names):
            fields.append([-1 if value == "undefined" else value for value in row])
        _replay(lib.check_diagnostics, (*dims, x["bits"]), fields)


def _drift(lib, x, y):
    fields = _fields(x, "hidden wq uk cache") + _fields(y, "exact expanded absorbed determinants max_gap")
    values = list(_flatten(fields))
    if any(v.d != 1 for v in values):
        raise ValueError("expected integers")
    data = (ct.c_int64 * len(values))(*(v.n for v in values))
    if lib.check_drift(x["precision"], data, len(data)) != 1:
        raise ValueError("native rank witness failed")


class Batch:
    """Own the four buffers across repeated calls. Use previously validated inputs."""

    def __init__(self, lib, bits, query, cache, scales):
        rank = len(query)
        if (type(bits) is not int or bits not in (2, 4, 8) or not 1 <= rank <= 65536
                or any(type(x) is not int or not -128 <= x <= 127 for x in query)
                or any(type(x) is not int or not -(1 << 31) <= x < 1 << 31 for x in scales)):
            raise ValueError("invalid native inputs")
        stride = (rank*bits+7)//8
        length = len(cache)//stride
        if (type(cache) is not bytes or not 1 <= length <= 1 << 24
                or length*stride != len(cache) or len(scales) != length*((rank+63)//64)):
            raise ValueError("invalid native buffer lengths")
        q = (ct.c_int8 * rank)(*query)
        k = (ct.c_uint8 * len(cache)).from_buffer_copy(cache)
        s = (ct.c_int32 * len(scales))(*scales)
        self.out = (ct.c_int64 * length)()
        self.args = (bits, length, rank, q, rank, k, len(k), s, len(s), self.out, length)
        self.fn = lib.kv_scores

    def poison(self):
        # No valid score reaches this sentinel. Refill before changing ISA.
        for i in range(len(self.out)):
            self.out[i] = -(1 << 63)

    def run(self, isa):
        code = self.fn(isa, *self.args)
        if code != 0:
            raise ValueError(f"native score failure {code}")
        return self.out


class Native:
    def __init__(self):
        lib = self.lib = ct.CDLL(str(LIB))
        size, i, u, ptr = ct.c_size_t, ct.c_int, ct.c_uint, ct.POINTER
        lib.kv_available.argtypes = [i]
        lib.kv_scores.argtypes = [i, u, size, size, ptr(ct.c_int8), size, ptr(ct.c_uint8), size,
                                  ptr(ct.c_int32), size, ptr(ct.c_int64), size]
        lib.check_mla.argtypes = [size]*6 + [i, ptr(Rat), size]
        lib.check_spectrum.argtypes = [size]*5 + [ptr(Rat), size]
        lib.check_quant.argtypes = [size, size, u, ptr(Rat), size]
        lib.check_head.argtypes = [size, size, ptr(Rat), size]
        lib.check_diagnostics.argtypes = lib.check_quant.argtypes
        lib.check_scaled.argtypes = [size, ptr(Rat), size]
        lib.check_drift.argtypes = [i, ptr(ct.c_int64), size]
        lib.bf16_bits.argtypes = [ct.c_uint32]
        lib.bf16_bits.restype = ct.c_uint32
        self.paths = [a for a in range(len(ISAS)) if lib.kv_available(a)]
        if 0 not in self.paths or 3 not in self.paths:
            raise RuntimeError("portable implementation unavailable")

    def check_scores(self, args, expected):
        batch = Batch(self.lib, *args)
        for isa in self.paths:
            batch.poison()
            if list(batch.run(isa)) != expected:
                raise ValueError(f"incorrect {ISAS[isa]} score")

    def verify(self, record):
        """Replay a schema-checked certificate independently."""
        x, y, kind = record["inputs"], record["claims"], record["kind"]
        if kind == "packed":
            args = (x["bits"], x["query"], bytes.fromhex(x["hex"]), x["scales"])
            self.check_scores(args, y["integers"])
            _replay(self.lib.check_scaled, (len(y["integers"]),),
                    [x["denominator"], y["integers"], y["scaled"]])
        else:
            {"mla": _mla, "rope": _mla, "spectrum": _spectrum,
             "quant": _quant, "drift": _drift}[kind](self.lib, x, y)
