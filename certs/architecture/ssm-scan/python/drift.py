"""Isolated, illustrative floating-point experiment. Never imported by a verifier."""

import struct


def bits(x):
    return struct.unpack(">I", struct.pack(">f", x))[0]


def quantize(x, bf16):
    word = bits(x)
    if bf16:
        # Nearest, ties to even. Finite values only in this experiment.
        word = (word + 0x7FFF + ((word >> 16) & 1)) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", word))[0]


def demo(bf16):
    def rounded(x):
        return quantize(x, bf16)

    # Separate rounded multiply and add, never a fused operation.
    def combine(later, earlier):
        a, b = later
        c, d = earlier
        return rounded(a * c), rounded(rounded(a * d) + b)

    events = [(rounded(0.91 + (i % 4) * 0.02), rounded((i % 7 - 2) / 10.0))
              for i in range(32)]
    sequential = []
    h = 0.0
    for a, b in events:
        h = rounded(rounded(a * h) + b)
        sequential.append(h)
    layer = events
    stride = 1
    while stride < len(layer):
        layer = layer[:stride] + [
            combine(layer[i], layer[i - stride]) for i in range(stride, len(layer))
        ]
        stride *= 2
    for i, (seq, (_, tree)) in enumerate(zip(sequential, layer)):
        if seq != tree:
            shift, name = (16, "bf16") if bf16 else (0, "binary32")
            print(f"{name} first difference at t={i}  sequential={bits(seq) >> shift:#x}"
                  f"  Kogge-Stone={bits(tree) >> shift:#x}")
            return
    raise RuntimeError("no divergent prefix found")


if __name__ == "__main__":
    demo(False)
    demo(True)
