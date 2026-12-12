"""Execute faulty producers on fixed inputs and challenge the original checkers.

A kill requires a distinct, completed output rejected for the intended reason.
Construction errors, unexpected exceptions and duplicate results fail the suite.
"""

from collections import Counter
import heapq
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bpe
import dfa
import prefix


def challenge(family, mutants, control, check, expected_error):
    check(control)
    seen = [control]
    killed = Counter()
    for category, target, result in mutants:
        label = (family, category, target)
        if result in seen:
            raise RuntimeError("unchanged or duplicate result", label)
        seen.append(result)
        try:
            check(result)
        except ValueError as error:
            if not str(error).startswith(expected_error):
                raise RuntimeError("unexpected rejection", label) from error
            killed[category] += 1
        else:
            raise RuntimeError("surviving mutant", label)
    return killed


def faulty_priority(key):
    def pop(heap):
        selected = min(heap, key=key)
        heap.remove(selected)
        heapq.heapify(heap)
        return selected
    return pop


def bpe_trials():
    oracle = bpe.example()
    # Skip the unreachable token. Include adjacent and overlapping candidates
    # that distinguish ranks from offsets, in both directions.
    targets = [i for i in range(256, 321) if i != 258]
    data = b"|".join(oracle.decode([i]) for i in targets) + b"|abc|aaa|001|100"
    control = oracle.encode(data)
    if not set(targets).issubset(control):
        raise RuntimeError("the control did not exercise every target")

    def mutants():
        for token in targets:
            encoder = bpe.BPE(oracle.pairs)
            lookup = dict(encoder.ranks)
            del lookup[encoder.pairs[token - 256]]
            encoder.ranks = lookup
            yield "pair", token, encoder.encode(data)

        for name, key in [
            ("largest rank", lambda x: (-x[0], x[1])),
            ("rightmost tie", lambda x: (x[0], -x[1])),
            ("position only", lambda x: x[1]),
            ("reverse position", lambda x: -x[1]),
        ]:
            with patch.object(bpe, "heappop", faulty_priority(key)):
                result = oracle.encode(data)
            yield "priority", name, result

    return challenge("BPE", mutants(), control, lambda ids: oracle.verify(data, ids),
                     "noncanonical token stream")


def dfa_mutants(machine, vocab, legal, illegal, flip):
    # The last byte of each probe specifies which transition to replace.
    sink = machine.run(machine.start, b"\xff")
    for word in legal + illegal:
        q = machine.run(machine.start, word[:-1])
        byte = word[-1]
        dest = machine.table[q][byte]
        if (dest == sink) != (word in illegal):
            raise RuntimeError("transition probe changed", word)
        # Each example numbers its live states consecutively before the sink.
        replacements = [machine.start] if dest == sink else [sink, (dest + 1) % sink]
        for other in replacements:
            rows = list(machine.table)
            rows[q] = list(rows[q])
            rows[q][byte] = other
            mutant = dfa.DFA(rows, machine.start, machine.finals)
            yield "transition", (q, byte, other), mutant.certificate(vocab)
    for word in flip:
        q = machine.run(machine.start, word)
        mutant = dfa.DFA(machine.table, machine.start, machine.finals ^ {q})
        yield "final", q, mutant.certificate(vocab)


def dfa_trials():
    probes = {
        "json_number": ([b"0", b"-7", b"1.", b"1e+"],
                        [b"+", b"01", b"1.e", b"01+"], [b"", b"0", b"1e", b"01"]),
        "bounded_identifier": ([b"a", b"(a", b"((_", b"(_)"],
                               [b"1", b"()", b"((a)0", b")0"], [b"", b"x"]),
        "arithmetic": ([b"0", b"2", b"0+", b"3*"],
                       [b"+", b"01", b"3.", b"++"], [b"1-", b"0"]),
    }
    vocab = dfa.vocabulary()
    killed = Counter()
    for name, machine in dfa.grammars().items():
        mutants = dfa_mutants(machine, vocab, *probes[name])
        killed.update(challenge(
            name, mutants, machine.certificate(vocab),
            lambda cert: machine.verify(vocab, cert),
            ("incorrect distance or liveness", "incorrect transition", "incorrect mask"),
        ))
    return killed


def faulty_choice(step, tie):
    calls = 0

    def pop(heap):
        nonlocal calls
        calls += 1
        if calls != 2 * step + (1 if tie else 2):
            return heapq.heappop(heap)
        if tie:
            first = heapq.heappop(heap)
            second = heapq.heappop(heap)
            if first[0] != second[0]:
                raise RuntimeError("expected equal weights", step)
            heapq.heappush(heap, first)
            return second
        return faulty_priority(lambda item: -item[0])(heap)
    return pop


def huffman_trials():
    # The first twelve joins each combine two weight-one leaves. A heavier
    # leaf always remains available to displace the second minimum.
    data = bytes(range(24)) + bytes(range(24, 32)) * 8
    control = prefix.certificate(data)

    def mutants():
        for step in range(12):
            for tie in (True, False):
                with patch.object(prefix, "heappop", faulty_choice(step, tie)):
                    result = prefix.certificate(data)
                if tie and result["bits"] != control["bits"]:
                    raise RuntimeError("tie reversal changed cost", step)
                if not tie and result["bits"] <= control["bits"]:
                    raise RuntimeError("expected a strictly suboptimal tree", step)
                yield "tie" if tie else "cost", step, result

    return challenge("Huffman", mutants(), control, lambda cert: prefix.verify(data, cert),
                     "minimum weights must be ordered siblings")


def main():
    killed = bpe_trials() + dfa_trials() + huffman_trials()
    expected = Counter(pair=64, priority=4, transition=36, final=8, tie=12, cost=12)
    if killed != expected:
        raise RuntimeError("incomplete mutation coverage", killed)
    details = ", ".join(f"{group}={n}" for group, n in killed.items())
    print(f"Mutations killed {sum(killed.values())}/{sum(expected.values())} ({details})")


if __name__ == "__main__":
    main()
