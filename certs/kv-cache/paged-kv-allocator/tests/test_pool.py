"""Conservation, isolation, radix split/merge and rejection tests."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pool import Pool, PoolError


class PoolTests(unittest.TestCase):
    def rejected(self, pool, *operation):
        before = pool.snapshot()
        with self.assertRaises(PoolError):
            pool.step(*operation)
        self.assertEqual(pool.snapshot(), before)
        pool.check()

    def test_identical_free_pages_must_not_alias(self):
        pool = Pool(2, 4)
        pool.pages[1] = pool.pages[0]
        with self.assertRaises(PoolError):
            pool.check()

    def test_exact_capacity(self):
        pool = Pool(2, 4)
        pool.step("ALLOC", "owner", bytes(range(8)))
        self.assertEqual(pool.read("owner"), bytes(range(8)))
        self.assertFalse(pool.free)
        self.rejected(pool, "APPEND_COW", "owner", 8)

    def test_parameter_domain(self):
        class CustomSize(int):
            pass

        with self.assertRaises(PoolError):
            Pool(1, CustomSize(4))
        for dimensions in ((0, 4), (-1, 4), (True, 4), (1, 4.0), (1, 0), (1, 12)):
            with self.assertRaises(PoolError):
                Pool(*dimensions)

    def test_invalid_transitions_are_atomic(self):
        pool = Pool(2, 4)
        pool.step("ALLOC", "a", [0, 255])
        for event in [
                ("UNKNOWN",), ("FREE_SEQ",), ("EVICT_LRU_ZERO_REF", 0),
                ("ALLOC", "a", []), ("ALLOC", "", []), ("ALLOC", "b", 3),
                ("ALLOC", "b", [-1]), ("ALLOC", "b", [True]),
                ("ALLOC", "b", [256]), ("ALLOC", "b", bytes(9)),
                ("SHARE_PREFIX", "a", "b", -1), ("SHARE_PREFIX", "a", "b", 3),
                ("SHARE_PREFIX", "a", "b", False), ("FORK_BEAM", "a", "a"),
                ("FORK_BEAM", "b", "c"), ("APPEND_COW", "b", 1),
                ("APPEND_COW", "a", 256), ("APPEND_COW", "a", False),
                ("EVICT_LRU_ZERO_REF",), ("FREE_SEQ", "b")]:
            self.rejected(pool, *event)
        pool.step("FREE_SEQ", "a")
        self.rejected(pool, "FREE_SEQ", "a")
        pool.step("EVICT_LRU_ZERO_REF")
        self.rejected(pool, "EVICT_LRU_ZERO_REF")

    def test_allocation_failure_after_insertion(self):
        pool = Pool(3, 4)
        pool.step("ALLOC", "first", b"aaaa")
        # A cache hit and an insertion precede the failing allocation.
        pool.step("ALLOC", "second", b"bbbb")
        self.rejected(pool, "ALLOC", "third", b"aaaaccccdddd")
        self.assertEqual(pool.prefix(b"aaaaccccdddd"), [0])
        self.assertEqual(pool.refs, [1, 1, 0])

    def test_empty_prefix_and_boundary_append(self):
        for size in (4, 8, 16, 32):
            pool = Pool(3, size)
            pool.step("ALLOC", "x", [])
            pool.step("FORK_BEAM", "x", "y")
            for token in range(size):
                pool.step("APPEND_COW", "x", token)
            pool.step("SHARE_PREFIX", "x", "zero", 0)
            pool.step("FORK_BEAM", "x", "z")
            pool.step("APPEND_COW", "z", 255)
            self.assertEqual(pool.read("x"), bytes(range(size)))
            self.assertEqual(pool.read("z"), pool.read("x") + b"\xff")
            self.assertEqual(pool.read("y"), b"")
            self.assertEqual(pool.tables["zero"], [])
            self.assertEqual(pool.tables["z"], [0, 1])
            self.assertEqual(pool.refs, [2, 1, 0])

    def test_shared_partial_suffix_copy(self):
        for size in (4, 8, 16, 32):
            original = bytes(range(2 * size - 1))
            pool = Pool(3, size)
            pool.step("ALLOC", "owner", original)
            pool.step("SHARE_PREFIX", "owner", "other", size + 1)
            pool.step("FORK_BEAM", "other", "third")
            before = pool.snapshot()
            pool.step("APPEND_COW", "other", 255)
            self.assertEqual(pool.refs, [3, 2, 1])
            self.assertEqual(pool.tables["other"], [0, 2])
            self.assertEqual(pool.read("other"), original[:size + 1] + b"\xff")
            self.assertEqual(pool.read("owner"), original)
            self.assertEqual(pool.read("third"), original[:size + 1])
            self.assertEqual(pool.pages[1].hex(), before["pages"][1])
            # The copy includes bytes beyond the shorter view.
            expected = pool.pages[1].copy()
            expected[1] = 255
            self.assertEqual(pool.pages[2], expected)
            self.rejected(pool, "APPEND_COW", "owner", 23)
            self.rejected(pool, "EVICT_LRU_ZERO_REF")
            pool.step("FREE_SEQ", "owner")
            pool.step("APPEND_COW", "third", 254)
            self.assertEqual(pool.tables["third"], [0, 1])
            self.assertEqual(pool.pages[1][2:], expected[2:])

    def test_cached_page_immutable_under_shorter_view(self):
        pool = Pool(2, 4)
        pool.step("ALLOC", "parent", b"abcd")
        pool.step("SHARE_PREFIX", "parent", "child", 1)
        pool.step("FREE_SEQ", "parent")
        pool.step("APPEND_COW", "child", ord("x"))
        self.assertEqual(pool.pages, [b"abcd", b"axcd"])
        pool.step("ALLOC", "parent", b"abcd")
        self.assertEqual(pool.tables, {"parent": [0], "child": [1]})
        self.assertEqual(pool.read("child"), b"ax")

    def test_canonical_completion_without_writing(self):
        pool = Pool(2, 4)
        pool.step("ALLOC", "a", b"abcd")
        pool.step("ALLOC", "b", b"abc")
        pool.step("FORK_BEAM", "b", "b2")
        pool.step("SHARE_PREFIX", "a", "c", 3)
        before = pool.snapshot()["pages"]
        pool.step("APPEND_COW", "b", ord("d"))
        pool.step("APPEND_COW", "c", ord("d"))
        self.assertEqual(pool.refs, [3, 1])
        self.assertEqual(pool.last, [6, 5])
        self.assertEqual(pool.snapshot()["pages"], before)
        self.assertEqual(pool.read("b2"), b"abc")
        self.assertEqual(pool.read("c"), b"abcd")

    def test_full_chain_deduplication(self):
        pool = Pool(6, 4)
        pool.step("ALLOC", "a", b"aaaaBBBBccc")
        pool.step("ALLOC", "b", b"aaaaBBBBccc")
        pool.step("ALLOC", "c", b"aaabBBBB")
        self.assertEqual(pool.tables["a"], [0, 1, 2])
        self.assertEqual(pool.tables["b"], [0, 1, 3])
        self.assertEqual(pool.tables["c"], [4, 5])
        self.assertEqual(pool.prefix(b"aaabBBBB"), [4, 5])
        self.assertEqual(pool.prefix(b"aaaaBBBC"), [0])
        self.assertEqual(pool.prefix(b"aaa"), [])

    def test_lru_uses_release_time_and_excludes_live_pages(self):
        pool = Pool(3, 4)
        for name in ("a", "b", "c"):
            pool.step("ALLOC", name, name.encode() * 4)
        pool.step("FREE_SEQ", "b")
        pool.step("FREE_SEQ", "a")
        pool.step("ALLOC", "renew", b"bbbb")
        pool.step("FREE_SEQ", "renew")
        self.assertEqual(pool.step("EVICT_LRU_ZERO_REF"), 0)
        self.assertEqual(pool.step("EVICT_LRU_ZERO_REF"), 1)
        self.rejected(pool, "EVICT_LRU_ZERO_REF")
        self.assertEqual(pool.read("c"), b"cccc")
        self.assertEqual(pool.pages[:2], [bytes(4), bytes(4)])

    def test_radix_remove_and_restore_ancestor(self):
        pool = Pool(4, 4)
        pool.step("ALLOC", "a", b"aaaabbbbcccc")
        pool.step("FREE_SEQ", "a")
        self.assertEqual(pool.step("EVICT_LRU_ZERO_REF"), 0)
        self.assertEqual(pool.prefix(b"aaaabbbbcccc"), [])
        pool.step("ALLOC", "b", b"aaax")
        pool.step("ALLOC", "c", b"aaaabbbbcccc")
        self.assertEqual(pool.tables["c"], [3, 1, 2])
        self.assertEqual(pool.prefix(b"aaaabbbbcccc"), [3, 1, 2])
        self.assertEqual(pool.prefix(b"aaaxbbbbcccc"), [0])
        pool.step("FREE_SEQ", "b")
        pool.step("FREE_SEQ", "c")
        for _ in range(4):
            pool.step("EVICT_LRU_ZERO_REF")
        self.assertEqual(pool.free, set(range(4)))
        self.assertEqual(pool.snapshot()["cache"], [])

    def test_snapshot_has_no_mutable_aliases(self):
        pool = Pool(2, 4)
        payload = bytearray(b"abcd")
        pool.step("ALLOC", "a", payload)
        before, other = pool.snapshot(), pool.snapshot()
        payload[0] = 65
        other["tables"]["a"].clear()
        other["refs"][0] = 5
        other["tokens"].clear()
        other["cache"][0][1] = 1
        other["pages"].clear()
        self.assertEqual(pool.snapshot(), before)

    def test_damaged_state_cannot_advance(self):
        pool = Pool(3, 4)
        pool.step("ALLOC", "a", b"aaaabbbb")
        pool.refs[0] = True
        with self.assertRaises(PoolError):
            pool.step("FORK_BEAM", "a", "b")
        self.assertEqual(pool.clock, 1)
        pool.refs[0] = 1
        pool.pages[2] = pool.pages[1]
        with self.assertRaises(PoolError):
            pool.check()


if __name__ == "__main__":
    unittest.main()
