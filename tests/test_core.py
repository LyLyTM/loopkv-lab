import unittest
from fractions import Fraction as F

from loopkv.core import (best_at_budget, build_cache, critical_path, decode,
                         distinct_decodes_per_reader,
                         distinct_retained_caches, masks, rank_reversals,
                         rtr_ro, score_matrix, slot_corruption,
                         transplant_stats, unread_propagation)


class TestLoopKV(unittest.TestCase):
    def test_full_policy_scores_zero(self):
        for R in range(2, 6):
            S = score_matrix(R)
            self.assertEqual(S[(1,) * R, (1,) * R], F(0))

    def test_no_coupling_no_writer_effect(self):
        # beta = 0: cache is never read, every score identical.
        S = score_matrix(4, beta=F(0))
        self.assertEqual(len(set(S.values())), 1)

    def test_rank_reversals_grow_with_R(self):
        expected = {2: (0, 6), 3: (2, 28), 4: (10, 120),
                    5: (47, 496), 6: (198, 2016)}
        for R, want in expected.items():
            self.assertEqual(rank_reversals(score_matrix(R), R), want)

    def test_reversals_increase_with_beta(self):
        counts = [rank_reversals(score_matrix(4, beta=b), 4)[0]
                  for b in (F(1, 4), F(1, 2), F(1), F(3, 2))]
        self.assertEqual(counts, sorted(counts))
        self.assertEqual(counts, [5, 10, 12, 13])

    def test_transplant_beats_both_diagonals(self):
        beat, tot, best = transplant_stats(score_matrix(4), 4)
        self.assertEqual((beat, tot), (36, 240))
        self.assertEqual(best[1:], ((1, 1, 1, 1), (0, 1, 1, 1)))
        self.assertEqual(best[0], F(-227, 8192))

    def test_equal_budget_flip(self):
        # Half-KV at R=4: best reader of the full cache keeps the last
        # two passes; best self-built keeps first+last. Different masks.
        (rm, rs), (sm, ss) = best_at_budget(score_matrix(4), 4, 2)
        self.assertEqual(rm, (0, 0, 1, 1))
        self.assertEqual(sm, (1, 0, 0, 1))
        self.assertEqual(rs, F(-4203, 40960))

    def test_equal_budget_pattern(self):
        # keep=1: same mask both ways; keep>=2: flip, reader = last k,
        # self-built = first pass + last k-1 passes (R=4,5,6 census).
        for R in (4, 5, 6):
            S = score_matrix(R)
            for k in range(1, R):
                (rm, _), (sm, _) = best_at_budget(S, R, k)
                self.assertEqual(rm, (0,) * (R - k) + (1,) * k)
                if k == 1:
                    self.assertEqual(sm, rm)
                else:
                    self.assertEqual(sm, (1,) + (0,) * (R - k) + (1,) * (k - 1))

    def test_unread_pass_propagation(self):
        self.assertEqual(unread_propagation(2), (4, 16))
        self.assertEqual(unread_propagation(4), (272, 512))
        self.assertEqual(unread_propagation(6), (8256, 12288))

    def test_no_prefix_sharing_among_two_slot_policies(self):
        for R in range(2, 8):
            distinct, total = distinct_retained_caches(R)
            self.assertEqual(total, 2 ** R - R - 1)
            self.assertEqual(distinct, total)

    def test_reader_classes_by_highest_read_pass(self):
        # A reader whose highest read pass is s distinguishes exactly
        # 2^(s+1) writer classes; reading nothing distinguishes 1.
        for R in (3, 4, 5):
            d = distinct_decodes_per_reader(R)
            for reader, count in d.items():
                read = [r for r in range(R) if reader[r]]
                want = 2 ** (max(read) + 1) if read else 1
                self.assertEqual(count, want, (R, reader))

    def test_critical_path(self):
        for R in (2, 3, 4, 6):
            for n in (1, 2, 4, 8, 16, 32):
                self.assertEqual(critical_path(R, n, (0,) * R), R)
                for mask in masks(R):
                    if any(mask):
                        self.assertEqual(critical_path(R, n, mask), n + R - 1)

    def test_slot_corruption_always_changes_output(self):
        for R in (3, 4, 5):
            changed, pairs, mean_loss, worst = slot_corruption(R)
            self.assertEqual(changed, pairs)
            self.assertGreater(mean_loss, 0)
            self.assertGreater(worst[0], F(7, 100))

    def test_slot_corruption_not_always_harmful(self):
        # R=4 census: exactly half the same-budget pairs lose score,
        # half gain -- corruption is silent, not uniformly bad.
        R = 4
        full = (1,) * R
        target = decode(R, full, full)
        caches = {w: build_cache(R, w) for w in masks(R)}
        losses = []
        for w in masks(R):
            for r in masks(R):
                if w != r and sum(w) == sum(r):
                    ok = -abs(decode(R, w, r, cache=caches[w]) - target)
                    bad = -abs(decode(R, w, r, cache=caches[w],
                                      slot_order=True) - target)
                    losses.append(ok - bad)
        self.assertEqual(sum(l > 0 for l in losses), 27)
        self.assertEqual(sum(l < 0 for l in losses), 27)

    def test_rtr_ro_beats_truncation(self):
        for R0, R1 in ((4, 6), (4, 8), (4, 12), (6, 12), (3, 6)):
            res = rtr_ro(R0, R1)
            self.assertGreater(res["rtr_ro"], res["truncated"])
            self.assertLess(res["rtr_ro"], 0)
            self.assertEqual(res["slots_rtr_ro"], R0)
            self.assertEqual(res["slots_native"], R1)

    def test_writer_value_depends_only_on_mask_prefix(self):
        # Cache value at pass r is unchanged by flipping writer bits
        # above r -- the mechanism behind the reader-class count.
        R = 5
        for w in masks(R):
            cache = build_cache(R, w)
            for p in range(R):
                w2 = list(w)
                w2[p] ^= 1
                cache2 = build_cache(R, tuple(w2))
                for t in range(len(cache)):
                    for r in range(p):
                        self.assertEqual(cache[t][r], cache2[t][r])


if __name__ == "__main__":
    unittest.main()
