"""10 exact tables for loopkv-lab. Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F

from loopkv.core import (ALPHA, BETA, Q, XS, best_at_budget, critical_path,
                         distinct_decodes_per_reader,
                         distinct_retained_caches, masks, rank_reversals,
                         rtr_ro, score_matrix, slot_corruption,
                         transplant_stats, unread_propagation)


def show(title, rows):
    print(f"\n== {title} ==")
    for row in rows:
        print("  " + "  ".join(str(c) for c in row))


def main():
    # 1. Rank reversals vs R
    rows = []
    for R in range(2, 7):
        S = score_matrix(R)
        rev, tot = rank_reversals(S, R)
        rows.append((f"R={R}", f"reversals {rev}/{tot}",
                     f"{float(F(rev, tot)):.3f}" if tot else "-"))
    show("1. Reader-on-full vs self-built rank reversals", rows)

    # 2. Coupling strength sweep (R=4)
    rows = []
    for alpha in (F(1, 4), F(1, 2), F(3, 4), F(1)):
        for beta in (F(0), F(1, 4), F(1, 2), F(1), F(3, 2)):
            S = score_matrix(4, alpha=alpha, beta=beta)
            rev, tot = rank_reversals(S, 4)
            rows.append((f"alpha={alpha}", f"beta={beta}", f"{rev}/{tot}"))
    show("2. Reversals vs coupling (R=4); beta=0 must be 0", rows)

    # 3. Transplants beating both diagonals
    rows = []
    for R in range(2, 7):
        S = score_matrix(R)
        beat, tot, best = transplant_stats(S, R)
        rows.append((f"R={R}", f"beat-both {beat}/{tot}",
                     f"best {best[1]}->{best[2]} {float(best[0]):.4f}"))
    show("3. Transplant (writer != reader) beats both self-built", rows)

    # 4. Equal-budget best reader vs best self-built (half-KV style)
    rows = []
    for R in (4, 5, 6):
        S = score_matrix(R)
        for budget in range(1, R):
            (rm, rs), (sm, ss) = best_at_budget(S, R, budget)
            rows.append((f"R={R} keep={budget}",
                         f"reader {rm} {float(rs):.4f}",
                         f"self {sm} {float(ss):.4f}",
                         "SAME" if rm == sm else "FLIP"))
    show("4. Best mask at equal budget: reading full vs self-built", rows)

    # 5. Unread-pass propagation
    rows = []
    for R in range(2, 7):
        changed, tot = unread_propagation(R)
        rows.append((f"R={R}", f"changed {changed}/{tot}",
                     f"{float(F(changed, tot)):.3f}"))
    show("5. Flipping an unread writer pass still changes decode", rows)

    # 6. Distinct retained caches among two-slot (>=2 kept) policies
    rows = []
    for R in range(2, 8):
        distinct, total = distinct_retained_caches(R)
        rows.append((f"R={R}", f"policies {total} (=2^R-R-1={2**R-R-1})",
                     f"distinct caches {distinct}"))
    show("6. Prefix sharing: distinct retained-cache contents", rows)

    # 7. Distinct decodes per reader (effective prefix classes)
    rows = []
    for R in (3, 4, 5):
        d = distinct_decodes_per_reader(R)
        vals = sorted(d.values())
        rows.append((f"R={R}", f"writers {2**R}",
                     f"distinct decodes min {vals[0]} max {vals[-1]}",
                     f"reader=none {d[(0,) * R]}",
                     f"reader=full {d[(1,) * R]}"))
    show("7. How many writer classes a reader can tell apart", rows)

    # 8. Prefill critical path
    rows = []
    for R in (2, 3, 4, 6):
        for name, mask in (("full", (1,) * R), ("none", (0,) * R),
                           ("last-only", (0,) * (R - 1) + (1,)),
                           ("first-only", (1,) + (0,) * (R - 1))):
            rows.append((f"R={R} {name}",
                         [critical_path(R, n, mask)
                          for n in (1, 2, 4, 8, 16, 32)]))
    show("8. Critical path vs prompt length n=1,2,4,8,16,32", rows)

    # 9. Slot-order silent corruption
    rows = []
    for R in (3, 4, 5):
        changed, pairs, mean_loss, worst = slot_corruption(R)
        rows.append((f"R={R}", f"changed {changed}/{pairs}",
                     f"mean loss {float(mean_loss):.4f}",
                     f"worst {float(worst[0]):.4f} {worst[1]}->{worst[2]}"))
    show("9. Same-budget prefix reused under wrong class key", rows)

    # 10. RTR-RO depth extension
    rows = []
    for R0, R1 in ((4, 6), (4, 8), (4, 12), (6, 12), (3, 6)):
        res = rtr_ro(R0, R1)
        rows.append((f"R0={R0}->R1={R1}",
                     f"rtr_ro {float(res['rtr_ro']):.4f}",
                     f"truncated {float(res['truncated']):.4f}",
                     f"slots {res['slots_rtr_ro']} vs {res['slots_native']}"))
    show("10. Read-only terminal reuse vs native/truncated", rows)


if __name__ == "__main__":
    main()
