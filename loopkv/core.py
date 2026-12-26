"""Exact finite model of KV-cache reuse in looped language models.

Self-formalised from the abstract of arXiv:2612.41143 ("Good Readers Can
Be Poor Writers: KV Cache Reuse in Looped Language Models", Mengqi Li,
Xiao Li). Only the abstract was read; the frozen Ouro/ARLoop models, the
1133/1222 half-KV policies, the 2R-3 prefix classes and the vLLM numbers
are NOT reproduced. Everything here is a small self-defined model computed
exactly with fractions.Fraction, standard library only.

Model
-----
A looped Transformer runs R passes per token. A policy is a mask
m in {0,1}^R: pass r's KV is retained (and read later) iff m[r] = 1.
Token t has scalar embedding x_t. Its hidden state evolves as

    h <- alpha * h + beta * read + x_t / R          (once per pass)

where `read` is the mean of the retained KV values visible at that pass:
previous tokens' KV written at the same pass (if retained) plus this
token's own earlier retained passes. The KV written at pass r is the
hidden state after pass r, whether retained or not -- so a discarded
pass still reshapes later writes through the hidden state, which is the
coupling the paper describes.

Writer/reader separation: a cache is built (prefill) under a writer mask
w, then a query token is decoded reading it under a reader mask r.
Score(w, r) = -|decode(w, r) - decode(full, full)|, exact. The diagonal
w = r is "each policy builds its own cache"; the column w = full is
"reading a reference cache"; off-diagonal entries are transplants.
"""
from fractions import Fraction as F
from itertools import product

# Base instance used throughout the benchmarks.
XS = (F(1), F(-1, 2), F(3, 4), F(1, 4), F(-1, 4), F(5, 8))
Q = F(1, 2)
ALPHA = F(1, 2)
BETA = F(1, 2)


def masks(R):
    return list(product((0, 1), repeat=R))


def build_cache(R, mask, xs=XS, alpha=ALPHA, beta=BETA):
    """Return cache[t][r] = KV value written by token t at pass r.

    All passes write; `mask` only controls which values are read while
    building (and, by convention, which are retained afterwards).
    """
    cache = []
    for t, x in enumerate(xs):
        h = x
        row = []
        for r in range(R):
            reads = []
            if mask[r]:
                reads.extend(cache[s][r] for s in range(t))
            reads.extend(row[rp] for rp in range(r) if mask[rp])
            read = sum(reads) / len(reads) if reads else F(0)
            h = alpha * h + beta * read + x / R
            row.append(h)
        cache.append(row)
    return cache


def decode(R, writer, reader, xs=XS, q=Q, alpha=ALPHA, beta=BETA,
           cache=None, slot_order=False):
    """Decode one query token reading a cache built under `writer`.

    reader[r] = 1 means pass r reads the retained KV of pass r.
    With slot_order=True the reader instead consumes the writer's
    retained slots in order (the i-th retained slot of the writer is
    read as if it were the reader's i-th retained pass) -- the silent
    corruption mode when a prefix is reused under the wrong class key.
    """
    if cache is None:
        cache = build_cache(R, writer, xs, alpha, beta)
    writer_slots = [r for r in range(R) if writer[r]]
    reader_slots = [r for r in range(R) if reader[r]]
    h = q
    for r in range(R):
        reads = []
        if slot_order:
            if r in reader_slots:
                i = reader_slots.index(r)
                if i < len(writer_slots):
                    src = writer_slots[i]
                    reads = [cache[s][src] for s in range(len(xs))]
        elif reader[r]:
            reads = [cache[s][r] for s in range(len(xs))]
        read = sum(reads) / len(reads) if reads else F(0)
        h = alpha * h + beta * read + q / R
    return h


def score_matrix(R, xs=XS, q=Q, alpha=ALPHA, beta=BETA):
    """S[(w, r)] exact for all writer/reader mask pairs."""
    full = (1,) * R
    target = decode(R, full, full, xs, q, alpha, beta)
    caches = {w: build_cache(R, w, xs, alpha, beta) for w in masks(R)}
    return {(w, r): -abs(decode(R, w, r, xs, q, alpha, beta,
                                 cache=caches[w]) - target)
            for w in masks(R) for r in masks(R)}


def rank_reversals(S, R):
    """Pairs (a, b) whose order flips between reading the full cache
    and building their own. Returns (reversals, comparable_pairs)."""
    full = (1,) * R
    ms = masks(R)
    rev = tot = 0
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            d_read = S[full, a] - S[full, b]
            d_self = S[a, a] - S[b, b]
            if d_read and d_self:
                tot += 1
                rev += (d_read > 0) != (d_self > 0)
    return rev, tot


def transplant_stats(S, R):
    """Off-diagonal (w, r) beating both diagonals S[w,w] and S[r,r]."""
    ms = masks(R)
    beat = sum(1 for w in ms for r in ms
               if w != r and S[w, r] > S[w, w] and S[w, r] > S[r, r])
    best = max((S[w, r], w, r) for w in ms for r in ms if w != r)
    return beat, len(ms) * (len(ms) - 1), best


def best_at_budget(S, R, budget):
    """Best reader-on-full-cache and best self-built mask retaining
    exactly `budget` passes. Returns ((mask, score), (mask, score))."""
    full = (1,) * R
    cand = [m for m in masks(R) if sum(m) == budget]
    read_best = max(cand, key=lambda m: S[full, m])
    self_best = max(cand, key=lambda m: S[m, m])
    return (read_best, S[full, read_best]), (self_best, S[self_best, self_best])


def unread_propagation(R, xs=XS, q=Q, alpha=ALPHA, beta=BETA):
    """Writer masks differing only at pass p, read by a reader that does
    not read p: how often does the decode output still change?
    Returns (changed, total)."""
    changed = tot = 0
    caches = {w: build_cache(R, w, xs, alpha, beta) for w in masks(R)}
    for w in masks(R):
        for p in range(R):
            w2 = list(w)
            w2[p] ^= 1
            w2 = tuple(w2)
            for r in masks(R):
                if r[p] == 0:
                    tot += 1
                    if decode(R, w, r, xs, q, alpha, beta, cache=caches[w]) != \
                       decode(R, w2, r, xs, q, alpha, beta, cache=caches[w2]):
                        changed += 1
    return changed, tot


def distinct_retained_caches(R, xs=XS, alpha=ALPHA, beta=BETA, min_kept=2):
    """Among masks retaining >= min_kept passes (2^R - R - 1 of them for
    min_kept=2), how many distinct retained-cache contents exist?
    Two policies can share a prefix only if these contents agree."""
    seen = {}
    for w in masks(R):
        if sum(w) >= min_kept:
            cache = build_cache(R, w, xs, alpha, beta)
            key = tuple(tuple(cache[t][r] for r in range(R) if w[r])
                        for t in range(len(xs)))
            seen.setdefault(key, []).append(w)
    total = sum(1 for w in masks(R) if sum(w) >= min_kept)
    return len(seen), total


def distinct_decodes_per_reader(R, xs=XS, q=Q, alpha=ALPHA, beta=BETA):
    """For each reader mask, the number of distinct decode outputs over
    all writer masks -- the effective number of prefix classes that
    reader can tell apart. Returns dict reader -> count."""
    caches = {w: build_cache(R, w, xs, alpha, beta) for w in masks(R)}
    out = {}
    for r in masks(R):
        outs = {decode(R, w, r, xs, q, alpha, beta, cache=caches[w])
                for w in masks(R)}
        out[r] = len(outs)
    return out


def critical_path(R, n, mask):
    """Longest dependency chain in prefill of n tokens.

    Node (t, r) depends on (t, r-1) [hidden state] and, if pass r is
    retained, on (t-1, r) [reading the previous token's KV at pass r;
    reading all previous tokens adds no longer chain]. Unit cost/node.
    """
    L = {}
    for t in range(n):
        for r in range(R):
            deps = []
            if r > 0:
                deps.append(L[t, r - 1])
            if t > 0 and mask[r]:
                deps.append(L[t - 1, r])
            L[t, r] = 1 + (max(deps) if deps else 0)
    return max(L.values())


def slot_corruption(R, xs=XS, q=Q, alpha=ALPHA, beta=BETA):
    """Same-budget writer/reader pairs read in slot order instead of by
    pass identity. Returns (pairs_changed, pairs, mean_score_loss,
    worst) where loss = correct score - slot-order score."""
    full = (1,) * R
    target = decode(R, full, full, xs, q, alpha, beta)
    caches = {w: build_cache(R, w, xs, alpha, beta) for w in masks(R)}
    changed = pairs = 0
    total_loss = F(0)
    worst = None
    for w in masks(R):
        for r in masks(R):
            if w == r or sum(w) != sum(r):
                continue
            pairs += 1
            ok = -abs(decode(R, w, r, xs, q, alpha, beta,
                             cache=caches[w]) - target)
            bad = -abs(decode(R, w, r, xs, q, alpha, beta,
                              cache=caches[w], slot_order=True) - target)
            if bad != ok:
                changed += 1
            total_loss += ok - bad
            if worst is None or ok - bad > worst[0]:
                worst = (ok - bad, w, r)
    return changed, pairs, total_loss / pairs, worst


def rtr_ro(R0, R1, xs=XS, q=Q, alpha=ALPHA, beta=BETA):
    """Read-only terminal reuse across depths.

    Build a full cache at trained depth R0. Decode at depth R1 > R0
    three ways: native (build+read full at R1, the target), RTR-RO
    (extra passes read the terminal pass R0-1 KV of the R0 cache,
    read-only), and truncated (stop at R0 passes on the R0 cache).
    Returns dict of exact scores vs the native target and cache sizes
    in retained slots per token.
    """
    full1 = (1,) * R1
    target = decode(R1, full1, full1, xs, q, alpha, beta)
    cache0 = build_cache(R0, (1,) * R0, xs, alpha, beta)
    # RTR-RO decode: passes 0..R0-1 read their own pass, extra passes
    # read the terminal pass.
    h = q
    for r in range(R1):
        src = min(r, R0 - 1)
        reads = [cache0[s][src] for s in range(len(xs))]
        h = alpha * h + beta * (sum(reads) / len(reads)) + q / R1
    rtr = -abs(h - target)
    trunc = -abs(decode(R0, (1,) * R0, (1,) * R0, xs, q, alpha, beta,
                        cache=cache0) - target)
    return {"native": F(0), "rtr_ro": rtr, "truncated": trunc,
            "slots_native": R1, "slots_rtr_ro": R0}
