"""Exact minimum set cover for batches of instances.

Reads the single /input/<id>.in file (or $MAKEFUN_INPUT_DIR) and writes
answers to /output/<id>.out (or $MAKEFUN_OUTPUT_DIR), one integer per
instance: the size of a smallest cover, or -1 if none exists.

Method: dominated subsets are dropped; a greedy cover (two scorings,
then 2-for-1 / 3-for-2 local improvement) gives an upper bound; a
packing bound and a largest-subsets size bound give a lower bound.
If they differ, an iterative-deepening depth-first search checks
cover sizes from the lower bound upward, branching on a least-covered
uncovered element with exclusion branches (take a subset covering it,
banning the earlier alternatives), pruned by the same bounds.  With two
subsets left the search checks directly whether one more subset covers
the remainder instead of recursing.
"""
import os
import sys


def solve(U, masks):
    full = (1 << U) - 1
    ms = list({m for m in masks if m})
    union = 0
    for m in ms:
        union |= m
    if union != full:
        return -1
    # Keep only maximal subsets: a subset contained in another is never
    # needed in a smallest cover.
    ms.sort(key=lambda m: -m.bit_count())
    keep = []
    for m in ms:
        for k in keep:
            if m | k == k:
                break
        else:
            keep.append(m)
    ms = keep
    M = len(ms)
    if ms[0] == full:
        return 1
    setmask = [0] * U          # element -> bitmask of subsets containing it
    elem_sets = [[] for _ in range(U)]
    for j, m in enumerate(ms):
        mm = m
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            setmask[e] |= 1 << j
            elem_sets[e].append(j)
            mm ^= b
    deg = [len(elem_sets[e]) for e in range(U)]
    conf = [0] * U             # element -> union of subsets containing it
    for e in range(U):
        c = 0
        for j in elem_sets[e]:
            c |= ms[j]
        conf[e] = c
    order_conf = sorted(range(U), key=lambda e: conf[e].bit_count())
    conf_bits = [(1 << e, conf[e]) for e in order_conf]
    order_deg = [(1 << e, e) for e in sorted(range(U), key=lambda e: deg[e])]

    # Size bound table: bbp[p] = fewest largest subsets whose sizes
    # add up to at least p.
    sizes = sorted((m.bit_count() for m in ms), reverse=True)
    pref = [0]
    for s in sizes:
        pref.append(pref[-1] + s)
    bbp = [0] * (U + 1)
    for p in range(U + 1):
        t = 0
        while pref[t] < p:
            t += 1
        bbp[p] = t
    maxsize = sizes[0]

    def greedy(weights):
        # Incremental scores: scores[j] = weight of uncovered part of ms[j].
        scores = [0.0] * M
        for j, m in enumerate(ms):
            s = 0.0
            mm = m
            while mm:
                b = mm & -mm
                s += weights[b.bit_length() - 1]
                mm ^= b
            scores[j] = s
        rem = full
        chosen = []
        while rem:
            j = scores.index(max(scores))
            chosen.append(j)
            newly = ms[j] & rem
            rem &= ~ms[j]
            scores[j] = -1.0
            mm = newly
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                we = weights[e]
                for jj in elem_sets[e]:
                    scores[jj] -= we
                mm ^= b
        return chosen

    chosen = greedy([1.0] * U)
    alt = greedy([1.0 / deg[e] for e in range(U)])
    if len(alt) < len(chosen):
        chosen = alt
    ub = len(chosen)

    # Lower bound: size bound and a greedy packing (elements no two of
    # which share a subset each need a distinct subset).
    lb = bbp[U]
    r = full
    c = 0
    while r:
        for bit, cf in conf_bits:
            if r & bit:
                break
        c += 1
        r &= ~cf
    if c > lb:
        lb = c
    if lb >= ub:
        return ub

    # Local improvement of the greedy cover: drop redundant subsets,
    # replace two chosen subsets by one, or three by two.
    improved = True
    while improved and ub > lb:
        improved = False
        n = len(chosen)
        chosen_mask = 0
        for j in chosen:
            chosen_mask |= 1 << j
        # seg[a][b] = union of chosen[a:b]
        seg = [[0] * (n + 1) for _ in range(n + 1)]
        for a in range(n):
            acc = 0
            for b in range(a, n):
                acc |= ms[chosen[b]]
                seg[a][b + 1] = acc
        for i in range(n):
            if seg[0][i] | seg[i + 1][n] == full:
                chosen.pop(i)
                ub -= 1
                improved = True
                break
        if improved:
            continue
        done = False
        for i in range(n):
            for k in range(i + 1, n):
                need = full & ~(seg[0][i] | seg[i + 1][k] | seg[k + 1][n])
                if need.bit_count() > maxsize:
                    continue
                e = (need & -need).bit_length() - 1
                for j in elem_sets[e]:
                    if not (chosen_mask >> j) & 1 and ms[j] & need == need:
                        chosen = [chosen[t] for t in range(n)
                                  if t != i and t != k] + [j]
                        ub -= 1
                        done = True
                        break
                if done:
                    break
            if done:
                break
        if done:
            improved = True
            continue
        for i in range(n):
            for k in range(i + 1, n):
                for l in range(k + 1, n):
                    need = full & ~(seg[0][i] | seg[i + 1][k] |
                                    seg[k + 1][l] | seg[l + 1][n])
                    if need.bit_count() > 2 * maxsize:
                        continue
                    e = (need & -need).bit_length() - 1
                    found = None
                    for a in elem_sets[e]:
                        if (chosen_mask >> a) & 1:
                            continue
                        need2 = need & ~ms[a]
                        if not need2:
                            found = (a,)
                            break
                        f = (need2 & -need2).bit_length() - 1
                        for b in elem_sets[f]:
                            if (b != a and not (chosen_mask >> b) & 1
                                    and ms[b] & need2 == need2):
                                found = (a, b)
                                break
                        if found:
                            break
                    if found:
                        chosen = [chosen[t] for t in range(n)
                                  if t != i and t != k and t != l] \
                            + list(found)
                        ub -= 3 - len(found)
                        done = True
                        break
                if done:
                    break
            if done:
                break
        if done:
            improved = True
    if lb >= ub:
        return ub

    elem_cands = []
    for e in range(U):
        elem_cands.append([(1 << j, ms[j]) for j in elem_sets[e]])

    def dfs(rem, avail, left, bbp=bbp, conf_bits=conf_bits,
            order_deg=order_deg, setmask=setmask, elem_cands=elem_cands):
        if not rem:
            return True
        if left == 0 or bbp[rem.bit_count()] > left:
            return False
        # Packing bound on the uncovered elements.
        c = 0
        r = rem
        while r:
            for bit, cf in conf_bits:
                if r & bit:
                    break
            c += 1
            if c > left:
                return False
            r &= ~cf
        # Branch on an uncovered element with few available subsets
        # (look at the twelve least-covered candidates by static degree).
        be = -1
        bd = 999
        seen = 0
        for ebit, e in order_deg:
            if rem & ebit:
                seen += 1
                d = (setmask[e] & avail).bit_count()
                if d < bd:
                    bd = d
                    be = e
                if bd <= 1 or seen >= 12:
                    break
        if bd == 0:
            return False
        cand = []
        for bit, m in elem_cands[be]:
            if avail & bit:
                mr = m & rem
                cand.append((-mr.bit_count(), bit, m, mr))
        cand.sort()
        banned = 0
        seen_masks = []
        for _cov, bit, m, mr in cand:
            for f in seen_masks:
                if mr | f == f:
                    break
            else:
                seen_masks.append(mr)
                if mr == rem:
                    return True
                if left == 2:
                    # One more subset must cover the rest; it has to
                    # contain the first uncovered element and must not
                    # be banned in this branch.  Checking directly
                    # avoids a recursive call at the deepest level.
                    rem2 = rem & ~m
                    f = (rem2 & -rem2).bit_length() - 1
                    for bit2, m2 in elem_cands[f]:
                        if (avail & bit2 and not banned & bit2
                                and bit2 != bit and m2 & rem2 == rem2):
                            return True
                elif left > 2 and dfs(rem & ~m, avail & ~banned & ~bit,
                                      left - 1):
                    return True
            banned |= bit
        return False

    all_avail = (1 << M) - 1
    for k in range(lb, ub):
        if dfs(full, all_avail, k):
            return k
    return ub


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        out_path = os.path.join(out_dir, name[:-3] + ".out")
    else:
        data = sys.stdin.buffer.read()
        out_path = None
    nums = list(map(int, data.split()))
    answers = []
    if nums:
        i = 1
        for _ in range(nums[0]):
            U, M = nums[i], nums[i + 1]
            i += 2
            masks = []
            for _ in range(M):
                k = nums[i]
                i += 1
                m = 0
                for e in nums[i:i + k]:
                    m |= 1 << e
                i += k
                masks.append(m)
            answers.append(str(solve(U, masks)))
    out = "\n".join(answers) + ("\n" if answers else "")
    if out_path is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w") as fh:
            fh.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
