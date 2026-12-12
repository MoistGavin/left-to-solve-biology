"""Minimum dimension of an AND network without a fixed point or local negative cycle.

Gavin Lewis (@MoistGavin), assisted by Codex. December 12, 2026.
See README.md for the proof, attribution and replay instructions.
Uses the conflict graph of @woud420 and reductions by @TheBeems.
This version enumerates sink profiles and finishes by saturation.
"""

import os
import json
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from itertools import (
    combinations,
    product,
    permutations,
    combinations_with_replacement as multi,
)
import numpy as np

bit = lambda j: 1 << j


def bits(s):
    while s:
        z = s & -s
        yield z.bit_length() - 1
        s -= z


def perms(m):
    a = np.array(list(permutations(range(m))), dtype=np.int16)
    B = np.arange(1 << m, dtype=np.uint16)
    return a, (((B[:, None] >> np.arange(m)) & 1) @ (1 << a.T)).T.astype(np.uint16)


def graphs(m):
    """List sink graphs up to relabeling and record each automorphism group."""
    I, P = perms(m)
    g = np.array(list(product([0, 1], repeat=(m * (m - 1) // 2))), dtype=np.uint16)
    G = np.zeros((len(g), m), dtype=np.uint16)
    for i, (a, b) in enumerate(combinations(range(m), 2)):
        G[:, a] += g[:, i] << b
        G[:, b] += g[:, i] << a
    B = np.uint64(1 << m) ** np.arange(m, dtype=np.uint64)
    rows = G @ B
    for h, r in zip(G, rows):
        if any(x == 0 for x in h):
            continue
        C = P[np.arange(len(P))[:, None], h[np.argsort(I, axis=1)]] @ B
        if min(C) == r:
            yield list(map(int, h)), P[C == r]


def prepare(G):
    m = len(G)
    D = []
    for a in range(1 << m):
        M = (1 << m) - 1
        for i in bits(a):
            M &= G[i]
        D.append(M)
    return [x for x in range(1, 1 << m) if D[x]], D


def prof(G, P, k):
    """List eligible multisets of nonsink profiles for the chosen sink graph."""
    A, D = prepare(G)
    m = len(G)
    Q = np.array(list(multi(A, k)), dtype=np.uint8)
    if len(Q) == 0:
        return Q
    # Extensible graph degrees
    B = np.uint64(1 << m) ** np.arange(k, dtype=np.uint64)
    N = np.array(D)[Q]
    h = np.bitwise_count(Q).astype(int)
    for i in range(k):
        h[:, i] += np.count_nonzero(
            (Q & N[:, i, None] != 0) & (N & Q[:, i, None] != 0), axis=1
        )
    Q = Q[(h >= 3).all(axis=1)]
    h = np.bitwise_count(np.array(G, dtype=np.uint16)) + (
        (Q[:, :, None] >> np.arange(m, dtype=np.uint8)) & 1
    ).sum(axis=1)
    Q = Q[(h >= 3).all(axis=1)]
    R = Q @ B
    for p in P[1:]:
        ok = np.sort(p[Q], axis=1) @ B >= R
        Q, R = Q[ok], R[ok]
    return Q


u16 = np.uint16


def forc(q, d):
    # q,d shape (batch,k), scalar d is candidate sinks above
    z = np.bitwise_count(q)
    n, k = q.shape
    bias = np.zeros(n, np.uint32)
    deg = np.zeros_like(q)
    for b, (i, j) in enumerate(combinations(range(k), 2)):
        a = (q[:, i] & d[:, j] != 0) & (q[:, j] & d[:, i] != 0)
        deg[:, i] += a
        deg[:, j] += a
        bias |= a.astype(np.uint32) << b
    for b, (i, j) in enumerate(combinations(range(k), 2)):
        a = ((bias >> b) & 1 != 0) & (
            (z[:, i] + deg[:, i] == 3) | (z[:, j] + deg[:, j] == 3)
        )
        if a.any():
            d[a, i] &= q[a, j]
            d[a, j] &= q[a, i]
    ok = (d != 0).all(axis=1)
    return q[ok], d[ok]


def prep(G, Q):
    d = np.array(prepare(G)[1], dtype=np.uint16)[Q]
    q, d = forc(Q, d)
    n, k = q.shape
    count = np.zeros(n, np.uint32)
    pos = np.zeros((k * (k - 1) // 2, n), np.uint32)
    for b, (i, j) in enumerate(combinations(range(k), 2)):
        idx = np.flatnonzero((q[:, i] & d[:, j] != 0) & (q[:, j] & d[:, i] != 0))
        pos[count[idx], idx] = bit(b)
        count[idx] += 1
    return q, pos, count


def extend(G, Q, cap=230000):
    n, k = Q.shape
    q, pos, count = prep(G, Q)
    for nb in np.unique(count):
        groups = np.flatnonzero(count == nb)
        w = 1 << int(nb)
        batch = max(1, cap // w)
        for i in range(0, len(groups), batch):
            g = groups[i : i + batch]
            p = pos[: int(nb), g]
            z = np.zeros((1, len(g)), np.uint32)
            for a in p:
                z = np.vstack([z, z + a])
            yield np.tile(q[g], (w, 1)).T.copy(), z.ravel()


def unpack_adj(z, k):
    h = np.zeros((k, len(z)), np.uint8)
    for b, (i, j) in enumerate(combinations(range(k), 2)):
        t = ((z >> b) & 1).astype(np.uint8)
        h[i] += t << j
        h[j] += t << i
    return h


def lut(k):
    if k >= 8:
        return None
    x = np.arange(1 << (k * (k - 1) // 2), dtype=np.uint32)
    h = np.zeros((k, len(x)), np.uint8)
    for b, (i, j) in enumerate(combinations(range(k), 2)):
        t = ((x >> b) & 1).astype(np.uint8)
        h[i] += t << j
        h[j] += t << i
    return h


def cuts(G, Q, HL, m, k, cnt, cap=230000):
    anc = np.array(prepare(G)[1], dtype=np.uint8)
    for q, z in extend(G, Q, cap):
        cnt[0] += len(z)
        H = unpack_adj(z, k) if HL is None else HL
        if HL is None:
            z = np.arange(len(z))
        ok = np.ones(len(z), bool)
        for j in range(k):
            h = H[j, z]
            ok &= np.bitwise_count(h) + np.bitwise_count(q[j]) >= 3
        if not ok.any():
            continue
        z = z[ok]
        q = np.ascontiguousarray(q[:, ok])
        h = np.ascontiguousarray(H[:, z])
        cnt[1] += len(z)
        d = anc[q]
        mask = (1 << m) - 1
        for j in range(k):
            d &= np.where((h >> j) & 1, q[j], np.uint8(mask))
        ok = (d != 0).all(axis=0)
        cnt[2] += ok.sum()
        # when profile twins choose smaller neighborhood code under same prelabeling.
        # transposition changes ranked row masks, so compare prefix (excluding self and partner)
        for j in range(k - 1):
            u, v = h[j], h[j + 1]
            mask = np.uint8(((1 << k) - 1) ^ (3 << j))
            ok &= (q[j] != q[j + 1]) | ((u & mask) <= (v & mask))
        cnt[3] += ok.sum()
        if not ok.any():
            continue
        q, h, d = (np.ascontiguousarray(a[:, ok]) for a in (q, h, d))
        N = np.empty((k + m, q.shape[1]), dtype=np.uint16)
        N[:k] = (q.astype(u16) << k) | h
        N[k:] = np.array(G, dtype=u16)[:, None] << k
        for i in range(k):
            N[k:] |= ((q[i, None, :] >> np.arange(m, dtype=u16)[:, None]) & 1) << i
        # strict inclusion, degree three sinks
        dd = np.bitwise_count(N[k:])
        ok = ~((dd == 3) & ((N[k:] & ((1 << k) - 1)) != 0)).any(axis=0)
        dd2 = np.bitwise_count(N[:k])
        for s in range(m):
            d &= np.where(dd2 >= dd[s], np.uint8(255 ^ (1 << s)), np.uint8(255))
        ok &= (d != 0).all(axis=0)
        cnt[4] += ok.sum()
        if not ok.any():
            continue
        N, d, dd2 = (np.ascontiguousarray(a[:, ok]) for a in (N, d, dd2))
        # impose common sinks above all nonsinks in each degree-three neighborhood.
        ok = np.ones(d.shape[1], bool)
        for j in range(k):
            sub = N[j] & ((1 << k) - 1)
            active = (dd2[j] == 3) & (sub != 0)
            if not active.any():
                continue
            active &= sub & (sub - 1) != 0
            if not active.any():
                continue
            mask = (N[j] >> k).astype(np.uint8)
            # with two nonsink neighbors, only one neighboring sink left
            d &= np.where(
                active[None, :]
                & ((sub[None, :] >> np.arange(k, dtype=u16)[:, None]) & 1 != 0),
                mask,
                np.uint8(255),
            )
        ok &= (d != 0).all(axis=0)
        cnt[5] += ok.sum()
        if not ok.any():
            continue
        N, d = (np.ascontiguousarray(a[:, ok]) for a in (N, d))
        # private neighbor for each sink given forced assignees.
        ok = np.ones(d.shape[1], bool)
        for s in range(m):
            forced = d == (1 << s)
            u = np.bitwise_or.reduce(N[:k] * forced, axis=0)
            ok &= (N[k + s] & ~u) != 0
        cnt[6] += ok.sum()
        if ok.any():
            yield N[:, ok], d[:, ok]


def pack(a):
    return int.from_bytes(np.packbits(a, bitorder="little"), "little")


def unpack(s, n):
    return np.unpackbits(
        np.frombuffer(s.to_bytes((n + 7) // 8, "little"), np.uint8), bitorder="little"
    )[:n].view(bool)


def OR(x):
    a = 0
    for b in x:
        a |= b
    return a


def batches(n, m, group=55000):
    k = n - m
    HL = lut(k)
    cnt = np.zeros(8, dtype=np.int64)
    for G, P in graphs(m):
        q = prof(G, P, k)
        if not len(q):
            continue
        Ns = []
        ds = []
        r = 0
        for N, d in cuts(G, q, HL, m, k, cnt):
            Ns.append(N)
            ds.append(d)
            r += d.shape[1]
            if r >= group:
                yield np.concatenate(Ns, axis=1), np.concatenate(ds, axis=1)
                Ns = []
                ds = []
                r = 0
        if Ns:
            yield np.concatenate(Ns, axis=1), np.concatenate(ds, axis=1)


def twotabs(row):
    t = [(0, 0)]
    for i in row:
        t += [(u | i, v | (u & i)) for u, v in t]
    return t


def firsthalf(neg, pos, permit, k, sink, U):
    """For every nonsink subset count possible inputs up to two and check links.

    A possible positive input counts twice on nonsinks to allow a unary row.
    """
    t = [(0, 0, U)]
    for i in range(k):
        a, b, f = neg[i], pos[i], permit[i]
        if b:
            if sink:
                keep = [(u | b, v | (u & b), w & f) for u, v, w in t]
            else:
                keep = [(u | b, v | b, w & f) for u, v, w in t]
        else:
            keep = [(u, v, w & f) for u, v, w in t]
        t = [(u | a, v | (u & a), w) for u, v, w in t] + keep
    return t


def advance(N, d, D0, itr=2):
    """Propagate constraints on r columns, then branch on two or three choices.

    A[i][j] stores columns containing the conflict i,j. D stores required
    arrows, poss stores allowed ones, P[i][p] allows p below i, E[i][p]
    permits a raw inhibition into i, and B records possible sink assignments.
    The same bit of every integer always denotes the same column.
    """
    n, r = N.shape
    k = len(d)
    m = n - k
    U = (1 << r) - 1
    A = [[pack(N[i] >> j & 1) for j in range(n)] for i in range(n)]

    def blank():
        return [[0] * n for _ in range(n)]

    P = [
        [pack((N[u] & N[i] == N[u]) & ((N[u] != N[i]) | (u < i < k))) for u in range(k)]
        + [0] * m
        for i in range(n)
    ]
    poss = [row.copy() for row in A]
    B = [[pack(d[u] >> s & 1) for s in range(m)] for u in range(k)]
    E = [a.copy() for a in A]
    live = U
    for z in range(m):
        s = k + z
        F = np.bitwise_or.reduce(N[:k] * (d == bit(z)), axis=0)
        for i in range(n):
            f = pack((F >> i) & 1)
            poss[s][i] &= U ^ f
            E[i][s] &= U ^ f
            if i >= k:
                E[s][i] &= U ^ f
    for i in range(n):
        off = pack((np.bitwise_count(N[i]) == 3) & ((N[i] & ((1 << k) - 1)) != 0))
        for j in range(n):
            poss[i][j] &= U ^ off
    # independent sets
    sets = [(0, U, [0] * n)]
    for i in range(n - 1, -1, -1):
        put = []
        for S, J, a in sets:
            h = J & (U ^ a[i])
            if h:
                put.append((S | bit(i), h, [a[j] | A[j][i] for j in range(n)]))
        sets += put
    rows = []
    for S, J, a in sets[1:]:
        h = J
        sel = tuple(bits(S))
        avo = tuple(bits((1 << n) - 1 - S))
        for i in avo:
            h &= a[i]
        if h:
            rows.append((S, h, h, sel, avo, a))
    sets = None
    D = (
        [[pack(D0[i] >> j & 1) for j in range(n)] for i in range(n)]
        if D0 is not None
        else blank()
    )

    def splitout(matrix, mask):
        if mask.sum() < r // 9:
            u = (r + 7) // 8
            j = np.flatnonzero(mask)
            idx = j >> 3
            sh = (j & 7).astype(np.uint8)
            # For each selected row read the relevant byte in each bit plane.
            a = np.zeros((n, len(idx)), np.uint16)
            for i in range(n):
                for l in range(n):
                    x = matrix[i][l]
                    if x:
                        a[i] |= (
                            (
                                np.frombuffer(x.to_bytes(u, "little"), np.uint8)[idx]
                                >> sh
                            )
                            & 1
                        ).astype(np.uint16) << l
            return a
        a = np.zeros((n, r), np.uint16)
        for i in range(n):
            for j in range(n):
                x = matrix[i][j]
                if x:
                    a[i] |= unpack(x, r).astype(np.uint16) << j
        return a[:, mask]

    for i in range(n):
        for j in range(n):
            ban = D[j][i]
            for t in range(n):
                if D[j][t] and D[t][i]:
                    ban |= D[j][t] & D[t][i]
            poss[i][j] &= U ^ ban
            live &= U ^ (D[i][j] & (U ^ poss[i][j]))
    cnt = []
    for loop in range(itr):
        absent = blank()
        can = blank()
        used = [0] * n
        # candidate ancestors must miss D output and have no D edge to a D predecessor
        for i in range(n):
            for p in range(k):
                if not P[i][p]:
                    continue
                b = 0
                for j in range(n):
                    b |= (A[p][j] & D[i][j]) | (D[p][j] & D[j][i])
                P[i][p] &= U ^ b
            nr = OR(P[i])
            one = two = three = 0
            for j in range(n):
                f = E[i][j] & (U ^ D[i][j])
                E[i][j] = f
                three |= two & f
                two |= one & f
                one |= f
            live &= nr | two
            for j in range(n):
                if loop == 0 and D0 is None:
                    poss[i][j] &= three | nr
                else:
                    poss[i][j] &= three | nr | (U ^ E[i][j])
        # Force D for primitive pairs of which at least one endpoint is a sink.
        for i in range(k, n):
            for j in range(i):
                if not A[i][j]:
                    continue
                tj = ti = 0
                for p in range(k):
                    tj |= P[j][p] & A[i][p]
                    ti |= P[i][p] & A[j][p]
                u = A[i][j] & ~(ti | tj)
                D[i][j] |= u & (U ^ poss[j][i])
                D[j][i] |= u & (U ^ poss[i][j])
        # Explicitly enforce opportunities for incoming D
        for j in range(n):
            v = a2 = 0
            for i in range(n):
                x = poss[i][j]
                a2 |= v & x
                v |= x
            live &= v
            if v != a2:
                for i in range(n):
                    D[i][j] |= poss[i][j] & (v ^ a2)
        R = [twotabs(row[k:]) for row in E]
        chosen = 0
        three_cases = []
        last = loop + 1 == itr
        left = blank()
        right = blank()
        permit = [[U ^ A[i][j] ^ poss[i][j] for j in range(n)] for i in range(n)]
        L = [firsthalf(E[i], P[i], permit[i], k, i >= k, U) for i in range(n)]
        forced_edge = [[(U ^ A[i][j]) | D[i][j] for j in range(n)] for i in range(n)]
        for S, J, M, sel, avo, adj in rows:
            J &= live
            if not J:
                continue
            z = (1 << m) - 1 - (S >> k)
            SS = S & ((1 << k) - 1)
            ls = tuple(j for j in sel if j >= k)
            f = many = forced = double = 0
            candidates = []
            three = 0
            for i in avo:
                a, b, p = L[i][SS]
                w = J & p
                if ls:
                    for j in ls:
                        w &= permit[i][j]
                if not w:
                    continue
                c, g = R[i][z]
                w &= b | g | (a & c)
                if not w:
                    continue
                e = w
                already = forced_edge[i]
                for j in sel:
                    e &= already[j]
                double |= forced & e
                forced |= e
                candidates.append((i, w, e))
                three |= many & w
                many |= f & w
                f |= w
            live ^= J ^ f
            if last:
                if three:
                    three_cases.append((three & (U ^ forced), sel, candidates))
                b = many & live & (U ^ (three | forced | chosen))
                if b:
                    fresh = b
                    chosen |= b
                    for i, w, e in candidates:
                        u = w & b
                        if u:
                            for j in sel:
                                left[i][j] |= u & A[i][j]
                            b ^= u
                    b = fresh
                    for i, w, e in reversed(candidates):
                        u = w & b
                        if u:
                            for j in sel:
                                right[i][j] |= u & A[i][j]
                            b ^= u
            nf = U ^ forced
            nd = U ^ double
            nm = U ^ many
            for i, w, e in candidates:
                only = w & nm
                if only:
                    for j in sel:
                        D[i][j] |= only & A[i][j]
                        forced_edge[i][j] |= only
                if i < k:
                    continue
                uniq = (w & nf) | (e & nd)
                if not uniq:
                    continue
                used[i] |= uniq
                for j in sel:
                    can[i][j] |= uniq
                for j in avo:
                    absent[i][j] |= uniq
        for s in range(k, n):
            live &= used[s]
            for j in range(n):
                D[s][j] |= (can[s][j] & (U ^ absent[s][j])) & A[s][j]
        for u in range(k):
            any2 = used0 = 0
            for z in range(m):
                s = k + z
                ok = B[u][z] & can[s][u]
                b = 0
                for j in range(n):
                    b |= (A[u][j] & D[s][j]) | (D[u][j] & D[j][s])
                ok &= U ^ b
                B[u][z] = ok
                any2 |= used0 & ok
                used0 |= ok
            live &= used0
            for z in range(m):
                s = k + z
                forced = B[u][z] & (U ^ any2)
                if not forced:
                    continue
                for j in range(n):
                    poss[s][j] &= U ^ (forced & A[u][j])
                    poss[j][s] &= U ^ (forced & D[u][j])
                    E[j][s] &= U ^ (forced & A[u][j])
                    if j >= k:
                        E[s][j] &= U ^ (forced & A[u][j])
        for i in range(n):
            for j in range(n):
                ban = D[j][i]
                for t in range(n):
                    ban |= D[j][t] & D[t][i]
                poss[i][j] &= U ^ ban
                live &= U ^ (D[i][j] & (U ^ poss[i][j]))
        for i in range(n):
            for t in range(n):
                if not D[i][t]:
                    continue
                for j in range(n):
                    val = D[i][t] & D[t][j] & A[i][j]
                    if not val:
                        continue
                    for p in range(k):
                        if not P[i][p] and not P[j][p]:
                            continue
                        hh = (P[i][p] & A[p][j]) | (P[j][p] & A[p][i] & (U ^ A[p][t]))
                        if hh:
                            val &= U ^ hh
                    D[i][j] |= val
                    live &= U ^ (val & (U ^ poss[i][j]))
        cnt.append(live.bit_count())
    solved = live & (U ^ chosen)
    # Select a primitive edge with at least one sink if no uncovered 2-option MIS.
    for i in range(k, n):
        for j in range(i):
            b = solved & poss[i][j] & poss[j][i]
            if not b:
                continue
            for p in range(k):
                b &= U ^ ((P[j][p] & A[i][p]) | (P[i][p] & A[j][p]))
            if b:
                solved ^= b
                left[i][j] |= b
                right[j][i] |= b
    mirrored = 0
    extra = blank()
    for valid, sel, cands in three_cases:
        v = solved & valid
        if not v:
            continue
        one = two = th = bad = 0
        for i, w, e in cands:
            x = w & v
            if not x:
                continue
            bad |= th & x
            th |= two & x
            two |= one & x
            one |= x
        b = th ^ bad
        if not b:
            continue
        solved ^= b
        mirrored |= b
        l = b
        m = q = 0
        for i, w, e in cands:
            x = w & b
            if not x:
                continue
            r0 = x & l
            r1 = x & m
            r2 = x & q
            for j in sel:
                left[i][j] |= r0 & A[i][j]
                right[i][j] |= r1 & A[i][j]
                extra[i][j] |= r2 & A[i][j]
            l ^= r0
            m ^= r0 | r1
            q ^= r1 | r2
    chosen = live ^ solved

    def result(m, bit):
        if not bit:
            return None
        new = [[D[i][j] | m[i][j] for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(n):
                if m[i][j]:
                    bit &= U ^ (m[i][j] & ((U ^ poss[i][j]) | new[j][i]))
        for p in range(k):
            a = 0
            for z in range(n - k):
                s = k + z
                b = B[p][z]
                if not b:
                    continue
                h = 0
                for j in range(n):
                    h |= A[p][j] & new[s][j] | new[p][j] & new[j][s]
                a |= b & (U ^ h)
            bit &= a
        if not bit:
            return None
        mask = unpack(bit, r)
        return (N[:, mask], d[:, mask], splitout(new, mask))

    a = result(blank(), solved)
    b = result(left, chosen)
    e = result(right, chosen)
    q = result(extra, mirrored)
    if q is not None:
        e = tuple(np.hstack(g) for g in zip(e, q)) if e is not None else q
    if b is None:
        b, e = e, b
    if e is None and b is not None:
        e = tuple(x[:, :0] for x in b)
    return cnt, a, b, e


def lowbits(q):
    while q:
        z = q & -q
        yield z.bit_length() - 1
        q -= z


IX = [tuple(lowbits(x)) for x in range(4096)]
F = [1 << i for i in range(12)]


def mis(G, V):
    def visit(s, p, e):
        if not p:
            if not e:
                yield s
            return
        q = IX[p | e][0]
        for v in IX[(G[q] | F[q]) & p]:
            p ^= F[v]
            yield from visit(s | F[v], p & ~G[v], e & ~G[v])
            e |= F[v]

    return list(visit(0, V, 0))


def getcycle(B, A):
    n = len(B)

    def extend(i, u, p, b, parity):
        # Walk back from a row i to its predecessor j.
        for j in IX[(A[i] | B[i]) & ~u]:
            pj = p | (A[i] & ~F[j])
            bj = b | (B[i] & ~F[j])
            if not pj & bj:
                parity2 = parity ^ bool(B[i] & F[j])
                if j == start:
                    if parity2:
                        return [(i, j)]
                else:
                    r = extend(j, u | F[j], pj, bj, parity2)
                    if r:
                        r.append((i, j))
                        return r
        return None

    for start in range(n):
        r = extend(start, F[start] - 1, 0, 0, False)
        if r:
            return r
    return None


def solve(G, k, stats, seed=None):
    """Finish a single column. True means that a candidate escaped the proof."""
    n = len(G)
    V = (1 << n) - 1
    S = V ^ ((1 << k) - 1)
    X = V ^ S
    Z = range(k, n)
    R = range(n)
    sets = mis(G, V)
    if len(sets) < n - k:
        return False
    A0 = [
        sum(
            F[p]
            for p in IX[X & ~(G[i] | F[i])]
            if not G[p] & ~G[i] and (G[p] != G[i] or i < k and p < i)
        )
        for i in R
    ]
    S0 = [F[i] for i in R if G[i].bit_count() == 3 and G[i] & X]
    forbid0 = sum(S0)
    req0 = [0] * n
    for p in range(k):
        h = [s for s in Z if A0[s] & F[p]]
        if not h:
            return False
        if len(h) == 1:
            req0[h[0]] |= G[p]
    opts = []
    for s in sets:
        h = [
            (x, G[x] & s, F[x])
            for x in IX[V ^ s]
            if not F[x] & forbid0 and not req0[x] & s and (G[x] & ~s).bit_count() >= 2
        ]
        if not h:
            return False
        opts.append((h, s))
    opts.sort(key=lambda r: len(r[0]))

    def rec(D):
        stats[0] += 1
        I = [0] * n
        for x in R:
            for y in IX[D[x]]:
                I[y] |= F[x]
        # impossible direction tests
        can = [0] * n
        A = [0] * n
        reach = [0] * n
        allp = multi = 0
        for x in R:
            d = D[x]
            if d and (d & I[x] or (G[x] ^ d).bit_count() < 2):
                return False
            h = 0
            for y in IX[d]:
                h |= D[y]
            if h & I[x]:
                return False
            reach[x] = h
            for p in IX[A0[x]]:
                if not (G[p] & d or D[p] & I[x]):
                    A[x] |= F[p]
            if x >= k:
                multi |= allp & A[x]
                allp |= A[x]
        if allp != X:
            return False
        exact = X ^ multi
        banned = [0] * n
        for s in Z:
            for p in IX[exact & A[s]]:
                banned[s] |= G[p]
                for j in IX[D[p]]:
                    banned[j] |= F[s]
        for x in R:
            if F[x] & forbid0:
                if D[x]:
                    return False
                continue
            h = 0
            for y in IX[I[x]]:
                h |= I[y]
            can[x] = G[x] & ~(I[x] | h | banned[x])
            if D[x] and (G[x] ^ D[x]).bit_count() == 2:
                can[x] = D[x]
        # Force two-step edges in primitive conflicts. Strengthen using
        # the absence of an ancestor of the third vertex missing the middle.
        for i in R:
            for h in IX[(reach[i] & G[i]) & ~D[i]]:
                if not A[i] & G[h]:
                    w = A[h] & G[i]
                    if not w or any(not w & ~G[j] for j in IX[D[i] & I[h]]):
                        if not can[i] & F[h]:
                            return False
                        a = D.copy()
                        a[i] |= F[h]
                        return rec(a)
        seen = 0
        best = n + 1
        demand = [V] * n
        added = 0
        for vs, s in opts:
            poss = forced = 0
            for x, g, f in vs:
                if g & ~can[x] or (D[x] and (G[x] & ~(D[x] | g)).bit_count() < 2):
                    continue
                poss |= f
                if not g & ~D[x]:
                    forced |= f
            if not poss:
                return False
            if forced:
                if forced & (forced - 1):
                    continue
                poss = forced
            elif not poss & (poss - 1):
                i = poss.bit_length() - 1
                if not added:
                    D = D.copy()
                D[i] |= G[i] & s
                added = 1
            elif poss.bit_count() < best:
                best = poss.bit_count()
                target = s
                choices = poss
            seen |= poss
            for i in IX[poss & S]:
                demand[i] &= s
        if S & ~seen:
            return False
        for x in Z:
            if G[x] & demand[x] & ~D[x]:
                if not added:
                    D = D.copy()
                D[x] |= G[x] & demand[x]
                added = 1
        if added:
            return rec(D)
        if best <= n:
            for x in IX[choices]:
                a = D.copy()
                a[x] |= G[x] & target
                if rec(a):
                    return True
            return False
        stats[1] += 1
        for y in R:
            if not I[y]:
                for x in IX[G[y]]:
                    if not can[x] & F[y]:
                        continue
                    a = D.copy()
                    a[x] |= F[y]
                    if rec(a):
                        return True
                return False
        # At termination the positive order contains every compatible pair
        # with N(p) subset N(x) and N(p) missing D(x). Adding more D-pairs
        # can only delete inputs.
        P = [sum(F[p] for p in IX[A0[x]] if not G[p] & D[x]) for x in R]
        B = [G[x] ^ D[x] for x in R]
        stats[2] += 1
        c = getcycle(B, P)
        if not c:
            if n != 12:
                print("survivor", G, D, P, B, flush=True)
            return True
        for x, y in c:
            f = F[y] if F[y] & B[x] else G[y]
            for j in IX[f & can[x] & ~D[x]]:
                a = D.copy()
                a[x] |= F[j]
                if rec(a):
                    return True
        return False

    return rec([0] * n if seed is None else seed)


def ruet():
    g = [0] * 12
    for i in range(4):
        for x in (i, i + 4, i + 8):
            g[x] |= F[(i - 1) % 4 + 8]
            for j in (0, 4, 8):
                g[x] |= F[(i + 2) % 4 + j]
            g[(i - 1) % 4 + 8] |= F[x]
    return g


def control():
    """Test Ruet's construction and positive controls for both searches."""

    # x_i = i, b_i = i+4, a_i = i+8. All subscripts modulo four.
    def evaluate(t):
        v = 0
        for i in range(4):
            if t & F[i]:
                v |= F[i + 4]
                if t & F[i + 4]:
                    v |= F[i + 8]
            if not t & (F[(i - 1) % 4 + 8] | F[(i - 2) % 4] | F[(i - 2) % 4 + 4]):
                v |= F[i]
        return v

    out = list(map(evaluate, range(4096)))
    for t, v in enumerate(out):
        assert v != t
        # Positive arcs stay in the same copy and negative ones switch.
        reach = [0] * 24
        for i in range(12):
            j0 = t & ~F[i]
            before, after = out[j0], out[j0 | F[i]]
            for j in IX[before ^ after]:
                negative = int(bool(before & F[j]))
                for parity in (0, 1):
                    reach[2 * i + parity] |= 1 << (2 * j + (parity ^ negative))
        for i in range(24):
            z = 1 << i
            for j in range(24):
                if reach[j] & z:
                    reach[j] |= reach[i]
        assert not any(reach[i] & (1 << (i + 1)) for i in range(0, 24, 2))
    g = ruet()
    assert solve(g, 8, [0] * 4)
    a = np.array(g, dtype=np.uint16).reshape(12, 1)
    d = np.array([1, 2, 4, 8] * 2, dtype=np.uint8).reshape(8, 1)
    _, terminal, left, right = advance(a, d, None, 3)
    parts = [p for p in (terminal, left, right) if p is not None]
    assert any(solve(g, 8, [0] * 4, seed) for p in parts for seed in p[2].T.tolist())
    print(
        "Ruet construction verified at all 4096 states. Both search checks retained it.",
        flush=True,
    )


def enumerate_cases():
    """Exhaust all orders and sink counts that the structural bounds allow."""
    print(
        "Summary fields: n, sinks, input columns, visits, scalar columns, search counters, seconds (batch, scalar, case, total)",
        flush=True,
    )
    t0 = time.perf_counter()
    for n in range(9, 12):
        for m in range(3, n - 5):
            st = time.perf_counter()
            stats = [0] * 4
            k = n - m
            count = leaf = walk = 0
            ts = tv = 0
            for j, (N, d) in enumerate(batches(n, m, 38000)):
                N, d = np.ascontiguousarray(N), np.ascontiguousarray(d)
                r = N.shape[1]
                count += r
                D = None
                for depth in range(16):
                    t = time.perf_counter()
                    walk += r
                    if (r < 580 and depth > 0) or depth == 15:
                        a = (N, d, D)
                        b = None
                    else:
                        c, a, b, e = advance(N, d, D, 3 if depth == 0 else 2)
                    tv += time.perf_counter() - t
                    t = time.perf_counter()
                    if a is not None:
                        leaf += a[0].shape[1]
                        for g, seed in zip(a[0].T.tolist(), a[2].T.tolist()):
                            if solve(g, k, stats, seed):
                                raise ArithmeticError((g, seed))
                    ts += time.perf_counter() - t
                    if b is None:
                        break
                    N, d, D = [np.ascontiguousarray(np.hstack(x)) for x in zip(b, e)]
                    r = N.shape[1]
                if j % 40 == 0 and j > 0:
                    print(
                        n,
                        m,
                        j,
                        count,
                        walk,
                        leaf,
                        stats,
                        round(tv, 2),
                        round(ts, 2),
                        round(time.perf_counter() - st, 2),
                        flush=True,
                    )
            print(
                "DONE",
                n,
                m,
                count,
                walk,
                leaf,
                stats,
                round(tv, 2),
                round(ts, 2),
                round(time.perf_counter() - st, 2),
                round(time.perf_counter() - t0, 2),
                flush=True,
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    control()
    enumerate_cases()
    print(json.dumps({"interval": ["12", "12"]}))
