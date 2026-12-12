"""Exact block-transposition diameter of S_18. See README for the coverage proof.
Following Darby Bailey's earlier 2026 proof (desk #2222 and #2273).
The stride-seven example also appears in mprocto8's note #1748.
This version generates its own representatives and checks every short prefix.
"""

from collections import defaultdict
from itertools import combinations
from time import process_time

import numpy as np


# For each number of swaps used, the number of bonds needed to finish
# within ten by the smaller diameters. See README for the sources.
NEED = (1, 2, 4, 6, 8, 9, 11, 13, 15, 16)
IDENTITY = bytes(range(19))


def rotations():
    t = [[[None] * 19 for i in range(19)] for j in range(19)]
    for a, b, c in combinations(range(19), 3):
        shift = bytes(
            r + (c - b if a < r <= b else a - b if b < r <= c else 0)
            for r in range(256)
        )
        t[a][b][c] = t[b][c][a] = t[c][a][b] = (shift, (a + 1, b + 1, c + 1))
    return t


TURNS = rotations()


def doubles(h, ranks, depth, trace):
    # H = current successor minus 1, on labels. An oriented triple
    # x,y,z with H(z)=y and H(y)=x fixes x,y after the swap.
    for z, y in enumerate(h):
        x = h[y]
        turn = TURNS[ranks[x]][ranks[y]][ranks[z]]
        if turn:
            a = h[x]
            table, cut = turn
            trace[depth] = cut
            if a == z or depth == 4:
                return depth + 1
            h[x], h[y], h[z] = x, y, a
            stop = doubles(h, ranks.translate(table), depth + 1, trace)
            if stop:
                return stop
            h[x], h[y], h[z] = a, x, y
    return 0


def short_path(h, ranks, trace):
    for y, x in enumerate(h):
        if x == y:
            continue
        turns = TURNS[ranks[x]][ranks[y]]
        a = h[x]
        for z in IDENTITY:
            turn = turns[ranks[z]]
            b = h[z]
            if not turn or b == z:
                continue
            step, trace[0] = turn
            h[x], h[y], h[z] = x, b, a
            stop = doubles(h, ranks.translate(step), 1, trace)
            if stop:
                return stop
            h[x], h[y], h[z] = a, x, b
    return 0


def replay(p, moves):
    for i, j, k in moves:
        assert 1 <= i < j < k <= 19
        p = p[:i] + p[j:k] + p[i:j] + p[k:]
    return p


def check(p):
    # p can be either an anchored permutation or its inverse.
    h = [0] * 19
    ranks = bytearray(19)
    for i, x in enumerate(p):
        ranks[x] = i
        h[x] = (p[(i + 1) % 19] - 1) % 19
    trace = [None] * 5
    size = short_path(h, bytes(ranks), trace)
    path = trace[:size] if size else EXTRA[p]
    assert 1 <= len(path) <= 9
    result = replay(p, path)
    assert (
        sum(b == (a + 1) % 19 for a, b in zip(result, result[1:] + b"\0"))
        >= NEED[len(path)]
    )
    return len(path)


def lower():
    p = bytes((7 * j) % 19 for j in range(19))

    def odd_cycles(w):
        g = [(w.index((x + 1) % 19) - 1) % 19 for x in w]
        odd = 0
        for j in range(19):
            k = 0
            while g[j] != -1:
                g[j], j = -1, g[j]
                k += 1
            odd += k % 2
        return odd

    assert odd_cycles(p) == 1 and odd_cycles(IDENTITY) == 19
    for cut in combinations(range(1, 20), 3):
        assert odd_cycles(replay(p, [cut])) == 1
    assert (
        replay(
            p,
            [
                (1, 2, 6),
                (2, 6, 12),
                (2, 13, 15),
                (5, 13, 16),
                (3, 7, 14),
                (5, 12, 17),
                (1, 8, 13),
                (4, 10, 18),
                (1, 7, 16),
                (7, 13, 19),
            ],
        )
        == IDENTITY
    )


def marked():
    """Yield the surviving marked representatives as position-to-label bytes."""
    n = 19
    D = range(n)
    bit = [1 << i for i in range(n + 1)]
    full = (1 << n) - 1
    shift = [20 * i for i in D]
    row = [1 << i for i in shift]
    top = [i << n for i in row]
    ones, high = sum(row), sum(top)
    noend = bit[18] - 1

    # One 19-bit target domain and a spare high bit per source.
    keep = [[0] * n for _ in D]
    cross = [[0] * n for _ in D]
    gap = [[0] * n for _ in D]
    rows = [[0] * n for _ in D]
    for x in D:
        for y in D:
            I = gap[x][y] = sum(bit[z] for z in D if 0 < (z - x) % n < (y - x) % n)
            J = rows[x][y] = sum(row[z] for z in D if I & bit[z])
            cross[x][y] = J * (full ^ I) | (ones ^ J) * I
            left = sum(row[z] for z in D if (z - x) % n + (x - y) % n > n)
            right = sum(bit[z] for z in D if (x - y) % n + (y - z) % n > n)
            keep[x][y] = ~(
                row[x] * full | ones * bit[y] | left * bit[x] | row[y] * right
            )
    ban = [
        [
            [
                rows[x][z] * gap[z][y] | rows[z][y] * gap[y][x] | rows[y][x] * gap[x][z]
                for z in D
            ]
            for y in D
        ]
        for x in D
    ]

    g, h = [n] * n, [n] * n
    p = bytearray(n)
    tail, packed = [0] * n, [0] * n

    def visit(x, t, R, U, prior, ready, used, cc, ll, seen, prev, unmet):
        # x has label t. The marked cycle has label order 0, B, A.
        a = h[x]
        ready |= bit[a]
        if x == B:
            prev = full ^ U ^ 1 ^ bit[B]
            unmet = (prev >> 1) | bit[B - 1]
        elif x == A:
            if not prev or U & unmet:
                return
            prev = full ^ U ^ prev ^ marks
        opt = (
            R >> shift[x]
            & (U | ready if a < n else U)
            & (bit[18] if t == 18 else noend)
            & ~prev
        )
        T = used ^ top[x]
        tail[x], packed[x] = U, T >> 19
        while opt:
            y = (opt & -opt).bit_length() - 1
            opt &= opt - 1
            Z = R & keep[x][y] & ~(prior << x)
            if y == a:
                # A transposition must cross no completed chord in either order.
                if ll & bit[p[a]] or cc >> (shift[x] + y) & 1:
                    continue
                c, l = cc | cross[x][y], ll | (bit[t] - bit[p[a]])
            else:
                c, l = cc, ll
                if g[y] == a < n and x != A:
                    # Extra 3-cycle. Position order x,a,y and label order y,a,x.
                    I = tail[y] ^ tail[a] ^ bit[a]
                    J = tail[a] ^ U ^ bit[x]
                    K = full ^ tail[y] ^ U ^ bit[y]
                    bad = (
                        ban[x][y][a]
                        | (packed[y] ^ packed[a] ^ row[a]) * K
                        | (packed[a] ^ packed[x] ^ row[x]) * I
                        | (ones ^ packed[y] ^ packed[x] ^ row[y]) * J
                    )
                    if bad & seen:
                        continue
                    Z &= ~bad
            if ((Z | high) - ones) & high != T:
                continue
            if t == 18:
                out.append(bytes(p))
                return
            v = y + 1
            g[x], h[y], p[v] = y, x, t + 1
            visit(
                v,
                t + 1,
                Z,
                U ^ bit[v],
                prior | row[y],
                ready,
                T,
                c,
                l,
                seen | (row[x] << y),
                prev,
                unmet,
            )
            h[y] = g[x] = n

    for i in range(1, 6):
        for j in range(i, (16 - i) // 2 + 1):
            A, B = i + 1, i + j + 2
            marks = 1 | bit[A] | bit[B]
            R = row[0] * bit[B] | row[B] * bit[A] | row[A]
            for x in D:
                if marks & bit[x]:
                    continue
                skip = ((x > A) + (x > B) + 1) % 3
                R |= row[x] * sum(
                    bit[y]
                    for y in D
                    if not marks & bit[y]
                    and (y > A) + (y > B) != skip
                    and 2 <= (x - y) % n <= 17
                )
            out = []
            visit(0, 0, R, full - 1, 0, 0, high, 0, 0, 0, 0, 0)
            yield from out


def sep(d, out):
    """All eligible prefixes q[0:11] for a minimum step d >= 3.
    Each assigned arc x to y bans arrival at y during the next d-1 steps.
    The immediate next position is y+1. The following d-2 positions are
    controlled by sliding a mask of disallowed targets by 19 bits per step.
    """
    n = 19
    bits = [1 << i for i in range(n)] + [0]
    row = [1 << (20 * i) for i in range(n)]
    allrows = sum(row)
    hi = allrows << n
    allbits = (1 << n) - 1
    index = range(n)
    start = sum(
        row[x] * sum(bits[y] for y in index if d <= (x - y) % n <= n - d) for x in index
    )
    tail = [(1 << 18) - 1] * 18 + [1 << 18]
    tail[0] &= bits[n - d]
    update = [[0] * n for _ in index]
    bans = [sum(bits[(y - 1) % n] << (19 * k) for k in range(d - 2)) for y in index]
    for x in index:
        for y in index:
            r = (x - y) % n
            lose = (allrows << y) | (row[x] * allbits)
            lose |= row[y] * sum(bits[z] for z in index if r + (y - z) % n > n)
            lose |= sum(row[z] for z in index if r + (z - x) % n > n) << x
            update[x][y] = ~lose
    pred = [n] * n
    pos = bytearray(n)

    def visit(t, x, A, free, taken, ready, valid, ban):

        prev = pred[x]
        ready |= bits[prev]
        opts = (A >> (20 * x)) & tail[t] & (free | ready if prev < n else free) & ~ban

        if not opts:
            return
        A &= ~(taken << x)
        valid ^= row[x] << 19
        forzero = ban >> 19
        while opts:
            y = (opts & -opts).bit_length() - 1
            opts &= opts - 1
            W = A & update[x][y]
            if prev < n:
                W &= ~(row[y] << prev)
            if (((W | hi) - allrows) & hi) != valid:
                continue
            pred[y] = x
            pos[t + 1] = y + 1
            if t == 9:
                out.extend(pos[:11])
            else:
                visit(
                    t + 1,
                    y + 1,
                    W,
                    free ^ bits[y + 1],
                    taken | row[y],
                    ready,
                    valid,
                    forzero | bans[y],
                )
            pred[y] = n

    visit(0, 0, start, allbits - 1, 0, 0, hi, 0)


def filter3(d, records):
    q = np.vstack(records)
    # inverse-word angle test in label order
    D = np.arange(19, dtype="i1")
    ix = np.arange(len(q))[:, None]
    p = np.empty_like(q)
    p[ix, q] = D
    b = (np.roll(p, -1, axis=1) - 1) % 19
    z = np.empty_like(q)
    z[ix, p] = b
    r = (D - z) % 19
    mask = (
        (r.min(axis=1) >= d)
        & ((r + r[ix, z]).max(axis=1) <= 19)
        & (z[ix, z[ix, z]] != D).all(axis=1)
    )
    q = q[mask]
    p = p[mask]
    for w in (0, 1):
        a = p if w else q
        g = np.empty_like(a)
        ix = np.arange(len(a))[:, None]
        g[ix, a] = (np.roll(a, -1, axis=1) - 1) % 19
        trans = g[ix, g] == D
        remove = np.zeros(len(a), bool)
        for x in range(16):
            u = np.flatnonzero(trans[:, x] & (g[:, x] > x))
            inside = (D > x) & (D < g[u, x, None])
            remove[u] |= (
                inside & trans[u] & ~inside[np.arange(len(u))[:, None], g[u]]
            ).any(axis=1)
        q = q[~remove]
        p = p[~remove]
    return q.tobytes()


def group(k):
    s = np.argsort(k, kind="stable").astype("i4")
    i = np.flatnonzero(np.diff(k[s])) + 1
    u = np.r_[0, i, len(k)]
    return k[s[u[:-1]]], u, s


def launch(d):
    """Pair two lists of ten arcs sharing the first arc.
    The common key encodes q[10] plus the set of positions q[10:19].
    Reflection sends a position v to 20-d-v, and reverses each G arc,
    reflecting its endpoints about 19-d. See README for the proof.
    """
    data = bytearray()
    sep(d, data)
    X = np.frombuffer(data, dtype="i1").reshape(-1, 11)
    if not len(X):
        return
    I = np.arange(19, dtype="i4")
    bits = 1 << I
    rev = (20 - d - I) % 19
    U = ((1 << 19) - 1) ^ np.sum(bits[X[:, :10]], axis=1, dtype="i4")
    R = np.sum(bits[rev[X[:, 2:]]], axis=1, dtype="i4")
    F, A, P = group(32 * U + X[:, 10])
    B, C, S = group(32 * R + rev[X[:, 10]])
    _common, fi, bi = np.intersect1d(F, B, assume_unique=True, return_indices=True)
    # For each vertex, sum the two incident backward steps in a 6-bit field.
    # The root arc occurs in both orders, so omit its reflected copy.
    # Adding 12 sets bit 5 exactly for a sum above 19. No field exceeds 44.
    cols = np.zeros((len(X), 4), dtype="u8")
    for w in range(4):

        def slot(i):
            if w >= 2:
                i = (19 - d - i) % 19
            return (1 << (6 * (i % 10))) if i // 10 == w % 2 else 0

        look = np.array(
            [
                [((x - v + 1) % 19) * (slot(x) + slot((v - 1) % 19)) for v in range(19)]
                for x in range(19)
            ],
            dtype="u8",
        )
        for j in range(w // 2, 10):
            cols[:, w] += look[X[:, j], X[:, j + 1]]
    L = cols[P, :2]
    H = cols[S, 2:]
    del cols
    K = sum(1 << (6 * i) for i in range(10))
    Q = np.uint64(K * 32)
    L += np.uint64(K * 12)
    ans = []
    chunk = 0
    for a, b in zip(fi.tolist(), bi.tolist()):
        l = L[A[a] : A[a + 1]]
        h = H[C[b] : C[b + 1]]
        m = (l[:, None, 0] + h[:, 0]) | (l[:, None, 1] + h[:, 1])
        ia, ib = np.nonzero((m & Q) == 0)
        if len(ia):
            nt = len(ia)
            q = np.empty((nt, 19), dtype="i1")
            q[:, :11] = X[P[ia + A[a]]]
            q[:, 11:] = rev[X[S[ib + C[b]], 9:1:-1]]
            ans.append(q)
            chunk += nt
        if chunk > 150000:
            yield filter3(d, ans)
            ans = []
            chunk = 0
    if ans:
        yield filter3(d, ans)


def _d2_relation():
    # Bit 20*x+y stands for a still possible edge G(x)=y. Each row has
    # an extra high bit, initially clear, for the parallel empty-row test.
    n = 19
    base = 1 << n
    bit = [1 << i for i in range(n + 1)]
    row = [1 << (20 * i) for i in range(n)]
    low = sum(row)
    high = low * base
    full = low * (base - 1)
    initial = sum(
        row[x] * bit[y] for x in range(n) for y in range(n) if 2 <= (x - y) % n <= n - 2
    )
    keep = [[0] * n for _ in range(n)]
    for x in range(n):
        for y in range(n):
            r = (x - y) % n
            # Remove row x and column y. Test angles at x and y.
            col = sum(row[z] for z in range(n) if (z - x) % n + r > n)
            line = sum(bit[z] for z in range(n) if (y - z) % n + r > n)
            clear = row[x] * (base - 1) | low * bit[y] | col * bit[x] | line * row[y]
            keep[x][y] = full ^ clear
    return bit, row, low, high, initial, keep


def _d2_halves(forward):
    n = 19
    bit, row, low, high, initial, keep = _d2_relation()
    flags = [x << n for x in row]
    offsets = [20 * i for i in range(n)]
    # G(x)=18 means the next vertex of F is zero, reserved for closure.
    bound = (1 << 18) - 1
    chord_bit = [1 << i for i in range(n * n)]
    cross = [
        [
            sum(
                chord_bit[a * n + c]
                for a in range(n)
                for c in range(n)
                if len({x, y, a, c}) == 4
                and ((0 < (a - x) % n < (y - x) % n) != (0 < (c - x) % n < (y - x) % n))
            )
            for y in range(n)
        ]
        for x in range(n)
    ]
    # p gives ranks, h partial G predecessors. n means unknown.
    p = [n] * n
    h = [n] * n
    p[0], p[18], h[17] = 0, 1, 0
    descending = [bit[(x - 2) % n] for x in range(n)]
    last = 10 if forward else 8
    word = bytearray(last)
    buckets = defaultdict(bytearray)
    if not forward:
        mirror = [0] * (1 << n)
        for i in range(1, 1 << n):
            mirror[i] = mirror[i & (i - 1)] | (1 << (n - (i & -i).bit_length()))

    def visit(x, step, R, unseen, earlier, ready, live, prior, ban, chords, labels):
        # q[step]=x. The available G targets are the low 19 bits of row x.
        a = h[x]
        available = ready | bit[a]
        options = (R >> offsets[x]) & (unseen | available if a < n else unseen) & bound
        if forward:
            options &= ~ban
            if prior == 18:
                options &= following[x]
            elif prior <= u:
                options &= ~descending[x]
        rest = live ^ flags[x]
        while options:
            y = (options & -options).bit_length() - 1
            options &= options - 1
            delay = ban >> n
            if forward and y == (x - 2) % n:
                # Check the adjacent steps of p already determined and
                # mark forbidden times for its two future neighbors.
                if p[y] < n and step + 1 - p[y] <= u:
                    continue
                if p[(x + 1) % n] < n and (p[(x + 1) % n] - step) % n <= u:
                    continue
                delay |= deadlines[x]
            Z = R & keep[x][y] & ~(earlier << x)
            if a < n:
                Z &= ~(row[y] << a)  # a -> x -> y must not close a triangle
            if (((Z | high) - low) & high) != rest:
                continue
            v = y + 1
            if y == a:  # a completed transposition
                if labels & bit[p[a]] or chords & chord_bit[x * n + y]:
                    continue
                new_chords = chords | cross[x][y]
                new_labels = labels | (bit[step] - bit[p[a]])
            else:
                new_chords, new_labels = chords, labels
            if step == last:
                # The common key is 32*mask(q[11:19]) + q[11].
                if forward:
                    word[step - 1] = v
                    buckets[unseen * 32 + v].extend(word)
                else:
                    word[0] = 18 - v
                    occ = (bound - 1) ^ unseen ^ bit[v]
                    buckets[mirror[occ] * 32 + 18 - v].extend(word)
                continue
            word[step - 1 if forward else last - step] = v if forward else 18 - v
            p[v], h[y] = step + 1, x
            visit(
                v,
                step + 1,
                Z,
                unseen ^ bit[v],
                earlier | row[y],
                available,
                rest,
                (v - x) % n,
                delay,
                new_chords,
                new_labels,
            )
            p[v] = h[y] = n

    # q[2]=1 would require G(18)=0 before the incoming edge of 18 is known.
    for u in range(2, 18):
        if forward:
            following = [
                sum(bit[y] for y in range(n) if (y + 1 - x) % n > u) for x in range(n)
            ]
            deadlines = [
                sum(1 << ((x - 3) % n + n * (r - 2)) for r in range(n + 1 - u, n))
                | sum(1 << (x + n * (r - 2)) for r in range(2, u + 1))
                for x in range(n)
            ]
        word[0 if forward else -1] = u if forward else 18 - u
        p[u], h[u - 1] = 2, 18
        R = initial & keep[0][17] & keep[18][u - 1] & ~(row[17] << 18)
        visit(
            u,
            2,
            R,
            (bound - 1) ^ bit[u],
            row[17] | row[u - 1],
            0,
            high ^ flags[0] ^ flags[18],
            u + 1,
            deadlines[0] >> n if forward else 0,
            0,
            0,
        )
        p[u] = h[u - 1] = n
    del visit
    return buckets


def _d2_join(key, prefixes, suffixes):
    """Join a nonempty pair of buckets by tests at their boundary vertices."""
    n = 19
    U, x = divmod(key, 32)
    E = ((U ^ (1 << x)) >> 1) | (1 << 18)
    D = np.arange(n, dtype="i1")
    I = D[[bool((U & ~E) >> i & 1) for i in range(n)]]
    J = D[[bool((E & ~U) >> i & 1) for i in range(n)]]
    b = len(I)
    assert 1 <= b <= 8 and b == len(J)

    # Compute the G(j), h(i) and blocked-target signature of each prefix.
    P = np.frombuffer(prefixes, dtype="i1").reshape(-1, 10)
    Q = np.empty((len(P), 12), dtype="i1")
    Q[:, 0], Q[:, 1], Q[:, 2:] = 0, 18, P
    ix = np.arange(len(P))[:, None]
    pp = np.empty((len(P), n), dtype="i1")
    gp = np.empty_like(pp)
    hp = np.empty_like(pp)
    pp[ix, Q] = D[:12]
    gp[ix, Q[:, :-1]] = Q[:, 1:] - 1
    hp[ix, Q[:, 1:] - 1] = Q[:, :-1]
    Gj, Hi = gp[:, J], hp[:, I]
    blocked = pp[:, J][:, None, :] > pp[ix, Hi][:, :, None]
    blocked |= Gj[:, None, :] == Hi[:, :, None]
    block = np.packbits(blocked, axis=2, bitorder="little").reshape(len(P), b)
    signatures = np.concatenate((Gj, Hi, block), axis=1).astype("u1").tobytes()

    # For each suffix, ps and gs have -1 where the vertex is in the prefix.
    S = np.frombuffer(suffixes, dtype="i1").reshape(-1, 8)
    ix = np.arange(len(S))[:, None]
    ps = np.full((len(S), n), -1, dtype="i1")
    gs = np.full_like(ps, -1)
    hs = np.empty_like(ps)
    ps[ix, S] = D[11:]
    gs[ix, S[:, :-1]] = S[:, 1:] - 1
    gs[ix[:, 0], S[:, -1]] = 18
    hs[ix, S[:, 1:] - 1] = S[:, :-1]
    hs[:, 18] = S[:, -1]
    Hj, Gi = hs[:, J], gs[:, I]

    # For j in J and a = G(j), test angle, label order, absence of a
    # three-cycle through a when a is in U.
    C = ((Hj - J) % n)[:, :, None] + ((J[:, None] - D) % n)[None, :, :] <= n
    C &= ps[ix, Hj][:, :, None] >= ps[:, None, :]
    C &= Hj[:, :, None] != gs[:, None, :]
    # For i in I and a = h(i), test angle and avoid blocked direct i -> j.
    A = ((I - Gi) % n)[:, :, None] + ((D - I[:, None]) % n)[None, :, :] <= n
    V = Gi[:, :, None] == J[None, None, :]

    def pack(X):
        rows = np.packbits(X, axis=0, bitorder="little").transpose(1, 2, 0).copy()
        return [[int.from_bytes(v, "little") for v in r] for r in rows]

    c, a, v = pack(C), pack(A), pack(V)
    for row in v:
        table = [0]
        for z in row:
            table += [old | z for old in table]
        row[:] = table

    out = bytearray()
    pos = 0
    for start in range(0, len(signatures), 3 * b):
        bits = -1
        for j in range(b):
            bits &= (
                c[j][signatures[start + j]]
                & a[j][signatures[start + b + j]]
                & ~v[j][signatures[start + 2 * b + j]]
            )
            if not bits:
                break
        if bits:
            # Drop x=q[11] from the prefix, retain it on the suffix.
            prefix = prefixes[pos : pos + 9]
            while bits:
                off = ((bits & -bits).bit_length() - 1) * 8
                bits &= bits - 1
                out.extend(prefix)
                out.extend(suffixes[off : off + 8])
        pos += 10
    return out


def _d2_filter(buf):
    """Finish both chord tests and compare against all rerootings."""
    data = np.frombuffer(buf, dtype="i1").reshape(-1, 17)
    q = np.empty((len(data), 19), dtype="i1")
    q[:, 0], q[:, 1], q[:, 2:] = 0, 18, data
    D = np.arange(19, dtype="i1")

    def inverse(w):
        z = np.empty_like(w)
        z[np.arange(len(w))[:, None], w] = D
        return z

    def select(w, positions):
        return w[np.arange(len(w))[:, None], positions]

    for inv in (False, True):
        w = inverse(q) if inv else q
        diff = (np.roll(w, -1, axis=1) - w) % 19
        desc = diff == 18
        near = np.roll(desc, 1, axis=1) | np.roll(desc, -1, axis=1)
        q = q[~((diff <= q[:, 2, None]) & near).any(axis=1)]

    for inv in (False, True):
        w = inverse(q) if inv else q
        g = np.empty_like(w)
        g[np.arange(len(w))[:, None], w] = (np.roll(w, -1, axis=1) - 1) % 19
        cyc = select(g, g) == D
        hit = np.zeros(len(q), dtype=bool)
        for u in range(16):
            rows = np.flatnonzero(cyc[:, u] & (g[:, u] > u))
            inside = (D > u) & (D < g[rows, u, None])
            hit[rows] |= (inside & cyc[rows] & ~select(inside, g[rows])).any(axis=1)
        q = q[~hit]

    for inv in (False, True):
        w = inverse(q) if inv else q
        diff = (np.roll(w, -1, axis=1) - w) % 19
        good = np.ones(len(q), dtype=bool)
        for s in (1, -1):
            ties = (diff == 18) & (np.roll(diff, -s, axis=1) == q[:, 2, None] + 1)
            if not inv and s == 1:
                ties[:, 0] = False
            rows, j = np.nonzero(ties)
            j += s < 0
            base = w[rows, j % 19]
            for k in range(3, 19):
                if not len(rows):
                    break
                z = ((w[rows, (j + s * k) % 19] - base) * s) % 19 - q[rows, k]
                good[rows[z < 0]] = False
                same = z == 0
                rows, j, base = rows[same], j[same], base[same]
        q = q[good]
    return q.tobytes()


def d2_batches():
    """Yield bytes in batches, with one 19-byte record per surviving orbit."""
    prefixes = _d2_halves(True)
    suffixes = _d2_halves(False)
    data = bytearray()
    for key in sorted(prefixes.keys() & suffixes.keys()):
        data.extend(_d2_join(key, prefixes.pop(key), suffixes.pop(key)))
        if len(data) >= 17 * 100000:
            yield _d2_filter(data)
            data.clear()
    if data:
        yield _d2_filter(data)


# Remaining witnesses from a separate search. Each row is a 19-letter
# anchored word followed by its 1-based cuts, encoded A=0 through T=19.
# No assertion relies on the generator of these data. Replay is compulsory.
EXTRA = {}
for line in """
AFEDCBGKJIHLSRQPONMBCDDGHBGJDHKCEHDGL
AFEDCBGKJIHSRQPONMLBCDDGJBIPDMSCFKGJRFITEHRFQS
AFEDCBGKRQPONMLSJIHBCDDGHBGRLPSCMPDOT
AFEDCBGKSRQPONMLJIHBCDDGHBGNCMRGQSHLTFISEHQFPR
AFEDCBGLKJIHMSRQPONBCDDGLBGJCIMBEH
AFEDCBGLRQPONMSKJIHBCDDGSBNQCPTBEH
AFEDCBGMLKJIHNSRQPOBCDDGMBHKCINBFICGMCDL
AFEDCBGMRQPONSLKJIHBCDDGSBNQCOTBFICGMCDL
AFEDCBGNMLKJIHOSRQPBCDDGPBORDPSCEHDGT
AFEDCBGNRQPOSMLKJIHBCDDGIBHKDILCEHDGM
AFEDCBGONMLKJIHSRQPBCDDGMBLRGLSFLOGJTEHODGMELN
AFEDCBGOSRQPNMLKJIHBCDDGHBGICHNDMSIKTHJSGIRFHQ
AFEDCBGSJQPONMLKRIHBCDDGHBGRDPSCEPDOT
AFEDCBGSKQPONMLRJIHBCDDGSBNQCITBLO
AFEDCBGSLQPONMRKJIHBCDDGSBNQCITBLOCMSCDL
AFEDCBGSMQPONRLKJIHBCDDGJBILDJMCEHDGN
AFEDCBGSRIPONMLKJQHBCDDGHBGJDHSCEPDOT
AFEDCBGSRJPONMLKQIHBCDDGSBGQJPTBLO
AFEDCBGSRKPONMLQJIHBCDDGSBNQCITBLOCGSCJR
AFEDCBGSRLPONMQKJIHBCDDGKBJMDKNCEHDGO
AFEDCBGSRPONMQLKJIHBCDDGTBKRCMTBIOGJSFHQEGPDFO
AFEDCBGSRQHONMLKJIPBCDDGHBGJDHKCEHDGT
AFEDCBGSRQIONMLKJPHBCDDGQBLOCMRBFICGQCDP
AFEDCBGSRQJONMLKPIHBCDDGSBHQIOTBLOCMSCDR
AFEDCBGSRQKONMLPJIHBCDDGLBKNDLOCEHDGP
AFEDCBGSRQLPONMKJIHBCDDGSBLQEKTBLOCISEOQFIRCGQ
AFEDCBGSRQONMLKJIHPBCDDGOBGMBLTBDKFJSEHPDGNEMO
AFEDCBGSRQONMLPKJIHBCDDGSBJQGMTEHSBILCKPKOQLPR
AFEDCBGSRQPHNMLKJIOBCDDGRBMPCNSBFICGRCDQ
AFEDCBGSRQPINMLKJOHBCDDGQBLOCNRBEH
AFEDCBGSRQPJNMLKOIHBCDDGMBLODMPCEHDGQ
AFEDCBGSRQPKONMLJIHBCDDGSBJQGMTBLOCKSCFPKNRJNP
AFEDCBGSRQPNMLKOJIHBCDDGSBKQFLTBLOCJSDNQEIRCFQ
AFEDCBGSRQPOHMLKJINBCDDGRBMPCOSBEH
AFEDCBGSRQPOIMLKJNHBCDDGNBMPDNQCEHDGR
AFEDCBGSRQPOJNMLKIHBCDDGHBGNHLSCIPHKTGISFHREGQ
AFEDCBGSRQPONHLKJIMBCDDGOBNQDORCEHDGS
AFEDCBGSRQPONMKJIHLBCDDGSBKQBLTBHOHJSGIRFHQEGP
AFEDCBGSRQPONMLKJIHBCDDGSBKQFLTELOFJSDGRCFPDOQ
AFEDCBNMLSRQPOHKJIGBCDBFTDJNEMPGJRFLQGPTCIRCDE
AFEDCBRQPSLKJIHONMGBCDBFTDHNEMTCKREKSDINGMPDFG
AKJDHGFEICBLSRQPONMBCDBEJDILCEHBDGCFI
AKJICGFEDHBLSRQPONMBCDBGJDGLCFIBEGCHJ
AKJIHBFEDCGLSRQPONMBCDBHKCJLFILEGJBFI
ALKDIHGFEJCBMSRQPONBCDBIKFILCGKDJM
ALKJCHGFEDIBMSRQPONBCDDMSBHKCITBLOCGSCDR
ALKJIBGFEDCHMSRQPONBCDBHLDHMCGJEHK
AMLKJBHGFEDCINSRQPOBCDBHMEINCHKBFGFILBGK
ANMLKBIHGFEDCJOSRQPBCDDOPBGRLPSKMPLOT
APLHDSOKGCRNJFBQMIEBFHBKLBGQHNTEJQBLMDHN
ASCFEDJIHGQPONRMLKBBDPEOTCMPEJQDJMEHRBGKDJMCFH
ASCFEDJIHGRQPONMLKBBDLBCDDHLEKMFLNBGMFQTBHRKQS
ASCFEDJQPONMLKRIHGBBDPBCDEOTEGJDFIBEH
ASCFEDMQPONRLKJIHGBBDMFLTIORFJQEIOJMPJKODFJCEI
ASCFEDRIPONMLKJQHGBBDHBCDEGTEORDFIBEH
ASCFEDRLPONMQKJIHGBBDHHMOGNTEIOFNSJOTIMTDLPCEI
ASCFEDRQKONMLPJIHGBBDHHNOGNTEIPFOSINTHMTDKOCEI
ASCFEDRQPJNMLKOIHGBBDHKLMGJTEMSJMTDFJCEIBDH
ASCFEDRQPONMLKJIHGBBDHBCDGMTDLOBEHHNPIOQJPRKQS
ASCFJEDRQPONMLKIHGBBDIBCEHNTELOBFNEKPINQKPRLRS
ASCFJIHGEDRQPONMLKBBDLBCHIKTIKRHJQFIPEGODFNCEM
ASCFJIHGKEDRQPONMLBBDMCLTBDQDJMELPIJKGNRBHQJLR
ASCFMLKJIHGNEDRQPOBBDPBJLIOTCKRCDQBDPFJNEGMDFL
ASCFNMLKJIHGEDRQPOBBDPBJLCKMDLPEOQFNRBGQCHTBNP
ASCFONMLKJIEDRQPHGBBDOBCKHKRGIPFJOCGLDKSPRTBQS
ASCGFEDHKJIRQPONMLBBDMDLTCEMBJLBENDOQEIRBFQLNR
ASCGFEDHNMLKJIRQPOBBDPDOTDLQHKREIQBFPCHKDGMIKN
ASCGFEDHONMLKRQPJIBBDOGNTGKQJOREKQDILEKOBHLHJN
ASCGFEDJIHRQPONMLKBBDLEKTEFNDJOENPFOQGORGHQCHP
ASCGFEDNMLKJIHRQPOBBDPEOTEFJBHQJORFKQEKMFLNGMO
ASCGFEDRQPONMLKJIHBBDIHMTFJQGPSIOTHLTEKPDFKCEJ
ASCGJFEDKIHRQPONMLBBDMBCEBEICGMFKNBHMEQTBGRLQS
ASCGJIHFEDRQPONMLKBBDLBCGIKTIKRHJQGIPEHODFNCEM
ASCGKFEDRQPONMLJIHBBDJBCEFITEHRCIPHMQFIPDGOBKM
ASCGKJIHRQPONMLFEDBBDJBJQQRSJMPCKOFKPGOSHRTBIS
ASCGONMLKJRQPIHFEDBBDLBGQFKTDIQHNTCFMDLOBENCIQ
ASCGONMLKRQPJHFEDIBBDKBNPCMQFMRDGOOQTKPSBCKBLP
ASCHFONMLKRQPJGEDIBBDLCLQBFGGMREHOOQTKPSBDKBLP
ASCHGEONMLKRQPJFDIBBDMCMQBFHHMRFIOOQTKPSBEKBLP
ASCIMLKJNHGFEDRQPOBBDPBDICHTBNPCLQFLREIMGKQDHP
ASCJIHGFEDKNMLRQPOBBDPIOTFOQGMRGHQBHPCIKDJLEKM
ASCJIHGFMQPONRLKEDBBDOFORCGJDISFLTJLPBKOCJQIKR
ASCJIHGFNRLQPOMKEDBBDKFKRCKNDISELTIKOBJNCIPIKR
ASCJIHGFOMRLQPNKEDBBDLFLRCJMDISELTIKOBJNCIQILR
ASCJIHGFPNMRLQOKEDBBDMFMRCILDISELTIKPBJOCJQIKR
ASCJIHGFQONMRLPKEDBBDNFNRCHKDISELTIKPBJOCJQILR
ASCJIHGFRLPONMQKEDBBDJFJRCLODISELTIKOBJNCIPIKQ
ASCJIHGFRQKONMLPEDBBDJFJRCGOINSDLTHJNBIMCHOIKP
ASCJNMLKOIHGFRQPEDBBDOKORHLOINSCLTGIMBHLCGNIKO
ASCKEIHGFJDRQPONMLBBDMDLTBEQDJMELPIJKHNRBIQIKR
ASCKJIHGFNRQPOMLEDBBDLGLRCKNDMSBHMBMTCMRIKRHJQ
ASCKONMLJIHGFRQPEDBBDOKORDLOENSBCPGPTBJPGOQHPR
ASCNELKJIHGFMDRQPOBBDPBKLIOTDKRDEQBEPFIMEGLDFK
ASCNMLGKJIHFEDRQPOBBDPLOTLMQKMRCLQBDPFILGJNFJL
ASCNMLJIHGKFEDRQPOBBDPLOTLMQKMRCLQBDPFILHJNGIM
ASCNMLKJIHGFEDRQPOBBDPIOTEKRCFQBJOFIPBFJEGKDFJ
ASCOIMLKJNHGFRQPEDBBDOKORCLODNSKLRLOTKORBLPCRS
ASCONHLKJIMGFRQPEDBBDOKORCLODNSKMRLOTKORBLQCRS
ASCONMGKJIHLFRQPEDBBDOKORCLODNSNOPKMTBQSCIT
ASCONMLFJIHGKRQPEDBBDOFORCGODNSKLMPRTBQSCIT
ASCONMLKJIHGFRQPEDBBDOKORCLODNSBKLHPTBKQGPRHQS
ASCONMLKJRQPHGFEIDBBDKGKRCHOBHKDILBEKCJMEJN
ASCONMLKRQPEIHGFJDBBDJFJRCGODNSJKLPRTBQSCIT
ASDGKJIHFEQPONMLRCBBDRBFHCGIDHNHQTBJPDLRCGKDIQ
ASDGKJIHFERQPONMLCBBDLBCHHKTFJRELPFKQDGPCFNDMO
ASDGKOJIHFENMLRQPCBBDPBCICOTBGJDHRCEQHJOFINEGM
ASDGKOJIHRQPNMLFECBBDKBKQMPTFIQEGNDGMCELBFKCJO
ASDGKONMLRQPJIHFECBBDKBKQFPTEHKBFICHM
ASDGKRQPONMLJIHFECBBDGBGQMPTGIQFHPEGODGNCFLBDJ
ASDGMFEQPONLKJIHRCBBDRBQTDFQCFPBINDJRCGMEKQBFP
ASDGMLKJIHFEQPONRCBBDRHQTBIMBCDEKNDFJJMPLNQKMP
ASDGMLKJIHQPONFERCBBDRBCNLQTGMQIMRFJQCGPBKMCLN
ASDGMQPONRLKJIHFECBBDKBOQCPRNPSDOREQT
ASDGNMLFEQPOKJIHRCBBDRBCGGNRJPSHKPIOTCKQBEJ
ASDGNMLKJQPOIHFERCBBDRBLNCKOFMRJPSGKRHQTBJP
ASDGONMLKJRQPIHFECBBDLBLQBCDHPTBKMCLNDLOFMPHOQ
ASDGPONMLKJFEQIHRCBBDRBIKCJLDKRJPSEKRBKNIQT
ASDGQPHFEONMLKJIRCBBDRBFGGNRJPSHKRIQTBKQGKR
ASDGQPONJIHFEMLKRCBBDRBIKCJLDKRJPSHKRIQTBKQ
ASDGQPONMKJIHFELRCBBDRBKMCKNCDEEMRIPSGJQHPTBJQ
ASDGRQPJNMLKOIHFECBBDFBOQCPRIKSDJRJQT
ASDGRQPKONMLJIHFECBBDFBFQBPTBELCKPGIRFHQEHPDFO
ASDGRQPNMLKOJIHFECBBDFBFQKPTJMPBKNCFRCFIDHJEIQ
ASDGRQPOIMLKJNHFECBBDFBOQCKRNPSIORJQT
ASDGRQPOJNMLKIHFECBBDFBFQKPTJMPBKNCFRCFIDGQCGO
ASDGRQPONHLKJIMFECBBDFBJQHPRNPSIORJQT
ASDGRQPONLKJIMHFECBBDFBFQJPTILPBJNDGRDFIEHQCGO
ASDGRQPONMHLKJIFECBBDFBFQHPTGJPBHNGIRFHQEGPDFO
ASDGRQPONMLKBJIHFECBDFBFRBQTDJMBFHGLNHMOINPJOR
ASDGRQPONMLKJIHFECBBDFBFQBPTBEKCJPHJRGIQFHPEGO
ASDHGFEIQPONMLKJRCBBDRDQTCEHBDGCFI
ASDHGFEIRQPONMLKJCBBDJEITDJQBILEFGCKMLNRKMQJLP
ASDHGFEKJIONMLRQPCBBDPBCDLOTJNREKQHIOFINEILDFK
ASDHGFEKJIRQPONMLCBBDLFKTFKNGMPBHOCJQIORDJQCKL
ASDHGFEKQPONMLRJICBBDPBCDEOTDGKBFI
ASDHGFERJPONMLKQICBBDIBCDEHTDNRBFI
ASDHGFERQPONMLKJICBBDIEHTDGRCKPFJQBEICHKEHLFKP
ASDHKGFELRQPONMJICBBDKEJTDFPBLOCGQ
ASDHKGFERQPONMLJICBBDJFITEHRBMPCIQMOPEHOCFNJLP
ASDHKOGFERQPNMLJICBBDKBEFGJTFIRBMP
ASDHKQPONMLJIGFERCBBDRBKMCLNDIOGQTBIPDLQCGJDHP
ASDHLGFEONMKJIRQPCBBDPBCEFOTBJPENRCFQEHLGKODHN
ASDHLKJIONMGFERQPCBBDPBCKLOTGNRBIPCOQFJNHKOGLM
ASDHLOGFENMKJIRQPCBBDPBDFBFICFPBGNEPQDHTCIPBIK
ASDHNMLKJIOGFERQPCBBDPBJKLOTKNRBMP
ASDHPONMLKJIQGFERCBBDRBCMCJTBLNCMODNPEMQFPSHKT
ASDHQPONFMLKJIGERCBBDRBHNMQTGNQIMRFJQCGPBKMCLN
ASDHQPONMLKJIGFERCBBDRBLMIQTBJQBCDHLRGIQFHPEGO
ASDIGQPONFMLKJHERCBBDRBINMQTHNQJMRFKQCGPBKMCLN
ASDJHGFQPONIEMLKRCBBDRBDKCJLDJRKPSILRJQTBLQ
ASDJHGQPONFMLKIERCBBDRBJNMQTHNQJMRGKQCHPBJLCKM
ASDJHGQPONMLKFIERCBBDRBMNKQTELQILRBFMDHKEJLFKQ
ASDJIHGFEKONMLRQPCBBDPHOTENQFMRBHPCOQEKMFLNGLO
ASDJIHGFEKQPONMLRCBBIRMNOLPSCMRDQT
ASDJIHGFEKRQPONMLCBBDLGKTCQRGJRFMPGKQEHPDGNEMO
ASDJIHGMLKQPONFERCBBDRBCDGQTEHQDHOBMPEKOFMRCGQ
ASDJIHGPFEQONMLKRCBBDREQTBGJCIKDJLHKNIMQKNRJOP
ASDJIHGQOFEPNMLKRCBBDREQTBGPJLQDKPCFLDGRDHL
ASDJIHGQPNFEOMLKRCBBDREQTBGPJLQDKPCFMDGRDIL
ASDJIHNMLKQPOGFERCBBDRBCDDHMJQTHKQBIPFMRDGQCNO
ASDJPONMLKQIHGFERCBBPRFNOEPSCFRDQT
ASDJQPOHGFNMLKIERCBBDRBGNCKOFLRKPSHLRIQTBKP
ASDJQPOIENMLKHGFRCBBDRBEGCFMDLRINSFJRIQTBKP
ASDJQPOMIHNLKGFERCBBDRBEHCGKDJMBFIKQTBLQBCDFMR
ASDJQPONLIHMKGFERCBBDRBEICHOBGKCHNGQTBHMBCDFJN
ASDJQPONMKIHLGFERCBBDRBEJCIOBFJCHNGQTBHMBCDFKN
ASDJQPONMLKRIHGFECBBDMBMNNQTBPRCQSDQT
ASDKJIHGFELRQPONMCBBDMHLTCQRHKRGMPHLQFIPDGOBKM
ASDKJIHGFEONMLRQPCBBDPBCDMOTJORHKQGKODHNBIKCJL
ASDKJIPHGQONMLFERCBBDRBQTDFOCENBDMDLQHMRBIQ
ASDKJIQPONLHGMFERCBBDRBQTBDKCJQINREJODFNGJP
ASDKQFPONMLJIHGERCBBDRBGKCJTBLNCGODNSGMTCHQ
ASDKQONMJIHGPLFERCBBDRBGHFQTBHLCKQHJREIQDJN
ASDKQPLJIHGONMFERCBBDRBFGLQTIMQBJPGKRFJOCGN
ASDKQPONIMLJHGFERCBBDRBHKCITBEOCNSGKTFLQBPRCQS
ASDKQPONJHMLIGFERCBBDRBEHCGOBHLCHNFQTBGMBCDGKN
ASDKQPONJIGMLHFERCBBDRBFHCGIDHOGQTEHMBFLCKQ
ASDKQPONMLRJIHGFECBBELFJTEHQBLOCFRDHQCGNEMOFNP
ASDLHQPONKJIGMFERCBBDRBGICHJDIOFQTBHKCJLDKM
ASDLKIHGQPONJMFERCBBDRGQTFHQBGPGKNDHKEJOGNRCHQ
ASDLKJQFPONMIHGERCBBDRGQTCMRBEICHLEIPBIODNQBCD
ASDLKJQIGFEPONMHRCBBDRIQTELNFJODGNCELBDKCJP
ASDLKJQPOHNMIGFERCBBDRBQTBDLCKQHMREIODGLGMP
ASDLPONMQKJIHGFERCBBDRCQTBELCKQENRDGJFLOHMPGIL
ASDLRQPONMGKEJIHFCBBDFBJMCLRNPSDOREQT
ASDLRQPONMHFKEJIGCBBDFBJNCMRNPSDOREQT
ASDLRQPONMIGFKEJHCBBDFBJOCNRNPSDOREQT
ASDLRQPONMJHGFKEICBBDFBJPCORNPSDOREQT
ASDLRQPONMKEIHGFJCBBDFBJLCKRNPSDOREQT
ASDMHQLGPKFOJENIRCBBDRBQTBDMCLODNQHNRJPRFLPGMQ
ASDMIQPOHNLKJGFERCBBDRBGJDIKEJOHQTGILBHKCJM
ASDMPLKQONJIHGFERCBBDRBCEBEHCQTBEMCLQGIRFIQEIO
ASDMQPONLKJIHGFERCBBDRBGHDQTBFLCKQHJRGIQFHPEGO
ASDNMKQPLOJIHGFERCBBDRBCDBDHCQTBEMCLQGIRFHQEJP
ASDNQJIHPOMLKGFERCBBDRBFJCIKDJOGQTFHKBGJCIL
ASDNQLKJIHGFPOMERCBBDRBINCMODNRKNTJMREKQBFPDIT
ASDOGMLKJIHNFERQPCBBDPBCKLOTKNRBMP
ASDONMLKJIHGRQPFECBBDNJNQCKNDMRBGLBOSEPTDFNCEM
ASDQFLKJIHGPONMERCBBDRBGKCJTBLNCGODNSHMTCIQ
ASDQFMLKJIPONHGERCBBDRDQTBFMCLQGLPEHMDIKMORDNQ
ASDQGJPONMLKIHFERCBBDRDQTBFICGODFLCEKDJQJMRCLQ
ASDQGONMLKJIHPFERCBBDRBDMCJTBLNCMODNPEMQFPSHKT
ASDQIHGFLKJPONMERCBBDRBGKCMTBIKCJLDKOELSFINHMT
ASDQIHGMLKJPONFERCBBDRBFKLQTJMQMORFKNCGMHKRBIQ
ASDQIONMLKJPHGFERCBBPRFGOEPSCFRDQT
ASDQJIHOGFPNMLKERCBBDRBFJHMTBNREMSDFNCGMDLT
ASDQJIHPONMKGFLERCBBDRBFGEQTBGKCJQHKREIQDIN
ASDQJPNMLIHGFOKERCBBDRBDEGQTBIPCOQGMRFIODGN
ASDQJPONMIHFLKGERCBBDRBDEKQTILQBJPGJREIPCHNJLO
ASDQKJIPONGMLHFERCBBDRBFGEQTBGKCJQIKREJQDIN
ASDQKONMLPJIHGFERCBBDRDQTBFLCKQEORDFIFKNHLOGIL
ASDQLHPONGMKJIFERCBBDRBEFLQTHMQBIPHKRGKPCHO
ASDQLOKJPNMIHGFERCBBDRBDHBHIFQTBHMCLQGJRFKPEGL
ASDQMLJPOKNIHGFERCBBDRBFGBGHIQTBKMCLQGLRFHNEGM
ASDQMPIHGONLKJFERCBBDRBDEGQTBILCKQFMREHLDFK
ASDQPHNMLKJIOGFERCBBPRFGHEPSCFKDJT
ASDQPJNMLKOIHGFERCBBDREQTBGJCIQJNRHKQGLOEHLFKP
ASDQPKNJIOMLHGFERCBBDRBQTBDMCLQGIRFHQEKPDFL
ASDQPLKIONJMHGFERCBBDRBQTBDMCLQGIRFHQEJPDGM
ASDQPOIMLKJNHGFERCBBDRFQTBHKCJQIMRGJQHLOEILFKP
ASDQPOJMIHNLKGFERCBBDRBQTBDICHQKMRHLQDJNJMP
ASDQPOJNMLKIHGFERCBBDRBCDFIQDLOFJPBGNCMTBIKCJL
ASDQPONIMLKJHGFERCBBDRMQTLNQBMPCJMEHNDHLEKOFNR
ASDQPONMLKJIHGFERCBBDRBQTBDKCJQIKRHJQGIPFHOEGN
ASDRQPHNMLKJIOGFECBBCEBHSLPTIMRENPFLQBGNHJOGIN
ASDRQPKONMLJIHGFECBBDEBEFEHKFIQEIOBFMCLTBJLCKM
ASDRQPNMLKOJIHGFECBBDEEQTBGICHJHKNIMSHLPDIOENT
ASDRQPOJNMLKIHGFECBBDEEQTBGICHJHLOIMSHLPDINEMT
ASDRQPOMLKJNIHGFECBBDEBEFELSBFNGMTFIPEGNDFMCEL
ASDRQPONMLKJIHBGFECBDEOPSDLTBJNEMOFNPGOQHPRIQS
ASDRQPONMLKJIHGFECBBDEBDFBLSHMTGIQFHPEGODFNCEM
ASEHRCQIGFPONMLKJDBBDFBFJBITBDLBLPEJRDHOJNPKOQ
ASEHRDBQIGFPONMLKJCBDFBFKBJTBDMBMPDIRCGOJNPKOQ
ASEORCMLKJIHGQPNFDBBDFBFQBPTBDEBEGKORHLQGLNHMO
ASEORDBMLKJIHGQPNFCBDFBFRBQTBDFBFGKORHLQGLNHMO
ASERCJIHGPONMLKQFDBBDEBEQBPTBEKDJOHJPGIOFHNEGM
ASERCNMLKJIHQFPOGDBBDEBENBMTBGHBHJGINIMQHLNIMO
ASERCPOIHGNMLKJQFDBBDEBEQBPTGHIBELDKMEKNGMOHNP
ASERDBJIHGPONMLKQFCBDEBERBQTBFKCIOHJPGIOFHNEGM
ASERDBNMLKJIHQFPOGCBDEBEOBNTBGIBIJGINIMQHLNIMO
ASERDBPOIHGNMLKJQFCBDEBERBQTGHIBFLCJMEKNGMOHNP
ASFDCRQPONMLKJIHGBEBFGBFHBHSCNRFLTBJPGOQHPRIQS
ASFEDCNMLKJIHGRQPOBBGPBLTBIQIORDJQCJLDKMELNFMO
ASFEDQPNMLCGKORJIHBBLPBEHBHKCGTBHQEFJDFNCEMBDL
ASFIEDJQPONMLKRHGCBBGPBMNBNQCPTBEHBCD
ASFIPONMLKJQEDRHGCBBOPBENBNQCPTBEHBCD
ASFJPONMLKQIHGREDCBBNPBETLORBMQEOR
ASFJQPOMLKIHGNREDCBBDPBIJEMQHORDJMFJTDLOFMPEGN
ASFJQPONMLKIHGREDCBBDPBIKCJLDKMELPFOSHLTGNRBHQ
ASFJQPONMLKRIHGEDCBBDMBLNCORDQTBFHCGI
ASFNMLKJIHGRQPOEDCBBDMILTHKRCIQBGLCKOFMPDGLGJM
ASFQEDRHONMLKJIPGCBBGHBEFBFQCPTBEHBCD
ASFQEDRPGNMLKJIHOCBBGHBEFBFICHTBMPBCD
ASFQIONMLKJPHGREDCBBNPBETLORBMQEHR
ASFQPONMLKJIHGREDCBBDPIOTGJQFLOHKPEIOBFNIKRHJQ
ASGFEDCNQLKJRPOIMHBBHNBJRCQTBEGCHLLNPELPFKQDJP
ASGNJQMIPLHOKRFEDCBBDOBCFFNTBKMCLPDIQDJMHKNEIM
ASGNMLKJIHRQPOFEDCBBDLHKTGJRCHQBHMCLOEIPDJMELO
ASGQPONMLKJIHRFEDCBBDOHNTGJOHNQFIPEINBFMHJRGIQ
ASHQPONMLKJIRGFEDCBBDNBCDIMTHJQGIPFHOEGNDFMBEL
ASRKPONMLQJBHGFEDCIBCDBIKFILCGKDJT
ASRLPONMQKBIHGFEDCJBCDBEJDITCEPBDOKNQ
ASRQJONMLKPBHGFEDCIBCDBNSEITCNQBFGFIRBMQ
ASRQKONMLPBIHGFEDCJBCDBGJDGTCFQBEOKPR
ASRQPBFEDCGNMLKJIHOBCDBHKCJTNQTMORBNQ
ASRQPBFEDCNMLKJIHGOBCDGJTFIPGOSJPTBKSILTHJRGIQ
ASRQPBFMLKJIHGNEDCOBCDBPSCJTNQTMORBNQ
ASRQPBFNMLKJIHGEDCOBCDBGRHOTBLQFNRBGMGKNHMPJLQ
ASRQPBGFEDCHNMLKJIOBCDBHLDHTCGQLOR
ASRQPBGMLKJIHNFEDCOBCDBOSDHTCGQLOR
ASRQPBHGFEDCINMLKJOBCDBHMEITCHQBLMLORBMQ
ASRQPBHMLKJINGFEDCOBCDBNSEITCHQBLMLORBMQ
ASRQPBIHGFEDCJNMLKOBCDBPSCRTFITEGRBFQ
ASRQPBIMLKJNHGFEDCOBCDBILCKTMPTLNRBMQ
ASRQPBJIHGFEDCNMLKOBCDGNTFILGKSFJPEGODFNBEMCLT
ASRQPBJNMLKIHGFEDCOBCDBGRCOTBEMELRDJLEKMFLNGMO
ASRQPBNELKJIHGFMDCOBCDBHSKRTNQTMORBNQ
ASRQPBNFLKJIHGMEDCOBCDBHSKOTJNQLOR
ASRQPBNGLKJIHMFEDCOBCDBHSKOTINQBLMLORBMQ
ASRQPBNHLKJIMGFEDCOBCDBJMCLTLOTKMRBLQ
ASRQPBNMDKJIHGFELCOBCDBHSCRTNQTEORBFQ
ASRQPBNMEKJIHGFLDCOBCDBHSKOTCNQEOR
ASRQPBNMFKJIHGLEDCOBCDBHSKOTCNQBFMLORBMQ
ASRQPBNMGKJIHLFEDCOBCDBKNCMTKNTJLRBKQ
ASRQPBNMKJIHLGFEDCOBCDBHSGOTCJQEORHLNIMOJNPBKO
ASRQPBNMLCJIHGFEDKOBCDBHSCRTFQTEGRBFQ
ASRQPBNMLDJIHGFEKCOBCDBHSDOTCGQEOR
ASRQPBNMLEJIHGFKDCOBCDBHSKOTCNQBFGFORBGQ
ASRQPBNMLFJIHGKEDCOBCDBLOCNTJMTIKRBJQ
ASRQPBNMLGKJIHFEDCOBCDBHSHOTCKQBGJHORBIQEIKFJL
ASRQPBNMLJIHGFEDCKOBCDKRTFHLGKSFJPEGODFNBEMCLT
ASRQPBNMLJIHGKFEDCOBCDBHSHOTCKQEORHKNBFQEILGIM
ASRQPBNMLKCIHGFEDJOBCDBMREITCMQBGHGJRBHQ
ASRQPBNMLKDIHGFEJCOBCDBHSEOTCHQBLMFORBGQ
ASRQPBNMLKEIHGFJDCOBCDBMPCOTILTHJRBIQ
ASRQPBNMLKFJIHGEDCOBCDBHSIOTCLQEORHJNBFQEILGIM
ASRQPBNMLKIHGFJEDCOBCDBHSGOTCJQBHKHORBIQEIKFJL
ASRQPBNMLKJCHGFEDIOBCDBNRDHTCMQFIR
ASRQPBNMLKJDHGFEICOBCDBNQCPTHKTGIRBHQ
ASRQPBNMLKJEIHGFDCOBCDBHSGOTCJQEORBFQGJMEHLDHJ
ASRQPBNMLKJICGFEDHOBCDBORCQTGJTFHRBGQ
ASRQPBNMLKJIHFEDCGOBCDORTFHPGOSJPTBLSHKTGIRFHQ
ASRQPBNMLKJIHGFEDCOBCDBHSHOTCKQHORBIMEKNFMPHJQ
ASRQPBOIHGNMLKJCFEDBCDGQSHLTGJQHPSBKMCINFKTBGR
ASRQPBOMLKNGFEDCJIHBCDGKLBMSGQTCHSBJOEMTCHMDKR
ASRQPONMLKJIHGFEDCBBKSIKTHJSGIRFHQEGPDFOCENBDM
""".split():
    v = bytes(ord(c) - 65 for c in line)
    assert len(v) > 19 and (len(v) - 19) % 3 == 0
    EXTRA[v[:19]] = [tuple(v[i : i + 3]) for i in range(19, len(v), 3)]


def prove():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    lower()

    def stage(name, words, expected):
        counts = [0] * 10
        for w in words:
            assert len(w) == 19 and w[0] == 0 and bytes(sorted(w)) == IDENTITY
            counts[check(w)] += 1
        assert sum(counts) == expected
        print(
            name,
            expected,
            "witness lengths 1 to 9",
            counts[1:],
            "CPU seconds",
            round(process_time(), 1),
            flush=True,
        )

    def unpack(batches):
        for buf in batches:
            assert len(buf) % 19 == 0
            for k in range(0, len(buf), 19):
                yield buf[k : k + 19]

    stage("marked", marked(), 162980)
    for d, nwords in enumerate([268390, 109622, 89, 0, 0, 0, 0], 3):
        stage("minimum step " + str(d), unpack(launch(d)), nwords)
    stage("descending", unpack(d2_batches()), 5349494)
    print('{"interval":["10","10"]}')


if __name__ == "__main__":
    prove()
