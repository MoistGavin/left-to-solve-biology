"""Exact tangle crossing maximum at 19 leaves.

Adapted from woud420's 32-leaf checker (desk #3347), CC BY-SA 4.0.
Credits, license, changes and a detailed correctness argument in README.md.
The full calculation uses only the Python standard library and integers.
"""

import json
from collections import Counter, defaultdict
from functools import cache, lru_cache
from itertools import combinations, product
from math import comb

N = 19
SCALE = 1 << N
LIMIT = 35 * SCALE
INF = 1000 * SCALE
LEAF = ()
CHERRY = (LEAF, LEAF)


def require(ok):
    if not ok:
        raise ArithmeticError("certificate mismatch")


@cache
def size(t):
    return 1 if not t else sum(map(size, t))


@cache
def full(t):
    return (1 << size(t)) - 1


@cache
def splits(t):
    if not t:
        return ()
    a, b = t
    h = size(a)
    return (
        splits(a)
        + tuple((i << h, j << h) for i, j in splits(b))
        + ((full(a), full(b) << h),)
    )


@lru_cache(maxsize=16384)
def curve(A):
    """Scaled expectations of the absolute shifted signed sum."""
    counts = {0: 1}
    for d in A:
        after = defaultdict(int)
        for s, k in counts.items():
            after[s + d] += k
            after[s - d] += k
        counts = after
    # For integer shifts the first difference changes by twice the
    # mass of the signed sum at the negated shift.
    values = [sum(abs(s) * k for s, k in counts.items())]
    delta = counts.get(0, 0)
    for t in range(sum(A)):
        values.append(values[-1] + delta)
        delta += 2 * counts.get(-t - 1, 0)
    return tuple(x << (N - len(A)) for x in values)


@lru_cache(maxsize=120000)
def mean(A):
    if not A:
        return 0
    if 2 * A[0] >= sum(A):
        return A[0] * SCALE
    return curve(A[1:])[A[0]]


def cheaper(a, b):
    return sum(a) <= sum(b) and all(x <= y for x, y in zip(curve(a), curve(b)))


def retain(values):
    if len(values) == 1:
        return tuple(values)
    kept = []
    for b in sorted(values, key=lambda v: (sum(v), v)):
        if not any(cheaper(a, b) for a in kept):
            kept.append(b)
    return tuple(kept)


def merge(A, B, d):
    return tuple(sorted(A + B + ((d,) if d else ()), reverse=True))


def totals(types):
    r, rr, b, bb, rb = types
    return r + 2 * rr + rb, b + 2 * bb + rb


@cache
def free(types):
    """Profiles from arbitrary trees on contracted color types."""
    r, rr, b, bb, rb = types
    if (r, rr) > (b, bb):
        return free((b, bb, r, rr, rb))
    red, blue = totals(types)
    if red * blue == 0 or sum(types) == 1:
        return ((),)
    out = set()
    best = comb(N, 2) + 1
    for u in product(*(range(x + 1) for x in types)):
        if not any(u):
            continue
        v = tuple(a - b for a, b in zip(types, u))
        if u > v:
            continue
        r, b = totals(u)
        d = abs(r * blue - b * red)
        if d >= best:
            continue
        for A, B in product(free(u), free(v)):
            if (A and A[0] >= best) or (B and B[0] >= best):
                continue
            c = merge(A, B, d)
            out.add(c)
            best = min(best, sum(c))
    return retain(out)


@cache
def fees(r, b, i, j):
    a = r - 2 * i
    c = b - 2 * j
    return tuple(
        z * SCALE + min(map(mean, free((a - z, i, c - z, j, z))))
        for z in range(1 + min(a, c))
    )


@cache
def first(t):
    if not t:
        return (0,)
    if t == CHERRY:
        return (SCALE, SCALE)
    a, b = t
    table = [1000 * SCALE] * (1 + size(t) // 2)
    for i, x in enumerate(first(a)):
        for j, y in enumerate(first(b)):
            for z, fee in enumerate(fees(size(a), size(b), i, j)):
                k = i + j + z
                table[k] = min(table[k], x + y + fee)
    return tuple(table)


# A state is (size, own cherries, whole opposite cherries).
LOW = {(1, 0, 0): 0, (2, 1, 0): SCALE, (2, 1, 1): SCALE}
MOVES = defaultdict(list)
BUDGET = {}
ROOT = {}


def transitions(m, levels):
    for h in range(1, m // 2 + 1):
        for a, b in product(levels[h], levels[m - h]):
            if a > b:
                continue
            for z, f in enumerate(fees(h, m - h, a[2], b[2])):
                w = m, a[1] + b[1], a[2] + b[2] + z
                yield w, a, b, z, f, LOW[a] + LOW[b] + f


def budgets():
    levels = defaultdict(list)
    for w in LOW:
        levels[w[0]].append(w)
    for m in range(3, N + 1):
        for w, _, _, _, _, value in transitions(m, levels):
            if w not in LOW:
                levels[m].append(w)
            LOW[w] = min(LOW.get(w, INF), value)
    for w in levels[N]:
        _, p, k = w
        if LOW[w] <= LIMIT and LOW.get((N, k, p), INF) <= LIMIT:
            BUDGET[w] = LIMIT
    for m in range(N, 2, -1):
        for w, a, b, z, f, value in transitions(m, levels):
            if value > BUDGET.get(w, -1):
                continue
            MOVES[w].append((a, b, z))
            for u, v in ((a, b), (b, a)):
                BUDGET[u] = max(BUDGET.get(u, -1), BUDGET[w] - f - LOW[v])
            if m == N:
                cap = LIMIT - LOW[a] - LOW[b] - z * SCALE
                for key in product(range(a[2] + 1), range(b[2] + 1), range(z + 1)):
                    ROOT[key] = max(ROOT.get(key, -1), cap)
    print("States with budgets", len(BUDGET), flush=True)


def allocations(m, i, x):
    return range(max(0, i - (m - x) // 2), min(i, x // 2) + 1)


@cache
def conditioned(a, b, i, j, z, x, y):
    """Least column fee keeping the opposite root split."""
    if x + y in (0, a + b):
        return fees(a, b, i, j)[z]
    d = abs(x * b - y * a)
    best = INF
    for l, h in product(allocations(a, i, x), allocations(b, j, y)):
        lo = max(0, z - (a - x) + 2 * (i - l), z - (b - y) + 2 * (j - h))
        hi = min(z, x - 2 * l, y - 2 * h)
        for t in range(lo, hi + 1):
            red = (x - 2 * l - t, l, y - 2 * h - t, h, t)
            blue = (
                a - x - 2 * (i - l) - z + t,
                i - l,
                b - y - 2 * (j - h) - z + t,
                j - h,
                z - t,
            )
            for P, Q in product(free(red), free(blue)):
                best = min(best, z * SCALE + mean(merge(P, Q, d)))
    return best


def refinements(w, r):
    _, p, _ = w
    cap = BUDGET[w]
    for a, b, z in MOVES[w]:
        for x in range(max(0, r - b[0]), min(a[0], r) + 1):
            y = r - x
            d = abs(x * b[0] - y * a[0])
            if d * SCALE > ROOT[0, 0, 0]:
                continue
            U, V = profiles(a, x), profiles(b, y)
            if not U or not V:
                continue
            fee = conditioned(a[0], b[0], a[2], b[2], z, x, y)
            if fee + U[0][0] + V[0][0] > cap:
                continue
            for left in U:
                c, (l, h, P) = left
                if fee + c + V[0][0] > cap:
                    break
                for right in V:
                    f, (i, j, Q) = right
                    if fee + c + f > cap:
                        break
                    pr, pb = l + i, h + j
                    budget = ROOT.get((pr, pb, p - pr - pb), -1)
                    if d * SCALE > budget:
                        continue
                    A = merge(P, Q, d)
                    if mean(A) <= budget:
                        yield (pr, pb, A), fee, a, b, x, left, right


@cache
def profiles(w, r):
    """Lower envelopes for the cost and the opposite root coefficients."""
    m, p, k = w
    if r == 0:
        return ((LOW[w], (0, p, ())),)
    if r == m:
        return ((LOW[w], (p, 0, ())),)
    if m == 2:
        return () if k else ((SCALE, (0, 0, ())),)
    out = {}
    for key, fee, _, _, _, left, right in refinements(w, r):
        out[key] = min(out.get(key, INF), fee + left[0] + right[0])
    return nondominated([(c, key) for key, c in out.items()])


def nondominated(r):
    if len(r) < 2:
        return r
    vals = defaultdict(list)
    ans = []
    for c, key in sorted(r, key=lambda z: (z[0], sum(z[1][2]))):
        l, h, A = key
        if any(cheaper(a, A) for a in vals[l, h]):
            continue
        vals[l, h].append(A)
        ans.append((c, key))
    return tuple(ans)


def combine(p, q):
    (a, i), (b, j) = p, q
    return ((a, b), i + (j << size(a)))


def opposite(key):
    p, k, s, r, x, i, j, l, h = key
    return k, p, r, s, x, l, h, i, j


def calc():
    """Join opposite root states, impose both directions and the star inequality."""
    budgets()
    top = defaultdict(list)
    for w in BUDGET:
        if w[0] != N:
            continue
        _, p, k = w
        for r in range(1, N // 2 + 1):
            for (l, h, A), _, a, b, x, L, R in refinements(w, r):
                key = (p, k, a[0], r, x, a[2], b[2], l, h)
                charge = mean(A) + (p - l - h) * SCALE
                top[key].append((charge, sum(A), L[0] + R[0], a, b, L[1][:2], R[1][:2]))
    print("Root records", sum(map(len, top.values())))
    for key, U in top.items():
        p, k, s, r, x, i, j, l, h = key
        opp = opposite(key)
        if key > opp or opp not in top:
            continue
        d = abs(N * x - s * r)
        ca = LIMIT // SCALE - p - k + min(i + j, l + h) + 2 * d
        UU, VV = {}, {}
        for u in U:
            for v in top[opp]:
                if u[0] + v[2] <= LIMIT and v[0] + u[2] <= LIMIT and u[1] + v[1] <= ca:

                    def save(u, v, D):
                        cap = LIMIT - v[0], LIMIT - v[2], ca - v[1]
                        t = u[3:]
                        D[t] = tuple(map(max, cap, D.get(t, cap)))

                    save(u, v, UU)
                    save(v, u, VV)
        if UU:
            yield key, ca, UU, VV


@cache
def moves(w, r, l, h):
    return tuple(
        (fee, a, b, x, L, R)
        for (ll, hh, A), fee, a, b, x, L, R in refinements(w, r)
        if (l, h) == (ll, hh)
    )


@lru_cache(maxsize=100000)
def recover(w, r, l, h, lim, ext, bound, total):
    """Recover actual colored trees, including nonminimal realizations."""
    if w[0] <= 2:
        return (((LEAF if w[0] == 1 else CHERRY, (1 << r) - 1), (), LOW[w]),)
    ret = {}
    for fee, a, b, x, L, R in moves(w, r, l, h):
        if fee + L[0] + R[0] > lim:
            continue

        for tree, A, f in both(a, b, x, r - x, L, R, lim - fee, ext, bound, total):
            ret[tree, A] = min(ret.get((tree, A), INF), fee + f)
    return tuple((t, A, f) for (t, A), f in ret.items())


def both(a, b, x, y, L, R, lim, ext, bound, total, root=False):
    """Rebuild both children using the sibling envelopes, then recheck jointly."""
    d = abs(x * b[0] - y * a[0])
    e = merge(ext, (), d)
    t = total - d
    P, Q = L[1][2], R[1][2]
    if sum(P) + sum(Q) > t or mean(merge(e, P + Q, 0)) > bound:
        return
    left = recover(a, x, *L[1][:2], lim - R[0], merge(e, Q, 0), bound, t - sum(Q))
    right = recover(b, y, *R[1][:2], lim - L[0], merge(e, P, 0), bound, t - sum(P))
    for p, A, c in left:
        for q, B, f in right:
            if c + f > lim or sum(A) + sum(B) > t:
                continue
            H = merge(A, B, d)
            if mean(merge(ext, H, 0)) > bound:
                continue
            v = combine(p, q) if root or a[0] < b[0] or p <= q else combine(q, p)
            yield v, H, c + f


def material(key, D):
    p, k, s, r, x, i, j, l, h = key
    out = {}
    z = (p - l - h) * SCALE
    for (a, b, lL, lR), (lim, bound, total) in D.items():
        for L in profiles(a, x):
            if L[1][:2] != lL:
                continue
            for R in profiles(b, r - x):
                if R[1][:2] != lR or L[0] + R[0] > lim:
                    continue
                for tree, A, c in both(
                    a, b, x, r - x, L, R, lim, (), bound - z, total, True
                ):
                    out[tree] = (
                        mean(A) + z,
                        sum(A),
                        min(out.get(tree, (0, 0, INF))[2], c),
                    )
    return out


def gen():
    """All surviving pairs of colored trees with exact opposite root fees."""
    n = 0
    for key, ca, U, V in calc():
        a = material(key, U)
        b = material(opposite(key), V)
        for x, (f, t, c) in a.items():
            for y, (g, v, u) in b.items():
                if (
                    f + u <= LIMIT
                    and g + c <= LIMIT
                    and t + v <= ca
                    and (key != opposite(key) or x <= y)
                ):
                    n += 1
                    yield x, y, f, g
    print("Colored pairs", n)


# Projected tree IDs 0,1,2 represent empty, singleton and original cherry.
# The unmarked tree (1,1) has a different ID from a surviving original cherry.
children = [(), (), (1, 1)]
weight = [0, 1, 2]
marked = [0, 0, 1]


@cache
def join(i, j):
    if i > j:
        return join(j, i)
    if not i:
        return j
    children.append((i, j))
    weight.append(weight[i] + weight[j])
    marked.append(marked[i] + marked[j])
    return len(children) - 1


@cache
def project(t, mask):
    if size(t) <= 2:
        return mask.bit_count()
    a, b = t
    return join(project(a, mask & full(a)), project(b, mask >> size(a)))


@cache
def cut(t, r):
    """Two projected trees and an undominated coefficient list for a split."""
    if r == 0:
        return ((0, t, ()),)
    if r == weight[t]:
        return ((t, 0, ()),)
    if t == 2:
        return ((1, 1, ()),)
    u, v = children[t]
    vals = defaultdict(set)
    for a in range(max(0, r - weight[v]), min(r, weight[u]) + 1):
        b = r - a
        if u == v and a > b:
            continue
        d = abs(a * weight[t] - weight[u] * r)
        for (p, q, A), (s, h, B) in product(cut(u, a), cut(v, b)):
            vals[join(p, s), join(q, h)].add(merge(A, B, d))
    return tuple((p, q, A) for (p, q), ls in vals.items() for A in retain(ls))


@cache
def sub(t, m):
    a, b = t
    return (a, m & full(a)), (b, m >> size(a))


@cache
def proj(t, m, r):
    ((a, x), (b, y)) = sub(t, m)
    if not r:
        x ^= full(a)
        y ^= full(b)
    return project(a, x), project(b, y)


@lru_cache(maxsize=250000)
def direct(t, m, u, v, cap):
    """Directional minimum with the other root split fixed, or a value above cap if infeasible."""
    require(weight[u] == m.bit_count() and weight[u] + weight[v] == size(t))
    if size(t) <= 2:
        return (size(t) - 1) * SCALE
    if u > v:
        return direct(t, m ^ full(t), v, u, cap)
    (a, x), (b, y) = sub(t, m)
    l = x.bit_count()
    h = y.bit_count()
    d = abs(l * size(b) - h * size(a))
    best = INF
    ma = first(a)
    mb = first(b)
    z0 = marked[u] + marked[v]
    for (i, j, A), (p, q, B) in product(cut(u, l), cut(v, size(a) - l)):
        ii = marked[i] + marked[p]
        jj = marked[j] + marked[q]
        z = (z0 - ii - jj) * SCALE
        allowed = min(cap, best - 1) - z
        if ma[ii] + mb[jj] + d * SCALE > allowed:
            continue
        fee = mean(merge(A, B, d))
        allowed -= fee
        if ma[ii] + mb[jj] > allowed:
            continue
        L = direct(a, x, i, p, allowed - mb[jj])
        if L + mb[jj] > allowed:
            continue
        R = direct(b, y, j, q, allowed - L)
        if L + R <= allowed:
            best = L + R + fee + z
    return best


def valid(x, y, g):
    a, b = sub(*x)
    i, p = proj(*y, 1)
    j, q = proj(*y, 0)
    cap = LIMIT - g
    lb = first(b[0])[marked[j] + marked[q]]
    l = direct(*a, i, p, cap - lb)
    if l + lb > cap:
        return False
    return direct(*b, j, q, cap - l) <= cap - l


def remaining():

    n = k = 0
    out = []
    for x, y, f, g in gen():
        n += 1
        if not valid(x, y, g):
            continue
        k += 1
        if not valid(y, x, f):
            continue
        out.append((x, y, f, g))

    print("Directional tests", n, k, len(out), flush=True)
    return out


def detail(x, y, g):
    a, b = sub(*x)
    i, p = proj(*y, 1)
    j, q = proj(*y, 0)
    cap = LIMIT - g
    lb = first(b[0])[marked[j] + marked[q]]
    l = direct(*a, i, p, cap - lb)
    r = direct(*b, j, q, cap - l)
    return (a, i, p, l), (b, j, q, r), cap - l - r


@cache
def rows(t):
    q = splits(t)
    return tuple((a, b) for a, b in q if (a | b).bit_count() > 2), tuple(
        a | b for a, b in q if (a | b).bit_count() == 2
    )


def column(t, w, j):
    rr, cc = rows(t)
    k = w ^ j
    A = tuple(
        (l & j).bit_count() * (r & k).bit_count()
        - (r & j).bit_count() * (l & k).bit_count()
        for l, r in rr
    )
    z = sum(bool(l & j and l & k) for l in cc)
    charge = z * SCALE + mean(tuple(sorted((abs(a) for a in A if a), reverse=True)))
    return A, charge, z


@cache
def choose(w, n):
    """All n-subsets of the available labels, with no symmetry pruning."""
    pool = tuple(1 << i for i in range(N) if (w >> i) & 1)
    return tuple(map(sum, combinations(pool, n)))


@lru_cache(maxsize=350)
def options(t, w, u, m):
    a, b = sub(u, m)
    r = full(t[0])
    P = choose(w & r, a[1].bit_count())
    Q = choose(w & ~r, size(a[0]) - a[1].bit_count())
    h = size(t[0])
    index = {}
    for i in P:
        j = i ^ (w & r)
        index[i] = (project(t[0], i), project(t[0], j))
    out = []
    for s in Q:
        d = project(t[1], s >> h)
        e = project(t[1], (s ^ w) >> h)
        for i in P:
            k = i + s
            p, q = index[i]
            A, f, z = column(t, w, k)
            out.append(
                (
                    f
                    + first(a[0])[marked[p] + marked[d]]
                    + first(b[0])[marked[q] + marked[e]],
                    k,
                    A,
                    f,
                    z,
                    p,
                    d,
                    q,
                    e,
                )
            )
    return tuple(sorted(out))


@lru_cache(maxsize=10000)
def test(t, w, u, m, cap):
    """Every split of these labels consistent with the directional budget."""
    a, b = sub(u, m)
    res = []
    for c, k, A, f, z, p, d, q, e in options(t, w, u, m):
        if c > cap:
            break
        l = direct(*a, p, d, cap - f - first(b[0])[marked[q] + marked[e]])
        if l > cap:
            continue
        r = direct(*b, q, e, cap - f - l)
        if f + l + r <= cap:
            res.append((f + l + r, k, A, z, l, r))
    return res


def frontier(X, Y, f):
    t, m = X
    (a, ap, aq, l), (b, bp, bq, r), slack = detail(Y, X, f)
    rest = [(b, full(t) ^ m, r), (a, m, l)]
    rest = [z for z in rest if size(z[0][0]) > 2]
    return rest, slack


def sign_extensions(A, B):
    return tuple(map(sum, zip(A, B))), tuple(a - b for a, b in zip(A, B))


def margins(t, m):
    (a, x), (b, y) = sub(t, m)
    p = size(a) * size(b) % 2
    d = abs(x.bit_count() * size(b) - y.bit_count() * size(a))
    return p, max(d, p)


@cache
def reserve(t, m):
    if not t:
        return 0, 0
    P, Q = map(lambda s: reserve(*s), sub(t, m))
    return tuple(a + b + c for a, b, c in zip(P, Q, margins(t, m)))


def start_search(x, y, f):
    t, m = x
    A, g, z = column(t, full(t), m)
    require(f == g)
    rest, slack = frontier(x, y, f)
    ps, rs = reserve(*y)
    p, r = margins(*y)
    return t, tuple(rest), slack, (A,), z, ps - p, rs - r


def branch(t, rest, slack, S, z, ps, rs):
    """Assign another column and check each sign sum with two reserve bounds."""
    (u, h), w, v = rest[0]
    a, b = sub(u, h)
    p0, r0 = margins(u, h)
    ps -= p0
    rs -= r0
    for cost, k, A, s, l, r in test(t, w, u, h, v + slack):
        sc = z + s
        SS = []
        # Retain one representative modulo simultaneous negation.
        for B in S:
            for C in sign_extensions(A, B):
                e = sum(map(abs, C))
                if (
                    e + sc + ps > LIMIT // SCALE
                    or e - abs(C[-1]) + rs + sc > LIMIT // SCALE
                ):
                    break
                SS.append(C)
            else:
                continue
            break
        else:
            q = list(rest[1:])
            if size(a[0]) > 2:
                q.append((a, k, l))
            if size(b[0]) > 2:
                q.append((b, w ^ k, r))
            q.sort(key=lambda a: -size(a[0][0]))
            yield t, tuple(q), v + slack - cost, SS, sc, ps, rs


depth = Counter()


def visit(data):
    depth[len(data[3])] += 1
    if not data[1]:
        raise ArithmeticError("a matching reached the terminal test")
    for z in branch(*data):
        visit(z)


def checkall(out):
    for k, (x, y, f, g) in enumerate(out):
        if size(y[0][0]) < size(x[0][0]):
            x, y, f, g = y, x, g, f
        A = list(branch(*start_search(x, y, f)))
        if not A:
            continue
        B = list(branch(*start_search(y, x, g)))
        for z in min([A, B], key=len):
            visit(z)
    print(
        "Search counts by number of assigned columns",
        {i.bit_length(): depth[i] for i in sorted(depth)},
    )


# t-choudhury, biology PR 130, using PR 95. Equal labels are matched.
LEFT = (
    ((6, (12, 11)), ((16, 9), 10)),
    (((14, (17, 3)), (0, (1, 2))), ((15, (13, (4, 18))), ((5, 7), 8))),
)
RIGHT = (
    ((((6, 13), 2), (3, (10, 8))), ((7, ((11, 18), 14)), ((0, 9), 15))),
    ((4, (16, 17)), ((5, 12), 1)),
)


def newick(t):
    if type(t) is int:
        return str(t)
    return "(" + newick(t[0]) + "," + newick(t[1]) + ")"


def witness():
    def tree(t, records):
        if type(t) is int:
            return {t}
        a, b = tree(t[0], records), tree(t[1], records)
        require(a.isdisjoint(b))
        records.append((a, b))
        return a | b

    X, Y = [], []
    require(tree(LEFT, X) == tree(RIGHT, Y) == set(range(N)))
    require(len(X) == len(Y) == N - 1)
    M = [
        [len(a & c) * len(b & d) - len(a & d) * len(b & c) for c, d in Y] for a, b in X
    ]

    # Visit all 2^17 left layouts up to reversal. Keep the last sign positive.
    def score(matrix):
        current = list(map(sum, zip(*matrix)))
        best = sum(map(abs, current))
        for i in range(1, 1 << (N - 2)):
            j = (i & -i).bit_length() - 1
            step = 2 if (i >> (j + 1)) & 1 else -2
            for h, w in enumerate(matrix[j]):
                current[h] += step * w
            best = max(best, sum(map(abs, current)))
        return best

    G = score(M)
    require(G == score(list(zip(*M))) == 37)
    print("Left", newick(LEFT) + ";")
    print("Right", newick(RIGHT) + ";")
    print("Matching by equal labels", list(range(N)))
    print("Witness agreement", G)
    return (comb(N, 2) - G) // 2


def main():
    answer = witness()
    require(answer == 67 and comb(N, 2) - 2 * (answer + 1) == LIMIT // SCALE)
    survivors = remaining()
    checkall(survivors)
    print(json.dumps({"interval": [str(answer)] * 2}))


if __name__ == "__main__":
    main()
