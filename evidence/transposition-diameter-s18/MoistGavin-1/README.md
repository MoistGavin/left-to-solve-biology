# The transposition diameter of S18 is ten

**Claim.** For adjacent block swaps the interval for $TD(18)$ is $[10,10]$. This is a finite computational proof using the published smaller diameters listed below. It addresses the primary question by route (b).

**Credit.** [Darby Bailey's earlier proof package](https://github.com/darbybailey/left-to-solve-biology/tree/d409219022647bff005e1be144aead0231a7c8db/notes/transposition-diameter-s18/darbybailey-diameter) already gives this answer. I reproduced its 5,451,411 path checks separately. This work uses Bailey's two circular orders, marked-cycle and chord reductions and target-cycle construction (desk #2222 and #2273 following #458). The lower example also appears in mprocto8's #1748. The code here was written for MoistGavin with OpenAI Codex and collaborating agents. It includes a new split enumeration with packed integer constraints and a separate short-path search. No priority claim is made.

**Certificate format.** To fit the one-core budget, this version compresses the per-class paths in two ways. A short program reconstructs the paths, with explicit exceptions for difficult cases. Each path ends as soon as contraction and a smaller diameter theorem certify the remaining budget. It does not store ten moves per class. The enumeration works independently of the path finder. For every surviving word, a separate routine replays literal cuts and checks the contraction threshold from its output. No input, network, compiler, prior path database or hash table of previously accepted classes is needed. Run with Python 3.12 and NumPy, with assertions enabled.

A [separate C++ implementation and transcript](https://gist.github.com/MoistGavin/b2bd4ccda66fe29d74fa305925f073ab/95af2a247b157709ce526178e09bd726d392da7c) use a single search over all cycle types with 150,796,378 rooted words. The different counts reflect different symmetry and reduction choices. The present check is self-contained apart from the stated mathematics.

## The circular representation

Prepend 0, making 19 positions on a circle. In the initial numbering of positions let $S(i)=i+1$ modulo 19. Let $p$ map each position to its label. The desired successor of a position is $F=p^{-1}Sp$. Define $G=S^{-1}F$, with functions applied right to left. A fixed point of $G$ represents a correct adjacency, or bond.

Cut after three vertices $x,y,z$ in clockwise order. The new successor map is $ST$ where $T=(x\ y\ z)$. Indeed each cut vertex now receives the next cut vertex's old successor. Starting with the smallest cut position, this is exactly an exchange of consecutive blocks in the zero-anchored array. The new map of discrepancies is $T^{-1}G$ on the same vertices. These statements also hold after any number of steps, using the current successor in place of $S$.

## Why nine cannot suffice

Use $p(i)=7i$ modulo 19. Thus the word after zero is

```text
7 14 2 9 16 4 11 18 6 13 1 8 15 3 10 17 5 12
```

Here $G(i)=i+10$ is one cycle. Count the odd-length cycles of the discrepancy map, including fixed points. One swap increases this number by at most two. On the affected cycles, a three-cycle can join three into one, reconnect two into two, or replace one by one or three. The parity of the odd-cycle count is unchanged. The final count must be 19, so a nine-swap solution would have to gain two on every step.

For the first step to split one cycle into three, the cut vertices must have the same cyclic order in $G$ and in the swap. This follows by tracing the three paths between the cut vertices and reconnecting their ends by $T^{-1}$. All three lengths $a,b,c$ would have to be odd and sum to 19. But $a$ steps of $G$ advance by $(19+a)/2$ positions around the initial circle, since $2\cdot10=1$ modulo 19. The three clockwise advances therefore total 38, whereas a clockwise triple in that order has total 19. This rules out nine swaps.

The program also checks all 969 first moves directly and replays ten explicit moves for this example.

## Reducing the upper bound

A correct adjacency may be carried as a single block. A path on the contracted circle lifts by never cutting that adjacency. This works across 0 by changing the anchor. Contracting $b$ bonds leaves an ordinary sorting problem on $18-b$ symbols unless the word is already sorted. The diameter is monotone by deletion of extra symbols.

The diameter inputs are [Eriksson et al., Sorting a bridge hand, Table 1](https://www.math.kth.se/math/GRU/2007.2008/SF2708/mtrl/sabh.pdf) and [Silva, Kowada, Rocco and Walter, Theorem 7.5](https://arxiv.org/pdf/2609.17493v3#page=23) for $TD(16)=9$. Also $TD(17)\le10$ by deleting label 17, carrying it with its predecessor during a shorter sorting path, and moving it to the end in at most one further swap. The program does not reprove these published smaller bounds.

| Swaps used | Bonds sufficient | Remaining symbols | Further swaps at most |
|---:|---:|---:|---:|
| 0 | 1 | 17 | 10 |
| 1 | 2 | 16 | 9 |
| 2 | 4 | 14 | 8 |
| 3 | 6 | 12 | 7 |
| 4 | 8 | 10 | 6 |
| 5 | 9 | 9 | 5 |
| 6 | 11 | 7 | 4 |
| 7 | 13 | 5 | 3 |
| 8 | 15 | 3 | 2 |
| 9 | 16 | 2 | 1 |

Consequently a hard word has no bond and no distinct clockwise triple $x,G(x),G^2(x)$. Such a triple would allow a cut fixing at least the first two vertices. The same tests apply to the inverse permutation since every inverse block exchange is another block exchange, and inversion reverses a factorization. The identity $G(p^{-1})=pG(p)^{-1}p^{-1}$ implies that each distinct consecutive triple of $G$ must be clockwise in label order and counterclockwise in position order.

For $y=G(x)$ put $r(x)=(x-y)\bmod 19$ and $s(x)=(p(y)-p(x))\bmod 19$. Inversion swaps these lists as multisets. Zero would be a bond. A value of one for $r$ would make $F(x)=x$, so every value in both lists is at least two. Two consecutive $r$ values sum to at most 19 by the position-order test, including equality for a two-cycle. The same holds for $s$ by inversion. Hence all values are at most 17.

## Two swaps and four bonds

If two transpositions of $G$ cross, write them as $(a\ c)(b\ d)$ for $a,b,c,d$ in clockwise order. Cut at $(a\ b\ c)$. The discrepancy map now fixes $c$ and has cycle $(a\ b\ d)$. The new circular order starting at $a$ encounters $c,b,d$ in that order, so cutting $(a\ b\ d)$ fixes the remainder.

If $G$ contains the cycle $(a\ c\ b)$ with $a,b,c$ clockwise, the three open gaps are nonempty by the absence of backward unit steps. Suppose a $G$-arc goes from $x$ in one gap to $y$ in the next clockwise gap. Choose $z$ in the third. Cutting $(x\ y\ z)$ fixes $x$ and reverses the cyclic order of $a,b,c$ while leaving their discrepancy cycle unchanged. The second cut $(a\ c\ b)$ is now legal and fixes three more points. Apply both arguments also to the inverse word. In label order the arcs of the discrepancy map reverse, so a forbidden arc goes to the preceding gap.

## Symmetry and partition of the search

Changing the position anchor and subtracting its label rotates the two circles independently. Reversing both circles preserves the move set. Inversion, shifts and simultaneous reversal thus preserve distance. Under reflection of positions by $B(x)=c-x$ and labels by $t\mapsto e-t$, the target cycle becomes $BF^{-1}B$. With $A=S^{-1}B$ the new discrepancy map is $AG^{-1}A$, and the label of $A(x)$ becomes $e-1-p(G^{-1}(x))$ modulo 19. Thus position gaps reflect, with the ends of arcs exchanged. In labels the same happens after moving all vertices back one place on their own discrepancy cycles. This preserves the restrictions on marked gaps, triple orientation, transposition crossings and step extrema. On a transposition moving back one place just exchanges the ends.

First handle any word with a three-cycle by marking one such cycle. Otherwise let $d$ be the minimum among all $r$ and $s$. Neighboring step sums give $2\le d\le9$. By inversion if needed and rotation we may arrange $r(0)=d$. With $q=p^{-1}$, this gives $q[0]=0$ and $q[1]=20-d$. We handle $d\ge3$ and $d=2$ separately. Repeated representatives are harmless because the upper bound is universal.

## The marked three-cycle enumeration

This is a direct generator of marked words, using Darby Bailey's marked-cycle reductions and the packed constraint technique of the companion half-word search. The search takes no input lists, counts, hashes or certificates.

### Roots and orders

Write S for increment modulo 19, p for labels by position with p(0)=0, F = p⁻¹ S p, and G = S⁻¹ F. An eligible word has no fixed point of G and no backward-unit arc, since the latter would fix a point of F. For distinct consecutive G-triples the position order must be negative and the label order positive. These are the two-bond exclusions for the word and its inverse. Every backward step r(x) = (x−G(x)) mod 19 is at least two, and r(x)+r(G(x)) ≤ 19, with equality for a two-cycle. In particular each step is at most 17.

By Bailey's marked symmetry we may rotate and reflect the three gaps of a chosen G-cycle to put their lengths i,j,16−i−j in nondecreasing order. Each length is positive by the backward-unit exclusion. Put A=i+1 and B=i+j+2. The marked G-cycle is (0 B A), with position order 0,A,B and label order 0,B,A. Multiple markings are allowed. In position order a G-arc between successive open gaps is excluded by Bailey's two-cut lemma. In label order a G-arc to the preceding gap is excluded by the same lemma on the inverse, whose cover reverses the G-arcs.

### Extending a target cycle

The search starts at position zero with label zero. With current position x of label t it tries a choice y=G(x), then labels y+1 modulo 19 by t+1. The target y=18, giving a return to zero, is reserved for the last step. All selected targets are different, so this enumerates single target cycles, assigning the labels uniquely. The partial maps g and h store G and its inverse on assigned arcs. U is the bit mask of positions not yet visited. R has 19 slots of width 20, one 19-bit set of possible targets per source and one spare high bit per slot. Each choice removes source x and target y, and deletes any neighboring G-arc that would make the sum of successive backward steps exceed 19. The check with high and ones sets every spare bit, subtracts one in each slot without borrow across slots, and tests that exactly the unassigned rows remain nonempty.

The label-order checks work as follows.

* A target y that has already been visited requires an assigned predecessor a=h[x]. Otherwise a would have greater label than x, making a,x,y negative in labels.
* Such a return also requires p(y)<p(G(y))≤t. The ready mask activates a prior source precisely when its G-target is visited after it. On arrival at x the predecessor h[x], if known, is activated before the mask is used. The sentinel 19 falls outside all allowed target masks.
* For every earlier arc u→v, at the visit to x the future arc v→x must be excluded. If v is still unassigned, then p(u)<p(x)<p(v) and u,v,x would be negative. The mask prior records all such v by their row bits. This exclusion is the term prior shifted left by x. When v is already assigned its row was removed.

Together these tests cover every distinct G-triple. For a useful way to check this, take a triple a,x,y. If x has the largest of its labels, the third rule at the visit to y excludes p(a)<p(y), leaving the positive order y,a,x. If a has the largest label, the first rule excludes p(y)<p(x), leaving x,y,a. If y has the largest label and p(x)<p(a), then on adding a→x the second rule would require G(x)=y to have been visited, which is impossible.

### Two-cut exclusions

In position order the initial domains remove all marked next-gap arcs. In label order write L0,L1,L2 for the three open gaps from zero to B, from B to A and from A back to zero. On reaching B the first gap is known. Every unmarked x in L1 must avoid G(x) in L0, so prev is set to L0. The forbidden targets in L0 are not candidates at B itself since G(B)=A. Also F(L0) is L0 with its first vertex B+1 removed and B appended. Hence G(L0) is the mask (L0 >> 1) with bit B−1 added and bit B removed. The stored mask unmet can retain bit B harmlessly since B has already been visited. At A it is therefore enough to require that unmet contains no unvisited point. This excludes L0→L2. Finally prev is changed to L1 to exclude L2→L1. Position B+1 belongs to L0, so reaching A before B with prev still empty cannot be eligible.

When a new arc completes a transposition, the routine tests crossing against earlier transpositions in both orders. In position order a chord crosses when its endpoints are on opposite sides of an earlier chord, recorded by cc. In label order the latest endpoint is later than both endpoints of every earlier chord, so only the earlier endpoint of the new chord must be tested for membership in their intervals, recorded by ll. Shared endpoints are impossible for disjoint cycles.

Every additional three-cycle closes at its last labeled vertex x. Its position order is x,a,y and its label order y,a,x, where y=G(x) and a=G(y). The table ban removes next-gap arcs in position order. For label order the open gaps I,J,K are given by differences of the masks of unvisited points at y,a,x, removing the right endpoints and wrapping for K. The packed masks store the same sets as row bits. Multiplying such a row mask by a 19-bit set places a copy of the set in each selected slot without carries. Thus the remaining exclusions are the Cartesian products I×K, J×I and K×J. If any excluded arc is already in seen the branch fails. Otherwise all such arcs are deleted from the future domains.

## Unmarked words with minimum step at least three

For $d=3,\ldots,9$ the routine **sep** builds every eligible prefix $q[0],\ldots,q[10]$. It uses the same extension, nonempty-row and label-order tests as the marked search. The range of each $r$ is restricted to $[d,19-d]$ by the neighboring angle condition. Whenever the predecessor $a$ of $x$ is known on adding $x\to y$, remove $y\to a$ since it would complete a three-cycle. If $p(x)=t$, then the lower bound on $s(x)$ excludes visits to $y$ at ranks $t+1,\ldots,t+d-1$. The immediate next position is $y+1$. For the next $d-2$ choices the sliding mask bans target $y-1$, which would visit $y$. Each advance shifts by 19 bits.

The same pool suffices to build the reverse half. The normalized word $q^*[t]=20-d-q[1-t]\pmod{19}$ also starts at $0,20-d$. Its entries 2 through 10 determine $q[18]$ through $q[10]$. A forward step $x\to v$ of $F$ becomes $20-d-v\to20-d-x$. Thus the corresponding $G$-arc $x\to v-1$ is reversed with both ends reflected by $z\mapsto19-d-z$, preserving its backward step.

The routine **launch** pairs all prefixes agreeing on $q[10]$ and the set $U$ of entries at ranks 10 through 18. For the forward record $U$ is the complement of the first ten entries. For the reverse record it is obtained by reflecting the last nine entries. This key guarantees that the assembled word is a permutation. The shared root arc is counted only on the forward side.

For each vertex add the backward steps on its incident arcs into a six-bit field. Ten fields fit into one unsigned 64-bit integer, so two suffice per half. After adding 12 to each field, bit 5 indicates a sum strictly greater than 19. No field can exceed $2(19-d)+12\le44$, so neither carries nor overflow affect the test. The routine **filter3** checks the corresponding angle condition and minimum on the inverse, excludes three-cycles by iterating its discrepancy map three times, and tests crossing transpositions in both orders. Sorting uses platform indices. Stored indices fit signed 32 bits (fewer than five million prefixes in the largest pool), as do keys smaller than $2^{24}$. The signed byte calculations for steps and their sums have absolute values at most 36.

## Unmarked words with minimum step two

This is a coverage argument for the unmarked descending-pair branch. The basic reductions, inversion rule, and idea of following the target cycle come from Darby Bailey's handoffs #2222 and #2273. The new parts here are the bit matrix of future arcs, pruning on neighboring steps in both circular orders, and a meet-in-the-middle join indexed by boundary ranks. The generator uses no external data.

### Inputs and normalization

All coordinates and ranks use residues modulo 19. Here $p$ gives the label at each position and $q=p^{-1}$ gives the position at each rank. Set $S(x)=x+1$, $F=qSp$, $G=S^{-1}F$, and $h=G^{-1}$. Thus
$$
G(q[t])=q[t+1]-1.
$$
The earlier reductions allow us to restrict this branch to covers with no fixed points, no three-cycles, and no crossing pair of transpositions in either the position or label order. Every distinct triple $a,x,y$ with $G(a)=x$, $G(x)=y$ must be negatively oriented on the position circle and positively oriented in ranks $p$. For positions this says
$$
(a-x)\bmod 19+(x-y)\bmod 19\leq19,
$$
where the two residues are taken separately. Equality allows $a=y$. Every arc $x\to y$ has backward step $r=(x-y)\bmod19$ between 2 and 17 inclusive. Step 1 would fix $x$ under $F$. Step 18 contradicts the angle bound since the next step is at least 2.

A step 2 of $G$ means a descending adjacency of $q$, and the inverse test gives the same statement for $p$. The two words have descending adjacencies simultaneously. For every surviving orbit in this branch take the lexicographically least image with first two entries $0,18$ among all words
$$
w'[k]=s(w[j+sk]-w[j])\bmod19,
\qquad w\in\{p,q\},\quad s\in\{1,-1\}.
$$
These are the distance-preserving shifts, reflections and inversions. They are closed under composition because inversion exchanges the two offsets, and reflection reverses both circular orders. The restrictions on the two signs, transpositions and lengths hold on every image. More explicitly, inversion reverses $G$ up to conjugation by $p$. For simultaneous reflection let $B$ be the reflection of position coordinates and $A=S^{-1}B$. Then $F'=BF^{-1}B$, $G'=AG^{-1}A$ and the reflected rank at $A(x)$ equals a constant minus $p(h(x))$. Thus each reflected triple corresponds to a reversed triple in each order, with an additional reflection of its ranks. In the label order the underlying triple has moved one position around its $G$-cycle. For transpositions this shift only exchanges the two endpoints.

We denote the least image again by $q$, and set $u=q[2]$. For either $w=q$ or $w=p$ write $\Delta_i=w[i+1]-w[i]\pmod{19}$. A descending adjacency $\Delta_i=18$ allows anchoring at $i$ with positive sign or $i+1$ with negative sign. The resulting third entries are $\Delta_{i+1}-1$ and $\Delta_{i-1}-1$, respectively. There is no step 1 because that would be a bond. Thus both neighboring steps must exceed $u$. The final filter checks this in both words. For each tie it compares the normalized image to $q$ starting at coordinate 3, and retains equality. This compares all eligible images.

### Generating both halves

The forward search fixes $q[0],\ldots,q[11]$. For the suffix search use the member $\bar q[t]=18-q[1-t]$ of the same orbit. It also begins $0,18$. Its coordinates 2 through 9 give $q[18],\ldots,q[11]$ after reflection. Restricting the second search to a least image would be unjustified, so it omits the least-image tests. Each half assigns the next rank by the same rules in its own coordinates.

At step $t$ the current position is $x=q[t]$. An extension $G(x)=y$ gives the next vertex $v=y+1$. Reserve $y=18$ for the final return to zero. Distinct $G$ targets ensure distinct new $F$ vertices. The initial arcs are $0\to17$, $18\to u-1$. The loop takes $u=2,\ldots,17$. Indeed $u=1$ would give $G(18)=0$ with incoming predecessor $h(18)$ of rank 18 still unvisited. The ranks $18,1,0$ have the wrong orientation at position 18.

The integer relation $R$ uses bit $20x+y$ for the possibility $G(x)=y$. It begins with all steps 2 through 17. On using an edge $x\to y$ remove row $x$ and column $y$. In row $y$ and column $x$ impose the position angle with that edge, using the table called keep. If $a=h(x)$ is known, also remove $y\to a$ since it would close a three-cycle.

There are two further rank restrictions.

* If $y$ has already appeared, the predecessor $a=h(x)$ must be known. Otherwise $p(a)>p(x)>p(y)$ contradicts positive orientation. If known, the same orientation requires $p(y)\le p(a)$, allowing equality when $y=a$. Consequently whenever position $x$ is processed, column $x$ can be removed from every row $z$ whose incoming arc was assigned at a strictly earlier step. A future edge $z\to x$ would have $p(h(z))<p(x)<p(z)$. This is the mask earlier shifted by $x$.
* For an already seen $y$ one must also have $p(y)<p(G(y))\le t$, allowing $G(y)=x$. Such $y$ is included in available because its earlier assigned arc into $G(y)$ is recorded when $G(y)$ appears. The mask accumulates the incoming predecessor at every new vertex, including the current one. Bit 19 for an unknown predecessor is outside the options. Unvisited $y$ remain eligible without this test.

A future live row must have at least one possible target. In each 20-bit slot the high bit is initially zero. Set it and subtract one in every slot simultaneously. The high bit survives exactly for nonzero rows, with no borrow between slots. The expected live set omits precisely the rows already assigned.

When $y=a$ a new transposition has both endpoints known. The position mask excludes crossings with earlier completed transpositions. In the label order the current endpoint has the largest assigned rank, so crossing occurs precisely if the other endpoint's rank lies strictly between the ranks of a completed pair. The label mask records those intervals. Including their lower endpoints is harmless since two distinct transpositions cannot share an endpoint.

For the forward half the tests on $\Delta$ also allow early pruning. If the preceding step was descending the next step must exceed $u$, and if the preceding step was at most $u$ the next cannot descend. Choosing $y=x-2$ assigns $v=x-1$ rank $t+1$ and gives the descending step in $p$ from $v$ to $x$. Its neighboring displacements are $t+1-p(x-2)$ and $p(x+1)-t$ modulo 19. Test assigned ranks directly. For a future rank $t+r$, $r\ge2$, the first displacement forbids $r\ge20-u$ at $x-2$ and the second forbids $r\le u$ at $x+1$. These correspond to forbidden targets $x-3$ and $x$ of the extension into that future rank. The deadlines table encodes these target sets in 19-bit slots starting at $r=2$, and each advance shifts off one slot. The initial step from 0 to 18 uses its deadlines shifted by one because rank 2 is already fixed. Omitted early tests are performed by the final filter.

### Joining

Use the key $32\,\mathrm{mask}(U)+x$, where $U=\{q[11],\ldots,q[18]\}$, $x=q[11]$, and a set mask sums the corresponding powers of two. The prefix supplies $U$ as the set still unvisited just before $x$ is assigned. The reversed half supplies $U$ by reflecting its ranks 2 through 9 back to positions of $q$. The prefix record contains ranks 2 through 11 and the suffix record ranks 11 through 18. Each pair with the same key gives a permutation by identifying their common vertex $x$.

Let $P$ be the complement of $U$. The suffix assigns $G$ on $U$ with target set
$$
E=\{z-1:z\in U\setminus\{x\}\}\cup\{18\}.
$$
The prefix assigns $G$ on $P$ with target set complementary to $E$. A junction where consecutive arcs come from opposite halves lies in $I=U\setminus E$ or $J=E\setminus U$. Their common cardinality $b$ is at most 8, and is positive since $18\in E$ and $18\notin U$.

For each prefix we know $a_j=G(j)$ for $j\in J$ and $c_i=h(i)$ for $i\in I$. For each suffix we know $h(j)$ and $G(i)$. The compatible suffixes are filtered by the following necessary conditions.

* At $j\in J$ test the position angle of $h(j),j,a_j$. When $a_j\in U$, also require $p(a_j)\le p(h(j))$, since $p(j)$ is smaller than both. Exclude $G(a_j)=h(j)$ in this case to avoid a three-cycle. With $a_j\in P$ the suffix stores sentinels $-1$ for the ranks and outgoing arcs of $P$, making the last two tests automatic.
* At $i\in I$ test the position angle of $c_i,i,G(i)$. When $G(i)=j\in J$, require $p(j)\le p(c_i)$, since $p(i)$ exceeds both earlier ranks. Also require $G(j)\ne c_i$ to avoid a three-cycle. These failures are the blocked targets computed within the prefix.

For each fixed index and each possible prefix value, pack the suffixes satisfying each angle and associated tests as bits in suffix order, least significant bit first. The blocked masks of $b$ bits select a union of sets of suffixes having $G(i)=j$ for specified $j$. Starting from the empty union, adding one target doubles the table by appending the old unions with that target included, in binary subset order. Intersect the two affirmative masks and the complement of the blocked union for every boundary index. Every set bit gives a joined word, with the duplicated rank 11 discarded from the prefix. This join only needs necessary conditions. Any extra survivors still undergo the subsequent checks.

Finally apply the minimum-step and tie tests above. Test crossing transpositions in both words. If a crossing exists then among its four endpoints the least is at most 15. For each such candidate endpoint the filter tests whether exactly one endpoint of another transposition lies in the open interval between the first pair. Applying the test to the inverse handles label crossings by conjugation.

All arithmetic uses Python integers or exact NumPy integers. Vertex, rank and comparison arrays use signed bytes with values bounded between $-18$ and $36$ before reduction, with $-1$ as an unset sentinel in the suffix matrices. Bit-packed data use unsigned bytes and Python integers. Array positions use platform index integers. The code represents every hard orbit by its least eligible member, without assuming equal orbit sizes.

## Replaying every path

The marked branch returns 162,980 words. The unmarked searches for $d=3$ through 9 give 268,390, 109,622, 89, 0, 0, 0, 0 respectively. The descending branch gives 5,349,494 words. Together these are 5,890,575 calls to **check**. The numbers are regression checks. Coverage follows from the enumeration and reductions above. A word may be supplied in either direction since inversion preserves the distance.

The path finder uses $H$ on labels, mapping each label to its current right neighbor minus one modulo 19. A clockwise cut at $x,y,z$ makes the old value of $H(y)$ the new value of $H(x)$, and similarly around the triple. The code tries a cut with $H(y)=x$, then up to four with $H(y)=x,H(z)=y$, updating positions with translation tables. The search can stop early on fixing three labels in one cut. For words where this search fails, **EXTRA** gives 306 short paths found by a separate depth-first search with more permissive cuts. Each row starts with 19 letters encoding the word including 0, followed by triples encoding cuts with the problem's one-based indices. The alphabet starts at A for 0 and ends at T for 19.

Neither path finder needs a completeness argument. If the fast search fails and the word has no stored path, execution fails. For each path, **replay** starts over from the actual word, checks $1\le i<j<k\le19$ and applies the problem's slice exchange literally. The final number of correct adjacencies is computed from consecutive labels including the return to zero. Failure to reach the corresponding threshold aborts the run. The check of the lower example uses the same literal moves and a direct odd-cycle count.

## Exactness and scope

All decisions use integer arithmetic. Elapsed CPU time is diagnostic only. Run with assertions enabled, for example with `python3 -I run.py`. The program rejects optimized execution with assertions disabled. The last line encloses the diameter with exact string endpoints. The result depends on the cited smaller bounds, the mathematical coverage argument, and correct execution of the finite check. It is a computational certificate subject to review.
