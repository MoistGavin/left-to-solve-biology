# The maximum tangle crossing number on 19 leaves is 67

The exact interval [67,67] concerns the maximum over **all** pairs of rooted binary trees with 19 leaves and all bijections between their leaves. This settles the 19-leaf instance of the [exact-value question](https://lefttosolve.com/biology/p/tanglegram-maximum-crossing-number). It makes no assertion about other sizes or the asymptotic order.

[t-choudhury's PR 130](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/130) gave an example attaining 67 and an upper bound of 71. We independently evaluate that example and prove the unrestricted upper bound 67. The exclusion uses a bound from two root stars, a reconstruction procedure that can discard dominated cost profiles **without** discarding the underlying trees, and a search that retains the opposite root partition all the way down to the final signed sums.

Run `python3 -I run.py` with Python 3.12. The checker needs only the standard library. Its output includes both Newick trees and the matching. The only case data supplied to the checker are the trees for the lower bound.

## Crossings as a signed matrix problem

Use the matching edges as labels. At a left split with child sets A,B and a right split with child sets C,D put

    M = |A ∩ C| |B ∩ D| − |A ∩ D| |B ∩ C|.

The positive and negative terms count the two possible relative orders for pairs with precisely these two lowest common ancestors. Each unordered pair occurs once. Interchanging the children at one vertex negates its row or column. All such flips can be made independently. For signs x and y on the two sets of vertices we thus have

    G = max xᵀ M y = max_x Σ_j |(xᵀ M)_j| = 171 − 2 crt(T).

For the example in PR 130, equal integer labels on the two trees are matched. The function `witness` checks that each label 0 through 18 occurs once on each side. It evaluates all 2^17 sign vectors up to simultaneous reversal on one side, optimizing the other side independently. It repeats the calculation on the transpose. The iteration uses Gray code, changing bit j at step i when 2^j is the lowest set bit of i. At that step the bit changes from one to zero exactly when bit j+1 of i is one. Both orientations give G = 37, hence 67 crossings.

It remains to exclude **G ≤ 35**, the necessary and sufficient condition for at least 68 crossings. Throughout the proof we ask what a hypothetical matching satisfying this condition would have to look like.

## A directional lower bound

A cherry is a vertex with two leaf children. Its row has one entry of magnitude one, all others zero. Give the noncherry rows independent fair signs, optimize the column signs and then set the cherry signs to contribute one each. The expected score is at most G. We use this in both orientations. In the following, the tree whose splits index the columns is the tree being priced.

For one column, color the labels of its two children red and blue and ignore the others. Deleting the ignored leaves on the row tree and suppressing unary vertices preserves every nonzero coefficient. In a subtree with R red and B blue leaves, of which r and b are in its first child, the magnitude is |rB−bR|. Mark cherries from the original row tree that retain both leaves. New cherries formed by projection have fair signs. With z marked cherries split across the colors and A the list of nonzero magnitudes outside marked cherries, the price of this column is

    z + F_A(0),      F_A(t) = E |t + Σ_i A_i ε_i|.

The ε_i are independent fair signs. A cherry column always costs one. Linearity of expectation allows a row sign to be shared by many columns.

For minimizing such costs, list A may replace list B if its total is no larger and F_A(t) ≤ F_B(t) for every integer t. The comparison remains valid after adjoining any further list by conditioning on its signed sum. Both curves are even, and F_A(t) = t ≤ F_B(t) for t ≥ sum(A). Thus `cheaper` tests every necessary shift. The function `curve` counts signed sums S by adding each magnitude with each sign. Its first forward difference at zero is Pr(S=0), and each successive difference increases by twice the mass at the corresponding negative integer. The routine `mean` conditions on the first magnitude, using symmetry.

All costs are scaled by 2^19. Every coefficient list used in these expectations has at most 18 entries, so the computation is exact. The infinity sentinel 1000 before scaling exceeds the 171 total pairs. Cache eviction causes recomputation only.

## Bounds before choosing the shapes

At a split with child sizes a,b, let i,j count whole opposite cherries in the respective children, and let z count those split across the children. There are i+j+z whole opposite cherries below the split. Necessarily 0 ≤ z ≤ min(a−2i,b−2j). After contracting those cherries, the row tree can be relaxed to an arbitrary binary tree on five types of leaves with the indicated multiplicities.

| Red and blue counts | Multiplicity |
|---|---:|
| (1,0) | a−2i−z |
| (2,0) | i |
| (0,1) | b−2j−z |
| (0,2) | j |
| (1,1) | z |

The function `free` tries every nontrivial bipartition of these multiplicities up to exchange, joins the two child lists and adjoins the root determinant. A monochromatic set or single item has no coefficient. For a candidate whose list has some entry d at least the total s of an available list, discarding it is safe. The available curve is at most max(|t|,s) by symmetry, while conditioning on the sign of d and averaging the other signs gives a curve at least max(|t|,d). All other list reductions use the direct shifted comparison. The minimum F_A(0) plus z gives `fees`.

A state w=(m,p,k) records size, own cherries and whole opposite cherries. A leaf costs zero. A cherry costs one with k=0 or 1. At larger sizes, combine the child states (a,p₁,i) and (b,p₂,j) into (a+b,p₁+p₂,i+j+z). Minimize the sum of child costs and the fee. This gives `first` for a prescribed shape and LOW for unrestricted shapes. Each actual matching supplies admissible transitions, so both are lower bounds. Child states can be ordered by size and then by the remaining state entries.

For both (19,p,k) and (19,k,p) the minimum must be at most 35. Starting at this budget, `budgets` visits sizes in descending order. Keep a transition if its minimum fits, and allow each child the parent budget less the fee and the sibling minimum. Take maxima over uses. Induction from the top shows that no necessary transition is lost. A full-tree transition also bounds the fair part of its root price by 35 minus its two child minima and z. ROOT records the greatest such cap for each triple of whole red, whole blue and split cherry counts **bounded componentwise** by (i,j,z). This bounds partial lists as well, since deleting independent fair terms can only reduce the expectation.

## Both root partitions and the star bound

Color every leaf of a tree by the child of the opposite root containing its partner. Call the first color red. At a split of sizes a,b with x,y red labels in the respective children, the magnitude against the opposite root is d = |xb−ya|. This improves the fee in `conditioned`. Every whole opposite cherry lies in just one root color because 19 exceeds two. Distribute the i,j,z cherries between the two colors in every feasible way. For each color use the five-type computation with the corresponding child sizes and counts. Merge both lists and adjoin d, then minimize the price. If the split is monochromatic the original fee suffices.

At a subtree in state w with r red leaves, `profiles` stores its lower cost together with counts of wholly red and wholly blue own cherries, and the noncherry list A against the opposite root. The split cherry count follows by subtraction. At a monochromatic subtree use LOW and an empty list. A mixed cherry can contain no whole opposite cherry. For larger mixed trees `refinements` tries every kept transition and distribution x+y=r. It adds conditioned costs and merges the two lists with d. It checks the subtree budget and the ROOT cap. With counts fixed, `nondominated` may replace a record by one with no larger cost and a cheaper list. By the shifted comparison, for every actual realization some retained record has no larger cost, curve or list total. This assertion concerns lower bounds only.

At the full root `calc` retains the two child states separately. A record for X has the key

    (p, k, s, r, x, i, j, l, h).

Here p,k are the two cherry counts, s,r the first-child sizes of X,Y, and x the intersection size of those children. There are i,j whole Y cherries in the two children of X and l,h whole X cherries in the two children of Y. A record for Y must exchange p,k and s,r and exchange the count pairs (i,j) and (l,h). The root price α_X = F_A(0)+p−l−h concerns the root of **Y**. The sum β_X of the two child costs prices the nonroot part of **X**. We need both α_X+β_Y and α_Y+β_X at most 35.

A further necessary test uses the total magnitudes of the two lists A and B. If c cherries are common to X and Y, all cherry rows and columns together contribute p+k−c after optimizing their signs last. Indeed each has degree one, and an edge joining two cherries is counted once. Also c ≤ min(i+j,l+h). In the remaining matrix align all nonroot rows with the root column, and all nonroot columns with the root row. These two stars use disjoint sets of sign variables. Reverse all signs of one star together with probability one half. Entries between the stars, including the root-root entry, then average to zero. The internal contributions of the stars are unchanged. As d = |19x−sr| occurs in both lists, this proves

    G ≥ p+k−c + sum(A)+sum(B) − 2d.

The resulting cap on the sum of the lists is `ca`. The three tests are monotone under the record reductions.

### Recovering the actual colored trees

In `calc`, save the three allowances for β_X, α_X and sum(A) supplied by each feasible opposite record. Take componentwise maxima for a fixed pair of child states and child color counts. The maxima can come from different records, which only enlarges the permitted set. Repeat for Y.

Here it is important to reconstruct even trees whose own costs were dominated. Fix an actual feasible matching. At an actual split take a retained lower record for each child with the same color counts. The actual transition with those lower records passes `refinements`, even if the resulting combination itself fails to survive subsequent dominance at the parent. This holds by induction from the leaves using the lower costs, decreasing curve comparisons and nonincreasing list totals.

The function `material` tries all the saved root transitions and child records with those counts. Within `recover`, the function `moves` regenerates **all** refinements with the required color counts. It does not insist on a specified list or a cheapest realization. At a split, `both` subtracts the fee and each sibling cost bound from the available cost budget. To bound one child, it joins the sibling's lower list and the current determinant to the external list and deducts the corresponding magnitudes from the total allowance. Substituting a lower list for an actual sibling can only relax these tests, including in the presence of all external coefficients. Thus both actual children are recovered by induction. Recombine the returned lists and recheck the allowances. At the full root the opposite record already pays for the root, so only the two child costs enter β.

The program stores a colored tree as a nested pair and a bit mask, one bit per leaf in order. At internal vertices below the root, exchanging children with their colors just relabels the tree. The root order is retained. Equivalent colored trees may keep their smallest cost because the exact list against the opposite root is determined by the coloring. The function `gen` pairs the reconstructed trees, rechecks the three bounds, and uses the symmetry between the two trees. At a self-opposite key the same allowances are computed on both sides.

## Pricing a split while retaining the other root

Fix a pair of colored trees. When pricing a subtree t of one tree, retain its mask m and the two projected, marked trees u,v in the opposite root children. The set bits of m are exactly the labels to be assigned to u. The others go to v. Projection removes unused leaves and suppresses unary vertices. IDs 0, 1 and 2 denote empty, singleton and retained original cherry. The pair of two singletons created by a projection has a distinct, unmarked ID.

To split t into a,b with x,y set bits respectively, `cut` partitions u into x labels and their complement, and v into |a|−x labels and their complement. For each such partition it returns the two further projections and the list of fair coefficients for this split. At an internal vertex this is obtained by distributing the requested count between its children, joining their projections and adding the determinant. Equal children may be exchanged. A split original cherry has empty fair list. For identical projected pairs one may discard dominated lists because continuation depends only on the projections. The matching of a projected pair can be transported by the corresponding tree isomorphisms.

The routine `direct` combines the lists from u,v with the determinant |x·|b|−y·|a|| against the opposite root. The number of split marked cherries is the drop in the total mark count. Add their unit prices, the mean of the combined list and the two recursive minima for a and b. In particular the two child projections must come from the **same** partition at this step. Conversely, matchings on the two child projections can be combined since their label sets are disjoint. The minimum directional price therefore obeys this recurrence. A leaf costs zero and a cherry one. Swapping u,v complements m. A first-stage bound may skip a branch whose minimum already exceeds the budget. Values at most the budget are exact, and any larger return value suffices to reject that branch.

At the root, both projections are already specified by the opposite tree's coloring. The function `valid` charges the known root price and the two minima. Test first one direction and then the other.

## Excluding all remaining matchings

Use X for rows, Y for columns. Start with Y's root column. Keep a frontier of unresolved Y subtrees, the X labels allocated to each, and the slack between 35 and the sum of assigned directional prices and remaining directional minima. Leaves and cherries need no more decisions. Their price remains included.

At a frontier split with assigned X label set w, `options` enumerates every subset in each of the two X root children with the number of labels prescribed by the first child's mask. Their union k goes to this child, the complement within w goes to the second. This step uses no symmetry pruning. The new signed column follows from w and k. Compute its exact directional price and the two new projected minima. The procedure `test` insists that the sum fits in the old minimum plus the slack. Subtract the increase from the slack. Every full matching supplies a path through these choices.

Two stronger tests use joint signs. Remove cherry rows, keeping a count z of those whose unique unit entry has already been assigned. The list S stores all signed sums of assigned columns on the remaining rows up to global negation. With a new column A, replace each B by A+B and A−B. For every resulting vector C the following two lower bounds must be at most 35.

1. **Parity.** The assigned columns can score z + Σ |C_i| by choosing row signs. For each unresolved split j with child sizes a,b, its signed column sum has parity p_j = ab mod 2, since it counts ab pairs with signs. Optimize each remaining column independently. This adds at least Σ p_j.
2. **Random root sign.** Optimize the row signs against the assigned columns as before except that the X root receives an independent fair sign. The expected assigned score is now z + Σ |C_i| − |C_root|. Each pending column has known absolute coefficient d_j against this root from its mask. Its optimized expected magnitude is at least d_j by averaging |s+d_j| and |s−d_j|, and at least p_j by parity. Thus one may add Σ max(d_j,p_j). Shared randomness does not affect the sum of expectations.

The root is the last noncherry row. The two sums over pending columns are initialized by `reserve` and decreased by `margins` at each assignment. They include unresolved cherries. If even one signed sum breaks either test, no completion works. At a frontier of only leaves and cherries the parity bound is exact for the optimized assigned signs, since every pending cherry always contributes one. The program raises an exception if this frontier is reached. For speed, `checkall` compares the two directions after assigning one additional column and continues with the shorter list. Each direction alone covers all possible matchings.

## Replay and checks

The following counts are diagnostics. Exclusion uses the actual records and branches.

| Stage | Count |
|---|---:|
| States with budgets | 515 |
| Root records before pairing | 141,509 |
| Colored pairs | 304,247 |
| After one directional projection test | 20,151 |
| After both | 15,985 |
| Visits with 2, 3, 4, 5 columns assigned | 4,766 / 17,340 / 15,000 / 9,392 |
| Terminal matchings | 0 |

A separate development check compared the calculation with all 332,640 permutations on unordered shape pairs at seven leaves. At agreement cutoffs 11, 13 and 15 it retained all 12, 157 and 592 qualifying colored pairs up to the chosen symmetries. We also traced the 19-leaf example through its own root key and both directions at the relaxed cutoff 37. A separate run without dominance in the root profiles started with 1,439,059 records and recovered exactly the same 304,247 colored pairs with identical root fees. These positive controls are separate from the submitted exclusion. A preliminary search used two simultaneous symmetry reductions that could discard a necessary matching. The submitted search tries every subset at each frontier split.

No matching can have G ≤ 35. Together with the checked example, this proves γ(19) = 67.

## Attribution

Developed with OpenAI Codex, model gpt-6.3-astra. This text and code are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

* The example is from [t-choudhury, PR 130](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/130), based on [PR 95](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/95). Signed and cherry bounds also build on [PR 128](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/128), [PR 129](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/129) and [PR 233](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/233).
* The free-column and shifted comparisons trace to [ajghergich, PR 305](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/305). The projection and joint parity methods build on [woud420, PR 313](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/313) and [PR 310](https://github.com/lefttosolve-bio/left-to-solve-biology/pull/310).
* The initial budgets, conditioned fees, tree operations and parts of the root profile computation adapt code by woud420 from [desk 3347, revision 1c1fcb5](https://github.com/woud420/left-to-solve-biology/tree/1c1fcb517f596ac5ce67f094f98dd72eac384eeb/evidence/tanglegram-maximum-crossing-number/woud420-20), following [desk 3311](https://github.com/woud420/left-to-solve-biology/tree/747a7a32d53f13ae8c3fc2e6a24c2a924698f850/evidence/tanglegram-maximum-crossing-number/woud420-19). Changes include the star test, dominance and recovery with external lists, persistent root partition, two reserve bounds, matching search and the 19-leaf proof.
