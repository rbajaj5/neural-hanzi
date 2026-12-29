# Which turns preserve the answer?

A cube is a way of indexing a tensor. A move rearranges entries. Before
interpreting any move, specify the quantity that should survive it. The
math example below is separate from the retrieval experiment: no
hyperdeterminant goes into the search scores.

## Three replies

Fix a country and a source model. The **4 × 4 × 4** table counts triples
of checked reply slots. Each slot is one of `none, CH, DE, NL`. None is
an observed absence of a valid vote, not a fourth country and not an
unobserved tensor cell. A zero count means no such triple occurred.

Exchange two reply axes, carrying their labels with them. The two-of-three
rule is symmetric: it depends only on multiplicities. The single-reply
policy projects onto slot one, so exchanging slots one and three can
change its answer. With independent contents, 10,954 of 23,040 checked
decisions change under this exchange, counting answers that become
abstentions and vice versa. With copies, none do. This is a test of
the **decision**, not the latency or the correctness of the answer.
Slots refer to respondents, not order of arrival.

Rotating the picture is not a license to reverse a country axis or exchange
the roles of `intended` and `searched`. Those operations have different
meanings. The toy policy cannot infer whether two messages are independent.

## Eight corners

In the [Cayley hyperdeterminant note](https://github.com/rbajaj5/a183068-supercongruence/blob/main/related-results/HyperdeterminantFourierSupercongruence.md),
a tensor has opposite slices $A,B$. Write
$\det(xA+yB)=a x^2+bxy+c y^2$. The statistic is $\Delta=b^2-4ac$.
For the experiment label every corner independently by $0,1,2$ and
evaluate in the field with three elements.

**Claim.** Over any field of characteristic other than two, exactly 48
permutations of the eight entries preserve $\Delta$ for *every* labeling.

**Proof.** Index corners by three bits. Group them into four opposite
pairs $P_i$ (bitwise complements) and let $z_i$ be the product of the
two entries of pair $i$. Let $E,O$ be the sets of corners of even and odd
bit parity. Expanding the discriminant gives

$$
\Delta=\sum_i z_i^2-2\sum_{i<j}z_i z_j+
4\left(\prod_{v\in E}x_v+\prod_{v\in O}x_v\right).
$$

1. On the indicator of a pair of distinct corners, $\Delta=1$ for
opposites and zero otherwise. A preserving permutation must preserve
opposites. There are $4!2^4=384$ choices left.
2. The four even corners contain one member of each opposite pair.
Their image must still be such a transversal. On a transversal's
indicator all $z_i$ vanish, so $\Delta=4$ exactly for $E$ or $O$ and
zero otherwise. Thus the even corners must map to one parity class.
Once the four pairs are permuted, there are just two choices, since
the image of each even member determines the odd member.
3. Each of these $4!\cdot 2=48$ permutations preserves the displayed
polynomial. Equivalently, the $3!2^3=48$ bit-coordinate permutations
and independent bit flips are distinct and all qualify. These are the
full geometric symmetries of the cube, including the 24 proper rotations.

This proof concerns corner permutations, not arbitrary changes of basis.
The exclusion of characteristic two matters: there $4=0$, so the
second probe cannot distinguish the parity classes.

**One face is different.** For example take
$A=((0,0),(0,1))$ and $B=((0,0),(1,0))$ in row order. The discriminant
is zero. Turning only $A$ a quarter turn counterclockwise makes the
determinant $-xy$, so the discriminant becomes one. In the exhaustive
run, the same face turn changed **3,504 of 6,561** values.

Yet the counts for residues 0, 1, 2 remain **2,241, 3,456, 864**. Any
fixed corner permutation is a bijection on the complete labeling space,
even if it changes the value of a specific labeling. This argument need
not hold for a biased sample or unequal weights. The counts also agree
with the fiber formulas in the linked note at $q=3$. This is a symmetry
check, not a new supercongruence or a claim of priority.

## Other uses of the block idea

| Existing calculation | Meaning of a move | What needs checking |
|---|---|---|
| [Cube plane partitions, A008793](https://github.com/rbajaj5/a183068-supercongruence/blob/main/related-results/A008793CubePlanePartitionTower.md) | Pair the product indices $s$ and $2N-s$ | Their multiplicities agree; keep the central term separate. This is a pairing, not an arbitrary face turn. |
| [Digit blocks, A365029](https://github.com/rbajaj5/a183068-supercongruence/blob/main/related-results/A365029AllLevelDigitReduction.md) | Split $k=q\ell+u$ into a block and a residue | Permuting complete summands preserves a sum. Reassigning a residue while freezing its old weight or carry need not. No unresolved cancellation is assumed. |
| [Three-country experiment](README.md) | Swap reply slots on the same request | Compare decisions on matched requests, not just final totals. |

Run `python blocks.py` with NumPy. [Code](blocks.py) screens all 40,320
permutations with the two probes, tests each survivor on every labeling
modulo three, and checks all reply permutations. [Results](blocks.json).
