# Can the three strokes of 三 make a triangle?

**冯老师得咬掉多少？** Imagine straightening each stroke into a breadstick. In this rendering of 三, the top and middle sticks together measure 784.27 units. The bottom one measures 837.82. **A bite of 53 units fails. A bite of 54 works.**

![Straightened strokes of 三 and two triangles drawn to scale after removing 54 or 100 units](san.svg)

The first whole-unit bite removes **6.45%** of the bottom stroke. The triangle is just 13.27 units high. A bite of 100 units gives almost ten times the height.

## Does it usually work?

Choose three distinct stroke instances without replacement. Each row gives a different meaning to “random.” The bite statistics average over **failed draws only**, as a fraction of the original longest stroke.

| What gets equal probability? | Already a triangle | Mean bite threshold | Mean smallest whole-unit bite |
|---|---:|---:|---:|
| Each eligible glyph, then each triple in it | **51.45%** | 28.79% | 28.88% |
| Each triple from the same glyph | **49.85%** | 30.07% | 30.17% |
| Each triple from the entire collection | **49.75%** | 29.51% | Not computed |
| Each glyph with exactly three strokes | **56.32%** | 26.14% | 26.18% |

A three-stroke glyph supplies one triple. A twenty-stroke glyph supplies 1,140. Giving each triple equal weight therefore changes the answer. Choosing the glyph first gives a median threshold of **26.31%** and a 90th percentile of **56.37%**. Those numbers are 27.79% and 58.30% when every within-glyph triple has equal weight.

- **Within glyphs** · 1,516,506 of 3,042,131 triples pass. All 1,525,625 failures admit a whole-unit bite. Their mean smallest such bite is 183.87 units with equal weight per triple, or 203.32 when choosing the glyph first.
- **Pooled** · 118,424,263,079,617 of 238,039,507,141,380 triples pass. There are 847 exact equalities, all counted as failures. This includes all 112,617 strokes, even those from one- and two-stroke glyphs.
- **Exactly three strokes** · 49 of 87 pass. Restricting this group to unified ideographs gives 47 of 85.

For 冯老师, the individual scores are **冯 2/10**, **老 11/20** and **师 14/20**. Fittingly, **口** (mouth) passes and **三** fails. **食** (food) passes 32 of 84 times.

[Per-glyph CSV](by_glyph.csv) · [Within-glyph results](results.json) · [Pooled results](pooled.json)

## How much must go?

For positive lengths $a \le b \le c$, the strict test is $a+b>c$. If it fails, shortening only the longest side by $x$ works precisely when

$$c-a-b < x < c-|a-b|.$$

The lower endpoint gives a flat triangle. There is no smallest continuous bite. The reported threshold is $(c-a-b)/c$, averaged as individual fractions. The whole-unit rule tries $\lfloor c-a-b\rfloor+1$ and verifies the upper bound too. For 三, the open interval is approximately **(53.549445, 800.085350)** units. The lower threshold is 6.39155%.

## Data and limits

We used the median polylines in [Make Me a Hanzi](https://github.com/skishore/makemeahanzi/tree/00a40192cc20ebf7d44fcd2978fba3a72cee798a), derived from Arphic fonts. See [upstream data terms](https://github.com/skishore/makemeahanzi/blob/00a40192cc20ebf7d44fcd2978fba3a72cee798a/COPYING). This experiment measures the sum of segment lengths along each centerline on a 1,024-unit square. It assumes each stroke can straighten without stretching. Stroke width, human handwriting variation and usage frequency are outside this model.

Of 9,574 glyphs, 9,522 support a within-glyph draw. These include six radical symbols. Excluding them leaves 9,516 eligible ideographs and changes the glyph-first rate by less than 0.001 percentage point. If length instead means straight-line distance between endpoints, the glyph-first rate rises to **58.87%** and the within-glyph triple rate to **56.97%**. The geometry matters more here than the choice of sampling weights.

## Reproduce

From this directory, use Python 3.11+ with the standard library. The pooled sweep additionally needs a C++17 compiler. The commands write to a temporary directory and compare the generated outputs with the checked-in results.

```sh
work=$(mktemp -d)
rev=00a40192cc20ebf7d44fcd2978fba3a72cee798a
curl -fsSL https://raw.githubusercontent.com/skishore/makemeahanzi/$rev/graphics.txt -o "$work/graphics.txt"
python3 triangles.py "$work/graphics.txt" --out "$work"
diff -u results.json "$work/results.json"
diff -u by_glyph.csv "$work/by_glyph.csv"
c++ -O3 -std=c++17 pooled.cpp -o "$work/sweep"
python3 pooled.py "$work/graphics.txt" "$work/sweep" > "$work/pooled.json"
diff -u pooled.json "$work/pooled.json"
python3 -m unittest -v
```

[triangles.py](triangles.py) checks the input SHA-256, parses decimal coordinates and bounds every segment length by integer square roots at a scale of $10^{15}$ ticks per unit. It enumerates every within-glyph triple. For glyph-first statistics, each triple in a glyph with $n$ strokes receives weight $1/\binom{n}{3}$ before conditioning on failure. The CSV leaves bite fields blank for glyphs without failures. Counts use integer comparisons. Reported means and quantiles are numerical summaries.

[pooled.cpp](pooled.cpp) sorts implicitly by using the ordered lower bounds from [pooled.py](pooled.py). For each longest side and second side, candidate failing first sides form a prefix. A moving pointer counts them, and prefix sums give the total excess without materializing trillions of triples. The sweep takes quadratic time plus the cost of reporting possible ties. The largest length interval is 36 ticks wide. The Python wrapper certifies every ambiguous case by grouping square roots whose ratio is rational and checking cancellation with exact fractions. It stops on any unresolved case. Floating-point accumulation affects only descriptive means, whose last digits may vary by platform.

[Tests](test_triangles.py) cover strict equality, over-trimming, sampling weights, the 三 boundary, input integrity, output totals and symbolic ties. With a C++ compiler they compare the pooled sweep to brute force on 64 seeded small populations.
