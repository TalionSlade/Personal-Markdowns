# DiagramsPlots — figure index

Eleven figures for `END_SEM_REPORT_Arpan_Ghosh.md`. Captions below are ready to paste.

- **`.png`** — charts, print-ready (200 dpi). Render in pandoc → PDF/DOCX directly.
- **`.mmd`** — Mermaid source. Renders natively on GitHub, in Jupyter and in
  mermaid.live, but **pandoc does not render Mermaid** — convert to PNG/SVG before
  building the PDF (see the note at the bottom).

Regenerate every `.png` with:

```
python causa/experiments/make_report_figures.py
```

Every number in the charts is transcribed from a saved results JSON, not from the
report prose.

---

## Chapter 4 — System Description and Architecture

**`fig-4-1-system-flow.mmd`**
> **Figure 4.1** — Causa system flow. Each observed outcome is appended to the
> history that Component 2 reads at the next decision; the agent accumulates the
> data underlying its effect estimates and never revises the graph.

**`fig-4-2-scm.mmd`**
> **Figure 4.2** — The nine-variable debugging SCM (9 variables, 8 edges). Grey:
> observational inputs. Dashed: latent belief state. Blue: the do-variable. Red:
> the outcome. Variable domains are given in the table below. Note that no path
> reaches `tests_passed` except forward through the action — there is no back-door
> path, which is why the adjustment set is empty (§8.3).

**`fig-4-3-planning-layer.mmd`**
> **Figure 4.3** — Component 2. Steps ① – ④ run per candidate tool; the score
> carries the adjustment set, estimator and sample size that produced it. The
> cold-start branch is dashed because in every reported configuration it never
> fires: the warm-start prior seeds 1,600 rows against a threshold of 10.

**`fig-4-4-evaluation-suite.mmd`**
> **Figure 4.4** — Component 3. Five arms differ only in action-selection policy;
> runner, task suite, metrics and statistics are shared, which is what makes the
> comparison ceteris paribus.

**`fig-4-5-ports-adapters.mmd`**
> **Figure 4.5** — Ports-and-adapters structure. Five protocols in `ports/`, their
> implementations in `adapters/`, composed in one place.

## Chapter 5 — Implementation

**`fig-5-1-implementation.mmd`**
> **Figure 5.1** — Implementation architecture. Solid arrows are compile-time
> dependencies, always downward; dashed arrows are cross-cutting concerns.
> `BaseAgent` (blue) is the seam the ablations cut along: the outer loop is shared
> and only two hooks vary, so arms differ in policy alone.

## Chapter 7 — Results

**`fig-7-1-arms.png`** — *replaces Table 7.1*
> **Figure 7.1** — Task success on 1,000 real SWE-bench instances. The causal arm
> exceeds the correlational baseline by 5.8 percentage points (two-proportion
> *z* = 3.06, *p* = 2.2 × 10⁻³, 95% CI [+2.1, +9.5] pp). Zero API errors across the run.

**`fig-7-2-frontier.png`** — *replaces Table 7.2*
> **Figure 7.2** — Accuracy against cost. The causal arm dominates: it solves more
> tasks in 2.6× less wall-clock while issuing no language-model calls at the
> decision layer.

**`fig-7-3-kappa.png`** — *replaces Table 7.3*
> **Figure 7.3** — Effect-estimate error against exact ground truth as collider
> strength κ increases (n = 20,000, 8 replications). The graph-aware arm is flat, as
> an unbiased estimator should be; the temporal rule degrades to 9.7× worse. At
> κ = 0 the two agree — the pre-registered null control.

**`fig-7-4-boundary.png`** — *replaces Table 7.4* — **the dissertation's headline figure**
> **Figure 7.4** — Top-1 action accuracy by decision margin (κ = 0.8, n = 20,000).
> Where the collider bias favours the best tool it is rank-preserving and the graph
> buys nothing — indeed at margins ≤ 0.02 the graph-aware arm is 12 pp *worse*,
> paying variance for unbiasedness it does not need. Where the bias opposes the best
> tool the graph-aware arm selects correctly 100% of the time and the temporal rule
> 0%. Both directions are reported: sweeping only the adverse one would be choosing
> the sign after seeing which flatters the method.

## Chapter 8 — Analysis

**`fig-8-1-chain.png`** — *replaces Table 8.1*
> **Figure 8.1** — Signal through the warm-start prior's causal chain, before and
> after repair (2,000 synthetic rows). The two grey points pinned at zero show the
> chain was severed, not merely weak: end-to-end correlation was −0.007, so the
> prior taught the estimator nothing about which tool works.

---

## Tables worth keeping as tables

Three are small and read as lookups rather than comparisons, so a chart would be
worse: **Table 8.2** (scorer ranking response to context), **Table 8.3**
(contribution of the withdrawn component), and the adjustment-set admissibility
table in **§8.3** — where the whole point is that every row reads `True`.

## Rendering the Mermaid files for the PDF

Pandoc passes Mermaid through as a literal code block. To get the six `.mmd`
diagrams into the submission, convert them first:

```
npx -y @mermaid-js/mermaid-cli -i fig-4-2-scm.mmd -o fig-4-2-scm.png -b white -s 3
```

Then reference the PNG in the markdown as with any other image. Alternatively
paste the source into <https://mermaid.live> and export.
