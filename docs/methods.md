# Measurement and reimplementation conventions

## Sampling and scoring

Each question has four fixed phrasings and two candidate answers. The initial panel contains six capital-city and six chemical-symbol questions. The atomic panel covers elements 39 through 50, with the next integer as the foil. The latter panel was chosen after the first reached ceiling. The template strings, answers and order appear in `experiments/qwen_pilot.py`. The archive stores each resulting prompt verbatim. The correct option alternates A, B across questions starting with A, and stays fixed across the four phrasings within a question. Silver appears under two different relations. Join by panel, subject and template.

Tokenize the literal prompt without added special tokens. Use a singleton sequence, the base model in evaluation mode, eager attention, no cache, and the last prompt token. The continuations are the single leading-space tokens ` A` (362) and ` B` (425). Cast the two BF16 logits to FP32, then subtract the foil from the correct letter. Use strict positive and negative signs. A zero is a tie. A question is mixed if it contains at least one strictly positive and one strictly negative margin. These scores describe a one-step forced choice.

## Directed interventions

For every question, cache four donor vectors after transformer blocks 14 and 28 (one-based). For each ordered recipient u and donor v, replace only the recipient's final-token post-block vector at that depth. Keep every other recipient activation and position. Continue that forward pass to obtain the crossed margin C(u,v). The two depths are separate forward interventions. For the directional derivative, differentiate the intact margin at the block-14 output tensor, select its last-token gradient, and pair it with the donor-minus-recipient block-14 vector. Cast both vectors to FP32 for the dot product and Euclidean norms.

| Quantity | Definition |
|---|---|
| m(u) | Intact correct-minus-foil margin |
| Full edit | m(v) minus m(u) |
| Site patch contrast, p(u,v) | C(u,v) minus m(u) |
| Omitted effect, b(u,v) | m(v) minus C(u,v) |
| Linear estimate | Gradient at u dotted with h(v) minus h(u), with the vector difference taken first |

The two effects sum to the full edit. Run the diagonal interventions as controls. At the final block also compare every crossed margin to its donor's intact score. All 768 cross scores, including 192 diagonal scores, enter the released patch table. There are 144 directed nonself edits per panel and per block. Edits from the same question share endpoints.

## Identification and graph calculations

1. For each question and block, minimize t over scalar vertex potentials f subject to absolute value of f(v) minus f(u) minus p(u,v) being at most t for every nonself measured edge. Fix f(1) to zero. The optimum is the uniform cycle floor. Compare it with the largest measured absolute omitted effect. The floor is a lower bound on a necessary tolerance.
2. Set the transferred budget B to the largest block-14 absolute omitted effect across the initial panel. For each atomic question construct two directed upper bounds per observation. The u to v weight is p(u,v) + B and the v to u weight is B minus p(u,v). Take the minimum of coincident weights and shortest-path closure d. A negative cycle is infeasible. A pair of observed anchors also requires m(j) minus m(i) at most d(i,j) in both directions.
3. For two anchors A, the lower endpoint at v is the maximum over a in A of m(a) minus d(v,a). The upper endpoint is the minimum of m(a) + d(a,v). Compare the intact withheld margin to the **closed** interval. A sign is resolved only if the lower endpoint is strictly positive or the upper endpoint strictly negative.
4. Choose the pair minimizing the maximum distance from any vertex to its nearest anchor. For round-trip use half the sum of forward and reverse shortest-path distances. For Euclidean use block-14 donor-state distances. Break ties in lexicographic template order. Uniform placement averages all six pairs within each question. Report incompatible pairs explicitly. Design comparisons use the same 11 questions with all edges within the budget. The descriptive overall round-trip coverage uses all 12.
5. The silver inversion example restricts the target to the midpoint of templates 3 and 4 and candidates to templates 1 and 2. For candidate i, squared distance to that midpoint equals half the sum of squared distances to 3 and 4 minus one quarter of the squared distance between 3 and 4. Each donor is reached by its recorded prompt. This finite check does not measure a global latent-space density.

## Ranking, order and simulation

For ranking, anchor at template 1 of each atomic question, omit its anchor and any exactly tied remaining margin, and label negative margins as positives for error detection. The four scores, largest indicating higher risk, are within-question distance to the nearest other template, negative anchor margin, negative sum of anchor margin and linear estimate, and negative crossed margin. Compute noninterpolated average precision with all equal scores grouped. Sample 12 whole questions with replacement in each of 10,000 draws using NumPy's default generator with seed 1701. Recompute all four APs on the same indices. The percentile interval uses the 2.5th and 97.5th percentiles of each paired gain over the anchor. Exclude any resample containing only one label class.

The order study retains all four stems per atomic question, exchanges just the two answer strings and changes the scored correct letter accordingly. Its frozen [protocol](order_protocol.txt) preceded scoring. Count mixed-sign questions before and after the swap. For each of six unordered template pairs per question, count original strict opposites, persistence after the swap, and preservation of direction. Ties do not qualify as strict opposites.

The synthetic graph check draws 50 connected graphs of 3 through 8 vertices with seed 1701. It includes successive forward edges and independently samples other directed edges with probability 0.32. Start with a sampled potential, perturb differences by Gaussian noise and add sufficient uniform random slack to the budgets. Select a nonempty proper anchor subset. At every vertex compare the two conditional extrema and the freely varying common-anchor diameter to separate LP objectives using SciPy's default HiGHS solver. The formula comparisons use absolute tolerance 1e-8 and relative tolerance zero. Exact random draw order appears in `experiments/check_theory.py`.

## File conventions

| Record | Keys, units and exclusions |
|---|---|
| `data/pilot.json`, `atomic.json` | UTF-8 JSON with model metadata and 12 items each. The original initial file predates the optional `panel` key. Each item has four intact margins and 32 patches. Raw patch endpoint indices are **zero-based**. |
| `data/swapped.json` | One record per atomic prompt, with subject, one-based template, swapped text, replayed original margin and swapped margin. |
| `results/prompts.csv`, `patches.csv` | Human-facing templates and endpoints are **one-based**. CSV prompt fields contain quoted embedded newlines. Empty derivative, gradient norm and distance cells at block 28 indicate unmeasured fields. |
| `results/graphs.csv` | One row per panel, question and block. Distances are Euclidean residual units. Margins, patch effects, tolerances and interval widths are in logit units. |
| `results/anchor-sets.csv`, `intervals.csv` | Every method and attempted anchor pair, plus endpoints for each feasible design. Empty metrics on an incompatible pair mean no feasible interval. `budget_valid` uses every measured edge retrospectively. |
| `results/order-signs.csv` | Four characters in ascending template order per condition. Preserve leading plus signs when importing into spreadsheet software. |
| `results/analysis.txt`, `summary.json` | Detailed per-panel, transfer and option-order readouts, with structured release totals. Only block 14 has derivative measurements. |

The compact archive stores the scalar measurements needed to reproduce the experiments, including the distances and derivative pairings. The acquisition script regenerates the hidden vectors inside the forward pass. Full hidden tensors and vocabulary-wide logits were never retained. The larger cross-model, calibration and generation studies discussed as future work produced no measurements here.
