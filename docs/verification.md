# Release verification

The reference checkout uses the pinned Qwen2.5-1.5B base revision. On the reference RTX 4050 Laptop GPU we repeated both complete panel acquisitions and the option swap from the cached tokenizer and weights. The acquisition wrote to a directory separate from the archived inputs. The three parsed measurement files matched field by field.

| Replayed record | Evidence compared |
|---|---|
| Initial and atomic panels | All 96 prompt strings and lengths, option labels, intact margins, 768 crossed margins, and every recorded block-14 distance, gradient norm and directional derivative |
| Option-order control | All 48 original and swapped margin pairs, swapped prompt strings, subjects and template numbers |
| Numerical setup | Identical checkpoint revision, token IDs, device, dtype, interpreter and framework versions in both panel files |

The first archived panel lacks the later-added `panel` key. The comparator treats that missing key in `pilot.json` as `initial`. JSON indentation and line endings do not enter numerical equality. The distributed archived inputs retain their original byte checksums in `data/SHA256SUMS`.

The CPU workflow independently checks the interval calculation using rational arithmetic. It enumerates all simple directed cycles to verify feasibility and all simple paths to compute minimum path costs on the four-template graphs. It checks the chosen round-trip pair, both endpoints of every withheld interval, and infeasibility of exactly two alternative molybdenum anchor pairs. The seeded simulation also verifies its closed-form extrema against 780 LP solves on independently sampled synthetic graphs.

To repeat the release checks from a fresh extraction:

```sh
python reproduce.py analyze --out build/check
python experiments/check_theory.py
```

To repeat the independent measurement comparison after generating fresh model outputs:

```sh
python reproduce.py compare rerun
```

Binary typesetting output can depend on fonts and the TeX bundle. The reference build used Tectonic 0.17.0+20260731. The release includes the six-page illustrated paper and the three-page experimental summary. Both were rendered for inspection. The verification concerns the recorded finite measurements and computations; the constrained graph conclusions apply when their budget and anchor assumptions hold.
