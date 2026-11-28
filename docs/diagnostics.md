# Precision and batch-size checks

The initial numerical setup tried FP16 and produced nonfinite scores. A subsequent test used a singleton reference and patched several donors in one batch; the historical report records an identity error as large as 1.25 logits. Those settings were discarded before the two reported panel acquisitions. Their original per-forward traces were not saved.

The release includes a reconstruction of both checks with explicit settings. It uses all 48 initial-panel prompts, local model weights from the pinned revision, eager attention, disabled KV cache and a final-token readout. For FP16 it scores each intact prompt singly, recording finiteness and a margin when finite. For the BF16 mixed-batch check it captures four singleton donors, replicates one recipient four times, and patches one donor per batch row. It compares the self row to the corresponding singleton reference separately after blocks 14 and 28. The file names distinguish these reconstructed measurements from the retained BF16 singleton study.

| Reconstruction on the reference GPU | Observed result | Raw measurements |
|---|---|---|
| FP16, singleton intact margin | All 48 margins were nonfinite | [fp16.json](../diagnostics/fp16.json) |
| BF16, mixed batch sizes, block 14 | 29/48 identity margins changed. Maximum absolute difference was 1.250 logits. | [mixed.json](../diagnostics/mixed.json) |
| BF16, mixed batch sizes, block 28 | 0/48 identity margins changed. Maximum absolute difference was zero. | [mixed.json](../diagnostics/mixed.json) |

The CPU workflow reads these separate reconstruction files to populate the diagnostic paragraph in the results PDF. It also verifies their byte checksums.

```sh
python experiments/precision_checks.py --mode fp16 --output rerun/fp16.json
python experiments/precision_checks.py --mode mixed --output rerun/mixed.json
```

Create the destination directory first. An optional `--checkpoint PATH_TO_LOCAL_SNAPSHOT` uses cached weights. The exact hardware and precision determine these diagnostics. Each FP16 row gives the subject, one-based template, finiteness flag and nullable margin. Each mixed-batch row gives the subject, template, block, singleton margin, batched self margin and absolute error. Neither set enters any coverage, ranking or order analysis.
