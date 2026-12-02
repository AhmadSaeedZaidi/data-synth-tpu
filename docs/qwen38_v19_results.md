# Qwen v18 and v19 on Kaggle TPU v5e-8

V19 ran the complete JAX Q6 model with native vision, xhigh thinking, n-grams in
host RAM and a 16,384-token Q8 cache. The tracker first observed execution on
November 29 at 17:22 UTC and completion at 21:08 UTC. The application passed.

## Evaluation and synthesis

V18 and v19 each completed 49 B1 cases. All 44 content assertions and four
pipeline schema assertions passed, with one unasserted control. V18 failed the
separate B4 OCR replay. V19 ran B4 as a layer diagnostic. Its eight B2 replay
checks passed. V19 saved twelve schema-valid proposals on six new BeamNG
episodes, one image-only and one damage-grounded response per episode. They
took 72 minutes of prefill and decode. Visual event labels await adjudication.

| Eight matched v19 requests | B1 | B2 |
| --- | ---: | ---: |
| Vision-inclusive wall time (s) | 2,076 | 2,220 |
| Prefill (s) | 685 | 455 |
| Decode (s) | 1,383 | 1,756 |
| Generated tokens, including reasoning | 11,125 | 13,495 |
| Aggregate decode tokens/s | 8.04 | 7.68 |

B2 used 57.7% of its decode slots. B1 remains the delivery setting for this
workload. The sampled B4 layer-zero residual already differed after Gated
DeltaNet, before expert selection. The sampled route IDs agreed and four
fixed-route comparisons matched exactly. The cause of the B4 OCR error remains
open. [Layer measurements](evidence/v19-layer-zero.json)

## Native TorchTPU cache lookup

One v5e chip selected 2,051 rows of 512 int8 channels per request from a
16,384-token cache. The complete read includes scale lookup and dequantization.
The table gives median milliseconds from 12 synchronized warmed calls per
variant. All outputs passed the host reference.

| Batch | Expanded int64 | Row int64 | Row int32 | Hybrid |
| --- | ---: | ---: | ---: | ---: |
| 1 | 12.70 | 1.16 | 1.10 | 1.01 |
| 2 | 29.51 | 1.65 | 1.54 | 1.52 |
| 4 | 58.09 | 2.27 | 2.24 | 2.27 |

In v18 the B4 expanded read took 58.32 ms and the hybrid read 2.22 ms.
V19 confirmed that a native row lookup at the same index dtype closes this
gap on the released wheel. At B4 the isolated code lookup fell from 56.56
to 0.77 ms with int64 indices. Whole-model Torch generation remains unmeasured.
[Raw v18 samples](evidence/torchtpu-v18-cache-read.json) ·
[Raw v19 samples and versions](evidence/v19-torchtpu-comparison.json) ·
[Reproducer](../scripts/reproduce_torchtpu_cache_gather.py) ·
[TorchTPU draft PR](https://github.com/google-pytorch/torch_tpu/pull/7223)
