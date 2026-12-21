**The optimized NVFP4 build is installed on G4 and cleared all seven requested decode-speed targets.** It also achieved **32.89% lower mean KL than IQ4_XS**, with 101/102 top-1 matches against BF16.

## Final benchmark results

Both models were measured on the same Blackwell GPU using the same executable, matched requests and isolated port `18014`.

| Workload | Target tok/s | IQ4_XS measured | NVFP4 optimized | Improvement |
|---|---:|---:|---:|---:|
| Pure decode, no drafter | 134 | 323.65 | **327.80** | +1.28% |
| Code | 220 | 433.05 | **523.25** | +20.83% |
| Math | 398 | 835.95 | **860.18** | +2.90% |
| 32K context | 351 | 676.47 | **783.37** | +15.80% |
| 212K, 65,536 KV pages | 324 | 337.22 | **370.33** | +9.82% |
| Batch 4 | 492 | 1,035.78 | **1,145.37** | +10.58% |
| Batch 8 × 8.8K | 630 | 602.42 | **673.78** | +11.85% |

Code achieved **5.538 ms/round** against the 13.0 ms ceiling.

The dedicated 212K test completed all nine seeds without errors, exceeding 324 tok/s every time. NVFP4 won eight of nine paired comparisons. Batch results use the original harness’s summed client decode rates. Batch-8 throughput including prefill and queueing was 240.17 tok/s.

## Precision

| Configuration | Top-1 matches | Mean KL | Maximum KL |
|---|---:|---:|---:|
| IQ4_XS | 100/102 | 0.006664098 | 0.168252 |
| NVFP4 with FP8 dense | 97/102 | 0.008348069 | 0.215964 |
| NVFP4 with BF16 dense | 100/102 | 0.005770209 | 0.144311 |
| Final Q8_0 dense control | 98/102 | 0.008332849 | 0.192894 |
| **Optimized NVFP4** | **101/102** | **0.004472048** | **0.066187** |

The winning implementation uses native block-scaled FP4 MMA with three-term residual activation quantization, per-row INT8 dense weights and a split Q8_0 output head. The actual Q8_0 dense repack failed the accuracy requirements, which motivated this policy change.

## Verification

- **20/20 Compute Sanitizer runs passed**, covering all four requested tools with zero errors, leaks or race hazards.
- CUDA 12.8 and 13.4 spill audits passed across 4,381 kernel/architecture entries per compiler.
- All 28 extracted SM120a PTX entries reassembled. All ten Lachesis safety litmus tests returned their expected verdicts. Stock Lachesis decoded 16 entries, and supplemental Lean checks covered the remaining 12. Full-kernel formal correctness remains unproved.
- All 22 final server launches exited cleanly and restored their starting GPU memory. Production port `18004` and its binary were left untouched.

**Remaining limitations:** The standalone MoE microbenchmark still trails S8TC at R=1 and R≥16. Four-client greedy identity differs from solo execution on both model formats, and three profiler comparisons exceeded the repository’s 3% regression budget. I recommend holding production rollout until those issues are resolved.

## Deliverables

- [Engineering report with exact launch commands](sandbox:/mnt/data/codex_astra_sm120_report.md)
- [Complete verification evidence, source files, patch and Lean replay](sandbox:/mnt/data/codex_astra_sm120_evidence.zip)
- [Source patch](sandbox:/mnt/data/codex_astra_sm120_source_delta.patch)
- [Final validation JSON](sandbox:/mnt/data/codex_astra_sm120_val_final.json)
- [Machine-readable benchmark results](sandbox:/mnt/data/codex_astra_sm120_measurements.json)

**Installed G4 binary**

`/content/seppia-skydive/build/sm120_nvfp4/seppia.nvfp4_opt`

SHA-256 `cebba672ed51ed46e5a86f7a75ed92fb02b82944b46f1f2b9b54bd289bc72737`

**Local engineering report**

`/root/projects/prtseek/scripts/g4_nvfp4/codex_astra_sm120_report.md`

All 29 modified source files match G4. The evidence archive was independently extracted, checksum-verified and successfully replayed.