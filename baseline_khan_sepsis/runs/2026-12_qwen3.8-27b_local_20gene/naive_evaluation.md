# Naive stage: Qwen3.8-27B (local) on 20 PS1 genes

Model-substituted baseline of Khan et al. (authors' prompts, commit 4d14ac7). Sepsis only; no ccRCC claims.
Genes: seeded random sample of 20 of the 609 PS1 genes (seed 2026; see run_record.json).
Exploratory: 20 genes. Not the same 20 genes as the earlier Groq Qwen packet.

## Coverage
160 of 160 rows attempted, 160 valid, 0 failed, 0 retries.

## Gene level (authors' rule: score 7-10 counts 1.0, 4-6 counts 0.7, 0-3 counts 0.3; mean of 8 criteria; scale 0.3-1.0), n = 20 genes

| Comparison | MAE | Mean difference | Pearson | Spearman |
|---|---|---|---|---|
| Qwen local vs authors (GPT-4o) | 0.101 | +0.028 | 0.33 | 0.40 |
| GPT OSS 120B vs authors, same 20 genes | 0.158 | +0.140 | 0.46 | 0.24 |
| Qwen local vs GPT OSS | 0.157 | | | |

Authors' gene scores: upstream/data/PS1_to_Candidate_Sepsis_genes.csv (NaiveLLM_score).
Row-level comparison against the authors was not done: their row scores are only in a pickle file
(PS1_rago4_phi4_ss.pkl), which was not opened on this machine.

## Row level (0-10 scale), Qwen local vs GPT OSS, n = 160 gene-criterion pairs

| MAE | Mean difference (Qwen minus GPT OSS) | Category agreement (High / Medium / Low) |
|---|---|---|
| 1.91 | -1.45 | 55.0% (88 of 160) |

Mean raw score: Qwen 4.66, GPT OSS 6.11.

## Efficiency

| | Qwen local | GPT OSS 120B (OpenRouter) |
|---|---|---|
| Tokens per row | 760 (prompt 520 + output 240) | 1,283 on these 20 genes (1,301 on all 609) |
| API cost | $0 | about $2.67 at placeholder prices for all 609 genes; $4.45 total run spend including hybrid |
| Time per row | about 12 s with the model fully on the GPU (39 s and 31 s at the earlier partial offloads) | 3.9 s per call, 4 calls in parallel |

Do not compare the 0-10 row MAE with the 0.3-1.0 gene MAE.
