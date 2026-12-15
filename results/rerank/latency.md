# Re-ranking latency

## BAAI/bge-reranker-v2-m3, GPU Tesla T4

torch 2.15.0+cu132; fp16 on GPU, fp32 on CPU; batch 32. One turn at a time, 30 dev turns (seed 0) after one warm-up turn; candidates bge-base-qonly, query mode q-last2, budget 128. Time covers query building and scoring, not model loading or the first stage.

| depth | median s/turn | mean s/turn | p90 s/turn | pairs/s |
|---|---|---|---|---|
| 20 | 0.38 | 0.50 | 0.39 | 40.1 |
| 50 | 0.77 | 0.77 | 0.87 | 65.3 |
