# TruVision Baseline Dataset Evaluation Report (135 classes)

## Summary Comparison (Hybrid vs Transformer-Only)

| Metric | Hybrid (`SignService`) | Transformer-Only |
|--------|------------------------|------------------|
| Samples | 675 | 675 |
| Top-1 Accuracy | 99.26% | 99.26% |
| Top-3 Accuracy | 99.85% | 99.85% |
| Mean Latency | 6.31 ms | 5.95 ms |
| p95 Latency | 9.91 ms | 8.90 ms |
| Prediction Sources | `{'transformer': 675}` | `{'transformer': 675}` |

## Most Confused Classes (Transformer-Only)

| Ground Truth | Correct / Total | Accuracy | Top Predictions |
|--------------|-----------------|----------|-----------------|
| `bird` | 4/5 | 80.0% | `bird` (4), `biglarge` (1) |
| `blue` | 4/5 | 80.0% | `blue` (4), `office` (1) |
| `boat` | 4/5 | 80.0% | `boat` (4), `bicycle` (1) |
| `train` | 4/5 | 80.0% | `train` (4), `goodnight` (1) |
| `trainticket` | 4/5 | 80.0% | `trainticket` (4), `bus` (1) |
