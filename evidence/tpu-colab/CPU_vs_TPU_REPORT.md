# Kaggle CPU vs Google Cloud TPU Empirical Report

- **Run ID:** `20261128T134829Z-e715a3eb`
- **TPU Architecture:** `TPU v5 lite` via `jax` (1 chips/cores)
- **Host Permitted CPUs:** 24 | Threads tested: [1, 2, 4, 8, 16, 24]

## 1. CPU vs TPU Parity Table (`ms` & Speedup vs `Serial ijk`)

| N | Serial `ijk` | Serial `ikj` | Serial `block32` | OMP4 `ikj` | OMP24 `ikj` | TPU 1C E2E | TPU 1C FP32 | TPU 1C BF16 | TPU Multi-Core |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **256** | 23.90 ms (1.0x) | 2.80 ms (8.6x) | 4.04 ms (5.9x) | 1.65 ms (14.5x) | 87.49 ms (0.3x) | 0.75 ms (31.7x) | 0.19 ms (124.2x) | 0.22 ms (107.1x) | — |
| **512** | 242.74 ms (1.0x) | 23.21 ms (10.5x) | 19.48 ms (12.5x) | 5.84 ms (41.5x) | 4.31 ms (56.4x) | 1.04 ms (233.6x) | 0.19 ms (1271.8x) | 0.21 ms (1140.4x) | — |
| **1024** | 5401.61 ms (1.0x) | 179.68 ms (30.1x) | 187.88 ms (28.8x) | 46.97 ms (115.0x) | 189.71 ms (28.5x) | 2.68 ms (2012.6x) | 0.25 ms (21457.9x) | 0.20 ms (27622.6x) | — |
| **2048** | 65090.59 ms (1.0x) | 1519.36 ms (42.8x) | 1451.36 ms (44.9x) | 371.64 ms (175.2x) | 885.35 ms (73.5x) | 7.53 ms (8649.3x) | 0.87 ms (74651.2x) | 0.28 ms (235170.9x) | — |
| **4096** | — | 19645.57 ms | — | — | 9097.07 ms | 31.05 ms | 4.74 ms | 0.96 ms | — |
