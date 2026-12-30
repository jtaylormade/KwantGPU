# Standard Kwant benchmark suite (v2, commit `43a62ec`)

Refreshed benchmark comparison on an idle **NVIDIA RTX A6000** (`m2connect:~/KwantGPU-test`), running the optimized `_kwantgpu/` solver at commit `43a62ec` with `./run.sh` and single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`).

- **Protocol:** 3 fresh-process GPU trials per benchmark (1 first call + 2 warm repeats per process; medians report the median of 3 first calls and the median of 6 pooled warm calls). Stock serial Kwant 1.5 / MUMPS timing JSONs and reference `.npz` arrays are reused verbatim from `results/standard/`, `results/wide-leads/`, `results/widths/`, and `results/compiled/`.
- **Rashba results:** `rashba12`, `rashba`, `rashba12_map`, and `rashba_map` are referenced directly from [`../wide-leads-v2/`](../wide-leads-v2/) (`compile --fresh-leads` and `--prime-gate`, 3 trials each) without modifying or duplicating that directory.
- **Correctness:** Every single run (all trials, all warm repeats, all outputs) passed `np.testing.assert_allclose(..., atol=1e-8, rtol=0)`. For `hall` (`full`) and `nonlinear-full`, every complex scattering-matrix element and shape matched Kwant within `1.06e-11`.
- **Artifacts:** This directory stores only `.json` results and `run.log` (no `.npz` reference arrays). Majorana runs used `--repeat 11/12/13` so `results/compiled/` was left untouched; their JSONs were moved here as `three-axes-mu90-nonlinear{,-full}-{11,12,13}.json`.

## 96-point standard models

Previous GPU numbers come from [`../standard/README.md`](../standard/README.md) (1 process, 2 warm repeats for non-Rashba cases) and [`../wide-leads/README.md`](../wide-leads/README.md) (3 processes, 6 pooled warm repeats for Rashba cases).

| Model | Orbitals | Stock (s) | Prev first (s) | New first (s) | First speedup | Δ first | Prev warm | New warm | Warm speedup | Δ warm | Max abs ΔT | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Three-terminal cavity (`cavity`, `scan`) | 4,495 | 5.818 | 0.717 | **0.638** | 9.11× | −11.0% | 19.35 ms | **19.04 ms** | 305.5× | −1.6% | 1.03e-13 | 0 |
| Disordered strip, energy sweep (`energy`, `scan`) | 2,064 | 4.414 | 0.638 | **0.598** | 7.38× | −6.2% | 18.58 ms | **21.21 ms** | 208.1× | +14.2% | 1.63e-11 | 0 |
| Etched constriction (`etched`, `scan`) | 572 | 2.493 | 0.567 | **0.519** | 4.81× | −8.6% | 24.26 ms | **25.28 ms** | 98.6× | +4.2% | 1.00e-13 | 0 |
| Smooth QPC (`qpc`, `scan`) | 1,152 | 2.565 | 0.666 | **0.551** | 4.65× | −17.2% | 22.86 ms | **24.56 ms** | 104.4× | +7.4% | 1.75e-13 | 0 |
| Graphene junction (`graphene`, `scan`) | 616 | 1.915 | 0.592 | **0.499** | 3.84× | −15.8% | 17.42 ms | **18.67 ms** | 102.5× | +7.2% | 6.31e-13 | 2/run\* |
| Rashba wire, width 12 (`rashba12`, fresh leads) | 576 | 6.082 | 0.947 | **0.798** | 7.62× | −15.8% | 213.5 ms | **51.7 ms** | 117.5× | −75.8% | 1.11e-11 | 0 |
| Rashba wire, width 24 (`rashba`, fresh leads) | 2,304 | 21.585 | 2.609 | **1.601** | 13.48× | −38.6% | 1.297 s | **0.294 s** | 73.4× | −77.3% | 8.35e-12 | 0 |
| Hall junction with probe (`hall`, `full`) | 1,152 | 3.628 | 3.785 | **3.753** | 0.97× | −0.8% | 2.830 s | **2.948 s** | 1.2× | +4.2% | 1.92e-12† | 0 |

\* Expected: graphene uses Kwant to project its two rectangular 44×11 leads onto the device boundary (`blocks=2`, `unique_blocks=2`, `spectral_blocks=0`, `lead_fallbacks=2` per run, identical to `results/standard/graphene-96-scan-1.json`).  
† `hall` (`full`) also checked all complex S-matrix entries: max abs ΔS = **8.36e-13** across all 9 runs (`mode_misses=96`, `lead_groups=96`, `method=general`).

### Rashba new-gate sweep with cached leads (96 points, [`../wide-leads-v2/`](../wide-leads-v2/))

Same `vg=1.75` priming then `vg=2.0` timed sweep as [`../wide-leads/README.md`](../wide-leads/README.md) (`compile --prime-gate`, 3 trials in v2 vs 1 trial in v1).

| Model | Stock (s) | Prev prep (s) | New prep (s) | Prev new gate | New new gate | Speedup vs stock | Δ new gate | Max abs ΔT | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rashba12`, new gate (cached leads) | 6.082 | 0.987 | 0.751 | 30.90 ms | **22.04 ms** | 275.9× | −28.7% | 1.11e-11 | 0 |
| `rashba`, new gate (cached leads) | 21.585 | 2.647 | 1.629 | 341.3 ms | **182.2 ms** | 118.5× | −46.6% | 8.35e-12 | 0 |

## Large sweeps

Previous GPU numbers come from [`../standard/README.md`](../standard/README.md), [`../wide-leads/README.md`](../wide-leads/README.md), [`../widths/README.md`](../widths/README.md), and [`../nonlinear/README.md`](../nonlinear/README.md).

| Model | Points | Stock (s) | Prev first (s) | New first (s) | First speedup | Δ first | Prev warm (s) | New warm (s) | Warm speedup | Δ warm | Max abs ΔT / ΔG | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Smooth QPC (`qpc`, `scan`) | 3,072 | 79.303 | 1.084 | **1.012** | 78.34× | −6.6% | 0.492 | **0.488** | 162.5× | −0.8% | 2.51e-12 | 0 |
| Etched constriction (`etched`, `scan`) | 3,072 | 79.334 | 1.060 | **1.046** | 75.81× | −1.3% | 0.510 | **0.515** | 154.1× | +0.9% | 4.80e-12 | 0 |
| Rashba map, width 12 (`rashba12_map`, fresh leads) | 768 | 47.827 | 1.156 | **0.905** | 52.87× | −21.8% | 0.413 | **0.178** | 268.4× | −56.8% | 1.80e-11 | 0 |
| Rashba map, width 24 (`rashba_map`, fresh leads) | 768 | 173.853 | 4.902 | **2.865** | 60.69× | −41.6% | 3.571 | **1.456** | 119.4× | −59.2% | 2.46e-11 | 0 |
| Disordered 2D strip (`w16-l129-p3072`) | 3,072 | 146.929 | 1.034 | **0.944** | 155.58× | −8.7% | 0.389 | **0.389** | 377.4× | +0.1% | 3.19e-10 | 0 |
| Majorana nonlinear (`nonlinear`, conductances) | 5,670 | 160.187 | 0.918 | **0.794** | 201.84× | −13.5% | 0.122 | **0.121** | 1,320.1× | −0.7% | 3.51e-11 | 0 |
| Majorana nonlinear (`nonlinear-full`, full S & G) | 5,670 | 160.187 | 1.723 | **1.623** | 98.72× | −5.8% | 0.621 | **0.638** | 251.1× | +2.7% | 3.51e-11‡ | 0 |

‡ `nonlinear-full` also checked all complex S-matrix entries: max abs ΔS = **1.06e-11** across all 9 runs (`fallbacks=0`, `mode_misses=63` first / `0` warm, `compiled=True`, `coefficient_count=6`).

## Trial ranges (new GPU runs)

| Case | First range (s) | Warm range |
|---|---:|---:|
| `cavity` (96) | 0.5892 – 0.6908 | 15.42 – 28.73 ms |
| `energy` (96) | 0.5777 – 0.6102 | 20.70 – 23.64 ms |
| `etched` (96) | 0.5170 – 0.5402 | 24.66 – 26.61 ms |
| `qpc` (96) | 0.5318 – 0.5522 | 23.79 – 25.33 ms |
| `graphene` (96) | 0.4711 – 0.5164 | 15.53 – 23.08 ms |
| `hall` (96, `full`) | 3.6123 – 3.8009 | 2.8824 – 3.0533 s |
| `rashba12` (96, fresh) | 0.7683 – 0.8508 | 49.1 – 58.2 ms |
| `rashba` (96, fresh) | 1.5746 – 1.6475 | 291.5 – 297.2 ms |
| `rashba12_map` (768, fresh) | 0.9029 – 0.9508 | 177.2 – 179.5 ms |
| `rashba_map` (768, fresh) | 2.7580 – 2.9211 | 1.4509 – 1.4634 s |
| `qpc` (3,072) | 0.9811 – 1.0406 | 0.4688 – 0.5080 s |
| `etched` (3,072) | 1.0418 – 1.0665 | 0.5094 – 0.5199 s |
| `w16-l129-p3072` | 0.9310 – 0.9942 | 0.3846 – 0.3916 s |
| `nonlinear` (5,670) | 0.7877 – 0.8699 | 0.1203 – 0.1222 s |
| `nonlinear-full` (5,670) | 1.6179 – 1.6588 | 0.6073 – 0.7145 s |

## Key takeaways: speedups and regressions

### Major improvements
- **First-call latency improved on every single benchmark** (−0.8% on `hall` up to −41.6% on `rashba_map`). In particular, `cavity` (−11.0%), `qpc` 96 (−17.2%), `graphene` 96 (−15.8%), `nonlinear` (−13.5%), `w16-l129-p3072` (−8.7%), and all four Rashba sweeps (−15.8% to −41.6%) dropped substantially.
- **Wide-lead Rashba sweeps saw transformative gains** (from `results/wide-leads-v2/`):
  - `rashba12` (96, fresh leads) warm: 213.5 → **51.7 ms** (−75.8%, **4.13× faster than previous GPU**, now **117.5×** vs stock).
  - `rashba` (96, fresh leads) warm: 1.297 → **0.294 s** (−77.3%, **4.41× faster than previous GPU**, jumping from 16.6× to **73.4×** vs stock).
  - `rashba12_map` (768) warm: 0.413 → **0.178 s** (−56.8%, **268.4×** vs stock).
  - `rashba_map` (768) warm: 3.571 → **1.456 s** (−59.2%, now **119.4×** vs stock).
  - Cached-lead new-gate sweeps: `rashba12` 30.90 → **22.04 ms** (−28.7%, **275.9×**); `rashba` 341.3 → **182.2 ms** (−46.6%, now **118.5×**).
- **Large sweeps held or extended peak speedups:** `qpc` 3,072 first 73.1× → **78.3×**, `w16-l129-p3072` first 142.1× → **155.6×**, Majorana `nonlinear` first 174.5× → **201.8×** (warm **1,320×**).

### Small warm-call regressions / host variance to note
- `energy` (96) warm: 18.58 → **21.21 ms** (+14.2%, 237.6× → 208.1×).
- `qpc` (96) warm: 22.86 → **24.56 ms** (+7.4%, 112.2× → 104.4×).
- `graphene` (96) warm: 17.42 → **18.67 ms** (+7.2%, 109.9× → 102.5×).
- `etched` (96) warm: 24.26 → **25.28 ms** (+4.2%, 102.8× → **98.6×**, dipping slightly under 100×).
- `hall` (96, `full`) warm: 2.830 → **2.948 s** (+4.2%, 1.3× → 1.2×).
- `nonlinear-full` (5,670) warm: 0.621 → **0.638 s** (+2.7%, 258× → 251.1×). Note trial 11's second warm repeat spiked to 0.715 s while the other five warm repeats were 0.607–0.643 s.
- `etched` (3,072) warm (+0.9%, 0.510 → 0.515 s) and `w16-l129-p3072` warm (+0.1%, 0.3890 → 0.3894 s) are within run-to-run noise.

For the 96-point non-Rashba models, the previous baseline came from a single process (2 warm repeats), whereas v2 pools 6 warm repeats across 3 processes; the +1.0 to +2.6 ms differences on ~20 ms warm batches reflect small absolute jitter and slightly higher overhead on short CPU-bound launch paths rather than any algorithmic regression. Still, the `energy` (+14.2%) and `hall` (+4.2%) deltas are reproducible across all 3 trials (`energy` warm range 20.70–23.64 ms, all above 18.58 ms; `hall` warm range 2.882–3.053 s, all above 2.830 s) and are worth flagging if investigating further.

## Verification

- Local and remote `_kwantgpu/*.py` md5sums matched identically across all 20 files at commit `43a62ec`.
- GPU was verified idle (`0 %`, `102 MiB / 49140 MiB`) prior to running.
- Zero modifications were made to `_kwantgpu/`, no `Scan.batch_devices` changes were made, and nothing was committed or pushed.
