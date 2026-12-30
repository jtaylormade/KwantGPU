# KwantGPU benchmark audit for the PRB draft

For Fig. 1(a) and the single-device sweeps of Table II, see the [lead timings](../results/lead-setup-20261228/README.md). The H100 solves the leads on each sweep.

**December 28 PRB revision.** For the updated 1D wire batches in main-text Figs. 1(b) and 7 and Table II see the [FP64 wire rerun](../results/chain-zaratan-20261227/README.md#prb-wire-benchmarks). It documents the matched disorder model, paired kernel measurements, CPU calibration and independent checks. The tables below describe earlier runs.

The figure numbers in this audit follow the benchmark filenames. Figures 1–5 here correspond to Figs. 4–8 of the paper. Figure 6 is Fig. S2 in the supplement.

**Use the H100 host as the common serial reference.** The H100 run's `metadata.json` identifies `gpu-a6-4.zaratan.umd.edu` as **Intel Xeon Platinum 8468**. The H100 batch and fixed-size scaling files identify that host. The A100 metadata give **AMD EPYC 7763**. The old plots and V100 summary call the common baseline “EPYC 9654.” The archived hardware records do not support that attribution. The figures retain the original H100-host serial times and say “1-core CPU.”

**Fig. 5(b) has a source gap.** The six RTX A6000 ratios for each accelerated mode are rounded labels from the archived Fig. 9. No RTX A6000 3D cuDSS timing file is present. Treat that panel as provisional. The L4 and T4 have full 3D records.

The figure tables below use unrounded JSON values and ratios, except for that panel. Supporting tables use up to nine significant digits where space matters. All × columns are dimensionless. Time in a batch or sweep column covers the full workload unless marked per evaluation. A dash means unavailable or inapplicable. The benchmark families use different input sets and serial probes.

## Reference conventions and timing

- **Figs. 1, 4 and 6.** For each large device, multiply throughput in evaluations/s by `paper-h100-final/batch_large/results.json → stock_kwant.median_ms_per_dev / 1000`. The CPU median covers eight disordered realizations. The stock timer encloses `kwant.smatrix` and transmission extraction after building the perturbed system. The reported full-batch CPU time is extrapolated. Use the same denominator for the measured 64-core rate on the Threadripper PRO 5995WX. Its saved `speedup` uses that workstation's own serial run.
- **Fig. 2.** Each geometry has its own stock Kwant probe on H100 host `gpu-a6-2`. Extrapolate per-point cost to the indicated point or device count. The archive specifies one CPU thread. The processor model of this separate node is unverified.
- **Fig. 3.** For each fixed system, multiply both GPU rates by the H100 scaling run's `stock_1core_s_per_dev`, the mean time of two stock calls on the base system without the batch disorder. The script measures one warmup and the median of three synchronized calls. The dashed 64-core guide is the nine-device median from Fig. 1 (34.22370439393683×). The archive contains no matched 64-core measurements for the four Fig. 3 geometries. The scaling field `speedup_vs_multicore` assumes eightfold CPU scaling.
- **Fig. 5.** Divide native FP64 median time by the mode's median on the same GPU and workload. No CPU normalization enters.
- **Local values.** The saved `speedup_vs_stock` and `speedup_vs_1core` use that run's local CPU. The common ratios below multiply each rate by the same serial time per evaluation for its workload. Use `cupy` for resident inputs and outputs. The separate `numpy` timings include transfers. The standard large-batch runner uses two warmups and five timed calls. Cross-GPU comparisons span different hosts, software revisions and GPU memory capacities.
- **Precision.** In `_kwantgpu/precision.py`, `auto_fp64` selects mixed on compute capabilities 7.5, 8.6, 8.7, 8.9, 12.0 and 12.1, and native double elsewhere. Fig. 4 assembles the corresponding modes. T4 and L4 use explicit mixed runs. The A6000 `float64` key records `effective_precision=mixed`. Native FP64 is used on V100, A100 and H100. A mixed request allows native small solves and retries. The dense path can use Ozaki INT8 operations. The 3D cuDSS mixed path uses FP32 LU and FP64 iterative refinement. “Exact” denotes a target accuracy, with finite validation samples.
- **Validation.** The 10,000-point test uses small systems. The thresholds apply to the largest absolute transmission entry error at a point. The separate large batches check only the first 8 or 2 devices. Do not extend those thresholds to every configuration, every FP32 solve or a bound on the full scattering matrix.

## Hardware and device table

The directory names below are relative to `results/`. The precision and host entries describe the specific Fig. 4 runs. All six use Kwant 1.5.0, NumPy 1.26.4 and CuPy 13.6.0. Top-level H100 and A100 `git_sha` values are null.

| GPU | Source directory | Host | GPU GiB | CC | Python | SciPy | Mode | Checked per device |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| T4 | paper-t4-colab | 3ceac5ee2434 | 14.56 | 7.5 | 3.12.3 | 1.14.1 | mixed | 2 |
| L4 | paper-l4-colab | 6e1f05f04e8c | 22.03 | 8.9 | 3.12.3 | 1.14.1 | mixed | 2 |
| RTX A6000 | paper-a6000-m2connect | PHYSLDREN0033091 | 47.39 | 8.6 | 3.11.18 | 1.17.1 | mixed | 2 |
| V100 | paper-v100-zaratan | gpu-a5-1.zaratan.umd.edu | 31.73 | 7.0 | 3.12.16 | 1.17.1 | float64 | 8 |
| A100 | paper-a100-final | gpu-b9-7.zaratan.umd.edu | 39.52 | 8.0 | 3.12.16 | 1.17.1 | float64 | 8 |
| H100 | paper-h100-final | gpu-a6-4.zaratan.umd.edu | 79.19 | 9.0 | 3.12.16 | 1.17.1 | float64 | 8 |

Large preset from `batch_large/results.json`, with dimensions and sweep lengths from `runner_large/results.json`. B counts independently disordered devices at a fixed midpoint. The sweep length instead counts parameter or energy points. The FP64 layout is from the H100 batch record.

| Device | Dim. | Sites | Orbitals | Leads | Sectors | Sweep points | B | Layout | Serial ms/device |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| majorana_3d | 3 | 1000 | 4000 | 2 | 4 | 24 | 64 | dense(3) | 135.63961698673666 |
| hall6 | 2 | 5760 | 5760 | 6 | 6 | 48 | 128 | btri_side | 122.65731004299596 |
| planar_jj | 2 | 680 | 2720 | 2 | 4 | 48 | 128 | diag_packed(2) | 90.17791750375181 |
| qpc | 2 | 8192 | 8192 | 2 | 2 | 48 | 256 | diag_1d(3) | 131.6340859630145 |
| rashba_spin | 2 | 1536 | 3072 | 2 | 4 | 64 | 256 | diag_packed(2) | 73.4992534853518 |
| ab_ring | 2 | 956 | 956 | 2 | 2 | 64 | 512 | dense(96) | 17.211607948411256 |
| graphene | 2 | 1502 | 1502 | 2 | 2 | 64 | 512 | dense(3) | 30.194171995390207 |
| rtd | 2 | 1280 | 1280 | 2 | 2 | 96 | 512 | diag_1d(3) | 22.66681205946952 |
| majorana_1d | 1 | 300 | 1200 | 2 | 4 | 101 | 512 | dense(8) | 23.00825947895646 |

## Fig. 1 and Fig. 4 · Large batches

One table supplies both figures. Fig. 1 uses the 64-core CPU, A100 and H100 columns. Fig. 4 uses the six GPU columns. Each column gives speedup over the same one-core stock run for that row. The ordering follows H100 speedup.

| Device | 64-core × | T4 × | L4 × | RTX A6000 × | V100 × | A100 × | H100 × |
|:---|---:|---:|---:|---:|---:|---:|---:|
| majorana_3d | 28.607988710660166 | 10.85999193493997 | 17.647662084860645 | 36.32352593831868 | 86.07080713434445 | 134.0330321379253 | 267.1001593019249 |
| hall6 | 34.22370439393683 | 17.141571757344803 | 30.212925572297866 | 52.35582306925276 | 160.68071419173387 | 248.97462091192733 | 446.83745288593724 |
| planar_jj | 32.778037379835425 | 23.662578012488876 | 39.39123536267685 | 70.7991380601727 | 171.947881720994 | 260.78352898491573 | 546.8633596398403 |
| qpc | 35.38856631207472 | 25.838371048647943 | 39.12212165069422 | 71.00185976229902 | 178.95277545757185 | 319.285522185793 | 627.0458566779498 |
| rashba_spin | 32.74902923994666 | 27.162622363738908 | 46.095156809286344 | 80.02579742285953 | 230.92653436431254 | 349.31644117076814 | 642.5850420105204 |
| ab_ring | 34.54276463626699 | 77.861026993475 | 140.42034671453888 | 189.05756074136224 | 434.01810750085593 | 658.4347551922152 | 1448.6440003853486 |
| graphene | 41.0871939192641 | 123.83170713551178 | 224.4455732556315 | 305.2411981271485 | 771.0123801033973 | 1054.775198589026 | 2325.798257362958 |
| rtd | 39.50758956165837 | 216.0098125207335 | 426.5353427874143 | 578.1189750585405 | 1253.4241215015163 | 1495.391734545176 | 2829.3237272828933 |
| majorana_1d | 33.61007386954605 | 387.45088886507324 | 1220.7064741032282 | 1706.3561476530303 | 1731.1822168790522 | 2101.160689755612 | 4121.510310394852 |

Measured CPU rates come from `paper-h100-final/scaling/cpu_multicore_64_all9_m2connect.json`. The shorter `cpu_multicore_64_m2connect.json` duplicates four records. The saved workload lengths differ from the GPU batch sizes. These comparisons use rates, with no assumption of identical wall-clock workloads.

| Device | CPU points | Local 1-core eval/s | 64-core eval/s | Local 64-core × | A100 / 64 cores | H100 / 64 cores |
|:---|---:|---:|---:|---:|---:|---:|
| majorana_3d | 128 | 6.710992645859964 | 210.911747955301 | 31.427801978804617 | 4.685160970018864 | 9.336558469851314 |
| hall6 | 128 | 8.328976038235952 | 279.01887284125297 | 33.49978095270738 | 7.274917351028675 | 13.056373084063345 |
| planar_jj | 128 | 11.86200586930573 | 363.481862158457 | 30.642529279049423 | 7.956044651573495 | 16.683834767247617 |
| qpc | 128 | 8.44161864049693 | 268.8404454908276 | 31.847025664144653 | 9.022279099135234 | 17.718882735975637 |
| rashba_spin | 128 | 13.752035915054847 | 445.5695491719987 | 32.40026072679302 | 10.666467045828597 | 19.6214989245149 |
| ab_ring | 256 | 62.196659480499335 | 2006.945820506881 | 32.2677429506664 | 19.06143767372095 | 41.93769710211309 |
| graphene | 256 | 36.381463031039296 | 1360.765710864234 | 37.402720987423734 | 25.671628991301965 | 56.606403005596505 |
| rtd | 256 | 54.42200536521113 | 1742.9707123350536 | 32.02694756722866 | 37.850745923422146 | 71.61468868828983 |
| majorana_1d | 256 | 40.89947495610451 | 1460.7829810110622 | 35.71642380687899 | 62.51580100392059 | 122.62723153754612 |

## Fig. 2(a) · H100 2D strips

Source `quadtree-h100/results.json`, FP64, 64 energies from 0.5 through 2.5. The serial estimate uses the mean of probes at 0.5 and 1.5158730158730158. Each path runs once before timing. GPU medians use three timed calls through 30,012 sites and two at 64,800 and 100,352 sites. The quadtree plan is built outside the timer. The chain benchmark disables automatic quadtree routing and raises the width cap of 160 for widths 180 and 224. The dashed line marks the first sampled system where quadtree is faster. The crossing lies between 3,003 and 10,011 sites. These data do not determine a sharper threshold.

| Sites | Points | Est. CPU ms | Quadtree ms | Chain ms | cuDSS ms | Quadtree × | Chain × | cuDSS × | Chain / quadtree time |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3003 | 64 | 4503.089122474194 | 9.45854396559298 | 7.576650939881802 | 40.98775994498283 | 476.0869261542713 | 594.3376774520436 | 109.8642406542493 | 0.8010377672761393 |
| 10011 | 64 | 13522.31952175498 | 24.115234962664545 | 26.095431996509433 | 138.79671704489738 | 560.7376226145163 | 518.187226161412 | 97.42535565434763 | 1.0821139431944433 |
| 30012 | 64 | 53835.394367575645 | 81.5487529616803 | 188.05259198416024 | 493.72603406663984 | 660.1620798894726 | 286.27839584423396 | 109.03900271199656 | 2.306014318484135 |
| 64800 | 64 | 155032.03251585364 | 260.0615690462291 | 1193.7734184321016 | 1236.6916544851847 | 596.1358807625082 | 129.86721778364964 | 125.36029652467498 | 4.590349211574178 |
| 100352 | 64 | 281452.667620033 | 416.9730800203979 | 3079.8025489784777 | 2477.94774902286 | 674.9900199942515 | 91.38659480406835 | 113.58297112238121 | 7.386094442422558 |

Companion 2D batches at energy 1.5 reuse the sweep CPU cost per point. Their direct solver checks compare GPU paths. At 64,800 sites the lifted-cap chain differs from quadtree by 1.69 × 10⁻⁷, while quadtree differs from cuDSS by 1.51 × 10⁻¹⁰.

| Sites | B | Est. CPU ms | Quadtree ms | Chain ms | cuDSS ms | Quadtree × | Chain × | cuDSS × | Chain / quadtree time |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3003 | 256 | 18012.356489896774 | 21.775492001324892 | 15.905329957604408 | 79.654645989649 | 827.1848226805091 | 1132.4729847106998 | 226.1306451884483 | 0.7304234483719898 |
| 10011 | 128 | 27044.63904350996 | 39.44790398236364 | 69.58128907717764 | 155.5252829566598 | 685.5786065490595 | 388.67689004026346 | 173.8922349432181 | 1.7638779770982516 |
| 30012 | 32 | 26917.697183787823 | 50.258285948075354 | 142.19582302030176 | 153.4033219795674 | 535.5872504605112 | 189.30019611015365 | 175.47010609961322 | 2.8293010861375616 |
| 64800 | 32 | 77516.01625792682 | 122.48039251426235 | 823.1061300029978 | 368.6486579827033 | 632.885106478577 | 94.17499570516442 | 210.27071326423712 | 6.720309374475187 |
| 100352 | 32 | 140726.3338100165 | 198.49167653592303 | 2237.4444545130245 | 823.7756545422599 | 708.978513688698 | 62.896012245651626 | 170.83089677882344 | 11.272233141262685 |

## Fig. 2(b) · H100 cubic cuDSS

Sources `quadtree-h100/cudss_3d_h100.json` for 12³–20³ and `cudss_3d_large_h100.json` for 24³–32³. Use the explicit cuDSS timing for the first three sizes, including 12³ where the automatic sweep takes the chain path. For larger cubes, the automatic route reports cuDSS. Small and large runs use five and three GPU repeats, respectively. Each batch uses the sweep-derived serial time per point. The batch accuracy check uses device 0. The 36³ run was skipped for time.

| Edge | Sites | Workload | B or points | CPU probes | CPU ms/pt | cuDSS ms | Speedup × | Max abs. ΔT vs CPU |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 1728 | Sweep | 64 | 4 | 119.5513557177037 | 126.03155197575688 | 60.70929577543264 | 7.549516567451064e-14 |
| 12 | 1728 | Batch | 64 | 4 | 119.5513557177037 | 63.296827021986246 | 120.87946783296658 | 2.0605739337042905e-13 |
| 16 | 4096 | Sweep | 64 | 4 | 612.9096977529116 | 412.99105901271105 | 94.98079873680518 | 9.14823772291129e-14 |
| 16 | 4096 | Batch | 64 | 4 | 612.9096977529116 | 217.475789017044 | 180.37051771823715 | 2.0605739337042905e-13 |
| 20 | 8000 | Sweep | 64 | 4 | 2119.964461569907 | 1096.9731790246442 | 123.68372184004507 | 2.3803181647963356e-13 |
| 20 | 8000 | Batch | 32 | 4 | 2119.964461569907 | 271.6215680120513 | 249.7550664578564 | 2.7000623958883807e-13 |
| 24 | 13824 | Sweep | 32 | 2 | 5619.529694493394 | 1175.2001459244639 | 153.0164464728946 | 4.050093593832571e-13 |
| 24 | 13824 | Batch | 16 | 2 | 5619.529694493394 | 439.93035797029734 | 204.37888289119823 | 7.815970093361102e-13 |
| 28 | 21952 | Sweep | 16 | 2 | 14567.368292540777 | 1190.8364890841767 | 195.72619315679773 | 6.927791673660977e-13 |
| 28 | 21952 | Batch | 8 | 2 | 14567.368292540777 | 561.4986961008981 | 207.54980759453952 | 1.2931877790833823e-12 |
| 32 | 32768 | Sweep | 16 | 1 | 33456.490461016074 | 2650.4315179772675 | 201.96856389060207 | 5.471179065352771e-13 |
| 32 | 32768 | Batch | 8 | 1 | 33456.490461016074 | 920.2214820543304 | 290.85598294294795 | 3.723243935382925e-12 |

## Fig. 3 · Fixed-size batches

Sources `paper-{h100,a100}-final/scaling/scaling.json`, `batch_scaling` with `float64` and `cupy`. The 100-site wire here differs from the 300-site large wire. The 1,024-site strip, 144-site Rashba system and 1,152-site Hall system are separate targets. The 2,048-device point is present on each curve.

| Target | B | H100 ms | A100 ms | H host ms/dev | A host ms/dev | H100 common × | A100 common × | A100 local × |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) majorana_1d | 1 | 2.2291369969025254 | 3.741344000445679 | 19.49517847970128 | 38.0956459994195 | 8.74561702882802 | 5.210742042800384 | 10.182342493735257 |
| (a) majorana_1d | 8 | 2.281961962580681 | 3.842033998807892 | 19.49517847970128 | 38.0956459994195 | 68.34532318901266 | 40.593453333833594 | 79.32391230528378 |
| (a) majorana_1d | 32 | 2.2753250086680055 | 3.84531999588944 | 19.49517847970128 | 38.0956459994195 | 274.1787256650625 | 162.23505768500877 | 317.02450596688243 |
| (a) majorana_1d | 128 | 2.299788990058005 | 3.8678129931213334 | 19.49517847970128 | 38.0956459994195 | 1085.0486093242955 | 645.1663639994096 | 1260.7234880791273 |
| (a) majorana_1d | 512 | 2.325375098735094 | 4.27066300471779 | 19.49517847970128 | 38.0956459994195 | 4292.4392658356865 | 2337.2322682872627 | 4567.199690107999 |
| (a) majorana_1d | 2048 | 2.9647599440068007 | 5.4913990024942905 | 19.49517847970128 | 38.0956459994195 | 13466.899944846475 | 7270.665545937032 | 14207.651451182683 |
| (a) majorana_1d | 8192 | 5.537946010008454 | 11.203232003026642 | 19.49517847970128 | 38.0956459994195 | 28838.219407897242 | 14255.21689299726 | 27856.205418484045 |
| (b) strip_16x64 | 1 | 4.109804984182119 | 6.772217006073333 | 22.279107477515936 | 41.95361500023864 | 5.420964635369344 | 3.2897805043069352 | 6.194960226852533 |
| (b) strip_16x64 | 8 | 4.459893913008273 | 7.172731988248415 | 22.279107477515936 | 41.95361500023864 | 39.96347520739713 | 24.84867134477334 | 46.7923408475032 |
| (b) strip_16x64 | 32 | 4.453871981240809 | 7.253484989632852 | 22.279107477515936 | 41.95361500023864 | 160.0700339577101 | 98.28812499088058 | 185.08560808031535 |
| (b) strip_16x64 | 128 | 4.643867956474423 | 7.675772998481989 | 22.279107477515936 | 41.95361500023864 | 614.0841608440221 | 371.5229407756086 | 699.6119766820311 |
| (b) strip_16x64 | 512 | 5.3725490579381585 | 9.559828991768882 | 22.279107477515936 | 41.95361500023864 | 2123.1826653372295 | 1193.212037402513 | 2246.928360184781 |
| (b) strip_16x64 | 2048 | 8.682399988174438 | 17.097560994443484 | 22.279107477515936 | 41.95361500023864 | 5255.184301126203 | 2668.6620465212027 | 5025.336862281825 |
| (b) strip_16x64 | 8192 | 32.14619809295982 | 60.31103999703191 | 22.279107477515936 | 41.95361500023864 | 5677.512716372555 | 3026.1532294053036 | 5698.525744189931 |
| (c) rashba12 | 1 | 3.73445195145905 | 5.974939005682245 | 50.244451966136694 | 78.22077700257068 | 13.454304036903244 | 8.409199143012769 | 13.091477072516005 |
| (c) rashba12 | 8 | 3.903519012965262 | 6.297978994552977 | 50.244451966136694 | 78.22077700257068 | 102.97262915692903 | 63.82295274035348 | 99.35984489020697 |
| (c) rashba12 | 32 | 3.8889049319550395 | 6.3310910045402125 | 50.244451966136694 | 78.22077700257068 | 413.4383563107792 | 253.95661849803727 | 395.3607462421943 |
| (c) rashba12 | 128 | 4.655816010199487 | 7.5775450095534325 | 50.244451966136694 | 78.22077700257068 | 1381.3453619250595 | 848.7300099909946 | 1321.306497514173 |
| (c) rashba12 | 512 | 9.049438056536019 | 15.938918993924744 | 50.244451966136694 | 78.22077700257068 | 2842.735565009124 | 1613.983948125174 | 2512.6570905204567 |
| (c) rashba12 | 2048 | 30.96899902448058 | 57.60701799590606 | 50.244451966136694 | 78.22077700257068 | 3322.6982100811965 | 1786.2517659560292 | 2780.8443636615484 |
| (c) rashba12 | 8192 | 121.94835802074522 | 228.49316900828853 | 50.244451966136694 | 78.22077700257068 | 3375.220111094666 | 1801.3779243074923 | 2804.3928314627856 |
| (d) hall24 | 1 | 8.909601951017976 | 15.695599999162368 | 35.79066653037444 | 53.72934799379436 | 4.017089284924243 | 2.2802993534674996 | 3.423210835945217 |
| (d) hall24 | 8 | 8.128355955705047 | 14.616992993978783 | 35.79066653037444 | 53.72934799379436 | 35.22549132977283 | 19.58852496959821 | 29.40651227837476 |
| (d) hall24 | 32 | 8.146731066517532 | 14.796652991208248 | 35.79066653037444 | 53.72934799379436 | 140.58415818819483 | 77.40272949919739 | 116.1978412836337 |
| (d) hall24 | 128 | 8.309517987072468 | 15.190947000519373 | 35.79066653037444 | 53.72934799379436 | 551.3202237500584 | 301.5747020729714 | 452.7273081112418 |
| (d) hall24 | 512 | 10.071914992295206 | 18.63430699449964 | 35.79066653037444 | 53.72934799379436 | 1819.3979275609256 | 983.3916157419067 | 1476.2784675031262 |
| (d) hall24 | 2048 | 27.983485953882337 | 50.79223299981095 | 35.79066653037444 | 53.72934799379436 | 2619.3764842238156 | 1443.1199560468165 | 2166.4277822103313 |
| (d) hall24 | 8192 | 107.288834056817 | 194.2675200116355 | 35.79066653037444 | 53.72934799379436 | 2732.783358066496 | 1509.2442637825748 | 2265.6943308835207 |

## Fig. 5 · Cubic cuDSS precision comparison

Panel (a) uses `paper-l4-colab/cudss_3d_l4.json`, direct batched cuDSS, three timed repeats after the initial warmup, with a shared point cache. Maxima compare the mode to native FP64. All six mixed cases report zero FP64 fallbacks. The FP32 mode can retry in FP64.

| GPU | Edge | Workload | FP64 ms | Mixed ms | FP32 ms | Mixed × | FP32 × | Mixed max Δ | FP32 max Δ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L4 | 12 | B=16 | 68.62707399977808 | 47.26698300009957 | 25.153025000236084 | 1.4519029911351335 | 2.728382530496191 | 1.0018652574217413e-12 | 0.00011755780278832617 |
| L4 | 16 | B=16 | 241.67866999960097 | 125.65141599998242 | 75.92418600006567 | 1.9234058611773606 | 3.183157867499454 | 2.948752353404416e-13 | 4.812915025809161e-05 |
| L4 | 20 | B=8 | 343.6027610000565 | 211.64710399989417 | 112.5291959997412 | 1.623470175146967 | 3.053454331983734 | 6.892264536872972e-13 | 0.00012434832792962425 |
| L4 | 12 | Sweep 32 | 180.51618900017274 | 144.06512100003965 | 93.49681000003329 | 1.2530179945506938 | 1.9307202994423924 | 2.842170943040401e-14 | 1.33514404296875e-05 |
| L4 | 16 | Sweep 32 | 676.794291999613 | 578.0460920000223 | 325.0803639998594 | 1.1708310139385683 | 2.0819291687513486 | 2.2737367544323206e-12 | 0.0006294250486504893 |
| L4 | 20 | Sweep 32 | 1721.4591599999949 | 1391.9030090000888 | 760.223890999896 | 1.2367666057684952 | 2.2644107615926403 | 1.9184653865522705e-12 | 0.00015258789043315346 |

Panel (b) reproduces the printed precision of `paper-h100-final/figures/fig9_mixed_precision_3d_cudss.pdf`. The A6000 directory contains only 2D quadtree, large-device and Majorana results. Neither raw 3D times, error bounds nor fallback counts can be verified for that GPU. Do not infer extra digits from bar heights.

| GPU | Edge | Workload | Native × | Mixed ≈ × | FP32 ≈ × |
|:---|---:|---:|---:|---:|---:|
| RTX A6000 | 12 | B=16 | 1.0 | 1.86 | 3.3 |
| RTX A6000 | 16 | B=16 | 1.0 | 1.95 | 3.7 |
| RTX A6000 | 20 | B=8 | 1.0 | 1.97 | 3.8 |
| RTX A6000 | 12 | Sweep 32 | 1.0 | 1.37 | 2.5 |
| RTX A6000 | 16 | Sweep 32 | 1.0 | 1.39 | 2.7 |
| RTX A6000 | 20 | Sweep 32 | 1.0 | 1.58 | 2.9 |

Independent T4 results from `paper-t4-colab/cudss_3d_t4.json` give a second fully recorded comparison, outside Fig. 5.

| GPU | Edge | Workload | FP64 ms | Mixed ms | FP32 ms | Mixed × | FP32 × | Mixed max Δ | FP32 max Δ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T4 | 12 | B=16 | 114.0801270000793 | 87.5926989999698 | 48.525124999969194 | 1.302393102421911 | 2.350949678133786 | 1.644906433284632e-12 | 0.00012327984924453972 |
| T4 | 16 | B=16 | 386.65257799993924 | 254.51343999998244 | 160.46285799984616 | 1.5191833405731576 | 2.409607948029381 | 6.892264536872972e-13 | 2.560052115896383e-05 |
| T4 | 20 | B=8 | 570.5946970001605 | 435.7490150000558 | 208.55548200006524 | 1.3094572273447076 | 2.7359371785776507 | 1.6697754290362354e-12 | 0.00025712140112688076 |
| T4 | 12 | Sweep 32 | 285.267345000193 | 246.92747799986137 | 138.36579700000584 | 1.1552677219679583 | 2.061689746926265 | 2.1316282072803006e-14 | 2.4795532173271795e-05 |
| T4 | 16 | Sweep 32 | 1124.9615060000906 | 1024.27663200001 | 476.76632299999255 | 1.0982985170749062 | 2.3595657908918795 | 3.11928260998684e-12 | 0.00015640258854432432 |
| T4 | 20 | Sweep 32 | 2884.537906999867 | 2712.305439000147 | 1464.28511299996 | 1.0635003954654942 | 1.9699291356518396 | 3.325340003357269e-12 | 0.00038528442391339013 |

## Fig. 6 · Zaratan evaluations per SU

Divide the Fig. 1 or 4 speedup by the assumed charge in SU/hour. One serial CPU core costs 1 SU/hour. The dashed line denotes its relative yield of 1. The resulting 64-core ratios differ from the older cost plot, which used the workstation's local speedup instead of normalizing by H100-host time. The 64-core marker represents the workstation's measured rate at an assumed charge of 64 SU/hour. This is a cost model. It does not measure a 64-core Zaratan run or include queue delays. To get absolute evaluations/SU multiply the reported ratio by 3,600 divided by the row's serial seconds per evaluation.

| Device | 64-core CPU (64) | H100 (144) | A100 (48) | V100 (12) | V100 / A100 | V100 / H100 |
|:---|---:|---:|---:|---:|---:|---:|
| majorana_3d | 0.4469998236040651 | 1.8548622173744787 | 2.7923548362067767 | 7.172567261195371 | 2.568644632191091 | 3.8669002980437 |
| hall6 | 0.5347453811552629 | 3.103037867263453 | 5.186971268998486 | 13.390059515977823 | 2.5814794070689366 | 4.3151453797070225 |
| planar_jj | 0.5121568340599285 | 3.797662219721113 | 5.4329901871857444 | 14.328990143416165 | 2.63740401689157 | 3.773108116094758 |
| qpc | 0.5529463486261675 | 4.354485115819096 | 6.651781712204021 | 14.912731288130987 | 2.2419153143240713 | 3.424683031744809 |
| rashba_spin | 0.5117035818741665 | 4.462396125073059 | 7.277425857724336 | 19.243877863692713 | 2.644324825826574 | 4.312453965161519 |
| ab_ring | 0.5397306974416717 | 10.06002778045381 | 13.71739073317115 | 36.16817562507133 | 2.6366658447375193 | 3.5952361578309455 |
| graphene | 0.6419874049885016 | 16.151376787242764 | 21.974483303938044 | 64.2510316752831 | 2.9238927162291315 | 3.9780529252485812 |
| rtd | 0.617306086900912 | 19.648081439464537 | 31.153994469691167 | 104.45201012512636 | 3.3527646102250146 | 5.316142975432056 |
| majorana_1d | 0.525157404211657 | 28.62159937774203 | 43.77418103657525 | 144.265184739921 | 3.295668389989549 | 5.040430579575185 |

## Supporting table · Local batch times and accuracy

Use `batch_large/results.json` for H100, A100, V100 and RTX A6000 and `batch_large_mixed/results.json` for T4 and L4. The latter two files contain device-resident timings only. Their separate `batch_large` data do not enter Fig. 4. The max error covers the checked subset. All plotted batches report zero nonfinite entries across the entire output.

| GPU | Device | Local CPU ms/dev | CuPy ms | NumPy ms | Eval/s | Local × | Max abs. ΔT |
|:---|---:|---:|---:|---:|---:|---:|---:|
| T4 | majorana_3d | 264.954261 | 799.350086 | — | 80.0650442 | 21.2135746 | 1.59428026e-13 |
| T4 | hall6 | 191.814731 | 915.909924 | — | 139.751734 | 26.8064412 | 9.89208715e-13 |
| T4 | planar_jj | 209.211236 | 487.807095 | — | 262.398807 | 54.8967788 | 3.27027294e-12 |
| T4 | qpc | 198.436648 | 1304.197 | — | 196.289364 | 38.9510035 | 1.72803993e-11 |
| T4 | rashba_spin | 120.614505 | 692.709586 | — | 369.563241 | 44.5746873 | 1.8354207e-11 |
| T4 | ab_ring | 26.2856435 | 113.180414 | — | 4523.7509 | 118.909704 | 1.26565425e-14 |
| T4 | graphene | 42.098362 | 124.842146 | — | 4101.1791 | 172.652922 | 6.25055563e-14 |
| T4 | rtd | 34.8304895 | 53.726299 | — | 9529.78354 | 331.927026 | 3.46389584e-14 |
| T4 | majorana_1d | 38.1695785 | 30.404444 | — | 16839.6436 | 642.762097 | 1.13242749e-14 |
| L4 | majorana_3d | 211.212469 | 491.902862 | — | 130.106988 | 27.4802183 | 1.59872116e-13 |
| L4 | hall6 | 176.452936 | 519.649633 | — | 246.319812 | 43.4638541 | 1.28119737e-12 |
| L4 | planar_jj | 131.159349 | 293.028978 | — | 436.816867 | 57.2926156 | 2.37854181e-12 |
| L4 | qpc | 165.147984 | 861.362436 | — | 297.20358 | 49.082572 | 1.72732939e-11 |
| L4 | rashba_spin | 94.256222 | 408.194921 | — | 627.15136 | 59.1129179 | 7.63833441e-13 |
| L4 | ab_ring | 24.9051965 | 62.756883 | — | 8158.46765 | 203.18824 | 1.15463195e-14 |
| L4 | graphene | 39.29537 | 68.87824 | — | 7433.40713 | 292.098483 | 8.54316617e-14 |
| L4 | rtd | 31.9798245 | 27.208549 | — | 18817.615 | 601.784025 | 1.77635684e-14 |
| L4 | majorana_1d | 32.480511 | 9.650337 | — | 53055.142 | 1723.25812 | 1.04360964e-14 |
| RTX A6000 | majorana_3d | 123.804341 | 238.98934 | 239.095782 | 267.794371 | 33.1541057 | 2.79332113e-13 |
| RTX A6000 | hall6 | 112.004625 | 299.873725 | 300.665624 | 426.846334 | 47.8087635 | 1.18749455e-12 |
| RTX A6000 | planar_jj | 80.0940575 | 163.035508 | 163.053931 | 785.105046 | 62.8822487 | 8.5442764e-13 |
| RTX A6000 | qpc | 122.145598 | 474.611878 | 473.900763 | 539.388102 | 65.8838822 | 6.83897383e-13 |
| RTX A6000 | rashba_spin | 69.186998 | 235.121792 | 234.320382 | 1088.79742 | 75.3306248 | 6.83897383e-13 |
| RTX A6000 | ab_ring | 15.386423 | 46.611959 | 45.8849129 | 10984.3056 | 169.009171 | 1.84297022e-14 |
| RTX A6000 | graphene | 26.5345405 | 50.6465581 | 50.1706139 | 10109.2753 | 268.244976 | 1.03916875e-13 |
| RTX A6000 | rtd | 20.7210395 | 20.0744281 | 20.5979331 | 25505.0853 | 528.49188 | 1.58983937e-13 |
| RTX A6000 | majorana_1d | 21.0602815 | 6.90373394 | 6.98210497 | 74162.7653 | 1561.88871 | 1.15463195e-14 |
| V100 | majorana_3d | 193.60598 | 100.85807 | 101.032056 | 634.555074 | 122.853657 | 8.74855743e-14 |
| V100 | hall6 | 182.594696 | 97.7101438 | 98.9560522 | 1309.99705 | 239.198513 | 2.12466711e-11 |
| V100 | planar_jj | 130.98897 | 67.129489 | 65.3351545 | 1906.76261 | 249.764872 | 2.79598567e-12 |
| V100 | qpc | 191.295568 | 188.308485 | 192.946836 | 1359.4714 | 260.060854 | 1.48681067e-12 |
| V100 | rashba_spin | 108.303683 | 81.4796314 | 82.0445195 | 3141.88952 | 340.278206 | 2.99760217e-12 |
| V100 | ab_ring | 24.2797378 | 20.3040913 | 19.8699795 | 25216.5927 | 612.25226 | 1.66977543e-13 |
| V100 | graphene | 43.8583773 | 20.0508013 | 21.2858692 | 25535.139 | 1119.92976 | 1.83852933e-13 |
| V100 | rtd | 32.6095726 | 9.25896317 | 10.1834722 | 55297.7683 | 1803.23659 | 2.31814568e-13 |
| V100 | majorana_1d | 33.3740562 | 6.80473074 | 7.12316111 | 75241.7721 | 2511.12313 | 1.48769885e-13 |
| A100 | majorana_3d | 182.595161 | 64.767135 | 63.432846 | 988.15549 | 180.43241 | 1.76747506e-13 |
| A100 | hall6 | 167.336727 | 63.059181 | 63.537744 | 2029.83924 | 339.666654 | 1.20037313e-11 |
| A100 | planar_jj | 119.348085 | 44.261896 | 38.991777 | 2891.87793 | 345.140092 | 3.71436215e-12 |
| A100 | qpc | 171.972588 | 105.542919 | 106.855056 | 2425.55353 | 417.128717 | 1.4157564e-12 |
| A100 | rashba_spin | 99.3376455 | 53.864653 | 53.981735 | 4752.65291 | 472.11735 | 2.76001444e-12 |
| A100 | ab_ring | 23.7273865 | 13.383776 | 11.910063 | 38255.2727 | 907.69764 | 1.61870517e-13 |
| A100 | graphene | 40.0652385 | 14.656598 | 15.160098 | 34933.0725 | 1399.60188 | 1.53654867e-13 |
| A100 | rtd | 31.2354595 | 7.76078101 | 8.223394 | 65972.7416 | 2060.6889 | 3.37507799e-13 |
| A100 | majorana_1d | 32.341433 | 5.606534 | 5.292701 | 91322.0182 | 2953.48493 | 1.22124533e-14 |
| H100 | majorana_3d | 135.639617 | 32.5006751 | 32.636449 | 1969.18987 | 267.100159 | 7.99360578e-14 |
| H100 | hall6 | 122.65731 | 35.136123 | 35.655375 | 3642.9745 | 446.837453 | 2.12980744e-11 |
| H100 | planar_jj | 90.1779175 | 21.107235 | 21.235607 | 6064.27133 | 546.86336 | 4.04654088e-12 |
| H100 | qpc | 131.634086 | 53.7414061 | 55.151577 | 4763.55233 | 627.045857 | 1.47526436e-12 |
| H100 | rashba_spin | 73.4992535 | 29.2814299 | 29.682991 | 8742.74243 | 642.585042 | 1.23123733e-12 |
| H100 | ab_ring | 17.2116079 | 6.08316693 | 6.83084596 | 84166.6859 | 1448.644 | 1.66977543e-13 |
| H100 | graphene | 30.194172 | 6.64692908 | 7.169566 | 77028.0522 | 2325.79826 | 1.83852933e-13 |
| H100 | rtd | 22.6668121 | 4.101831 | 4.56851197 | 124822.305 | 2829.32373 | 2.31814568e-13 |
| H100 | majorana_1d | 23.0082595 | 2.85823108 | 3.078799 | 179131.773 | 4121.51031 | 1.48769885e-13 |

## Supporting table · Single-device sweeps

Sources `runner/results.json` (medium, five repeats) and `runner_large/results.json` (large, three repeats), one warmup. Cold measures the first evaluation after constructing the Scan. Fresh clears the lead cache before each timed call. Cached reuses it. Each speedup uses that run's local one-core time over the cached FP64 median. The eight-worker stock times are measured. The validation error in the runner comes from a fresh-lead output. All times below are seconds per sweep.

| H100 preset | Device | Pts | 1c s | 8c s | Cold s | Fresh s | Cached s | Local × | Max ΔT | FP32 cached s | FP32 max ΔT |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| medium | qpc | 24 | 0.88349008 | 0.3466928 | 13.0465272 | 0.00559523189 | 0.00345585996 | 255.64985 | 2.81552559e-13 | 0.00281492493 | 0.000137329469 |
| medium | rtd | 48 | 0.567192819 | 0.130173196 | 0.083523222 | 0.00380571 | 0.00186816591 | 303.609447 | 6.97220059e-14 | 0.00193535106 | 3.95408512e-06 |
| medium | ab_ring | 32 | 0.376517514 | 0.114024329 | 0.165334463 | 0.00379497104 | 0.00221194106 | 170.22041 | 6.22835117e-14 | 0.00211594696 | 1.70969437e-05 |
| medium | graphene | 32 | 0.567958471 | 0.138608468 | 0.128526805 | 0.0103431741 | 0.00199140992 | 285.204198 | 4.37760939e-13 | 0.00196303206 | 8.65168779e-05 |
| medium | hall6 | 24 | 1.03580713 | 0.237341747 | 0.834246675 | 0.0380509921 | 0.0112210689 | 92.3091314 | 5.04929432e-12 | 0.09478996 | 0.000154557649 |
| medium | rashba_spin | 32 | 0.884489626 | 0.174802345 | 0.10322171 | 0.005790225 | 0.00359162292 | 246.264612 | 4.66515715e-13 | 0.003278099 | 0.000172104822 |
| medium | majorana_1d | 48 | 0.914144625 | 0.170195512 | 0.12461838 | 0.00500351493 | 0.00199830299 | 457.460469 | 1.67588166e-12 | 0.00207058701 | 0.00086179694 |
| medium | planar_jj | 24 | 1.04648926 | 0.196999721 | 0.136601904 | 0.0171820649 | 0.00866620801 | 120.755151 | 1.8174795e-11 | 0.00641188794 | 0.000181073551 |
| medium | majorana_3d | 16 | 0.473426057 | 0.122516098 | 0.093825058 | 0.020199068 | 0.00734210003 | 64.4810143 | 5.72852876e-12 | 0.00487508206 | 3.17897374e-06 |
| large | qpc | 48 | 6.46413445 | 0.991070206 | 0.412079131 | 0.019720819 | 0.0155417251 | 415.921296 | 1.13615783e-11 | 0.00921199494 | 0.00209587885 |
| large | rtd | 96 | 2.14169141 | 0.364956606 | 0.042966429 | 0.00611816603 | 0.00287736801 | 744.323077 | 5.89750471e-13 | 0.00263563392 | 9.84925256e-05 |
| large | ab_ring | 64 | 1.09622278 | 0.214913961 | 0.561129149 | 0.00460524904 | 0.00299299404 | 366.262934 | 1.04360964e-13 | 0.039860594 | 1.35000309e-05 |
| large | graphene | 64 | 1.96698406 | 0.37669796 | 0.086722109 | 0.015524456 | 0.00335952698 | 585.494348 | 8.26894109e-13 | 0.00486482598 | 0.000345507416 |
| large | hall6 | 48 | 6.14221347 | 0.934707717 | 0.70228951 | 0.0700354279 | 0.02399384 | 255.991266 | 1.01956221e-11 | 0.166536778 | 0.000565519921 |
| large | rashba_spin | 64 | 4.99975396 | 0.729891011 | 0.379688323 | 0.0155060169 | 0.012959457 | 385.799649 | 1.70144343e-09 | 0.024827953 | 0.000829718199 |
| large | majorana_1d | 101 | 2.63514011 | 0.412324709 | 0.145660346 | 0.00573183794 | 0.00219966203 | 1197.97499 | 8.81739126e-13 | 0.00222886004 | 0.000861169633 |
| large | planar_jj | 48 | 4.49810677 | 0.668724119 | 0.267474214 | 0.0224032911 | 0.0133794531 | 336.195115 | 6.98996416e-12 | 0.011203124 | 0.000335079445 |
| large | majorana_3d | 24 | 3.60967778 | 0.55018801 | 0.561866734 | 0.031574982 | 0.013773551 | 262.073142 | 1.17714727e-11 | 0.009922222 | 1.5191325e-05 |

| A100 preset | Device | Pts | 1c s | 8c s | Cold s | Fresh s | Cached s | Local × | Max ΔT | FP32 cached s | FP32 max ΔT |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| medium | qpc | 24 | 1.27646343 | 0.292063845 | 45.0400379 | 0.010077219 | 0.006047788 | 211.06286 | 2.28261854e-13 | 0.004597312 | 0.000137329469 |
| medium | rtd | 48 | 0.777608374 | 0.19992573 | 4.40374444 | 0.005944294 | 0.00337965501 | 230.085133 | 2.93098879e-14 | 0.002891685 | 3.0004108e-06 |
| medium | ab_ring | 32 | 0.533737398 | 0.198521972 | 1.22473733 | 0.00627935499 | 0.00344330599 | 155.007252 | 3.33066907e-14 | 0.00326699301 | 1.70969437e-05 |
| medium | graphene | 32 | 0.782025166 | 0.217340571 | 0.662907899 | 0.014889927 | 0.003047017 | 256.652708 | 4.39204229e-13 | 0.00301674299 | 8.65168779e-05 |
| medium | hall6 | 24 | 1.5020364 | 0.321872705 | 27.2253878 | 0.06255013 | 0.021264215 | 70.6368141 | 5.02176078e-12 | 0.17029935 | 0.000155094091 |
| medium | rashba_spin | 32 | 1.32939984 | 0.286944059 | 5.16947507 | 0.009952304 | 0.006396924 | 207.818608 | 4.56745752e-13 | 0.005728562 | 0.000172104822 |
| medium | majorana_1d | 48 | 1.36448078 | 0.294271509 | 7.0931351 | 0.00815359999 | 0.003357808 | 406.360573 | 1.32072131e-12 | 0.003495668 | 0.00086179694 |
| medium | planar_jj | 24 | 1.46737688 | 0.333752738 | 1.58635741 | 0.029640124 | 0.01571439 | 93.3779092 | 1.29141142e-11 | 0.011218745 | 0.000181073546 |
| medium | majorana_3d | 16 | 0.675318382 | 0.22250748 | 6.30928509 | 0.032897432 | 0.013343956 | 50.6085588 | 5.72197845e-12 | 0.00854124101 | 3.17897374e-06 |
| large | qpc | 48 | 8.35866423 | 1.37039047 | 0.647029668 | 0.038505628 | 0.031512869 | 265.246057 | 4.96491737e-12 | 0.015149705 | 0.00209587885 |
| large | rtd | 96 | 2.94812731 | 0.527849884 | 0.514329025 | 0.00889022001 | 0.004676707 | 630.385292 | 4.34652314e-13 | 0.004302741 | 9.84925258e-05 |
| large | ab_ring | 64 | 1.53698902 | 0.399606162 | 1.08918235 | 0.007558415 | 0.00500359401 | 307.177005 | 8.57092175e-14 | 0.046785245 | 1.35000309e-05 |
| large | graphene | 64 | 2.64974088 | 0.497845943 | 0.131960758 | 0.021657748 | 0.00626622699 | 422.86066 | 5.73763259e-13 | 0.00839821099 | 0.000350544009 |
| large | hall6 | 48 | 8.31864095 | 1.43343686 | 6.78145805 | 0.107874517 | 0.045260847 | 183.793311 | 1.59423585e-11 | 0.275359905 | 0.000284783057 |
| large | rashba_spin | 64 | 7.01217848 | 1.25737572 | 0.657587837 | 0.028349247 | 0.024026929 | 291.846639 | 1.89278104e-09 | 0.045068704 | 0.000716298656 |
| large | majorana_1d | 101 | 3.81742599 | 0.618526961 | 5.21123229 | 0.00926562899 | 0.003718108 | 1026.71197 | 6.10733686e-13 | 0.00374016901 | 0.000860454378 |
| large | planar_jj | 48 | 6.00600358 | 1.08617844 | 0.438268003 | 0.039959451 | 0.024754723 | 242.620512 | 7.7537976e-12 | 0.018424465 | 0.000890511261 |
| large | majorana_3d | 24 | 5.0165056 | 0.834062872 | 0.989148537 | 0.051126137 | 0.023901572 | 209.881827 | 1.34114941e-11 | 0.015887066 | 1.44760694e-05 |

## Supporting tables · Random validation and scattering matrices

Both `validation/validation.json` files use seed 20261219 and the same 10,000 small-preset points, with 1,112 for the QPC and 1,111 for each other device. These are repeated checks on the same inputs across GPUs. A point fails if the maximum entrywise absolute error exceeds the tolerance or is nonfinite. Percentiles aggregate finite matrix-entry errors. Overall p99 below is the maximum of per-device p99 values. The S-matrix subset contains ten points per device. The 1D Majorana record omits the conservation and unitarity checks with Hermiticity checking disabled.

| GPU | Mode | Points | Tolerance | Failures | Nonfinite | Max p99 | Max ΔT | Max conservation residual |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| H100 | fp64 | 10000 | 1e-08 | 0 | 0 | 4.039990564308482e-12 | 3.1659830312946724e-10 | 1.106581493104386e-11 |
| H100 | fp32 | 10000 | 0.001 | 0 | 0 | 0.00013036118266568106 | 0.0009564288268440468 | 0.00043214112520217896 |
| A100 | fp64 | 10000 | 1e-08 | 0 | 0 | 4.0680792068314986e-12 | 8.383986838111923e-10 | 4.2525982735242e-12 |
| A100 | fp32 | 10000 | 0.001 | 0 | 0 | 0.00012993411540034743 | 0.0009564288268487098 | 0.0004874325204582419 |

| GPU | Device | Sites | Points | FP64 med | p95 | p99 | max | FP32 med | p95 | p99 | max |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H100 | qpc | 512 | 1112 | 1.86517468e-14 | 1.44440016e-13 | 2.96469516e-13 | 1.30206956e-12 | 6.40924227e-07 | 8.47980774e-06 | 5.39211692e-05 | 0.000730155171 |
| H100 | rtd | 21 | 1111 | 2.22044605e-16 | 3.55271368e-15 | 1.48686619e-14 | 1.53133062e-12 | 6.58946662e-08 | 1.25077741e-06 | 6.02801628e-06 | 5.80922558e-05 |
| H100 | ab_ring | 164 | 1111 | 1.11022302e-15 | 1.61926028e-14 | 5.73807668e-14 | 2.24731345e-12 | 3.92735762e-07 | 7.28486326e-06 | 2.23474955e-05 | 0.000149356519 |
| H100 | graphene | 276 | 1111 | 7.43849426e-15 | 1.11727294e-13 | 7.37350181e-13 | 5.01620967e-11 | 1.52958658e-06 | 3.00331295e-05 | 0.000130361183 | 0.000956428827 |
| H100 | hall6 | 384 | 1111 | 7.77156117e-16 | 4.08562073e-14 | 3.85924973e-13 | 2.58282284e-11 | 1.25341922e-07 | 6.63547273e-06 | 2.90751448e-05 | 0.000261152607 |
| H100 | rashba_spin | 108 | 1111 | 3.33066907e-15 | 2.54241073e-14 | 9.3328123e-14 | 1.04074527e-11 | 3.12867643e-07 | 5.10512231e-06 | 2.48809985e-05 | 0.000456128493 |
| H100 | majorana_1d | 40 | 1111 | 1.6479873e-16 | 8.60422844e-15 | 2.9365399e-14 | 7.73825448e-13 | 1.81022584e-07 | 1.30790744e-05 | 4.72210821e-05 | 0.000321591148 |
| H100 | planar_jj | 84 | 1111 | 1.27623606e-14 | 7.15039139e-13 | 4.03999056e-12 | 3.16598303e-10 | 4.25799731e-07 | 6.41706882e-06 | 2.83257796e-05 | 0.00041250469 |
| H100 | majorana_3d | 32 | 1111 | 0 | 3.4139358e-15 | 2.00325867e-14 | 7.32236494e-12 | 0 | 4.21628056e-07 | 3.80823975e-06 | 3.09274055e-05 |
| A100 | qpc | 512 | 1112 | 1.75692794e-14 | 1.27298172e-13 | 2.74553713e-13 | 3.93107769e-12 | 6.40924207e-07 | 8.47980775e-06 | 5.39211692e-05 | 0.000730155171 |
| A100 | rtd | 21 | 1111 | 2.22044605e-16 | 3.55271368e-15 | 1.49122381e-14 | 1.53133062e-12 | 6.59780662e-08 | 1.25077741e-06 | 6.02801628e-06 | 5.80922558e-05 |
| A100 | ab_ring | 164 | 1111 | 1.15649135e-15 | 1.66533454e-14 | 5.59208235e-14 | 2.52464716e-12 | 3.92735768e-07 | 7.28486325e-06 | 2.23474955e-05 | 0.000149356519 |
| A100 | graphene | 276 | 1111 | 7.10542736e-15 | 1.12694576e-13 | 5.83195159e-13 | 8.93152219e-11 | 1.53720647e-06 | 2.9920797e-05 | 0.000129934115 | 0.000956428827 |
| A100 | hall6 | 384 | 1111 | 8.2355997e-16 | 4.2771342e-14 | 3.20887761e-13 | 1.7681856e-11 | 1.27723361e-07 | 6.72456962e-06 | 3.10885432e-05 | 0.000335973327 |
| A100 | rashba_spin | 108 | 1111 | 3.44169138e-15 | 2.73184253e-14 | 9.76996262e-14 | 1.04336539e-11 | 3.12867637e-07 | 5.10512231e-06 | 2.48809986e-05 | 0.000456128493 |
| A100 | majorana_1d | 40 | 1111 | 1.63064007e-16 | 7.99360578e-15 | 2.615963e-14 | 3.44169138e-13 | 1.81401047e-07 | 1.30813206e-05 | 4.71365808e-05 | 0.000321114311 |
| A100 | planar_jj | 84 | 1111 | 1.28785871e-14 | 7.10820292e-13 | 4.06807921e-12 | 8.38398684e-10 | 4.26382949e-07 | 6.41444483e-06 | 2.83257796e-05 | 0.00041274311 |
| A100 | majorana_3d | 32 | 1111 | 0 | 3.77475828e-15 | 1.98244199e-14 | 2.11097806e-12 | 0 | 4.2387196e-07 | 3.78213902e-06 | 3.09870101e-05 |

| GPU | Device | Raw ΔS | Sector ΔT | Gram out | Gram in | Aligned SV | GPU unitarity |
|:---|---:|---:|---:|---:|---:|---:|---:|
| H100 | qpc | 4.43221686e-13 | 6.15063556e-13 | 3.72923914e-13 | 4.35230755e-13 | 5.15842689e-13 | 1.10621465e-13 |
| H100 | rtd | 2.34004359e-15 | 1.33226763e-15 | 1.33227672e-15 | 1.33227682e-15 | 7.24837974e-16 | 1.11022753e-15 |
| H100 | ab_ring | 5.60680215e-14 | 4.06341627e-14 | 2.13644895e-14 | 2.35367284e-14 | 3.83594591e-14 | 8.882961e-16 |
| H100 | graphene | 1.91853638e-13 | 2.66453526e-14 | 2.94909913e-14 | 3.70814491e-14 | 4.44992147e-14 | 1.48215424e-13 |
| H100 | hall6 | 4.85982395e-13 | 3.9779291e-13 | 4.66293671e-13 | 4.70535104e-13 | 7.69046899e-13 | 4.90011715e-13 |
| H100 | rashba_spin | 2.35112192e-14 | 3.28626015e-14 | 2.67563818e-14 | 2.58828729e-14 | 4.70656272e-14 | 6.61824923e-15 |
| H100 | majorana_1d | 5.45311951e-14 | 2.93098879e-14 | 2.77556551e-15 | 1.88737916e-15 | 7.82810128e-14 | — |
| H100 | planar_jj | 1.51763174e-12 | 2.08388862e-12 | 1.68296285e-12 | 1.63229364e-12 | 3.71205483e-12 | 3.31478242e-14 |
| H100 | majorana_3d | 9.25892888e-15 | 8.21565038e-15 | 2.88665365e-15 | 3.33073302e-15 | 6.9750273e-15 | 1.69864213e-14 |
| A100 | qpc | 1.88665336e-12 | 9.29478716e-13 | 4.53395234e-13 | 4.08862787e-13 | 1.57028881e-12 | 1.10554109e-13 |
| A100 | rtd | 2.39149358e-15 | 1.33226763e-15 | 1.55431223e-15 | 1.55431223e-15 | 7.69388833e-16 | 1.33226763e-15 |
| A100 | ab_ring | 5.97653018e-14 | 5.1403326e-14 | 1.17683641e-14 | 1.37667655e-14 | 4.73112813e-14 | 1.11022302e-15 |
| A100 | graphene | 1.67450683e-13 | 1.35447209e-14 | 3.29209532e-14 | 3.52037561e-14 | 4.84264829e-14 | 1.05032804e-13 |
| A100 | hall6 | 6.86794411e-13 | 5.22359933e-13 | 1.05027098e-12 | 9.6347028e-13 | 1.51840232e-12 | 9.53576327e-13 |
| A100 | rashba_spin | 2.68923957e-14 | 2.15383267e-14 | 2.76991835e-14 | 2.89768209e-14 | 6.98007868e-14 | 6.97406907e-15 |
| A100 | majorana_1d | 5.81869148e-14 | 3.15303339e-14 | 1.3744616e-15 | 1.40165657e-15 | 8.38305126e-14 | — |
| A100 | planar_jj | 1.37946723e-12 | 1.02917674e-12 | 1.38752734e-12 | 1.58658492e-12 | 3.51406174e-12 | 3.33617593e-14 |
| A100 | majorana_3d | 7.54706715e-15 | 9.99200722e-15 | 7.77156117e-15 | 6.77236045e-15 | 6.94095714e-15 | 2.00950367e-14 |

Ten edge cases passed per GPU. The API audit records GPU wrapping for `smatrix` and CPU delegation for `greens_function`, `wave_function` and `ldos`. The validation jobs set `run_upstream_kwant=false`. Count upstream tests separately.

## Supporting table · Majorana wire

For the fixed 100-site wire at B = 8,192, use Fig. 3 for H100 and A100 and `majorana/majorana_batch_peak.json` for the other four GPUs. T4 and L4 have float64 records here. The precision mix therefore differs from Fig. 4. These rates describe one fixed batch size.

| GPU | Mode | Batch ms | Eval/s | Common × | Local × | Relative eval/SU |
|:---|---:|---:|---:|---:|---:|---:|
| T4 | float64 | 104.42707299989706 | 78447.09005688663 | 1529.3400218722047 | 2583.621257217343 | — |
| L4 | float64 | 29.801284999848576 | 274887.4754911281 | 5358.980396534053 | 9118.234035930971 | — |
| RTX A6000 | mixed | 24.41477798856795 | 335534.4866881791 | 6541.304704081004 | 6140.454908581409 | — |
| V100 | float64 | 23.004598915576935 | 356102.7092914457 | 6942.285874741913 | 10949.57226217562 | 578.5238228951595 |
| A100 | float64 | 11.203232003026642 | 731217.5627342955 | 14255.21689299726 | 27856.205418484045 | 296.9836852707762 |
| H100 | float64 | 5.537946010008454 | 1479248.8018472926 | 28838.219407897242 | 28838.219407897242 | 200.26541255484196 |

The separate `majorana/majorana_demo.json` workload has 32 disorder realizations × 16 chemical potentials × 32 Zeeman energies × 32 biases = 524,288 evaluations. The common CPU estimate is 9,777.23062133789 s from 64 H100-host checks. Each local speedup uses its own 64-sample CPU extrapolation. The GPU column measures the loop after warmup, including device-to-host transfer and conductance evaluation. All six phase-slice JSON files contain finite conductances. The nearest saved “zero bias” slice is actually −0.008064516129032251 meV.

| GPU | Mode | GPU s | Eval/s | Common × | Local × | Max validation Δ | FP32 s | FP32 max Δ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| T4 | fp64 | 12.9631985 | 40444.3393 | 754.229799 | 1746.0308 | 1.81077375e-13 | 17.0482816 | 0.00018688232 |
| L4 | fp64 | 7.37925073 | 71048.9478 | 1324.96252 | 2218.48492 | 1.80633286e-13 | 10.8610182 | 0.000186733309 |
| RTX A6000 | mixed | 4.49446321 | 116651.973 | 2175.39452 | 2030.36591 | 3.00204306e-13 | 3.6179084 | 0.000186801787 |
| V100 | fp64 | 5.22904737 | 100264.534 | 1869.79194 | 3274.34929 | 4.4941828e-13 | 53.9362422 | 0.000186950798 |
| A100 | fp64 | 4.80143166 | 109194.098 | 2036.31569 | 3128.91681 | 1.28097533e-12 | 10.354959 | 0.000186801787 |
| H100 | fp64 | 2.99439533 | 175089.774 | 3265.17695 | 3265.17695 | 4.4941828e-13 | 14.0701211 | 0.000186950798 |

## Supporting tables · 2D cross-GPU comparisons

The native runs use `quadtree-h100/results.json`, `quadtree_a100.json` and `quadtree_v100.json`. Mixed results come from the dedicated `quadtree_*_mixed.json` reruns. For 10,011 sites the native batches have B = 128 and the mixed batches B = 32. For larger systems both have B = 32. Native batch energy is 1.5 and the mixed reruns use 1.5158730158730158. Normalize by workload count when comparing rates. The common column applies the H100 probe per point to the indicated count. The local column uses the native run's own probe. Mixed reruns include sampled checks, with fallback slices accumulated across timed repeats.

| GPU | Sites | Work | Count | ms | ms/eval | Common × | Local × | Mixed max ΔT | Fallback slices |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T4 | 10011 | Sweep | 64 | 498.402975 | 7.78754648 | 27.1312978 | — | 9.16600129e-13 | 0 |
| T4 | 10011 | Batch | 32 | 257.782511 | 8.05570347 | 26.2281554 | — | 1.06936682e-12 | 3 |
| T4 | 30012 | Sweep | 64 | 1909.98183 | 29.843466 | 28.1863385 | — | 1.97530881e-12 | 96 |
| T4 | 30012 | Batch | 32 | 996.93574 | 31.1542419 | 27.0004335 | — | 1.39124268e-11 | 30 |
| T4 | 64800 | Sweep | 64 | 5614.33613 | 87.724002 | 27.6136001 | — | 2.08899564e-12 | 46 |
| T4 | 64800 | Batch | 32 | 2729.01812 | 85.2818162 | 28.4043612 | — | 1.44595447e-11 | 24 |
| L4 | 10011 | Sweep | 64 | 293.445876 | 4.58509181 | 46.0811367 | — | 5.68434189e-13 | 0 |
| L4 | 10011 | Batch | 32 | 152.668092 | 4.77087787 | 44.2866592 | — | 1.21502808e-12 | 3 |
| L4 | 30012 | Sweep | 64 | 1194.32785 | 18.6613726 | 45.0758931 | — | 1.88293825e-12 | 96 |
| L4 | 30012 | Batch | 32 | 610.453636 | 19.0766761 | 44.0945808 | — | 1.21218591e-11 | 27 |
| L4 | 64800 | Sweep | 64 | 3434.47731 | 53.6637079 | 45.1399205 | — | 1.83320026e-12 | 50 |
| L4 | 64800 | Batch | 32 | 1614.53693 | 50.4542792 | 48.0112995 | — | 1.36992639e-11 | 24 |
| RTX A6000 | 10011 | Sweep | 64 | 178.868506 | 2.79482041 | 75.5992199 | — | 4.19220214e-13 | 0 |
| RTX A6000 | 10011 | Batch | 32 | 96.811229 | 3.02535091 | 69.8385903 | — | 4.79616347e-13 | 3 |
| RTX A6000 | 30012 | Sweep | 64 | 720.95338 | 11.2648966 | 74.6725043 | — | 2.53308485e-12 | 96 |
| RTX A6000 | 30012 | Batch | 32 | 383.768214 | 11.9927567 | 70.1405072 | — | 9.82680604e-12 | 27 |
| RTX A6000 | 64800 | Sweep | 64 | 2214.36022 | 34.5993784 | 70.0121106 | — | 8.1286089e-12 | 60 |
| RTX A6000 | 64800 | Batch | 32 | 1058.76634 | 33.0864482 | 73.2135252 | — | 2.46487275e-11 | 28 |
| RTX A6000 | 100352 | Sweep | 64 | 3652.67326 | 57.0730197 | 77.0538856 | — | 3.19744231e-12 | 48 |
| RTX A6000 | 100352 | Batch | 32 | 1902.47358 | 59.4522993 | 73.970191 | — | 9.82609549e-11 | 42 |
| V100 | 10011 | Sweep | 64 | 78.1431608 | 1.22098689 | 173.045464 | 277.873059 | — | — |
| V100 | 10011 | Batch | 128 | 141.327243 | 1.10411909 | 191.361824 | 307.285115 | — | — |
| V100 | 30012 | Sweep | 64 | 271.756738 | 4.24619904 | 198.101415 | 294.758338 | — | — |
| V100 | 30012 | Batch | 32 | 148.230799 | 4.63221245 | 181.593147 | 270.195416 | — | — |
| V100 | 64800 | Sweep | 64 | 825.882528 | 12.9044145 | 187.716809 | 277.562244 | — | — |
| V100 | 64800 | Batch | 32 | 375.157343 | 11.723667 | 206.622682 | 305.516888 | — | — |
| V100 | 100352 | Sweep | 64 | 1353.08413 | 21.1419396 | 208.008254 | 308.857604 | — | — |
| V100 | 100352 | Batch | 32 | 629.835309 | 19.6823534 | 223.433542 | 331.761587 | — | — |
| A100 | 10011 | Sweep | 64 | 53.053101 | 0.828954703 | 254.882736 | 335.631589 | — | — |
| A100 | 10011 | Batch | 128 | 87.955499 | 0.687152336 | 307.480935 | 404.89331 | — | — |
| A100 | 30012 | Sweep | 64 | 157.961022 | 2.46814097 | 340.814422 | 419.211435 | — | — |
| A100 | 30012 | Batch | 32 | 93.405116 | 2.91890988 | 288.182257 | 354.472375 | — | — |
| A100 | 64800 | Sweep | 64 | 462.194917 | 7.22179558 | 335.425654 | 406.089848 | — | — |
| A100 | 64800 | Batch | 32 | 226.146655 | 7.06708298 | 342.768793 | 414.979968 | — | — |
| A100 | 100352 | Sweep | 64 | 827.559022 | 12.9306097 | 340.099812 | 418.727317 | — | — |
| A100 | 100352 | Batch | 32 | 387.280952 | 12.1025297 | 363.370141 | 447.377501 | — | — |
| H100 | 3003 | Sweep | 64 | 9.45854397 | 0.147789749 | 476.086926 | 476.086926 | — | — |
| H100 | 3003 | Batch | 256 | 21.775492 | 0.0850605156 | 827.184823 | 827.184823 | — | — |
| H100 | 10011 | Sweep | 64 | 24.115235 | 0.376800546 | 560.737623 | 560.737623 | — | — |
| H100 | 10011 | Batch | 128 | 39.447904 | 0.30818675 | 685.578607 | 685.578607 | — | — |
| H100 | 30012 | Sweep | 64 | 81.548753 | 1.27419927 | 660.16208 | 660.16208 | — | — |
| H100 | 30012 | Batch | 32 | 50.2582859 | 1.57057144 | 535.58725 | 535.58725 | — | — |
| H100 | 64800 | Sweep | 64 | 260.061569 | 4.06346202 | 596.135881 | 596.135881 | — | — |
| H100 | 64800 | Batch | 32 | 122.480393 | 3.82751227 | 632.885106 | 632.885106 | — | — |
| H100 | 100352 | Sweep | 64 | 416.97308 | 6.51520438 | 674.99002 | 674.99002 | — | — |
| H100 | 100352 | Batch | 32 | 198.491677 | 6.20286489 | 708.978514 | 708.978514 | — | — |

The separate Colab three-mode quadtree runs below use `quadtree_l4.json` and `quadtree_t4.json`. Within-GPU comparisons use the same run for all modes.

| GPU | Sites | Workload | Count | FP64 ms | Mixed ms | FP32 ms | Mixed × | FP32 × | Mixed max Δ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L4 | 10011 | sweep64 | 64 | 305.160991 | 284.983303 | 170.925464 | 1.07080305 | 1.7853454 | 4.26325641e-14 |
| L4 | 10011 | batch_devices | 32 | 156.089694 | 149.223116 | 178.294947 | 1.04601551 | 0.875457755 | 2.87840862e-11 |
| L4 | 30012 | sweep64 | 64 | 1212.97946 | 1113.63898 | 742.832314 | 1.08920349 | 1.63291155 | 7.67386155e-13 |
| L4 | 30012 | batch_devices | 32 | 620.044674 | 566.720311 | 794.953599 | 1.09409291 | 0.779975932 | 9.99023086e-12 |
| L4 | 64800 | sweep64 | 64 | 3745.25144 | 3286.55508 | 1874.7003 | 1.13956753 | 1.99778677 | 1.13686838e-13 |
| L4 | 64800 | batch_devices | 32 | 1750.38455 | 1524.10797 | 2230.04266 | 1.14846493 | 0.784910794 | 7.33280103e-11 |
| T4 | 10011 | sweep64 | 64 | 549.016806 | 537.631631 | 294.806483 | 1.02117653 | 1.86229557 | 40.9999436 |
| T4 | 10011 | batch_devices | 32 | 279.19291 | 270.107082 | 313.499065 | 1.03363787 | 0.890570152 | 24.9911275 |
| T4 | 30012 | sweep64 | 64 | 2075.91658 | 2066.73706 | 1190.36036 | 1.00444155 | 1.74393961 | 92.2587638 |
| T4 | 30012 | batch_devices | 32 | 1032.43972 | 1029.94627 | 1299.4918 | 1.00242096 | 0.79449499 | 37.1972404 |
| T4 | 64800 | sweep64 | 64 | 6506.84805 | 6277.55527 | 3048.77216 | 1.03652581 | 2.13425199 | 107.901996 |
| T4 | 64800 | batch_devices | 32 | 3055.56023 | 2913.20573 | 3799.4454 | 1.04886524 | 0.80421217 | 49.7151895 |

The H100 2D auxiliary memory measurements include lazy maps and cache storage. The baseline differs across calls. Use the incremental peak for the increase over each baseline, in MiB. Associated call times include setup and should stay separate from Fig. 2.

| Sites | Workload | Method | Baseline MiB | Peak MiB | Increment MiB |
|:---|---:|---:|---:|---:|---:|
| 64800 | sweep64 | quadtree | 969.0 | 16047.0 | 15078.0 |
| 64800 | sweep64 | cudss | 1097.0 | 20347.0 | 19250.0 |
| 64800 | batch_devices | quadtree | 20047.0 | 27561.0 | 7514.0 |
| 64800 | batch_devices | cudss | 1053.0 | 8813.0 | 7760.0 |
| 100352 | sweep64 | quadtree | 5437.0 | 26187.0 | 20750.0 |
| 100352 | sweep64 | cudss | 1231.0 | 35671.0 | 34440.0 |
| 100352 | batch_devices | quadtree | 35331.0 | 45485.0 | 10154.0 |
| 100352 | batch_devices | cudss | 1231.0 | 14915.0 | 13684.0 |

## Supporting table · Guarded FP32 scaling

Source `quadtree-h100/fp32_scaling_h100.json`. This rerun reports selective FP64 retries. At 32³ the older `cudss_3d_large_h100.json` records FP32 versus FP64 errors of 8,902.26 and 185.45. The guarded rerun retries every point of that sweep and batch. At 24³ and 28³ its sweep errors exceed 0.001. The small-device validation tolerance does not generalize to this series.

| System | Workload | Count | Median ms | Retries | Max abs. Δ vs FP64 |
|:---|---:|---:|---:|---:|---:|
| 2D_39x77 | sweep64 | 64 | 19.211126 | 6 | 3.814697272730427e-06 |
| 2D_39x77 | batch_devices | 256 | 29.88489 | 83 | 4.840899183733427e-05 |
| 2D_71x141 | sweep64 | 64 | 34.10279 | 16 | 1.5258789076710855e-05 |
| 2D_71x141 | batch_devices | 128 | 67.64538 | 114 | 9.666897905447058e-05 |
| 2D_122x246 | sweep64 | 64 | 105.536832 | 20 | 0.0007247924807955997 |
| 2D_122x246 | batch_devices | 32 | 91.270255 | 32 | 1.890820968242224e-06 |
| 2D_180x360 | sweep64 | 64 | 305.810438 | 16 | 0.0004959106446165151 |
| 2D_180x360 | batch_devices | 32 | 248.126503 | 32 | 1.902644299889289e-06 |
| 2D_224x448 | sweep64 | 64 | 563.188147 | 18 | 9.1552734375e-05 |
| 2D_224x448 | batch_devices | 32 | 388.787882 | 32 | 1.8672574384481777e-06 |
| 3D_16^3 | sweep | 64 | 356.32011 | 0 | 0.0005378723149362941 |
| 3D_16^3 | batch_devices | 64 | 190.792629 | 0 | 0.00017191655113890647 |
| 3D_20^3 | sweep | 64 | 923.464498 | 0 | 0.00012207031241473487 |
| 3D_20^3 | batch_devices | 32 | 275.907612 | 0 | 0.00025674779805484604 |
| 3D_24^3 | sweep | 32 | 989.836669 | 0 | 0.001594543454103814 |
| 3D_24^3 | batch_devices | 16 | 352.660608 | 0 | 0.0001434523934591425 |
| 3D_28^3 | sweep | 16 | 993.174792 | 0 | 0.002197265624033662 |
| 3D_28^3 | batch_devices | 8 | 457.524397 | 0 | 0.00024293119540175212 |
| 3D_32^3 | sweep | 16 | 5121.68721 | 16 | 7.105427357601002e-15 |
| 3D_32^3 | batch_devices | 8 | 1966.31313 | 8 | 4.353154338332388e-06 |

## Archive coverage and exclusions

Read 52 JSON files and 18 CSV files (446 data rows). Checked CSV and JSON agreement on device identities and key timing or error fields, allowing the batch CSV's printed rounding. H100 and A100 scaling CSVs include skipped size rows. Use JSON for calculations. To rebuild the graphics, run `.env/bin/python3 paper/make_prb_figures.py` from the repository root.

| Directory under results | JSON files | CSV files | CSV data rows |
|:---|---:|---:|---:|
| paper-h100-final | 11 | 7 | 205 |
| paper-a100-final | 10 | 7 | 205 |
| paper-v100-zaratan | 5 | 1 | 9 |
| paper-a6000-m2connect | 5 | 1 | 9 |
| paper-l4-colab | 8 | 1 | 9 |
| paper-t4-colab | 9 | 1 | 9 |
| quadtree-h100 | 4 | 0 | 0 |

The H100 and A100 `scaling_size.csv` series uses eight-point scans of wires, QPCs and BdG structures, including skipped 3D rows. It does not supply Fig. 2. The medium batch runs use different systems from Fig. 1. The T4 `logs/verify_ozaki_t4_fix.json` reports a passing kernel check, separate from transport validation. The older manuscript's Ozaki microbenchmark table does not have a corresponding raw timing series in these seven directories. The RTX A6000 native FP64 and mixed microbenchmark comparisons in that manuscript require separate provenance.
