# Batched transport benchmarks

These measurements are separate from the rectangular-wire study in the PRB draft. The test computer was an RTX A6000 with a Threadripper PRO 5995WX. All BLAS and OpenMP thread limits were one. Stock means serial Kwant 1.5 with its default MUMPS backend. The GPU runs used the same Kwant installation. Inputs, outputs and intermediate matrices use double precision.

The [updated example](../../examples/three_axes.py) uses the [automatic nonlinear compiler](../nonlinear/README.md). The following measurements used explicit coefficients.

## Public Scan benchmark

The [original benchmark](../../benchmark_three_axes.py) builds a 300-site disordered Majorana wire and supplies 5,670 bias, magnetic field and chemical potential combinations. The parent gap and complex self-energy are evaluated in Python and passed as real coefficients. The device is dissipative, so the scan sets `check_hermiticity=False`. The four observables are the two local and two nonlocal differential conductances in e²/h. Bias, field and chemical potential have lengths 7, 9 and 90. All four conductances were checked at every point.

| Method | First call with setup | Speedup vs stock | Warm call | Maximum absolute error in G |
|---|---:|---:|---:|---:|
| Serial stock Kwant | 160.187 s | 1.00× | — | reference |
| Stock, precalculate 63 mode sets | 85.898 s | 1.86× | — | 0 |
| CPU Scan, conductances | 39.854 s | 4.02× | 40.195 s | 3.20e-11 |
| CUDA Scan, full S and conductances | 1.588 s | 100.9× | 634.3 ms | 3.20e-11 |
| CUDA Scan, conductances | 742.8 ms | 215.7× | 132.4 ms | 3.20e-11 |

The conductance-only GPU calculation was 115.6× faster than stock with mode reuse and 53.7× faster than CPU Scan on first use. The same comparison for the full S calculation gives 54.1× against stock with mode reuse. The largest absolute S entry difference was 9.13e-12. These are different output requirements. The sector calculation uses the retarded lead self-energy and returns probabilities and reflection deficits. It does not recover scattering phases. The public example's saved array was independently checked against the stock run with maximum difference 3.20e-11.

These measurements use the existing serial stock reference and one process each for the CPU controls. The CUDA figures use the medians of trials 5–7 in separate processes and six warm repeats with populated CUDA disk caches. The GPU first calls ranged from 0.722 to 0.775 s for probabilities and 1.542 to 1.602 s for full S. Timers include the grid, model, lazy compilation, device startup, transfers and extraction, excluding imports, validation and file I/O.

Run from a fresh checkout or separate copy to preserve earlier measurements. These commands use the current public API.

```bash
export OMP_NUM_THREADS=1
for method in stock precalculated surface-cpu; do
    ./run.sh benchmark_three_axes.py "$method" --mu-count 90
done
for i in 5 6 7; do
    for method in surface scan; do
        ./run.sh benchmark_three_axes.py "$method" --mu-count 90 --repeat "$i"
    done
done
```

## Earlier three-axis sweep

The extended run increased the chemical-potential axis from 9 to 90 points, keeping the same seven biases, nine fields, disorder profile and complex self-energy. The 5,670-point stock run took 160.187 s. It was measured once. All GPU trials were checked against those same 5,670 independent Kwant results.

| Output | First call including setup | Speedup | Warm call | Warm speedup | Maximum absolute error |
|---|---:|---:|---:|---:|---:|
| Full complex S and four conductances | 1.572 s | 102× | 647 ms | 248× | 9.13e-12 in S |
| Four conductances via general surface solver | 750 ms | 214× | 132 ms | 1,212× | 3.20e-11 in e²/h |

Both paths include the host observable extraction. These are medians of trials 2–4 and their six repeats, with a populated CUDA disk cache. The full S first calls ranged from 1.563 to 1.642 s, so one came in below 100×. Trial 1 preceded the reuse of Kwant channel offsets within each group. The surface method used no CPU mode fallbacks on this grid. It batches the same equations used for the 2D strip, with no wire-specific lead formula. The independent stock run did not precalculate modes. The speedups include eliminating repeated work in the serial baseline.

To reproduce, run the following from the repository root after configuring the environment described below.

```bash
./run.sh benchmark_three_axes.py stock --mu-count 90
for i in 2 3 4; do
    ./run.sh benchmark_three_axes.py scan --mu-count 90 --repeat "$i"
    ./run.sh benchmark_three_axes.py surface --mu-count 90 --repeat "$i"
done
```

## Matched comparisons

Stock computes the requested conductances from complete scattering matrices at each point. The ordinary GPU batch assembles Kwant's mode-matching equations for each point and solves with cuDSS. The compiled scan batches the block elimination on the GPU and reconstructs Kwant scattering matrices using the actual lead modes. The surface method instead computes contact Green functions and transmission probabilities, including the normal-reflection deficit on each diagonal. It cannot return a phase-resolved scattering matrix.

| Device and output | Stock wall time | First call including setup | Subsequent call | Speedup with setup | Warm speedup |
|---|---:|---:|---:|---:|---:|
| Three axes, 567 points, ordinary cuDSS batch | 16.068 s | 13.450 s | — | 1.19× | — |
| Three axes, 567 points, compiled full S | 16.068 s | 1.011 s | 92.9 ms | 15.9× | 173× |
| Three axes, 567 points, general surface method | 16.068 s | 608 ms | 22.5 ms | 26.4× | 715× |
| 2D strip, 468 points, general surface method | 9.106 s | 579 ms | 17.6 ms | 15.7× | 517× |

The denominator for both speedups is the corresponding GPU wall time. The numerator is the median complete stock run, including model construction. First calls include building the model, creating the grid, compilation, accelerator initialization, host transfers and observable extraction. The timers start after imports and stop before validation and file output. Setup excludes process launch and teardown. The repetitions run in separate Python processes with a shared on-disk CUDA kernel cache. First-use kernel compilation can add seconds. For example the first three-axis surface run took 2.376 s, the next two took 0.608 and 0.569 s. First-call columns use medians over three processes. Each warm column uses the median of the next two solves in each process, six solves in all. Those runs reuse the parameter grid and plan and recompute the result. The surface method also recomputes all lead self-energies. The compiled full S path can reuse the lead modes. Stock does not reuse lead modes in this table.

The majorana-20 runs provide a separate changed-input control. The second 20×20 map replaces the entire disorder profile, seed 42 to 43. Field and bias values stay fixed. The median cost of that map was 11.699 s with stock Kwant, 6.208 s with stock Kwant and explicit lead precalculation, 9.497 s with the ordinary cuDSS pipeline and 53.3 ms with the compiled scan, including all four conductances. That gives 219× over stock or 116× over stock with lead reuse. The first compiled map cost 799 ms. Each map uses a different device Hamiltonian. No final scattering matrices are cached.

## What the models test

* The three-axis fixture uses the disordered four-orbital, two-terminal BdG chain in [majorana.py](../../majorana.py), based on the [public transport model](https://github.com/jtaylormade/Conductance_Kwant). It has 300 sites, spacing 10 nm, Gaussian correlated disorder with target rms 1 meV and correlation length 30 nm, and dissipation 0.0001 meV. Field in tesla maps to Zeeman energy with g = 25. The gap closes at Zeeman energy 2 meV. The retarded superconducting self-energy depends on both field and bias, with the sign-dependent regulator in the public model. Its real and imaginary coefficients are inputs to an affine device Hamiltonian. The normal contacts also depend on field. The test has seven biases from −0.24 to 0.24 meV, nine fields from 0 to 2.9 T, and nine chemical potentials from 0 to 0.6 meV. No unitarity assumption is made. All four conductances agree within 1.14e-11 in units of e²/h. The measured full S errors are below 8.2e-12. The surface solver used no CPU mode fallbacks over 252 sectors.
* The strip is a 193×4 disordered 2D square lattice with complex hopping, a variable bond, a gate and two nonlinear lead onsite functions. The 468 points span 13 energies, three lead shifts and 12 gate/bond pairs. The final method used no mode fallbacks in 78 blocks. Maximum transmission error was 3.29e-10. Widths up to six and completely closed channels are tested separately.
* The earlier majorana-20, field-40 and bias-151 cases use the subgap zero-temperature kernel of [PRL 132, 206602, Supplemental Eq. S1](https://arxiv.org/abs/2307.11068). The model uses ten cosine components of smoothed disorder, a 0.12 meV parent gap, 0.15 meV coupling, effective mass 0.03, and Rashba coefficient 8 meV nm. The field-dependent normal leads and two-site barriers follow the public code. This checks transport before thermal convolution. It is not a reproduction of the paper's learning experiment.
* The cavity is a nonrectangular three-terminal control with an antidot and 4,495 orbitals. Only 29 orbitals survive the invariant-interior elimination. The default scan chose a dense CPU solve for this small remainder. The observed median was 0.210 s versus one 16.127 s stock run, about 77×. This is algorithmic reuse on CPU.

## Reproduction

From the repository root on the configured CUDA host, use the following commands. Use a fresh results directory or preserve the existing files before rerunning. Reference NPZ files are created on the stock run and excluded from the archive.

```bash
export OMP_NUM_THREADS=1
for i in 1 2 3; do
    for path in stock batch scan surface; do
        ./run.sh benchmark_three_axes.py "$path" --repeat "$i"
    done
    ./run.sh benchmark_strip_gpu.py stock --repeat "$i"
    ./run.sh benchmark_strip_gpu.py surface --repeat "$((i+3))"
    for path in stock precalculated batch; do
        ./run.sh benchmark_compiled.py majorana "$path" --repeat "$i"
    done
    ./run.sh benchmark_compiled.py majorana scan --repeat "$((i+3))"
done
```

For the strip use trials 4–6 of the surface method. Trials 1–3 used a single extrapolation radius and fell back to Kwant on ten sectors. Trials 4–6 retry sensitive blocks at a smaller radius before using CPU modes. For the 20×20 map, use scan trials 4–6 after the fixed-sector optimization. The 567-point full S trials precede the channel offset optimization. The three-axis filenames containing observable and the gpu-conductance files are specialized formula controls. They are excluded from the general solver comparisons. Test errors are empirical, with no uniform error guarantee at singularities or extremely narrow resonances.
