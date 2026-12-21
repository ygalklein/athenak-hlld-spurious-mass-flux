# A spurious mass flux from the AthenaK HLLD solver

A minimal working example. Two identical magnetized states collide head-on at a face, so the
mass flux through the face must vanish by symmetry. The HLLD face routine of
[AthenaK pull request #808](https://github.com/IAS-Astrophysics/athenak/pull/808), compiled
unchanged, returns a mass flux of $-0.194$. That is larger in magnitude than the incident mass
flux, $0.183$, and the routine does not fall back to HLLE.

## Run it

```
python3 spurious_mass_flux.py
```

You need Python 3.6 or later (standard library only) and a C++17 compiler. The compiler is
`g++` by default; set `CXX` to use another. It runs in a few seconds and needs no AthenaK
build, Kokkos, MPI or GPU. The output should match
[`expected_output.txt`](expected_output.txt), apart from the compiler line and the line that
says where the source files came from.

The script also runs on its own: copy `spurious_mass_flux.py` into any directory and run it
there. It needs three AthenaK source files from the tested commit and takes them from the
first of these:

1. an AthenaK checkout you name with `--athenak PATH`;
2. the copies bundled in [`athenak/`](athenak/) next to the script, in a clone of this
   repository;
3. a download from GitHub at the pinned commit, about 100 kB, kept in memory. This is what
   happens when the script runs on its own, or when you pass `--download`.

Whichever route it takes, the script checks the SHA-256 digests of the three files before
compiling anything, so every route compiles the same code. The bundled copies stay in the
repository because the commit is on an unmerged pull-request branch that may be rebased; they
also let the example run without network access.

## The problem

The setup is flat spacetime, an ideal gas with $\Gamma = 4/3$ and $c = 1$, with a face at
$x = 0$ and these states:

$$
\rho_L = \rho_R = 1, \qquad P_L = P_R = 0.1, \qquad
\mathbf B_L = \mathbf B_R = (0.25,\ 0.5,\ 0), \qquad
\mathbf v_L = -\mathbf v_R = (0.18,\ 0,\ 0).
$$

**Expected result.** Spatial inversion through a point of the face reverses the velocities.
It leaves the magnetic field, an axial vector, unchanged. So it exchanges the two states and
leaves the data invariant, while reversing the normal mass and energy currents. Hence the mass
flux and the energy flux through the face both vanish exactly:

$$F_D = 0, \qquad F_\tau = 0.$$

The incident mass flux on either side is $\rho W |v^x| = 0.18299$.

**Observed result** (from [`expected_output.txt`](expected_output.txt)):

| initial total pressure | accepted root | $\lambda_{aL}$ | $\lambda_{aR}$ | $F_D$ | $F_\tau$ | fallback to HLLE |
| --- | --- | --- | --- | --- | --- | --- |
| Eq. (11) of the paper, as in the code | 0.23457 | $+4.27\times10^{-13}$ | $-4.27\times10^{-13}$ | **$-0.19411$** | **$-0.12738$** | no |
| inverted HLL state (the only change) | 0.49946 | $-0.158$ | $+0.158$ | $-9.9\times10^{-17}$ | $-2.0\times10^{-13}$ | no |

More of the same behaviour:

- Collision speeds 0.17 and 0.19 give $F_D = -0.1931$ and $-0.1950$, again with no fallback.
- Changing the right density by $\mp 10^{-6}$ gives $F_D = \pm 0.1941$.
- A control with 128 faces whose two states are identical returns the exact physical flux to
  $5\times10^{-13}$.

## Why

The pressure iteration has two roots. Started from the weighted average of Eq. (11), it
converges to the wrong one. There the two Alfvén speeds are in reverse order and differ by
$8.5\times10^{-13}$, so the denominator $\lambda_{aR}-\lambda_{aL}+10^{-12}$ of Eq. (15) nearly
vanishes. The trial contact state then has a transverse field of $10^{12}$ and a negative
density.

The acceptance test lets this root through. Because the speeds differ by less than its
tolerance of $10^{-12}$, it treats the case as a vanishing normal field ("lar and lal are
effectively the same due to very small Bx") and sets both speeds to the contact speed. It then
returns the flux of the right Alfvén state, although $B^x = 0.25$.

The ordering test stated in the paper, $\lambda_L<\lambda_{aL}\le\lambda_c\le\lambda_{aR}<\lambda_R$,
would reject this pair. Started from the inverted HLL state, which is what Mignone, Ugliano &
Bodo (2009) recommend, the same routine finds the physical root.

[`doc/spurious_mass_flux.pdf`](doc/spurious_mass_flux.pdf) gives the full construction,
expected result and diagnosis; its source is
[`doc/spurious_mass_flux.tex`](doc/spurious_mass_flux.tex).

## What the example does and does not show

It isolates one face with prescribed states: flat spacetime, an ideal gas, and no
reconstruction, time stepping, constrained transport or first-order flux correction. It shows
two things:

- the acceptance logic admits reversed Alfvén speeds at finite $B^x$;
- the returned fluxes then violate an exact symmetry by more than the incident flux.

It does not show how often such states occur in production simulations.

## How it works

`spurious_mass_flux.py` does the following:

1. It finds the three AthenaK files (see above) and checks their SHA-256 digests.
2. It extracts the face routine `HLLD_DYNGR` and the helpers it calls, without changing them.
3. It adds a short adapter that supplies the AthenaK types and functions they use: a flat
   metric, a $\Gamma = 4/3$ ideal gas and single-face array views.
4. It compiles and runs the program twice, at `-O0` and `-O2`, and compares the two outputs.

A second, instrumented copy of the routine records the internal values shown above. It can be
started from the HLL state instead of Eq. (11), and the script checks that, left at Eq. (11),
it returns exactly what the unchanged routine returns.

## Files

| file | contents |
| --- | --- |
| `spurious_mass_flux.py` | the example (adapter, driver, build and run) |
| `expected_output.txt` | output of a run with g++ 8.5.0 and the bundled files |
| `doc/spurious_mass_flux.tex`, `.pdf` | construction of the problem, expected result and diagnosis |
| `athenak/src/dyn_grmhd/rsolvers/hlld_dyn_grmhd.hpp` | the HLLD face routine (unchanged) |
| `athenak/src/dyn_grmhd/rsolvers/flux_dyn_grmhd.hpp` | its helpers (unchanged) |
| `athenak/src/eos/primitive_solver_hyd.hpp` | source of the fast-speed function (unchanged) |
| `athenak/LICENSE` | AthenaK's BSD 3-clause licence, which covers the three files above |

The three files under `athenak/` are byte-identical copies from the tested commit; the script
downloads them when they are absent.

## Provenance

- The code comes from
  [AthenaK](https://github.com/IAS-Astrophysics/athenak) pull request #808, "HLLD for DynGRMHD"
  (branch `tetrad-rebase`), at head commit
  [`d7479900753285ee572606957bea51a6ecee5a02`](https://github.com/IAS-Astrophysics/athenak/tree/d7479900753285ee572606957bea51a6ecee5a02)
  of 30 October 2026.
- As of 21 December 2026 the pull request is open, and the `main` branch has no HLLD solver.
- The method is described by Fields, Wong & Stone,
  [Phys. Rev. D 114, 123001 (2026)](https://doi.org/10.1103/gbdx-b934)
  ([arXiv:2609.06150](https://arxiv.org/abs/2609.06150)). Equation numbers here refer to that
  paper.
- SHA-256 digests of the three files:

```
3c8839bac21c96aea01adc1b6eacd0706c8e508d247b5b25e0045c6a55e4438c  hlld_dyn_grmhd.hpp
70eb0cc8f857e9c49638e0d60f4982337a367c23f5be6e8f013540006dfa99b3  flux_dyn_grmhd.hpp
bb60fca4d5777f12e8a14ee762035fad1998f193a91e9ae1d76d233da0e41136  primitive_solver_hyd.hpp
```
