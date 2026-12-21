#!/usr/bin/env python3
"""Minimal working example: a spurious mass flux from the AthenaK HLLD face solver.

    python3 spurious_mass_flux.py                  # in any directory
    python3 spurious_mass_flux.py --athenak PATH   # use an AthenaK checkout at d747990
    python3 spurious_mass_flux.py --download       # fetch the AthenaK files even if bundled

The HLLD Riemann solver for dynamical-spacetime GRMHD in AthenaK (pull request #808,
"HLLD for DynGRMHD", head commit d7479900753285ee572606957bea51a6ecee5a02) is the solver
described in Fields, Wong & Stone, Phys. Rev. D 114, 123001 (2026), arXiv:2609.06150.
This script compiles its face routine, HLLD_DYNGR, *unchanged* and evaluates it on one
interface in flat spacetime with an ideal gas.

The script needs three AthenaK source files from that commit.  It takes them from the first of
  1. an AthenaK checkout named with --athenak PATH,
  2. the copies bundled in athenak/ next to this script (in the example's repository),
  3. a download from GitHub at the pinned commit (about 100 kB; used when the script is run on
     its own, or with --download),
and checks their SHA-256 digests (below) before compiling anything, so every route compiles
exactly the same code.  The bundled copies are kept because the commit sits on an unmerged
pull-request branch, which can be rebased.

The test problem is a symmetric collision: two identical states moving towards each other
with equal speed, with the same magnetic field on both sides.  Spatial inversion through a
point of the interface maps the problem onto itself and reverses the normal mass and energy
fluxes, so both must vanish exactly.  The routine instead returns a mass flux larger than the
incident one, without falling back to HLLE.  See README.md and doc/spurious_mass_flux.tex.

Requirements: Python >= 3.6 (standard library only) and a C++17 compiler.  The compiler is
g++ unless the environment variable CXX names another one.  No AthenaK build, Kokkos, MPI or
GPU is needed: a small adapter (SHIM below) supplies the few AthenaK types and functions the
routine calls, with a flat metric and a Gamma = 4/3 ideal-gas equation of state.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLED = HERE / 'athenak' / 'src'
REVISION = 'd7479900753285ee572606957bea51a6ecee5a02'
RAW_URL = 'https://raw.githubusercontent.com/IAS-Astrophysics/athenak/%s/src/%s'
DIGESTS = {
    'dyn_grmhd/rsolvers/hlld_dyn_grmhd.hpp':
        '3c8839bac21c96aea01adc1b6eacd0706c8e508d247b5b25e0045c6a55e4438c',
    'dyn_grmhd/rsolvers/flux_dyn_grmhd.hpp':
        '70eb0cc8f857e9c49638e0d60f4982337a367c23f5be6e8f013540006dfa99b3',
    'eos/primitive_solver_hyd.hpp':
        'bb60fca4d5777f12e8a14ee762035fad1998f193a91e9ae1d76d233da0e41136',
}


_SOURCES = {}


def load_sources(athenak=None, download=False):
    """Find the three AthenaK files, check their digests, and say where they came from."""
    if athenak is not None:
        root = Path(athenak).expanduser().resolve()
        where = 'AthenaK checkout at %s' % root
        origin = ('read', 'from the AthenaK checkout at %s' % root)

        def get(rel):
            return (root / 'src' / rel).read_bytes()
    elif not download and all((BUNDLED / rel).is_file() for rel in DIGESTS):
        where = 'bundled copies in athenak/'
        origin = ('read', 'from athenak/')

        def get(rel):
            return (BUNDLED / rel).read_bytes()
    else:
        where = 'downloaded from github.com/IAS-Astrophysics/athenak at %s' % REVISION[:7]
        origin = ('download', 'from github.com/IAS-Astrophysics/athenak at %s' % REVISION[:7])

        def get(rel):
            with urllib.request.urlopen(RAW_URL % (REVISION, rel), timeout=60) as response:
                return response.read()
    for rel in DIGESTS:
        try:
            data = get(rel)
        except OSError as err:          # includes urllib's URLError and HTTPError
            sys.exit('Could not %s src/%s %s\n  (%s)\n'
                     'Run the script from a clone of the example repository, which bundles the '
                     'files in athenak/,\nor pass --athenak PATH, an AthenaK checkout at commit %s.'
                     % (origin[0], rel, origin[1], err, REVISION))
        digest = hashlib.sha256(data).hexdigest()
        if digest != DIGESTS[rel]:
            sys.exit('src/%s (%s) differs from commit %s (sha256 %s).'
                     % (rel, where, REVISION, digest))
        _SOURCES[rel] = data.decode()
    return where


def read_checked(rel):
    """An AthenaK file from the tested commit (loaded and digest-checked on first use)."""
    if not _SOURCES:
        load_sources()
    return _SOURCES[rel]


def between(text, start, end):
    """The part of text from the first occurrence of start up to (not including) end."""
    i = text.index(start)
    return text[i:text.index(end, i)]


# ------------------------------------------------------------------------------------------
# Adapter: the AthenaK names that HLLD_DYNGR and its helpers use, for one face in flat
# spacetime.  Index values follow AthenaK (density 0, velocities 1-3, pressure/energy 4).
# ------------------------------------------------------------------------------------------
SHIM = r"""
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
namespace Kokkos = std;                 // Kokkos::sqrt, fabs, fmin, fmax, isfinite, printf
#define KOKKOS_INLINE_FUNCTION inline
using Real = double;
constexpr int IDN = 0, IVX = 1, IVY = 2, IVZ = 3, IEN = 4, IPR = 4;          // w, flx
constexpr int PRH = 0, PVX = 1, PVY = 2, PVZ = 3, PPR = 4, PTM = 5, PYF = 6, NPRIM = 7;
constexpr int CDN = 0, CSX = 1, CSY = 2, CSZ = 3, CTA = 4, CYD = 5, NCONS = 6, NMAG = 3;
constexpr int NSPMETRIC = 6, S11 = 0, S12 = 1, S13 = 2, S22 = 3, S23 = 4, S33 = 5;
constexpr double GAMMA = 4.0/3.0;

// Unused grid descriptors.
struct RegionIndcs {};
struct RegionSize {};
struct CoordData {};
template <class T> struct DualArray1D {};
// Single-face views: w(m, n, k, j, i) -> data[n]; a 4D view holds one value.
template <class T> struct DvceArray5D {
  T *data;
  T &operator()(int, int n, int, int, int) const { return data[n]; }
};
template <class T> struct DvceArray4D {
  T *data;
  T &operator()(int, int, int, int) const { return *data; }
  int size() const { return 2; }        // > 1, so the routine counts HLLE fallbacks
};
// Flat spacetime: unit lapse, zero shift, Euclidean spatial metric.
namespace adm {
namespace ADM { struct ADM_vars { int g_dd, beta_u, alpha; }; }
inline void Face1Metric(int, int, int, int, int, int, int, Real *g, Real *beta, Real &alpha) {
  g[S11] = g[S22] = g[S33] = 1.0;
  g[S12] = g[S13] = g[S23] = 0.0;
  beta[0] = beta[1] = beta[2] = 0.0;
  alpha = 1.0;
}
inline void Face2Metric(int a, int b, int c, int d, int e, int f, int h,
                        Real *g, Real *beta, Real &alpha) { Face1Metric(a, b, c, d, e, f, h, g, beta, alpha); }
inline void Face3Metric(int a, int b, int c, int d, int e, int f, int h,
                        Real *g, Real *beta, Real &alpha) { Face1Metric(a, b, c, d, e, f, h, g, beta, alpha); }
}  // namespace adm
namespace Primitive {
inline Real GetDeterminant(const Real *) { return 1.0; }
inline void LowerVector(Real *out, const Real *in, const Real *) {
  for (int a = 0; a < 3; ++a) out[a] = in[a];
}
}  // namespace Primitive
// Ideal gas, baryon mass 1, temperature T = P/rho; no floors.
struct IdealGas {
  const IdealGas &GetEOS() const { return *this; }
  Real GetBaryonMass() const { return 1.0; }
  Real GetTemperatureFromP(Real rho, Real p, const Real *) const { return p/rho; }
  Real GetEnergy(Real rho, Real t, const Real *) const { return rho*(1.0 + t/(GAMMA - 1.0)); }
  Real GetSoundSpeed(Real, Real t, const Real *) const {
    return std::sqrt(GAMMA*t/(1.0 + GAMMA*t/(GAMMA - 1.0)));
  }
  void ApplyDensityLimits(Real &) const {}
  void ApplySpeciesLimits(Real *) const {}
  void ApplyPrimitiveFloor(Real &, Real *, Real &, Real &, Real *) const {}
};
template <class EOSPolicy, class ErrorPolicy> struct PrimitiveSolverHydro {
  IdealGas ps;
"""

# Diagnostics recorded by the instrumented copies of the routine (output only).
PROBE_STATE = r"""
struct Probe { Real seed, last_p, residual, lal, lar, vc, bcy, dcr; int iterations; };
Probe probe;
bool seed_from_hll_state = false;
"""

DRIVER = r"""
struct Face { Real flux[5]; Real ey, ez; std::size_t hlle; };

// One x face; left state (rho_l, v_l, p), right state (rho_r, v_r, p); same B on both sides.
template <class Solver>
Face solve(Solver hlld, Real rho_l, Real v_l, Real rho_r, Real v_r, Real p, const Real B[3]) {
  Real wl[5] = {rho_l, v_l/std::sqrt(1.0 - v_l*v_l), 0.0, 0.0, p};   // velocity slots hold W v
  Real wr[5] = {rho_r, v_r/std::sqrt(1.0 - v_r*v_r), 0.0, 0.0, p};
  Real b[3] = {B[0], B[1], B[2]};
  Face out{};
  hlld({}, {}, {}, {}, 0, 0, 0, 0, {wl}, {wr}, {b}, {b}, {b}, 5, 0, {},
       {out.flux}, {&out.ey}, {&out.ez}, {&out.hlle});
  return out;
}
#define UNCHANGED dyngr::HLLD_DYNGR<IVX, int, int>
#define PROBE     probe_copy::HLLD_DYNGR<IVX, int, int>

int main() {
  int bad = 0;
  // [1] Control: identical left and right states.  Any consistent solver must return the
  //     physical flux of that state, which is known in closed form.
  {
    std::mt19937 rng(20261221);
    std::uniform_real_distribution<Real> u01(0.0, 1.0);
    Real worst = 0.0;
    for (int n = 0; n < 128; ++n) {
      Real v = u01(rng) - 0.5, rho = 0.5 + u01(rng), p = 0.05 + u01(rng);
      Real B[3] = {0.15 + u01(rng), u01(rng) - 0.5, 0.0};
      Face f = solve(UNCHANGED, rho, v, rho, v, p, B);
      Real W = 1.0/std::sqrt(1.0 - v*v), rhoh = rho + GAMMA/(GAMMA - 1.0)*p;
      Real Sx = (rhoh*W*W + B[1]*B[1])*v;
      Real ptot = p + 0.5*(B[0]*B[0] + B[1]*B[1]/(W*W));
      Real exact[5] = {rho*W*v, Sx*v + ptot - B[0]*B[0], -B[0]*B[1], 0.0, Sx - rho*W*v};
      for (int a = 0; a < 5; ++a) worst = std::max(worst, std::fabs(f.flux[a] - exact[a]));
    }
    std::printf("[1] Control: 128 random faces with identical left and right states\n");
    std::printf("    largest |returned flux - exact flux| = %.1e\n\n", worst);
    if (!(worst < 1e-10)) { std::printf("    CONTROL FAILED\n"); return 2; }
  }

  // [2] The symmetric collision.
  const Real B[3] = {0.25, 0.5, 0.0};
  const Real rho = 1.0, p = 0.1, v = 0.18;
  Real incident = rho*v/std::sqrt(1.0 - v*v);
  std::printf("[2] Symmetric collision: rho = 1, P = 0.1, B = (0.25, 0.5, 0),"
              " v_x = +0.18 (left), -0.18 (right)\n");
  std::printf("    By inversion symmetry the mass flux F_D and the energy flux F_tau"
              " vanish exactly.\n");
  std::printf("    Incident mass flux on either side: rho W |v| = %.5f\n\n", incident);
  Face plain = solve(UNCHANGED, rho, v, rho, -v, p, B);
  seed_from_hll_state = false;
  Face same = solve(PROBE, rho, v, rho, -v, p, B);
  Probe a = probe;
  seed_from_hll_state = true;
  Face alt = solve(PROBE, rho, v, rho, -v, p, B);
  Probe c = probe;
  seed_from_hll_state = false;
  if (same.flux[0] != plain.flux[0]) { std::printf("instrumentation changed the result\n"); return 3; }
  std::printf("    %-34s %9s %9s %8s %10s %10s %9s %9s %10s %10s %6s\n", "initial total pressure",
              "start", "root", "|f|", "lambda_aL", "lambda_aR", "B_c^y", "D_cR", "F_D", "F_tau",
              "HLLE?");
  std::printf("    %-34s %9.5f %9.5f %8.1e %10.3e %10.3e %9.2e %9.2e %10.5f %10.5f %6s\n",
              "Eq. (11), as in the code", a.seed, a.last_p, std::fabs(a.residual), a.lal, a.lar,
              a.bcy, a.dcr, plain.flux[0], plain.flux[4], plain.hlle ? "yes" : "no");
  std::printf("    %-34s %9.5f %9.5f %8.1e %10.3e %10.3e %9.2e %9.2e %10.1e %10.1e %6s\n",
              "inverted HLL state (only change)", c.seed, c.last_p, std::fabs(c.residual), c.lal,
              c.lar, c.bcy, c.dcr, alt.flux[0], alt.flux[4], alt.hlle ? "yes" : "no");
  std::printf("    contact speed v_c at the root (the face moves at 0): %+.2e (Eq. 11 start),"
              " %+.2e (HLL start)\n\n", a.vc, c.vc);
  if (!(std::fabs(plain.flux[0]) > 0.1 && plain.hlle == 0 && std::fabs(alt.flux[0]) < 1e-12)) bad = 1;

  // [3] Neighbouring collision speeds, routine unchanged.
  std::printf("[3] Other collision speeds, routine unchanged:\n");
  const Real speeds[5] = {0.10, 0.17, 0.18, 0.19, 0.20};
  for (Real s : speeds) {
    Face f = solve(UNCHANGED, rho, s, rho, -s, p, B);
    std::printf("    v = %.2f   F_D = %+-11.4g  F_tau = %+-11.4g  HLLE fallback: %s\n", s,
                f.flux[0], f.flux[4], f.hlle ? "yes" : "no");
  }

  // [4] The same collision with the right density changed by 1e-6.
  std::printf("\n[4] Right-state density changed by 1e-6, routine unchanged:\n");
  const Real drhos[2] = {-1e-6, 1e-6};
  for (Real d : drhos) {
    Face f = solve(UNCHANGED, rho, v, rho + d, -v, p, B);
    std::printf("    rho_R = 1 %+.0e   F_D = %+-11.4g  HLLE fallback: %s\n", d, f.flux[0],
                f.hlle ? "yes" : "no");
  }

  std::printf("\nRESULT: expected F_D = 0; the unchanged routine returns F_D = %+.5f "
              "(%.0f%% of the incident %.5f)\n", plain.flux[0],
              100.0*std::fabs(plain.flux[0])/incident, incident);
  std::printf("        without a fallback to HLLE; started from the inverted HLL state the same"
              " routine returns %.1e.\n", alt.flux[0]);
  return bad ? 1 : 0;
}
"""


def instrumented(routine):
    """A copy of HLLD_DYNGR that records internal values and can be started from the
    pressure of the inverted HLL state.  With seed_from_hll_state false it computes exactly
    what the unchanged routine computes (checked in main)."""
    text = routine.replace('namespace dyngr {', 'namespace probe_copy {', 1)

    def insert(anchor, code, after=False):
        nonlocal text
        assert text.count(anchor) == 1, anchor
        text = text.replace(anchor, anchor + code if after else code + anchor)

    # Optional start from the HLL state.  In the symmetric collision the HLL momentum vanishes,
    # so the HLL state is at rest and its total pressure is exact: P = (Gamma - 1)(tau - B^2/2),
    # P_tot = P + B^2/2.  (Mignone, Ugliano & Bodo 2009 recommend starting from this state.)
    insert('    Real ptot;\n',
           '    if (seed_from_hll_state) {\n'
           '      Real bsq = b_int[0]*b_int[0] + b_int[1]*b_int[1] + b_int[2]*b_int[2];\n'
           '      if (std::fabs(cons_int[CSX]) + std::fabs(cons_int[CSY]) + '
           'std::fabs(cons_int[CSZ]) > 1e-12) std::abort();\n'
           '      ptot_hll = (GAMMA - 1.0)*(cons_int[CTA] - 0.5*bsq) + 0.5*bsq;\n'
           '    }\n')
    insert('    // Function for computing Alfven state\n', '    probe.seed = ptot;\n')
    insert('      return vcl[ibx] - vcr[ibx];\n', '      probe.last_p = P;\n')
    insert('    bool fail = false;\n',
           '    probe.residual = fold; probe.lal = lal; probe.lar = lar; probe.vc = vc; probe.bcy = Bc[iby];\n'
           '    probe.dcr = Ucr[CDN]; probe.iterations = count;\n')
    return text


def build_source():
    hydro = read_checked('eos/primitive_solver_hyd.hpp')
    helpers_file = read_checked('dyn_grmhd/rsolvers/flux_dyn_grmhd.hpp')
    hlld_file = read_checked('dyn_grmhd/rsolvers/hlld_dyn_grmhd.hpp')
    speeds = between(hydro, '  void GetSRFastMagnetosonicSpeeds',
                     '  // A function for converting PrimitiveSolver errors')
    # The helpers from ExtractPrimitives to the end of the namespace (SingleStateFlux, before
    # it, is not used by HLLD_DYNGR).
    start = helpers_file.index('template', helpers_file.index(r'//! \fn void ExtractPrimitives'))
    helpers = helpers_file[start:helpers_file.index('} // namespace dyngr')]
    routine = between(hlld_file, 'namespace dyngr {', '} // namespace dyngr')
    return (SHIM + speeds + '};\n' + PROBE_STATE
            + 'namespace dyngr {\n' + helpers + routine[len('namespace dyngr {'):] + '}\n'
            + 'namespace probe_copy {\nusing namespace dyngr;\n'
            + instrumented(routine)[len('namespace probe_copy {'):] + '}\n' + DRIVER)


def main():
    parser = argparse.ArgumentParser(description='Spurious mass flux from the AthenaK HLLD face '
                                     'solver (pull request #808, commit %s).' % REVISION[:7])
    parser.add_argument('--athenak', metavar='PATH',
                        help='an AthenaK checkout at commit %s to take the source files from'
                        % REVISION[:7])
    parser.add_argument('--download', action='store_true',
                        help='download the source files from GitHub even if bundled copies exist')
    args = parser.parse_args()
    cxx = os.environ.get('CXX', 'g++')
    if shutil.which(cxx) is None:
        sys.exit('No C++ compiler found (tried %r); set CXX to a C++17 compiler.' % cxx)
    where = load_sources(args.athenak, args.download)
    version = subprocess.run([cxx, '--version'], stdout=subprocess.PIPE,
                             universal_newlines=True).stdout.splitlines()[0]
    print('AthenaK HLLD face solver, pull request #808 at commit %s' % REVISION[:7])
    print('Source files: %s (SHA-256 checked)' % where)
    print('Flat spacetime, ideal gas with Gamma = 4/3.  Compiler: %s\n' % version)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'face.cpp'
        src.write_text(build_source())
        outputs = {}
        for flags in ('-O0', '-O2'):
            exe = Path(tmp) / ('face' + flags)
            subprocess.run([cxx, '-std=c++17', flags, str(src), '-o', str(exe)], check=True)
            run = subprocess.run([str(exe)], stdout=subprocess.PIPE, universal_newlines=True)
            outputs[flags] = (run.returncode, run.stdout)
    code, text = outputs['-O2']
    print(text, end='')
    same = outputs['-O0'][1] == text
    print('\nBuilt with -O0 and -O2: %s output.' % ('identical' if same else 'DIFFERENT'))
    if code == 0 and same:
        print('Spurious mass flux reproduced.')
    return code if same else 4


if __name__ == '__main__':
    sys.exit(main())
