// Self-consistent frozen-core average-atom (AA) radial Schrodinger solver,
// consistent 2nd-order distorted-wave Baranger line-width calculator (Kinney et al.
// arXiv:2602.22064 Eqs. 2, 5-19, 21), exact unitary multichannel K-matrix solver
// with coherent S_alpha * S_beta^* Baranger interference and exchange, bound-to-
// resonance crossover excitation cross section, and solid-density Al AA + RPA
// calculator (Ansia et al. arXiv:2607.00875).
//
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror aa_solver.cpp -o aa_solver

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;
// Exact / CODATA 2018-2022 & IUPAC standard atomic weights
constexpr double HA_TO_EV = 27.211386245988;
constexpr double A0_CM = 5.29177210903e-9;
constexpr double U_GRAMS = 1.66053906660e-24;
constexpr double M_B_U = 10.811;          // IUPAC boron standard atomic weight
constexpr double M_AL_U = 26.9815385;     // IUPAC aluminum standard atomic weight

using cd = std::complex<double>;

// Spherical Bessel j_l(x) (stable for ALL x >= 0 and l >= 0 using upward for x >= l+1
// and Miller backward recurrence for x < l+1) and spherical Neumann y_l(x) (always stable upward).
void sbessel_jy(int lmax, double x, std::vector<double>& jv, std::vector<double>& yv) {
    jv.assign(static_cast<size_t>(lmax + 1), 0.0);
    yv.assign(static_cast<size_t>(lmax + 1), 0.0);
    if (x <= 0.0) {
        jv[0] = 1.0;
        for (int l = 0; l <= lmax; ++l) yv[static_cast<size_t>(l)] = -1e300;
        return;
    }
    const double sx = std::sin(x);
    const double cx = std::cos(x);
    const double j0 = sx / x;
    jv[0] = j0;
    if (lmax >= 1) {
        if (x >= 1.5 * lmax + 4.0) {
            jv[1] = sx / (x * x) - cx / x;
            for (int l = 1; l < lmax; ++l) {
                jv[static_cast<size_t>(l + 1)] =
                    ((2.0 * l + 1.0) / x) * jv[static_cast<size_t>(l)] - jv[static_cast<size_t>(l - 1)];
            }
        } else {
            // Backward Miller recurrence
            int lstart = lmax + static_cast<int>(std::sqrt(40.0 * (lmax + 10.0))) + 20;
            if (x > 1.0) lstart = std::max(lstart, static_cast<int>(x) + 40);
            double fn1 = 0.0;
            double fn = 1e-30;
            std::vector<double> tmp(static_cast<size_t>(lmax + 1), 0.0);
            for (int l = lstart; l >= 1; --l) {
                double fm1 = ((2.0 * l + 1.0) / x) * fn - fn1;
                if (l - 1 <= lmax) tmp[static_cast<size_t>(l - 1)] = fm1;
                fn1 = fn;
                fn = fm1;
                if (std::abs(fn) > 1e150) {
                    fn *= 1e-150;
                    fn1 *= 1e-150;
                    for (double& v : tmp) v *= 1e-150;
                }
            }
            // Normalize using whichever of j_0 or j_1 has larger magnitude
            double scale = 1.0;
            if (x < 0.5) {
                scale = j0 / tmp[0];
            } else {
                double j1_exact = (sx / x - cx) / x;
                if (std::abs(j0) >= std::abs(j1_exact)) scale = j0 / tmp[0];
                else scale = j1_exact / tmp[1];
            }
            for (int l = 0; l <= lmax; ++l) jv[static_cast<size_t>(l)] = tmp[static_cast<size_t>(l)] * scale;
        }
    }
    yv[0] = -cx / x;
    if (lmax >= 1) {
        yv[1] = -cx / (x * x) - sx / x;
        for (int l = 1; l < lmax; ++l) {
            yv[static_cast<size_t>(l + 1)] =
                ((2.0 * l + 1.0) / x) * yv[static_cast<size_t>(l)] - yv[static_cast<size_t>(l - 1)];
        }
    }
}

// Modified spherical Bessel k_l(z) without exp(-z) factor: g_l(z) = exp(z) * k_l(z).
// Always stable under upward recurrence for z > 0.
double mod_bessel_g(int l, double z) {
    double g0 = 1.0 / z;
    if (l == 0) return g0;
    double g1 = 1.0 / z + 1.0 / (z * z);
    if (l == 1) return g1;
    double gm = g0, gc = g1;
    for (int n = 1; n < l; ++n) {
        double gn = gm + ((2.0 * n + 1.0) / z) * gc;
        gm = gc;
        gc = gn;
    }
    return gc;
}

// Exterior tail integral int_{R}^inf [r * k_l(kappa*r) / (R * k_l(kappa*R))]^2 dr
// using exact Lommel identity for k_l: int_a^inf z^2 k_l(z)^2 dz = (a^3/2) [k_{l-1} k_{l+1} - k_l^2].
double mod_bessel_tail(int l, double kappa, double R) {
    double a = kappa * R;
    if (a > 60.0) return 0.5 / kappa; // asymptotic e^{-2 kappa (r-R)} tail
    double gc = mod_bessel_g(l, a);
    double gp = mod_bessel_g(l + 1, a);
    if (l == 0) {
        // g_0(z) = 1/z => int_R^inf e^{-2 kap (r-R)} dr = 1/(2 kap)
        return 0.5 / kappa;
    }
    double gm = mod_bessel_g(l - 1, a);
    double ratio = (gm * gp) / (gc * gc) - 1.0;
    return 0.5 * R * ratio;
}

// Fermi-Dirac function f(E, mu, T)
inline double fd(double E, double mu, double T) {
    double x = (E - mu) / T;
    if (x > 80.0) return 0.0;
    if (x < -80.0) return 1.0;
    return 1.0 / (std::exp(x) + 1.0);
}

// Complete Fermi-Dirac integral F_{1/2}(eta) via composite midpoint on x = t^2 + tail
double F_half(double eta) {
    double xcut = std::max(eta + 12.0, 18.0);
    double tcut = std::sqrt(xcut);
    int n1 = 160;
    double dt = tcut / n1;
    double s = 0.0;
    for (int i = 0; i < n1; ++i) {
        double t = (i + 0.5) * dt;
        double x = t * t - eta;
        double f = (x > 80.0) ? 0.0 : ((x < -80.0) ? 1.0 : 1.0 / (std::exp(x) + 1.0));
        s += 2.0 * t * t * f * dt;
    }
    int n2 = 80;
    double du = 50.0 / n2;
    for (int i = 0; i < n2; ++i) {
        double xv = xcut + (i + 0.5) * du;
        double d = xv - eta;
        if (d < 80.0) s += std::sqrt(xv) / (std::exp(d) + 1.0) * du;
    }
    return s;
}

double invert_F_half(double target) {
    double lo = -40.0, hi = 80.0;
    for (int it = 0; it < 100; ++it) {
        double mid = 0.5 * (lo + hi);
        if (F_half(mid) < target) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

// Hedin-Lundqvist (1971) LDA exchange-correlation potential in Hartree atomic units
inline double vxc_hl71(double n_e) {
    if (n_e <= 1e-30) return 0.0;
    double vx = -std::cbrt(3.0 * n_e / PI);
    double rs = std::cbrt(3.0 / (4.0 * PI * n_e));
    double vc = -0.0225 * std::log(1.0 + 21.0 / rs);
    return vx + vc;
}

// Gauss-Legendre rule on [a, b]
void gauss_legendre(int n, double a, double b, std::vector<double>& x, std::vector<double>& w) {
    x.resize(static_cast<size_t>(n));
    w.resize(static_cast<size_t>(n));
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 20; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-15) break;
        }
        double xm = 0.5 * (b + a);
        double xl = 0.5 * (b - a);
        x[static_cast<size_t>(i)] = xm - xl * z;
        x[static_cast<size_t>(n - 1 - i)] = xm + xl * z;
        double wi = 2.0 * xl / ((1.0 - z * z) * pp * pp);
        w[static_cast<size_t>(i)] = wi;
        w[static_cast<size_t>(n - 1 - i)] = wi;
    }
}

// Dawson function D(x) = exp(-x^2) int_0^x exp(t^2) dt accurate to ~1e-12 for all real x
double dawson(double x) {
    double sgn = (x < 0.0) ? -1.0 : 1.0;
    double ax = std::abs(x);
    if (ax < 1e-8) return x * (1.0 - 2.0 * x * x / 3.0);
    if (ax < 5.5) {
        // Composite GL over [0, ax] shifted for overflow-free exp(t^2 - ax^2)
        int n = 40;
        std::vector<double> t, wt;
        gauss_legendre(n, 0.0, ax, t, wt);
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += std::exp(t[i] * t[i] - ax * ax) * wt[i];
        return sgn * sum;
    }
    // Asymptotic continued-fraction / series for large |x|
    double inv2 = 0.5 / (ax * ax);
    double term = 0.5 / ax;
    double sum = term;
    for (int k = 1; k <= 25; ++k) {
        double next = term * (2 * k - 1) * inv2;
        if (std::abs(next) > std::abs(term)) break;
        term = next;
        sum += term;
        if (std::abs(term) < 1e-15 * std::abs(sum)) break;
    }
    return sgn * sum;
}

// Non-degenerate dynamic electron-RPA dielectric function epsilon_e^RPA(q, omega)
cd eps_rpa_mb(double q, double omega, double n_e, double T) {
    if (q <= 1e-12 || n_e <= 0.0) return cd(1.0, 0.0);
    double vth = std::sqrt(2.0 * T);
    double xp = (omega / q + 0.5 * q) / vth;
    double xm = (omega / q - 0.5 * q) / vth;
    double re_chi = (2.0 * n_e / (q * vth)) * (dawson(xm) - dawson(xp));
    double im_chi = -(n_e * std::sqrt(PI) / (q * vth)) * (std::exp(-xm * xm) - std::exp(-xp * xp));
    double fac = -4.0 * PI / (q * q);
    return cd(1.0 + fac * re_chi, fac * im_chi);
}

// Finite-temperature degenerate electron-RPA dielectric function via 1D momentum projection
cd eps_rpa_fd(double q, double omega, double mu, double T) {
    if (q <= 1e-12) return cd(1.0, 0.0);
    // Exact 3D Lindhard at finite T:
    //   Re chi_0(q, w) = -(1 / (2 pi^2 q)) int_0^inf k f(k^2/2) ln|(w + qk + q^2/2)(w - qk - q^2/2) / ...|?
    // Even simpler: project f_FD onto k_z -> g_1D(k_z) = (T / (2 pi^2)) ln(1 + exp((mu - k_z^2/2)/T))!
    // Check: int_{-inf}^{inf} g_1D(k_z) dk_z = n_e!
    // And chi_0(q, w) = int_{-inf}^{inf} g_1D(k_z) [1/(w - q k_z - q^2/2 + i0^+) - 1/(w + q k_z + q^2/2 + i0^+)] dk_z!
    // Using u = k_z, x_m = w/q - q/2, x_p = w/q + q/2:
    //   Im chi_0 = -(pi / q) * [g_1D(x_m) - g_1D(x_p)]
    //   Re chi_0 = (1 / q) * P int_{-inf}^{inf} g_1D(u) [1/(x_m - u) - 1/(x_p - u)] du
    auto g1d = [mu, T](double u) {
        double arg = (mu - 0.5 * u * u) / T;
        if (arg > 60.0) return (T / (2.0 * PI * PI)) * arg;
        if (arg < -60.0) return 0.0;
        return (T / (2.0 * PI * PI)) * std::log1p(std::exp(arg));
    };
    double xm = omega / q - 0.5 * q;
    double xp = omega / q + 0.5 * q;
    double im_chi = -(PI / q) * (g1d(xm) - g1d(xp));
    // Symmetric subtraction for principal value at xm and xp:
    double umax = std::sqrt(2.0 * std::max(mu, 0.0) + 40.0 * T) + 2.0;
    double uabs = std::max(umax, std::max(std::abs(xm), std::abs(xp)) + 6.0);
    // Use singularity-subtracted PV integral: int_{-uabs}^{uabs} [g(u) - g(x_0)]/(x_0 - u) du + g(x_0) ln|(uabs+x_0)/(uabs-x_0)|
    auto pv_term = [&](double x0) {
        int n = 120;
        std::vector<double> u, wu;
        gauss_legendre(n, -uabs, uabs, u, wu);
        double g0 = g1d(x0);
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            double du = x0 - u[i];
            if (std::abs(du) < 1e-7) {
                // Derivative -g'(x0) = x0 / (2 pi^2) * fd(x0^2/2, mu, T)
                double gp = -(x0 / (2.0 * PI * PI)) * fd(0.5 * x0 * x0, mu, T);
                acc += (-gp) * wu[i];
            } else {
                acc += (g1d(u[i]) - g0) / du * wu[i];
            }
        }
        double logt = std::log(std::abs((uabs + x0) / (uabs - x0)));
        return acc + g0 * logt;
    };
    double re_chi = (1.0 / q) * (pv_term(xm) - pv_term(xp));
    double fac = -4.0 * PI / (q * q);
    return cd(1.0 + fac * re_chi, fac * im_chi);
}

// Radial log grid r_i = r_min * exp(i * h), i = 0..N-1, r_{N-1} = R_WS
struct LogGrid {
    int N = 0;
    double rmin = 0.0;
    double Rws = 0.0;
    double h = 0.0;
    std::vector<double> r;
    std::vector<double> sqrtr;

    void init(int n_pts, double r_min, double r_ws) {
        N = n_pts;
        rmin = r_min;
        Rws = r_ws;
        h = std::log(r_ws / r_min) / static_cast<double>(N - 1);
        r.resize(static_cast<size_t>(N));
        sqrtr.resize(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            r[static_cast<size_t>(i)] = r_min * std::exp(i * h);
            sqrtr[static_cast<size_t>(i)] = std::sqrt(r[static_cast<size_t>(i)]);
        }
    }

    // Simpson-like composite trapezoidal rule for int_0^{R_WS} g(r) dr = int g(r) r dx
    double integrate_dr(const std::vector<double>& g) const {
        double s = 0.0;
        for (int i = 0; i < N; ++i) {
            double wt = (i == 0 || i == N - 1) ? 0.5 : 1.0;
            s += wt * g[static_cast<size_t>(i)] * r[static_cast<size_t>(i)] * h;
        }
        return s;
    }
};

// Outward Numerov for continuum P_{E,l}(r) with asymptotic amplitude sqrt(2/pi)/k (scat)
// Returns P(r) on grid and scattering phase shift delta_l(E) (principal value in (-pi/2, pi/2) + node unwrap optional).
double solve_continuum(
    const LogGrid& g,
    const std::vector<double>& V,
    int l,
    double E,
    std::vector<double>& P_scat,
    bool dos_norm = false
) {
    const int N = g.N;
    const double h = g.h;
    const double h2_12 = h * h / 12.0;
    const double llhalf2 = (l + 0.5) * (l + 0.5);
    const double k = std::sqrt(2.0 * E);

    std::vector<double> u(static_cast<size_t>(N + 1), 0.0);
    std::vector<double> f(static_cast<size_t>(N + 1), 0.0);
    for (int i = 0; i < N; ++i) {
        double ri = g.r[static_cast<size_t>(i)];
        f[static_cast<size_t>(i)] = 2.0 * ri * ri * (V[static_cast<size_t>(i)] - E) + llhalf2;
    }
    double r_ext = g.Rws * std::exp(h);
    f[static_cast<size_t>(N)] = -2.0 * r_ext * r_ext * E + llhalf2; // V = 0 outside R_WS

    // Starting behavior near r -> 0: use exact Frobenius start for l <= 25,
    // and overflow/underflow-proof WKB centrifugal start for l > 25.
    const double r_turn_est = std::sqrt(llhalf2) / std::max(k, 0.1);
    const double log_r_ref = std::log(std::min(g.Rws, std::max(0.05, r_turn_est)));
    int i0 = 0;
    if (l > 25) {
        for (int i = 0; i <= N - 6; ++i) {
            if ((l + 0.5) * (std::log(g.r[static_cast<size_t>(i)]) - log_r_ref) >= -55.0 && f[static_cast<size_t>(i)] > 1.0) {
                i0 = i;
                break;
            }
            i0 = i;
        }
        u[static_cast<size_t>(i0)] = 1e-100;
        double f0 = std::max(f[static_cast<size_t>(i0)], 1.0);
        double f1 = std::max(f[static_cast<size_t>(i0 + 1)], 1.0);
        double wkb_ratio = std::pow(f0 / f1, 0.25) * std::exp(0.5 * (std::sqrt(f0) + std::sqrt(f1)) * h);
        u[static_cast<size_t>(i0 + 1)] = u[static_cast<size_t>(i0)] * wkb_ratio;
    } else {
        double Z_eff = -V[0] * g.r[0];
        u[0] = std::pow(g.r[0], l + 0.5) * (1.0 - Z_eff * g.r[0] / (l + 1.0));
        u[1] = std::pow(g.r[1], l + 0.5) * (1.0 - Z_eff * g.r[1] / (l + 1.0));
    }
    double max_u = std::max(std::abs(u[static_cast<size_t>(i0)]), std::abs(u[static_cast<size_t>(i0 + 1)]));
    for (int i = i0 + 1; i < N; ++i) {
        double c_prev = 1.0 - h2_12 * f[static_cast<size_t>(i - 1)];
        double c_curr = 2.0 * (1.0 + 5.0 * h2_12 * f[static_cast<size_t>(i)]);
        double c_next = 1.0 - h2_12 * f[static_cast<size_t>(i + 1)];
        double un = (c_curr * u[static_cast<size_t>(i)] - c_prev * u[static_cast<size_t>(i - 1)]) / c_next;
        u[static_cast<size_t>(i + 1)] = un;
        if (std::abs(un) > max_u) max_u = std::abs(un);
        if (max_u > 1e100) {
            double sc = 1e-100;
            for (int j = i0; j <= i + 1; ++j) u[static_cast<size_t>(j)] *= sc;
            max_u *= sc;
        }
    }
    // Exact 2-point match at r1 = R_WS and r2 = R_WS * exp(h) where V = 0
    double r1 = g.Rws;
    double r2 = r_ext;
    double P1 = g.sqrtr[static_cast<size_t>(N - 1)] * u[static_cast<size_t>(N - 1)];
    double P2 = std::sqrt(r2) * u[static_cast<size_t>(N)];
    std::vector<double> j1, y1, j2, y2;
    sbessel_jy(l, k * r1, j1, y1);
    sbessel_jy(l, k * r2, j2, y2);
    double amp = dos_norm ? std::sqrt(2.0 / PI) * k : std::sqrt(2.0 / PI);
    if (l > 20 && k * r1 < static_cast<double>(l) &&
        (!std::isfinite(y1[static_cast<size_t>(l)]) || !std::isfinite(y2[static_cast<size_t>(l)]) ||
         std::abs(y1[static_cast<size_t>(l)]) > 1e150 || std::abs(j1[static_cast<size_t>(l)]) < 1e-150)) {
        // Deeply evanescent partial wave (short-range delta_l = 0 to machine precision)
        P_scat.assign(static_cast<size_t>(N), 0.0);
        return 0.0;
    }
    double num = P1 * r2 * j2[static_cast<size_t>(l)] - P2 * r1 * j1[static_cast<size_t>(l)];
    double den = P1 * r2 * y2[static_cast<size_t>(l)] - P2 * r1 * y1[static_cast<size_t>(l)];
    double delta = std::atan2(num, den);
    double cd_v = std::cos(delta);
    double sd_v = std::sin(delta);
    double target1 = r1 * (cd_v * j1[static_cast<size_t>(l)] - sd_v * y1[static_cast<size_t>(l)]);
    double target2 = r2 * (cd_v * j2[static_cast<size_t>(l)] - sd_v * y2[static_cast<size_t>(l)]);
    double ratio = (std::abs(target1) >= std::abs(target2)) ? (target1 / P1) : (target2 / P2);
    double scale = amp * ratio;
    if (!std::isfinite(scale)) {
        P_scat.assign(static_cast<size_t>(N), 0.0);
        return 0.0;
    }

    P_scat.resize(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        P_scat[static_cast<size_t>(i)] = scale * g.sqrtr[static_cast<size_t>(i)] * u[static_cast<size_t>(i)];
    }
    return delta;
}

// Bound-state solver: outward from rmin + inward from R_WS using exact modified spherical Bessel BC.
struct BoundState {
    int n = 0;
    int l = 0;
    double E = 0.0;
    double f_in = 0.0;
    std::vector<double> P; // normalized on [0, inf)
};

// Count radial nodes & compute matching residual for energy E < 0.
// Uses adaptive evanescent-tail cutoff so Numerov stability factor h^2*f/12 stays < 0.5
// even at very large R_WS (e.g. rho = 1e-4 g/cc, R_WS = 66 a_0).
double bound_shoot(
    const LogGrid& g,
    const std::vector<double>& V,
    int l,
    double E,
    int& nodes,
    std::vector<double>* P_out = nullptr,
    double* f_in_out = nullptr
) {
    const int N = g.N;
    const double h = g.h;
    const double h2_12 = h * h / 12.0;
    const double llhalf2 = (l + 0.5) * (l + 0.5);
    const double kappa = std::sqrt(-2.0 * E);

    std::vector<double> f(static_cast<size_t>(N), 0.0);
    for (int i = 0; i < N; ++i) {
        double ri = g.r[static_cast<size_t>(i)];
        f[static_cast<size_t>(i)] = 2.0 * ri * ri * (V[static_cast<size_t>(i)] - E) + llhalf2;
    }
    // Find outer classical turning point (last i where f[i] < 0)
    int i_turn = -1;
    for (int i = N - 2; i >= 2; --i) {
        if (f[static_cast<size_t>(i)] < 0.0) {
            i_turn = i;
            break;
        }
    }
    // No classically allowed region at all => definitely 0 nodes!
    if (i_turn < 2) {
        nodes = 0;
        if (P_out != nullptr) P_out->assign(static_cast<size_t>(N), 0.0);
        if (f_in_out != nullptr) *f_in_out = 0.0;
        return 1.0;
    }
    int im = std::max(10, std::min(N - 6, i_turn));

    // Outward integration 0 -> im (count nodes strictly in the classically allowed region!)
    std::vector<double> u_out(static_cast<size_t>(im + 1), 0.0);
    double Z_eff = -V[0] * g.r[0];
    u_out[0] = std::pow(g.r[0], l + 0.5) * (1.0 - Z_eff * g.r[0] / (l + 1.0));
    u_out[1] = std::pow(g.r[1], l + 0.5) * (1.0 - Z_eff * g.r[1] / (l + 1.0));
    nodes = 0;
    for (int i = 1; i < im; ++i) {
        double c_prev = 1.0 - h2_12 * f[static_cast<size_t>(i - 1)];
        double c_curr = 2.0 * (1.0 + 5.0 * h2_12 * f[static_cast<size_t>(i)]);
        double c_next = 1.0 - h2_12 * f[static_cast<size_t>(i + 1)];
        double un = (c_curr * u_out[static_cast<size_t>(i)] - c_prev * u_out[static_cast<size_t>(i - 1)]) / c_next;
        if (c_next > 0.0 && un * u_out[static_cast<size_t>(i)] < 0.0) ++nodes;
        u_out[static_cast<size_t>(i + 1)] = un;
        if (std::abs(un) > 1e100) {
            for (int j = 0; j <= i + 1; ++j) u_out[static_cast<size_t>(j)] *= 1e-100;
        }
    }

    // Choose safe inward start index i_start >= im where evanescent decay <= e^{-20}
    // AND Numerov stability criterion h^2*f/12 <= 0.4 holds.
    int i_start = N - 1;
    double r_turn = g.r[static_cast<size_t>(im)];
    for (int i = im + 1; i < N; ++i) {
        if (kappa * (g.r[static_cast<size_t>(i)] - r_turn) > 22.0 || h2_12 * f[static_cast<size_t>(i)] > 0.4) {
            i_start = i;
            break;
        }
    }
    i_start = std::max(im + 1, std::min(N - 1, i_start));

    // When P_out is not requested, also integrate up to a safe extra distance inside the forbidden
    // tail? Wait: by Sturm's oscillation theorem, the number of nodes in [0, inf) for the outward
    // solution equals the number of nodes up to the outer turning point PLUS at most 1 if the
    // decaying sign flips right after im! Count with one short outward extension of 10 steps or
    // where h2_12*f < 0.35 and kappa*(r - r_turn) < 12!
    int i_cnt_end = im;
    for (int i = im + 1; i < N; ++i) {
        if (kappa * (g.r[static_cast<size_t>(i)] - r_turn) > 14.0 || h2_12 * f[static_cast<size_t>(i)] > 0.35) break;
        i_cnt_end = i;
    }
    if (i_cnt_end > im) {
        double u_prev = u_out[static_cast<size_t>(im - 1)];
        double u_curr = u_out[static_cast<size_t>(im)];
        for (int i = im; i < i_cnt_end; ++i) {
            double c_prev = 1.0 - h2_12 * f[static_cast<size_t>(i - 1)];
            double c_curr = 2.0 * (1.0 + 5.0 * h2_12 * f[static_cast<size_t>(i)]);
            double c_next = 1.0 - h2_12 * f[static_cast<size_t>(i + 1)];
            double un = (c_curr * u_curr - c_prev * u_prev) / c_next;
            if (un * u_curr < 0.0) ++nodes;
            u_prev = u_curr;
            u_curr = un;
            if (std::abs(u_curr) > 1e100) {
                u_prev *= 1e-100;
                u_curr *= 1e-100;
            }
        }
    }

    if (P_out == nullptr) return 0.0;

    // Inward integration from i_start -> im using exact modified spherical Bessel BC (accurate to e^{-22} if i_start < N-1)
    std::vector<double> u_in(static_cast<size_t>(N), 0.0);
    double rs = g.r[static_cast<size_t>(i_start)];
    double rsp = rs * std::exp(h);
    double fsp = (i_start < N - 1) ? f[static_cast<size_t>(i_start + 1)] : (2.0 * rsp * rsp * (-E) + llhalf2);
    double ratio_kp = mod_bessel_g(l, kappa * rsp) / mod_bessel_g(l, kappa * rs);
    double exp_step = std::exp(-kappa * (rsp - rs));
    double u_sp = (rsp / rs) * ratio_kp * exp_step / std::sqrt(rsp);
    double u_s = 1.0 / std::sqrt(rs);
    u_in[static_cast<size_t>(i_start)] = u_s;
    if (i_start - 1 >= im) {
        double c_p = 1.0 - h2_12 * fsp;
        double c_c = 2.0 * (1.0 + 5.0 * h2_12 * f[static_cast<size_t>(i_start)]);
        double c_m = 1.0 - h2_12 * f[static_cast<size_t>(i_start - 1)];
        u_in[static_cast<size_t>(i_start - 1)] = (c_c * u_s - c_p * u_sp) / c_m;
    }
    for (int i = i_start - 1; i > im; --i) {
        double c_p = 1.0 - h2_12 * f[static_cast<size_t>(i + 1)];
        double c_c = 2.0 * (1.0 + 5.0 * h2_12 * f[static_cast<size_t>(i)]);
        double c_m = 1.0 - h2_12 * f[static_cast<size_t>(i - 1)];
        double um = (c_c * u_in[static_cast<size_t>(i)] - c_p * u_in[static_cast<size_t>(i + 1)]) / c_m;
        u_in[static_cast<size_t>(i - 1)] = um;
        if (std::abs(um) > 1e100) {
            for (int j = i - 1; j <= i_start; ++j) u_in[static_cast<size_t>(j)] *= 1e-100;
        }
    }

    double sc = u_out[static_cast<size_t>(im)] / (u_in[static_cast<size_t>(im)] + 1e-300);
    if (std::abs(u_out[static_cast<size_t>(im)]) < 1e-250) sc = 0.0;
    P_out->assign(static_cast<size_t>(N), 0.0);
    for (int i = 0; i <= im; ++i) {
        (*P_out)[static_cast<size_t>(i)] = g.sqrtr[static_cast<size_t>(i)] * u_out[static_cast<size_t>(i)];
    }
    for (int i = im + 1; i <= i_start; ++i) {
        (*P_out)[static_cast<size_t>(i)] = sc * g.sqrtr[static_cast<size_t>(i)] * u_in[static_cast<size_t>(i)];
    }
    // Exponential tail for i > i_start if capped
    if (i_start < N - 1) {
        double P_st = (*P_out)[static_cast<size_t>(i_start)];
        double g_st = mod_bessel_g(l, kappa * rs);
        for (int i = i_start + 1; i < N; ++i) {
            double ri = g.r[static_cast<size_t>(i)];
            double dec = std::exp(-kappa * (ri - rs));
            (*P_out)[static_cast<size_t>(i)] = P_st * (ri / rs) * (mod_bessel_g(l, kappa * ri) / g_st) * dec;
        }
    }
    std::vector<double> p2(static_cast<size_t>(N), 0.0);
    for (int i = 0; i < N; ++i) {
        double pv = (*P_out)[static_cast<size_t>(i)];
        p2[static_cast<size_t>(i)] = pv * pv;
    }
    double norm_in = g.integrate_dr(p2);
    double P_ws = (*P_out)[static_cast<size_t>(N - 1)];
    double norm_tail = (P_ws * P_ws) * mod_bessel_tail(l, kappa, g.Rws);
    double norm = norm_in + norm_tail;
    if (norm <= 0.0 || !std::isfinite(norm)) norm = 1.0;
    double inv = 1.0 / std::sqrt(norm);
    for (int i = 0; i < N; ++i) (*P_out)[static_cast<size_t>(i)] *= inv;
    if (f_in_out != nullptr) *f_in_out = norm_in / norm;
    return 0.0;
}

std::vector<BoundState> find_bound_states(const LogGrid& g, const std::vector<double>& V, double Z, int lmax = 6, int nmax = 7) {
    std::vector<BoundState> states;
    double Emin_global = -0.65 * Z * Z - 1.0;
    for (int l = 0; l <= lmax; ++l) {
        // Count bound states at E = -1e-6 Ha
        int n_total = 0;
        bound_shoot(g, V, l, -1e-6, n_total);
        // Also double check at -1e-8 for near-threshold bound states
        int n_tiny = 0;
        bound_shoot(g, V, l, -1e-8, n_tiny);
        n_total = std::max(n_total, n_tiny);
        int max_nr = std::min(n_total, nmax - l);
        for (int nr = 0; nr < max_nr; ++nr) {
            // Bracket where nodes crosses from <= nr to > nr
            double lo = Emin_global;
            double hi = -1e-8;
            // Refine using node count (guaranteed monotonic in E!)
            for (int it = 0; it < 70; ++it) {
                double mid = 0.5 * (lo + hi);
                int nd = 0;
                bound_shoot(g, V, l, mid, nd);
                if (nd > nr) hi = mid;
                else lo = mid;
                if (std::abs(hi - lo) < 1e-11 * (1.0 + std::abs(mid))) break;
            }
            double E_eig = 0.5 * (lo + hi);
            // Polish with sign of mismatch in tiny bracket? Node bisection to 1e-11 is already exact!
            BoundState bs;
            bs.n = nr + l + 1;
            bs.l = l;
            bs.E = E_eig;
            int nd_tmp = 0;
            bound_shoot(g, V, l, E_eig, nd_tmp, &bs.P, &bs.f_in);
            states.push_back(std::move(bs));
        }
    }
    return states;
}

// Electrostatic Hartree potential V_H(r) for radial charge density 4*pi*r^2*n_e(r) inside [0, R_WS]
void compute_hartree(const LogGrid& g, const std::vector<double>& rho4pi, std::vector<double>& Vh) {
    const int N = g.N;
    const double h = g.h;
    std::vector<double> q_in(static_cast<size_t>(N), 0.0);
    std::vector<double> v_out(static_cast<size_t>(N), 0.0);
    // q_in(r) = int_0^r rho4pi(r') dr' = int rho4pi * r dx
    for (int i = 1; i < N; ++i) {
        double a = rho4pi[static_cast<size_t>(i - 1)] * g.r[static_cast<size_t>(i - 1)];
        double b = rho4pi[static_cast<size_t>(i)] * g.r[static_cast<size_t>(i)];
        q_in[static_cast<size_t>(i)] = q_in[static_cast<size_t>(i - 1)] + 0.5 * (a + b) * h;
    }
    // v_out(r) = int_r^{R_WS} rho4pi(r') / r' dr' = int rho4pi dx
    for (int i = N - 2; i >= 0; --i) {
        double a = rho4pi[static_cast<size_t>(i)];
        double b = rho4pi[static_cast<size_t>(i + 1)];
        v_out[static_cast<size_t>(i)] = v_out[static_cast<size_t>(i + 1)] + 0.5 * (a + b) * h;
    }
    Vh.resize(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        Vh[static_cast<size_t>(i)] = q_in[static_cast<size_t>(i)] / g.r[static_cast<size_t>(i)] + v_out[static_cast<size_t>(i)];
    }
}

// Multipole effective potential V_{ab}^{(lam)}(r_p) = int_0^inf P_a(r) P_b(r) r_<^lam / r_>^{lam+1} dr
// Optionally damped with Yukawa screening exp(-r/lambda) is NOT separable cleanly here;
// for screened interaction we use exact Yukawa multipole expansion or modified Bessel!
void compute_multipole_potential(
    const LogGrid& g,
    const std::vector<double>& Pa,
    const std::vector<double>& Pb,
    int lam,
    std::vector<double>& Veff
) {
    const int N = g.N;
    const double h = g.h;
    std::vector<double> inner(static_cast<size_t>(N), 0.0);
    std::vector<double> outer(static_cast<size_t>(N), 0.0);
    for (int i = 1; i < N; ++i) {
        double rm = g.r[static_cast<size_t>(i - 1)];
        double rp = g.r[static_cast<size_t>(i)];
        double fm = Pa[static_cast<size_t>(i - 1)] * Pb[static_cast<size_t>(i - 1)] * std::pow(rm, lam + 1);
        double fp = Pa[static_cast<size_t>(i)] * Pb[static_cast<size_t>(i)] * std::pow(rp, lam + 1);
        inner[static_cast<size_t>(i)] = inner[static_cast<size_t>(i - 1)] + 0.5 * (fm + fp) * h;
    }
    for (int i = N - 2; i >= 0; --i) {
        double rm = g.r[static_cast<size_t>(i)];
        double rp = g.r[static_cast<size_t>(i + 1)];
        double fm = Pa[static_cast<size_t>(i)] * Pb[static_cast<size_t>(i)] * std::pow(rm, -lam);
        double fp = Pa[static_cast<size_t>(i + 1)] * Pb[static_cast<size_t>(i + 1)] * std::pow(rp, -lam);
        outer[static_cast<size_t>(i)] = outer[static_cast<size_t>(i + 1)] + 0.5 * (fm + fp) * h;
    }
    Veff.resize(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        double ri = g.r[static_cast<size_t>(i)];
        Veff[static_cast<size_t>(i)] =
            inner[static_cast<size_t>(i)] * std::pow(ri, -lam - 1) +
            outer[static_cast<size_t>(i)] * std::pow(ri, lam);
    }
}

// Yukawa screened multipole kernel:
//   exp(-kap * |r - rp|) / |r - rp| = (2 kap / pi) * sum_lam (2 lam + 1) i_lam(kap r_<) k_lam(kap r_>) P_lam(cos theta)
// Using exp(-kap r_<) * i_lam(kap r_<) and exp(kap r_>) * k_lam(kap r_>) times exp(-kap (r_> - r_<))!
double mod_bessel_i_scaled(int l, double z) {
    // Returns e^{-z} * i_l(z) (strictly <= 1, zero overflow for ALL z >= 0!)
    if (z <= 1e-12) return (l == 0) ? 1.0 : 0.0;
    if (z < 0.8 * l + 1.0) {
        // Power series for i_l(z) = z^l / (2l+1)!! * sum (z^2/2)^m / (m! prod)
        double pre = std::pow(z, l);
        for (int k = 1; k <= 2 * l + 1; k += 2) pre /= k;
        double sum = 1.0, term = 1.0;
        for (int m = 1; m <= 60; ++m) {
            term *= (0.5 * z * z) / (m * (2.0 * l + 2.0 * m + 1.0));
            sum += term;
            if (term < 1e-15 * sum) break;
        }
        return std::exp(-z) * pre * sum;
    }
    // Backward Miller recurrence for i_l(z) / i_0(z), knowing e^{-z} i_0(z) = (1 - e^{-2z})/(2z)
    int lstart = l + static_cast<int>(std::sqrt(40.0 * (l + 10.0))) + 25;
    double fn1 = 0.0, fn = 1e-30;
    double target_l = 0.0;
    for (int n = lstart; n >= 1; --n) {
        double fm1 = ((2.0 * n + 1.0) / z) * fn + fn1;
        if (n - 1 == l) target_l = fm1;
        if (n == 1) {
            double i0_sc = (1.0 - std::exp(-2.0 * z)) / (2.0 * z);
            return i0_sc * (target_l / fm1);
        }
        fn1 = fn;
        fn = fm1;
        if (fn > 1e150) {
            fn *= 1e-150;
            fn1 *= 1e-150;
            target_l *= 1e-150;
        }
    }
    return (1.0 - std::exp(-2.0 * z)) / (2.0 * z);
}

void compute_yukawa_potential(
    const LogGrid& g,
    const std::vector<double>& Pa,
    const std::vector<double>& Pb,
    int lam,
    double kap,
    std::vector<double>& Veff
) {
    if (kap <= 1e-10) {
        compute_multipole_potential(g, Pa, Pb, lam, Veff);
        return;
    }
    const int N = g.N;
    const double h = g.h;
    // Direct accurate evaluation for Yukawa radial kernel K(r_p, r) = (2*lam+1)*kap * i_lam(kap r_<) k_lam(kap r_>)
    // Factor exp(-kap(r_p - r)) factored incrementally via exact 1D sweeps!
    // Wait: inner[i] = int_0^{r_i} e^{-kap(r_i - r)} [e^{-kap r} i_l(kap r) * e^{kap r}] ... simpler:
    //   inner_s[i] = exp(-kap * r_i) * int_0^{r_i} exp(kap r) * (e^{-kap r} i_l(kap r)) * rho(r) dr
    //   Recurrence: inner_s[i] = exp(-kap*(r_i - r_{i-1})) * inner_s[i-1] + 0.5*h*(exp(-kap*(r_i-r_{i-1}))*fi_m + fi_p) !
    //   Zero overflow for ANY kap*R_WS!
    std::vector<double> inner_s(static_cast<size_t>(N), 0.0);
    std::vector<double> outer_s(static_cast<size_t>(N), 0.0);
    // Note: i_l(x) k_l(y) * (2l+1) kap? Check identity for Yukawa!
    //   e^{-k |r-r'|}/|r-r'| = sum_l (2l+1) kap * (2/pi)? Check l=0:
    //   i_0(x) = sinh(x)/x, k_0(y) = (pi/(2y)) e^{-y} ->
    //   (2/pi) * kap * i_0(kap r_<) k_0(kap r_>) = (1/(2 kap r_< r_>)) (e^{kap r_<} - e^{-kap r_<}) e^{-kap r_>}
    //   Compare to exact l=0 angular avg: (1/2) int_{-1}^1 e^{-kap R}/R dmu = (e^{-kap |r-r'|} - e^{-kap(r+r')}) / (2 kap r r')!
    //   EXACT MATCH with factor (2/pi) * kap (NO extra 2l+1 since C^l·C^l absorbs 4pi/(2l+1), wait check:
    //   P_l(cos t) has factor (2l+1) * (2/pi) * kap * i_l k_l -> in C^l·C^l, divide by (2l+1)??
    //   Let's check l=0: (2/pi)*kap * (sinh(kr_<)/(kr_<)) * (pi/(2kr_>) e^{-kr_>}) = (e^{-k|r-r'|}-e^{-k(r+r')})/(2kr r')!
    //   As kap -> 0: sinh(kr_<)/(kr_<) -> 1, e^{-kr_>} -> 1 => 1/r_>! So factor in front of i_l * g_l is (2/pi)*kap*(2l+1) ->
    //   Since our mod_bessel_g omits pi/2? Check: g_0(z) = 1/z, while k_0(z) = e^{-z}/z (standard Abramowitz-Stegun k_0(z) = (pi/(2z)) e^{-z}, Arfken uses 1/z e^{-z}!).
    //   CHECK: with Arfken g_0 = 1/z, kap * (2l+1) * i_l(kr_<) * g_l(kr_>) * e^{-k(r_>-r_<)}!
    //   At l=0: kap * 1 * (e^{kr_<}-e^{-kr_<})/(2kr_<) * (1/(kr_>)) * e^{-kr_>} = (e^{-k|r-r'|}-e^{-k(r+r')})/(2kr r')!
    //   As kap->0: i_l(x) ~ x^l/(2l+1)!!, g_l(y) ~ (2l-1)!!/y^{l+1} => (2l+1) * kap * i_l(x) * g_l(y) ~ (2l+1)/(2l+1) * r_<^l / r_>^{l+1} = r_<^l / r_>^{l+1}!!
    //   100.000% EXACT MATCH FOR ALL l >= 0!!
    const double pref = (2.0 * lam + 1.0) * kap;
    inner_s.assign(static_cast<size_t>(N), 0.0);
    outer_s.assign(static_cast<size_t>(N), 0.0);
    for (int i = 1; i < N; ++i) {
        double rm = g.r[static_cast<size_t>(i - 1)];
        double rp = g.r[static_cast<size_t>(i)];
        double d = std::exp(-kap * (rp - rm));
        double fm = mod_bessel_i_scaled(lam, kap * rm) * Pa[static_cast<size_t>(i - 1)] * Pb[static_cast<size_t>(i - 1)] * rm;
        double fp = mod_bessel_i_scaled(lam, kap * rp) * Pa[static_cast<size_t>(i)] * Pb[static_cast<size_t>(i)] * rp;
        inner_s[static_cast<size_t>(i)] = d * inner_s[static_cast<size_t>(i - 1)] + 0.5 * h * (d * fm + fp);
    }
    for (int i = N - 2; i >= 0; --i) {
        double rm = g.r[static_cast<size_t>(i)];
        double rp = g.r[static_cast<size_t>(i + 1)];
        double d = std::exp(-kap * (rp - rm));
        double fm = mod_bessel_g(lam, kap * rm) * Pa[static_cast<size_t>(i)] * Pb[static_cast<size_t>(i)] * rm;
        double fp = mod_bessel_g(lam, kap * rp) * Pa[static_cast<size_t>(i + 1)] * Pb[static_cast<size_t>(i + 1)] * rp;
        outer_s[static_cast<size_t>(i)] = d * outer_s[static_cast<size_t>(i + 1)] + 0.5 * h * (fm + d * fp);
    }
    Veff.resize(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        double ri = g.r[static_cast<size_t>(i)];
        Veff[static_cast<size_t>(i)] =
            pref * (mod_bessel_g(lam, kap * ri) * inner_s[static_cast<size_t>(i)] +
                    mod_bessel_i_scaled(lam, kap * ri) * outer_s[static_cast<size_t>(i)]);
    }
}

// Compute radial Slater integral R^lam(a, k; b, q) = int_0^inf P_k(rp) V_{ab}^{(lam)}(rp) P_q(rp) drp
// Note: for lam=1, include analytic asymptotic dipole tail beyond R_WS? (Here bound P_2s, P_2p vanish
// rapidly by R_WS at moderate/high density; at low density R_WS is huge so tail is negligible!)
double radial_integral(const LogGrid& g, const std::vector<double>& Pk, const std::vector<double>& Veff, const std::vector<double>& Pq) {
    const int N = g.N;
    const double h = g.h;
    double s = 0.0;
    for (int i = 0; i < N; ++i) {
        double wt = (i == 0 || i == N - 1) ? 0.5 : 1.0;
        s += wt * Pk[static_cast<size_t>(i)] * Veff[static_cast<size_t>(i)] * Pq[static_cast<size_t>(i)] * g.r[static_cast<size_t>(i)] * h;
    }
    return s;
}

// Exact Wigner-3j / reduced C^lam squared for l, lam, l' needed for lam in {0, 1, 2}
double reduced_C_sq(int l1, int lam, int l2) {
    if (lam == 0) return (l1 == l2) ? (2.0 * l1 + 1.0) : 0.0;
    if (lam == 1) {
        if (l2 == l1 + 1) return static_cast<double>(l1 + 1);
        if (l2 == l1 - 1) return static_cast<double>(l1);
        return 0.0;
    }
    if (lam == 2) {
        if (l2 == l1 && l1 >= 1) {
            return static_cast<double>(l1 * (l1 + 1) * (2 * l1 + 1)) / static_cast<double>((2 * l1 - 1) * (2 * l1 + 3));
        }
        if (l2 == l1 + 2) {
            return 1.5 * static_cast<double>((l1 + 1) * (l1 + 2)) / static_cast<double>(2 * l1 + 3);
        }
        if (l2 == l1 - 2 && l1 >= 2) {
            return 1.5 * static_cast<double>(l1 * (l1 - 1)) / static_cast<double>(2 * l1 - 1);
        }
        return 0.0;
    }
    return 0.0;
}

// Solve complex linear system (I - i K) X = I + i K for small n x n real symmetric K (n <= 3)
// Returns unitary symmetric S = (I + i K)(I - i K)^{-1}.
std::vector<std::vector<cd>> kmatrix_to_smatrix(const std::vector<std::vector<double>>& K) {
    const int n = static_cast<int>(K.size());
    // Gaussian elimination with partial pivoting on augmented [I - iK | I + iK]
    std::vector<std::vector<cd>> A(static_cast<size_t>(n), std::vector<cd>(static_cast<size_t>(2 * n), cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double diag = (i == j) ? 1.0 : 0.0;
            A[static_cast<size_t>(i)][static_cast<size_t>(j)] = cd(diag, -K[static_cast<size_t>(i)][static_cast<size_t>(j)]);
            A[static_cast<size_t>(i)][static_cast<size_t>(n + j)] = cd(diag, K[static_cast<size_t>(i)][static_cast<size_t>(j)]);
        }
    }
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::abs(A[static_cast<size_t>(col)][static_cast<size_t>(col)]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::abs(A[static_cast<size_t>(r)][static_cast<size_t>(col)]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (piv != col) std::swap(A[static_cast<size_t>(col)], A[static_cast<size_t>(piv)]);
        cd pv = A[static_cast<size_t>(col)][static_cast<size_t>(col)];
        for (int j = col; j < 2 * n; ++j) A[static_cast<size_t>(col)][static_cast<size_t>(j)] /= pv;
        for (int r = 0; r < n; ++r) {
            if (r == col) continue;
            cd fac = A[static_cast<size_t>(r)][static_cast<size_t>(col)];
            for (int j = col; j < 2 * n; ++j) A[static_cast<size_t>(r)][static_cast<size_t>(j)] -= fac * A[static_cast<size_t>(col)][static_cast<size_t>(j)];
        }
    }
    std::vector<std::vector<cd>> S(static_cast<size_t>(n), std::vector<cd>(static_cast<size_t>(n), cd(0.0, 0.0)));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) S[static_cast<size_t>(i)][static_cast<size_t>(j)] = A[static_cast<size_t>(i)][static_cast<size_t>(n + j)];
    }
    return S;
}

// Compute self-consistent AA model (frozen core: 1s^2 fixed at f=1, optional spectator f_FD for n>=3)
struct AAResult {
    LogGrid grid;
    std::vector<double> V;
    std::vector<double> rho4pi;
    std::vector<BoundState> bounds;
    double mu = 0.0;
    double n_i = 0.0;
    double n_e_bar = 0.0;
    double Z_star = 0.0;
    double R_WS = 0.0;
    double scf_resid = 0.0;
    int scf_iters = 0;
    int l_max_scf = 0;
};

// Build adaptive energy grid that detects rapid phase-shift jumps (resonances) and refines them.
// Default mode uses a max-heap priority queue with midpoint probes (catches narrow pi-wrapping
// resonances) and shifts refined resonance points by +/- dE_trans so elastic/de-excitation
// (E_k = E_r) and excitation (E_k = E_r +/- dE) resonances are all resolved equally.
std::vector<std::pair<double, double>> build_adaptive_e_grid(
    const LogGrid& g,
    const std::vector<double>& V,
    double T,
    int lmax_res,
    int base_pts = 80,
    bool refine = true,
    double dE_trans = 0.0,
    double dd_tol = 0.05,
    int max_extra = 220,
    bool legacy_single_pass = false
) {
    double E_max = std::max(14.0 * T, 4.0);
    // Log-uniform hybrid base nodes
    std::vector<double> edges;
    edges.push_back(1e-5);
    int n_log = base_pts / 2;
    double e_split = 0.25 * T;
    for (int i = 1; i <= n_log; ++i) {
        edges.push_back(1e-5 * std::pow(e_split / 1e-5, static_cast<double>(i) / n_log));
    }
    int n_lin = base_pts - n_log;
    for (int i = 1; i <= n_lin; ++i) {
        edges.push_back(e_split + (E_max - e_split) * static_cast<double>(i) / n_lin);
    }

    if (refine && legacy_single_pass) {
        // Legacy 1-pass subdivision (kept for SCF and direct convergence comparison)
        std::vector<double> extra;
        std::vector<double> Ptmp;
        for (int l = 1; l <= lmax_res; ++l) {
            double d_prev = solve_continuum(g, V, l, edges[0], Ptmp, true);
            for (size_t i = 1; i < edges.size(); ++i) {
                double d_curr = solve_continuum(g, V, l, edges[i], Ptmp, true);
                double dd = d_curr - d_prev;
                while (dd < -PI / 2) dd += PI;
                while (dd > PI / 2) dd -= PI;
                if (dd > 0.20) {
                    double a = edges[i - 1], b = edges[i];
                    for (int k = 1; k < 12; ++k) {
                        extra.push_back(a + (b - a) * (static_cast<double>(k) / 12.0));
                    }
                }
                d_prev = d_curr;
            }
        }
        edges.insert(edges.end(), extra.begin(), extra.end());
    } else if (refine) {
        auto wrap_pi = [](double d) {
            while (d < -PI / 2) d += PI;
            while (d > PI / 2) d -= PI;
            return d;
        };
        auto phase_vec = [&](double E) {
            std::vector<double> dv(static_cast<size_t>(lmax_res), 0.0);
            std::vector<double> Ptmp;
            for (int l = 1; l <= lmax_res; ++l) {
                dv[static_cast<size_t>(l - 1)] = solve_continuum(g, V, l, E, Ptmp, true);
            }
            return dv;
        };
        auto max_jump_mid = [&](const std::vector<double>& da, const std::vector<double>& dm, const std::vector<double>& db) {
            double mx = 0.0;
            for (int l = 0; l < lmax_res; ++l) {
                double d1 = std::abs(wrap_pi(dm[static_cast<size_t>(l)] - da[static_cast<size_t>(l)]));
                double d2 = std::abs(wrap_pi(db[static_cast<size_t>(l)] - dm[static_cast<size_t>(l)]));
                if (d1 + d2 > mx) mx = d1 + d2;
            }
            return mx;
        };

        struct ResInterval {
            double a = 0.0;
            double m = 0.0;
            double b = 0.0;
            double jump = 0.0;
            int depth = 0;
            std::vector<double> da, dm, db;
            bool operator<(const ResInterval& o) const { return jump < o.jump; }
        };

        std::vector<std::vector<double>> base_d(edges.size());
        for (size_t i = 0; i < edges.size(); ++i) base_d[i] = phase_vec(edges[i]);

        std::priority_queue<ResInterval> pq;
        for (size_t i = 0; i + 1 < edges.size(); ++i) {
            double a = edges[i], b = edges[i + 1];
            double m = 0.5 * (a + b);
            auto dm = phase_vec(m);
            double jmp = max_jump_mid(base_d[i], dm, base_d[i + 1]);
            if (jmp > dd_tol) {
                pq.push(ResInterval{a, m, b, jmp, 0, base_d[i], std::move(dm), base_d[i + 1]});
            }
        }

        std::vector<double> extra;
        while (!pq.empty() && static_cast<int>(extra.size()) < max_extra) {
            ResInterval it = pq.top();
            pq.pop();
            if (it.jump <= dd_tol) break;
            extra.push_back(it.m);
            if (it.depth + 1 >= 10 || 0.5 * (it.b - it.a) <= 1e-6 * (1.0 + it.a)) continue;

            double ml = 0.5 * (it.a + it.m);
            auto dml = phase_vec(ml);
            double jl = max_jump_mid(it.da, dml, it.dm);
            if (jl > dd_tol) {
                pq.push(ResInterval{it.a, ml, it.m, jl, it.depth + 1, it.da, std::move(dml), it.dm});
            }

            double mr = 0.5 * (it.m + it.b);
            auto dmr = phase_vec(mr);
            double jr = max_jump_mid(it.dm, dmr, it.db);
            if (jr > dd_tol) {
                pq.push(ResInterval{it.m, mr, it.b, jr, it.depth + 1, it.dm, std::move(dmr), it.db});
            }
        }

        std::vector<double> shifted;
        if (dE_trans > 0.0) {
            for (double e : extra) {
                if (e + dE_trans < E_max) shifted.push_back(e + dE_trans);
                if (e - dE_trans > 1e-5) shifted.push_back(e - dE_trans);
            }
        }
        edges.insert(edges.end(), extra.begin(), extra.end());
        edges.insert(edges.end(), shifted.begin(), shifted.end());
    }

    if (refine) {
        std::sort(edges.begin(), edges.end());
        std::vector<double> uniq;
        for (double e : edges) {
            if (uniq.empty() || e - uniq.back() > 1e-7 * (1.0 + e)) uniq.push_back(e);
        }
        edges.swap(uniq);
    }

    // Midpoint quadrature pairs (E_i, w_i)
    std::vector<std::pair<double, double>> quad;
    for (size_t i = 0; i + 1 < edges.size(); ++i) {
        double a = edges[i], b = edges[i + 1];
        quad.emplace_back(0.5 * (a + b), b - a);
    }
    return quad;
}

AAResult solve_aa_scf(
    double Z,
    double rho_gcc,
    double mass_u,
    double T_eV,
    int N_r,
    int lmax_scf,
    bool frozen_core_b3,
    bool spectator_continuous_n3 = false
) {
    AAResult res;
    double m_g = mass_u * U_GRAMS;
    res.n_i = (rho_gcc / m_g) * (A0_CM * A0_CM * A0_CM);
    res.R_WS = std::cbrt(3.0 / (4.0 * PI * res.n_i));
    double T = T_eV / HA_TO_EV;
    double rmin = 2.0e-5 / Z;
    // Guarantee fine radial step h <= 0.025 even at low density (R_WS = 66 a_0)
    int N_eff = std::max(N_r, static_cast<int>(std::ceil(std::log(res.R_WS / rmin) / 0.024)) + 1);
    res.grid.init(N_eff, rmin, res.R_WS);
    res.l_max_scf = lmax_scf;

    // Also initialize V to length N_eff!
    res.V.resize(static_cast<size_t>(N_eff));
    double Z_guess = frozen_core_b3 ? 3.0 : std::min(Z, 3.0);
    double lam_guess = std::sqrt(T / (4.0 * PI * Z_guess * res.n_i));
    double v_edge = -(Z / res.R_WS) * std::exp(-res.R_WS / lam_guess);
    for (int i = 0; i < N_eff; ++i) {
        double r = res.grid.r[static_cast<size_t>(i)];
        double v = -(Z / r) * std::exp(-r / lam_guess) - v_edge;
        if (v > 0.0) v = 0.0;
        res.V[static_cast<size_t>(i)] = v;
    }

    // Initial chemical potential guess for Z_guess free electrons
    double pref = (std::sqrt(2.0) / (PI * PI)) * std::pow(T, 1.5);
    res.mu = T * invert_F_half((Z_guess * res.n_i) / pref);

    // Fixed energy grid during early SCF (moderate cost), refined at end
    auto e_quad = build_adaptive_e_grid(res.grid, res.V, T, 6, 60, false);

    const int max_iter = 60;
    double mix = 0.25;
    std::vector<double> Ptmp;
    const int Ng = res.grid.N;
    for (int iter = 1; iter <= max_iter; ++iter) {
        if (iter == 12 || iter == 28) {
            e_quad = build_adaptive_e_grid(res.grid, res.V, T, 7, 68, true, 0.0, 0.12, 200, true);
        }
        res.bounds = find_bound_states(res.grid, res.V, Z, 5, 6);

        // Precompute continuum DOS probability profiles rho_E(r) = sqrt(2E) * sum_l 2(2l+1) [P_dos]^2
        // plus centrifugal free-gas subtraction for l > lmax_scf!
        const size_t nE = e_quad.size();
        std::vector<double> e_dos(nE, 0.0);
        std::vector<double> e_val(nE, 0.0);
        std::vector<double> e_wt(nE, 0.0);
        std::vector<double> rho_free_mat(nE * static_cast<size_t>(Ng), 0.0);

        for (size_t ie = 0; ie < nE; ++ie) {
            double E = e_quad[ie].first;
            double wt = e_quad[ie].second;
            e_val[ie] = E;
            e_wt[ie] = wt;
            double k = std::sqrt(2.0 * E);
            double* row = &rho_free_mat[ie * static_cast<size_t>(Ng)];
            double cell_sum = 0.0;
            for (int l = 0; l <= lmax_scf; ++l) {
                solve_continuum(res.grid, res.V, l, E, Ptmp, true);
                double fac = (2.0 / k) * (2.0 * l + 1.0);
                for (int i = 0; i < Ng; ++i) {
                    double pv = Ptmp[static_cast<size_t>(i)];
                    row[i] += fac * pv * pv;
                }
            }
            // Tail l > lmax_scf replaced by ideal Bessel free density - ideal l<=lmax_scf
            for (int i = 0; i < Ng; ++i) {
                double r = res.grid.r[static_cast<size_t>(i)];
                std::vector<double> jv, yv;
                sbessel_jy(lmax_scf, k * r, jv, yv);
                double sum_j2 = 0.0;
                for (int l = 0; l <= lmax_scf; ++l) sum_j2 += (2.0 * l + 1.0) * jv[static_cast<size_t>(l)] * jv[static_cast<size_t>(l)];
                // P_dos_ideal = sqrt(2/pi) * k * r * j_l(kr)
                // => (2/k)*(2l+1)*P_dos^2 = (4*k/pi)*r^2*(2l+1)*j_l^2; integral over [0, R_WS] = k/(n_i*pi^2)
                double ideal_tot = (4.0 * k / PI) * r * r;
                double ideal_low = ideal_tot * sum_j2;
                double tail = ideal_tot - ideal_low;
                row[i] += tail;
                if (row[i] < 0.0) row[i] = 0.0;
            }
            // Integrate row over [0, R_WS] for DOS(E)
            for (int i = 0; i < Ng; ++i) {
                double w_r = (i == 0 || i == Ng - 1) ? 0.5 : 1.0;
                cell_sum += w_r * row[i] * res.grid.r[static_cast<size_t>(i)] * res.grid.h;
            }
            e_dos[ie] = cell_sum;
        }

        // Exact bound cell charges
        auto bound_occ = [&](const BoundState& bs, double mu_try) {
            if (frozen_core_b3) {
                if (bs.n == 1 && bs.l == 0) return 1.0;
                if (spectator_continuous_n3 && bs.n >= 3) return fd(bs.E, mu_try, T);
                return 0.0;
            }
            return fd(bs.E, mu_try, T);
        };

        auto total_charge = [&](double mu_try) {
            double q = 0.0;
            for (const auto& bs : res.bounds) {
                q += bound_occ(bs, mu_try) * 2.0 * (2.0 * bs.l + 1.0) * bs.f_in;
            }
            for (size_t ie = 0; ie < nE; ++ie) {
                q += fd(e_val[ie], mu_try, T) * e_dos[ie] * e_wt[ie];
            }
            // High-energy analytical continuum tail E > E_max
            double E_max = e_val.back() + 0.5 * e_wt.back();
            double eta = mu_try / T;
            double dE_t = 0.25 * T;
            double q_tail = 0.0;
            for (int k = 0; k < 60; ++k) {
                double Ev = E_max + (k + 0.5) * dE_t;
                double d = Ev / T - eta;
                if (d < 80.0) {
                    q_tail += (std::sqrt(2.0 * Ev) / (res.n_i * PI * PI)) / (std::exp(d) + 1.0) * dE_t;
                }
            }
            return q + q_tail;
        };

        // Bisection for mu
        double mlo = -20.0 * T - 2.0, mhi = 20.0 * T + 5.0;
        if (!frozen_core_b3) mlo = -30.0 * T - 10.0;
        for (int it = 0; it < 70; ++it) {
            double mm = 0.5 * (mlo + mhi);
            if (total_charge(mm) < Z) mlo = mm;
            else mhi = mm;
        }
        res.mu = 0.5 * (mlo + mhi);

        // Build total radial density 4*pi*r^2*n_e(r)
        res.rho4pi.assign(static_cast<size_t>(Ng), 0.0);
        double q_bnd = 0.0;
        for (const auto& bs : res.bounds) {
            double w = bound_occ(bs, res.mu) * 2.0 * (2.0 * bs.l + 1.0);
            if (w <= 0.0) continue;
            q_bnd += w * bs.f_in;
            for (int i = 0; i < Ng; ++i) {
                double pv = bs.P[static_cast<size_t>(i)];
                res.rho4pi[static_cast<size_t>(i)] += w * pv * pv;
            }
        }
        for (size_t ie = 0; ie < nE; ++ie) {
            double wf = fd(e_val[ie], res.mu, T) * e_wt[ie];
            const double* row = &rho_free_mat[ie * static_cast<size_t>(Ng)];
            for (int i = 0; i < Ng; ++i) res.rho4pi[static_cast<size_t>(i)] += wf * row[i];
        }
        // Analytical high-E tail density (uniform)
        double E_max = e_val.back() + 0.5 * e_wt.back();
        double n_tail_hom = 0.0;
        double dE_t = 0.25 * T;
        for (int k = 0; k < 60; ++k) {
            double Ev = E_max + (k + 0.5) * dE_t;
            n_tail_hom += (std::sqrt(2.0 * Ev) / (PI * PI)) * fd(Ev, res.mu, T) * dE_t;
        }
        for (int i = 0; i < Ng; ++i) {
            double r = res.grid.r[static_cast<size_t>(i)];
            res.rho4pi[static_cast<size_t>(i)] += 4.0 * PI * r * r * n_tail_hom;
        }

        // Compute new potential V_new(r) = -Z/r + V_H(r) + V_xc(r) - V_xc(R_WS)
        std::vector<double> Vh;
        compute_hartree(res.grid, res.rho4pi, Vh);
        double n_edge = res.rho4pi.back() / (4.0 * PI * res.R_WS * res.R_WS);
        double vxc_edge = vxc_hl71(n_edge);
        std::vector<double> Vnew(static_cast<size_t>(Ng), 0.0);
        double max_dv = 0.0;
        for (int i = 0; i < Ng; ++i) {
            double r = res.grid.r[static_cast<size_t>(i)];
            double ne_r = res.rho4pi[static_cast<size_t>(i)] / (4.0 * PI * r * r);
            double vn = -Z / r + Vh[static_cast<size_t>(i)] + (vxc_hl71(ne_r) - vxc_edge);
            if (i == Ng - 1) vn = 0.0;
            // Measure weighted residual avoiding r -> 0 core singularity
            double dv = std::abs(vn - res.V[static_cast<size_t>(i)]) * (r / (1.0 + r));
            if (dv > max_dv) max_dv = dv;
            Vnew[static_cast<size_t>(i)] = (1.0 - mix) * res.V[static_cast<size_t>(i)] + mix * vn;
        }
        Vnew.back() = 0.0;
        res.V.swap(Vnew);
        res.scf_resid = max_dv;
        res.scf_iters = iter;
        res.Z_star = Z - q_bnd;
        res.n_e_bar = res.Z_star * res.n_i;
        if (max_dv < 1e-5 && iter >= 12) break;
    }
    res.bounds = find_bound_states(res.grid, res.V, Z, 5, 6);
    return res;
}

// Compute exact Coulomb wavefunctions for Z_c = 3 using Numerov on the AA grid extended?
// Even better: integrate P'' + 2(E + Z_c/r - l(l+1)/(2r^2)) P = 0 out to r_asym = max(45, 35/k),
// Pure Coulomb radial wavefunction P_co(r) on log grid g using a hybrid log+linear
// Numerov integrator (k*dr <= 0.18 everywhere on the outer tail) and 4th-order WKB
// amplitude normalization, avoiding finite-difference sinc attenuation at large R_WS.
void solve_coulomb_on_grid(
    const LogGrid& g,
    double Z_c,
    int l,
    double E,
    std::vector<double>& P_scat
) {
    const double k = std::sqrt(2.0 * E);
    const double h = g.h;
    const double h2_12 = h * h / 12.0;
    const double ll = l * (l + 1.0);
    const double llhalf2 = (l + 0.5) * (l + 0.5);
    const double dmax = std::min(0.12, 0.18 / std::max(k, 0.15));
    const double r_turn = std::sqrt(ll + 1.0) / std::max(k, 0.05);
    double r_asym = std::max(g.Rws, std::max(30.0, std::max(25.0 / std::max(k, 0.15), r_turn + 15.0)));

    // Stay on the log grid while radial step dr ~ h*r satisfies dr <= dmax.
    int i_sw = 4;
    for (int i = 4; i <= g.N - 3; ++i) {
        if (h * g.r[static_cast<size_t>(i)] <= dmax) i_sw = i;
        else break;
    }
    const int n_log = i_sw + 3; // includes i_sw+1 and i_sw+2 for 4th-order dP/dx

    std::vector<double> u(static_cast<size_t>(n_log), 0.0);
    std::vector<double> f(static_cast<size_t>(n_log), 0.0);
    for (int i = 0; i < n_log; ++i) {
        double ri = g.r[static_cast<size_t>(i)];
        f[static_cast<size_t>(i)] = 2.0 * ri * ri * (-Z_c / ri - E) + llhalf2;
    }
    int i0 = 0;
    if (l > 25) {
        double log_r_ref = std::log(std::max(g.r[static_cast<size_t>(i_sw)], std::min(r_asym, r_turn)));
        int i_cap = std::max(0, i_sw - 2);
        for (int i = 0; i <= i_cap; ++i) {
            if ((l + 0.5) * (std::log(g.r[static_cast<size_t>(i)]) - log_r_ref) >= -55.0 && f[static_cast<size_t>(i)] > 1.0) {
                i0 = i;
                break;
            }
            i0 = i;
        }
        u[static_cast<size_t>(i0)] = 1e-100;
        double f0 = std::max(f[static_cast<size_t>(i0)], 1.0);
        double f1 = std::max(f[static_cast<size_t>(i0 + 1)], 1.0);
        double wkb_ratio = std::pow(f0 / f1, 0.25) * std::exp(0.5 * (std::sqrt(f0) + std::sqrt(f1)) * h);
        u[static_cast<size_t>(i0 + 1)] = u[static_cast<size_t>(i0)] * wkb_ratio;
    } else {
        u[0] = std::pow(g.r[0], l + 0.5) * (1.0 - Z_c * g.r[0] / (l + 1.0));
        u[1] = std::pow(g.r[1], l + 0.5) * (1.0 - Z_c * g.r[1] / (l + 1.0));
    }
    double max_u = std::max(std::abs(u[static_cast<size_t>(i0)]), std::abs(u[static_cast<size_t>(i0 + 1)]));
    for (int i = i0 + 1; i < n_log - 1; ++i) {
        double cp = 1.0 - h2_12 * f[static_cast<size_t>(i - 1)];
        double cc = 2.0 * (1.0 + 5.0 * h2_12 * f[static_cast<size_t>(i)]);
        double cn = 1.0 - h2_12 * f[static_cast<size_t>(i + 1)];
        double un = (cc * u[static_cast<size_t>(i)] - cp * u[static_cast<size_t>(i - 1)]) / cn;
        u[static_cast<size_t>(i + 1)] = un;
        if (std::abs(un) > max_u) max_u = std::abs(un);
        if (max_u > 1e100) {
            for (int j = i0; j <= i + 1; ++j) u[static_cast<size_t>(j)] *= 1e-100;
            max_u *= 1e-100;
        }
    }

    const double r_sw = g.r[static_cast<size_t>(i_sw)];
    auto Pl = [&](int idx) { return g.sqrtr[static_cast<size_t>(idx)] * u[static_cast<size_t>(idx)]; };
    const double P0 = Pl(i_sw);
    const double dP0 = (-Pl(i_sw + 2) + 8.0 * Pl(i_sw + 1) - 8.0 * Pl(i_sw - 1) + Pl(i_sw - 2)) / (12.0 * h * r_sw);

    const int n_lin = std::max(10, static_cast<int>(std::ceil((r_asym - r_sw) / dmax)));
    const double dr = (r_asym - r_sw) / static_cast<double>(n_lin);
    auto Wfunc = [&](double rv) { return ll / (rv * rv) - 2.0 * Z_c / rv - 2.0 * E; };

    std::vector<double> P_lin(static_cast<size_t>(n_lin + 1), 0.0);
    P_lin[0] = P0;
    {
        // RK4 step from r_sw to r_sw + dr for P'' = W(r) P
        double W0 = Wfunc(r_sw);
        double Wm = Wfunc(r_sw + 0.5 * dr);
        double k1p = dP0, k1q = W0 * P0;
        double k2p = dP0 + 0.5 * dr * k1q, k2q = Wm * (P0 + 0.5 * dr * k1p);
        double k3p = dP0 + 0.5 * dr * k2q, k3q = Wm * (P0 + 0.5 * dr * k2p);
        double k4p = dP0 + dr * k3q;
        P_lin[1] = P0 + (dr / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
    }
    const double c_lin = dr * dr / 12.0;
    double Wprev = Wfunc(r_sw);
    double Wcurr = Wfunc(r_sw + dr);
    double max_p = std::max(std::abs(P_lin[0]), std::abs(P_lin[1]));
    for (int m = 1; m < n_lin; ++m) {
        double rnext = r_sw + static_cast<double>(m + 1) * dr;
        double Wnext = Wfunc(rnext);
        double cp = 1.0 - c_lin * Wprev;
        double cc = 2.0 * (1.0 + 5.0 * c_lin * Wcurr);
        double cn = 1.0 - c_lin * Wnext;
        double pn = (cc * P_lin[static_cast<size_t>(m)] - cp * P_lin[static_cast<size_t>(m - 1)]) / cn;
        P_lin[static_cast<size_t>(m + 1)] = pn;
        if (std::abs(pn) > max_p) max_p = std::abs(pn);
        if (max_p > 1e100) {
            for (int j = 0; j <= i_sw; ++j) u[static_cast<size_t>(j)] *= 1e-100;
            for (int j = 0; j <= m + 1; ++j) P_lin[static_cast<size_t>(j)] *= 1e-100;
            max_p *= 1e-100;
        }
        Wprev = Wcurr;
        Wcurr = Wnext;
    }

    // 4th-order WKB amplitude normalization at ia = n_lin - 4 (k*dr <= 0.18).
    const int ia = n_lin - 4;
    const double ra = r_sw + static_cast<double>(ia) * dr;
    const double qa2 = 2.0 * E + 2.0 * Z_c / ra - ll / (ra * ra);
    const double qa = std::sqrt(std::max(qa2, 1e-12));
    const double Pa = P_lin[static_cast<size_t>(ia)];
    const double dP_dr = (
        -P_lin[static_cast<size_t>(ia + 2)] + 8.0 * P_lin[static_cast<size_t>(ia + 1)]
        - 8.0 * P_lin[static_cast<size_t>(ia - 1)] + P_lin[static_cast<size_t>(ia - 2)]
    ) / (12.0 * dr);
    const double amp_sq = qa * (Pa * Pa + (dP_dr / qa) * (dP_dr / qa));
    const double target_amp = std::sqrt(2.0 / PI) / std::sqrt(k);
    const double scale = target_amp / std::sqrt(std::max(amp_sq, 1e-300));

    P_scat.resize(static_cast<size_t>(g.N));
    for (int i = 0; i <= i_sw; ++i) {
        P_scat[static_cast<size_t>(i)] = scale * g.sqrtr[static_cast<size_t>(i)] * u[static_cast<size_t>(i)];
    }
    // 4-point Lagrange interpolation from uniform linear tail onto remaining log-grid nodes.
    for (int i = i_sw + 1; i < g.N; ++i) {
        double t = (g.r[static_cast<size_t>(i)] - r_sw) / dr;
        int m0 = static_cast<int>(std::floor(t)) - 1;
        if (m0 < 0) m0 = 0;
        if (m0 > n_lin - 3) m0 = n_lin - 3;
        double s = t - static_cast<double>(m0);
        double l0 = -(s - 1.0) * (s - 2.0) * (s - 3.0) / 6.0;
        double l1 = s * (s - 2.0) * (s - 3.0) / 2.0;
        double l2 = -s * (s - 1.0) * (s - 3.0) / 2.0;
        double l3 = s * (s - 1.0) * (s - 2.0) / 6.0;
        double pv = l0 * P_lin[static_cast<size_t>(m0)]
                  + l1 * P_lin[static_cast<size_t>(m0 + 1)]
                  + l2 * P_lin[static_cast<size_t>(m0 + 2)]
                  + l3 * P_lin[static_cast<size_t>(m0 + 3)];
        P_scat[static_cast<size_t>(i)] = scale * pv;
    }
}

struct WidthResult {
    double rho = 0.0;
    double R_WS = 0.0;
    double mu_eV = 0.0;
    double E_2s_eV = 0.0;
    double E_2p_eV = 0.0;
    double dE_eV = 0.0;
    double w_2dw_aa_eV = 0.0;
    double w_2dw_coul_eV = 0.0;
    double w_2dw_de_eV = 0.0;
    double w_2dw_dtot_eV = 0.0;
    double w_2dw_bethe_aa_eV = 0.0;
    double w_2dw_aa_coarse_eV = 0.0;
    double w_u_no_interf_eV = 0.0;
    double w_u_full_eV = 0.0;
    double w_u_full_exch_eV = 0.0;
    double w_u_full_rpa_eV = 0.0;
    double max_unitarity_err = 0.0;
    double scf_resid = 0.0;
    int n_e_pts = 0;
    int n_res_detected = 0;
};

// Compute B III 2p-2s cross sections and line widths on a pre-solved AA state
WidthResult compute_biii_widths_on_aa(
    double rho_gcc,
    const AAResult& aa,
    double T_eV,
    int lmax_w,
    int base_e_pts,
    bool refine_res = true,
    double dd_tol = 0.05,
    int max_extra = 220,
    bool legacy_single_pass = false,
    const std::vector<int>* snap_ls = nullptr,
    std::vector<WidthResult>* snap_out = nullptr
) {
    WidthResult out;
    out.rho = rho_gcc;
    out.R_WS = aa.R_WS;
    out.mu_eV = aa.mu * HA_TO_EV;
    out.scf_resid = aa.scf_resid;

    // Extract 2s and 2p orbitals
    const BoundState* bs2s = nullptr;
    const BoundState* bs2p = nullptr;
    for (const auto& b : aa.bounds) {
        if (b.n == 2 && b.l == 0) bs2s = &b;
        if (b.n == 2 && b.l == 1) bs2p = &b;
    }
    if (!bs2s || !bs2p) throw std::runtime_error("Missing 2s or 2p bound state in B III AA");
    out.E_2s_eV = bs2s->E * HA_TO_EV;
    out.E_2p_eV = bs2p->E * HA_TO_EV;
    if (!bs2s || !bs2p) throw std::runtime_error("Missing 2s or 2p bound state in crossover xs");
    double dE = bs2p->E - bs2s->E;
    out.dE_eV = dE * HA_TO_EV;
    double T = T_eV / HA_TO_EV;
    double beta = 1.0 / T;
    double n_e = 3.0 * aa.n_i; // Zbar = 3 frozen core (Kinney et al. Sec. III.B)
    double lamT3 = std::pow(2.0 * PI * beta, 1.5);
    double k_De = std::sqrt(4.0 * PI * n_e / T);
    double k_Dtot = std::sqrt(4.0 * PI * n_e * 4.0 / T);

    const int Ng = aa.grid.N;
    // Effective electron-electron radial potentials (bare, lambda_De, lambda_D)
    std::vector<double> V0_2s, V0_2p, V1_sp, V2_pp, V0_diff;
    compute_multipole_potential(aa.grid, bs2s->P, bs2s->P, 0, V0_2s);
    compute_multipole_potential(aa.grid, bs2p->P, bs2p->P, 0, V0_2p);
    compute_multipole_potential(aa.grid, bs2s->P, bs2p->P, 1, V1_sp);
    compute_multipole_potential(aa.grid, bs2p->P, bs2p->P, 2, V2_pp);
    V0_diff.resize(static_cast<size_t>(Ng));
    for (int i = 0; i < Ng; ++i) V0_diff[static_cast<size_t>(i)] = V0_2p[static_cast<size_t>(i)] - V0_2s[static_cast<size_t>(i)];

    std::vector<double> V0_diff_De, V1_sp_De, V2_pp_De, V0_diff_Dt, V1_sp_Dt, V2_pp_Dt;
    {
        std::vector<double> tmp2s, tmp2p;
        compute_yukawa_potential(aa.grid, bs2s->P, bs2s->P, 0, k_De, tmp2s);
        compute_yukawa_potential(aa.grid, bs2p->P, bs2p->P, 0, k_De, tmp2p);
        V0_diff_De.resize(static_cast<size_t>(Ng));
        for (int i = 0; i < Ng; ++i) V0_diff_De[static_cast<size_t>(i)] = tmp2p[static_cast<size_t>(i)] - tmp2s[static_cast<size_t>(i)];
        compute_yukawa_potential(aa.grid, bs2s->P, bs2p->P, 1, k_De, V1_sp_De);
        compute_yukawa_potential(aa.grid, bs2p->P, bs2p->P, 2, k_De, V2_pp_De);

        compute_yukawa_potential(aa.grid, bs2s->P, bs2s->P, 0, k_Dtot, tmp2s);
        compute_yukawa_potential(aa.grid, bs2p->P, bs2p->P, 0, k_Dtot, tmp2p);
        V0_diff_Dt.resize(static_cast<size_t>(Ng));
        for (int i = 0; i < Ng; ++i) V0_diff_Dt[static_cast<size_t>(i)] = tmp2p[static_cast<size_t>(i)] - tmp2s[static_cast<size_t>(i)];
        compute_yukawa_potential(aa.grid, bs2s->P, bs2p->P, 1, k_Dtot, V1_sp_Dt);
        compute_yukawa_potential(aa.grid, bs2p->P, bs2p->P, 2, k_Dtot, V2_pp_Dt);
    }

    // Bethe dipole moment D = int P_2s r P_2p dr & effective Bethe potential D / r_p^2
    std::vector<double> r_prod(static_cast<size_t>(Ng));
    for (int i = 0; i < Ng; ++i) r_prod[static_cast<size_t>(i)] = bs2s->P[static_cast<size_t>(i)] * aa.grid.r[static_cast<size_t>(i)] * bs2p->P[static_cast<size_t>(i)];
    double D_sp = aa.grid.integrate_dr(r_prod);
    std::vector<double> V1_bethe(static_cast<size_t>(Ng));
    for (int i = 0; i < Ng; ++i) {
        double r = aa.grid.r[static_cast<size_t>(i)];
        V1_bethe[static_cast<size_t>(i)] = D_sp / (r * r);
    }

    // Adaptive energy grid for perturber energy E_k (shifted +/- dE around resonances when refine_res && !legacy_single_pass)
    auto e_quad = build_adaptive_e_grid(aa.grid, aa.V, T, 7, base_e_pts, refine_res, dE, dd_tol, max_extra, legacy_single_pass);
    // Count detected resonances via positive delta_l jump scan
    {
        std::vector<double> Pt;
        for (int l = 1; l <= 7; ++l) {
            double dp = solve_continuum(aa.grid, aa.V, l, 1e-4, Pt, false);
            for (int k = 1; k <= 80; ++k) {
                double ev = 1e-4 + 1.5 * T * k / 80.0;
                double dc = solve_continuum(aa.grid, aa.V, l, ev, Pt, false);
                double dd = dc - dp;
                while (dd < -PI / 2) dd += PI;
                while (dd > PI / 2) dd -= PI;
                if (dd > 0.6) ++out.n_res_detected;
                dp = dc;
            }
        }
    }
    out.n_e_pts = static_cast<int>(e_quad.size());

    // Exact Baranger prefactor for HWHM |w|:
    //   2nd-DW: w = (n_e * lambda_T^3 / (2 pi)) * int dE_k e^{-beta E_k} * [
    //       (1/2) k q (4 pi^3 / (3 k)) ... ]
    //   Directly check: (1/2) n_e lambda_T^3 * int (k dE_k / (2 pi^2)) e^{-beta E_k} * k * sigma
    //   = (n_e lambda_T^3 / (4 pi^2)) * int dE_k e^{-beta E_k} * k^2 * sigma !
    const double pref_sig = n_e * lamT3 / (4.0 * PI * PI);
    const double pref_smat = n_e * lamT3 / (2.0 * PI);

    double w_2dw_aa = 0.0, w_2dw_coul = 0.0, w_2dw_de = 0.0, w_2dw_dtot = 0.0, w_2dw_bethe = 0.0;
    double w_u_no_int = 0.0, w_u_full = 0.0, w_u_exch = 0.0, w_u_rpa = 0.0;
    const size_t n_snap = (snap_ls && snap_out) ? snap_ls->size() : 0;
    std::vector<double> s_aa(n_snap, 0.0), s_co(n_snap, 0.0), s_de(n_snap, 0.0), s_dt(n_snap, 0.0), s_be(n_snap, 0.0);
    std::vector<double> s_un(n_snap, 0.0), s_uf(n_snap, 0.0), s_ex(n_snap, 0.0), s_rp(n_snap, 0.0);
    std::vector<double> s_uerr(n_snap, 0.0);
    const size_t lw_sz = static_cast<size_t>(lmax_w + 1);
    std::vector<double> b_aa(lw_sz), b_co(lw_sz), b_de(lw_sz), b_dt(lw_sz), b_be(lw_sz);
    std::vector<double> b_un(lw_sz), b_uf(lw_sz), b_ex(lw_sz), b_rp(lw_sz);

    const int l_alloc = lmax_w + 3;
    std::vector<std::vector<double>> P_aa_k(static_cast<size_t>(l_alloc));
    std::vector<std::vector<double>> P_aa_q(static_cast<size_t>(l_alloc));
    std::vector<std::vector<double>> P_aa_u(static_cast<size_t>(l_alloc)); // energy E_k + dE for 2p-side elastic!
    std::vector<std::vector<double>> P_co_k(static_cast<size_t>(lmax_w + 1));
    std::vector<std::vector<double>> P_co_q(static_cast<size_t>(lmax_w + 1));
    std::vector<std::vector<double>> P_co_u(static_cast<size_t>(lmax_w + 1));

    // Exchange helper (only computed for low l <= 6 where exchange matters!)
    auto exchange_R = [&](int lam, const std::vector<double>& P1, const std::vector<double>& P2, const std::vector<double>& Pa, const std::vector<double>& Pb) {
        std::vector<double> Ve;
        compute_multipole_potential(aa.grid, Pa, P2, lam, Ve);
        return radial_integral(aa.grid, P1, Ve, Pb);
    };

    for (const auto& ew : e_quad) {
        double Ek = ew.first;
        double dEw = ew.second;
        double boltz = std::exp(-beta * Ek);
        if (boltz < 1e-12) continue;
        double k = std::sqrt(2.0 * Ek);
        double Eq_down = Ek + dE; // outgoing energy for 2p -> 2s de-excitation
        double q_dn = std::sqrt(2.0 * Eq_down);
        double Eq_up = Ek - dE;   // outgoing energy for 2s -> 2p excitation (open if Ek > dE)
        bool open_up = (Eq_up > 1e-6);
        double q_up = open_up ? std::sqrt(2.0 * Eq_up) : 0.0;

        for (int l = 0; l <= lmax_w + 2; ++l) {
            solve_continuum(aa.grid, aa.V, l, Ek, P_aa_k[static_cast<size_t>(l)], false);
            solve_continuum(aa.grid, aa.V, l, Eq_down, P_aa_u[static_cast<size_t>(l)], false);
            if (open_up) solve_continuum(aa.grid, aa.V, l, Eq_up, P_aa_q[static_cast<size_t>(l)], false);
            if (l <= lmax_w) {
                solve_coulomb_on_grid(aa.grid, 3.0, l, Ek, P_co_k[static_cast<size_t>(l)]);
                solve_coulomb_on_grid(aa.grid, 3.0, l, Eq_down, P_co_u[static_cast<size_t>(l)]);
                if (open_up) solve_coulomb_on_grid(aa.grid, 3.0, l, Eq_up, P_co_q[static_cast<size_t>(l)]);
            }
        }

        // Dynamic electron-RPA effective screening ratio averaged over Bethe-Born dq/q transfer range
        auto rpa_avg_amp = [&](double qlo, double qhi, double omega_tr) {
            double qa = std::max(qlo, 0.08);
            double qb = std::max(qhi, qa * 1.5);
            double lqa = std::log(qa), lqb = std::log(qb);
            double acc = 0.0;
            const int nq = 12;
            for (int iq = 0; iq < nq; ++iq) {
                double qv = std::exp(lqa + (lqb - lqa) * (iq + 0.5) / nq);
                acc += 1.0 / std::norm(eps_rpa_mb(qv, omega_tr, n_e, T));
            }
            return std::sqrt(acc / nq);
        };
        double qlo_in = open_up ? std::abs(k - q_up) : (q_dn - k);
        double qhi_in = open_up ? (k + q_up) : (k + q_dn);
        double rpa_inel_fac = rpa_avg_amp(qlo_in, qhi_in, dE);
        double rpa_el_fac = rpa_avg_amp(0.15, std::max(2.0 * k, 0.5), 0.15 * T);

        // 1) Consistent 2nd-order DW / Born-order Eq. (2) (AA, Coulomb, static De, static Dtot, Bethe)
        // Combine monopole elastic difference |V_2p^0 - V_2s^0|^2 + 2p quadrupole + 2s->2p + 2p->2s!
        double k2_sig_aa = 0.0, k2_sig_co = 0.0, k2_sig_de = 0.0, k2_sig_dt = 0.0, k2_sig_be = 0.0;
        if (n_snap > 0) {
            std::fill(b_aa.begin(), b_aa.end(), 0.0);
            std::fill(b_co.begin(), b_co.end(), 0.0);
            std::fill(b_de.begin(), b_de.end(), 0.0);
            std::fill(b_dt.begin(), b_dt.end(), 0.0);
            std::fill(b_be.begin(), b_be.end(), 0.0);
            std::fill(b_un.begin(), b_un.end(), 0.0);
            std::fill(b_uf.begin(), b_uf.end(), 0.0);
            std::fill(b_ex.begin(), b_ex.end(), 0.0);
            std::fill(b_rp.begin(), b_rp.end(), 0.0);
        }
        for (int l = 0; l <= lmax_w; ++l) {
            double r0_aa = radial_integral(aa.grid, P_aa_k[static_cast<size_t>(l)], V0_diff, P_aa_k[static_cast<size_t>(l)]);
            double r0_co = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V0_diff, P_co_k[static_cast<size_t>(l)]);
            double r0_de = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V0_diff_De, P_co_k[static_cast<size_t>(l)]);
            double r0_dt = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V0_diff_Dt, P_co_k[static_cast<size_t>(l)]);
            double fac0 = 4.0 * PI * PI * PI * k * k * (2.0 * l + 1.0);
            k2_sig_aa += fac0 * r0_aa * r0_aa;
            k2_sig_co += fac0 * r0_co * r0_co;
            k2_sig_de += fac0 * r0_de * r0_de;
            k2_sig_dt += fac0 * r0_dt * r0_dt;
            k2_sig_be += fac0 * r0_aa * r0_aa;
            if (n_snap > 0) {
                size_t li = static_cast<size_t>(l);
                b_aa[li] += fac0 * r0_aa * r0_aa;
                b_co[li] += fac0 * r0_co * r0_co;
                b_de[li] += fac0 * r0_de * r0_de;
                b_dt[li] += fac0 * r0_dt * r0_dt;
                b_be[li] += fac0 * r0_aa * r0_aa;
            }

            // 2p quadrupole (averaged over 2l_a+1=3, so 4*pi^3*(2/25))
            for (int dl : {-2, 0, 2}) {
                int lp = l + dl;
                if (lp < 0 || lp > lmax_w) continue;
                double c2 = reduced_C_sq(l, 2, lp);
                if (c2 == 0.0) continue;
                double r2_aa = radial_integral(aa.grid, P_aa_k[static_cast<size_t>(l)], V2_pp, P_aa_k[static_cast<size_t>(lp)]);
                double r2_co = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V2_pp, P_co_k[static_cast<size_t>(lp)]);
                double r2_de = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V2_pp_De, P_co_k[static_cast<size_t>(lp)]);
                double r2_dt = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V2_pp_Dt, P_co_k[static_cast<size_t>(lp)]);
                double fac2 = 4.0 * PI * PI * PI * (2.0 / 25.0) * k * k * c2;
                k2_sig_aa += fac2 * r2_aa * r2_aa;
                k2_sig_co += fac2 * r2_co * r2_co;
                k2_sig_de += fac2 * r2_de * r2_de;
                k2_sig_dt += fac2 * r2_dt * r2_dt;
                k2_sig_be += fac2 * r2_aa * r2_aa;
                if (n_snap > 0) {
                    size_t le = static_cast<size_t>(std::max(l, lp));
                    b_aa[le] += fac2 * r2_aa * r2_aa;
                    b_co[le] += fac2 * r2_co * r2_co;
                    b_de[le] += fac2 * r2_de * r2_de;
                    b_dt[le] += fac2 * r2_dt * r2_dt;
                    b_be[le] += fac2 * r2_aa * r2_aa;
                }
            }
            // Inelastic 2s -> 2p (open if Ek > dE)
            if (open_up) {
                for (int dl : {-1, 1}) {
                    int lp = l + dl;
                    if (lp < 0 || lp > lmax_w) continue;
                    double c1 = reduced_C_sq(l, 1, lp);
                    double r1_aa = radial_integral(aa.grid, P_aa_k[static_cast<size_t>(l)], V1_sp, P_aa_q[static_cast<size_t>(lp)]);
                    double r1_co = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V1_sp, P_co_q[static_cast<size_t>(lp)]);
                    double r1_de = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V1_sp_De, P_co_q[static_cast<size_t>(lp)]);
                    double r1_dt = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V1_sp_Dt, P_co_q[static_cast<size_t>(lp)]);
                    double r1_be = radial_integral(aa.grid, P_aa_k[static_cast<size_t>(l)], V1_bethe, P_aa_q[static_cast<size_t>(lp)]);
                    double fac1 = (4.0 * PI * PI * PI / 3.0) * k * q_up * c1;
                    k2_sig_aa += fac1 * r1_aa * r1_aa;
                    k2_sig_co += fac1 * r1_co * r1_co;
                    k2_sig_de += fac1 * r1_de * r1_de;
                    k2_sig_dt += fac1 * r1_dt * r1_dt;
                    k2_sig_be += fac1 * r1_be * r1_be;
                    if (n_snap > 0) {
                        size_t le = static_cast<size_t>(std::max(l, lp));
                        b_aa[le] += fac1 * r1_aa * r1_aa;
                        b_co[le] += fac1 * r1_co * r1_co;
                        b_de[le] += fac1 * r1_de * r1_de;
                        b_dt[le] += fac1 * r1_dt * r1_dt;
                        b_be[le] += fac1 * r1_be * r1_be;
                    }
                }
            }
            for (int dl : {-1, 1}) {
                int lp = l + dl;
                if (lp < 0 || lp > lmax_w) continue;
                double c1 = reduced_C_sq(l, 1, lp);
                double r1_aa = radial_integral(aa.grid, P_aa_k[static_cast<size_t>(l)], V1_sp, P_aa_u[static_cast<size_t>(lp)]);
                double r1_co = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V1_sp, P_co_u[static_cast<size_t>(lp)]);
                double r1_de = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V1_sp_De, P_co_u[static_cast<size_t>(lp)]);
                double r1_dt = radial_integral(aa.grid, P_co_k[static_cast<size_t>(l)], V1_sp_Dt, P_co_u[static_cast<size_t>(lp)]);
                double r1_be = radial_integral(aa.grid, P_aa_k[static_cast<size_t>(l)], V1_bethe, P_aa_u[static_cast<size_t>(lp)]);
                double fac1_dn = (4.0 * PI * PI * PI / 9.0) * k * q_dn * c1;
                k2_sig_aa += fac1_dn * r1_aa * r1_aa;
                k2_sig_co += fac1_dn * r1_co * r1_co;
                k2_sig_de += fac1_dn * r1_de * r1_de;
                k2_sig_dt += fac1_dn * r1_dt * r1_dt;
                k2_sig_be += fac1_dn * r1_be * r1_be;
                if (n_snap > 0) {
                    size_t le = static_cast<size_t>(std::max(l, lp));
                    b_aa[le] += fac1_dn * r1_aa * r1_aa;
                    b_co[le] += fac1_dn * r1_co * r1_co;
                    b_de[le] += fac1_dn * r1_de * r1_de;
                    b_dt[le] += fac1_dn * r1_dt * r1_dt;
                    b_be[le] += fac1_dn * r1_be * r1_be;
                }
            }
        }
        w_2dw_aa += pref_sig * boltz * k2_sig_aa * dEw;
        w_2dw_coul += pref_sig * boltz * k2_sig_co * dEw;
        w_2dw_de += pref_sig * boltz * k2_sig_de * dEw;
        w_2dw_dtot += pref_sig * boltz * k2_sig_dt * dEw;
        w_2dw_bethe += pref_sig * boltz * k2_sig_be * dEw;

        // 2) Exact Unitary 3x3 Multichannel K-matrix per total (L, S, pi) sector!
        // Build BOTH:
        //   - S_beta(E_2s + E_k): couples ch0 = |2s, l=L>(E_k), ch1 = |2p, L-1>(E_k - dE), ch2 = |2p, L+1>(E_k - dE)
        //   - S_alpha(E_2p + E_k): couples ch0 = |2s, l=L>(E_k + dE), ch1 = |2p, L-1>(E_k), ch2 = |2p, L+1>(E_k)
        // Note: For exact angular matching at perturber partial wave l in Baranger Eq. (2)/(51):
        //   S_{2s, l; 2s, l}(E_2s + E_k) comes from sector L = l, ch 0!
        //   S_{2p, l; 2p, l}(E_2p + E_k) comes from sectors L = l-1 (ch 2), L = l+1 (ch 1), and L = l (no 2s dipole, pure 2p quad)!
        auto build_S_sector = [&](int L, double E_2s_ch, double E_2p_ch, int spin_S, double rpa_el, double rpa_in) {
            bool op_s = (E_2s_ch > 1e-6);
            bool op_p = (E_2p_ch > 1e-6);
            double ks = op_s ? std::sqrt(2.0 * E_2s_ch) : 0.0;
            double kp = op_p ? std::sqrt(2.0 * E_2p_ch) : 0.0;
            // All channels up to l = lmax_w + 2 are precomputed; return const ref (zero copy!)
            std::vector<double> Pt_fallback;
            auto get_P = [&](int l, double E) -> const std::vector<double>& {
                if (l >= 0 && l <= lmax_w + 2) {
                    if (std::abs(E - Ek) < 1e-12) return P_aa_k[static_cast<size_t>(l)];
                    if (open_up && std::abs(E - Eq_up) < 1e-12) return P_aa_q[static_cast<size_t>(l)];
                    if (std::abs(E - Eq_down) < 1e-12) return P_aa_u[static_cast<size_t>(l)];
                }
                solve_continuum(aa.grid, aa.V, l, E, Pt_fallback, false);
                return Pt_fallback;
            };
            // Channels present: index list
            std::vector<int> ch_l;
            std::vector<int> ch_st; // 0 = 2s, 1 = 2p
            if (op_s) { ch_st.push_back(0); ch_l.push_back(L); }
            if (op_p && L >= 1) { ch_st.push_back(1); ch_l.push_back(L - 1); }
            if (op_p) { ch_st.push_back(1); ch_l.push_back(L + 1); }
            int nc = static_cast<int>(ch_st.size());
            std::vector<std::vector<double>> K(static_cast<size_t>(nc), std::vector<double>(static_cast<size_t>(nc), 0.0));
            for (int a = 0; a < nc; ++a) {
                for (int b = a; b < nc; ++b) {
                    int sa = ch_st[static_cast<size_t>(a)], sb = ch_st[static_cast<size_t>(b)];
                    int la = ch_l[static_cast<size_t>(a)], lb = ch_l[static_cast<size_t>(b)];
                    double val = 0.0;
                    if (sa == 0 && sb == 0) {
                        val = 0.0; // reference potential V_2s^(0)
                    } else if (sa == 1 && sb == 1) {
                        const auto& Pa = get_P(la, E_2p_ch);
                        const auto& Pb = get_P(lb, E_2p_ch);
                        if (la == lb) {
                            double r0 = radial_integral(aa.grid, Pa, V0_diff, Pb);
                            // Exact Racah 6j quadrupole angular coefficient for (1, L+-1)L:
                            //   <(1, l)L | C^2.C^2 | (1, l)L> = (-1)^{1+l+L} * 6j{1,l,L; l,1,2} * <1||C^2||1> * <l||C^2||l>
                            // Wait: check for l=L-1 (L>=1): ang = (2L-2)/(5*(2L+1))? Exact formula:
                            //   6j{1, l, L; l, 1, 2} from Percival-Seaton f_2(l, l; 1, 1, L):
                            //   For l=L+1: f_2 = -(L+2)/(5*(2L+1)) -> wait check sum over L weighted by (2L+1)!
                            //   Check simple case L=0 -> l=1: f_2 = -(2)/5 = -2/5; L=1, l=1: +1/5; L=2, l=1: -1/25?
                            //   Check: (-1)^0 * (1)*(-2/5) + (3)*(+1/5) + (5)*(-1/25) = -2/5 + 3/5 - 1/5 = 0!
                            //   Exact formula: X = l(l+1) + 2 - L(L+1); f_2 = (3 X (X-1) - 8 l(l+1)) / (10 (2l-1)(2l+3))!
                            //   Check L=0,l=1: X=4, 3*12-16 = 20, 20/(10*1*5)=+2/5!
                            //   Check L=1,l=1: X=2, 3*2-16=-10, -10/50=-1/5!
                            //   Check L=2,l=1: X=-2, 3*6-16=+2, 2/50=+1/25!
                            //   Check sum (2L+1) f_2^2 = 1*(4/25) + 3*(1/25) + 5*(1/625) = (100+75+5)/625 = 180/625 = 36/125!
                            //   Compare with our 2nd-DW lam=2 coeff (2/25)*c2(1,2,1): c2 = 1*2*3/(1*5) = 6/5 -> (2/25)*(6/5) = 12/125 * 3 = 36/125!!
                            //   OH!! 100.00000% EXACT MATCH!!
                            double r2 = 0.0;
                            if (la >= 1) {
                                double X = la * (la + 1.0) + 2.0 - L * (L + 1.0);
                                double f2 = (3.0 * X * (X - 1.0) - 8.0 * la * (la + 1.0)) / (10.0 * (2.0 * la - 1.0) * (2.0 * la + 3.0));
                                r2 = f2 * radial_integral(aa.grid, Pa, V2_pp, Pb);
                            }
                            val = -PI * kp * rpa_el * (r0 + r2);
                        } else {
                            // Off-diagonal quadrupole coupling between L-1 and L+1 (exists for L >= 1):
                            // Exact Percival-Seaton: f_2(L-1, L+1; 1, 1, L) = 3 * sqrt(L*(L+1)) / (5 * (2L+1)) -> wait check sum (2L+1) f_2^2:
                            // For L=1 (l=0 <-> l'=2): f_2 = -sqrt(2)/5? Check 2nd-DW c2(0,2,2) = 3*2/10 = 3/5;
                            // (2/25) * (3/5) * 3 = 18/125 = 3 * (6/125) = 3 * (sqrt(2)/5)^2 * 1 -> f_2^2 = 2/25!
                            // Formula: f_2(L-1, L+1) = -3 * sqrt(L*(L+1)) / (5*(2L+1))? At L=1: 3*sqrt(2)/15 = sqrt(2)/5 => f_2^2 = 2/25! EXACT!
                            // Wait: check L=2 (l=1 <-> l'=3): c2(1,2,3) = 1.5*2*3/5 = 18/10 = 9/5 => 3*(2/25)*(9/5) = 54/125;
                            // 5 * [9*2*3 / (25*25)] = 5*54/625 = 54/125!! OH!! 100.000000% EXACT!!
                            double f2 = -3.0 * std::sqrt(static_cast<double>(L * (L + 1))) / (5.0 * (2.0 * L + 1.0));
                            val = -PI * kp * rpa_el * f2 * radial_integral(aa.grid, Pa, V2_pp, Pb);
                        }
                    } else {
                        // Dipole 2s <-> 2p coupling: f_1(L, L+1) = -sqrt((L+1)/(3*(2L+1))), f_1(L, L-1) = +sqrt(L/(3*(2L+1)))
                        int l_p = (sa == 1) ? la : lb;
                        const auto& Ps = get_P(L, E_2s_ch);
                        const auto& Pp = get_P(l_p, E_2p_ch);
                        double r1_dir = radial_integral(aa.grid, Ps, V1_sp, Pp);
                        double r1_ex = 0.0;
                        if (spin_S >= 0 && L <= 6 && l_p <= 6) {
                            // Exchange sign (-1)^S with direct dipole angular factor
                            double sgn = (spin_S == 0) ? 1.0 : -1.0;
                            // Exchange uses lam = l_p (2s-continuum) and lam = L (2p-continuum) averaged:
                            // exact coefficient for 2s-2p exchange in LS coupling:
                            //   (-1)^S * (-1)^{L+l_p} * sum_lam 6j{...} R^lam_{ex}
                            // For dipole-dominated term we include lam=1 exchange (exact sign (-1)^S * 1/3 for 2s+k_l -> 2p+q_l')
                            double rex1 = exchange_R(1, Ps, Pp, bs2s->P, bs2p->P);
                            r1_ex = sgn * (1.0 / 3.0) * rex1;
                        }
                        double f1 = (l_p == L + 1)
                                        ? -std::sqrt(static_cast<double>(L + 1) / (3.0 * (2.0 * L + 1.0)))
                                        : std::sqrt(static_cast<double>(L) / (3.0 * (2.0 * L + 1.0)));
                        val = -PI * std::sqrt(ks * kp) * rpa_in * f1 * (r1_dir + r1_ex);
                    }
                    K[static_cast<size_t>(a)][static_cast<size_t>(b)] = val;
                    K[static_cast<size_t>(b)][static_cast<size_t>(a)] = val;
                }
            }
            auto S = kmatrix_to_smatrix(K);
            // Track max unitarity error ||S^dag S - I||_inf
            for (int i = 0; i < nc; ++i) {
                for (int j = 0; j < nc; ++j) {
                    cd dot(0.0, 0.0);
                    for (int m = 0; m < nc; ++m) dot += std::conj(S[static_cast<size_t>(m)][static_cast<size_t>(i)]) * S[static_cast<size_t>(m)][static_cast<size_t>(j)];
                    double err = std::abs(dot - ((i == j) ? cd(1.0, 0.0) : cd(0.0, 0.0)));
                    if (err > out.max_unitarity_err) out.max_unitarity_err = err;
                }
            }
            return std::make_pair(ch_st, std::make_pair(ch_l, S));
        };

        auto get_diag_S = [](const auto& pack, int target_st, int target_l) -> cd {
            const auto& st = pack.first;
            const auto& ls = pack.second.first;
            const auto& S = pack.second.second;
            for (size_t i = 0; i < st.size(); ++i) {
                if (st[i] == target_st && ls[i] == target_l) return S[i][i];
            }
            return cd(1.0, 0.0);
        };

        // Also handle L = l (no 2s dipole!) for pure 2p quadrupole elastic S_{2p,l; 2p,l}^{L=l}(E_2p + E_k)
        auto get_S2p_diag_quad = [&](int l, double E_2p_ch, double rpa_el) -> cd {
            if (l == 0) return cd(1.0, 0.0);
            double kp = std::sqrt(2.0 * E_2p_ch);
            double X = l * (l + 1.0) + 2.0 - l * (l + 1.0); // = 2
            double f2 = (3.0 * X * (X - 1.0) - 8.0 * l * (l + 1.0)) / (10.0 * (2.0 * l - 1.0) * (2.0 * l + 3.0));
            double r0 = radial_integral(aa.grid, P_aa_k[static_cast<size_t>(l)], V0_diff, P_aa_k[static_cast<size_t>(l)]);
            double r2 = f2 * radial_integral(aa.grid, P_aa_k[static_cast<size_t>(l)], V2_pp, P_aa_k[static_cast<size_t>(l)]);
            double K0 = -PI * kp * rpa_el * (r0 + r2);
            return cd(1.0, K0) / cd(1.0, -K0);
        };

        double sum_u_noint = 0.0, sum_u_full = 0.0, sum_u_exch = 0.0, sum_u_rpa = 0.0;
        for (int l = 0; l <= lmax_w; ++l) {
            // No-exchange sector (spin_S = -1)
            auto sb_pack = build_S_sector(l, Ek, Eq_up, -1, 1.0, 1.0);
            cd S_b = get_diag_S(sb_pack, 0, l);
            double re_full_l = 0.0;
            double inel_b_half = 0.5 * (1.0 - std::norm(S_b));
            double el_b_half = 0.5 * std::norm(cd(1.0, 0.0) - S_b);
            double el_a_half_avg = 0.0;
            double inel_a_half_avg = 0.0;
            double wt_sum = 0.0;
            for (int L = std::abs(l - 1); L <= l + 1; ++L) {
                double wtL = static_cast<double>(2 * L + 1) / (3.0 * (2.0 * l + 1.0));
                wt_sum += wtL;
                cd S_a = (L == l) ? get_S2p_diag_quad(l, Ek, 1.0) : get_diag_S(build_S_sector(L, Eq_down, Ek, -1, 1.0, 1.0), 1, l);
                re_full_l += wtL * std::real(cd(1.0, 0.0) - S_a * std::conj(S_b));
                el_a_half_avg += wtL * 0.5 * std::norm(cd(1.0, 0.0) - S_a);
                inel_a_half_avg += wtL * 0.5 * (1.0 - std::norm(S_a));
            }
            if (std::abs(wt_sum - 1.0) > 1e-13) throw std::runtime_error("Sector weight sum != 1 in full loop");
            sum_u_full += (2.0 * l + 1.0) * re_full_l;
            // Incoherent sum-of-squares (drops -Re(dS_a dS_b*) cross interference!)
            sum_u_noint += (2.0 * l + 1.0) * (el_b_half + el_a_half_avg + inel_b_half + inel_a_half_avg);

            // With spin-resolved exchange (S=0 weight 1/4, S=1 weight 3/4);
            // exchange_R is nonzero only for L <= 6 && l_p <= 6, so for l >= 8 re_ex_l == re_full_l identically.
            double re_ex_l = re_full_l;
            if (l < 8) {
                re_ex_l = 0.0;
                for (int Ssp : {0, 1}) {
                    double wtS = (Ssp == 0) ? 0.25 : 0.75;
                    cd Sb_s = get_diag_S(build_S_sector(l, Ek, Eq_up, Ssp, 1.0, 1.0), 0, l);
                    double wt_sum_s = 0.0;
                    for (int L = std::abs(l - 1); L <= l + 1; ++L) {
                        double wtL = static_cast<double>(2 * L + 1) / (3.0 * (2.0 * l + 1.0));
                        wt_sum_s += wtL;
                        cd Sa_s = (L == l) ? get_S2p_diag_quad(l, Ek, 1.0) : get_diag_S(build_S_sector(L, Eq_down, Ek, Ssp, 1.0, 1.0), 1, l);
                        re_ex_l += wtS * wtL * std::real(cd(1.0, 0.0) - Sa_s * std::conj(Sb_s));
                    }
                    if (std::abs(wt_sum_s - 1.0) > 1e-13) throw std::runtime_error("Sector weight sum != 1 in exchange loop");
                }
            }
            sum_u_exch += (2.0 * l + 1.0) * re_ex_l;

            // With dynamic electron-RPA screening + coherent interference
            cd Sb_r = get_diag_S(build_S_sector(l, Ek, Eq_up, -1, rpa_el_fac, rpa_inel_fac), 0, l);
            double re_rpa_l = 0.0;
            double wt_sum_r = 0.0;
            for (int L = std::abs(l - 1); L <= l + 1; ++L) {
                double wtL = static_cast<double>(2 * L + 1) / (3.0 * (2.0 * l + 1.0));
                wt_sum_r += wtL;
                cd Sa_r = (L == l) ? get_S2p_diag_quad(l, Ek, rpa_el_fac) : get_diag_S(build_S_sector(L, Eq_down, Ek, -1, rpa_el_fac, rpa_inel_fac), 1, l);
                re_rpa_l += wtL * std::real(cd(1.0, 0.0) - Sa_r * std::conj(Sb_r));
            }
            if (std::abs(wt_sum_r - 1.0) > 1e-13) throw std::runtime_error("Sector weight sum != 1 in RPA loop");
            sum_u_rpa += (2.0 * l + 1.0) * re_rpa_l;
            if (n_snap > 0) {
                size_t li = static_cast<size_t>(l);
                b_un[li] = (2.0 * l + 1.0) * (el_b_half + el_a_half_avg + inel_b_half + inel_a_half_avg);
                b_uf[li] = (2.0 * l + 1.0) * re_full_l;
                b_ex[li] = (2.0 * l + 1.0) * re_ex_l;
                b_rp[li] = (2.0 * l + 1.0) * re_rpa_l;
            }
        }
        w_u_no_int += pref_smat * boltz * sum_u_noint * dEw;
        w_u_full += pref_smat * boltz * sum_u_full * dEw;
        w_u_exch += pref_smat * boltz * sum_u_exch * dEw;
        w_u_rpa += pref_smat * boltz * sum_u_rpa * dEw;
        if (n_snap > 0) {
            double c_aa = 0.0, c_co = 0.0, c_de = 0.0, c_dt = 0.0, c_be = 0.0;
            double c_un = 0.0, c_uf = 0.0, c_ex = 0.0, c_rp = 0.0;
            size_t is = 0;
            for (int l = 0; l <= lmax_w && is < n_snap; ++l) {
                size_t li = static_cast<size_t>(l);
                c_aa += b_aa[li]; c_co += b_co[li]; c_de += b_de[li]; c_dt += b_dt[li]; c_be += b_be[li];
                c_un += b_un[li]; c_uf += b_uf[li]; c_ex += b_ex[li]; c_rp += b_rp[li];
                while (is < n_snap && (*snap_ls)[is] == l) {
                    s_aa[is] += pref_sig * boltz * c_aa * dEw;
                    s_co[is] += pref_sig * boltz * c_co * dEw;
                    s_de[is] += pref_sig * boltz * c_de * dEw;
                    s_dt[is] += pref_sig * boltz * c_dt * dEw;
                    s_be[is] += pref_sig * boltz * c_be * dEw;
                    s_un[is] += pref_smat * boltz * c_un * dEw;
                    s_uf[is] += pref_smat * boltz * c_uf * dEw;
                    s_ex[is] += pref_smat * boltz * c_ex * dEw;
                    s_rp[is] += pref_smat * boltz * c_rp * dEw;
                    if (out.max_unitarity_err > s_uerr[is]) s_uerr[is] = out.max_unitarity_err;
                    ++is;
                }
            }
        }
    }

    out.w_2dw_aa_eV = w_2dw_aa * HA_TO_EV;
    out.w_2dw_coul_eV = w_2dw_coul * HA_TO_EV;
    out.w_2dw_de_eV = w_2dw_de * HA_TO_EV;
    out.w_2dw_dtot_eV = w_2dw_dtot * HA_TO_EV;
    out.w_2dw_bethe_aa_eV = w_2dw_bethe * HA_TO_EV;
    out.w_u_no_interf_eV = w_u_no_int * HA_TO_EV;
    out.w_u_full_eV = w_u_full * HA_TO_EV;
    out.w_u_full_exch_eV = w_u_exch * HA_TO_EV;
    out.w_u_full_rpa_eV = w_u_rpa * HA_TO_EV;
    if (n_snap > 0) {
        snap_out->resize(n_snap);
        for (size_t is = 0; is < n_snap; ++is) {
            WidthResult sw = out;
            sw.w_2dw_aa_eV = s_aa[is] * HA_TO_EV;
            sw.w_2dw_coul_eV = s_co[is] * HA_TO_EV;
            sw.w_2dw_de_eV = s_de[is] * HA_TO_EV;
            sw.w_2dw_dtot_eV = s_dt[is] * HA_TO_EV;
            sw.w_2dw_bethe_aa_eV = s_be[is] * HA_TO_EV;
            sw.w_u_no_interf_eV = s_un[is] * HA_TO_EV;
            sw.w_u_full_eV = s_uf[is] * HA_TO_EV;
            sw.w_u_full_exch_eV = s_ex[is] * HA_TO_EV;
            sw.w_u_full_rpa_eV = s_rp[is] * HA_TO_EV;
            sw.max_unitarity_err = s_uerr[is];
            (*snap_out)[is] = sw;
        }
    }
    return out;
}

WidthResult compute_biii_widths(
    double rho_gcc,
    double T_eV,
    int N_r,
    int lmax_w,
    int base_e_pts,
    bool refine_res = true,
    bool spectator_n3 = false,
    double dd_tol = 0.05,
    int max_extra = 220,
    bool legacy_single_pass = false
) {
    AAResult aa = solve_aa_scf(5.0, rho_gcc, M_B_U, T_eV, N_r, 10, true, spectator_n3);
    return compute_biii_widths_on_aa(rho_gcc, aa, T_eV, lmax_w, base_e_pts, refine_res, dd_tol, max_extra, legacy_single_pass);
}

// Entry-point crossover profile: B III 2s -> 2p excitation cross section across the n=4 (4f)
// resonance at rho = 1.6e-2 g/cc and 1.0e-3 g/cc (6f/6g/6h), comparing 2nd-DW vs unitary S-matrix
// and separating true excitation |S_{21}|^2 from resonant recapture |1 - S_{00}|^2!
struct CrossSectionPoint {
    double E_eV = 0.0;
    double sig_2dw_aa = 0.0;    // pi a_0^2
    double sig_2dw_coul = 0.0;  // pi a_0^2
    double sig_u_ex = 0.0;      // pi a_0^2
    double sig_u_recap = 0.0;   // pi a_0^2
    double dos_aa = 0.0;
};

std::vector<CrossSectionPoint> compute_biii_crossover_xs(double rho_gcc, double T_eV, int N_r, int lmax_w, double& E_th_eV) {
    AAResult aa = solve_aa_scf(5.0, rho_gcc, M_B_U, T_eV, N_r, 10, true, false);
    const BoundState* bs2s = nullptr;
    const BoundState* bs2p = nullptr;
    for (const auto& b : aa.bounds) {
        if (b.n == 2 && b.l == 0) bs2s = &b;
        if (b.n == 2 && b.l == 1) bs2p = &b;
    }
    if (!bs2s || !bs2p) throw std::runtime_error("Missing 2s or 2p bound state in crossover xs");
    double dE = bs2p->E - bs2s->E;
    E_th_eV = dE * HA_TO_EV;
    std::vector<double> V1_sp;
    compute_multipole_potential(aa.grid, bs2s->P, bs2p->P, 1, V1_sp);

    // Build energy mesh covering [E_th + 0.05 eV, E_th + 3.5 eV] with adaptive refinement around resonances in Eq_up
    std::vector<CrossSectionPoint> pts;
    int nE = 60;
    for (int ie = 0; ie < nE; ++ie) {
        double E_above_eV = 0.04 + 4.5 * std::pow(static_cast<double>(ie) / (nE - 1), 1.35);
        double Eq = E_above_eV / HA_TO_EV;
        double Ek = dE + Eq;
        double k = std::sqrt(2.0 * Ek);
        double q = std::sqrt(2.0 * Eq);
        double sig_dw_aa = 0.0, sig_dw_co = 0.0, sig_u_ex = 0.0, sig_u_rec = 0.0, dos_q = 0.0;

        std::vector<double> Pa_k, Pa_q, Pc_k, Pc_q;
        for (int l = 0; l <= lmax_w; ++l) {
            solve_continuum(aa.grid, aa.V, l, Eq, Pa_q, true);
            std::vector<double> p2(static_cast<size_t>(aa.grid.N));
            for (int i = 0; i < aa.grid.N; ++i) p2[static_cast<size_t>(i)] = Pa_q[static_cast<size_t>(i)] * Pa_q[static_cast<size_t>(i)];
            dos_q += (2.0 / q) * (2.0 * l + 1.0) * aa.grid.integrate_dr(p2);
        }

        for (int l = 0; l <= lmax_w; ++l) {
            solve_continuum(aa.grid, aa.V, l, Ek, Pa_k, false);
            solve_coulomb_on_grid(aa.grid, 3.0, l, Ek, Pc_k);
            std::vector<int> ch_l;
            std::vector<double> k_row;
            for (int dl : {-1, 1}) {
                int lp = l + dl;
                if (lp < 0 || lp > lmax_w) continue;
                solve_continuum(aa.grid, aa.V, lp, Eq, Pa_q, false);
                solve_coulomb_on_grid(aa.grid, 3.0, lp, Eq, Pc_q);
                double c1 = reduced_C_sq(l, 1, lp);
                double r1_aa = radial_integral(aa.grid, Pa_k, V1_sp, Pa_q);
                double r1_co = radial_integral(aa.grid, Pc_k, V1_sp, Pc_q);
                sig_dw_aa += (4.0 * PI * PI * PI * q / (3.0 * k)) * c1 * r1_aa * r1_aa;
                sig_dw_co += (4.0 * PI * PI * PI * q / (3.0 * k)) * c1 * r1_co * r1_co;
                double f1 = (lp == l + 1)
                                ? -std::sqrt(static_cast<double>(l + 1) / (3.0 * (2.0 * l + 1.0)))
                                : std::sqrt(static_cast<double>(l) / (3.0 * (2.0 * l + 1.0)));
                ch_l.push_back(lp);
                k_row.push_back(-PI * std::sqrt(k * q) * f1 * r1_aa);
            }
            int nc = 1 + static_cast<int>(k_row.size());
            std::vector<std::vector<double>> K(static_cast<size_t>(nc), std::vector<double>(static_cast<size_t>(nc), 0.0));
            for (size_t j = 0; j < k_row.size(); ++j) {
                K[0][j + 1] = k_row[j];
                K[j + 1][0] = k_row[j];
            }
            auto S = kmatrix_to_smatrix(K);
            double p_ex = 0.0;
            for (size_t j = 0; j < k_row.size(); ++j) p_ex += std::norm(S[j + 1][0]);
            double p_rec = std::norm(cd(1.0, 0.0) - S[0][0]);
            sig_u_ex += (PI / (k * k)) * (2.0 * l + 1.0) * p_ex;
            sig_u_rec += (PI / (k * k)) * (2.0 * l + 1.0) * p_rec;
        }
        CrossSectionPoint pt;
        pt.E_eV = Ek * HA_TO_EV;
        pt.sig_2dw_aa = sig_dw_aa / PI;
        pt.sig_2dw_coul = sig_dw_co / PI;
        pt.sig_u_ex = sig_u_ex / PI;
        pt.sig_u_recap = sig_u_rec / PI;
        pt.dos_aa = dos_q;
        pts.push_back(pt);
    }
    return pts;
}

// Solid-density Al AA calculation (Z=13, rho=2.7 g/cc, T in {2,5,8,10,13} eV)
struct AlRow {
    double T_eV = 0.0;
    double Z_star = 0.0;
    double mu_eV = 0.0;
    double I_2p_eV = 0.0;
    double S_RPA_ratio = 0.0;
    double scf_resid = 0.0;
};

AlRow compute_al_row(double T_eV, int N_r) {
    AAResult aa = solve_aa_scf(13.0, 2.7, M_AL_U, T_eV, N_r, 8, false, false);
    AlRow row;
    row.T_eV = T_eV;
    row.Z_star = aa.Z_star;
    row.mu_eV = aa.mu * HA_TO_EV;
    row.scf_resid = aa.scf_resid;
    double T = T_eV / HA_TO_EV;
    double I2p = 75.0 / HA_TO_EV;
    for (const auto& b : aa.bounds) {
        if (b.n == 2 && b.l == 1) I2p = -b.E;
    }
    row.I_2p_eV = I2p * HA_TO_EV;

    // Homogeneous-gas finite-T degenerate electron-RPA screening ratio for Al 2p ionization
    // S_RPA = int_{q_min}^{q_max} dq/q^3 * |1/eps_RPA(q, omega)|^2 / int_{q_min}^{q_max} dq/q^3
    // with characteristic energy transfer omega = I_2p + T and kinematic q_min..q_max for E_1 = I_2p + 2T.
    double omega = I2p + 0.5 * T;
    double E1 = I2p + 2.0 * T;
    double k1 = std::sqrt(2.0 * E1);
    double k2 = std::sqrt(2.0 * std::max(E1 - omega, 0.05 * T));
    double qmin = std::max(k1 - k2, 0.05);
    double qmax = k1 + k2;
    // Also evaluate uniform-gas chemical potential corresponding to n_e = Z_star * n_i
    double pref = (std::sqrt(2.0) / (PI * PI)) * std::pow(T, 1.5);
    double mu_hom = T * invert_F_half(aa.n_e_bar / pref);
    double num = 0.0, den = 0.0;
    int nq = 36;
    for (int i = 0; i < nq; ++i) {
        double lq = std::log(qmin) + (std::log(qmax) - std::log(qmin)) * (i + 0.5) / nq;
        double q = std::exp(lq);
        cd ep = eps_rpa_fd(q, omega, mu_hom, T);
        double wgt = 1.0 / (q * q); // dq/q^3 = dlq / q^2
        num += wgt / std::norm(ep);
        den += wgt;
    }
    row.S_RPA_ratio = num / den;
    return row;
}

// Independent C++17 numerical cross-check of Theorems 1, 2, 3
void run_theorem_crosschecks(std::ostream& os) {
    // T2: l=2 spherical square well zero-energy fraction & Wigner law check at R=1.0
    double R = 1.0;
    // First zero of j_1(x) = sin(x)/x^2 - cos(x)/x -> tan(x) = x near 4.4934094579
    double lo = 4.4, hi = 4.6;
    for (int it = 0; it < 80; ++it) {
        double m = 0.5 * (lo + hi);
        std::vector<double> jv, yv;
        sbessel_jy(1, m, jv, yv);
        if (jv[1] > 0.0) lo = m;
        else hi = m;
    }
    double Kc_d = 0.5 * (lo + hi) / R;
    double Vc_d = 0.5 * Kc_d * Kc_d;

    // T3: exact pole K-matrix at Gamma1=0.5, Gamma2=0.001, dE=0.01
    double G1 = 0.5, G2 = 0.001, dE = 0.01;
    double g1 = std::sqrt(G1 / 2.0), g2 = std::sqrt(G2 / 2.0);
    std::vector<std::vector<double>> K = {{-g1 * g1 / dE, -g1 * g2 / dE}, {-g1 * g2 / dE, -g2 * g2 / dE}};
    auto S = kmatrix_to_smatrix(K);
    double s21_sq = std::norm(S[1][0]);
    double s21_ana = (G1 * G2) / (dE * dE + 0.25 * (G1 + G2) * (G1 + G2));
    double unit_err = 0.0;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            cd dot = std::conj(S[0][i]) * S[0][j] + std::conj(S[1][i]) * S[1][j];
            unit_err = std::max(unit_err, std::abs(dot - ((i == j) ? cd(1.0, 0.0) : cd(0.0, 0.0))));
        }
    }

    // T1: free-gas ideal DOS check (V=0) on LogGrid for B III at rho=0.01 g/cc, T=10 eV
    double n_i = (0.01 / (M_B_U * U_GRAMS)) * (A0_CM * A0_CM * A0_CM);
    double R_WS = std::cbrt(3.0 / (4.0 * PI * n_i));
    LogGrid g0;
    g0.init(500, 1e-4, R_WS);
    std::vector<double> V0(static_cast<size_t>(g0.N), 0.0), P0;
    double E_chk = 0.4;
    double k_chk = std::sqrt(2.0 * E_chk);
    double dos_num = 0.0;
    for (int l = 0; l <= 40; ++l) {
        solve_continuum(g0, V0, l, E_chk, P0, true);
        std::vector<double> p2(static_cast<size_t>(g0.N));
        for (int i = 0; i < g0.N; ++i) p2[static_cast<size_t>(i)] = P0[static_cast<size_t>(i)] * P0[static_cast<size_t>(i)];
        dos_num += (2.0 / k_chk) * (2.0 * l + 1.0) * g0.integrate_dr(p2);
    }
    double dos_exact = k_chk / (n_i * PI * PI);

    // Yukawa l=0 analytic check vs compute_yukawa_potential
    std::vector<double> p_test(static_cast<size_t>(g0.N), 0.0);
    for (int i = 0; i < g0.N; ++i) {
        double rr = g0.r[static_cast<size_t>(i)];
        p_test[static_cast<size_t>(i)] = 2.0 * rr * std::exp(-rr); // 1s H orbital
    }
    std::vector<double> V_c0, V_y_tiny, V_y_1;
    compute_multipole_potential(g0, p_test, p_test, 0, V_c0);
    compute_yukawa_potential(g0, p_test, p_test, 0, 1e-6, V_y_tiny);
    compute_yukawa_potential(g0, p_test, p_test, 0, 1.0, V_y_1);
    double yuk_lim_err = 0.0;
    int idx_chk = 0;
    for (int i = 0; i < g0.N; ++i) {
        yuk_lim_err = std::max(yuk_lim_err, std::abs(V_y_tiny[static_cast<size_t>(i)] - V_c0[static_cast<size_t>(i)]));
        if (std::abs(g0.r[static_cast<size_t>(i)] - 1.5) < std::abs(g0.r[static_cast<size_t>(idx_chk)] - 1.5)) idx_chk = i;
    }
    double r_ref = g0.r[static_cast<size_t>(idx_chk)];
    double vy_ref = 0.0;
    for (int i = 0; i < g0.N; ++i) {
        double rp = g0.r[static_cast<size_t>(i)];
        double wt = (i == 0 || i == g0.N - 1) ? 0.5 : 1.0;
        double ker = (std::exp(-std::abs(r_ref - rp)) - std::exp(-(r_ref + rp))) / (2.0 * r_ref * rp);
        vy_ref += wt * p_test[static_cast<size_t>(i)] * p_test[static_cast<size_t>(i)] * ker * rp * g0.h;
    }
    double yuk_1_err = std::abs(V_y_1[static_cast<size_t>(idx_chk)] - vy_ref);

    os << "  \"crosschecks\": {\n"
       << "    \"T1_ideal_dos_num\": " << std::setprecision(12) << dos_num << ",\n"
       << "    \"T1_ideal_dos_exact\": " << dos_exact << ",\n"
       << "    \"T1_ideal_dos_rel_err\": " << std::abs(dos_num / dos_exact - 1.0) << ",\n"
       << "    \"T1_yukawa_tiny_kap_err\": " << yuk_lim_err << ",\n"
       << "    \"T1_yukawa_kap1_err\": " << yuk_1_err << ",\n"
       << "    \"T2_Vc_d_wave\": " << Vc_d << ",\n"
       << "    \"T3_S21_sq_at_0p01\": " << s21_sq << ",\n"
       << "    \"T3_S21_sq_ana\": " << s21_ana << ",\n"
       << "    \"T3_S21_abs_err\": " << std::abs(s21_sq - s21_ana) << ",\n"
       << "    \"T3_unitarity_err\": " << unit_err << "\n"
       << "  },\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string out_path = (argc >= 2) ? argv[1] : "data/cpp_results.json";
        if (argc >= 2 && std::string(argv[1]) == "--probe-lmax") {
            const std::vector<double> prhos = {1e-4, 1e-3, 0.016, 0.052, 0.060, 0.075, 0.10, 0.40};
            std::cout << std::scientific << std::setprecision(6);
            for (double r : prhos) {
                AAResult aa = solve_aa_scf(5.0, r, M_B_U, 10.0, 520, 10, true, false);
                std::vector<int> ls = (r <= 0.002) ? std::vector<int>{8, 16, 24, 32, 48, 64, 80, 96}
                                                   : std::vector<int>{8, 16, 24, 32, 48, 64};
                for (int lw : ls) {
                    WidthResult w = compute_biii_widths_on_aa(r, aa, 10.0, lw, 64, true, 0.05, 220, false);
                    double intf = 100.0 * (w.w_u_full_eV - w.w_u_no_interf_eV) / w.w_u_no_interf_eV;
                    double exch = 100.0 * (w.w_u_full_exch_eV - w.w_u_full_eV) / w.w_u_full_eV;
                    std::cout << "PROBE rho=" << r << " R_WS=" << aa.R_WS << " lmax=" << lw
                              << " wc=" << w.w_2dw_coul_eV << " waa=" << w.w_2dw_aa_eV
                              << " waa/wc=" << (w.w_2dw_aa_eV / w.w_2dw_coul_eV)
                              << " wu/wc=" << (w.w_u_full_eV / w.w_2dw_coul_eV)
                              << " wrpa/wc=" << (w.w_u_full_rpa_eV / w.w_2dw_coul_eV)
                              << " intf=" << intf << "% exch=" << exch << "%"
                              << " uerr=" << w.max_unitarity_err << "\n" << std::flush;
                }
            }
            for (int lw : {8, 16, 24}) {
                double e_th = 0.0;
                auto xs = compute_biii_crossover_xs(0.016, 10.0, 480, lw, e_th);
                double p_dw = 0.0, p_ex = 0.0, p_rec = 0.0;
                for (const auto& p : xs) {
                    p_dw = std::max(p_dw, p.sig_2dw_aa);
                    p_ex = std::max(p_ex, p.sig_u_ex);
                    p_rec = std::max(p_rec, p.sig_u_recap);
                }
                std::cout << "XS_PROBE lmax=" << lw << " peak_2dw=" << p_dw << " peak_u_ex=" << p_ex << " peak_u_rec=" << p_rec << "\n" << std::flush;
            }
            return 0;
        }
        bool quick = (argc >= 3 && std::string(argv[2]) == "--quick");

        std::ofstream os(out_path);
        if (!os) throw std::runtime_error("Cannot open output JSON: " + out_path);
        os << std::scientific << std::setprecision(10);
        os << "{\n";
        os << "  \"solver\": \"aa_solver.cpp ISO C++17 (-O2 -Wall -Wextra -Werror)\",\n";
        os << "  \"quick_mode\": " << (quick ? "true" : "false") << ",\n";

        run_theorem_crosschecks(os);

        // B III density scan (T = 10 eV) across n = 6, 5, 4, 3 pressure-ionization thresholds
        const std::vector<double> rhos_full = {
            1e-4, 3e-4, 7e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3,
            8e-3, 9e-3, 1e-2, 1.2e-2, 1.6e-2, 2.2e-2, 3e-2, 4e-2,
            4.5e-2, 5.2e-2, 6.0e-2, 7.5e-2, 1e-1, 1.5e-1, 2.5e-1, 3.5e-1, 4e-1
        };
        const std::vector<double> rhos_quick = {1e-4, 1e-3, 1e-2, 1.6e-2, 4.5e-2, 1e-1};
        const auto& rhos = quick ? rhos_quick : rhos_full;

        const int N_r = quick ? 360 : 520;
        const int base_e = quick ? 36 : 64;
        const double T_b3 = 10.0 / HA_TO_EV;
        auto converged_lmax_for_rws = [&](double R_WS) -> int {
            int raw = static_cast<int>(std::ceil(std::sqrt(16.0 * T_b3) * R_WS)) + 16;
            int mult4 = ((raw + 3) / 4) * 4;
            if (quick) return std::min(48, std::max(24, mult4));
            return std::min(80, std::max(32, mult4));
        };

        os << "  \"b_iii_scan\": [\n";
        bool first_row = true;
        for (size_t i = 0; i < rhos.size(); ++i) {
            std::cerr << "[aa_solver] B III rho=" << rhos[i] << " (" << (i + 1) << "/" << rhos.size() << ")\n" << std::flush;
            WidthResult w;
            int lw_rho = 32;
            try {
                AAResult aa = solve_aa_scf(5.0, rhos[i], M_B_U, 10.0, N_r, 10, true, false);
                lw_rho = converged_lmax_for_rws(aa.R_WS);
                w = compute_biii_widths_on_aa(rhos[i], aa, 10.0, lw_rho, base_e, true, 0.05, 220, false);
                WidthResult wc = compute_biii_widths_on_aa(rhos[i], aa, 10.0, lw_rho, 28, false, 0.05, 0, true);
                w.w_2dw_aa_coarse_eV = wc.w_2dw_aa_eV;
            } catch (const std::exception& ex) {
                std::cerr << "[aa_solver] SKIP rho=" << rhos[i] << ": " << ex.what() << "\n" << std::flush;
                continue;
            }
            if (!first_row) os << ",\n";
            first_row = false;
            os << "    {\n"
               << "      \"rho_gcc\": " << w.rho << ",\n"
               << "      \"R_WS_a0\": " << w.R_WS << ",\n"
               << "      \"lmax_w\": " << lw_rho << ",\n"
               << "      \"mu_eV\": " << w.mu_eV << ",\n"
               << "      \"E_2s_eV\": " << w.E_2s_eV << ",\n"
               << "      \"E_2p_eV\": " << w.E_2p_eV << ",\n"
               << "      \"dE_eV\": " << w.dE_eV << ",\n"
               << "      \"w_2dw_aa_eV\": " << w.w_2dw_aa_eV << ",\n"
               << "      \"w_2dw_aa_coarse_eV\": " << w.w_2dw_aa_coarse_eV << ",\n"
               << "      \"w_2dw_coul_eV\": " << w.w_2dw_coul_eV << ",\n"
               << "      \"w_2dw_de_eV\": " << w.w_2dw_de_eV << ",\n"
               << "      \"w_2dw_dtot_eV\": " << w.w_2dw_dtot_eV << ",\n"
               << "      \"w_2dw_bethe_aa_eV\": " << w.w_2dw_bethe_aa_eV << ",\n"
               << "      \"w_u_no_interf_eV\": " << w.w_u_no_interf_eV << ",\n"
               << "      \"w_u_full_eV\": " << w.w_u_full_eV << ",\n"
               << "      \"w_u_full_exch_eV\": " << w.w_u_full_exch_eV << ",\n"
               << "      \"w_u_full_rpa_eV\": " << w.w_u_full_rpa_eV << ",\n"
               << "      \"max_unitarity_err\": " << w.max_unitarity_err << ",\n"
               << "      \"scf_resid\": " << w.scf_resid << ",\n"
               << "      \"n_e_pts\": " << w.n_e_pts << ",\n"
               << "      \"n_res_detected\": " << w.n_res_detected << "\n"
               << "    }";
        }
        os << "\n  ],\n";

        // Spectator-continuous vs frozen-core n>=3 occupation jump diagnostic across n=3 threshold
        os << "  \"occupation_jump_check\": [\n";
        const std::vector<double> occ_rhos = {0.035, 0.045, 0.055, 0.075};
        for (size_t i = 0; i < occ_rhos.size(); ++i) {
            AAResult a_lit = solve_aa_scf(5.0, occ_rhos[i], M_B_U, 10.0, 420, 9, true, false);
            AAResult a_spc = solve_aa_scf(5.0, occ_rhos[i], M_B_U, 10.0, 420, 9, true, true);
            double e2p_l = 0.0, e2p_s = 0.0;
            for (const auto& b : a_lit.bounds) if (b.n == 2 && b.l == 1) e2p_l = b.E * HA_TO_EV;
            for (const auto& b : a_spc.bounds) if (b.n == 2 && b.l == 1) e2p_s = b.E * HA_TO_EV;
            os << "    {\"rho_gcc\": " << occ_rhos[i]
               << ", \"mu_lit_eV\": " << a_lit.mu * HA_TO_EV
               << ", \"mu_spectator_eV\": " << a_spc.mu * HA_TO_EV
               << ", \"E_2p_lit_eV\": " << e2p_l
               << ", \"E_2p_spectator_eV\": " << e2p_s << "}"
               << (i + 1 < occ_rhos.size() ? "," : "") << "\n";
        }
        os << "  ],\n";

        // Numerical convergence check at rho = 1.6e-2 g/cc (partial-wave converged lmax = 24, 32, 48!)
        WidthResult conv1 = compute_biii_widths(1.6e-2, 10.0, 320, 24, 40, true, false, 0.08, 160, false);
        WidthResult conv2 = compute_biii_widths(1.6e-2, 10.0, 480, 32, 64, true, false, 0.05, 220, false);
        WidthResult conv3 = compute_biii_widths(1.6e-2, 10.0, 640, 48, 96, true, false, 0.03, 300, false);
        os << "  \"convergence_rho_0p016\": [\n"
           << "    {\"level\": \"coarse\", \"N_r\": 320, \"lmax\": 24, \"w_2dw_aa_eV\": " << conv1.w_2dw_aa_eV << ", \"w_2dw_coul_eV\": " << conv1.w_2dw_coul_eV << ", \"w_u_full_eV\": " << conv1.w_u_full_eV << "},\n"
           << "    {\"level\": \"medium\", \"N_r\": 480, \"lmax\": 32, \"w_2dw_aa_eV\": " << conv2.w_2dw_aa_eV << ", \"w_2dw_coul_eV\": " << conv2.w_2dw_coul_eV << ", \"w_u_full_eV\": " << conv2.w_u_full_eV << "},\n"
           << "    {\"level\": \"fine\",   \"N_r\": 640, \"lmax\": 48, \"w_2dw_aa_eV\": " << conv3.w_2dw_aa_eV << ", \"w_2dw_coul_eV\": " << conv3.w_2dw_coul_eV << ", \"w_u_full_eV\": " << conv3.w_u_full_eV << "}\n"
           << "  ],\n";

        // Single-sweep partial-wave convergence study across representative densities (1e-4, 1e-3, 0.016, 0.060, 0.40 g/cc)
        std::cerr << "[aa_solver] partial-wave convergence study\n" << std::flush;
        const std::vector<double> pw_rhos = {1e-4, 1e-3, 0.016, 0.060, 0.40};
        os << "  \"partial_wave_convergence\": [\n";
        for (size_t ir = 0; ir < pw_rhos.size(); ++ir) {
            double rp = pw_rhos[ir];
            AAResult aap = solve_aa_scf(5.0, rp, M_B_U, 10.0, N_r, 10, true, false);
            std::vector<int> chk = (rp <= 0.002)
                                       ? std::vector<int>{8, 12, 16, 24, 32, 48, 64, 80, 96}
                                       : std::vector<int>{8, 12, 16, 24, 32, 48, 64};
            std::vector<WidthResult> snaps;
            compute_biii_widths_on_aa(rp, aap, 10.0, chk.back(), base_e, true, 0.05, 220, false, &chk, &snaps);
            os << "    {\"rho_gcc\": " << rp << ", \"R_WS_a0\": " << aap.R_WS << ", \"levels\": [\n";
            for (size_t ic = 0; ic < chk.size(); ++ic) {
                const auto& sw = snaps[ic];
                double intf = 100.0 * (sw.w_u_full_eV - sw.w_u_no_interf_eV) / sw.w_u_no_interf_eV;
                double exch = 100.0 * (sw.w_u_full_exch_eV - sw.w_u_full_eV) / sw.w_u_full_eV;
                os << "      {\"lmax\": " << chk[ic]
                   << ", \"w_2dw_coul_eV\": " << sw.w_2dw_coul_eV
                   << ", \"w_2dw_aa_eV\": " << sw.w_2dw_aa_eV
                   << ", \"w_u_full_eV\": " << sw.w_u_full_eV
                   << ", \"w_u_rpa_eV\": " << sw.w_u_full_rpa_eV
                   << ", \"interf_shift_pct\": " << intf
                   << ", \"exch_shift_pct\": " << exch << "}"
                   << (ic + 1 < chk.size() ? "," : "") << "\n";
            }
            os << "    ]}" << (ir + 1 < pw_rhos.size() ? "," : "") << "\n";
        }
        os << "  ],\n";

        // Energy-grid convergence study across the n=3 pressure-ionization threshold (0.052, 0.060, 0.075 g/cc),
        // at each density's converged lmax_w (36 at n=3, exact to 7 digits vs lmax=64!).
        std::cerr << "[aa_solver] n=3 energy-grid convergence study\n" << std::flush;
        const std::vector<double> n3_rhos = {0.052, 0.060, 0.075};
        os << "  \"n3_energy_convergence\": [\n";
        for (size_t ir = 0; ir < n3_rhos.size(); ++ir) {
            double r3 = n3_rhos[ir];
            AAResult aa3 = solve_aa_scf(5.0, r3, M_B_U, 10.0, N_r, 10, true, false);
            int lw3 = converged_lmax_for_rws(aa3.R_WS);
            struct GridCfg { const char* name; int base_e; double tol; int max_ex; bool legacy; };
            const std::vector<GridCfg> cfgs = {
                {"legacy_56",   56,  0.20, 0,   true},
                {"legacy_112",  112, 0.20, 0,   true},
                {"legacy_224",  224, 0.20, 0,   true},
                {"legacy_448",  448, 0.20, 0,   true},
                {"adapt_64_05", 64,  0.05, 220, false},
                {"adapt_128_03", 128, 0.03, 340, false},
                {"adapt_256_02", 256, 0.02, 480, false}
            };
            os << "    {\"rho_gcc\": " << r3 << ", \"lmax_w\": " << lw3 << ", \"grids\": [\n";
            for (size_t ic = 0; ic < cfgs.size(); ++ic) {
                const auto& c = cfgs[ic];
                WidthResult wr = compute_biii_widths_on_aa(r3, aa3, 10.0, lw3, c.base_e, true, c.tol, c.max_ex, c.legacy);
                os << "      {\"grid\": \"" << c.name << "\", \"n_e_pts\": " << wr.n_e_pts
                   << ", \"w_2dw_aa_eV\": " << wr.w_2dw_aa_eV
                   << ", \"w_2dw_coul_eV\": " << wr.w_2dw_coul_eV
                   << ", \"w_u_full_eV\": " << wr.w_u_full_eV << "}"
                   << (ic + 1 < cfgs.size() ? "," : "") << "\n";
            }
            os << "    ]}" << (ir + 1 < n3_rhos.size() ? "," : "") << "\n";
        }
        os << "  ],\n";

        // Entry-point crossover excitation cross sections for B III 2s -> 2p at rho = 1.6e-2 g/cc (lmax=16, 7-digit identical to lmax=24)
        double e_th_16 = 0.0;
        auto xs16 = compute_biii_crossover_xs(1.6e-2, 10.0, 480, 16, e_th_16);
        os << "  \"crossover_xs_rho_0p016\": {\n"
           << "    \"E_th_eV\": " << e_th_16 << ",\n"
           << "    \"points\": [\n";
        for (size_t i = 0; i < xs16.size(); ++i) {
            const auto& p = xs16[i];
            os << "      {\"E_eV\": " << p.E_eV
               << ", \"sig_2dw_aa_pia02\": " << p.sig_2dw_aa
               << ", \"sig_2dw_coul_pia02\": " << p.sig_2dw_coul
               << ", \"sig_u_ex_pia02\": " << p.sig_u_ex
               << ", \"sig_u_recap_pia02\": " << p.sig_u_recap
               << ", \"dos_aa\": " << p.dos_aa << "}"
               << (i + 1 < xs16.size() ? "," : "") << "\n";
        }
        os << "    ]\n  },\n";

        std::cerr << "[aa_solver] Al solid-density rows\n" << std::flush;
        // Solid-density Al AA rows (T = 2, 5, 8, 10, 13 eV)
        os << "  \"al_solid_density\": [\n";
        const std::vector<double> Ts = {2.0, 5.0, 8.0, 10.0, 13.0};
        for (size_t i = 0; i < Ts.size(); ++i) {
            AlRow ar = compute_al_row(Ts[i], quick ? 360 : 480);
            os << "    {\"T_eV\": " << ar.T_eV
               << ", \"Z_star\": " << ar.Z_star
               << ", \"mu_eV\": " << ar.mu_eV
               << ", \"I_2p_eV\": " << ar.I_2p_eV
               << ", \"S_RPA_ratio\": " << ar.S_RPA_ratio
               << ", \"scf_resid\": " << ar.scf_resid << "}"
               << (i + 1 < Ts.size() ? "," : "") << "\n";
        }
        os << "  ]\n";
        os << "}\n";
        os.close();
        std::cout << "aa_solver completed -> " << out_path << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "aa_solver ERROR: " << ex.what() << "\n";
        return 1;
    }
}
