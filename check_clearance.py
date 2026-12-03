"""Compare complex tube interpolants with real quadrature and finite differences."""
from math import log
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import root

nodes, weights = leggauss(64)
t = (1 + nodes) / 2
weights = weights / 2


def direction(z, parameters):
    c, k = parameters
    u = c - z
    return (u + 1j * k) / np.sqrt(u * u + k * k)


def column(x, y, parameters, radius):
    return (1 + direction(x + 1j * (radius - y), parameters)) / 2


def components(z):
    return np.array([z.real, z.imag])


def mean(parameters, radius):
    return weights @ column(t, 0, parameters, radius)


def fit(initial, target, radius):
    result = root(lambda u: components(mean(u, radius) - target), initial,
                  options={"xtol": 1e-11})
    assert result.success and abs(mean(result.x, radius) - target) < 2e-13
    return result.x


def jet(x, y, parameters, radius):
    """Integrate the analytic second derivative along the ray from zero."""
    z = np.asarray(x) + 1j * np.asarray(y)
    ray = z[..., None] * t
    second = np.conj(direction(np.conj(ray) + 1j * radius, parameters)) / 2
    primitive = z * (np.sum(second * weights, axis=-1))
    value = abs(z) ** 2 / 4 + (z * z * (np.sum(second * weights * (1 - t), axis=-1))).real
    gradient = z / 2 + np.conj(primitive)
    q = column(np.real(z), np.imag(z), parameters, radius)
    return value, gradient, q


def main():
    radii = [0.01, 0.0025, 0.000625, 0.00015625, 0.0000390625]
    for c, k in [(0.5, 0.375), (0.27, 0.48), (1.16, 0.28)]:
        initial = (c, k)
        target = mean(initial, 0)
        transverse = quad(lambda x: k / (2 * np.hypot(c - x, k)), 0, 1)[0]
        maximum = quad(lambda x: (1-x) * (1+(c-x)/np.hypot(c-x,k))/2, 0, 1)[0]
        assert abs(transverse - target.imag) < 1e-13
        if c == 0.5:
            assert abs(transverse - 3*log(3)/8) < 1e-13
            assert abs(maximum - (13/32 - 9*log(3)/128)) < 1e-13
        ratios = []
        for radius in radii:
            parameters = fit(initial, target, radius)
            value, gradient, _ = jet(1, 0, parameters, radius)
            assert abs(gradient - target) < 2e-13
            ratios.append((maximum - value) / radius)
            x, y = np.meshgrid(np.linspace(-radius, 1+radius, 13),
                               np.linspace(-radius, radius, 9))
            q = column(x, y, parameters, radius)
            assert np.max(abs(q - 0.5)) < 0.5 + 1e-13
            delta = radius / 80
            xp, yp = 0.411, radius / 3
            gx = (jet(xp+delta, yp, parameters, radius)[1] -
                  jet(xp-delta, yp, parameters, radius)[1]) / (2*delta)
            gy = (jet(xp, yp+delta, parameters, radius)[1] -
                  jet(xp, yp-delta, parameters, radius)[1]) / (2*delta)
            direct = column(xp, yp, parameters, radius)
            assert abs(gx-direct) < 1e-6 and abs(gy-(direct.imag+1j*(1-direct.real))) < 1e-6
        assert abs(ratios[-1]-transverse) < 2e-4
        assert abs((4*ratios[-1]-ratios[-2])/3-transverse) < 2e-7
        print(f"c={c:g}, k={k:g}, coefficient={transverse:.10f}, "
              f"deficit/radius at successive radii: " + ", ".join(f"{v:.10f}" for v in ratios))
    print("Radii:", radii)
    print("15 endpoint fits, 1755 sampled Hessians and 30 independent Hessian-column checks passed.")


if __name__ == "__main__":
    main()

