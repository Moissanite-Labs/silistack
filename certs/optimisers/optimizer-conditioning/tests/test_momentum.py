"""Independent checks of exact spectral, energy, cycle and sign certificates."""

import sys
import unittest
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from certs import momentum, sign


class Quadratics(unittest.TestCase):
    def test_optimal_rates(self):
        self.assertEqual(
            momentum.quadratic_rates(1, 25),
            (Q(1, 13), Q(12, 13), Q(1, 9), Q(4, 9), Q(2, 3)),
        )
        self.assertEqual(momentum.quadratic_rates(7, 7), (Q(1, 7), 0, Q(1, 7), 0, 0))

    def test_interior_complex_roots(self):
        # Individual eigenvalues need not be rational. Negative discriminant
        # and the product of roots determine their common modulus.
        m, upper = Q(2, 7), Q(9, 14)
        rates = momentum.quadratic_rates(m, upper)
        self.assertEqual(rates.hb_radius, Q(1, 5))
        for i in range(1, 30):
            curvature = m + (upper-m)*i / 30
            self.assertLess(abs(1-rates.gd_alpha*curvature), rates.gd_radius)
            trace = 1 + rates.hb_beta - rates.hb_alpha*curvature
            self.assertLess(trace**2, 4*rates.hb_beta)
            self.assertEqual(rates.hb_beta, rates.hb_radius**2)

    def test_bad_parameters(self):
        for fn in (momentum.quadratic_rates, momentum.nesterov):
            for args in ((0, 1), (1, 0), (-2, -1), (1, 2), (1, Q(4, 3))):
                with self.assertRaises(ValueError):
                    fn(*args)
            with self.assertRaises(TypeError):
                fn(1, 4.0)

    def test_divergence(self):
        self.assertEqual(momentum.gd_divergence(25, Q(1, 10)), Q(-3, 2))
        for args in ((25, Q(2, 25)), (25, Q(1, 25)), (0, 1)):
            with self.assertRaises(ValueError):
                momentum.gd_divergence(*args)

    def test_nesterov_identity(self):
        params = momentum.nesterov(1, 25)
        self.assertEqual(params, (Q(1, 5), Q(4, 5), Q(2, 3), Q(1, 15)))
        self.assertEqual(momentum.nesterov(5, 5), (1, 0, 0, 0))
        for field in params._fields:
            wrong = params._replace(**{field: getattr(params, field) + Q(1, 97)})
            with self.assertRaises(ArithmeticError):
                momentum._check_energy(Q(1), Q(25), wrong)

    def test_nesterov_on_piecewise_function(self):
        t, rho, beta, slack = momentum.nesterov(1, 25)
        x = previous = Q(33, 10)
        for _ in range(30):
            z = x + (1/t-1)*(x-previous)
            y = x + beta*(x-previous)
            fy, gradient = momentum.lrp(y)
            xn = y - gradient/25
            zn = xn + (1/t-1)*(xn-x)
            fx = momentum.lrp(x)[0]
            fn = momentum.lrp(xn)[0]
            drop = rho*(fx + z*z/2) - fn - zn*zn/2
            lower = slack*(x-z)**2
            self.assertGreaterEqual(drop, lower)
            self.assertGreaterEqual(fy - fn, gradient**2/50)
            previous, x = x, xn


class NonlinearCycle(unittest.TestCase):
    def test_function_and_gradient(self):
        for x, value, gradient in ((0, 0, 0), (1, Q(25, 2), 25),
                                   (Q(3, 2), Q(201, 8), Q(51, 2)), (2, 38, 26)):
            self.assertEqual(momentum.lrp(x), (value, gradient))
        grid = [Q(i, 5) for i in range(-11, 16)]
        for x, y in product(grid, repeat=2):
            fx, gx = momentum.lrp(x)
            fy = momentum.lrp(y)[0]
            residual = 2*(fy - fx - gx*(y-x))
            self.assertLessEqual((y-x)**2, residual)
            self.assertLessEqual(residual, 25*(y-x)**2)

    def test_exact_cycle(self):
        cycle = momentum.heavy_ball_cycle()
        self.assertEqual(tuple(1225*x for x in cycle), (792, -2208, 2592))
        previous, x = cycle[-1], cycle[0]
        for step in range(30):
            self.assertEqual(x, cycle[step % 3])
            g = momentum.lrp(x)[1]
            self.assertNotEqual(g, 0)
            previous, x = x, (13*x - 4*previous - g) / 9

    def test_attraction_from_rest(self):
        cycle = momentum.heavy_ball_cycle()
        previous = x = Q(33, 10)
        norm = None
        for step in range(37):
            e = x - cycle[step % 3]
            d = e + Q(2, 3)*(previous-cycle[(step-1) % 3])
            if step == 9:
                norm = abs(e) + 3*abs(d)
                self.assertEqual(norm, Q(843008, 8037225))
                self.assertLess(norm, Q(142, 1225))
            elif step > 9:
                self.assertLessEqual(abs(e) + 3*abs(d), 8*norm/9)
                norm = abs(e) + 3*abs(d)
            previous, x = x, (13*x - 4*previous - momentum.lrp(x)[1]) / 9


class SignedUpdates(unittest.TestCase):
    def test_sign_sgd(self):
        step = sign.descent((1, 2, 4), (1, -2, 0), (8, 7, 6), Q(1, 8))
        self.assertEqual(step.direction, (1, -1, 0))
        self.assertEqual(step.momentum, (1, -4, 0))
        self.assertEqual(step.error, 0)
        self.assertEqual(step.gain, Q(77, 128))
        self.assertEqual(step.lower_bound, Q(72, 128))

    def test_lion_wrong_and_zero_signs(self):
        step = sign.descent((2, 2), (1, -1), (-3, 2), Q(1, 4), Q(1, 2), Q(3, 4))
        self.assertEqual(step.direction, (-1, 0))
        self.assertEqual(step.momentum, (Q(-7, 4), 1))
        self.assertEqual(step.error, 6)
        self.assertEqual(step.gain, step.lower_bound)
        self.assertLess(step.gain, 0)

    def test_stochastic_sign_expectation(self):
        # The gradient estimate is positive with probability 3/4.
        up, down = (sign.descent((1,), (1,), (0,), Q(1, 4), estimate=(g,))
                    for g in (2, -2))
        self.assertEqual((3*up.gain + down.gain)/4, Q(3, 32))
        self.assertEqual((3*up.error + down.error)/4, Q(1, 2))

    def test_invalid_sign_inputs(self):
        for args in (((), (), (), 1), ((0,), (1,), (1,), 1),
                     ((1,), (), (1,), 1), ((1,), (1,), (1,), 0),
                     ((1,), (1,), (1,), 1, 1), ((1,), (1,), (1,), 1, 0, -1),
                     ((1,), (1,), (1,), 1, 0, 0, ())):
            with self.assertRaises(ValueError):
                sign.descent(*args)
        with self.assertRaises(TypeError):
            sign.descent((1,), (1,), (1,), 0.5)

    def test_records(self):
        self.assertEqual(len(set(momentum.records())), 280)
        rows = sign.records()
        self.assertEqual(len(set(rows)), 50)
        self.assertEqual(sum(row[-1] > 0 for row in rows), 34)
        self.assertEqual(sum(row[-2] < 0 for row in rows), 10)
        self.assertTrue(all(row[-2] >= row[-1] for row in rows))


if __name__ == "__main__":
    unittest.main()
