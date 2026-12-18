import unittest

from nhp.forces.analytic.projection import DeriveAFT
from nhp.forces.auto.projection import AutoAFT
from nhp.forces.projection import projection_for
from nhp.models.peaks import friction_problem, gap_problem
from nhp.tools.Experiment import argument_parser


class DemoDerivativeTests(unittest.TestCase):
    def test_peak_demos_resolve_the_requested_backend(self):
        for make_problem, args in ((gap_problem, ()), (friction_problem, (2,))):
            with self.subTest(model=make_problem.__name__):
                self.assertIsInstance(make_problem(*args).aft, AutoAFT)
                self.assertIsInstance(make_problem(*args, derivatives="analytic").aft, DeriveAFT)
                with self.assertRaisesRegex(ValueError, "unknown derivative backend"):
                    make_problem(*args, derivatives="invalid")

    def test_choose_integration_independently_of_the_derivative_backend(self):
        parser = argument_parser("test", integration="aft")
        self.assertEqual(parser.parse_args([]).integration, "aft")
        for name, expected in (("ad", AutoAFT), ("analytic", DeriveAFT)):
            for integration in ("aft", "event"):
                args = parser.parse_args(["--derivatives", name, "--integration", integration])
                self.assertEqual(args.integration, integration)
                self.assertIs(projection_for(args.derivatives), expected)
