"""
Unit tests for a small part of the analysis code.

``flowtracks.analysis`` is deprecated in favour of the xarray re-expression in
``flowtracks.dual_analysis``; this module is the equivalence *oracle* that pins
that re-expression, so it intentionally exercises the deprecated path. The
expected ``DeprecationWarning`` is filtered module-wide (see ``pytestmark``)
and asserted positively in :func:`test_legacy_is_deprecated`.
"""

import unittest

import numpy as np
import pytest

from flowtracks.analysis import FluidVelocitiesAnalyser
from flowtracks.interpolation import Interpolant
from flowtracks.trajectory import Frame, ParticleSnapshot

# The module under test is deprecated but retained as the oracle: silence its
# intentional DeprecationWarning so the equivalence tests stay clean.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


class TestFluidVels(unittest.TestCase):
    def setUp(self):
        tracer_pos = np.array([
            [ 0.001, 0, 0],
            [-0.001, 0, 0],
            [0,  0.001, 0],
            [0, -0.001, 0],
            [0, 0,  0.001],
            [0, 0, -0.001]
        ])
        tracer_vel = np.array([
            [0., 1., 0.],
            [0., 1., 0.],
            [0., 2., 0.],
            [0., 2., 0.],
            [0., 1., 0.],
            [0., 1., 0.],
        ])
        tracers = ParticleSnapshot(
            tracer_pos, tracer_vel, trajid=np.arange(6), time=1.)

        self.pos = np.array([
            [0,  0.0009, 0],
            [0, -0.0009, 0],
        ])
        self.companions = np.r_[2, 3]

        self.frm = Frame()
        self.frm.tracers = tracers

        self.analyser = FluidVelocitiesAnalyser(Interpolant('inv'))

    def test_vel_interp(self):
        """Interpolating fluid velocity"""
        particles =  ParticleSnapshot(
            self.pos, np.zeros((2,3)), trajid=np.arange(2), time=1.)
        self.frm.particles = particles

        fvel, _ = self.analyser.analyse(self.frm, None)
        correct_fvel = np.array([
            [ 0., 1.81766935, 0.],
            [ 0., 1.81766935, 0.]
        ])
        np.testing.assert_array_almost_equal(fvel, correct_fvel)

    def test_comp_interp(self):
        """Interpolating fluid velocity, excluding companion."""
        particles =  ParticleSnapshot(
            self.pos, np.zeros((2,3)), trajid=np.arange(2), time=1.,
            companion=self.companions)
        self.frm.particles = particles

        fvel, _ = self.analyser.analyse(self.frm, None)
        correct_fvel = np.array([
            [ 0., 1., 0.],
            [ 0., 1., 0.]
        ])
        np.testing.assert_array_almost_equal(fvel, correct_fvel)


def test_legacy_is_deprecated():
    """The retained oracle warns on use, pointing at the xarray replacement.

    ``pytest.warns`` overrides the module-wide ``ignore`` filter above, so the
    intentional warning is captured even though the equivalence tests stay quiet.
    """
    with pytest.warns(DeprecationWarning) as record:
        FluidVelocitiesAnalyser(Interpolant("inv"))
    assert any("dual_analysis" in str(w.message) for w in record)
