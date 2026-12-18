""" Tests of lum_eff_type 9 in luminousEfficiency(): the velocity function of Revelle & Ceplecha (2001)
    without their mass term, scaled so that the efficiency is lum_eff (percent) at 15 km/s.

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_LuminousEfficiencyVelocityOnly
"""

from __future__ import print_function, division, absolute_import

import sys

import numpy as np
import pytest

# Importing the engine compiles the Cython extension through pyximport, if needed
import wmpl.MetSim.MetSimErosion
from wmpl.MetSim.MetSimErosionCyTools import luminousEfficiency
from wmpl.Utils.Physics import LUM_EFF_MODELS, calcMass


# Code of the velocity-only model
VELOCITY_TYPE = 9

# Speeds on both branches of the Revelle & Ceplecha (2001) function (m/s)
SPEEDS = [3000.0, 8000.0, 11000.0, 15000.0, 20000.0, 25371.0, 25373.0, 40000.0, 70000.0]

# Masses (kg)
MASSES = [1e-6, 1e-3, 1.0, 650.0]



def testValueAtFifteenKilometresPerSecond():
    """ At 15 km/s the efficiency is the given one, whatever the mass. """

    for lum_eff in [0.7, 4.0]:
        for mass in MASSES:
            tau = luminousEfficiency(VELOCITY_TYPE, lum_eff, 15000.0, mass)
            assert tau == pytest.approx(lum_eff/100.0, rel=1e-12)



def testVelocityDependenceIsThatOfRevelleCeplecha():
    """ The ratio between two speeds is that of the Revelle & Ceplecha (2001) types 1-3, whose mass term
        cancels, on both branches, and that of type 7 below 25.372 km/s.
    """

    for lum_type in [1, 2, 3]:
        for v in SPEEDS:
            for mass in MASSES:

                ratio = luminousEfficiency(lum_type, 0.0, v, mass) \
                    /luminousEfficiency(lum_type, 0.0, 15000.0, mass)

                tau = luminousEfficiency(VELOCITY_TYPE, 4.0, v, mass)
                assert tau == pytest.approx(0.04*ratio, rel=1e-12)

    # Below 25.372 km/s it is also the velocity dependence of Borovicka et al. (2020), type 7
    for v in [v for v in SPEEDS if v < 25372.0]:
        for mass in MASSES:

            ratio = luminousEfficiency(7, 0.0, v, mass)/luminousEfficiency(7, 0.0, 15000.0, mass)

            tau = luminousEfficiency(VELOCITY_TYPE, 4.0, v, mass)
            assert tau == pytest.approx(0.04*ratio, rel=1e-12)



def testVelocityOnlyHasNoMassTerm():
    """ The efficiency does not depend on the mass or the initial velocity. """

    tau_ref = luminousEfficiency(VELOCITY_TYPE, 4.0, 13000.0, 1.0)

    for mass in MASSES:
        assert luminousEfficiency(VELOCITY_TYPE, 4.0, 13000.0, mass) == tau_ref

    assert luminousEfficiency(VELOCITY_TYPE, 4.0, 13000.0, 1.0, 15000.0) == tau_ref



def testVelocityModelInCalcMass():
    """ Check the type 9 normalization and velocity dependence across a light curve. """

    assert LUM_EFF_MODELS['rc2001_velocity'] == VELOCITY_TYPE

    # Integrate a zero magnitude light curve with one second between samples
    time = np.arange(3.0)
    mag_abs = np.zeros_like(time)
    velocity = np.array([30000.0, 18000.0, 15000.0])
    tau = np.array([luminousEfficiency(9, 4.0, v, 1.0) for v in velocity])
    rate = 2*1500.0/(tau*velocity**2)
    expected = (rate[0] + 2*rate[1] + rate[2])/2

    for model in [VELOCITY_TYPE, 'rc2001_velocity']:
        mass = calcMass(time, mag_abs, velocity, tau=model, P_0m=1500.0, lum_eff=4.0)
        assert mass == pytest.approx(expected, rel=1e-12)

        mass_default = calcMass(time, mag_abs, velocity, tau=model, P_0m=1500.0)
        assert mass_default == pytest.approx(expected*4.0/0.7, rel=1e-12)



if __name__ == "__main__":

    sys.exit(pytest.main([__file__, "-q"]))
