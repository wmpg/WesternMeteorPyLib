""" Tests of the luminous efficiency of iron meteoroids, lum_eff_type 10 in luminousEfficiency().

Borovicka et al. (2026), The 2026 iron meteorite fall near Zadzim (Poland) and atmospheric ablation of iron
meteoroids, A&A, arXiv:2611.32268, Eq. 1. The efficiency is given in percent as a function of the velocity in
km/s, in four intervals and without a mass term, for a zero magnitude meteor radiating 1500 W.

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_LuminousEfficiencyIron
"""

from __future__ import print_function, division, absolute_import

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

# Importing the engine compiles the Cython extension through pyximport, if needed
import wmpl.MetSim.MetSimErosion
from wmpl.MetSim.MetSimErosionCyTools import luminousEfficiency
from wmpl.Utils.Physics import LUM_EFF_MODELS, calcMass


# Code of the iron model
IRON_TYPE = 10

# Folder of the MetSim GUI definition
METSIM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



def ironTauPercent(v):
    """ Eq. 1 of Borovicka et al. (2026), written out independently of luminousEfficiency().

    Arguments:
        v: [float] Velocity (km/s).

    Return:
        [float] Luminous efficiency (percent).
    """

    if v < 6:
        return 2.12*(v/6)**6

    if v < 12:
        return 12*(v/12)**2.5

    if v < 20:
        return v

    return 20*(v/20)**0.5



def testIronEquation():
    """ The efficiency follows Eq. 1 in each of its four velocity intervals. """

    for v in [2.0, 4.5, 5.9, 6.5, 9.0, 11.9, 12.5, 15.0, 19.9, 20.5, 30.0, 72.0]:
        tau = luminousEfficiency(IRON_TYPE, 0.7, 1000.0*v, 1.0)
        assert tau == pytest.approx(ironTauPercent(v)/100.0, rel=1e-12)

    # The values given in the paper, 15% at 15 km/s and about 2% at 6 km/s
    assert luminousEfficiency(IRON_TYPE, 0.7, 15000.0, 1.0) == pytest.approx(0.15, rel=1e-12)
    assert luminousEfficiency(IRON_TYPE, 0.7, 6000.0, 1.0) == pytest.approx(0.0212, rel=1e-3)



def testIronIsContinuous():
    """ The four intervals join at 6, 12 and 20 km/s. """

    for v in [6000.0, 12000.0, 20000.0]:
        tau_below = luminousEfficiency(IRON_TYPE, 0.7, v - 1e-6, 1.0)
        tau_above = luminousEfficiency(IRON_TYPE, 0.7, v + 1e-6, 1.0)
        assert tau_below == pytest.approx(tau_above, rel=1e-3)



def testIronHasNoMassTerm():
    """ The efficiency does not depend on the mass, the constant efficiency or the initial velocity. """

    tau_ref = luminousEfficiency(IRON_TYPE, 0.7, 13000.0, 1.0)

    for mass in [1e-6, 1e-3, 10.0, 1e4]:
        assert luminousEfficiency(IRON_TYPE, 0.7, 13000.0, mass) == tau_ref

    assert luminousEfficiency(IRON_TYPE, 5.0, 13000.0, 1.0, 15000.0) == tau_ref



def testLuminousEfficiencyModelIndices():
    """ Check the indices of the velocity and iron models in the GUI. """

    tree = ET.parse(os.path.join(METSIM_DIR, 'GUI.ui'))
    combo = [w for w in tree.iter('widget') if w.get('name') == 'lumEffComboBox'][0]
    items = [item.find('property/string').text for item in combo.findall('item')]

    assert items[9] == "R&C (2001) velocity, tau at 15 km/s"
    assert items[IRON_TYPE] == "Borovicka et al. (2026) irons"



def testIronInCalcMass():
    """ calcMass takes the iron model by its code and by its names, with P_0m = 1500 W. """

    assert LUM_EFF_MODELS['borovicka2026'] == IRON_TYPE
    assert LUM_EFF_MODELS['iron'] == IRON_TYPE

    # A 0 mag meteor at 15 km/s for 1 s, where the efficiency is 15%
    time = np.linspace(0.0, 1.0, 101)
    mag_abs = np.zeros_like(time)
    velocity = np.full_like(time, 15000.0)

    mass_ref = calcMass(time, mag_abs, velocity, tau=0.15, P_0m=1500.0)

    for tau in [IRON_TYPE, np.int64(IRON_TYPE), 'borovicka2026', 'iron']:
        assert calcMass(time, mag_abs, velocity, tau=tau, P_0m=1500.0) == pytest.approx(mass_ref, rel=1e-12)

    # Warn if the model is used with another zero magnitude power
    with pytest.warns(UserWarning):
        calcMass(time, mag_abs, velocity, tau='iron', P_0m=840.0)



if __name__ == "__main__":

    sys.exit(pytest.main([__file__, "-q"]))
