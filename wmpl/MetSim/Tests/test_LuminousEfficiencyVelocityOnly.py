""" Tests of lum_eff_type 9 in luminousEfficiency(): the velocity function of Revelle & Ceplecha (2001)
without their mass term, scaled so that the efficiency is lum_eff (percent) at 15 km/s.

Run under pytest, or directly:

    python -m wmpl.MetSim.Tests.test_LuminousEfficiencyVelocityOnly
"""

import os
import xml.etree.ElementTree as ET

import pytest

# Importing the engine compiles the Cython extension through pyximport, if needed
import wmpl.MetSim.MetSimErosion  # noqa: F401
from wmpl.MetSim.MetSimErosionCyTools import luminousEfficiency
from wmpl.Utils.Physics import LUM_EFF_MODELS


# Code of the velocity-only model
VELOCITY_TYPE = 9

# Speeds on both branches of the Revelle & Ceplecha (2001) function (m/s)
SPEEDS = [3000.0, 8000.0, 11000.0, 15000.0, 20000.0, 25371.0, 25373.0, 40000.0, 70000.0]

# Masses (kg)
MASSES = [1e-6, 1e-3, 1.0, 650.0]

# Folder of the MetSim GUI definition
METSIM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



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



def testVelocityOnlyInTheGUI():
    """ The GUI lists the type at index 9, and its value at 15 km/s goes in the box of the constant
        efficiency.
    """

    tree = ET.parse(os.path.join(METSIM_DIR, 'GUI.ui'))
    combo = [w for w in tree.iter('widget') if w.get('name') == 'lumEffComboBox'][0]
    items = [item.find('property/string').text for item in combo.findall('item')]

    assert items[VELOCITY_TYPE] == "R&C (2001) velocity, tau at 15 km/s"

    source = open(os.path.join(METSIM_DIR, 'GUI.py')).read()
    assert source.count("self.inputLumEff.setDisabled(self.const.lum_eff_type not in (0, 9))") == 2
    assert "if self.const.lum_eff_type in (0, 9):" in source

    assert LUM_EFF_MODELS['rc2001_velocity'] == VELOCITY_TYPE



if __name__ == "__main__":

    import sys
    sys.exit(pytest.main([__file__, "-q"]))
