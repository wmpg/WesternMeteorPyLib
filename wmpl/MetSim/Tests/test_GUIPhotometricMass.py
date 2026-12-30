""" Tests that the MetSim GUI computes the photometric mass with the chosen luminous efficiency, and rescales the
initial mass when the model is changed.

The GUI methods are called on a stand-in object with the attributes they use, so no window is opened. PyQt5 is
still needed to import the GUI module, and the tests are skipped without it.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_GUIPhotometricMass.py -v
"""

from __future__ import print_function, division, absolute_import

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt5")

from wmpl.MetSim.GUI import MetSimGUI
from wmpl.MetSim.MetSimErosion import Constants
from wmpl.MetSim.MetSimErosionCyTools import luminousEfficiency
from wmpl.Utils.Math import mergeClosePoints
from wmpl.Utils.Physics import calcMass


# Synthetic light curve from one station, 1 s at 100 frames per second
TIME = np.linspace(0, 1, 101)
MAG_ABS = -1 + 4*(TIME - 0.5)**2

# Average velocity (m/s)
V_AVG = 18000.0



def _expectedMass(tau):
    """ Compute the photometric mass of the light curve after the points closer than a frame are averaged, as
        the GUI does.

    Arguments:
        tau: [float or int] Constant luminous efficiency (ratio) or the code of the model.

    Return:
        mass: [float] Photometric mass (kg).
    """

    time_arr, mag_arr = mergeClosePoints(TIME, MAG_ABS, np.median(np.diff(TIME)), method='avg')

    return calcMass(np.array(time_arr), np.array(mag_arr), V_AVG, tau=tau, P_0m=1500.0)



def _standIn(lum_eff_type=0, lum_eff=0.7, with_photometry=True):
    """ Make an object with the attributes that calcPhotometricMass() and updateLumEffType() use.

    Keyword arguments:
        lum_eff_type: [int] Code of the luminous efficiency model. 0 (constant) by default.
        lum_eff: [float] Constant or type 9 reference efficiency (%). 0.7 by default.
        with_photometry: [bool] Give the observation absolute magnitudes. True by default.

    Return:
        gui: [SimpleNamespace] Stand-in for the GUI.
    """

    obs = SimpleNamespace(time_data=TIME, absolute_magnitudes=(MAG_ABS if with_photometry else None), \
        ignore_list=np.zeros(len(TIME), dtype=int))
    traj = SimpleNamespace(observations=[obs], orbit=SimpleNamespace(v_avg=V_AVG, v_avg_norot=V_AVG))

    const = Constants()
    const.lum_eff_type = lum_eff_type
    const.lum_eff = lum_eff
    const.P_0m = 1500.0

    gui = SimpleNamespace(met_obs=None, ecsv_obs=None, lc_data=None, traj=traj, const=const)
    gui.calcPhotometricMass = lambda: MetSimGUI.calcPhotometricMass(gui)
    gui.inputLumEff = SimpleNamespace(setDisabled=lambda disabled: None)
    gui.readInputBoxes = lambda: None
    gui.updateInputBoxes = lambda: None

    return gui



def testThePhotometricMassUsesTheChosenModel():
    """ Check that the photometric mass is computed with the constant luminous efficiency for type 0, and with
        the model of lum_eff_type otherwise.
    """

    # Check the constant luminous efficiency
    _, mass_constant = MetSimGUI.calcPhotometricMass(_standIn(lum_eff_type=0, lum_eff=0.7))
    assert np.isclose(mass_constant, _expectedMass(0.007), rtol=1e-12)

    # Check every model
    for lum_eff_type in range(1, 11):
        _, mass_model = MetSimGUI.calcPhotometricMass(_standIn(lum_eff_type=lum_eff_type))
        assert np.isclose(mass_model, _expectedMass(lum_eff_type), rtol=1e-12), lum_eff_type

    # Check that the models change the mass, RC2001 Type III against Type I
    assert MetSimGUI.calcPhotometricMass(_standIn(lum_eff_type=3))[1] \
        > 5*MetSimGUI.calcPhotometricMass(_standIn(lum_eff_type=1))[1]



def testIgnoredPointsCountForThePhotometricMass():
    """ Check that the photometric mass has the magnitudes of the points which were ignored in the trajectory,
        e.g. those of a saturated flare, but not the ones of a station which was ignored as a whole.
    """

    # Ignore the brightest part of the light curve
    gui = _standIn()
    obs = gui.traj.observations[0]
    obs.ignore_list[30:70] = 1
    assert np.isclose(MetSimGUI.calcPhotometricMass(gui)[1], _expectedMass(0.007), rtol=1e-12)

    # Add a brighter station which the solver ignored
    gui.traj.observations.append(SimpleNamespace(time_data=TIME, absolute_magnitudes=MAG_ABS - 5.0, \
        ignore_list=np.ones(len(TIME), dtype=int)))
    assert np.isclose(MetSimGUI.calcPhotometricMass(gui)[1], _expectedMass(0.007), rtol=1e-12)



def testVelocityModelRescalesTheInitialMass():
    """ Check the mass and input box when switching from constant efficiency to type 9 and then iron. """

    gui = _standIn(lum_eff_type=0, lum_eff=4.0)
    gui.const.m_init = 2*_expectedMass(0.04)
    disabled = []
    gui.inputLumEff.setDisabled = disabled.append

    # Evaluate the type 9 efficiency at the average speed
    gui.lumEffComboBox = SimpleNamespace(currentIndex=lambda: 9)
    MetSimGUI.updateLumEffType(gui)
    expected = _expectedMass(luminousEfficiency(9, 4.0, V_AVG, 1.0))

    assert np.isclose(gui.calcPhotometricMass()[1], expected, rtol=1e-12, atol=0)
    assert np.isclose(gui.const.m_init, 2*expected, rtol=1e-12, atol=0)
    assert not disabled[-1]

    # The iron model gives 18 percent at 18 km/s
    gui.lumEffComboBox = SimpleNamespace(currentIndex=lambda: 10)
    MetSimGUI.updateLumEffType(gui)
    assert np.isclose(gui.const.m_init, 2*_expectedMass(0.18), rtol=1e-12, atol=0)
    assert disabled[-1]



def testChangingTheModelRescalesTheInitialMass():
    """ Check that choosing another model scales the initial mass by the ratio of the photometric masses, so a
        change the user made to it is kept, as with a new constant luminous efficiency.
    """

    # Set the initial mass to twice the photometric mass
    gui = _standIn(lum_eff_type=0)
    mass_constant = MetSimGUI.calcPhotometricMass(gui)[1]
    gui.const.m_init = 2*mass_constant

    # Choose RC2001 Type I
    gui.lumEffComboBox = SimpleNamespace(currentIndex=lambda: 1)
    MetSimGUI.updateLumEffType(gui)

    assert gui.const.lum_eff_type == 1

    mass_rc2001 = MetSimGUI.calcPhotometricMass(gui)[1]
    assert np.isclose(gui.const.m_init, 2*mass_rc2001, rtol=1e-12)
    assert not np.isclose(mass_rc2001, mass_constant, rtol=1e-2)

    # Check that choosing the same model again changes nothing
    m_init = gui.const.m_init
    MetSimGUI.updateLumEffType(gui)

    assert gui.const.m_init == m_init



def testChangingTheModelKeepsAPendingMassEdit():
    """ Check that an initial mass typed in the box but not yet read is rescaled, not discarded.
    """

    gui = _standIn(lum_eff_type=0)
    mass_constant = MetSimGUI.calcPhotometricMass(gui)[1]
    gui.const.m_init = mass_constant

    # Type three times the photometric mass in the box, as readInputBoxes() also reads the type from the combo box
    def readInputBoxes():
        gui.const.m_init = 3*mass_constant
        gui.const.lum_eff_type = gui.lumEffComboBox.currentIndex()

    gui.readInputBoxes = readInputBoxes

    # Choose RC2001 Type I
    gui.lumEffComboBox = SimpleNamespace(currentIndex=lambda: 1)
    MetSimGUI.updateLumEffType(gui)

    assert gui.const.lum_eff_type == 1
    assert np.isclose(gui.const.m_init, 3*MetSimGUI.calcPhotometricMass(gui)[1], rtol=1e-12)



def testChangingTheModelWithoutPhotometryKeepsTheInitialMass():
    """ Check that the initial mass does not change with the model when there is no photometry.
    """

    gui = _standIn(lum_eff_type=0, with_photometry=False)
    m_init = gui.const.m_init

    # Choose Borovicka 2013
    gui.lumEffComboBox = SimpleNamespace(currentIndex=lambda: 4)
    MetSimGUI.updateLumEffType(gui)

    assert gui.const.lum_eff_type == 4
    assert gui.const.m_init == m_init
