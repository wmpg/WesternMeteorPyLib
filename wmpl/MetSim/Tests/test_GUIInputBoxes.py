""" Tests that the input boxes of the MetSim GUI keep the loaded model exactly: values which were not edited
are not rounded to the shown digits, small values are shown, and a disruption erosion coefficient which
differs from the erosion coefficient is kept.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_GUIInputBoxes.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import shutil

import matplotlib
matplotlib.use('Agg')
import pytest

from wmpl.Utils.Tests.OptionalModules import missingModuleReason

# The GUI needs PyQt5
PYQT5_MISSING = missingModuleReason('PyQt5.QtWidgets')
if PYQT5_MISSING is not None:
    pytest.skip(PYQT5_MISSING, allow_module_level=True)

from PyQt5.QtWidgets import QApplication

from wmpl.MetSim.GUI import MetSimGUI, loadConstants, saveConstants
from wmpl.MetSim.MetSimErosion import Constants


# A solved trajectory shipped with the repository (2019-10-23)
EXAMPLE_PICKLE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), \
    "Dynesty", "examples", "20191023_091225", "20191023_091225_trajectory.pickle")

# Model values which the shown digits of the input boxes round, in the units of the model
MODEL_VALUES = {
    'dt': 0.00512345,
    'P_0m': 935.5,
    'h_init': 180123.456,
    'm_kill': 1.2345e-14,
    'v_kill': 3123.4567,
    'h_kill': 60123.4567,
    'len_kill': -1234.5,
    'rho': 1234.567,
    'rho_grain': 3456.789,
    'm_init': 1.2345678e-7,
    'sigma': 0.0234567e-6,
    'v_init': 23456.789,
    'shape_factor': 1.2345,
    'gamma': 0.98765,
    'zenith_angle': 0.7654321,
    'lum_eff': 0.76543,
    'wake_extension': 201.5,
    'erosion_on': True,
    'erosion_height_start': 102345.678,
    'erosion_coeff': 3.2e-10,
    'erosion_height_change': 90123.456,
    'erosion_coeff_change': 1.23e-11,
    'erosion_mass_index': 2.12345,
    'erosion_mass_min': 1.234567e-11,
    'erosion_mass_max': 4.56789e-9,
    'erosion_rho_change': 3712.3,
    'erosion_sigma_change': 0.0123456e-6,
    'disruption_on': True,
    'compressive_strength': 164.5,
    'disruption_erosion_coeff': 1.7654e-7,
    'disruption_mass_grain_ratio': 0.123456,
    'disruption_mass_index': 2.04567,
    'disruption_mass_min_ratio': 0.0012345,
    'disruption_mass_max_ratio': 0.123456,
    'electron_density_meas_ht': 101234.5,
    'electron_density_meas_q': 1.234567e14,
    'fragmentation_show_individual_lcs': False,
    }



@pytest.fixture(scope='module')
def qtApp():
    """ Make the Qt application which the GUI needs, without a display. """

    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

    return QApplication.instance() or QApplication([])



def openGUI(dir_path, model_values):
    """ Save the given model to a constants file next to the example trajectory and open it in the GUI.

    Arguments:
        dir_path: [str] Directory of the event.
        model_values: [dict] Values of the constants, in the units of the model.

    Return:
        gui: [MetSimGUI object] The GUI with the loaded constants.
    """

    traj_path = os.path.join(dir_path, "event_trajectory.pickle")
    shutil.copy(EXAMPLE_PICKLE, traj_path)

    # Save the constants relative to the ground, so they are loaded unchanged
    const = Constants()
    const.v_rotation = 0.0
    for key in model_values:
        setattr(const, key, model_values[key])

    saveConstants(const, dir_path, "event_sim_fit.json")

    return MetSimGUI(traj_path, const_json_file=os.path.join(dir_path, "event_sim_fit.json"))



def checkModel(const, model_values):
    """ Check that the constants have exactly the given values.

    Arguments:
        const: [Constants object] The constants to check.
        model_values: [dict] The expected values.
    """

    for key in model_values:
        assert getattr(const, key) == model_values[key], key



def testDisruptionErosionCoeffIsKept(qtApp, tmp_path):
    """ A model whose disruption erosion coefficient differs from the erosion coefficient keeps both and the
        checkbox of a different coefficient after disruption checked, with the light curves of individual
        fragments not shown.
    """

    model_values = {'erosion_on': True, 'disruption_on': True, 'erosion_coeff': 0.25e-6, \
        'disruption_erosion_coeff': 0.75e-6, 'fragmentation_show_individual_lcs': False}

    gui = openGUI(str(tmp_path), model_values)

    assert gui.checkBoxDisruptionErosionCoeff.isChecked()
    assert gui.disruption_different_erosion_coeff
    checkModel(gui.const, model_values)

    # Showing and reading the boxes again does not change the model
    gui.updateInputBoxes()
    gui.readInputBoxes()

    assert gui.checkBoxDisruptionErosionCoeff.isChecked()
    checkModel(gui.const, model_values)



def testRoundTripKeepsEveryConstant(qtApp, tmp_path):
    """ Loading a model, showing it in the input boxes, reading them back and saving it keeps every value
        exactly, also those the boxes show rounded, and small values are shown with their digits.
    """

    gui = openGUI(str(tmp_path), MODEL_VALUES)
    checkModel(gui.const, MODEL_VALUES)

    # Settings of the automated fit which the boxes show rounded
    gui.autofit_mag_weight = 0.01234
    gui.autofit_lag_weight_ht_change = 81234.5
    gui.autofit_lag_weights = [0.333, 0.12345]

    for _ in range(3):
        gui.updateInputBoxes()
        gui.readInputBoxes()

    checkModel(gui.const, MODEL_VALUES)
    assert gui.autofit_mag_weight == 0.01234
    assert gui.autofit_lag_weight_ht_change == 81234.5
    assert gui.autofit_lag_weights == [0.333, 0.12345]

    # Small values are shown with their digits, the others as before
    assert gui.inputErosionCoeff.text() == "0.00032"
    assert gui.inputCompressiveStrength.text() == "0.1645"
    assert gui.inputHtInit.text() == "180.123"
    assert gui.inputMassInit.text() == "1.23e-07"

    # The saved file has the loaded values
    gui.saveFitParameters(False)
    const_saved, _ = loadConstants(os.path.join(str(tmp_path), "event_sim_fit.json"))
    checkModel(const_saved, MODEL_VALUES)



def testEditedBoxIsReadAsTyped(qtApp, tmp_path):
    """ An edited input box is read as typed and shown with its digits, while the boxes which were not edited
        keep their exact values.
    """

    gui = openGUI(str(tmp_path), MODEL_VALUES)

    gui.inputErosionCoeff.setText("0.0004321")
    gui.inputCompressiveStrength.setText("0.25")
    gui.inputHtInit.setText("175.5")
    gui.readInputBoxes()

    assert gui.const.erosion_coeff == pytest.approx(4.321e-10, rel=1e-12)
    assert gui.const.compressive_strength == pytest.approx(250.0, rel=1e-12)
    assert gui.const.h_init == pytest.approx(175500.0, rel=1e-12)
    assert gui.inputErosionCoeff.text() == "0.0004321"
    assert gui.inputCompressiveStrength.text() == "0.25"

    # The other values are not changed
    model_values = {key: MODEL_VALUES[key] for key in MODEL_VALUES \
        if key not in ['erosion_coeff', 'compressive_strength', 'h_init']}
    checkModel(gui.const, model_values)
