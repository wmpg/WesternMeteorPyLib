""" Tests that the input boxes of the MetSim GUI keep the loaded model exactly: values which were not edited
are not rounded to the shown digits, small values are shown, and a disruption erosion coefficient which
differs from the erosion coefficient is kept.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_GUIInputBoxes.py -v
"""

from __future__ import print_function, division, absolute_import

import os

import matplotlib
matplotlib.use('Agg')
import pytest

from wmpl.Utils.Tests.OptionalModules import missingModuleReason

# The GUI needs PyQt5
PYQT5_MISSING = missingModuleReason('PyQt5.QtWidgets')
if PYQT5_MISSING is not None:
    pytest.skip(PYQT5_MISSING, allow_module_level=True)

import wmpl.MetSim.GUI as GUI
from wmpl.MetSim.GUI import loadConstants
from wmpl.MetSim.Tests.ExampleGUI import qtApp, openGUI, saveModel
from wmpl.Utils.Physics import GAMMA_A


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

    gui = openGUI(str(tmp_path), saveModel(str(tmp_path), model_values))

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

    gui = openGUI(str(tmp_path), saveModel(str(tmp_path), MODEL_VALUES))
    checkModel(gui.const, MODEL_VALUES)

    for _ in range(3):
        gui.updateInputBoxes()
        gui.readInputBoxes()

    checkModel(gui.const, MODEL_VALUES)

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

    gui = openGUI(str(tmp_path), saveModel(str(tmp_path), MODEL_VALUES))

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



def testGammaAMenu(qtApp, tmp_path):
    """ The menu sets the product of the drag coefficient and the shape factor for faint meteors and fireballs,
        and only a custom value can be typed. The edits in the other boxes are kept.
    """

    gui = openGUI(str(tmp_path))

    # A new fit has the value for faint meteors
    assert gui.gammaAComboBox.currentText() == "Faint meteors"
    assert (gui.const.gamma, gui.const.shape_factor) == (1.0, 1.21)
    assert not gui.inputGammaA.isEnabled()

    # The value for fireballs is only in the shape factor
    gui.inputVelInit.setText("15.5")
    gui.gammaAComboBox.setCurrentIndex(gui.gammaAComboBox.findText("Fireballs"))
    assert gui.inputGammaA.text() == "0.78"
    assert not gui.inputGammaA.isEnabled()
    gui.readInputBoxes()
    assert (gui.const.gamma, gui.const.shape_factor) == (1.0, GAMMA_A)
    assert gui.const.v_init == pytest.approx(15500.0)

    # A custom value starts from the shown one
    gui.gammaAComboBox.setCurrentIndex(gui.gammaAComboBox.findText("Custom"))
    assert gui.inputGammaA.text() == "0.78"
    assert gui.inputGammaA.isEnabled()
    gui.inputGammaA.setText("0.9")
    gui.readInputBoxes()
    assert (gui.const.gamma, gui.const.shape_factor) == (1.0, 0.9)

    # The menu shows the item of the value in the model
    gui.updateInputBoxes()
    assert gui.gammaAComboBox.currentText() == "Custom"
    assert gui.inputGammaA.isEnabled()
    gui.const.shape_factor = GAMMA_A
    gui.updateInputBoxes()
    assert gui.gammaAComboBox.currentText() == "Fireballs"
    assert not gui.inputGammaA.isEnabled()



def testGammaAOfASavedFit(qtApp, tmp_path):
    """ A saved fit with another drag coefficient keeps it and its shape factor until another product is chosen,
        which only changes the shape factor, so the fragments keep their drag relative to the main one.
    """

    gui = openGUI(str(tmp_path), saveModel(str(tmp_path), {'gamma': 0.8, 'shape_factor': 1.21}))

    assert gui.gammaAComboBox.currentText() == "Custom"
    assert gui.inputGammaA.text() == "0.968"
    gui.readInputBoxes()
    assert (gui.const.gamma, gui.const.shape_factor) == (0.8, 1.21)

    gui.gammaAComboBox.setCurrentIndex(gui.gammaAComboBox.findText("Fireballs"))
    gui.readInputBoxes()
    assert gui.const.gamma == 0.8
    assert gui.const.gamma*gui.const.shape_factor == pytest.approx(GAMMA_A, rel=1e-12)

    # Reading and showing the boxes again does not change the model
    shape_factor = gui.const.shape_factor
    gui.updateInputBoxes()
    gui.readInputBoxes()
    assert gui.gammaAComboBox.currentText() == "Fireballs"
    assert (gui.const.gamma, gui.const.shape_factor) == (0.8, shape_factor)



def testLuminousEfficiencyKeepsTheOtherEdits(qtApp, tmp_path):
    """ Leaving the box of the luminous efficiency keeps the values typed in the other boxes, and the mass is
        only rescaled if the efficiency was changed.
    """

    gui = openGUI(str(tmp_path))
    lum_eff = gui.const.lum_eff

    gui.inputMassInit.setText("9.0e-06")
    gui.inputVelInit.setText("66.5")
    gui.inputLumEff.editingFinished.emit()
    assert gui.const.m_init == pytest.approx(9.0e-6)
    assert gui.const.v_init == pytest.approx(66500.0)
    assert float(gui.inputVelInit.text()) == 66.5

    gui.inputLumEff.setText(str(2*lum_eff))
    gui.inputLumEff.editingFinished.emit()
    assert gui.const.lum_eff == pytest.approx(2*lum_eff)
    assert gui.const.m_init == pytest.approx(4.5e-6)
    assert gui.const.v_init == pytest.approx(66500.0)



def testLuminousEfficiencyWithAnUnreadableBox(qtApp, tmp_path, monkeypatch):
    """ The mass is only rescaled once if another box cannot be read, although the message about it takes the
        focus from the box of the luminous efficiency.
    """

    gui = openGUI(str(tmp_path))
    m_init, lum_eff = gui.const.m_init, gui.const.lum_eff

    def leaveBox(msg):
        """ Leave the box of the luminous efficiency, as the message box takes the focus. """

        gui.inputLumEff.editingFinished.emit()

        return GUI.QMessageBox.Ok

    monkeypatch.setattr(GUI.QMessageBox, 'exec_', leaveBox)

    gui.inputRho.setText("")
    gui.inputLumEff.setText(str(2*lum_eff))
    gui.inputLumEff.editingFinished.emit()
    assert gui.const.m_init == pytest.approx(m_init/2)



def testCancelledFragmentationFile(qtApp, tmp_path, monkeypatch):
    """ No fragmentation entry is added if the choice of the new file is cancelled. """

    gui = openGUI(str(tmp_path))
    monkeypatch.setattr(GUI.QFileDialog, 'getSaveFileName', lambda *args, **kwargs: ("", ""))

    gui.addFragmentation("EF")

    assert gui.fragmentation is None
    assert not gui.fragmentationGroup.isChecked()
