""" Tests that the MetSim GUI restores a simulated solution exactly, from the history and from a saved file,
and that the fragmentation file does not round the values of the entries which were not edited.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_GUIHistory.py -v
"""

from __future__ import print_function, division, absolute_import

import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import pytest

from wmpl.Utils.Tests.OptionalModules import missingModuleReason

# The GUI needs PyQt5
PYQT5_MISSING = missingModuleReason('PyQt5.QtWidgets')
if PYQT5_MISSING is not None:
    pytest.skip(PYQT5_MISSING, allow_module_level=True)

from PyQt5.QtWidgets import QFileDialog, QMessageBox

from wmpl.MetSim.GUI import FRAG_ENTRY_INPUTS, FragmentationEntry, changedConstants, copyConstants
from wmpl.MetSim.Tests.ExampleGUI import qtApp, openGUI, saveModel
from wmpl.Utils import AtmosphereDensity


# Model of the example meteor with constants without an input box, with values which the input boxes and the
#   fragmentation file round, and with two of the unsorted entries on the same line
MODEL_VALUES = {
    'dt': 0.01,
    'h_init': 130000.0,
    'h_kill': 90000.0,
    'm_init': 2.3456789e-6,
    'rho': 1234.567,
    'v_init': 66987.654,
    'shape_change_coeff': 0.6,
    'mu': 4e-26,
    'lum_eff_type': 5,
    'erosion_on': True,
    'erosion_height_start': 112345.678,
    'erosion_coeff': 0.1234567e-6,
    'erosion_height_change': 104321.098,
    'erosion_rho_change': 2345.678,
    'disruption_on': True,
    'compressive_strength': 12345.678,
    'disruption_erosion_coeff': 0.7654321e-6,
    'fragmentation_on': True,
    'fragmentation_show_individual_lcs': True,
    'fragmentation_entries': [
        FragmentationEntry("D", 103210.9876, None, 12.345678, None, 0.87654, None, 1.23456e-11, 1.23456e-10, \
            2.12345),
        FragmentationEntry("M", 107654.3219, None, None, 0.0234567e-6, 0.98765, 0.3456789e-6, None, None, \
            None),
        FragmentationEntry("EF", 110123.4567, 2, 23.456789, 0.0123456e-6, 1.23456, 0.4567891e-6, \
            2.34567e-11, 3.45678e-10, 1.98765, name="G"),
        FragmentationEntry("D", 103211.0123, None, 12.345432, None, 0.87612, None, 1.23412e-11, 1.23412e-10, \
            2.12312)]
    }

# Simulated values which are compared
SIMULATED = ['time_arr', 'luminosity_arr', 'luminosity_eroded_arr', 'electron_density_total_arr', \
    'tau_total_arr', 'leading_frag_height_arr', 'leading_frag_length_arr', 'leading_frag_vel_arr', \
    'mass_total_active_arr', 'main_mass_arr', 'main_dyn_press_arr']



def checkSameSimulation(sr, sr_ref):
    """ Check that two simulations have exactly the same results.

    Arguments:
        sr: [SimulationResults object] Results to check.
        sr_ref: [SimulationResults object] Expected results.
    """

    for name in SIMULATED:
        assert np.array_equal(getattr(sr, name), getattr(sr_ref, name)), name



def entryInputs(const):
    """ Take the inputs of the fragmentation entries.

    Arguments:
        const: [Constants object] Constants of the simulation.

    Return:
        [list] A list of the input values for every entry.
    """

    return [[getattr(frag_entry, key) for key in FRAG_ENTRY_INPUTS] for frag_entry in \
        const.fragmentation_entries]



def editFragmentationFile(gui, old, new):
    """ Replace a text in the fragmentation file, as it is done in a text editor.

    Arguments:
        gui: [MetSimGUI object] The GUI.
        old: [str] Text which is in the file.
        new: [str] New text.
    """

    with open(gui.fragmentation.fragmentation_file_path) as f:
        text = f.read()

    assert old in text

    with open(gui.fragmentation.fragmentation_file_path, 'w') as f:
        f.write(text.replace(old, new))



def loadFile(gui, monkeypatch, file_path, answer=QMessageBox.Ok):
    """ Load a saved fit into the running GUI.

    Arguments:
        gui: [MetSimGUI object] The GUI.
        monkeypatch: [MonkeyPatch object] Fixture of pytest.
        file_path: [str] File chosen in the dialog.

    Keyword arguments:
        answer: [int] Button clicked in the message boxes. OK by default.

    Return:
        [list] Texts of the shown message boxes.
    """

    messages = []

    def answerMessage(msg):
        """ Keep the text of the message box instead of showing it. """

        messages.append(msg.text() + " " + msg.informativeText())

        return answer

    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (file_path, ""))
    monkeypatch.setattr(QMessageBox, 'exec_', answerMessage)

    gui.loadFitParametersButton.click()

    return messages



def testRestoredSolutionGivesTheSameSimulation(qtApp, tmp_path):
    """ A solution restored from the window after changing input boxes, checkboxes, constants without an input
        box and the fragmentation file gives exactly the same simulation, and is not added again.
    """

    gui = openGUI(str(tmp_path), saveModel(str(tmp_path), MODEL_VALUES))
    gui.runSimulationGUI()

    sr = gui.simulation_results
    const = copyConstants(gui.const)
    checkboxes = [gui.checkBoxErosion, gui.checkBoxErosionRhoChange, gui.checkBoxErosionAblationCoeffChange, \
        gui.checkBoxDisruption, gui.checkBoxDisruptionErosionCoeff, gui.fragmentationGroup]
    checked = [checkbox.isChecked() for checkbox in checkboxes]

    # The entries were simulated, the values without an input box are used
    assert all([frag_entry.time is not None for frag_entry in gui.const.fragmentation_entries])
    assert const.shape_change_coeff == 0.6

    # Change the model in two steps, the second time without the fragmentation
    editFragmentationFile(gui, "110.123", "108.500")
    gui.inputMassInit.setText("5e-6")
    gui.checkBoxErosionRhoChange.click()
    gui.checkBoxDisruptionErosionCoeff.click()
    gui.inputGrainModel.setCurrentIndex(1)
    gui.lumEffComboBox.setCurrentIndex(0)
    gui.const.shape_change_coeff = 2/3.0
    gui.runSimulationGUI()

    gui.checkBoxErosion.click()
    gui.checkBoxErosionAblationCoeffChange.click()
    gui.checkBoxDisruption.click()
    gui.fragmentationGroup.setChecked(False)
    gui.runSimulationGUI()

    assert len(gui.history) == 3
    assert not np.array_equal(gui.simulation_results.luminosity_arr, sr.luminosity_arr)

    # Restore the first solution
    gui.historyButton.click()
    assert gui.history_window.table.rowCount() == 3

    gui.history_window.table.selectRow(0)
    gui.history_window.restore_button.click()

    checkSameSimulation(gui.simulation_results, sr)
    assert changedConstants(gui.const, const) == []
    assert [checkbox.isChecked() for checkbox in checkboxes] == checked
    assert gui.inputErosionRhoChange.isEnabled() and not gui.inputErosionAblationCoeffChange.isEnabled()

    # Simulate it again
    gui.runSimulationGUI()

    checkSameSimulation(gui.simulation_results, sr)
    assert len(gui.history) == 3
    assert gui.solution is gui.history[0]

    gui.close()



def testHistoryNamesTheChanges(qtApp, tmp_path):
    """ The history has one row for every solution with the changes and the residuals of the plots, and the
        same solution is not added again, also after the options of the plots were changed.
    """

    gui = openGUI(str(tmp_path), saveModel(str(tmp_path), MODEL_VALUES))
    gui.openHistoryWindow(False)

    for _ in range(3):
        gui.runSimulationGUI()

    gui.checkBoxFragmentationShowIndividualLCs.click()
    gui.runSimulationGUI()
    assert len(gui.history) == 1

    gui.inputMassInit.setText("5e-6")
    editFragmentationFile(gui, "110.123", "108.500")
    gui.runSimulationGUI()

    # Stop the simulation above the end of the light curve, and change the ablation coefficient, which the one
    #   after the erosion change follows
    gui.inputHtKill.setText("105")
    gui.inputAblationCoeff.setText("0.03")
    gui.runSimulationGUI()

    assert [solution.changed for solution in gui.history] == ["first simulation", \
        "m_init, fragmentation_entries", "h_kill, sigma"]
    assert gui.history_window.table.rowCount() == 3
    assert gui.history_window.table.item(1, 1).text() == "5.00x10^-6"

    # The residuals are those of the plotted points
    residuals = [points.get_offsets()[:, 0] for points in gui.lagPlot.canvas.figure.axes[1].collections]
    residuals = np.concatenate([res for res in residuals if len(res) > 1])
    rms_len, n_compared, n_points = gui.solution.rms_len
    assert n_compared == n_points == len(residuals)
    assert rms_len == pytest.approx(np.sqrt(np.mean(residuals**2)))

    # The points below the end of the simulation are not compared
    height_data, mag_data = gui.fitInputData()[:, :2].T
    height_data = height_data[np.isfinite(mag_data)]
    assert gui.solution.rms_mag[1:] == (np.sum(height_data > \
        np.min(gui.simulation_results.leading_frag_height_arr)), len(height_data))
    assert gui.solution.rms_mag[1] < gui.solution.rms_mag[2]

    gui.close()



def testFragmentsAreNotRoundedByTheFile(qtApp, tmp_path, monkeypatch):
    """ The entries keep their exact values when the fragmentation file is read again, unless their line was
        edited, which is then read as typed.
    """

    gui = openGUI(str(tmp_path), saveModel(str(tmp_path), MODEL_VALUES))

    # The same entries sorted by height
    entries = [entryInputs(gui.const)[i] for i in (2, 1, 3, 0)]

    gui.runSimulationGUI()
    assert entryInputs(gui.const) == entries

    gui.runSimulationGUI()
    assert entryInputs(gui.const) == entries

    # Edit the height of one entry, and load the file with the button
    editFragmentationFile(gui, "107.654", "106.5")
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', \
        lambda *args: (gui.fragmentation.fragmentation_file_path, ""))
    gui.loadFragmentationFileButton.click()
    gui.runSimulationGUI()

    frag_type, height, _, _, sigma, gamma, erosion_coeff = entryInputs(gui.const)[1][:7]
    assert frag_type == "M"
    assert [height, sigma, gamma, erosion_coeff] == pytest.approx([106500.0, 0.0235e-6, 0.99, 0.3457e-6], \
        rel=1e-12)
    assert [entryInputs(gui.const)[i] for i in (0, 2, 3)] == [entries[i] for i in (0, 2, 3)]

    # Remove one of the two entries with the same line
    with open(gui.fragmentation.fragmentation_file_path) as f:
        lines = f.read().splitlines()

    lines.remove([line for line in lines if line.strip().startswith("D,")][1])
    with open(gui.fragmentation.fragmentation_file_path, 'w') as f:
        f.write("\n".join(lines))

    gui.runSimulationGUI()
    assert [entryInputs(gui.const)[i] for i in (0, 2)] == [entries[i] for i in (0, 2)]
    assert len(gui.const.fragmentation_entries) == 3

    gui.close()



def testShowingThePreviousResultsDoesNotChangeTheModel(qtApp, tmp_path):
    """ Holding the button shows the input boxes and the checkboxes of the previous simulation, and releasing
        it returns to the current model and to the values which were typed and not simulated yet.
    """

    gui = openGUI(str(tmp_path))
    gui.runSimulationGUI()
    m_init = gui.const.m_init

    gui.checkBoxErosion.click()
    gui.inputLumEff.setText("1.4")
    gui.inputLumEff.editingFinished.emit()
    gui.inputErosionMassMin.setText("3e-11")
    gui.inputErosionMassMax.setText("7e-9")
    gui.runSimulationGUI()

    const = copyConstants(gui.const)
    luminosity = gui.simulation_results.luminosity_arr
    gui.inputVelInit.setText("66.5")

    # Hold the button
    gui.showPreviousButton.setDown(True)
    gui.showPreviousButton.pressed.emit()

    assert not gui.checkBoxErosion.isChecked()
    assert gui.const.m_init == m_init
    assert gui.inputErosionMassMin.text() == "1.00e-11"
    assert gui.inputLumEff.text() == "0.70"

    # Release it
    gui.showPreviousButton.setDown(False)
    gui.showPreviousButton.released.emit()

    assert gui.checkBoxErosion.isChecked()
    assert gui.inputErosionMassMin.isEnabled()
    assert gui.inputErosionMassMin.text() == "3.00e-11"
    assert gui.const.v_init == 66500.0
    assert changedConstants(gui.const, const) == ['v_init']
    assert gui.simulation_results.luminosity_arr is luminosity

    gui.close()



@pytest.mark.parametrize('older_file', [False, True])
def testLoadedFileEqualsStartingWithIt(qtApp, tmp_path, monkeypatch, older_file):
    """ Loading a saved fit into the running GUI gives the same model and simulation as starting the GUI with
        it, also if it was saved before the newer constants were added. The fits are loaded in both orders, so
        nothing of the other one stays.
    """

    dir_paths = [str(tmp_path/name) for name in ('files', 'started', 'loaded')]
    for dir_path in dir_paths:
        os.mkdir(dir_path)

    const_json_file = saveModel(dir_paths[0], MODEL_VALUES)

    if older_file:
        with open(const_json_file) as f:
            const_json = json.load(f)

        for key in ['atm_density_model', 'atm_table_ht', 'atm_table_log10_rho', 'atm_density_info', \
            'v_rotation', 'shape_change_coeff', 'erosion_rho_change', 'erosion_sigma_change', \
            'erosion_grain_distribution', 'fit_lag_time_offset', 'lag_time_offset', 'wake_psf_weights']:

            del const_json[key]

        for frag_entry in const_json['fragmentation_entries']:
            del frag_entry['upward_only'], frag_entry['name'], frag_entry['parent']

        with open(const_json_file, 'w') as f:
            json.dump(const_json, f)


    # Start with the file
    gui_started = openGUI(dir_paths[1], const_json_file)
    gui_started.runSimulationGUI()

    # Start without it, change the model and load the file
    gui = openGUI(dir_paths[2])
    gui.checkBoxErosion.click()
    gui.checkBoxErosionAblationCoeffChange.click()
    gui.inputErosionAblationCoeffChange.setText("0.1")
    gui.runSimulationGUI()
    sr_other = gui.simulation_results
    messages = loadFile(gui, monkeypatch, const_json_file)

    checkSameSimulation(gui.simulation_results, gui_started.simulation_results)
    assert changedConstants(gui.const, gui_started.const) == []
    assert gui.const.dens_co == pytest.approx(gui_started.const.dens_co, rel=0, abs=0)
    assert gui.erosion_different_rho == gui_started.erosion_different_rho == (not older_file)
    assert not gui.erosion_different_sigma
    assert os.path.isfile(os.path.join(dir_paths[2], "metsim_fragmentation.txt"))
    assert gui.history[1].changed == "loaded event_sim_fit.json"

    # The older settings are reported
    assert len(messages) == 1
    assert "does not say for which event" in messages[0]
    assert ("polynomial" in messages[0]) == older_file
    assert ("rotation of the Earth" in messages[0]) == older_file

    # Save the loaded fit and load it after restoring the other solution
    gui.saveFitParameters(False)
    gui.restoreSolution(gui.history[0])
    gui.saveFitParameters(False, suffix="_other")
    checkSameSimulation(gui.simulation_results, sr_other)

    loadFile(gui, monkeypatch, os.path.join(dir_paths[2], "event_sim_fit.json"))
    checkSameSimulation(gui.simulation_results, gui_started.simulation_results)

    # Load the other solution, which has no fragmentation
    loadFile(gui, monkeypatch, os.path.join(dir_paths[2], "event_sim_fit_other.json"))
    checkSameSimulation(gui.simulation_results, sr_other)
    assert gui.fragmentation is None
    assert len(gui.history) == 2

    gui.close()
    gui_started.close()



def testUnsuitableFilesAreReported(qtApp, tmp_path, monkeypatch):
    """ A fit of this event is loaded without a question, one of another event only after it was confirmed,
        and a file which is not a fit is not loaded.
    """

    gui = openGUI(str(tmp_path))
    gui.runSimulationGUI()
    gui.saveFitParameters(False)
    const = copyConstants(gui.const)

    with open(str(tmp_path/"event_sim_fit.json")) as f:
        const_json = json.load(f)

    # The same event and settings
    gui.inputMassInit.setText("5e-6")
    assert loadFile(gui, monkeypatch, str(tmp_path/"event_sim_fit.json")) == []
    assert changedConstants(gui.const, const) == []

    # Another event one day later, and another atmosphere model
    const_json['m_init'] = 7e-6
    const_json['atm_density_info']['jd'] += 1
    const_json['atm_density_info']['model'] = "MSIS X"
    with open(str(tmp_path/"other.json"), 'w') as f:
        json.dump(const_json, f)

    messages = loadFile(gui, monkeypatch, str(tmp_path/"other.json"), answer=QMessageBox.Cancel)
    assert "atmosphere is of 2019-10-24 09:12:25 UTC and the one used now is of "\
        "2019-10-23 09:12:25" in messages[0]
    assert "MSIS X" in messages[0]
    assert changedConstants(gui.const, const) == []

    loadFile(gui, monkeypatch, str(tmp_path/"other.json"))
    assert changedConstants(gui.const, const) == ['m_init']
    assert gui.const.atm_density_info == const.atm_density_info

    # Files which are not a fit
    for text in ["not JSON", "[1, 2]", '{"a": 1}']:

        with open(str(tmp_path/"wrong.json"), 'w') as f:
            f.write(text)

        messages = loadFile(gui, monkeypatch, str(tmp_path/"wrong.json"))
        assert "wrong.json is not a file with fit parameters" in messages[0]
        assert gui.const.m_init == 7e-6

    gui.close()



def testUnreadableValueWhileShowingThePreviousResults(qtApp, tmp_path, monkeypatch):
    """ The current results stay if a box cannot be read when the button is pressed, as the message about it
        releases the button. The solutions in the history are not changed by the next run.
    """

    gui = openGUI(str(tmp_path))
    gui.runSimulationGUI()
    gui.inputMassInit.setText("3e-6")
    gui.runSimulationGUI()
    masses = [solution.state['const'].m_init for solution in gui.history]

    def releaseButton(msg):
        """ Release the button, as the message box takes the focus from it. """

        gui.showPreviousButton.setDown(False)
        gui.showPreviousButton.released.emit()

        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, 'exec_', releaseButton)

    gui.inputHtKill.setText("")
    gui.inputVelInit.setText("66.5")
    gui.showPreviousButton.setDown(True)
    gui.showPreviousButton.pressed.emit()

    assert gui.state_kept is None
    assert gui.const.m_init == 3e-6
    assert float(gui.inputVelInit.text()) == 66.5

    gui.updateInputBoxes()
    gui.inputMassInit.setText("9e-6")
    gui.runSimulationGUI()

    assert gui.simulation_results.const.m_init == gui.const.m_init == 9e-6
    assert [solution.state['const'].m_init for solution in gui.history] == masses + [9e-6]

    gui.close()



def testLoadingWarnsAboutLostFragments(qtApp, tmp_path, monkeypatch):
    """ It is asked before a fit replaces entries of the fragmentation file which were not simulated in this
        session, but not if they are in the history.
    """

    const_json_file = saveModel(str(tmp_path), MODEL_VALUES)
    gui = openGUI(str(tmp_path), const_json_file)
    gui.runSimulationGUI()
    gui.saveFitParameters(False, suffix="_saved")
    saved_file = os.path.join(str(tmp_path), "event_sim_fit_saved.json")

    # Nothing is lost if the file has the entries of the fit
    assert loadFile(gui, monkeypatch, saved_file) == []

    # Edit an entry and do not simulate it
    editFragmentationFile(gui, "12.346", "12.999")
    messages = loadFile(gui, monkeypatch, saved_file, answer=QMessageBox.Cancel)
    assert len(messages) == 1
    assert "The fragmentation entries in metsim_fragmentation.txt (4) differ" in messages[0]

    with open(gui.fragmentation.fragmentation_file_path) as f:
        assert "12.999" in f.read()

    # After it is simulated, it can be restored from the history
    gui.runSimulationGUI()
    assert loadFile(gui, monkeypatch, saved_file) == []
    gui.close()

    # Entries of an earlier session, with the GUI started without them
    gui = openGUI(str(tmp_path))
    gui.runSimulationGUI()
    assert loadFile(gui, monkeypatch, saved_file) == []

    editFragmentationFile(gui, "12.346", "12.999")
    gui.close()
    gui = openGUI(str(tmp_path))
    gui.runSimulationGUI()
    messages = loadFile(gui, monkeypatch, saved_file, answer=QMessageBox.Cancel)
    assert "They will be replaced and lost" in messages[0]

    gui.close()



def testFitWithTheFragmentationOnWithoutEntries(qtApp, tmp_path, monkeypatch):
    """ A fit saved with the fragmentation turned on, but without entries, is loaded and simulated. """

    const_json_file = saveModel(str(tmp_path), {'m_init': 2e-6, 'fragmentation_on': True})

    gui = openGUI(str(tmp_path))
    gui.runSimulationGUI()
    loadFile(gui, monkeypatch, const_json_file)

    assert gui.simulation_results.const.m_init == gui.const.m_init == 2e-6
    assert len(gui.history) == 2
    assert not gui.fragmentationGroup.isChecked()

    gui.close()



def testMagnitudeErrorOfTheSamplingIsNotLoaded(qtApp, tmp_path, monkeypatch):
    """ The error of the magnitudes in a fit saved by the nested sampling is removed, as the GUI does not use
        it and would write it to the fits which are saved later.
    """

    dir_paths = [str(tmp_path/name) for name in ('files', 'started', 'loaded')]
    for dir_path in dir_paths:
        os.mkdir(dir_path)

    const_json_file = saveModel(dir_paths[0], MODEL_VALUES)
    with open(const_json_file) as f:
        const_json = json.load(f)

    const_json['mag_offset'] = 0.3
    with open(const_json_file, 'w') as f:
        json.dump(const_json, f)

    # Start with the file and load it into the running GUI
    gui_started = openGUI(dir_paths[1], const_json_file)
    gui = openGUI(dir_paths[2])
    loadFile(gui, monkeypatch, const_json_file)

    assert gui.const.m_init == gui_started.const.m_init
    assert not hasattr(gui_started.const, 'mag_offset')
    assert not hasattr(gui.const, 'mag_offset')



def testOtherSolarActivityIsReported(qtApp, tmp_path, monkeypatch):
    """ It is asked before a fit of the same event is loaded if it was made with another solar activity, and
        not if the time of the atmosphere was given on the command line both times.
    """

    gui = openGUI(str(tmp_path))
    gui.runSimulationGUI()
    gui.saveFitParameters(False)
    file_path = str(tmp_path/"event_sim_fit.json")

    with open(file_path) as f:
        const_json = json.load(f)

    const_json['atm_density_info']['f107'] += 80
    with open(str(tmp_path/"active.json"), 'w') as f:
        json.dump(const_json, f)

    messages = loadFile(gui, monkeypatch, str(tmp_path/"active.json"), answer=QMessageBox.Cancel)
    assert len(messages) == 1
    assert "another solar and geomagnetic activity" in messages[0]
    gui.close()

    # The atmosphere of another day for this event
    monkeypatch.setattr(AtmosphereDensity, 'MSIS_JD', 2458779.0)
    gui = openGUI(str(tmp_path))
    gui.runSimulationGUI()
    assert "probably of another event" in loadFile(gui, monkeypatch, file_path, \
        answer=QMessageBox.Cancel)[0]

    gui.saveFitParameters(False)
    assert loadFile(gui, monkeypatch, file_path) == []

    gui.close()



def testFragmentLightCurvesWithTheFragmentationTurnedOff(qtApp, tmp_path):
    """ A shorter simulation without the fragmentation works while the individual light curves are on, as the
        entries still have the outputs of the last simulation.
    """

    gui = openGUI(str(tmp_path), saveModel(str(tmp_path), MODEL_VALUES))
    gui.runSimulationGUI()
    n_solutions = len(gui.history)

    gui.fragmentationGroup.setChecked(False)
    gui.inputHtKill.setText("108")
    gui.runSimulationGUI()

    assert gui.const.fragmentation_show_individual_lcs
    assert not gui.const.fragmentation_on
    assert len(gui.history) == n_solutions + 1

    gui.close()
