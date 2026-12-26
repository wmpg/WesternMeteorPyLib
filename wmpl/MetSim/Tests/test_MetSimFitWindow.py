""" Tests of the window of the MetSim GUI in which chosen parameters are fitted, with a simulated meteor whose
parameters are known.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimFitWindow.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use('Agg')
import pytest

from wmpl.Utils.Tests.OptionalModules import missingModuleReason

# The GUI needs PyQt5
PYQT5_MISSING = missingModuleReason('PyQt5.QtWidgets')
if PYQT5_MISSING is not None:
    pytest.skip(PYQT5_MISSING, allow_module_level=True)

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QApplication, QMessageBox

from wmpl.Dynesty.FitProblem import simulationDifferences
from wmpl.Dynesty.Observations import ObservationData
from wmpl.Dynesty.QuickFit import endFitPool, makeFitPool, parameterLimits
from wmpl.Dynesty.Tests.SimulatedMeteors import FAINT, FAINT_START, observeMeteor
from wmpl.Dynesty.Tests.test_DynestyUSG import makeEvent
from wmpl.MetSim.FitWidgets import COLUMN_MAX, COLUMN_MIN, COLUMN_RESULT, COLUMN_VALUE, \
    EDITABLE_COLOR, RED_COLOR, WRONG_COLOR
from wmpl.MetSim.FitWindow import STATION_FPS, STATION_LUM
from wmpl.MetSim.GUI import FragmentationEntry, MetSimGUI, changedConstants, copyConstants
from wmpl.MetSim.Tests.ExampleGUI import openGUI, qtApp, saveModel
from wmpl.Utils.Misc import readNumber


# Entries without an effect on the light, so that the values of the meteor are still the true ones
ENTRIES = [FragmentationEntry("D", 83000.0, None, 0.01, None, None, None, 1e-11, 1e-10, 2.0), \
    FragmentationEntry("EF", 87000.0, 1, 0.02, 0.02e-6, 1.0, 0.1e-6, 1e-11, 1e-10, 2.0)]

# Time step with which one simulation takes about a second (s)
SLOW_STEP = "2e-5"



@pytest.fixture(scope='module')
def fitPool():
    """ Start the processes which are used by the windows of all tests. """

    pool = makeFitPool(2)
    yield pool
    endFitPool(pool)



def openFit(dir_path, start=None, true_values=None):
    """ Open the GUI with the manual fit of a simulated meteor, and the fit window.

    Arguments:
        dir_path: [str] Directory for the files.

    Keyword arguments:
        start: [dict] Constants which are different in the manual fit. The mass and the speed of FAINT_START
            by default.
        true_values: [dict] Values of the meteor which are different from the ones of FAINT. None by default.

    Return:
        gui, window: [tuple] The GUI and its fit window, without processes.
    """

    values = dict(FAINT, **(true_values or {}))
    start = FAINT_START if start is None else start
    gui = openGUI(dir_path, saveModel(dir_path, dict(values, **start)))

    # Observe the meteor in the atmosphere of the GUI
    const = copyConstants(gui.const)
    for name in start:
        if name in values:
            setattr(const, name, values[name])

    light_curves, lengths, gui.traj.rbeg_ele = observeMeteor(const, 5.0)
    gui.visiblePoints = lambda: (light_curves, lengths)

    gui.runSimulationGUI()
    gui.openFitWindow(None)
    gui.fit_window.cores_box.setValue(2)

    return gui, gui.fit_window



@pytest.fixture
def fitWindow(qtApp, tmp_path, fitPool):
    """ Open the fit window with the processes of all tests, and close it after the test. """

    gui, window = openFit(str(tmp_path))
    window.pool, window.pool_size = fitPool, 2

    yield window

    # Keep the processes for the other tests
    if window.pool is fitPool:
        window.pool = None
    gui.close()



def waitUntil(condition, timeout=60.0):
    """ Run the events of the windows until a condition is met.

    Arguments:
        condition: [function] Function without arguments, which returns True when it is met.

    Keyword arguments:
        timeout: [float] Longest time (s). 60 by default.
    """

    time_start = time.time()
    while not condition():
        QApplication.processEvents()
        time.sleep(0.005)
        assert time.time() - time_start < timeout, "the condition was not met in time"



def runFit(window, button=None):
    """ Click a button which starts a fit and wait for its end.

    Arguments:
        window: [FitWindow object] The window.

    Keyword arguments:
        button: [QPushButton] The button, the one of a new fit by default.
    """

    (button or window.fit_button).click()
    assert window.fit_thread is not None, window.message_label.text()
    waitUntil(lambda: window.fit_thread is None)



def tick(window, name, chosen=True):
    """ Click the checkbox of a parameter or of a group.

    Arguments:
        window: [FitWindow object] The window.
        name: [str] Name of the parameter or of the group.

    Keyword arguments:
        chosen: [bool] New state of the checkbox. True by default.
    """

    item = window.groups[name] if name in window.groups else window.parameters[name].item
    item.setCheckState(0, Qt.Checked if chosen else Qt.Unchecked)



def chosenNames(window):
    """ Take the names of the parameters which are ticked.

    Arguments:
        window: [FitWindow object] The window.

    Return:
        [set of str] The names.
    """

    return set([parameter.name for parameter in window.chosenParameters()])



def candidateLines(gui):
    """ Count the plots of the GUI which show the result of the fit.

    Arguments:
        gui: [MetSimGUI object] The GUI.

    Return:
        [int] Number of the plots of the magnitude, the velocity and the lag.
    """

    return sum([line.get_label() == "Fit, not accepted" for plot in (gui.magnitudePlot, gui.velocityPlot, \
        gui.lagPlot) for axes in plot.canvas.figure.axes for line in axes.get_lines()])



def runningProcesses(pids):
    """ Find the processes which are still running.

    Arguments:
        pids: [list of int] Process IDs.

    Return:
        [list of int] The ones which are running.
    """

    running = []
    for pid in pids:
        try:
            os.kill(pid, 0)
            running.append(pid)
        except OSError:
            pass

    return running



def testChooseParameters(qtApp, tmp_path):
    """ Check that single parameters, groups and one fragment can be chosen, and that the table shows the
        values and the ranges in the units of the GUI.
    """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, erosion_on=True, disruption_on=True, \
        fragmentation_on=True, fragmentation_entries=ENTRIES))

    # The entries are sorted from the highest one, and the mass and the speed are chosen at first
    assert list(window.groups) == ['Main', 'Erosion', 'Disruption', 'EF0', 'D0']
    assert window.groups['EF0'].text(0) == "EF0, 87.0 km"
    assert set(window.parameters) == set(parameterLimits(gui.const))
    assert chosenNames(window) == set(['m_init', 'v_init'])

    row = window.parameters['v_init'].item
    assert row.text(COLUMN_VALUE) == gui.inputVelInit.text() == "30.300"
    assert float(row.text(COLUMN_MIN)) < 30.0 < 30.5 < float(row.text(COLUMN_MAX))
    assert window.parameters['height_D0'].item.text(COLUMN_VALUE) == "83.000"
    assert window.parameters['sigma'].item.text(COLUMN_VALUE) == gui.inputAblationCoeff.text()

    # A group ticks its parameters, but not the ones which are equal to another one
    tick(window, 'Main', chosen=False)
    assert chosenNames(window) == set()
    assert window.count_label.text() == "0 parameters chosen"
    tick(window, 'Erosion')
    erosion = set([name for name, parameter in window.parameters.items() if parameter.group == 'Erosion'])
    equal = set([name for name in erosion if window.parameters[name].tied_name in window.parameters])
    assert equal == set(['erosion_coeff_change'])
    assert chosenNames(window) == erosion - equal
    assert window.groups['Erosion'].checkState(0) == Qt.Checked
    tick(window, 'erosion_coeff', chosen=False)
    assert window.groups['Erosion'].checkState(0) == Qt.PartiallyChecked

    # Only one fragment
    assert not window.fragment_button.isEnabled()
    window.tree.setCurrentItem(window.parameters['height_D0'].item)
    window.groups['D0'].setExpanded(False)
    window.fragment_button.click()
    assert window.groups['D0'].isExpanded()
    assert chosenNames(window) == set([name + '_D0' for name in ('height', 'mass_percent', 'grain_mass_min', \
        'grain_mass_max', 'mass_index')])

    window.mass_speed_button.click()
    assert chosenNames(window) == set(['m_init', 'v_init'])

    # The choice is kept after a simulation, and the new value is shown
    tick(window, 'height_D0')
    window.parameters['m_init'].item.setText(COLUMN_MIN, "1e-6")
    gui.inputMassInit.setText("4e-5")
    gui.runSimulationGUI()
    assert window.parameters['m_init'].item.text(COLUMN_VALUE) == "4.000x10^-5"
    assert window.parameters['m_init'].limits()[0] == 1e-6
    assert chosenNames(window) == set(['m_init', 'v_init', 'height_D0'])

    gui.close()



@pytest.mark.parametrize('name, column, text, message', [
    ('m_init', COLUMN_MIN, "small", "The lowest value of Mass is not a number: small"),
    ('m_init', COLUMN_MIN, "-1", "The lowest value of Mass is not possible: -1"),
    ('m_init', COLUMN_MIN, "1e-3", "The lowest value of Mass, 0.001, is not below the highest one"),
    ('v_init', COLUMN_MAX, "30.1", "to 30.1 does not include the value now, 30.3"),
    ('v_init', COLUMN_MAX, "nan", "The highest value of Speed")])
def testWrongRanges(fitWindow, name, column, text, message):
    """ Check that a range which cannot be used is marked, that the reason is given, and that no fit is
        started with it.
    """

    row = fitWindow.parameters[name].item
    default_text = row.text(column)
    row.setText(column, text)
    assert message in fitWindow.message_label.text()
    assert row.background(column).color() == QColor(WRONG_COLOR)

    fitWindow.fit_button.click()
    assert fitWindow.fit_thread is None
    assert message in fitWindow.message_label.text()

    # The default range comes back when the text is deleted
    row = fitWindow.parameters[name].item
    row.setText(column, "")
    assert row.text(column) == default_text
    assert row.background(column).color() == QColor(EDITABLE_COLOR)
    assert fitWindow.message_label.text() == ""



def testOptions(fitWindow):
    """ Check that the chosen data, stations, heights and frame rates are used, and that wrong ones are
        refused.
    """

    window, gui = fitWindow, fitWindow.gui
    light_curves, _ = gui.fitPoints()
    keys = [points.key() for points in light_curves]
    lowest_box, highest_box = [height_box for _, height_box in window.height_boxes]

    # The defaults are left to the fit
    assert window.readData() == {'fit_data': ('lum', 'lag'), 'frame_rates': {}}
    assert window.readParameters() == {'fit_params': ['m_init', 'v_init'], 'ranges': {}}
    assert [window.station_table.item(row, STATION_FPS).text() for row in range(2)] == ["25", "25"]

    # Choose something else
    window.lag_checkbox.setChecked(False)
    lowest_box.setText("85.5")
    window.station_table.item(1, STATION_FPS).setText("50")
    window.parameters['v_init'].item.setText(COLUMN_MAX, "31")
    options = window.readData()
    assert (options['fit_data'], options['height_window']) == (('lum', ), [85500.0, np.inf])
    assert options['frame_rates'] == {keys[1]: 50.0}
    assert window.readParameters()['ranges'] == {'v_init': (window.parameters['v_init'].defaults[0], \
        31000.0, 'uniform')}

    # The computed frame rate comes back when the typed one is deleted
    window.station_table.item(1, STATION_FPS).setText("")
    assert window.station_table.item(1, STATION_FPS).text() == "25"

    def _checkRefused(message):
        window.fit_button.click()
        assert window.fit_thread is None
        assert message in window.message_label.text()


    window.station_table.item(0, STATION_FPS).setText("0")
    _checkRefused("The frame rate of the station XX0001 is not a number above zero: 0")
    window.station_table.item(0, STATION_FPS).setText("")

    highest_box.setText("80")
    _checkRefused("The lowest height of the fitted points is not below the highest one")
    highest_box.setText("high")
    _checkRefused("The highest height is not a number: high")
    highest_box.setText("")

    window.lum_checkbox.setChecked(False)
    _checkRefused("Choose the light curve, the lag or both")
    window.lum_checkbox.setChecked(True)

    window.chooseOnly([])
    _checkRefused("Choose at least one parameter")
    window.chooseOnly(['m_init'])

    # A station which is not used in the fits of the GUI is not fitted
    lowest_box.setText("")
    window.station_table.item(0, STATION_LUM).setCheckState(Qt.Unchecked)
    assert gui.fit_stations_off == set([('lum', ) + keys[0]])
    assert window.station_table.item(0, STATION_LUM).checkState() == Qt.Unchecked
    assert window.station_table.item(0, STATION_FPS).text() == ""
    runFit(window)
    assert set(window.start_problem.obs.stations_lum) == set([key[1] for key in keys[1:]])
    assert window.fit_result.rms_lag is None



def testFitAcceptAndRevert(fitWindow):
    """ Check that a result is only shown until it is accepted, that the GUI then simulates exactly the same
        meteor as the fit, and that the solution from before the fit comes back.
    """

    window, gui = fitWindow, fitWindow.gui
    const_start, sim_start = copyConstants(gui.const), gui.simulation_results
    assert not (window.accept_button.isEnabled() or window.revert_button.isEnabled())

    runFit(window)
    result, sim_fit = window.fit_result, window.candidate_sim
    assert (result.status, result.improved) == ('finished', True)
    assert result.message in window.message_label.text()
    assert window.comparison_label.text() == "{:d} simulations. RMS of the magnitudes {:.3f} -> {:.3f} " \
        "mag, lag {:.1f} -> {:.1f} m, log-likelihood {:.1f} -> {:.1f}".format(result.n_sims, \
        result.start_rms_mag, result.rms_mag, result.start_rms_lag, result.rms_lag, \
        result.start_log_likelihood, result.log_likelihood)

    # The result is shown next to the solution of the GUI, which is not changed
    assert candidateLines(gui) == 3
    assert gui.simulation_results is sim_start
    assert not changedConstants(gui.const, const_start)
    assert abs(float(window.parameters['v_init'].item.text(COLUMN_RESULT)) - 30.0) < 0.05
    assert abs(readNumber(window.parameters['m_init'].item.text(COLUMN_RESULT)) - FAINT['m_init']) < 1e-6

    # Accept it
    text = window.parameters['v_init'].item.text(COLUMN_RESULT)
    window.accept_button.click()
    assert "taken into the GUI" in window.message_label.text()
    assert candidateLines(gui) == 0
    assert gui.simulation_results is not sim_fit
    assert not simulationDifferences(gui.simulation_results, sim_fit)
    assert gui.simulation_results.const.v_init == gui.const.v_init

    # The inertial zenith angle is kept, so the one relative to the ground changes a little with the speed
    assert set(changedConstants(gui.const, const_start)) == set(['m_init', 'v_init', 'zenith_angle'])
    assert abs(gui.const.zenith_angle - const_start.zenith_angle) < np.radians(0.02)
    assert gui.const.m_init == result.values['m_init']
    assert gui.inputVelInit.text() == window.parameters['v_init'].item.text(COLUMN_VALUE) == text
    assert [solution.changed for solution in gui.history] == ["first simulation", "fit of v_init, m_init"]
    assert not window.accept_button.isEnabled()

    # Go back, also after the values were changed
    gui.inputMassInit.setText("9e-5")
    window.revert_button.click()
    assert not simulationDifferences(gui.simulation_results, sim_start)
    assert not changedConstants(gui.const, const_start)
    assert gui.inputMassInit.text() == "3.00e-05"
    assert window.parameters['m_init'].item.text(COLUMN_VALUE) == "3.000x10^-5"
    assert gui.solution is gui.history[0]
    assert not window.revert_button.isEnabled()

    # The result can also be thrown away without accepting it
    runFit(window)
    assert candidateLines(gui) == 3
    window.revert_button.click()
    assert candidateLines(gui) == 0
    assert gui.solution is gui.history[0]
    assert not window.accept_button.isEnabled()
    assert window.parameters['m_init'].item.text(COLUMN_RESULT) == ""



def testFitAgainFromTheLimit(fitWindow):
    """ Check that a result at a limit is red, that the next fit goes on from it with a new range, and that
        the solution from before the first fit comes back.
    """

    window, gui = fitWindow, fitWindow.gui
    sim_start = gui.simulation_results
    window.parameters['m_init'].item.setText(COLUMN_MIN, "2.8e-5")

    runFit(window)
    log_likelihood = window.fit_result.log_likelihood
    item = window.parameters['m_init'].item
    assert window.fit_result.at_limit == {'m_init': 'min'}
    assert item.foreground(COLUMN_RESULT).color() == QColor(RED_COLOR)
    assert window.parameters['v_init'].item.foreground(COLUMN_RESULT).color() != QColor(RED_COLOR)
    assert "Click Improve again" in window.message_label.text()

    runFit(window, button=window.again_button)
    assert window.fit_result.at_limit == {}
    assert window.fit_result.log_likelihood > log_likelihood + 10
    assert np.isclose(window.fit_result.start_log_likelihood, log_likelihood, atol=1e-6)
    assert window.fit_result.values['m_init'] == pytest.approx(FAINT['m_init'], rel=0.1)
    assert gui.simulation_results is sim_start

    # A fit without a better result keeps the last one
    sim_fit = window.candidate_sim
    runFit(window, button=window.again_button)
    if not window.fit_result.improved:
        assert window.candidate_sim is sim_fit

    sim_fit = window.candidate_sim
    window.accept_button.click()
    assert not simulationDifferences(gui.simulation_results, sim_fit)
    window.revert_button.click()
    assert not simulationDifferences(gui.simulation_results, sim_start)



def testNextFitWithTheSameLimit(fitWindow):
    """ Check that a fit can be started from an accepted value which is at a typed limit. """

    window = fitWindow
    gui = window.gui

    # The logarithm of this limit is rounded
    window.chooseOnly(['m_init', 'v_init', 'sigma'])
    window.parameters['sigma'].item.setText(COLUMN_MIN, "0.025")
    gui.inputAblationCoeff.setText("0.03")
    runFit(window)
    assert window.fit_result.at_limit == {'sigma': 'min'}

    window.accept_button.click()
    assert window.parameters['sigma'].item.text(COLUMN_MIN) == "0.025"
    runFit(window)
    assert window.fit_result.status == 'finished'



def testKillSpeedIsLowered(fitWindow):
    """ Check that a lower v_kill of the fit is accepted together with its result. """

    window = fitWindow
    gui = window.gui

    gui.inputVelKill.setText("23")
    runFit(window)
    assert "(v_kill) from 23.0 to 1.0 km/s" in window.message_label.text()
    assert gui.const.v_kill == 23000

    # The next fit begins with the lower one
    runFit(window, window.again_button)
    assert "lowered" not in window.message_label.text()

    simulation = window.candidate_sim
    window.accept_button.click()
    assert "with a lower v_kill" in window.message_label.text()
    assert "with a lower v_kill" in gui.solution.changed
    assert gui.const.v_kill == 1000
    assert gui.inputVelKill.text() == "1.000"
    assert np.array_equal(gui.simulation_results.luminosity_arr, simulation.luminosity_arr)

    # The solution from before the fit has the old one
    window.revert_button.click()
    assert gui.const.v_kill == 23000



def testEntriesWhichPassEachOther(qtApp, tmp_path, fitPool):
    """ Check that the choices are kept if the height of an entry of another type is passed in the fit. """

    def _entries(height_erosion, height_dust):
        return [FragmentationEntry("EF", height_erosion, 1, 60.0, 0.02e-6, 1.0, 0.5e-6, 1e-11, 1e-9, 2.0), \
            FragmentationEntry("D", height_dust, None, 40.0, None, None, None, 1e-10, 1e-9, 2.0)]


    gui, window = openFit(str(tmp_path), start=dict(m_init=5.5e-5, \
        fragmentation_entries=_entries(89500.0, 89300.0)), true_values=dict(m_init=5e-5, \
        fragmentation_on=True, fragmentation_entries=_entries(87000.0, 91500.0)))
    window.pool, window.pool_size = fitPool, 2
    window.max_sims = 40

    names = ['m_init', 'height_EF0', 'height_D0']
    window.chooseOnly(names)
    for name in names[1:]:
        window.parameters[name].item.setText(COLUMN_MIN, "84")
        window.parameters[name].item.setText(COLUMN_MAX, "94")

    runFit(window)
    assert window.fit_result.values['height_EF0'] < window.fit_result.values['height_D0']

    runFit(window, window.again_button)
    assert chosenNames(window) == set(window.fit_result.limits) == set(names)
    assert window.parameters['height_D0'].item.text(COLUMN_MIN) == "84"

    # The results of the second fit are kept if another value is simulated in the GUI
    height = window.parameters['height_EF0'].item.text(COLUMN_RESULT)
    assert height != ""
    gui.inputRho.setText("1100")
    gui.runSimulationGUI()
    assert window.parameters['height_EF0'].item.text(COLUMN_RESULT) == height

    # Results are not shown for other entries with the same names
    const = copyConstants(gui.const)
    const.fragmentation_entries = _entries(90000.0, 88000.0)
    gui.simulateConstants(const)
    assert window.candidate_sim is not None
    assert window.parameters['height_EF0'].item.text(COLUMN_RESULT) == ""
    assert window.parameters['m_init'].item.text(COLUMN_RESULT) != ""

    window.pool = None
    gui.close()



def testStopKeepsTheBestValues(fitWindow):
    """ Check that the GUI can be used during a fit, and that the best values are kept when it is stopped. """

    window, gui = fitWindow, fitWindow.gui
    gui.inputTimeStep.setText("2e-4")
    gui.runSimulationGUI()

    window.fit_button.click()
    assert window.fit_button.text() == "Stop"
    assert not (window.again_button.isEnabled() or window.accept_button.isEnabled())

    # The result so far is shown during the fit, and the events of the windows do not wait for it
    n_events = []

    def _hasImproved():
        n_events.append(window.fit_thread is not None)
        values = window.comparison_label.text().split("log-likelihood ")[-1].split(" -> ")
        return (len(values) == 2) and (values[0] != values[1])


    waitUntil(_hasImproved)
    assert all(n_events) and (len(n_events) > 20)
    assert window.parameters['m_init'].item.text(COLUMN_RESULT) != ""

    window.fit_button.click()
    window.tree.setCurrentItem(window.groups['Main'])
    assert not window.fit_button.isEnabled()
    waitUntil(lambda: window.fit_thread is None)
    assert (window.fit_result.status, window.fit_result.improved) == ('stopped', True)
    assert "stopped" in window.message_label.text()
    assert window.fit_button.text() == "Improve the start (seconds)"

    sim_fit = window.candidate_sim
    window.accept_button.click()
    assert not simulationDifferences(gui.simulation_results, sim_fit)



def testNumberOfAStationIsNotAChange(fitWindow, monkeypatch):
    """ Check that the stations are the same if the file and the number were only added to a name, as another
        station with this name was left out.
    """

    window, gui = fitWindow, fitWindow.gui
    obs = ObservationData.fromPoints(*gui.fitPoints(), gui.const, gui.traj.rbeg_ele)
    obs.fit_data = ('lum', 'lag')
    monkeypatch.setattr(window, 'start_problem', SimpleNamespace(obs=obs))
    assert window.pointChanges(obs) == []

    obs.stations_lum = np.array(["{:s} (light curve 0)".format(name.strip()) for name in obs.stations_lum])
    assert window.pointChanges(obs) == []

    obs.stations_lum = np.array(["XX0009" for _ in obs.stations_lum])
    assert window.pointChanges(obs) == ["Stations of the light curve (fitted: XX0009)"]



@pytest.mark.parametrize('change', ['values', 'stations', 'points', 'offset', 'solution'])
def testChangesDuringTheFit(fitWindow, monkeypatch, change):
    """ Check that a result is not accepted silently if the GUI was changed after the fit was started. """

    window, gui = fitWindow, fitWindow.gui
    light_curves, lengths = gui.visiblePoints()
    window.fit_button.click()

    # Change something while the fit is running
    if change == 'values':
        gui.inputRho.setText("1500")
        expected = "Changed: Bulk density (start: 1000 kg/m^3)."
    elif change == 'stations':
        gui.fit_stations_off.add(('len', ) + lengths[0].key())
        gui.fitStationsChanged()
        expected = "Changed: Stations of the lag (fitted: XX0001, XX0002)."
    elif change == 'points':
        light_curve = light_curves[1]
        light_curves[1] = type(light_curve)(light_curve.station_id, light_curve.source, \
            light_curve.time_data[1:], light_curve.height_data[1:], \
            abs_mag_data=light_curve.abs_mag_data[1:], number=light_curve.number)
        expected = "Changed: Points of the light curve."
    elif change == 'offset':
        gui.checkBoxLagTimeOffset.click()
        expected = "Changed: Fit time offset t0."
    else:
        gui.inputVelInit.setText("30.5")
        gui.runSimulationGUI()
        expected = "Changed: Speed (start: 30.300 km/s)."

    waitUntil(lambda: window.fit_thread is None)
    sim_fit = window.candidate_sim
    solution, const = gui.solution, copyConstants(gui.const)

    # Refuse and then confirm the question
    messages = []
    for answer in (QMessageBox.Cancel, QMessageBox.Ok):

        def _answer(msg):
            messages.append(msg.informativeText())
            return answer

        monkeypatch.setattr(QMessageBox, 'exec_', _answer)
        window.accept_button.click()

        if answer == QMessageBox.Cancel:
            assert gui.solution is solution
            assert window.candidate_sim is sim_fit

    assert (len(messages) == 2) and all([expected in message for message in messages])
    assert not simulationDifferences(gui.simulation_results, sim_fit)
    assert gui.const.rho == FAINT['rho']

    # The solution from before the fit comes back
    window.revert_button.click()
    assert gui.const.v_init == FAINT_START['v_init']
    assert gui.solution is gui.history[0]



def testBulkDensityAboveTheGrainDensity(qtApp, tmp_path, fitPool):
    """ Check that a fitted bulk density above the grain density gives the same simulation in the GUI, which
        raises the grain density to it.
    """

    gui, window = openFit(str(tmp_path), start=dict(rho=2990.0), true_values=dict(rho=3500.0, \
        erosion_on=True, erosion_height_start=90000.0, erosion_coeff=0.05e-6, \
        erosion_height_change=70000.0, erosion_rho_change=6000.0, m_init=5e-5))
    window.pool, window.pool_size = fitPool, 2

    window.chooseOnly(['rho'])
    runFit(window)
    sim_fit = window.candidate_sim
    assert window.fit_result.values['rho'] > gui.const.rho_grain == 3000.0

    window.accept_button.click()
    assert not simulationDifferences(gui.simulation_results, sim_fit)
    assert gui.const.rho == window.fit_result.values['rho']

    window.pool = None
    gui.close()



def testAcceptWithoutChanges(fitWindow, monkeypatch):
    """ Check that there is no question if nothing was changed. """

    def _fail(msg):
        raise AssertionError(msg.informativeText())

    monkeypatch.setattr(QMessageBox, 'exec_', _fail)

    runFit(fitWindow)
    assert fitWindow.changesSinceStart() == []
    fitWindow.accept_button.click()
    assert len(fitWindow.gui.history) == 2



def testOtherEntriesInTheFile(qtApp, tmp_path, fitPool):
    """ Check that a fit does not start with the choice of an entry if the fragmentation file was edited, and
        that one entry can be fitted and accepted.
    """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, fragmentation_on=True, \
        fragmentation_entries=ENTRIES))
    window.pool, window.pool_size = fitPool, 2
    window.chooseOnly(['height_D0'])

    # Move the entry in the file
    file_path = gui.fragmentation.fragmentation_file_path
    with open(file_path) as f:
        text = f.read()
    assert "83.0" in text
    with open(file_path, 'w') as f:
        f.write(text.replace("83.0", "84.0"))

    window.fit_button.click()
    assert window.fit_thread is None
    assert "entries have changed" in window.message_label.text()
    assert window.parameters['height_D0'].item.text(COLUMN_VALUE) == "84.000"

    # The next click fits the new entry together with the mass
    window.chooseOnly(['m_init', 'mass_percent_D0'])
    runFit(window)
    sim_fit = window.candidate_sim
    window.accept_button.click()
    assert not simulationDifferences(gui.simulation_results, sim_fit)

    # The file has the entries of the fit
    assert not gui.fragmentationFileChanged()
    window.revert_button.click()
    assert not gui.fragmentationFileChanged()
    assert gui.const.fragmentation_entries[1].mass_percent == 0.01

    window.pool = None
    gui.close()



def testStatuses(qtApp, tmp_path, fitPool, monkeypatch):
    """ Check that every end of a fit is shown, and that lost processes are replaced for the next fit. """

    gui, window = openFit(str(tmp_path))
    window.pool, window.pool_size = fitPool, 2

    # Largest number of simulations
    window.max_sims = 9
    runFit(window)
    assert window.fit_result.status == 'max_sims'
    assert "9 simulations" in window.message_label.text()
    assert window.accept_button.isEnabled()

    # The simulation starts below the first points
    window.max_sims = 1000
    gui.inputHtInit.setText("95")
    runFit(window)
    assert window.fit_result.status == 'no start'
    assert "starts at a height" in window.message_label.text()
    assert RED_COLOR in window.message_label.styleSheet()
    assert not window.accept_button.isEnabled()
    assert window.parameters['m_init'].item.text(COLUMN_RESULT) == ""
    assert candidateLines(gui) == 0

    # A process of an own pool is lost
    window.pool = None
    gui.inputHtInit.setText("120")
    gui.inputTimeStep.setText("2e-4")
    window.fit_button.click()
    waitUntil(lambda: window.comparison_label.text() != "")
    pids = list(window.pool._processes)
    list(window.pool._processes.values())[0].terminate()
    waitUntil(lambda: window.fit_thread is None)
    assert window.fit_result.status == 'pool failed'
    assert window.fit_result.message in window.message_label.text()
    assert window.pool is None
    assert runningProcesses(pids) == []

    # The next fit makes a new one
    runFit(window)
    assert window.fit_result.status == 'finished'

    # An error does not end the program
    def _fail(problem, sim_results):
        raise RuntimeError("something is wrong")

    monkeypatch.setattr('wmpl.Dynesty.FitProblem.checkSameSimulation', _fail)
    runFit(window)
    assert "something is wrong" in window.message_label.text()
    assert window.fit_button.isEnabled()

    gui.close()



def testUSGFireballsAreNotFitted(qtApp, tmp_path):
    """ Check that the fit cannot be started for a USG light curve, whose heights are not measured, and that
        the reason is given.
    """

    gui = MetSimGUI(str(makeEvent(tmp_path)[0]), usg_input=True)
    gui.runSimulationGUI()
    gui.openFitWindow(None)

    # The button stays off after another simulation and after the parameters are chosen
    gui.runSimulationGUI()
    gui.fit_window.mass_speed_button.click()
    gui.fit_window.tree.setCurrentItem(gui.fit_window.groups['Main'])
    assert not gui.fit_window.fit_button.isEnabled()
    assert "USG light curves cannot be fitted here" in gui.fit_window.message_label.text()

    gui.close()



@pytest.mark.parametrize('close_gui', [False, True])
def testClosingEndsTheProcesses(qtApp, tmp_path, close_gui):
    """ Check that closing the fit window or the GUI during a fit ends the fit and its processes at once. """

    gui, window = openFit(str(tmp_path))

    # Use slow simulations
    gui.inputTimeStep.setText(SLOW_STEP)
    window.fit_button.click()
    waitUntil(lambda: (window.pool is not None) and (len(window.pool._processes) == 2))
    time.sleep(1.0)
    thread, pids = window.fit_thread, list(window.pool._processes)
    assert thread.isRunning() and (len(runningProcesses(pids)) == 2)

    time_start = time.time()
    if close_gui:
        gui.close()
    else:
        window.reject()

    assert time.time() - time_start < 5.0
    assert (window.fit_thread is None) and (window.pool is None)
    assert runningProcesses(pids) == []

    # The end of the thread does not change the closed window
    QApplication.processEvents()
    assert window.candidate_sim is None

    # The window can be used again
    if not close_gui:
        gui.inputTimeStep.setText("0.005")
        gui.openFitWindow(None)
        runFit(window)
        assert window.fit_result.improved
        window.close()
        assert candidateLines(gui) == 0
        gui.openFitWindow(None)
        assert candidateLines(gui) == 3

    gui.close()



# Program which starts a fit without the nested samplers and closes the GUI while it is running
PROGRAM = """
import sys, time
sys.modules['dynesty'] = sys.modules['nautilus'] = None
if __name__ == '__main__':
    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication
    app = QApplication([])
    from wmpl.MetSim.Tests.test_MetSimFitWindow import SLOW_STEP, openFit, runFit
    gui, window = openFit(sys.argv[1])
    gui.show()
    runFit(window)
    print('RESULT', window.fit_result.status, flush=True)
    window.accept_button.click()
    gui.inputTimeStep.setText(SLOW_STEP)
    window.fit_button.click()
    print('PIDS', *window.pool._processes, flush=True)
    QTimer.singleShot(1000, gui.close)
    app.exec_()
    print('END', flush=True)
"""

# Program which starts the GUI as from the command line, with an error in a function called by a timer
PROGRAM_WITH_ERROR = """import runpy

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication


def fail():
    raise ValueError("a wrong value")


def runEvents(*args):
    QTimer.singleShot(0, fail)
    for _ in range(20):
        QApplication.processEvents()
    print("END")
    return 0


QApplication.exec_ = runEvents
runpy.run_module('wmpl.MetSim.GUI', run_name='__main__')
"""



def runProgram(program, path):
    """ Run a program with the GUI in another process, and check that it ends without an error.

    Arguments:
        program: [str] Code of the program.
        path: [str] Path which is given to the program.

    Return:
        [str] The output.
    """

    root_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', PYTHONPATH=root_path)

    # The processes of the fit need a file
    with tempfile.TemporaryDirectory() as dir_path:

        program_path = os.path.join(dir_path, "program.py")
        with open(program_path, 'w') as f:
            f.write(program)

        output = subprocess.run([sys.executable, '-W', 'ignore', program_path, path], \
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, env=env, timeout=120)

    assert output.returncode == 0, output.stdout

    return output.stdout



def testProgramEndsWithoutTheSamplers(tmp_path):
    """ Check that the window works without dynesty and nautilus, and that the program ends without any
        process left when the GUI is closed during a fit.
    """

    output = runProgram(PROGRAM, str(tmp_path))
    assert "RESULT finished" in output
    assert output.rstrip().endswith("END")
    pids = [int(pid) for pid in output.split("PIDS")[1].split("\n")[0].split()]
    assert (len(pids) == 2) and (runningProcesses(pids) == [])



def testGUIGoesOnAfterAnError(qtApp, tmp_path):
    """ Check that an error in a function which is called by a button or a timer does not end the GUI, as all
        fits which were not saved would be lost.
    """

    gui = openFit(str(tmp_path))[0]
    gui.close()

    output = runProgram(PROGRAM_WITH_ERROR, gui.traj_path)
    assert "ValueError: a wrong value" in output
    assert "The GUI goes on after this error" in output
    assert output.rstrip().endswith("END")
