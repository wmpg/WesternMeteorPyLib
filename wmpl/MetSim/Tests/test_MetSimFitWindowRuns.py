""" Tests of the nested sampling runs which are started, followed, stopped, resumed and shown in the fit
window of the MetSim GUI, with a simulated meteor whose parameters are known.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimFitWindowRuns.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import subprocess
import sys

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
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QMessageBox

from wmpl.Dynesty import FitRun
from wmpl.Dynesty.FitProblem import loadFitProblem, simulationDifferences
from wmpl.Dynesty.QuickFit import valuesRelativeToGround
from wmpl.Dynesty.Tests.SimulatedMeteors import FAINT, FAINT_START
from wmpl.MetSim.FitWindow import COLUMN_MAX, COLUMN_MEDIAN, COLUMN_MIN, COLUMN_RANGE, COLUMN_RESULT, \
    COLUMN_VALUE, PRIOR_COLOR, RED_COLOR
from wmpl.MetSim.GUI import MetSimGUI, changedConstants, copyConstants
from wmpl.MetSim.Tests.ExampleGUI import qtApp
from wmpl.MetSim.Tests.test_MetSimFitWindow import ENTRIES, candidateLines, chosenNames, fitPool, fitWindow, \
    openFit, runFit, tick, waitUntil


# Reason for skipping the tests which start a run
SAMPLERS_MISSING = [missingModuleReason(module) for module in ('dynesty', 'nautilus', 'h5py') \
    if missingModuleReason(module) is not None]

# Values of the best sample, the median and the range of the parameters of a finished run
RUN_RESULT = {'v_init': (30010.0, 30000.0, 29950.0, 30040.0), 'm_init': (2.02e-5, 2.01e-5, 1.9e-5, 2.12e-5), \
    'noise_lum': (5.0, 5.1, 4.0, 6.0), 'noise_lag': (20.0, 20.5, 18.0, 23.0)}



def failToRead(*args, **kwargs):
    """ Fail as a function which has no access to the folder. """

    raise PermissionError("no access")



@pytest.fixture
def startedRuns(monkeypatch):
    """ Do not start the processes of the runs, and pretend that all packages are installed.

    Return:
        [list] Folders and numbers of processes of the runs which should have been started.
    """

    started = []

    monkeypatch.setattr(FitRun, 'missingPackages', lambda: [])
    monkeypatch.setattr(FitRun, 'startRun', lambda run_dir, n_processes: started.append((run_dir, \
        n_processes)))

    return started



def clickRunButton(button):
    """ Click a button of the runs when it can be clicked again after the last click.

    Arguments:
        button: [QPushButton] The button.
    """

    waitUntil(button.isEnabled)
    button.click()



def answerQuestions(monkeypatch, answer):
    """ Answer all questions of the windows.

    Arguments:
        monkeypatch: [object] Fixture with which the windows of the questions are replaced.
        answer: [int] The answer, QMessageBox.Ok or QMessageBox.Cancel.

    Return:
        [list of tuple] The questions and their explanations, which are added when they are asked.
    """

    questions = []

    def _answer(msg):
        questions.append((msg.text(), msg.informativeText()))
        return answer

    monkeypatch.setattr(QMessageBox, 'exec_', _answer)

    return questions



def finishRun(run_dir, result=None, repeats_prior=()):
    """ Save the state of a run which has finished.

    Arguments:
        run_dir: [str] Path to the folder of the run.

    Keyword arguments:
        result: [dict] Best value, median, and lower and upper limit of the range by the name of the
            parameter. RUN_RESULT by default.
        repeats_prior: [list of str] Parameters whose range repeats the prior. Empty by default.
    """

    summary = {}
    for name, values in (result or RUN_RESULT).items():
        summary[name] = dict(zip(('best', 'median', 'lower', 'upper'), values), \
            at_limit=('max' if name == 'm_init' else None), repeats_prior=(name in repeats_prior))

    FitRun.writeStatus(run_dir, dict(FitRun.readStatus(run_dir), state='finished', n_sims=1234, \
        sampling_time=3720.0, plot_time=480.0, result=summary))



def testRunHasTheProblemOfTheWindow(qtApp, tmp_path, startedRuns):
    """ Check that the files of a run of one fragment have the choices of the window: the parameters, the
        ranges, the stations, the heights and the frame rates, and that the start has the same likelihood and
        simulation as in the GUI.
    """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, fragmentation_on=True, \
        fragmentation_entries=ENTRIES), true_values={'m_init': 3e-5, 'v_init': 30300.0})
    light_curves, _ = gui.fitPoints()

    # Choose one fragment and one of its parameters less
    window.tree.setCurrentItem(window.groups['EF0'])
    window.fragment_button.click()
    tick(window, 'mass_percent_EF0', chosen=False)
    chosen = chosenNames(window)
    assert (len(chosen) > 2) and all([name.endswith('_EF0') for name in chosen])

    window.parameters['height_EF0'].item.setText(COLUMN_MIN, "85")
    window.parameters['height_EF0'].item.setText(COLUMN_MAX, "89.5")
    window.station_table.item(1, 4).setText("50")
    window.height_boxes[0][1].setText("78")
    gui.fit_stations_off.add(('len', ) + light_curves[0].key())
    gui.runSimulationGUI()

    expected = window.makeProblem(gui.const)
    window.live_points_box.setValue(300)
    window.run_button.click()

    # The folder is next to the event, and it is named in the window
    run_dir = str(tmp_path/'event_nautilus_1')
    assert startedRuns == [(run_dir, 2)]
    assert run_dir in window.message_label.text()
    assert window.runs == {1: run_dir}
    assert window.selectedRun() == run_dir

    problem = loadFitProblem(FitRun.problemPath(run_dir))
    assert set(FitRun.fittedNames(problem)) == chosen
    assert problem.bounds[list(problem.flags_dict).index('height_EF0')] == (85000.0, 89500.0)
    assert (problem.bounds, problem.flags_dict, problem.fixed_values, problem.start_values) == \
        (expected.bounds, expected.flags_dict, expected.fixed_values, expected.start_values)
    for name in ('height_lum', 'absolute_magnitudes', 'time_lum', 'height_lag', 'length', 'time_lag'):
        assert np.array_equal(getattr(problem.obs, name), getattr(expected.obs, name)), name
    assert problem.obs.frame_rates == expected.obs.frame_rates

    # The window says what is fitted
    description = "It fits the light curve of XX0001, XX0002 and the lag of XX0002, above 78 km, with 300 " \
        "live points. Typed frames/s: XX0002 50. Typed ranges: Height (EF0) 85 to 89.5 km."
    assert window.run_label.text().endswith("\n" + description)
    assert window.runs_box.itemData(0, Qt.ToolTipRole) == description

    assert np.min(problem.obs.height_lum) >= 78000.0
    assert set(problem.obs.stations_lag) == set(['XX0002'])

    # The run starts from the solution of the GUI
    assert np.isclose(problem.logLikelihood(), expected.logLikelihood(), rtol=1e-9)
    assert problem.start_log_likelihood == problem.logLikelihood()
    assert not simulationDifferences(problem.simulate(), gui.simulation_results)

    # The command has the same choices, and the manual fit is saved as in the GUI
    with open(os.path.join(run_dir, FitRun.COMMAND_FILE)) as f:
        command = f.read().rstrip().split("\n")[-1]
    assert command.endswith("{:s} --fit_problem --cores 2 --nlive 300".format(FitRun.problemPath(run_dir)))
    manual_fit = MetSimGUI(gui.traj_path, const_json_file=os.path.join(run_dir, "event_manual_fit.json"))
    assert not changedConstants(manual_fit.const, gui.const)
    manual_fit.close()

    gui.close()



def testShowAcceptAndRevertARun(fitWindow, startedRuns):
    """ Check that the best values, the medians and the ranges of a run are shown, and that the best solution
        can be accepted and reverted as the result of a fit.
    """

    window, gui = fitWindow, fitWindow.gui
    const_start, sim_start = copyConstants(gui.const), gui.simulation_results

    window.updateRuns()
    assert window.run_label.text() == "There are no runs of this event yet."
    assert not (window.show_run_button.isEnabled() or window.stop_run_button.isEnabled())
    assert window.tree.isColumnHidden(COLUMN_MEDIAN) and window.tree.isColumnHidden(COLUMN_RANGE)

    window.run_button.click()
    run_dir = window.selectedRun()
    assert window.runs_box.currentText().startswith("Run 1, 20")
    assert window.runs_box.currentText().endswith(": v_init, m_init")
    assert (window.stop_run_button.text(), window.show_run_button.isEnabled()) == ("Resume", False)

    finishRun(run_dir)
    window.updateRuns()
    assert window.run_label.text().startswith("Finished (1234 simulations in 1:02 h, 1:10 h with the plots)")
    assert not window.stop_run_button.isEnabled()

    # The run can be shown while other parameters are chosen
    tick(window, 'rho')
    window.show_run_button.click()
    assert chosenNames(window) == set(['v_init', 'm_init'])
    rows = {name: window.parameters[name].item for name in ('v_init', 'm_init')}
    assert not window.tree.isColumnHidden(COLUMN_MEDIAN)
    assert window.tree.headerItem().text(COLUMN_RESULT) == "Best"
    assert [rows['m_init'].text(column) for column in (COLUMN_RESULT, COLUMN_MEDIAN, COLUMN_RANGE)] == \
        ["2.020e-05", "2.010e-05", "1.900e-05 to 2.120e-05"]
    assert rows['m_init'].foreground(COLUMN_RANGE).color() == QColor(RED_COLOR)
    assert "highest value" in rows['m_init'].toolTip(COLUMN_RANGE)

    # The limits of the run are the ones which were in the table
    for name, note in (('m_init', ""), ('v_init', " (+/-3 sigma of a normal prior)")):
        assert rows[name].toolTip(COLUMN_RANGE).endswith("The run allowed {:s} to {:s} {:s}{:s}".format( \
            rows[name].text(COLUMN_MIN), rows[name].text(COLUMN_MAX), window.parameters[name].unit_name, \
            note))
    assert "reach a limit" in window.message_label.text()
    assert "other values" not in window.message_label.text()
    assert "other points" not in window.message_label.text()

    # The speed is relative to the ground, as in the GUI
    result = window.fit_result
    v_best = valuesRelativeToGround(result.problem, result.values, gui.const)['v_init']
    assert float(rows['v_init'].text(COLUMN_RESULT)) == round(v_best/1000, 3)
    assert rows['v_init'].text(COLUMN_MEDIAN) == "{:.3f}".format(v_best/1000 - 0.01)
    assert rows['v_init'].foreground(COLUMN_RANGE).color() == QColor('black')

    # The GUI is not changed yet, and no run can be started from the result
    assert candidateLines(gui) == 3
    assert gui.simulation_results is sim_start
    clickRunButton(window.run_button)
    assert "Click Accept" in window.message_label.text()
    assert len(startedRuns) == 1

    # The ranges are still shown after the best solution was accepted
    sim_run = window.candidate_sim
    window.accept_button.click()
    assert "taken into the GUI" in window.message_label.text()
    assert gui.const.m_init == 2.02e-5
    assert not simulationDifferences(gui.simulation_results, sim_run)
    assert gui.history[-1].changed == "Nautilus run of v_init, m_init"
    assert window.parameters['m_init'].item.text(COLUMN_VALUE) == "2.020e-05"
    assert window.parameters['m_init'].item.text(COLUMN_RANGE) == "1.900e-05 to 2.120e-05"

    window.revert_button.click()
    assert not changedConstants(gui.const, const_start)
    assert window.parameters['m_init'].item.text(COLUMN_RANGE) == ""
    assert window.tree.isColumnHidden(COLUMN_MEDIAN)

    # The start of the run is not named if the GUI already has its best solution
    window.show_run_button.click()
    window.accept_button.click()
    window.show_run_button.click()
    assert "other values" not in window.message_label.text()

    # A quick fit replaces the result of the run
    runFit(window)
    assert window.tree.isColumnHidden(COLUMN_RANGE)
    assert window.tree.headerItem().text(COLUMN_RESULT) == "Result"
    assert abs(window.fit_result.values['m_init'] - FAINT['m_init']) < 1e-6
    window.revert_button.click()



def testRunFromOtherValues(fitWindow, startedRuns):
    """ Check that a run is shown if the GUI has other values than the ones from which it was started, that
        these are named, and that they come back.
    """

    window, gui = fitWindow, fitWindow.gui
    window.run_button.click()
    finishRun(window.selectedRun())

    gui.inputRho.setText("1100")
    gui.runSimulationGUI()
    sim_now = gui.simulation_results

    window.updateRuns()
    window.show_run_button.click()
    assert "started from other values than the ones in the GUI: Bulk density" in window.message_label.text()
    assert not simulationDifferences(window.candidate_sim, window.fit_result.problem.simulate( \
        window.fit_result.values))
    window.revert_button.click()
    assert gui.inputRho.text() == "1100"
    assert not simulationDifferences(gui.simulation_results, sim_now)



@pytest.mark.parametrize('change', ['points', 'stations', 'trajectory'])
def testRunOfOtherPoints(fitWindow, startedRuns, monkeypatch, change):
    """ Check that it is said when a run is shown and accepted that it has fitted other points or stations
        than the ones which are in the GUI now, or that it is a run of another trajectory in the same folder.
    """

    window, gui = fitWindow, fitWindow.gui
    light_curves, lengths = gui.visiblePoints()

    # Fit only the lag above a height
    window.lum_checkbox.setChecked(False)
    window.height_boxes[0][1].setText("80")
    window.run_button.click()
    finishRun(window.selectedRun(), result={name: RUN_RESULT[name] for name in ('v_init', 'm_init', \
        'noise_lag')})
    window.updateRuns()

    # Changes of what was not fitted do not matter
    gui.fit_stations_off.add(('lum', ) + light_curves[0].key())
    lengths[0].len_data[lengths[0].height_data < 80000.0] += 100.0
    window.height_boxes[0][1].setText("")
    questions = answerQuestions(monkeypatch, QMessageBox.Cancel)
    window.show_run_button.click()
    assert "other points" not in window.message_label.text()
    window.accept_button.click()
    assert (questions, len(gui.history)) == ([], 2)
    window.revert_button.click()

    if change == 'points':
        lengths[0].len_data[0] += 5.0
        expected = "Points of the lag"
    elif change == 'stations':
        gui.fit_stations_off.add(('len', ) + lengths[1].key())
        gui.fitStationsChanged()
        expected = "Stations of the lag (fitted: XX0001, XX0002)"
    else:
        gui.traj.rbeg_ele += 50.0
        expected = "Trajectory (fitted: event_trajectory.pickle)"

    window.show_run_button.click()
    assert "The run has fitted other points than the ones in the GUI: {:s}.".format(expected) \
        in window.message_label.text()

    # The result is only accepted after a question
    sim_now, sim_run = gui.simulation_results, window.candidate_sim
    window.accept_button.click()
    assert gui.simulation_results is sim_now
    assert "fitted something else" in questions[0][0]
    assert questions[0][1].startswith("Different: {:s}.".format(expected))

    questions = answerQuestions(monkeypatch, QMessageBox.Ok)
    window.accept_button.click()
    assert len(questions) == 1
    assert not simulationDifferences(gui.simulation_results, sim_run)



def testRunWithOtherFrameRates(fitWindow, startedRuns, monkeypatch):
    """ Check that the typed frame rates of a run are named, and that it is said when the table has other
        ones, but only if the light curve was fitted.
    """

    window = fitWindow
    row = [window.station_table.item(i, 0).text() for i in range(2)].index('XX0001')
    rate_item = window.station_table.item(row, 4)
    rate = rate_item.text()

    rate_item.setText("5")
    clickRunButton(window.run_button)
    assert window.run_label.text().endswith("Typed frames/s: XX0001 5.")
    finishRun(window.selectedRun())
    window.updateRuns()

    window.show_run_button.click()
    assert "frame rates" not in window.message_label.text()

    # Take the measured frame rate again
    window.station_table.item(row, 4).setText("")
    window.show_run_button.click()
    assert "The run has used other frame rates than the ones in the GUI: Frames/s (fitted: XX0001 5)." \
        in window.message_label.text()

    questions = answerQuestions(monkeypatch, QMessageBox.Cancel)
    window.accept_button.click()
    assert questions[0][1].startswith("Different: Frames/s (fitted: XX0001 5).")
    assert window.station_table.item(row, 4).text() == rate

    # The frame rates are not used for the lag
    window.revert_button.click()
    window.lum_checkbox.setChecked(False)
    clickRunButton(window.run_button)
    finishRun(window.selectedRun(), result={name: RUN_RESULT[name] for name in ('v_init', 'm_init', \
        'noise_lag')})
    window.updateRuns()
    window.station_table.item(row, 4).setText("5")
    assert len(startedRuns) == 2
    assert "frames/s" not in window.run_label.text()
    window.show_run_button.click()
    assert "frame rates" not in window.message_label.text()



def testRunsWithTheSameParameters(fitWindow, startedRuns):
    """ Check that runs of the same parameters are distinguished by what they fit. """

    window = fitWindow
    descriptions = []
    for lum_fitted, highest, mass_range in ((True, "", None), (False, "90", None), (True, "", "1e-4")):

        window.lum_checkbox.setChecked(lum_fitted)
        window.height_boxes[1][1].setText(highest)
        if mass_range is not None:
            window.parameters['m_init'].item.setText(COLUMN_MAX, mass_range)
        clickRunButton(window.run_button)
        descriptions.append(window.run_label.text().split("\n")[-1])

    stations = "of XX0001, XX0002"
    light_curve_and_lag = "It fits the light curve {:s} and the lag {:s}, at all heights, with 2000 live " \
        "points.".format(stations, stations)
    assert descriptions == [light_curve_and_lag, "It fits the lag {:s}, below 90 km, with 2000 live " \
        "points.".format(stations), "{:s} Typed ranges: Mass 6.000e-06 to 1e-4 kg.".format( \
        light_curve_and_lag)]
    assert [window.runs_box.itemData(i, Qt.ToolTipRole) for i in range(3)] == descriptions

    # The description of the chosen run is shown
    window.runs_box.setCurrentIndex(1)
    assert window.run_label.text().endswith(descriptions[1])



def testRangeWhichRepeatsThePrior(fitWindow, startedRuns):
    """ Check that a range which was already known before the fit does not look like a measurement. """

    window = fitWindow
    window.run_button.click()
    finishRun(window.selectedRun(), repeats_prior=['v_init', 'm_init'])
    window.updateRuns()
    window.show_run_button.click()

    # The explanation of a limit is not shown together with this one
    for name in ('v_init', 'm_init'):
        item = window.parameters[name].item
        assert item.text(COLUMN_RANGE).endswith(" (prior)")
        assert item.foreground(COLUMN_RANGE).color() == QColor(PRIOR_COLOR)
        assert item.foreground(COLUMN_MEDIAN).color() == QColor(PRIOR_COLOR)
        assert item.toolTip(COLUMN_RANGE).startswith("The range is about as wide as 95% of what was allowed")
        assert "The run allowed " in item.toolTip(COLUMN_RANGE)
        assert "does not limit" not in item.toolTip(COLUMN_RANGE)

    assert "The ranges with (prior) are" in window.message_label.text()
    assert "red ranges" not in window.message_label.text()
    assert "the zenith angle have normal priors" in window.run_button.toolTip()



def testRangesBelongToTheAcceptedSolution(fitWindow, startedRuns):
    """ Check that the medians and the ranges are only shown while the GUI has the accepted solution. """

    window, gui = fitWindow, fitWindow.gui
    window.run_button.click()
    finishRun(window.selectedRun())
    window.updateRuns()
    window.show_run_button.click()
    window.accept_button.click()
    accepted = gui.solution
    assert window.parameters['m_init'].item.text(COLUMN_RANGE) == "1.900e-05 to 2.120e-05"

    # Change another parameter by hand
    gui.inputRho.setText("2000")
    gui.runSimulationGUI()
    item = window.parameters['m_init'].item
    assert [item.text(column) for column in (COLUMN_RESULT, COLUMN_MEDIAN, COLUMN_RANGE)] == ["", "", ""]
    assert window.tree.isColumnHidden(COLUMN_MEDIAN) and window.tree.isColumnHidden(COLUMN_RANGE)
    assert "ranges of the run are hidden" in window.message_label.text()

    # They come back with the solution
    gui.restoreSolution(accepted)
    assert window.parameters['m_init'].item.text(COLUMN_RANGE) == "1.900e-05 to 2.120e-05"
    assert not window.tree.isColumnHidden(COLUMN_RANGE)
    assert "hidden" not in window.message_label.text()

    # Leave out a station and add it again
    station = ('len', ) + gui.visiblePoints()[1][0].key()
    gui.fit_stations_off.add(station)
    gui.runSimulationGUI()
    assert window.tree.isColumnHidden(COLUMN_RANGE)
    assert "do not belong to the points" in window.message_label.text()

    gui.fit_stations_off.remove(station)
    gui.runSimulationGUI()
    assert window.parameters['m_init'].item.text(COLUMN_RANGE) == "1.900e-05 to 2.120e-05"



def testRangesOfARunWithOtherPoints(fitWindow, startedRuns, monkeypatch):
    """ Check that the ranges stay in the table if a run of other points was accepted after the question. """

    window, gui = fitWindow, fitWindow.gui
    window.run_button.click()
    finishRun(window.selectedRun())
    window.updateRuns()
    gui.fit_stations_off.add(('len', ) + gui.visiblePoints()[1][0].key())
    window.show_run_button.click()

    questions = answerQuestions(monkeypatch, QMessageBox.Ok)
    window.accept_button.click()
    assert len(questions) == 1
    gui.runSimulationGUI()
    assert not window.tree.isColumnHidden(COLUMN_RANGE)
    assert window.parameters['m_init'].item.text(COLUMN_RANGE) == "1.900e-05 to 2.120e-05"



def testDoubleClickStartsOneRun(fitWindow, startedRuns):
    """ Check that only one run is started by a double click, and that the button can be used again. """

    window = fitWindow
    window.gui.show()
    n_clicks = []
    window.run_button.clicked.connect(lambda checked: n_clicks.append(1))

    QTest.mouseDClick(window.run_button, Qt.LeftButton)
    QTest.mouseClick(window.run_button, Qt.LeftButton)
    assert (len(n_clicks), len(startedRuns)) == (1, 1)
    assert not (window.run_button.isEnabled() or window.stop_run_button.isEnabled())

    # The state of the runs is updated in the meantime
    window.updateRuns()
    assert not window.run_button.isEnabled()

    clickRunButton(window.run_button)
    assert len(startedRuns) == 2



def testSameRunIsNotStartedTwice(fitWindow, startedRuns, monkeypatch):
    """ Check that there is a question if a run with the same problem is still running. """

    window = fitWindow
    questions = answerQuestions(monkeypatch, QMessageBox.Cancel)
    window.run_button.click()
    run_dir = window.selectedRun()
    FitRun.writeStatus(run_dir, dict(FitRun.readStatus(run_dir), state='starting', n_processes=1))

    window.live_points_box.setValue(500)
    clickRunButton(window.run_button)
    assert (len(startedRuns), len(window.runs)) == (1, 1)
    assert questions[0][0].startswith("Run 1 with the same parameters, ranges and points")

    # Another problem is started without a question, and the same one if the user wants it
    window.lag_checkbox.setChecked(False)
    clickRunButton(window.run_button)
    assert (len(startedRuns), len(questions)) == (2, 1)

    window.lag_checkbox.setChecked(True)
    questions = answerQuestions(monkeypatch, QMessageBox.Ok)
    clickRunButton(window.run_button)
    assert (len(startedRuns), len(questions)) == (3, 1)



def testRunDoesNotReplaceAFit(fitWindow, startedRuns, monkeypatch):
    """ Check that there is a question before the result of a run replaces a fit which was not accepted, but
        not before it replaces the result of another run.
    """

    window = fitWindow
    window.run_button.click()
    finishRun(window.selectedRun())
    runFit(window)
    window.updateRuns()
    sim_fit = window.candidate_sim

    questions = answerQuestions(monkeypatch, QMessageBox.Cancel)
    window.show_run_button.click()
    assert "was not accepted yet" in questions[0][0]
    assert window.candidate_sim is sim_fit
    assert window.fit_result.posterior is None

    questions = answerQuestions(monkeypatch, QMessageBox.Ok)
    window.show_run_button.click()
    assert window.fit_result.posterior is not None
    window.show_run_button.click()
    assert len(questions) == 1



def testRunLowersTheKillSettings(qtApp, tmp_path, startedRuns, monkeypatch):
    """ Check that a run is started with a lower h_kill if the one of the GUI is too high, that this is said,
        and that the lower value is taken into the GUI together with the best solution, as after a quick fit.
    """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, h_kill=74000.0))
    questions = answerQuestions(monkeypatch, QMessageBox.Cancel)

    window.run_button.click()
    assert len(startedRuns) == 1, window.message_label.text()
    assert "The run has lowered h_kill from 74.0 to " in window.message_label.text()
    assert gui.const.h_kill == 74000.0

    finishRun(window.selectedRun())
    window.updateRuns()
    window.show_run_button.click()
    h_kill = window.fit_result.problem.obs.h_kill
    assert h_kill < 74000.0
    assert "The run has lowered h_kill from 74.0 to " in window.message_label.text()
    assert "other values" not in window.message_label.text()

    # The same settings are used after a quick fit
    window.accept_button.click()
    assert questions == []
    assert gui.const.h_kill == h_kill
    assert gui.history[-1].changed == "Nautilus run of v_init, m_init with a lower h_kill"
    assert "with a lower h_kill" in window.message_label.text()

    window.revert_button.click()
    assert gui.const.h_kill == 74000.0
    gui.close()



def testStateNextToTheButton(fitWindow, startedRuns):
    """ Check that the main window shows the state of the active run, or of the last one, also if the fit
        window was not opened.
    """

    window, gui = fitWindow, fitWindow.gui
    assert gui.fitStateLabel.text().startswith("Finds the best values")

    # A run which is active is shown and not the last one
    window.run_button.click()
    run_dir = window.selectedRun()
    FitRun.writeStatus(run_dir, dict(FitRun.readStatus(run_dir), state='starting'))
    tick(window, 'v_init', chosen=False)
    clickRunButton(window.run_button)
    gui.updateFitState()
    assert gui.fitStateLabel.text() == "Fit starting"

    finishRun(run_dir)
    gui.updateFitState()
    assert gui.fitStateLabel.text() == "Fit stopped"

    finishRun(window.selectedRun())
    gui_new = MetSimGUI(gui.traj_path)
    assert gui_new.fitStateLabel.text() == "Fit finished"
    gui_new.close()



def testTwoRunsOfOneEvent(fitWindow, startedRuns, monkeypatch):
    """ Check that the second run has its own folder, that the first one is not changed, and that both can be
        chosen.
    """

    window = fitWindow
    window.run_button.click()
    run_dir = window.selectedRun()
    finishRun(run_dir)
    files = {name: os.path.getmtime(os.path.join(run_dir, name)) for name in os.listdir(run_dir)}

    window.mass_speed_button.click()
    tick(window, 'v_init', chosen=False)
    clickRunButton(window.run_button)
    assert [os.path.basename(path) for path, _ in startedRuns] == ["event_nautilus_1", "event_nautilus_2"]
    assert {name: os.path.getmtime(os.path.join(run_dir, name)) for name in os.listdir(run_dir)} == files

    # The new run is chosen
    assert window.runs_box.currentText().startswith("Run 2, 20")
    assert window.runs_box.currentText().endswith(": m_init")
    assert "Finished" not in window.run_label.text()
    window.runs_box.setCurrentIndex(0)
    assert window.selectedRun() == run_dir
    assert "Finished" in window.run_label.text()

    # The choice is kept when the runs are updated, also if the folder cannot be read for some time
    monkeypatch.setattr(FitRun, 'findRuns', failToRead)
    window.updateRuns()
    monkeypatch.undo()
    monkeypatch.setattr(FitRun, 'currentStatus', failToRead)
    window.updateRuns()
    assert "cannot be read. PermissionError" in window.run_label.text()
    assert not window.stop_run_button.isEnabled()
    monkeypatch.undo()
    window.updateRuns()
    assert window.selectedRun() == run_dir
    assert "Finished" in window.run_label.text()



def testRunWithoutThePackages(fitWindow, monkeypatch):
    """ Check that the command which installs the missing packages is shown, and that the quick fit works. """

    window = fitWindow
    monkeypatch.setattr(FitRun, 'RUN_PACKAGES', {'nautilus-sampler': 'no_module_nautilus', 'h5py': \
        'no_module_h5py', 'numpy': 'numpy'})

    window.run_button.click()
    assert "pip install --upgrade nautilus-sampler h5py" in window.message_label.text()
    assert RED_COLOR in window.message_label.styleSheet()
    assert window.runs == {}

    runFit(window)
    assert window.fit_result.improved



def testRunWhichCannotBeStarted(fitWindow, monkeypatch):
    """ Check that no run is made if a range is wrong or the folder cannot be written, and that the reason is
        given.
    """

    window = fitWindow
    monkeypatch.setattr(FitRun, 'missingPackages', lambda: [])

    window.parameters['v_init'].item.setText(COLUMN_MAX, "30.1")
    window.run_button.click()
    assert "does not include the value now" in window.message_label.text()

    window.parameters['v_init'].item.setText(COLUMN_MAX, "")
    monkeypatch.setattr(FitRun.os, 'mkdir', failToRead)
    clickRunButton(window.run_button)
    assert "no access" in window.message_label.text()
    assert window.runs == {}



@pytest.mark.skipif(len(SAMPLERS_MISSING) > 0, reason=", ".join(SAMPLERS_MISSING))
def testStopResumeAndReopen(qtApp, tmp_path):
    """ Check that a run goes on when the GUI is closed, that it is found when the GUI is opened again, that
        it can be stopped and resumed from its checkpoint, and that the end of its process is noticed.
    """

    # Start the run in a program with the GUI which ends at once
    code = "\n".join([
        "import sys",
        "from PyQt5.QtWidgets import QApplication",
        "app = QApplication([])",
        "from wmpl.MetSim.Tests.test_MetSimFitWindow import openFit",
        "gui, window = openFit(sys.argv[1])",
        "window.live_points_box.setValue(60)",
        "window.run_button.click()",
        "print(window.message_label.text())",
        "gui.close()"])
    output = subprocess.run([sys.executable, '-W', 'ignore', '-c', code, str(tmp_path)], \
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, \
        cwd=FitRun.packageRoot(), timeout=120).stdout
    assert "The run was started" in output, output

    # The window of a new GUI follows the run
    gui, window = openFit(str(tmp_path))
    run_dir = str(tmp_path/'event_nautilus_1')
    assert window.runs == {1: run_dir}


    def isRunning():

        status = FitRun.currentStatus(run_dir)
        assert status['state'] in ('starting', 'running'), FitRun.lastOutputLines(run_dir)
        return status.get('n_sims', 0) > n_sims_before


    n_sims_before = 0
    try:
        waitUntil(isRunning)
        window.updateRuns()
        assert window.run_label.text().startswith("Running (2 processes")
        assert window.stop_run_button.text() == "Stop"

        # Stop it, which is only possible once
        clickRunButton(window.stop_run_button)
        assert window.run_label.text().startswith("Stopping")
        assert not window.stop_run_button.isEnabled()
        waitUntil(lambda: window.run_status['state'] == 'stopped')
        assert not FitRun.isRunLocked(run_dir)
        assert os.path.isfile(os.path.join(run_dir, "event_nautilus.h5"))
        n_sims_before = window.run_status['n_sims']
        assert "{:d} simulations".format(n_sims_before) in window.run_label.text()

        # Resume it with another number of processes
        window.cores_box.setValue(1)
        clickRunButton(window.stop_run_button)
        assert window.run_label.text().startswith("Starting...")

        # A double click does not stop it again
        assert (window.stop_run_button.text(), window.stop_run_button.isEnabled()) == ("Stop", False)
        waitUntil(isRunning)
        window.updateRuns()
        assert window.run_label.text().startswith("Running (1 process,")
        with open(os.path.join(run_dir, FitRun.OUTPUT_FILE)) as f:
            assert "Resuming previous run" in f.read()

        # The process ends without saving its state
        window.run_processes[run_dir].kill()
        waitUntil(lambda: window.run_status['state'] == 'stopped')
        assert "ended unexpectedly" in window.run_label.text()
        assert window.stop_run_button.text() == "Resume"

    # End the process also if the test has failed
    finally:
        FitRun.stopRun(run_dir)
        waitUntil(lambda: not FitRun.isRunLocked(run_dir))
        gui.close()



@pytest.mark.skipif(len(SAMPLERS_MISSING) > 0, reason=", ".join(SAMPLERS_MISSING))
def testFailedRunIsShown(fitWindow):
    """ Check that the error of a run which fails is shown, and that it can be started again. """

    window = fitWindow
    window.run_button.click()
    run_dir = window.selectedRun()

    # Break the problem before the process has read it
    problem_path = FitRun.problemPath(run_dir)
    with open(problem_path, 'w') as f:
        f.write("{}")

    waitUntil(lambda: window.run_status['state'] == 'failed')
    assert window.run_label.text().startswith("Failed: ")
    assert RED_COLOR in window.run_label.styleSheet()
    assert window.stop_run_button.text() == "Resume"
    waitUntil(window.stop_run_button.isEnabled)
    assert not window.show_run_button.isEnabled()
    assert window.run_processes[run_dir].wait(timeout=30) == 1
