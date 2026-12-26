""" Tests of how the fit window of the MetSim GUI shows a run which goes on: its progress, the time it needs,
and the values of its parameters so far, with a simulated meteor.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimFitWindowProgress.py -v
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

from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QMessageBox, QPushButton

from wmpl.Dynesty import FitRun
from wmpl.Dynesty.FitProgress import HISTORY_FILE, expectedRunTime
from wmpl.Dynesty.Tests.SimulatedMeteors import FAINT, FAINT_START
from wmpl.MetSim.FitWidgets import COLUMN_VALUE, MESSAGE_LINES, PRIOR_COLOR, RUN_BEST, RUN_MEDIAN, \
    RUN_NAME, RUN_RANGE, RUN_START, describeConstants
from wmpl.MetSim.FitWindow import MAX_CHANGES, START_COLOR, STEP_FIT, STEP_PARAMETERS, \
    STEP_SETTINGS
from wmpl.MetSim.Tests.ExampleGUI import qtApp
from wmpl.MetSim.Tests.test_MetSimFitWindow import ENTRIES, candidateLines, fitPool, fitWindow, openFit, \
    runFit, tick
from wmpl.MetSim.Tests.test_MetSimFitWindowRuns import RUN_RESULT, answerQuestions, clickRunButton, \
    failToRead, finishRun, runRow, startedRuns
from wmpl.MetSim.Tests.test_MetSimFitWindowSteps import LARGEST_SIZE


# Best value and ranges of the parameters at the beginning, and at the end of the search
FIRST_RANGES = {'v_init': (30200.0, 29700.0, 30000.0, 30300.0, 30600.0, 30900.0), \
    'm_init': (2.5e-5, 4e-6, 1e-5, 3e-5, 1e-4, 2.2e-4), 'noise_lum': (6.0, 1.0, 2.0, 5.0, 20.0, 40.0), \
    'noise_lag': (25.0, 5.0, 10.0, 20.0, 80.0, 150.0)}
LAST_RANGES = {'v_init': (30150.0, 30050.0, 30100.0, 30140.0, 30180.0, 30230.0), \
    'm_init': (2.04e-5, 1.8e-5, 1.9e-5, 2e-5, 2.1e-5, 2.2e-5), 'noise_lum': (5.0, 4.0, 4.5, 5.1, 5.5, 6.0), \
    'noise_lag': (20.0, 18.0, 19.0, 20.5, 21.0, 23.0)}



def makeRecord(record_time, values, explored=False):
    """ Make a record of the history of a run.

    Arguments:
        record_time: [float] Time (s).
        values: [dict] Best value and the quantiles by the names of the parameters.

    Keyword arguments:
        explored: [bool] The search has ended. False by default.

    Return:
        [dict] The record.
    """

    return {'time': record_time, 'n_sims': int(10*record_time), 'explored': explored, \
        'best': {name: numbers[0] for name, numbers in values.items()}, \
        'ranges': {name: list(numbers[1:]) for name, numbers in values.items()}}



def writeProgress(run_dir, records, state='stopped', **values):
    """ Save the state and the history of a run which has not finished.

    Arguments:
        run_dir: [str] Path to the folder of the run.
        records: [list of dict] The history.

    Keyword arguments:
        state: [str] State of the run. 'stopped' by default, as there is no process.
        **values: Other values of the state.
    """

    with open(os.path.join(run_dir, HISTORY_FILE), 'w') as f:
        json.dump({'records': records}, f)

    FitRun.writeStatus(run_dir, dict(FitRun.readStatus(run_dir), state=state, \
        sampling_time=records[-1]['time'], n_sims=records[-1]['n_sims'], n_processes=2, **values))



def markedButtons(window):
    """ Find the buttons which look like the next thing to do.

    Arguments:
        window: [FitWindow object] The window.

    Return:
        [list of str] Their texts.
    """

    return [button.text() for button in window.findChildren(QPushButton) if START_COLOR in \
        button.styleSheet()]



@pytest.fixture
def runningRun(fitWindow, startedRuns, monkeypatch):
    """ Open the window with a run which has searched for ten minutes, and seems to go on.

    Return:
        window, run_dir: [tuple] The window, and the path to the folder of the run.
    """

    fitWindow.run_button.click()
    run_dir = fitWindow.selectedRun()

    # The states are used as they are saved
    monkeypatch.setattr(FitRun, 'currentStatus', lambda run_dir, process=None: dict( \
        {'stopping': False, 'fit_params': [], 'explored': False}, **FitRun.readStatus(run_dir)))

    records = [makeRecord(record_time, FIRST_RANGES) for record_time in (100.0, 300.0)]
    writeProgress(run_dir, records + [makeRecord(600.0, LAST_RANGES)], state='running', f_live=0.3, \
        progress=0.43, time_left=[610.0, 1430.0])
    fitWindow.updateRuns()

    return fitWindow, run_dir



def testProgressIsShown(runningRun):
    """ Check that the finished part, the time so far and the time left of a run are shown in the window and
        next to the button of the GUI, and that it is said when they are not known.
    """

    window, run_dir = runningRun
    gui = window.gui

    assert (window.run_bar.value(), window.run_bar.maximum()) == (43, 100)
    assert window.run_bar.text() == "Search, 43%"
    assert window.run_time_label.text() == "10 min so far, 10 to 25 min left"
    gui.updateFitState()
    assert gui.fitStateLabel.text() == "Fit running, 43%, 10 to 25 min left"

    # The time is not known yet, so the bar has no value
    status = FitRun.readStatus(run_dir)
    FitRun.writeStatus(run_dir, dict(status, progress=None, time_left=None))
    window.updateRuns()
    assert window.run_bar.maximum() == 0
    assert window.run_time_label.text() == "10 min so far, the time left is not known yet"
    gui.updateFitState()
    assert gui.fitStateLabel.text() == "Fit running"

    # Final sampling
    FitRun.writeStatus(run_dir, dict(status, explored=True, f_live=None, progress=0.9, n_eff=5000.0, \
        n_eff_needed=10000, time_left=[20.0, 50.0]))
    window.updateRuns()
    assert window.run_bar.text() == "Final samples, 90%"
    assert window.run_time_label.text() == "10 min so far, less than 1 min left"

    # A stopped run keeps what is known
    FitRun.writeStatus(run_dir, dict(status, state='stopped'))
    window.updateRuns()
    assert window.run_bar.text() == "Stopped, 43%"
    gui.updateFitState()
    assert gui.fitStateLabel.text() == "Fit stopped, 43%, 10 to 25 min left"

    # The state of a finished run can be from a version which has not saved the progress
    FitRun.writeStatus(run_dir, {name: value for name, value in status.items() if name not in ('progress', \
        'time_left')})
    finishRun(run_dir)
    window.updateRuns()
    assert window.run_bar.text() == "Finished, 100%"
    assert window.run_time_label.text() == "The simulations took 1 h 2 min"



def testValuesSoFar(runningRun):
    """ Check that the values so far are in the table and marked as preliminary until the run has finished,
        and that the speed is relative to the ground.
    """

    window, run_dir = runningRun
    table = window.run_table

    row = runRow(window, 'm_init')
    assert row.text(RUN_NAME) == "Mass, kg"
    assert [row.text(column) for column in (RUN_START, RUN_BEST, RUN_MEDIAN, RUN_RANGE)] == \
        ["3.000x10^-5", "2.040x10^-5", "2.000x10^-5", "1.800x10^-5 to 2.200x10^-5"]
    assert table.headerItem().text(RUN_RANGE) == "95% so far"
    assert row.foreground(RUN_RANGE).color() == QColor(PRIOR_COLOR)

    # The speeds of the run are in the inertial frame
    speed_row = runRow(window, 'v_init')
    difference = 30150.0 - 1000*float(speed_row.text(RUN_BEST))
    assert np.isclose(abs(difference), 50.0, rtol=0, atol=2.0)
    assert np.isclose(30140.0 - 1000*float(speed_row.text(RUN_MEDIAN)), difference, rtol=0, atol=2.0)

    # The values are updated with the history
    records = [makeRecord(600.0, LAST_RANGES), makeRecord(700.0, FIRST_RANGES)]
    writeProgress(run_dir, records, state='running')
    os.utime(os.path.join(run_dir, HISTORY_FILE), (1, 1))
    window.updateRuns()
    assert row.text(RUN_MEDIAN) == "3.000x10^-5"

    # The result is not preliminary
    finishRun(run_dir)
    window.updateRuns()
    row = runRow(window, 'm_init')
    assert table.headerItem().text(RUN_RANGE) == "95% range"
    assert row.text(RUN_MEDIAN) == "2.010x10^-5"
    assert row.foreground(RUN_MEDIAN).color() == QColor('black')



def testLivePlots(runningRun, monkeypatch):
    """ Check that there is a plot of every parameter with the range of its prior, that it is said how far the
        ranges can be trusted, and that the search is marked after its end.
    """

    window, run_dir = runningRun
    plots = window.live_plots
    axes = plots.canvas.figure.axes

    assert "Preliminary" in plots.note_label.text()
    assert [plot.get_title(loc='right') for plot in axes] == [window.run_table.topLevelItem(i).text( \
        RUN_NAME) for i in range(len(plots.run_parameters.start))]
    assert not plots.legend_label.isHidden()

    # The range of the prior is on the axis
    index = list(plots.run_parameters.start).index('m_init')
    assert np.allclose(plots.run_parameters.limits['m_init'], (6e-6, 1.5e-4))
    assert np.allclose(axes[index].get_ylim(), (6e-6, 1.5e-4))
    assert [label.get_text() for label in axes[index].get_yticklabels()] == ["$10^{-5}$", "$10^{-4}$"]
    assert axes[index].get_yscale() == 'log'
    median, best, start = axes[index].get_lines()[:3]
    assert list(median.get_ydata()) == [3e-5, 3e-5, 2e-5]
    assert list(best.get_ydata()) == [2.5e-5, 2.5e-5, 2.04e-5]
    assert start.get_ydata()[0] == FAINT_START['m_init']
    assert np.allclose(median.get_xdata(), [100/60, 5.0, 10.0])

    # Show only the ranges of now, whose ends are the ticks
    plots.zoom_checkbox.setChecked(True)
    assert np.allclose(plots.canvas.figure.axes[index].get_ylim(), [1.6e-5, 2.4e-5])
    assert np.allclose(plots.canvas.figure.axes[index].get_yticks(), [1.6e-5, 2.4e-5])
    plots.zoom_checkbox.setChecked(False)

    # The plots are not made again if nothing has changed
    figure_axes = plots.canvas.figure.axes
    window.updateRuns()
    assert plots.canvas.figure.axes == figure_axes

    # The search is marked after its end
    records = [makeRecord(100.0, FIRST_RANGES), makeRecord(600.0, LAST_RANGES), makeRecord(9000.0, \
        LAST_RANGES, explored=True)]
    writeProgress(run_dir, records, state='running', explored=True, n_eff=5000.0, n_eff_needed=10000)
    window.updateRuns()
    assert "is finished" in plots.note_label.text()
    axes = plots.canvas.figure.axes
    assert (len(axes), len(axes[0].patches)) == (len(plots.run_parameters.start), 1)
    assert axes[-1].get_xlabel() == "Time (h)"

    finishRun(run_dir)
    window.updateRuns()
    assert plots.note_label.text().startswith("Ranges during the search")

    # A run without a history has no plots
    answerQuestions(monkeypatch, QMessageBox.Ok)
    clickRunButton(window.run_button)
    assert window.selectedRun() != run_dir
    finishRun(window.selectedRun())
    window.updateRuns()
    assert plots.canvas.figure.axes == []
    assert plots.note_label.text() == "There are no ranges of this run to plot"
    assert plots.legend_label.isHidden() and plots.zoom_checkbox.isHidden()



def testLivePlotsOfTheGrains(qtApp, tmp_path, startedRuns):
    """ Check that the masses of the grains are plotted on a logarithmic axis with two powers of ten, also for
        a uniform prior and a narrow range.
    """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, fragmentation_on=True, \
        fragmentation_entries=ENTRIES))
    name = 'grain_mass_max_EF0'
    window.chooseOnly([name])
    window.parameters[name].changeKind('uniform')
    window.run_button.click()

    ranges = {name: (1.5e-10, 1.1e-10, 1.3e-10, 1.5e-10, 1.7e-10, 1.9e-10), \
        'noise_lum': LAST_RANGES['noise_lum'], 'noise_lag': LAST_RANGES['noise_lag']}
    writeProgress(window.selectedRun(), [makeRecord(100.0, ranges), makeRecord(200.0, ranges)])
    window.updateRuns()
    assert runRow(window, name).text(RUN_RANGE) == "1.10x10^-10 to 1.90x10^-10"

    for zoom, labels in ((False, ["$10^{-11}$", "$10^{-10}$", "$10^{-9}$"]), (True, ["$10^{-10}$", \
        "$10^{-9}$"])):

        window.live_plots.zoom_checkbox.setChecked(zoom)
        axes = window.live_plots.canvas.figure.axes[list(window.run_table.run_parameters.start).index(name)]
        assert axes.get_yscale() == 'log'
        assert [label.get_text() for label in axes.get_yticklabels()] == labels

    gui.close()



def testBestSolutionSoFar(runningRun, monkeypatch):
    """ Check that the best solution so far is shown in the plots of the GUI and can be accepted, without
        stopping the run.
    """

    window, run_dir = runningRun
    gui = window.gui
    status = FitRun.readStatus(run_dir)

    assert window.show_run_button.text() == "Show the best so far"
    window.show_run_button.click()
    assert window.message_label.text().startswith("The best solution of run 1 after 6000 simulations is " \
        "shown")
    assert candidateLines(gui) == 3
    assert window.fit_result.values['m_init'] == 2.04e-5

    window.accept_button.click()
    assert gui.const.m_init == 2.04e-5
    assert window.parameters['m_init'].item.text(COLUMN_VALUE) == "2.040x10^-5"
    assert FitRun.readStatus(run_dir) == status
    assert not os.path.isfile(os.path.join(run_dir, FitRun.STOP_FILE))

    # There is nothing to show before the first ranges
    answerQuestions(monkeypatch, QMessageBox.Ok)
    window.revert_button.click()
    clickRunButton(window.run_button)
    window.updateRuns()
    assert window.selectedRun() != run_dir
    assert not window.show_run_button.isEnabled()



def testFinishedRunHasAnotherSolution(runningRun):
    """ Check that a solution which was shown during a run cannot be accepted by mistake after the run has
        finished, as the table has the final result then.
    """

    window, run_dir = runningRun
    window.goToStep(STEP_FIT)
    window.show_run_button.click()
    assert markedButtons(window) == ["Accept"]

    # It can be accepted as long as there is no result
    window.updateRuns()
    assert window.accept_button.isEnabled()

    finishRun(run_dir)
    window.updateRuns()
    assert not window.accept_button.isEnabled()
    assert markedButtons(window) == ["Show the result"]
    assert window.message_label.text() == "The run has finished, but the plots of the GUI still show the " \
        "best solution of run 1 after 6000 simulations. Click Show the result to see the final one."

    # It also cannot be accepted in the second step, and the message is only written once
    window.goToStep(STEP_PARAMETERS)
    assert markedButtons(window) == ["Next >"]
    window.showMessage("other")
    window.updateRuns()
    assert (window.message_label.text(), window.accept_button.isEnabled()) == ("other", False)

    window.goToStep(STEP_FIT)
    window.show_run_button.click()
    assert window.message_label.text().startswith("The best solution of run 1 is shown")
    assert markedButtons(window) == ["Accept"]
    window.accept_button.click()
    assert window.gui.const.m_init == RUN_RESULT['m_init'][0]



def testRunFinishesWhenItIsShown(runningRun):
    """ Check that the final result is not taken for an earlier solution if the run has finished after the
        last update of the window.
    """

    window, run_dir = runningRun
    window.goToStep(STEP_FIT)
    finishRun(run_dir)
    window.show_run_button.click()
    window.updateRuns()
    assert window.message_label.text().startswith("The best solution of run 1 is shown")
    assert markedButtons(window) == ["Accept"]
    assert window.fit_result.values['m_init'] == RUN_RESULT['m_init'][0]



def testOtherRunIsChosen(runningRun, monkeypatch):
    """ Check that the solution of a run cannot be accepted while another run is chosen, whose values are in
        the table.
    """

    window, run_dir = runningRun
    answerQuestions(monkeypatch, QMessageBox.Ok)
    finishRun(run_dir)
    clickRunButton(window.run_button)
    finishRun(window.selectedRun(), result=dict(RUN_RESULT, m_init=(2.5e-5, 2.4e-5, 2.3e-5, 2.6e-5)))
    window.updateRuns()
    window.goToStep(STEP_FIT)

    window.runs_box.setCurrentIndex(0)
    window.show_run_button.click()
    shown_message = window.message_label.text()
    window.runs_box.setCurrentIndex(1)
    assert not window.accept_button.isEnabled()
    assert markedButtons(window) == ["Show the result"]
    assert "show the best solution of run 1 after 1234 simulations, and not the one of run 2" in \
        window.message_label.text()

    # It can be accepted when its run is chosen again
    window.runs_box.setCurrentIndex(0)
    assert (window.message_label.text(), window.accept_button.isEnabled()) == (shown_message, True)

    window.runs_box.setCurrentIndex(1)
    window.show_run_button.click()
    window.accept_button.click()
    assert window.gui.const.m_init == 2.5e-5

    # The result of the quick fit does not belong to a run
    runFit(window)
    window.runs_box.setCurrentIndex(0)
    assert window.accept_button.isEnabled()
    window.revert_button.click()



def testUpdateDoesNotMakeTheSummaryAgain(runningRun, monkeypatch):
    """ Check that the regular update of the runs does not make the problem again, and that the summary of the
        choices keeps its place if one of them is changed.
    """

    window, _ = runningRun
    window.show()
    window.goToStep(STEP_SETTINGS)
    window.summary_text.setFixedHeight(3*window.line_height)
    window.summary_text.verticalScrollBar().setValue(20)
    assert window.summary_text.verticalScrollBar().value() == 20

    makeProblem, problems = window.makeProblem, []
    monkeypatch.setattr(window, 'makeProblem', lambda const: problems.append(makeProblem(const)) \
        or problems[-1])
    window.updateRuns()
    assert (len(problems), window.summary_text.verticalScrollBar().value()) == (0, 20)

    window.live_points_box.setValue(500)
    assert "500 live points" in window.summary_text.toPlainText()
    assert (len(problems), window.summary_text.verticalScrollBar().value()) == (1, 20)



def testWindowWithARunFitsOnASmallScreen(runningRun):
    """ Check that the last step fits on the screen of a small laptop with the plots of a run. """

    window, _ = runningRun
    window.goToStep(STEP_FIT)
    window.showMessage("word "*100)
    window.resize(*LARGEST_SIZE)
    assert (window.minimumSizeHint().width() <= LARGEST_SIZE[0]) and (window.minimumSizeHint().height() \
        <= LARGEST_SIZE[1])
    assert (window.width() <= LARGEST_SIZE[0]) and (window.height() <= LARGEST_SIZE[1])



def testPlotsHaveMostOfTheSpace(runningRun, qtApp):
    """ Check that the plots have nearly half of the window and its whole height, that all columns of the
        table can be reached, and that a long message is scrolled and does not cover anything.
    """


    def _resize(width):
        window.resize(width, LARGEST_SIZE[1])
        for _ in range(3):
            qtApp.processEvents()


    window, _ = runningRun
    window.show()
    table, plots = window.run_table, window.live_plots

    for width in (LARGEST_SIZE[0], 110*window.char_width):

        # The plots are only shown in the last step, and have the same size when it is shown again
        for step in (STEP_FIT, STEP_PARAMETERS, STEP_FIT):
            window.goToStep(step)
            _resize(width)
            assert plots.isVisible() == (step == STEP_FIT)

        assert plots.width() > 0.44*window.width()
        assert plots.height() > 0.8*window.height()
        assert table.viewport().width() + table.horizontalScrollBar().maximum() >= sum([ \
            table.columnWidth(column) for column in range(table.columnCount())])

    _resize(LARGEST_SIZE[0])
    for text, n_lines in (("word "*300, MESSAGE_LINES), ("word", 1)):

        window.showMessage(text)
        _resize(LARGEST_SIZE[0])
        assert (window.message_area.verticalScrollBar().maximum() > 0) == (n_lines > 1)
        assert min(n_lines, 2)*window.line_height <= window.message_area.height() + 2
        assert window.message_area.height() <= n_lines*window.line_height + 2
        assert window.message_area.geometry().bottom() < window.back_button.mapTo(window, \
            window.back_button.rect().topLeft()).y()

    window.showMessage("")
    assert window.message_area.isHidden()



def testNextButtonIsMarked(runningRun, monkeypatch):
    """ Check that only the button is green with which the fit goes on, and that a second run is not
        suggested.
    """

    window, run_dir = runningRun


    def _markedButtons():
        window.updateRuns()
        return markedButtons(window)


    assert _markedButtons() == ["Next >"]
    window.goToStep(STEP_FIT)
    assert _markedButtons() == []
    assert window.run_button.text() == "New run"

    status = FitRun.readStatus(run_dir)
    FitRun.writeStatus(run_dir, dict(status, state='stopped'))
    assert _markedButtons() == ["Resume"]

    finishRun(run_dir)
    assert _markedButtons() == ["Show the result"]
    window.show_run_button.click()
    assert _markedButtons() == ["Accept"]
    window.goToStep(STEP_PARAMETERS)
    assert _markedButtons() == ["Accept"]
    window.goToStep(STEP_FIT)
    window.accept_button.click()
    assert _markedButtons() == []

    # The first run of an event
    monkeypatch.setattr(FitRun, 'findRuns', lambda traj_path: {})
    assert _markedButtons() == ["Start"]



def testTimeBeforeTheStart(fitWindow, monkeypatch):
    """ Check that the settings show how long a run will take, for the number of live points and processes,
        and that the time of a simulation is only measured for a new solution.
    """

    window = fitWindow
    window.goToStep(STEP_SETTINGS)
    assert "It will probably take " in window.summary_text.toPlainText()
    assert 0 < window.sim_time < 5

    # The parameters are the speed, the mass, and the noise of the light curve and of the lag
    n_dim = len(window.makeProblem(window.const).flags_dict)
    window.sim_time = 0.5
    window.live_points_box.setValue(500)
    window.cores_box.setValue(2)
    low, high = expectedRunTime(n_dim, 500, 2, 0.5)
    text = window.summary_text.toPlainText()
    assert "one simulation takes 0.50 s" in text
    assert "It will probably take {:s}, ".format(FitRun.durationRangeText(low, high)) in text

    # The start says what has failed
    problem = window.makeProblem(window.const)
    window.sim_time_const = None
    monkeypatch.setattr(problem, 'simulate', failToRead)
    assert "cannot be estimated" in window.describeRunTime(problem)

    # The problem can only be made with all choices
    monkeypatch.setattr(window, 'makeProblem', failToRead)
    window.updateSteps()
    assert "Data\nno access" in window.summary_text.toPlainText()



def testNumberOfDifferencesIsLimited(runningRun):
    """ Check that a run with many differences from the GUI only lists the first ones. """

    window, run_dir = runningRun
    const = window.gui.const
    names = ['rho', 'sigma', 'gamma', 'zenith_angle', 'dt', 'rho_grain', 'v_kill', 'len_kill']
    for name in names:
        setattr(const, name, 1.1*getattr(const, name))
    window.gui.updateInputBoxes()

    window.show_run_button.click()
    lines = window.message_label.text().split("\n")
    lines = lines[lines.index("Differences from the GUI:") + 1:]
    assert len(lines) == MAX_CHANGES + 1
    assert all([line.startswith("- ") for line in lines[:MAX_CHANGES]])
    assert "- Bulk density (start: 1000 kg/m^3)" in lines
    assert lines[-1] == "- and {:d} more, which are listed by Accept".format(len(names) - MAX_CHANGES)



def testNamesOfConstants(qtApp, tmp_path):
    """ Check that constants are named with words and a unit, and only once. """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, fragmentation_on=True, \
        fragmentation_entries=ENTRIES))
    const = window.const
    assert describeConstants(['m_init', 'dt', 'h_kill', 'fragmentation_on', 'fragmentation_entries'], const) \
        == ["Mass (start: 3.000x10^-5 kg)", "Time step dt (start: {:.4f} s)".format(const.dt), \
        "Height h_kill at which the simulation ends (start: {:.1f} km)".format(FAINT['h_kill']/1000), \
        "Fragmentation (start: on)", "Fragmentation entries"]

    gui.close()



def testNumberOfTickedParametersIsShown(qtApp, tmp_path):
    """ Check that a closed group shows how many of its parameters are ticked, and that the buttons open the
        groups with the parameters which they tick.
    """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, fragmentation_on=True, \
        fragmentation_entries=ENTRIES))
    group = window.groups['EF0']
    title = group.text(0)

    group.setExpanded(False)
    tick(window, 'height_EF0')
    assert group.text(0) == "{:s} (1 ticked)".format(title)
    assert "Height (EF0)" in window.count_label.toolTip()

    window.heights_button.click()
    assert group.isExpanded()
    tick(window, 'height_EF0', chosen=False)
    assert group.text(0) == title

    gui.close()



@pytest.mark.parametrize('mass, text', [(12.65, "12.65"), (0.0254, "0.02540"), (3e-5, "3.000x10^-5")])
def testPlainMasses(qtApp, tmp_path, mass, text):
    """ Check that a mass is only written with an exponent if it is very small. """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, m_init=mass))
    assert window.parameters['m_init'].item.text(COLUMN_VALUE) == text
    gui.close()
