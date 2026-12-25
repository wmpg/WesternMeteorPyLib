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

from wmpl.Dynesty import FitRun
from wmpl.Dynesty.FitProblem import loadFitProblem, simulationDifferences
from wmpl.Dynesty.QuickFit import valuesRelativeToGround
from wmpl.Dynesty.Tests.SimulatedMeteors import FAINT, FAINT_START
from wmpl.MetSim.FitWindow import COLUMN_MAX, COLUMN_MEDIAN, COLUMN_MIN, COLUMN_RANGE, COLUMN_RESULT, \
    COLUMN_VALUE, RED_COLOR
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



def finishRun(run_dir, result=None):
    """ Save the state of a run which has finished.

    Arguments:
        run_dir: [str] Path to the folder of the run.

    Keyword arguments:
        result: [dict] Best value, median, and lower and upper limit of the range by the name of the
            parameter. RUN_RESULT by default.
    """

    summary = {}
    for name, values in (result or RUN_RESULT).items():
        summary[name] = dict(zip(('best', 'median', 'lower', 'upper'), values), \
            at_limit=('max' if name == 'm_init' else None))

    FitRun.writeStatus(run_dir, dict(FitRun.readStatus(run_dir), state='finished', n_sims=1234, \
        run_time=3720.0, result=summary))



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

    expected, _ = window.makeProblem(gui.const)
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
    assert window.runs_box.currentText() == "Run 1: v_init, m_init"
    assert (window.stop_run_button.text(), window.show_run_button.isEnabled()) == ("Resume", False)

    finishRun(run_dir)
    window.updateRuns()
    assert window.run_label.text().startswith("Finished (1:02 h, 1234 simulations)")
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
    assert "reach a limit" in window.message_label.text()
    assert "other values" not in window.message_label.text()

    # The speed is relative to the ground, as in the GUI
    result = window.fit_result
    v_best = valuesRelativeToGround(result.problem, result.values, gui.const)['v_init']
    assert float(rows['v_init'].text(COLUMN_RESULT)) == round(v_best/1000, 3)
    assert rows['v_init'].text(COLUMN_MEDIAN) == "{:.3f}".format(v_best/1000 - 0.01)
    assert rows['v_init'].foreground(COLUMN_RANGE).color() == QColor('black')

    # The GUI is not changed yet, and no run can be started from the result
    assert candidateLines(gui) == 3
    assert gui.simulation_results is sim_start
    window.run_button.click()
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
    window.run_button.click()
    assert [os.path.basename(path) for path, _ in startedRuns] == ["event_nautilus_1", "event_nautilus_2"]
    assert {name: os.path.getmtime(os.path.join(run_dir, name)) for name in os.listdir(run_dir)} == files

    # The new run is chosen
    assert window.runs_box.currentText() == "Run 2: m_init"
    assert "Finished" not in window.run_label.text()
    window.runs_box.setCurrentIndex(0)
    assert window.runs_box.currentText() == "Run 1: v_init, m_init"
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
    assert "pip install nautilus-sampler h5py" in window.message_label.text()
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
    window.run_button.click()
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
        assert (window.stop_run_button.text(), window.stop_run_button.isEnabled()) == ("Stop", True)

        # Stop it, which is only possible once
        window.stop_run_button.click()
        assert window.run_label.text().startswith("Stopping")
        assert not window.stop_run_button.isEnabled()
        waitUntil(lambda: window.run_status['state'] == 'stopped')
        assert not FitRun.isRunLocked(run_dir)
        assert os.path.isfile(os.path.join(run_dir, "event_nautilus.h5"))
        n_sims_before = window.run_status['n_sims']
        assert "{:d} simulations".format(n_sims_before) in window.run_label.text()

        # Resume it with another number of processes
        window.cores_box.setValue(1)
        window.stop_run_button.click()
        assert window.run_label.text() == "Starting..."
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
    assert (window.stop_run_button.text(), window.stop_run_button.isEnabled()) == ("Resume", True)
    assert not window.show_run_button.isEnabled()
    assert window.run_processes[run_dir].wait(timeout=30) == 1
