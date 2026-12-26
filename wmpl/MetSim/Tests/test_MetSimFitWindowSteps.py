""" Tests of the steps of the fit window of the MetSim GUI: the stations, the priors and the settings, with a
simulated meteor whose parameters are known.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimFitWindowSteps.py -v
"""

from __future__ import print_function, division, absolute_import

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
from wmpl.Dynesty.FitPriors import priorsFromConstants
from wmpl.Dynesty.FitProblem import loadFitProblem
from wmpl.Dynesty.QuickFit import valuesRelativeToGround
from wmpl.Dynesty.Tests.SimulatedMeteors import FAINT_START
from wmpl.MetSim.FitWidgets import COLUMN_MAX, COLUMN_MIN, COLUMN_PRIOR, COLUMN_VALUE, RED_COLOR, \
    parameterLogAxis
from wmpl.MetSim.FitWindow import STATION_LEN, STATION_LEN_RMS, STATION_LUM, STATION_LUM_RMS, STEP_DATA, \
    STEP_FIT, STEP_PARAMETERS, STEP_SETTINGS, farStations
from wmpl.MetSim.Tests.ExampleGUI import qtApp
from wmpl.MetSim.Tests.test_MetSimFitWindow import ENTRIES, chosenNames, fitPool, fitWindow, openFit, \
    runFit, tick
from wmpl.MetSim.Tests.test_MetSimFitWindowRuns import clickRunButton, startedRuns


# Largest size of the window on the screen of a small laptop (pixels), without the bars of the system
LARGEST_SIZE = (1366, 700)



def selectParameter(window, name):
    """ Select a parameter in the table, so that its prior is shown.

    Arguments:
        window: [FitWindow object] The window.
        name: [str] Name of the parameter.

    Return:
        [PriorBox object] Box with the prior.
    """

    window.tree.setCurrentItem(window.parameters[name].item)
    assert window.prior_box.parameter is window.parameters[name]

    return window.prior_box



def chooseKind(window, name, kind):
    """ Choose the kind of the prior of a parameter in its box.

    Arguments:
        window: [FitWindow object] The window.
        name: [str] Name of the parameter.
        kind: [str] The kind.

    Return:
        [PriorBox object] Box with the prior.
    """

    box = selectParameter(window, name)
    index = box.kind_box.findData(kind)
    box.kind_box.setCurrentIndex(index)
    box.kind_box.activated.emit(index)

    return box



def typePrior(box, i, text):
    """ Type a value in the box of the prior.

    Arguments:
        box: [PriorBox object] The box.
        i: [int] 0 for the lowest value or the centre, 1 for the highest value or the sigma.
        text: [str] The text.
    """

    box.value_boxes[i].setText(text)
    box.value_boxes[i].editingFinished.emit()



def testDefaultsAreGoodForAFit(fitWindow, startedRuns):
    """ Check that a run of the mass and the speed is started by only clicking through the steps. """

    window = fitWindow
    assert window.step == STEP_DATA
    assert not window.back_button.isEnabled()

    for step in (STEP_PARAMETERS, STEP_SETTINGS, STEP_FIT):
        assert window.next_button.isEnabled() and (window.problem_label.text() == "")
        window.next_button.click()
        assert (window.step, [not page.isHidden() for page in window.pages].index(True)) == (step, step)
        assert window.step_buttons.checkedId() == step

    assert not window.next_button.isVisible()
    window.run_button.click()
    assert len(startedRuns) == 1
    problem = loadFitProblem(FitRun.problemPath(window.selectedRun()))
    assert FitRun.fittedNames(problem) == ['v_init', 'm_init']
    assert FitRun.readStatus(window.selectedRun())['n_live'] == 2000

    window.back_button.click()
    assert window.step == STEP_SETTINGS



def testStepsSayWhatIsMissing(fitWindow, startedRuns, monkeypatch):
    """ Check that every step says what is missing, and that no run is started until it is complete. """

    window, gui = fitWindow, fitWindow.gui
    light_curves, lengths = gui.visiblePoints()


    def _checkMissing(step, message):

        window.goToStep(step)
        assert message in window.problem_label.text() + window.message_label.text()
        assert not window.next_button.isEnabled()

        # The last step names the step
        window.goToStep(STEP_FIT)
        assert window.problem_label.text().startswith("Step {:d}: {:s}".format(step + 1, message[:10]))
        clickRunButton(window.run_button)
        assert message in window.message_label.text()
        assert startedRuns == []


    # No data, no stations with points, and no points between the heights
    window.lum_checkbox.setChecked(False)
    window.lag_checkbox.setChecked(False)
    _checkMissing(STEP_DATA, "Choose the light curve, the lag or both")

    window.lag_checkbox.setChecked(True)
    for row in range(2):
        window.station_table.item(row, STATION_LEN).setCheckState(Qt.Unchecked)
    _checkMissing(STEP_DATA, "No station with a lag is ticked")

    window.station_table.item(0, STATION_LEN).setCheckState(Qt.Checked)
    window.height_boxes[0][1].setText("150")
    _checkMissing(STEP_DATA, "The lag has no points between these heights")
    window.height_boxes[0][1].setText("")

    # No parameters, and a wrong prior of a parameter which is fitted
    window.chooseOnly([])
    _checkMissing(STEP_PARAMETERS, "Choose at least one parameter")
    window.parameters['rho'].item.setText(COLUMN_MIN, "5000")
    tick(window, 'm_init')
    window.goToStep(STEP_PARAMETERS)
    assert (window.problem_label.text(), window.next_button.isEnabled()) == ("", True)
    tick(window, 'rho')
    _checkMissing(STEP_PARAMETERS, "The lowest value of Bulk density, 5000, is not below the highest one")
    tick(window, 'rho', chosen=False)

    # Missing packages, which can be installed while the window is open
    monkeypatch.setattr(FitRun, 'missingPackages', lambda: ['nautilus-sampler', 'h5py'])
    _checkMissing(STEP_SETTINGS, "A run needs packages which are not installed")
    monkeypatch.setattr(FitRun, 'missingPackages', lambda: [])
    window.goToStep(STEP_SETTINGS)
    assert window.problem_label.text() == ""
    clickRunButton(window.run_button)
    assert len(startedRuns) == 1



def testWindowFitsOnASmallScreen(qtApp, tmp_path):
    """ Check that all steps fit on the screen of a small laptop, also with all settings and messages. """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, erosion_on=True, disruption_on=True, \
        fragmentation_on=True, fragmentation_entries=ENTRIES))
    window.usual_button.click()
    window.more_checkbox.setChecked(True)
    window.showMessage("word "*100)

    for step in (STEP_DATA, STEP_PARAMETERS, STEP_SETTINGS, STEP_FIT):
        window.goToStep(step)
        window.resize(*LARGEST_SIZE)
        qtApp.processEvents()
        assert (window.width() <= LARGEST_SIZE[0]) and (window.height() <= LARGEST_SIZE[1]), step

    gui.close()



def testStationsFarFromTheSimulation(fitWindow):
    """ Check that the residuals of every station are shown, that a station is named which is much further
        from the simulation than the others, and that it can be left out.
    """

    window, gui = fitWindow, fitWindow.gui
    _, lengths = gui.visiblePoints()

    # Start from the true values, so that only the noise is left
    gui.inputMassInit.setText("2e-5")
    gui.inputVelInit.setText("30")
    gui.runSimulationGUI()
    row = window.station_keys.index(lengths[1].key())
    assert float(window.station_table.item(row, STATION_LUM_RMS).text()) < 0.5
    assert float(window.station_table.item(row, STATION_LEN_RMS).text()) < 50.0
    assert "Much further" not in window.stations_label.text()

    # The residual is the same as the one of the fit of this station
    rms = gui.stationRMS()
    gui.fit_stations_off.add(('len', ) + lengths[0].key())
    assert rms[('len', ) + lengths[1].key()] == gui.fitRMS()[1][0]
    gui.fit_stations_off.clear()

    # A station with another length scale, which does not change the time offset of the other one
    gui.checkBoxLagTimeOffset.click()
    lengths[1].len_data[:] *= 1.05
    gui.runSimulationGUI()
    assert "simulation than the other stations: lag of {:s}.".format(lengths[1].station_id) \
        in window.stations_label.text()
    item = window.station_table.item(row, STATION_LEN_RMS)
    assert item.foreground().color() == QColor(RED_COLOR)

    # It is not named any more when it is left out
    window.station_table.item(row, STATION_LEN).setCheckState(Qt.Unchecked)
    assert gui.fit_stations_off == set([('len', ) + lengths[1].key()])
    assert "Much further" not in window.stations_label.text()
    assert window.station_table.item(row, STATION_LUM).checkState() == Qt.Checked



def testFarStations():
    """ Check which stations are named by their residuals. """

    rms = {('len', 'a'): 40.0, ('len', 'b'): 50.0, ('len', 'c'): 160.0, ('lum', 'a'): 0.1, \
        ('lum', 'b'): 0.6, ('lum', 'c'): np.nan}
    assert farStations(rms) == [('len', 'c'), ('lum', 'b')]

    # Small residuals and a single station are not named
    assert farStations({('len', 'a'): 1.0, ('len', 'b'): 40.0, ('lum', 'a'): 5.0}) == []



def testFittedHeightsAreShown(fitWindow):
    """ Check that the heights which are not fitted are shaded in the plots while the window is open. """

    window, gui = fitWindow, fitWindow.gui


    def _shadedHeights():
        return [patch for patch in gui.magnitudePlot.canvas.axes.patches if patch.get_facecolor()[:3] \
            == (0.0, 0.0, 0.0)]


    assert _shadedHeights() == []
    window.height_boxes[1][1].setText("100")
    window.height_boxes[1][1].editingFinished.emit()
    assert gui.fit_heights == [-np.inf, 100000.0]
    assert len(_shadedHeights()) == 1
    assert np.isclose(_shadedHeights()[0].get_extents().transformed( \
        gui.magnitudePlot.canvas.axes.transData.inverted()).y0, 100.0)

    window.close()
    assert (gui.fit_heights, _shadedHeights()) == (None, [])
    gui.openFitWindow(None)
    assert len(_shadedHeights()) == 1



def testChooseThePrior(fitWindow, startedRuns):
    """ Check that the kind and the values of a prior can be chosen, that the table shows them, and that the
        run has them.
    """

    window, gui = fitWindow, fitWindow.gui
    window.chooseOnly(['m_init', 'v_init', 'rho'])

    # The usual priors
    box = selectParameter(window, 'm_init')
    assert box.kind_box.currentData() == 'log'
    assert [value_box.text() for value_box in box.value_boxes] == ["6.000x10^-6", "1.500x10^-4"]
    assert not box.reset_button.isEnabled()
    assert box.axes.get_xscale() == 'log'
    assert "normal" == window.parameters['v_init'].item.text(COLUMN_PRIOR)
    box = selectParameter(window, 'v_init')
    assert [label.text() for label in box.value_labels] == ["Centre", "Sigma"]
    assert [value_box.text() for value_box in box.value_boxes] == ["30.300", "0.500"]

    # The black line in the plot is the value in the GUI
    assert box.axes.get_lines()[0].get_xdata()[0] == 30.3

    # Choose a narrower normal prior with another centre
    typePrior(box, 0, "30.1")
    typePrior(box, 1, "0.2")
    row = window.parameters['v_init'].item
    assert (row.text(COLUMN_MIN), row.text(COLUMN_MAX)) == ("29.500", "30.700")
    assert np.allclose(window.parameters['v_init'].limits(), (29500.0, 30700.0))

    # A uniform prior, whose limits are kept if it becomes a logarithmic one
    box = chooseKind(window, 'm_init', 'uniform')
    typePrior(box, 1, "9e-5")
    chooseKind(window, 'm_init', 'log')
    assert window.parameters['m_init'].typed == [None, "9x10^-5"]
    chooseKind(window, 'm_init', 'uniform')
    assert window.parameters['m_init'].item.text(COLUMN_PRIOR) == "uniform"
    assert window.parameters['m_init'].item.text(COLUMN_MAX) == "9x10^-5"

    # A normal prior of another parameter begins inside of the usual limits
    parameter = window.parameters['rho']
    usual_limits = parameter.limits()
    box = chooseKind(window, 'rho', 'norm')
    assert np.isclose(parameter.priorValues()[0], gui.const.rho)
    assert np.isclose(parameter.limits()[0], usual_limits[0])

    # The choices are kept after a simulation
    gui.inputMassInit.setText("4e-5")
    gui.runSimulationGUI()
    assert window.parameters['m_init'].describePrior() == "uniform, 8.000x10^-6 to 9x10^-5 kg"
    assert window.parameters['v_init'].describePrior() == "normal, 30.1 +/- 0.2 km/s"
    assert window.prior_box.parameter is window.parameters['rho']

    # They are in the summary and in the run
    window.goToStep(STEP_SETTINGS)
    assert "Speed: normal, 30.1 +/- 0.2 km/s" in window.summary_text.toPlainText()
    window.goToStep(STEP_FIT)
    window.run_button.click()
    problem = loadFitProblem(FitRun.problemPath(window.selectedRun()))
    bounds = dict(zip(problem.flags_dict, problem.bounds))
    assert problem.flags_dict['m_init'] == []
    assert np.allclose(bounds['m_init'], (8e-6, 9e-5), rtol=1e-12)
    assert problem.flags_dict['v_init'] == problem.flags_dict['rho'] == ['norm']
    assert np.isclose(bounds['v_init'][0], 200.0, rtol=1e-4)
    assert np.isclose(valuesRelativeToGround(problem, {'v_init': bounds['v_init'][1]}, gui.const)['v_init'], \
        30100.0, rtol=1e-9)
    assert "Changed priors: Mass uniform, 8.000x10^-6 to 9x10^-5 kg; Speed normal, 30.1 +/- 0.2 km/s; Bulk " \
        "density normal" in window.run_data_label.text()

    # Reset one of them
    selectParameter(window, 'v_init').reset_button.click()
    assert window.parameters['v_init'].hasUsualPrior()
    assert 'v_init' not in window.readParameters()['ranges']



def testGrainMasses(qtApp, tmp_path):
    """ Check that the masses of the grains are written and plotted as powers of ten with every kind of prior,
        and that they can be typed in the same way.
    """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, fragmentation_on=True, \
        fragmentation_entries=ENTRIES))
    parameter = window.parameters['grain_mass_max_EF0']
    assert [parameter.item.text(column) for column in (COLUMN_VALUE, COLUMN_MIN, COLUMN_MAX)] == \
        ["1.00x10^-10", "1.00x10^-11", "1.00x10^-9"]


    def _checkAxis(kind, labels):

        axes = chooseKind(window, parameter.name, kind).axes
        assert axes.get_xscale() == 'log'
        assert [label.get_text() for label in axes.get_xticklabels()] == labels
        lowest, highest = axes.get_xlim()
        assert all([lowest < tick < highest for tick in axes.get_xticks()])


    for kind in ('log', 'uniform'):
        _checkAxis(kind, ["$10^{-11}$", "$10^{-10}$", "$10^{-9}$"])

    # A narrow range has two powers of ten on its axis
    typePrior(window.prior_box, 0, "0.8x10^-10")
    typePrior(window.prior_box, 1, "3e-10")
    assert np.allclose(parameter.limits(), (0.8e-10, 3e-10), rtol=1e-12)
    assert parameter.describePrior() == "uniform, 0.8x10^-10 to 3x10^-10 kg"
    _checkAxis('log', ["$10^{-10}$", "$10^{-9}$"])

    # The axis of a wide normal prior begins above zero
    chooseKind(window, parameter.name, 'norm')
    typePrior(window.prior_box, 1, "5e-11")
    assert parameter.limits()[0] < 0
    _checkAxis('norm', ["$10^{-12}$", "$10^{-11}$", "$10^{-10}$"])

    gui.close()



def testTypingALimitOfANormalPrior(fitWindow):
    """ Check that a normal prior becomes a uniform one when a limit is typed in the table, and that nothing
        changes if the cell is only opened.
    """

    window = fitWindow
    parameter = window.parameters['v_init']
    row = parameter.item
    lowest = row.text(COLUMN_MIN)

    row.setText(COLUMN_MIN, lowest + " ")
    assert parameter.hasUsualPrior() and (row.text(COLUMN_MIN) == lowest)

    # The other limit stays the same
    typePrior(selectParameter(window, 'v_init'), 1, "0.2")
    assert (row.text(COLUMN_MIN), row.text(COLUMN_MAX)) == ("29.700", "30.900")
    row.setText(COLUMN_MIN, "29")
    assert (parameter.kind, parameter.typed) == ('uniform', ["29", "30.900"])
    assert parameter.describePrior() == "uniform, 29 to 30.900 km/s"



@pytest.mark.parametrize('kind, i, text, message', [
    ('norm', 0, "fast", "The centre of Speed is not a number: fast"),
    ('norm', 1, "0", "The sigma of Speed is not possible: 0"),
    ('norm', 1, "40", "The sigma of Speed, 40, is not below the centre, 30.3"),
    ('norm', 0, "32", "The value of Speed now, 30.3, is more than 3 sigma from the centre of the prior, 32"),
    ('log', 0, "0", "is not possible: 0"),
    ('uniform', 1, "30", "does not include the value now, 30.3")])
def testWrongPriors(fitWindow, kind, i, text, message):
    """ Check that it is said what is wrong with a prior, and that no fit is started with it. """

    window = fitWindow
    box = chooseKind(window, 'v_init', kind)
    typePrior(box, i, text)
    assert message in box.note_label.text()
    assert message in window.message_label.text()
    window.fit_button.click()
    assert window.fit_thread is None

    # The prior can be changed back
    box.reset_button.click()
    assert "black line" in box.note_label.text()
    assert window.message_label.text() == ""
    runFit(window)



def testValueCloseToALimit(fitWindow):
    """ Check that there is a warning if the value of the manual fit is close to a limit of its prior, with
        which a fit can still be started.
    """

    window = fitWindow
    box = selectParameter(window, 'm_init')
    window.parameters['m_init'].item.setText(COLUMN_MIN, window.parameters['m_init'].item.text(COLUMN_VALUE))
    assert "at the lowest value" in box.note_label.text()
    assert RED_COLOR in box.note_label.styleSheet()
    assert window.stepProblems()[STEP_PARAMETERS] == ""

    box = selectParameter(window, 'v_init')
    typePrior(box, 0, "31.5")
    assert "2.4 sigma from the centre" in box.note_label.text()
    assert window.stepProblems()[STEP_PARAMETERS] == ""



def testPriorOfAValueWithoutARange(qtApp, tmp_path):
    """ Check that a range has to be typed for a value of zero, whose prior is uniform. """

    entries = [ENTRIES[0], type(ENTRIES[1])("EF", 87000.0, 1, 0.02, 0.0, 1.0, 0.1e-6, 1e-11, 1e-10, 2.0)]
    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, fragmentation_on=True, \
        fragmentation_entries=entries))

    parameter = window.parameters['sigma_EF0']
    assert parameter.kind == 'uniform'
    window.chooseOnly(['sigma_EF0'])
    assert window.stepProblems()[STEP_PARAMETERS] == "Type the lowest value of: Ablation coefficient (EF0)."
    typePrior(selectParameter(window, 'sigma_EF0'), 0, "0")
    typePrior(window.prior_box, 1, "0.05")
    assert "at the lowest value" in window.prior_box.note_label.text()
    problem = window.makeProblem(gui.const)
    assert problem.bounds[list(problem.flags_dict).index('sigma_EF0')] == (0.0, 0.05*1e-6)

    # It is not in the set of the usual parameters
    window.usual_button.click()
    assert 'sigma_EF0' not in chosenNames(window)

    gui.close()



def testSetsOfParameters(qtApp, tmp_path):
    """ Check that the buttons tick the heights of the fragments, and the same parameters as a run from the
        command line without a choice.
    """

    gui, window = openFit(str(tmp_path), start=dict(FAINT_START, erosion_on=True, disruption_on=True, \
        fragmentation_on=True, fragmentation_entries=ENTRIES))
    window.heights_button.click()
    assert chosenNames(window) == set(['height_EF0', 'height_D0'])

    window.usual_button.click()
    _, _, sampled = priorsFromConstants(window.const, keep_settings=True)
    assert chosenNames(window) == set(sampled)
    assert ('rho' in sampled) and ('gamma' not in sampled) and ('zenith_angle' not in sampled)
    window.makeProblem(gui.const)

    gui.close()

    # There are no heights without fragmentation
    gui, window = openFit(str(tmp_path))
    assert not window.heights_button.isEnabled()
    gui.close()



def testSettings(fitWindow, startedRuns):
    """ Check that the settings of the third step are used and described. """

    window = fitWindow
    window.goToStep(STEP_SETTINGS)
    window.show()
    assert not window.noise_box.isVisible()
    window.more_checkbox.setChecked(True)
    assert window.noise_box.isVisible()

    text = window.summary_text.toPlainText()
    assert "The light curve of XX0001, XX0002 and the lag of XX0001, XX0002, at all heights." in text
    assert "Fitted parameters (2)" in text
    assert "2000 live points, and 2 simulations at the same time." in text
    assert "event_nautilus_1" in text

    window.live_points_box.setValue(400)
    window.cores_box.setValue(1)
    assert "400 live points, and 1 simulation at the same time." in window.summary_text.toPlainText()
    window.noise_box.setCurrentIndex(window.noise_box.findData(True))
    window.pick_box.setValue(0.0)

    window.run_button.click()
    run_dir = window.selectedRun()
    assert startedRuns == [(run_dir, 1)]
    problem = loadFitProblem(FitRun.problemPath(run_dir))
    assert 'noise_lum_rel' in problem.flags_dict
    assert problem.obs.pick_position == 0.0
    assert "with 400 live points. Noise of the light curve: also relative to the brightness. Position in " \
        "the frames: 0." in window.run_data_label.text()

    # The usual ones are not described
    window.noise_box.setCurrentIndex(0)
    window.pick_box.setValue(0.5)
    clickRunButton(window.run_button)
    assert window.run_data_label.text().endswith("with 400 live points.")
    problem = loadFitProblem(FitRun.problemPath(window.selectedRun()))
    assert 'noise_lum_rel' not in problem.flags_dict



def testStationsWithoutPointsAreNotNamed(fitWindow):
    """ Check that the summary only names the stations which have points at the chosen heights. """

    window = fitWindow
    light_curves, _ = window.gui.fitPoints()
    heights = {points.station_id.strip(): np.sort(points.height_data) for points in light_curves}

    # Leave the highest point of only one station
    station = max(heights, key=lambda name: heights[name][-1])
    others = [name for name in heights if name != station]
    window.height_boxes[0][1].setText(repr(float(max([heights[name][-1] for name in others]))/1000 \
        + 0.001))
    window.lag_checkbox.setChecked(False)
    window.goToStep(STEP_SETTINGS)
    text = window.summary_text.toPlainText()
    assert "The light curve of {:s}, above ".format(station) in text
    assert not any([name in text for name in others])



def testAxisOfAShortPrior(fitWindow):
    """ Check that a logarithmic prior shorter than a power of ten has its ends as ticks, and that only the
        axis of the grains is extended to the next powers of ten.
    """

    window = fitWindow
    selectParameter(window, 'gamma')
    axes = window.prior_box.axes
    parameter = window.parameters['gamma']
    lower, upper = parameter.limits()
    assert (parameter.kind, axes.get_xscale()) == ('log', 'log')
    assert upper < 10*lower
    assert np.allclose(axes.get_xticks(), [lower, upper])
    assert (lower/1.5 < axes.get_xlim()[0] < lower) and (upper < axes.get_xlim()[1] < 1.5*upper)

    for name, limits, ticks in (('gamma', [0.1, 0.9], [0.1, 0.9]), ('gamma', [0.1, 10.0], [0.1, 1.0, 10.0]), \
        ('grain_mass_max_EF0', [1e-4, 5e-4], [1e-4, 1e-3])):

        axis_limits, axis_ticks = parameterLogAxis(name, *limits)
        assert np.allclose(axis_ticks, ticks)
        assert np.allclose(axis_limits, [ticks[0], ticks[-1]])



def testRunningRunIsShownAtOnce(fitWindow, startedRuns):
    """ Check that the window is opened at the last step if there is a run which is active. """

    window, gui = fitWindow, fitWindow.gui
    window.run_button.click()
    window.goToStep(STEP_DATA)
    window.close()
    gui.openFitWindow(None)
    assert window.step == STEP_DATA

    run_dir = window.selectedRun()
    FitRun.writeStatus(run_dir, dict(FitRun.readStatus(run_dir), state='starting'))
    window.close()
    gui.openFitWindow(None)
    assert window.step == STEP_FIT
