""" Tests of the quick fit, with simulated meteors whose parameters are known and with the example event.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyQuickFit.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import glob
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from wmpl.Utils.Tests.OptionalModules import missingModuleReason

# The GUI needs PyQt5
PYQT5_MISSING = missingModuleReason('PyQt5.QtWidgets')
if PYQT5_MISSING is not None:
    pytest.skip(PYQT5_MISSING, allow_module_level=True)

from wmpl.Dynesty import QuickFit
from wmpl.Dynesty.FitProblem import makeFitProblem
from wmpl.Dynesty.QuickFit import LOWER_H_KILL, compareWithObservations, lowestHeight, makeFitPool, \
    parseFrameRates, quickFit, startProblem
from wmpl.MetSim.GUI import FragmentationEntry, SimulationResults
from wmpl.MetSim.MetSimErosion import Constants, runSimulation
from wmpl.MetSim.Tests.ExampleGUI import EXAMPLE_PICKLE, openGUI, qtApp, saveModel
from wmpl.MetSim.VisiblePoints import VisiblePoints


# Noise of the simulated observations, and their frame rate
MAG_NOISE = 0.1
LENGTH_NOISE = 20.0
FPS = 25.0

# Meteoroid without erosion, which is simulated in a few milliseconds
FAINT = dict(v_init=30000.0, zenith_angle=np.radians(40.0), m_init=2e-5, rho=1000.0, sigma=0.02e-6, \
    erosion_on=False, disruption_on=False, h_init=120000.0, h_kill=60000.0)

# Fireball with a weak and a strong flare, whose dust is released at once
FIREBALL = dict(FAINT, v_init=18000.0, m_init=5.0, rho=3300.0, sigma=0.008e-6, gamma=1.0, h_kill=25000.0, \
    v_kill=3000.0, dt=0.01, fragmentation_on=True, fragmentation_entries=[ \
        FragmentationEntry("D", 57000.0, None, 1.0, None, None, None, 1e-7, 1e-6, 2.0), \
        FragmentationEntry("D", 47000.0, None, 5.0, None, None, None, 1e-7, 1e-6, 2.0)])

# Values of the manual fit of the faint meteor
FAINT_START = dict(m_init=3e-5, v_init=30300.0)



def makeConstants(values):
    """ Make the constants of a simulated meteor.

    Arguments:
        values: [dict] Values of the constants.

    Return:
        const: [Constants object] Constants with the default polynomial of the atmosphere density.
    """

    const = Constants()
    const.atm_density_model = 'polynomial'
    const.v_rotation = 0.0
    for name, value in copy.deepcopy(values).items():
        setattr(const, name, value)

    return const



def observeMeteor(values, faintest_magnitude):
    """ Simulate a meteor and observe it with noise from two stations.

    Arguments:
        values: [dict] Values of the constants.
        faintest_magnitude: [float] Faintest absolute magnitude which is observed.

    Return:
        light_curves, lengths, height_ref: [tuple] The points as lists of VisiblePoints objects, and the
            height at which the lengths are zero (m).
    """

    rng = np.random.default_rng(1)

    const = makeConstants(values)
    simulation = SimulationResults(const, *runSimulation(const))
    time_arr = simulation.time_arr

    visible = simulation.abs_magnitude < faintest_magnitude
    time_beg, time_end = np.min(time_arr[visible]), np.max(time_arr[visible])
    height_ref, length_ref = [np.interp(time_beg, time_arr, values_arr) for values_arr in \
        (simulation.leading_frag_height_arr, simulation.leading_frag_length_arr)]

    light_curves, lengths = [], []
    for number, station_id in enumerate(('XX0001', 'XX0002')):

        time_data = np.arange(time_beg + (number + 0.5)/(3*FPS), time_end, 1/FPS)
        height_data = np.interp(time_data, time_arr, simulation.leading_frag_height_arr)

        # Average the light over every frame
        luminosity = np.array([np.mean(simulation.luminosity_arr[np.abs(time_arr - time) < 0.5/FPS]) \
            for time in time_data])
        abs_mag_data = -2.5*np.log10(luminosity/const.P_0m) + rng.normal(0, MAG_NOISE, len(time_data))

        len_data = np.interp(time_data, time_arr, simulation.leading_frag_length_arr) - length_ref \
            + rng.normal(0, LENGTH_NOISE, len(time_data))

        light_curves.append(VisiblePoints(station_id, 'trajectory', time_data - time_beg, height_data, \
            abs_mag_data=abs_mag_data, number=number))
        lengths.append(VisiblePoints(station_id, 'trajectory', time_data - time_beg, height_data, \
            len_data=len_data, number=number))

    return light_curves, lengths, height_ref



def simulatedProblem(values, start, fit_params, faintest_magnitude=5.0, **kwargs):
    """ Make the problem of a simulated meteor with a manual fit which is not right.

    Arguments:
        values: [dict] True values of the constants.
        start: [dict] Constants which are different in the manual fit.
        fit_params: [list of str] Fitted parameters.

    Keyword arguments:
        faintest_magnitude: [float] Faintest absolute magnitude which is observed. 5 by default.
        **kwargs: Other options of makeFitProblem.

    Return:
        [FitProblem object] The problem.
    """

    light_curves, lengths, height_ref = observeMeteor(values, faintest_magnitude)

    return makeFitProblem(makeConstants(dict(values, **start)), light_curves, lengths, height_ref, \
        fit_params=fit_params, **kwargs)



def faintProblem(start=FAINT_START, **kwargs):
    """ Make the problem of the mass and the speed of the faint meteor.

    Keyword arguments:
        start: [dict] Constants which are different in the manual fit. FAINT_START by default.
        **kwargs: Other options of makeFitProblem.

    Return:
        [FitProblem object] The problem.
    """

    return simulatedProblem(FAINT, start, ['m_init', 'v_init'], **kwargs)



def runInThread(function):
    """ Run a function in another thread, as the fit window does, and wait for it.

    Arguments:
        function: [function] The function.

    Return:
        [object] Its result, or the exception which it raised.
    """

    results = []

    def _run():
        try:
            results.append(function())
        except Exception as e:
            results.append(e)


    thread = threading.Thread(target=_run)
    thread.start()
    thread.join()

    return results[0]



def testTrueValuesAreFound():
    """ Check that a fit is at least as likely as the true values, and that all results belong to the best
        values.
    """

    problem = faintProblem()
    start_values = dict(problem.start_values)

    progress = []
    result = quickFit(problem, callback=progress.append)
    truth = compareWithObservations(problem, {name: FAINT[name] for name in FAINT_START})

    assert (result.status, result.improved, result.at_limit) == ('finished', True, {})
    assert result.log_likelihood >= truth['log_likelihood'] > result.start_log_likelihood + 10
    assert np.isclose(result.values['m_init'], FAINT['m_init'], rtol=0.1)
    assert np.isclose(result.values['v_init'], FAINT['v_init'], atol=50.0)

    # The noise is the one of the points
    assert np.isclose(result.rms_mag, MAG_NOISE, rtol=0.3) and (result.rms_mag < result.start_rms_mag)
    assert np.isclose(result.rms_lag, LENGTH_NOISE, rtol=0.3) and (result.rms_lag < result.start_rms_lag)
    assert np.isclose(result.values['noise_lag'], result.rms_lag, rtol=1e-12)

    # The likelihood is the one of the nested sampling, and the problem is not changed
    assert problem.logLikelihood(result.values) == result.log_likelihood
    assert problem.start_values == start_values
    assert set(result.values) == set(start_values)

    # The progress is reported after every simulation
    assert [progress_result.n_sims for progress_result in progress] == list(range(1, result.n_sims + 1))
    assert all([progress_result.status == 'running' for progress_result in progress])
    assert np.all(np.diff([progress_result.log_likelihood for progress_result in progress]) >= 0)
    assert progress[-1].values == result.values



@pytest.mark.parametrize('rel_noise', [False, True])
def testNoiseIsTheMostLikelyOne(rel_noise):
    """ Check that no other noise inside of the ranges gives a higher likelihood of the same simulation. """

    problem = simulatedProblem(FIREBALL, dict(m_init=6.0), ['m_init'], faintest_magnitude=-5.0, \
        rel_noise=rel_noise)

    comparison = compareWithObservations(problem, {})
    noise = comparison['noise']
    assert set(noise) == set([name for name in problem.start_values if name.startswith('noise')])
    assert ('noise_lum_rel' in noise) == rel_noise
    assert problem.logLikelihood(noise) == comparison['log_likelihood'] > problem.logLikelihood()

    limits = dict(zip(problem.flags_dict, 10**np.array(problem.bounds)))
    for name in noise:
        for factor in (0.5, 0.95, 1.05, 2.0):

            value = factor*noise[name]
            if limits[name][0] <= value <= limits[name][1]:
                assert problem.logLikelihood(dict(noise, **{name: value})) < comparison['log_likelihood']



def testHeightWithTwoMinima(monkeypatch):
    """ Check that a fragment which is placed at the weaker of two flares is moved to the stronger one. """

    # The manual fit has only one entry
    start = dict(fragmentation_entries=[FragmentationEntry("D", 56800.0, None, 5.0, None, None, None, 1e-7, \
        1e-6, 2.0)])
    problem = simulatedProblem(FIREBALL, start, ['height_D0'], faintest_magnitude=-5.0, \
        ranges={'height_D0': (45000.0, 60000.0)})

    result = quickFit(problem)
    assert np.isclose(result.values['height_D0'], 47000.0, atol=300.0)

    # The least-squares fit alone stays at the other flare, which is much less likely
    monkeypatch.setattr(QuickFit.QuickFitRun, 'scanHeights', lambda self, sample: sample)
    result_local = quickFit(problem)
    assert result_local.status == 'finished'
    assert np.isclose(result_local.values['height_D0'], 57000.0, atol=500.0)
    assert result_local.log_likelihood < result.log_likelihood - 10



def testEntryWithoutAnEffectIsNotMoved():
    """ Check that an entry with too little dust to be seen stays where it is, although the likelihood is
        slightly higher at other heights.
    """

    values, start = [dict(FIREBALL, fragmentation_entries=[FragmentationEntry("D", height, None, 0.01, None, \
        None, None, 1e-7, 1e-6, 2.0)] + FIREBALL['fragmentation_entries']) for height in (62000.0, 63000.0)]
    problem = simulatedProblem(values, start, ['height_D0'], faintest_magnitude=-5.0)

    run = QuickFit.QuickFitRun(problem)
    sample = run.simulate([run.start_position])[0]
    assert run.scanHeights(sample) is run.best is sample

    highest = max([other.log_likelihood for other in run.samples.values()])
    assert sample.log_likelihood + 0.1 < highest < sample.log_likelihood + QuickFit.SCAN_GAIN

    # All later gains are taken again
    assert run.min_gain == 0



def testDerivativesAtTheEdgeOfTheCoverage():
    """ Check that the derivatives are taken in the other direction if the simulation is too short after the
        step.
    """

    sigma = 1.56*FAINT['sigma']
    problem = simulatedProblem(FAINT, dict(sigma=sigma, erosion_sigma_change=sigma), ['sigma'])
    run = QuickFit.QuickFitRun(problem)
    sample = run.simulate([run.start_position])[0]
    assert np.isfinite(sample.log_likelihood)
    assert run.simulate([run.start_position + 0.02])[0].log_likelihood == -np.inf

    jacobian, shifted = run.derivatives(sample, 0.02)
    assert np.isclose(shifted[0].position[0], run.start_position[0] - 0.02, rtol=1e-12)
    assert len(jacobian) == len(problem.residuals())
    assert np.max(np.abs(jacobian)) > 10



def testStartWhichDoesNotCoverAllPoints():
    """ Check that values are found with which the simulation covers all points, and that the reason is given
        if there are none.
    """

    # The mass is too small to reach the last points
    problem = faintProblem(dict(m_init=5e-7), ranges={'m_init': (1e-7, 1e-4)})
    assert problem.residuals() is None
    result = quickFit(problem)
    truth = compareWithObservations(problem, {'m_init': FAINT['m_init'], 'v_init': FAINT['v_init']})
    assert (result.status, result.improved) == ('finished', True)
    assert result.start_log_likelihood == -np.inf
    assert result.start_rms_mag is None
    assert result.log_likelihood >= truth['log_likelihood']
    assert "km above the lowest point" in result.message

    # Only the small mass is slow at the end
    assert (result.lowered, result.problem) == ({}, problem)

    # The simulation starts below the first point
    problem = faintProblem(dict(h_init=95000.0))
    result = quickFit(problem)
    assert (result.status, result.improved, result.values) == ('no start', False, problem.start_values)
    assert "starts at" in result.message
    assert result.log_likelihood == result.start_log_likelihood == -np.inf
    assert result.n_sims <= 50

    # An Earth grazer rises again from its lowest point at about 95 km
    r_earth = Constants().r_earth
    grazer = dict(FAINT, zenith_angle=np.arcsin((r_earth + 95e3)/(r_earth + 120e3)), m_init=1.0, \
        len_kill=2e6, dt=0.02)
    result = quickFit(simulatedProblem(grazer, {}, ['m_init'], faintest_magnitude=2.0))
    assert (result.status == 'no start') and ("rises again" in result.message)



def testKillSettingsAreLowered():
    """ Check that h_kill and v_kill are lowered if they end the simulation above the last points or close to
        them, as the mass and the speed would otherwise be changed to get around them.
    """

    # The manual fit has the true mass and speed, or a mass which is large enough to reach the last point
    for start, name in ((dict(v_kill=23000.0), 'v_kill'), (dict(m_init=2.6e-5, v_kill=23000.0), 'v_kill'), \
        (dict(h_kill=90000.0), 'h_kill')):

        problem = faintProblem(start)
        value = getattr(problem.obs, name)
        result = quickFit(problem)

        # The result is the one with a low value
        problem_low = faintProblem(dict(start, **{name: dict(v_kill=1000.0, h_kill=60000.0)[name]}))
        result_low = quickFit(problem_low)
        assert result.status == result_low.status == 'finished'
        assert result.log_likelihood == pytest.approx(result_low.log_likelihood, abs=0.1)
        assert result.values['m_init'] == pytest.approx(FAINT['m_init'], rel=0.03)

        # The settings are part of the result, and the given problem is not changed
        assert list(result.lowered) == [name]
        assert result.lowered[name][0] == value > result.lowered[name][1]
        assert "has lowered {:s} from".format(name) in result.message
        assert getattr(problem.obs, name) == value
        const = result.problem.fittedConstants(result.values, makeConstants(FAINT))
        assert getattr(const, name) == result.lowered[name][1]
        assert result.lowered.keys().isdisjoint(result_low.lowered)
        assert result_low.problem is problem_low

    # A meteor which is fast at the last point keeps its settings
    result = quickFit(faintProblem(dict(FAINT_START, v_kill=9000.0)))
    assert (result.lowered, result.improved) == ({}, True)

    # The meteor is only slow at the last point with the best values
    start = dict(m_init=20.0, v_init=18000.0, v_kill=2500.0)
    result = quickFit(simulatedProblem(FIREBALL, start, ['m_init', 'v_init'], faintest_magnitude=-1.0))
    assert result.lowered == {'v_kill': (2500.0, 1000.0)}
    assert result.values['m_init'] == pytest.approx(FIREBALL['m_init'], rel=0.03)



def testBothKillSettingsAreTooHigh():
    """ Check that v_kill is also lowered if it only ends the simulation after h_kill was lowered, and that
        h_kill is lowered by more if the simulation is further down at the last point than the meteor.
    """

    result_low = quickFit(faintProblem())
    lowest = lowestHeight(faintProblem().obs)

    # Too high settings do not change the result
    for start, names in ((dict(v_kill=23000.0, h_kill=90000.0), ['h_kill', 'v_kill']), \
        (dict(h_kill=lowest - 100.0), ['h_kill'])):

        result = quickFit(faintProblem(dict(FAINT_START, **start)))
        assert list(result.lowered) == names
        assert result.log_likelihood == pytest.approx(result_low.log_likelihood, abs=0.1)
        assert result.values['m_init'] == pytest.approx(result_low.values['m_init'], rel=1e-3)

    # The meteoroid of the manual fit is ahead, as its mass is too large
    assert result.lowered['h_kill'][1] < lowest - LOWER_H_KILL

    # The fireball is still fast at the high h_kill, and slower than v_kill at the last point. The speed alone
    #   cannot make the simulation long enough
    start = dict(v_init=17900.0, v_kill=6000.0, h_kill=60000.0)
    result = quickFit(simulatedProblem(FIREBALL, start, ['v_init'], faintest_magnitude=-1.0))
    assert (result.status, list(result.lowered)) == ('finished', ['h_kill', 'v_kill'])
    assert result.values['v_init'] == pytest.approx(FIREBALL['v_init'], abs=30.0)



def testReasonForAShortSimulation():
    """ Check that a fireball which ends at h_kill is not described as a meteor which rises again. """

    # The fragments behind the main one take the lead when it has ended, and the smallest ones fly the longest
    fireball = dict(FIREBALL, fragmentation_entries=[ \
        FragmentationEntry("F", 57000.0, 10, 20.0, None, None, None, None, None, None), \
        FragmentationEntry("F", 57000.0, 1000, 5.0, None, None, None, None, None, None)])
    problem = simulatedProblem(fireball, dict(h_kill=45000.0, v_kill=500.0), ['m_init'], \
        faintest_magnitude=-1.0)
    heights = problem.simulate({}).leading_frag_height_arr
    assert np.nanmax(np.diff(heights)) > 100

    comparison = compareWithObservations(problem, {})
    assert not comparison['uncovered']['rises']
    assert "Its simulation ends at a height of 4" in startProblem(comparison)



def testStopWhileTheSettingsAreLowered():
    """ Check that the result belongs to the settings which it names if the fit ends at any simulation. """

    start = dict(m_init=20.0, v_init=18000.0, v_kill=2500.0)
    problem = simulatedProblem(FIREBALL, start, ['m_init', 'v_init'], faintest_magnitude=-1.0)
    n_sims = quickFit(problem).n_sims

    for max_sims in range(1, n_sims + 1):
        result = quickFit(problem, max_sims=max_sims)
        assert result.n_sims <= max_sims
        assert (result.problem is problem) == (not result.lowered)
        assert result.log_likelihood == result.problem.logLikelihood(result.values)



def testFitGoesOnFromALimit():
    """ Check that a result which is at a chosen limit can be the start of a fit with the same limits. """

    # The logarithm of some limits is rounded so that the value is outside of them
    for sigma_min in (0.025e-6, 0.026e-6, 0.027e-6):

        options = dict(ranges={'sigma': (sigma_min, 0.1e-6)}, fit_params=['m_init', 'v_init', 'sigma'])
        observations = observeMeteor(FAINT, 5.0)
        const = makeConstants(dict(FAINT, sigma=0.03e-6))

        problem = makeFitProblem(const, *observations, **options)
        result = quickFit(problem)
        assert result.at_limit == {'sigma': 'min'}

        const = problem.fittedConstants(result.values, const)
        const.v_rotation = 0.0
        result_next = quickFit(makeFitProblem(const, *observations, **options))
        assert result_next.log_likelihood == pytest.approx(result.log_likelihood, abs=0.1)
        assert result_next.at_limit == {'sigma': 'min'}



def testMagnitudesWhichAreNotMeasured():
    """ Check that a light curve which is far from every simulation does not change the fit of the lag, and
        that there is a warning.
    """

    light_curves, lengths, height_ref = observeMeteor(FIREBALL, -1.0)
    for number, points in enumerate(light_curves):
        points.abs_mag_data = 6.5 + 0.001*np.sin(np.arange(len(points.time_data)) + number)

    const = makeConstants(dict(FIREBALL, m_init=7.0, v_init=18150.0))
    results = [quickFit(makeFitProblem(const, light_curves, lengths, height_ref, \
        fit_params=['m_init', 'v_init'], fit_data=fit_data)) for fit_data in (None, ('lag', ))]

    assert results[0].improved
    assert results[0].rms_lag < 1.02*results[1].rms_lag < 1.1*LENGTH_NOISE
    assert "do not follow the simulation: {:s}.".format(", ".join([points.station_id for points in \
        light_curves])) in results[0].message
    assert "do not follow" not in results[1].message



def testOneStationWithoutMeasuredMagnitudes():
    """ Check that only the station is named whose magnitudes were not measured, and none otherwise. """

    # Take a meteor which changes by a few magnitudes, which are similar to the ones not measured
    light_curves, lengths, height_ref = observeMeteor(FAINT, 5.0)
    const = makeConstants(dict(FAINT, **FAINT_START))

    result = quickFit(makeFitProblem(const, light_curves, lengths, height_ref, \
        fit_params=['m_init', 'v_init']))
    assert "do not follow" not in result.message

    light_curves[0].abs_mag_data = 3.5 + 0.2*np.sin(np.arange(len(light_curves[0].time_data)))
    result = quickFit(makeFitProblem(const, light_curves, lengths, height_ref, \
        fit_params=['m_init', 'v_init']))
    assert "do not follow the simulation: {:s}. If".format(light_curves[0].station_id) in result.message



def testNoiseOfAFewLagPoints():
    """ Check that the noise is not computed from fewer points than are needed for it. """

    problem = simulatedProblem(FIREBALL, {}, ['m_init', 'v_init'], faintest_magnitude=-1.0, \
        height_window=(50000.0, 51000.0))

    assert 2 < len(problem.obs.length) < 10
    assert problem.start_values['noise_lag'] == pytest.approx(40.0)



def testStartValuesAreKeptIfNothingIsBetter():
    """ Check that a fit which starts from the best values returns exactly these values and says so. """

    best_values = quickFit(faintProblem()).values
    problem = faintProblem(dict(m_init=best_values['m_init'], v_init=best_values['v_init']))

    result = quickFit(problem)
    assert (result.status, result.improved) == ('finished', False)
    assert "No better values" in result.message
    assert result.log_likelihood == result.start_log_likelihood
    for name in ('m_init', 'v_init'):
        assert result.values[name] == problem.start_values[name]

    # A gain which is small for the number of parameters is accepted with a note
    result = quickFit(faintProblem(dict(m_init=1.01*best_values['m_init'], v_init=best_values['v_init'])))
    assert result.improved and (result.log_likelihood < result.start_log_likelihood + 2)
    assert "hardly support" in result.message
    assert "hardly support" not in quickFit(faintProblem()).message



def testValueAtTheLimit():
    """ Check that a value outside of the range is reported to be at the limit, and that it is not left. """

    problem = faintProblem(ranges={'m_init': (2.5e-5, 6e-5), 'v_init': (28000.0, 32000.0)})
    result = quickFit(problem)

    assert result.at_limit == {'m_init': 'min'}
    assert result.limits['m_init'][0] <= result.values['m_init'] < 1.002*result.limits['m_init'][0]
    assert np.allclose(result.limits['m_init'], (2.5e-5, 6e-5), rtol=1e-12)
    assert np.allclose(result.limits['v_init'], (28000.0, 32000.0), rtol=1e-12)

    # The upper limit
    problem = faintProblem(dict(m_init=1.5e-5), ranges={'m_init': (1.2e-5, 1.6e-5)})
    assert quickFit(problem).at_limit == {'m_init': 'max'}



def testStoppedFitKeepsTheBestValues():
    """ Check that a fit which is stopped or which reaches the largest number of simulations returns the best
        values so far.
    """

    problem = faintProblem()

    stop_event = threading.Event()
    progress = []

    def _stopAfterSome(result):
        progress.append(result)
        if result.n_sims == 9:
            stop_event.set()


    result = quickFit(problem, callback=_stopAfterSome, stop_event=stop_event)
    assert (result.status, result.n_sims, result.improved) == ('stopped', 9, True)
    assert "stopped" in result.message
    assert result.log_likelihood == problem.logLikelihood(result.values)
    assert result.log_likelihood == progress[-1].log_likelihood > result.start_log_likelihood

    # The same simulations are run until the limit
    result_max = quickFit(problem, max_sims=9)
    assert (result_max.status, result_max.n_sims) == ('max_sims', 9)
    assert result_max.values == result.values
    assert "9 simulations" in result_max.message

    # Without any simulation the start values are returned
    result = quickFit(problem, stop_event=stop_event)
    assert (result.status, result.n_sims, result.improved) == ('stopped', 0, False)
    assert result.values == problem.start_values



def testFitWithAPool():
    """ Check that the fit with other processes is the same, that it can run in another thread, and that it
        ends if it is stopped or if a process is lost.
    """

    problem = faintProblem()
    expected = quickFit(problem)

    with makeFitPool(2) as pool:

        result = runInThread(lambda: quickFit(problem, pool=pool))
        assert result.values == expected.values
        assert (result.status, result.n_sims, result.log_likelihood) == ('finished', expected.n_sims, \
            expected.log_likelihood)

        # Stop during a simulation of several seconds, after which the pool can still be used
        problem_slow = faintProblem(dict(FAINT_START, dt=5e-6))
        stop_event = threading.Event()
        timer = threading.Timer(0.3, stop_event.set)
        time_start = time.time()
        timer.start()
        result = quickFit(problem_slow, pool=pool, stop_event=stop_event)
        assert (result.status, result.n_sims) == ('stopped', 0)
        assert time.time() - time_start < 1.0
        assert quickFit(problem, pool=pool).values == expected.values

        # End a process
        def _endProcess(result):
            if result.n_sims == 9:
                for process in list(pool._processes.values()):
                    process.terminate()

        result = quickFit(problem, pool=pool, callback=_endProcess)
        assert result.status == 'pool failed'
        assert "process" in result.message
        assert (result.n_sims >= 9) and result.improved
        assert result.log_likelihood == problem.logLikelihood(result.values)

    # The simulations cannot be timed in another thread without a pool
    if hasattr(signal, 'SIGALRM'):
        error = runInThread(lambda: quickFit(problem))
        assert isinstance(error, RuntimeError) and ("pool" in str(error))



@pytest.mark.skipif(not hasattr(signal, 'SIGKILL'), reason="the main process is ended with a signal")
def testProcessesEndWithTheMainProcess():
    """ Check that the processes of the pool end if the main process is killed. """

    code = "import os, signal\nfrom wmpl.Dynesty.QuickFit import makeFitPool\n" \
        "if __name__ == '__main__':\n" \
        "    pool = makeFitPool(2)\n" \
        "    list(pool.map(abs, range(8)))\n" \
        "    print('PIDS', *pool._processes, flush=True)\n" \
        "    os.kill(os.getpid(), signal.SIGKILL)"
    output = subprocess.run([sys.executable, '-c', code], stdout=subprocess.PIPE, universal_newlines=True, \
        timeout=120)
    pids = [int(pid) for pid in output.stdout.split("PIDS")[1].split()]
    assert len(pids) > 0

    # Wait for the processes to end
    time_start = time.time()
    while pids and (time.time() - time_start < 20):
        time.sleep(0.1)
        for pid in list(pids):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pids.remove(pid)

    assert pids == []



def testFrameRatesOfTheOptions():
    """ Check that the frame rates are given to all files of a station. """

    points_list = [VisiblePoints(station_id, source, np.array([]), np.array([])) for station_id, source in \
        (('XX0001', 'trajectory'), ('XX0001', 'ECSV'), ('site:2', 'trajectory'), ('XX0003', 'ECSV'))]

    assert parseFrameRates(['XX0001:25', 'site:2:12.5'], points_list) == {('trajectory', 'XX0001', 0): 25.0, \
        ('ECSV', 'XX0001', 0): 25.0, ('trajectory', 'site:2', 0): 12.5}

    for text, message in (('XX0009:25', "no station 'XX0009'"), ('XX0001:fast', "STATION:FPS")):
        with pytest.raises(ValueError, match=message):
            parseFrameRates([text], points_list)



def testCommandLine(qtApp, tmp_path):
    """ Check that the command line fits a file of the GUI without the nested samplers, and that it writes a
        new file which gives the same simulation in the GUI.
    """

    json_path = saveModel(str(tmp_path), dict(v_init=66950.0, zenith_angle=0.4956789, m_init=1e-5, \
        rho=700.0, sigma=0.023e-6, erosion_on=False, disruption_on=False, h_init=130000.0, h_kill=80000.0))
    with open(json_path) as f:
        text = f.read()

    # Run the module in the same way as with "python -m", but without the packages
    code = "import runpy, sys\nsys.modules['dynesty'] = sys.modules['nautilus'] = None\n" \
        "runpy.run_module('wmpl.Dynesty.QuickFit', run_name='__main__')"
    command = [sys.executable, '-W', 'ignore', '-c', code, EXAMPLE_PICKLE, '--metsim_json', json_path, \
        '--fit_params', 'm_init, v_init', '--cores', '1', '--fps', '01G:30']
    outputs = [subprocess.run(command + options, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, \
        universal_newlines=True) for options in ([], ['--max_sims', '12', '--notimeoffset'])]

    assert [output.returncode for output in outputs] == [0, 0], outputs[0].stdout + outputs[1].stdout
    assert "The log-likelihood has improved" in outputs[0].stdout
    assert "not converged after 12 simulations" in outputs[1].stdout
    assert "Frames per second of the light curves: 01G 30" in outputs[0].stdout

    # A file which is not a fit is refused
    other_path = str(tmp_path/"other.txt")
    with open(other_path, 'w') as f:
        f.write('{"a": 1}')
    output = subprocess.run(command[:6] + ['--metsim_json', other_path], stdout=subprocess.PIPE, \
        stderr=subprocess.STDOUT, universal_newlines=True)
    assert output.returncode == 1
    assert "is not a fit saved by the MetSim GUI" in output.stdout

    # The manual fit is not changed, and no file is replaced
    with open(json_path) as f:
        assert f.read() == text
    new_files = [os.path.join(str(tmp_path), "event_sim_fit_quick{:s}.json".format(number)) \
        for number in ("", "_2")]
    assert sorted(glob.glob(os.path.join(str(tmp_path), "*.json"))) == sorted([json_path] + new_files)

    # Fit the same points with the constants of the GUI
    gui = openGUI(str(tmp_path), json_path)
    light_curves, lengths = gui.fitPoints()
    problem = makeFitProblem(gui.const, light_curves, lengths, gui.traj.rbeg_ele, \
        fit_params=['m_init', 'v_init'], frame_rates=parseFrameRates(['01G:30'], light_curves))
    result = quickFit(problem)
    simulation = problem.simulate(result.values)

    # The saved fit has the same simulation in the GUI
    gui = openGUI(str(tmp_path), new_files[0])
    gui.runSimulationGUI()
    assert np.array_equal(gui.simulation_results.luminosity_arr, simulation.luminosity_arr)
    assert np.array_equal(gui.simulation_results.leading_frag_length_arr, simulation.leading_frag_length_arr)
    assert gui.const.fit_lag_time_offset
    assert not openGUI(str(tmp_path), new_files[1]).const.fit_lag_time_offset
