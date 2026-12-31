""" Tests of the nested sampling runs which are started from the fit window of the MetSim GUI: that a run on
the command line has the problem which was saved, and that its state is always known.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyFitRun.py -v
"""

from __future__ import print_function, division, absolute_import

import errno
import json
import os
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pytest

from wmpl.Utils.Tests.OptionalModules import missingModuleReason

# The nested sampling and its plots are optional
for module in ('PyQt5.QtWidgets', 'dynesty', 'nautilus', 'h5py'):
    if missingModuleReason(module) is not None:
        pytest.skip(missingModuleReason(module), allow_module_level=True)

import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
import wmpl.Dynesty.FitRun as FitRun
import wmpl.Dynesty.Nautilus as Nautilus
import wmpl.Dynesty.Plots as Plots
from wmpl.Dynesty.FitPriors import FitPriorsError
from wmpl.Dynesty.FitProblem import loadFitProblem, makeFitProblem, saveFitProblem
from wmpl.Dynesty.Priors import loadPriorsAndGenerateBounds
from wmpl.Dynesty.Results import PROBLEM_SUFFIX, RestoredDynestyResults
from wmpl.Dynesty.Tests.SimulatedMeteors import FAINT, FAINT_START, FIREBALL, LENGTH_NOISE, faintProblem, \
    makeConstants, observeMeteor, simulatedProblem
from wmpl.MetSim.GUI import SimulationResults
from wmpl.MetSim.MetSimErosion import runSimulation
from wmpl.Utils.OSTools import lockFileProcess, unlockFileProcess


# Number of processes and live points of the runs, which are given to the command line
N_PROCESSES, N_LIVE = 2, 60



def saveFaintRun(dir_path, **kwargs):
    """ Save the input files of a run of the faint meteor.

    Arguments:
        dir_path: [str] Path to the folder of the event.

    Keyword arguments:
        **kwargs: Options of faintProblem.

    Return:
        run_dir, problem: [tuple] Path to the folder of the run, and its problem.
    """

    const = makeConstants(dict(FAINT, **FAINT_START))
    problem, note = FitRun.prepareRun(faintProblem(**kwargs), simulate(const))
    assert note == ""

    run_dir = FitRun.saveRun(problem, const, os.path.join(dir_path, "20200102_030405_trajectory.pickle"), \
        N_PROCESSES, N_LIVE)

    return run_dir, problem



def simulate(const):
    """ Simulate a manual fit as the GUI.

    Arguments:
        const: [Constants object] Constants of the manual fit.

    Return:
        [SimulationResults object] The simulation.
    """

    return SimulationResults(const, *runSimulation(const))



def makeResults(samples, weights=None):
    """ Make the results of a run in the format of dynesty from given samples.

    Arguments:
        samples: [ndarray] Samples in rows, in the order of their likelihood.

    Keyword arguments:
        weights: [ndarray] Weights of the samples. None by default, which gives all the same weight.

    Return:
        [RestoredDynestyResults object] The results.
    """

    n_samples = len(samples)
    weights = np.ones(n_samples) if weights is None else weights
    logwt = np.log(weights/np.sum(weights))

    return RestoredDynestyResults(samples=samples, logl=np.arange(n_samples, dtype=float), logwt=logwt, \
        logz=np.logaddexp.accumulate(logwt), ncall=n_samples)



def runCommandLine(args):
    """ Run a program of the command line until its end.

    Arguments:
        args: [list of str] The program and its arguments.

    Return:
        code, output: [tuple] The exit code, and everything which was printed.
    """

    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, \
        cwd=FitRun.packageRoot(), timeout=120)

    return result.returncode, result.stdout



def testNamesOfTheRuns(tmp_path):
    """ Check that every run has its own folder, and that only the ones of the event are found. """

    assert FitRun.eventName("/data/20200102_030405.678_trajectory.pickle") == "20200102_030405"
    assert FitRun.eventName("Fireball_trajectory.pickle") == "Fireball"

    traj_path = str(tmp_path/"20200102_030405_trajectory.pickle")
    assert FitRun.findRuns(traj_path) == {}

    run_dir_1, _ = saveFaintRun(str(tmp_path))
    problem_path = FitRun.problemPath(run_dir_1)
    with open(problem_path) as f:
        problem_text = f.read()

    # Leave out a folder without a run, which is not used again, and a run of another event
    os.mkdir(str(tmp_path/"20200102_030405_nautilus_2"))
    os.mkdir(str(tmp_path/"20200102_030406_nautilus_7"))
    (tmp_path/"20200102_030406_nautilus_7"/"20200102_030406_fit_problem.json").write_text("{}")

    run_dir_3, _ = saveFaintRun(str(tmp_path))
    assert os.path.basename(run_dir_3) == "20200102_030405_nautilus_3"
    assert FitRun.findRuns(traj_path) == {1: run_dir_1, 3: run_dir_3}

    # The first run was not changed
    with open(problem_path) as f:
        assert f.read() == problem_text



def testRunIsNotStartedFromAnotherSolution():
    """ Check that a run is refused if it would not simulate the solution of the GUI, or if the solution does
        not reach all points.
    """

    const = makeConstants(dict(FAINT, **FAINT_START))
    with pytest.raises(FitPriorsError, match="does not simulate the same meteor"):
        FitRun.prepareRun(faintProblem(start=dict(FAINT_START, m_init=3.0001e-5)), simulate(const))

    # The mass is too small, also if nothing ends the simulation early
    start = dict(FAINT_START, m_init=1e-6)
    with pytest.raises(FitPriorsError, match="cannot be compared with all points"):
        FitRun.prepareRun(faintProblem(start=start), simulate(makeConstants(dict(FAINT, **start))))



def testKillSettingsAreLowered(tmp_path):
    """ Check that h_kill and v_kill are lowered for the run if they end the simulation too early, that the
        likelihood of the start is the one with the lower values, and that all files have them.
    """

    for number, (settings, names) in enumerate(((dict(h_kill=74000.0), ['h_kill']), \
        (dict(v_kill=23000.0), ['v_kill']), (dict(h_kill=90000.0, v_kill=23000.0), ['h_kill', 'v_kill']))):

        start = dict(FAINT_START, **settings)
        const = makeConstants(dict(FAINT, **start))
        given = faintProblem(start=start)
        problem, note = FitRun.prepareRun(given, simulate(const))

        assert list(problem.lowered) == names
        for name in names:
            assert problem.lowered[name][0] == settings[name] > problem.lowered[name][1]
            assert getattr(problem.obs, name) == problem.fixed_values[name] == problem.lowered[name][1]
            assert "The run has lowered " in note and (name in note)

        # The given problem is not changed
        assert (given.obs.h_kill, given.obs.v_kill) == (const.h_kill, const.v_kill)

        # The likelihood is the one of the same start with low values
        start_low = dict(FAINT_START, **{name: value for name, (_, value) in problem.lowered.items()})
        assert problem.start_log_likelihood == problem.logLikelihood() \
            == faintProblem(start=start_low).logLikelihood()

        # The run and its prior file have the lower values
        run_dir = FitRun.saveRun(problem, const, str(tmp_path/"event{:d}.pickle".format(number)), 1, N_LIVE)
        saved = loadFitProblem(FitRun.problemPath(run_dir))
        assert (saved.lowered, saved.start_log_likelihood) == (problem.lowered, saved.logLikelihood())
        for name, (_, value) in problem.lowered.items():
            assert "{:s},{!r},fix".format(name, value) in saved.prior_lines

    # Low values are kept
    const = makeConstants(dict(FAINT, **FAINT_START))
    problem, note = FitRun.prepareRun(faintProblem(), simulate(const))
    assert (problem.lowered, note, problem.obs.h_kill) == ({}, "", FAINT['h_kill'])



def testBestSolutionEndsEarly(tmp_path):
    """ Check that there is a warning if v_kill is only too high for the best solution of a run, and not for
        its start.
    """

    start = dict(m_init=20.0, v_init=18000.0, v_kill=1650.0)
    const = makeConstants(dict(FIREBALL, **start))
    problem, _ = FitRun.prepareRun(simulatedProblem(FIREBALL, start, ['m_init', 'v_init'], \
        faintest_magnitude=-1.0), simulate(const))
    assert problem.lowered == {}
    run_dir = FitRun.saveRun(problem, const, str(tmp_path/"event.pickle"), 1, N_LIVE)

    for m_init, warned in ((20.0, False), (FIREBALL['m_init'], True)):

        result = {name: dict(best=value, median=value, lower=0.99*value, upper=1.01*value, at_limit=None, \
            repeats_prior=False) for name, value in dict(problem.start_values, m_init=m_init).items()}
        FitRun.writeStatus(run_dir, {'state': 'finished', 'n_sims': 10, 'result': result})

        message = FitRun.loadRunResult(run_dir).message
        assert ("because of v_kill" in message) == warned



def testSameRunIsFound(tmp_path):
    """ Check that only a run which is simulating the same problem now is found. """

    traj_path = str(tmp_path/"20200102_030405_trajectory.pickle")
    run_dir, problem = saveFaintRun(str(tmp_path))
    assert FitRun.sameRuns(problem, traj_path) == []

    FitRun.writeStatus(run_dir, dict(FitRun.readStatus(run_dir), state='starting'))
    assert FitRun.sameRuns(problem, traj_path) == [1]

    # Another range is another problem
    const = makeConstants(dict(FAINT, **FAINT_START))
    other, _ = FitRun.prepareRun(faintProblem(ranges={'m_init': (1e-5, 1e-4)}), simulate(const))
    assert FitRun.sameRuns(other, traj_path) == []



def testRunOnTheCommandLine(tmp_path, monkeypatch):
    """ Check that a run has the saved problem and start, that the state, the priors and the result are saved,
        and that the result of the best sample is the one of the run.
    """

    monkeypatch.setattr(DynestyMetSim, 'N_EFFECTIVE', 300)
    monkeypatch.setattr(Nautilus, 'N_EFFECTIVE', 300)
    monkeypatch.setattr(Nautilus, 'PROGRESS_INTERVAL', 0.5)

    run_dir, problem = saveFaintRun(str(tmp_path), ranges={'m_init': (1e-5, 1e-4)})
    saved = loadFitProblem(FitRun.problemPath(run_dir))
    assert saved.start_log_likelihood == saved.logLikelihood() == problem.logLikelihood()

    states, results = [], []
    writeStatus = FitRun.writeStatus
    monkeypatch.setattr(FitRun, 'PLOT_STATUS_INTERVAL', 0.1)

    def keepStatus(status_dir, values):
        states.append((values['state'], values['sampling_time'], values.get('plot_time', 0.0)))
        writeStatus(status_dir, values)

    def keepResults(dynesty_results, obs_data, flags_dict, fixed_values, *args, **kwargs):
        results.append(dynesty_results)
        assert (flags_dict, fixed_values) == (problem.flags_dict, problem.fixed_values)
        assert np.array_equal(obs_data.length, problem.obs.length)

        # Only some samples are used for the bands
        assert kwargs['n_band_samples'] == FitRun.N_BAND_SAMPLES
        time.sleep(1.0)

    monkeypatch.setattr(FitRun, 'writeStatus', keepStatus)
    monkeypatch.setattr(DynestyMetSim, 'plotDynestyResults', keepResults)
    assert DynestyMetSim.runFitProblem(FitRun.problemPath(run_dir), cores=1, n_live=N_LIVE)

    # The state was saved at every step
    names = [name for name, _, _ in states]
    assert names[0] == 'running'
    assert names[-1] == 'finished'

    # It was saved again and again during the plots, whose time is counted separately
    n_plotting = names.count('plotting')
    assert names[-1 - n_plotting:-1] == ['plotting']*n_plotting
    assert n_plotting >= 5
    assert states[-1][1] == states[-1 - n_plotting][1]
    assert 1.0 < states[-1][2] < 1.5
    time.sleep(0.3)
    assert len(states) == len(names)
    status = FitRun.currentStatus(run_dir)
    assert (status['state'], status['stopping']) == ('finished', False)
    assert status['fit_params'] == ['v_init', 'm_init']
    assert status['n_sims'] == results[0].ncall
    assert FitRun.describeStatus(dict(status, sampling_time=600.0, plot_time=3000.0)) \
        == "Finished ({:d} simulations in 10 min, 1 h 0 min with the plots).".format(results[0].ncall)

    # The prior files give the same bounds with the usual functions
    bounds, flags_dict, fixed_values = loadPriorsAndGenerateBounds(problem.obs, \
        os.path.join(run_dir, "20200102_030405.prior"))
    assert flags_dict == problem.flags_dict
    assert np.allclose(bounds, problem.bounds, rtol=1e-12)
    assert np.isclose(bounds[list(flags_dict).index('m_init')], [-5.0, -4.0]).all()
    assert all([fixed_values[name] == value for name, value in problem.fixed_values.items() \
        if isinstance(value, float) and (name in fixed_values)])

    # The best sample gives the likelihood which was found by the run
    result = FitRun.loadRunResult(run_dir)
    best_index = np.argmax(results[0].logl)
    assert np.isclose(problem.logLikelihood(result.values), results[0].logl[best_index], rtol=1e-9)
    assert result.values['v_init'] == results[0].samples[best_index, 0]

    # The true values are in the ranges, which are relative to the ground
    for name in ('m_init', 'v_init'):
        median, lower, upper = result.posterior[name]
        assert lower < median < upper
        assert lower < FAINT[name] < upper

    # A finished run is not computed again
    with patch.object(Nautilus, 'logLikelihoodDynesty', side_effect=AssertionError("computed")):
        assert DynestyMetSim.runFitProblem(FitRun.problemPath(run_dir), cores=1, n_live=N_LIVE)
    assert np.array_equal(results[1].samples, results[0].samples)



def testFailedRuns(tmp_path, monkeypatch):
    """ Check that a run fails with a description if the simulations are different from the ones in the GUI,
        that it is finished if only the plots fail, and that a run is not started twice.
    """

    run_dir, problem = saveFaintRun(str(tmp_path))
    problem_path = FitRun.problemPath(run_dir)

    # Another process works on the run
    locked, lock_file = lockFileProcess(os.path.join(run_dir, FitRun.LOCK_FILE))
    assert locked
    code, output = runCommandLine(FitRun.runCommand(run_dir, N_PROCESSES, N_LIVE))
    assert (code == 1) and ("is already running" in output)
    unlockFileProcess(lock_file)
    assert FitRun.currentStatus(run_dir)['state'] == 'stopped'

    # The result is kept if the plots fail
    problem.start_log_likelihood = problem.logLikelihood()

    def failAfterTheSampling(*args, **kwargs):
        kwargs['run_status'].values['state'] = 'plotting'
        raise OSError("no space")

    with monkeypatch.context() as m:
        m.setattr(DynestyMetSim, 'dynestyMainRun', failAfterTheSampling)
        assert not DynestyMetSim.runFitProblem(problem_path, cores=1)
    text = FitRun.describeStatus(FitRun.currentStatus(run_dir))
    assert text.startswith("Finished") and ("Not all plots" in text) and ("OSError: no space" in text)

    # The simulations are different
    problem.start_log_likelihood *= 1 + 1e-5
    saveFitProblem(problem, problem_path)
    code, output = runCommandLine(FitRun.runCommand(run_dir, N_PROCESSES, N_LIVE))
    assert (code == 1) and ("Traceback" in output)
    text = FitRun.describeStatus(FitRun.currentStatus(run_dir))
    assert text.startswith("Failed: ValueError: The log-likelihood of the start values was")



def testOtherOptionsAreRefused():
    """ Check that options which would change the saved problem are refused on the command line. """

    code, output = runCommandLine([sys.executable, '-m', 'wmpl.Dynesty.DynestyMetSim', "event" \
        + PROBLEM_SUFFIX, '--fit_problem', '--fit_params', 'm_init', '--cores', '2'])
    assert code == 2
    assert "cannot be used with --fit_problem: fit_params" in output



def testStatusOfEndedRuns(tmp_path):
    """ Check the state if a process has ended without saving it, on this and on another computer. """

    run_dir = str(tmp_path)
    assert FitRun.currentStatus(run_dir)['state'] == 'unknown'
    assert "cannot be read" in FitRun.describeStatus(FitRun.currentStatus(run_dir))


    def stateAfter(age, host=None, **values):

        with patch.object(FitRun.time, 'time', return_value=time.time() - age), \
            patch.object(FitRun.platform, 'node', return_value=(host or FitRun.platform.node())):
            FitRun.writeStatus(run_dir, dict({'n_processes': 2}, **values))

        return FitRun.currentStatus(run_dir)['state']


    # The lock is free
    assert stateAfter(0, state='running') == 'stopped'
    assert stateAfter(0, state='plotting', n_sims=100, result={}) == 'stopped'
    assert "Resume makes the missing plots" in FitRun.describeStatus(FitRun.currentStatus(run_dir))
    assert stateAfter(0, state='finished') == 'finished'
    assert stateAfter(0, state='starting') == 'starting'

    with open(os.path.join(run_dir, FitRun.OUTPUT_FILE), 'w') as f:
        f.write("something\nImportError: no module\n\n")
    assert stateAfter(2*FitRun.START_TIMEOUT, state='starting') == 'failed'
    assert FitRun.currentStatus(run_dir)['message'] == "ImportError: no module"

    # The final sampling is stuck
    status = {'state': 'running', 'n_processes': 2, 'stopping': False, 'explored': True, 'n_eff': 43.0, \
        'n_eff_needed': 10000}
    assert "live points" not in FitRun.describeStatus(status)
    assert "with more live points" in FitRun.describeStatus(dict(status, missed_solutions=True))

    # The lock cannot be seen on another computer
    assert stateAfter(60, host='other', state='running') == 'running'
    assert stateAfter(2*FitRun.OTHER_COMPUTER_TIMEOUT, host='other', state='running') == 'stopped'

    # The lock cannot be opened in a read-only folder, but the result can be shown
    open(os.path.join(run_dir, FitRun.LOCK_FILE), 'w').close()
    with patch.object(FitRun, 'lockFileProcess', side_effect=OSError(errno.EACCES, "not allowed")):
        assert stateAfter(0, state='finished', result={}) == 'finished'
        assert stateAfter(60, state='running') == 'running'
        assert stateAfter(2*FitRun.OTHER_COMPUTER_TIMEOUT, state='running') == 'stopped'

    # The file with the state is damaged
    for text in ("[1, 2]", "{"):
        with open(os.path.join(run_dir, FitRun.STATUS_FILE), 'w') as f:
            f.write(text)
        assert FitRun.currentStatus(run_dir)['state'] == 'unknown'

    # The lock is taken
    locked, lock_file = lockFileProcess(os.path.join(run_dir, FitRun.LOCK_FILE))
    assert locked
    code = "from wmpl.Dynesty.FitRun import currentStatus; " \
        "print('STATE', currentStatus({!r})['state'])".format(run_dir)
    FitRun.writeStatus(run_dir, {'state': 'running'})
    assert "STATE running" in runCommandLine([sys.executable, '-c', code])[1]
    unlockFileProcess(lock_file)
    assert "STATE stopped" in runCommandLine([sys.executable, '-c', code])[1]



@pytest.mark.parametrize('missing', [None, 'lum', 'lag'])
def testPlotsOfThePointsOfTheGUI(tmp_path, missing):
    """ Check that the points of the GUI can be plotted, also only the light curve or the lag, and that the
        simulated lag follows the observed one if the highest points are left out.
    """

    light_curves, lengths, height_ref = observeMeteor(makeConstants(FAINT), 5.0)
    problem = makeFitProblem(makeConstants(FAINT), [] if missing == 'lum' else light_curves, \
        [] if missing == 'lag' else lengths, height_ref, fit_params=['m_init'], height_window=(0.0, 92000.0))
    obs, simulation = problem.obs, problem.simulate()
    out_dir = str(tmp_path)

    Plots.plotSimVsObsResiduals(obs, simulation, output_folder=out_dir, file_name='time')
    Plots.plotObsVsHeight(obs, simulation, output_folder=out_dir, file_name='height')
    Plots.plotSimulatedLuminousEfficiency(obs, simulation, out_dir, 'lum_eff')
    assert len(os.listdir(out_dir)) == 3

    # The length is zero well above the highest lag point
    sim_lag = Plots._compute_sim_lag(simulation, obs)
    assert Plots.lagReferenceHeight(obs) == obs.height_ref > 95000.0
    if missing != 'lag':
        n_descent = Plots.leadingFragmentDescent(simulation)
        lag_at_points = np.interp(obs.height_lag, np.flip(simulation.leading_frag_height_arr[:n_descent]), \
            np.flip(sim_lag[:n_descent]))
        assert abs(np.mean(obs.lag - lag_at_points)) < 0.5*LENGTH_NOISE
        assert np.std(obs.lag - lag_at_points) < 1.5*LENGTH_NOISE



def testRangesOfTheSamples():
    """ Check the medians and the ranges of known distributions, and that a range which reaches a limit of its
        prior is marked.
    """

    rng = np.random.default_rng(1)
    n_samples = 20000
    samples = np.column_stack([rng.normal(30000.0, 100.0, n_samples), rng.normal(-5.0, 0.1, n_samples), \
        1.0 + np.abs(rng.normal(0.0, 0.1, n_samples)), 3.0 - np.abs(rng.normal(0.0, 0.1, n_samples))])

    summary = FitRun.summarizeResults(makeResults(samples), [(500.0, 30000.0), (-6.0, -4.0), (1.0, 3.0), \
        (1.0, 3.0)], {'v_init': ['norm'], 'm_init': ['log'], 'gamma': [], 'rho': []})

    assert np.allclose([summary['v_init'][key] for key in ('median', 'lower', 'upper')], \
        [30000.0, 29804.0, 30196.0], rtol=0, atol=6.0)
    assert np.allclose(np.log10([summary['m_init'][key] for key in ('median', 'lower', 'upper')]), \
        [-5.0, -5.196, -4.804], rtol=0, atol=0.006)
    assert summary['m_init']['best'] == 10**samples[-1, 1]
    assert [summary[name]['at_limit'] for name in summary] == [None, None, 'min', 'max']
    assert not any([summary[name]['repeats_prior'] for name in summary])



def testWeightsOfTheSamples():
    """ Check that the median and the range are the ones of the weighted samples, with samples of a wide
        distribution whose weights make it narrow.
    """

    rng = np.random.default_rng(1)
    samples = rng.uniform(-10.0, 10.0, (40000, 1))
    weights = np.exp(-0.5*((samples[:, 0] - 3.0)/0.5)**2)

    summary = FitRun.summarizeResults(makeResults(samples, weights=weights), [(-10.0, 10.0)], {'gamma': []})
    assert np.allclose([summary['gamma'][key] for key in ('median', 'lower', 'upper')], [3.0, 2.02, 3.98], \
        rtol=0, atol=0.05)



def testRangesWhichRepeatThePrior():
    """ Check that a range which is about as wide as the one of its uniform, logarithmic or normal prior is
        marked, and not one which is clearly narrower.
    """

    rng = np.random.default_rng(1)
    n_samples = 20000
    bounds = [(1.0, 3.0), (-6.0, -4.0), (500.0, 30000.0)]
    flags_dict = {'gamma': [], 'm_init': ['log'], 'v_init': ['norm']}

    # Take samples of the priors, and narrower ones in the middle of them
    for width, repeats in ((1.0, True), (0.9, True), (0.7, False), (0.2, False)):

        samples = np.column_stack([2.0 + width*rng.uniform(-1.0, 1.0, n_samples), \
            -5.0 + width*rng.uniform(-1.0, 1.0, n_samples), rng.normal(30000.0, 500.0*width, n_samples)])
        summary = FitRun.summarizeResults(makeResults(samples), bounds, flags_dict)
        assert [summary[name]['repeats_prior'] for name in flags_dict] == 3*[repeats], width



def testBandsOfSomeSamples(tmp_path, monkeypatch):
    """ Check that the bands can be made from fewer samples, which are drawn in proportion to their weights,
        and that the table still uses all samples.
    """

    # Take samples of which only the second half has a weight
    rng = np.random.default_rng(1)
    n_samples = 200
    problem = faintProblem()
    values = {'v_init': rng.normal(30000.0, 20.0, n_samples)}
    for name, value in (('m_init', 2e-5), ('noise_lag', 20.0), ('noise_lum', 5.0)):
        values[name] = np.log10(value) + rng.normal(0.0, 0.01, n_samples)
    samples = np.column_stack([values[name] for name in problem.flags_dict])
    results = makeResults(samples, weights=np.where(np.arange(n_samples) < 100, 1e-30, 1.0))

    bands = Plots.posteriorBandsVsHeightParallel(results, problem.obs, problem.flags_dict, \
        problem.fixed_values, output_folder=str(tmp_path), file_name='bands', nsamples=40, n_workers=1)
    assert bands['lum_samples'].shape == (40, len(problem.obs.height_lum))
    assert np.isfinite(bands['lum_samples']).all()
    assert set(bands['samples_eq'][:, 0]) <= set(samples[100:, 0])

    # Compare the tables with the bands of all and of some samples, without printing over the tests
    monkeypatch.setattr(sys, '__stdout__', sys.stdout)
    n_simulated, tables = [], []
    makeBands = Plots.posteriorBandsVsHeightParallel

    def keepBands(**kwargs):
        bands = makeBands(**kwargs)
        n_simulated.append(len(bands['samples_eq']))
        return bands

    for n_band_samples in (None, 40):
        out_dir = tmp_path/str(n_band_samples)
        os.mkdir(str(out_dir))
        with patch.object(Plots, 'posteriorBandsVsHeightParallel', keepBands):
            Plots.plotDynestyResults(results, problem.obs, problem.flags_dict, problem.fixed_values, \
                output_folder=str(out_dir), file_name='event', cores=1, save_backup=True, \
                n_band_samples=n_band_samples)
        tables.append((out_dir/'event_results_table.tex').read_text())

    assert n_simulated == [n_samples, 40]
    assert tables[0] == tables[1]



def testPlotsOfRunsWithoutResults(tmp_path, monkeypatch, capsys):
    """ Check that nothing is plotted if all samples were rejected, and that the other plots are made if the
        mean of the samples cannot be simulated.
    """

    monkeypatch.setattr(sys, '__stdout__', sys.stdout)
    problem = faintProblem()
    values = {'v_init': 30000.0, 'm_init': np.log10(2e-5), 'noise_lag': np.log10(20.0), \
        'noise_lum': np.log10(5.0)}
    rng = np.random.default_rng(1)
    samples = np.column_stack([rng.normal(values[name], 1e-3, 50) for name in problem.flags_dict])
    args = problem.obs, problem.flags_dict, problem.fixed_values

    results = makeResults(samples)
    results['logl'][:] = -1e300
    Plots.plotDynestyResults(results, *args, output_folder=str(tmp_path), file_name='event')
    assert "None of the samples could be simulated" in capsys.readouterr().out
    assert os.listdir(str(tmp_path)) == []

    # Fail in the plots of the mean
    plotSummarySample = Plots.plotSummarySample

    def _failForTheMean(*args):
        if args[-2] == 'mean':
            raise ValueError("attempt to get argmin of an empty sequence")
        plotSummarySample(*args)

    with patch.object(Plots, 'plotSummarySample', _failForTheMean):
        Plots.plotDynestyResults(makeResults(samples), *args, output_folder=str(tmp_path), \
            file_name='event', cores=1)

    assert "The mean of the parameters could not be plotted: attempt" in capsys.readouterr().out
    plots = os.listdir(str(tmp_path/'fit_plots'))
    for name in ('best_fit', 'mode', 'median'):
        assert any(name in plot for plot in plots), name
    assert not any('mean' in plot for plot in plots)
    assert (tmp_path/'event_results_table.tex').exists()



def testPlotsDoNotNeedTheRuns():
    """ Check that the plots can be imported without the code which starts the runs. """

    code = "import sys; import wmpl.Dynesty.Plots; sys.exit('wmpl.Dynesty.FitRun' in sys.modules)"
    assert subprocess.run([sys.executable, '-c', code], cwd=FitRun.packageRoot(), \
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0



def testOldPackagesAreFound(monkeypatch):
    """ Check that a version of nautilus with which a run fails is not used, and that the command which
        updates it is given.
    """

    assert FitRun.missingPackages() == []

    versions = {'nautilus-sampler': '1.0.3', 'h5py': '3.0.0', 'dynesty': '2.1.0'}
    monkeypatch.setattr(FitRun.importlib.metadata, 'version', versions.get)
    assert FitRun.missingPackages() == ['nautilus-sampler']
    assert "pip install --upgrade nautilus-sampler" in FitRun.packagesMessage(FitRun.missingPackages())

    for version in ('1.0.4', '1.0.10', '1.1', '2.0.0rc1'):
        versions['nautilus-sampler'] = version
        assert FitRun.missingPackages() == [], version



def testNamesWithOtherLetters(tmp_path, monkeypatch):
    """ Check that the command is saved in UTF-8 on all systems, as the path can have any letter. """

    encodings = {}
    openFile = open

    def keepEncoding(file_path, *args, **kwargs):
        encodings[os.path.basename(str(file_path))] = kwargs.get('encoding')
        return openFile(file_path, *args, **kwargs)

    monkeypatch.setattr(FitRun, 'open', keepEncoding, raising=False)
    dir_path = tmp_path/u"Kri\u017eevci"
    os.mkdir(str(dir_path))
    run_dir, _ = saveFaintRun(str(dir_path))

    assert encodings[FitRun.COMMAND_FILE] == 'utf-8'
    with openFile(os.path.join(run_dir, FitRun.COMMAND_FILE), encoding='utf-8') as f:
        assert FitRun.problemPath(run_dir) in f.read()
