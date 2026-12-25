""" Tests of the nested sampling runs which are started from the fit window of the MetSim GUI: that a run on
the command line has the problem which was saved, and that its state is always known.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyFitRun.py -v
"""

from __future__ import print_function, division, absolute_import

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
from wmpl.Dynesty.Results import RestoredDynestyResults
from wmpl.Dynesty.Tests.SimulatedMeteors import FAINT, FAINT_START, LENGTH_NOISE, faintProblem, \
    makeConstants, observeMeteor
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

    problem = faintProblem(**kwargs)
    const = makeConstants(dict(FAINT, **FAINT_START))

    run_dir, note = FitRun.saveRun(problem, const, SimulationResults(const, *runSimulation(const)), \
        os.path.join(dir_path, "20200102_030405_trajectory.pickle"), N_PROCESSES, N_LIVE)
    assert note == ""

    return run_dir, problem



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



def testRunIsNotStartedFromAnotherSolution(tmp_path):
    """ Check that a run is refused if it would not simulate the solution of the GUI, if the solution does not
        reach all points, or if it ends too close to the last one, and that no folder is left behind.
    """

    traj_path = str(tmp_path/"event.pickle")
    const = makeConstants(dict(FAINT, **FAINT_START))
    sim_results = SimulationResults(const, *runSimulation(const))

    with pytest.raises(FitPriorsError, match="does not simulate the same meteor"):
        FitRun.saveRun(faintProblem(start=dict(FAINT_START, m_init=3.0001e-5)), const, sim_results, \
            traj_path, 1, N_LIVE)

    for m_init, h_kill, message in ((1e-6, 60000.0, "cannot be compared with all points"), \
        (3e-5, 74000.0, "Change h_kill from 74")):

        start = dict(FAINT_START, m_init=m_init, h_kill=h_kill)
        const = makeConstants(dict(FAINT, **start))
        with pytest.raises(FitPriorsError, match=message):
            FitRun.saveRun(faintProblem(start=start), const, SimulationResults(const, \
                *runSimulation(const)), traj_path, 1, N_LIVE)

    assert os.listdir(str(tmp_path)) == []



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

    def keepStatus(status_dir, values):
        states.append(values['state'])
        writeStatus(status_dir, values)

    def keepResults(dynesty_results, obs_data, flags_dict, fixed_values, *args, **kwargs):
        results.append(dynesty_results)
        assert (flags_dict, fixed_values) == (problem.flags_dict, problem.fixed_values)
        assert np.array_equal(obs_data.length, problem.obs.length)

    monkeypatch.setattr(FitRun, 'writeStatus', keepStatus)
    monkeypatch.setattr(DynestyMetSim, 'plotDynestyResults', keepResults)
    assert DynestyMetSim.runFitProblem(FitRun.problemPath(run_dir), cores=1, n_live=N_LIVE)

    # The state was saved at every step
    assert states[0] == 'running'
    assert states[-2:] == ['plotting', 'finished']
    status = FitRun.currentStatus(run_dir)
    assert (status['state'], status['stopping']) == ('finished', False)
    assert status['fit_params'] == ['v_init', 'm_init']
    assert status['n_sims'] == results[0].ncall
    assert "Finished (0:00 h, {:d} simulations)".format(results[0].ncall) in FitRun.describeStatus(status)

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
        + FitRun.PROBLEM_SUFFIX, '--fit_problem', '--fit_params', 'm_init', '--cores', '2'])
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

    # The lock cannot be seen on another computer
    assert stateAfter(60, host='other', state='running') == 'running'
    assert stateAfter(2*FitRun.OTHER_COMPUTER_TIMEOUT, host='other', state='running') == 'stopped'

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
        rng.uniform(1.0, 3.0, n_samples), 3.0 - np.abs(rng.normal(0.0, 0.1, n_samples))])

    results = RestoredDynestyResults(samples=samples, logl=np.arange(n_samples, dtype=float), \
        logwt=np.full(n_samples, -np.log(n_samples)), logz=np.zeros(n_samples), ncall=n_samples)
    summary = FitRun.summarizeResults(results, [(30000.0, 500.0), (-6.0, -4.0), (1.0, 3.0), (1.0, 3.0)], \
        {'v_init': ['norm'], 'm_init': ['log'], 'gamma': [], 'rho': []})

    assert np.allclose([summary['v_init'][key] for key in ('median', 'lower', 'upper')], \
        [30000.0, 29804.0, 30196.0], rtol=0, atol=6.0)
    assert np.allclose(np.log10([summary['m_init'][key] for key in ('median', 'lower', 'upper')]), \
        [-5.0, -5.196, -4.804], rtol=0, atol=0.006)
    assert summary['m_init']['best'] == 10**samples[-1, 1]
    assert [summary[name]['at_limit'] for name in summary] == [None, None, 'min', 'max']
