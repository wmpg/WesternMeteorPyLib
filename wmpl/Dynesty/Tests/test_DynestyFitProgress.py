""" Tests of the progress of the nautilus runs: that the ranges of the parameters go from the priors to the
result, that the time left is right, and that following a run does not change it.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyFitProgress.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import time
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from wmpl.Utils.Tests.OptionalModules import missingModuleReason

# The nested sampling is optional
for module in ('PyQt5.QtWidgets', 'dynesty', 'nautilus', 'h5py'):
    if missingModuleReason(module) is not None:
        pytest.skip(missingModuleReason(module), allow_module_level=True)

import h5py
import nautilus
import wmpl.Dynesty.FitProgress as FitProgress
import wmpl.Dynesty.FitRun as FitRun
import wmpl.Dynesty.Nautilus as Nautilus
from wmpl.Dynesty.Tests.test_DynestyNautilus import BOUNDS, FLAGS, gaussianLogLikelihood


# Priors of a model with a uniform, a logarithmic and a normal one, and the mean and the sigma of the result
MODEL_BOUNDS = [(0.0, 10.0), (-2.0, 1.0), (0.5, 5.0)]
MODEL_FLAGS = {'uniform': [], 'log': ['log'], 'norm': ['norm']}
MODEL_MEANS = [3.0, -0.5, 5.2]
MODEL_SIGMAS = [0.1, 0.02, 0.1]

# Simulations of recorded runs of real and simulated meteors: the number of parameters and of live points, and
#   the number of simulations until the run was finished
RECORDED_RUNS = ((4, 500, 29900), (6, 500, 37200), (6, 150, 21900), (5, 500, 38000), (6, 500, 41000), \
    (8, 500, 49500), (11, 500, 56304), (11, 500, 140046), (13, 1000, 105040), (6, 2000, 82000), \
    (11, 2000, 95900), (18, 2000, 144256))



def modelLogLikelihood(params, with_prior=True):
    """ Compute the likelihood of the model together with its normal prior, as in the runs.

    Arguments:
        params: [ndarray] The parameters.

    Keyword arguments:
        with_prior: [bool] Include the normal prior. True by default.

    Return:
        [float] Logarithm of the likelihood.
    """

    log_likelihood = -0.5*np.sum(((params - MODEL_MEANS)/MODEL_SIGMAS)**2)
    if with_prior:
        log_likelihood += float(Nautilus.logNormalPriors(params, MODEL_BOUNDS, MODEL_FLAGS))

    return log_likelihood



def makeSampler(n_live=300):
    """ Make a sampler of the model.

    Keyword arguments:
        n_live: [int] Number of live points. 300 by default.

    Return:
        [nautilus.Sampler] The sampler.
    """

    return nautilus.Sampler(partial(Nautilus.priorNautilus, bounds=MODEL_BOUNDS, flags_dict=MODEL_FLAGS), \
        modelLogLikelihood, n_dim=len(MODEL_BOUNDS), n_live=n_live, seed=1)



@pytest.fixture(scope='module')
def followedRun(tmp_path_factory):
    """ Run the sampler of the model until its end and follow it with a time of 1 s for every simulation.

    Return:
        (sampler, values, records): [tuple] The finished sampler, the values of all updates with the number of
            simulations, and the history.
    """

    run_dir = str(tmp_path_factory.mktemp('run'))
    progress = FitProgress.RunProgress(run_dir, MODEL_BOUNDS, MODEL_FLAGS, 2000)

    sampler, values = makeSampler(), []
    while not sampler.run(n_eff=2000, discard_exploration=True, n_like_max=(sampler.n_like + 1)):
        progress.time_next = -np.inf
        values.append((sampler.n_like, sampler.explored, progress.update(sampler, float(sampler.n_like))))

    progress.update(sampler, float(sampler.n_like), last=True)

    return sampler, values, FitProgress.readHistory(run_dir)



def testRangesGoFromThePriorToTheResult(followedRun):
    """ Check that the first ranges are the ones of the priors, that the last ones are the ones of the result,
        and that the ranges get narrower in the search without a jump at its end.
    """

    sampler, _, records = followedRun
    assert [name for name in records[0]['ranges']] == list(MODEL_FLAGS)

    # There are too few samples at first, so the ranges are the ones of the priors
    assert (records[0]['n_sims'], records[0]['explored']) == (100, False)
    quantiles = np.array(FitProgress.HISTORY_QUANTILES)
    assert np.allclose(records[0]['ranges']['uniform'], 10*quantiles)
    assert np.allclose(np.log10(records[0]['ranges']['log']), 3*quantiles - 2)
    assert np.allclose(records[0]['ranges']['norm'], norm.ppf(quantiles, loc=5.0, scale=0.5))

    # The first samples have the ranges of the priors, too, also the normal one, which is sampled uniformly
    sampler_start = makeSampler(n_live=2000)
    sampler_start.run(n_like_max=1500)
    ranges = FitProgress.currentRanges(sampler_start, MODEL_BOUNDS, MODEL_FLAGS)
    assert np.allclose(ranges['uniform'], 10*quantiles, rtol=0, atol=1.0)
    assert np.allclose(ranges['norm'], norm.ppf(quantiles, loc=5.0, scale=0.5), rtol=0, atol=0.15)

    # The result is the product of the prior and the likelihood
    assert records[-1]['explored'] and (records[-1]['n_sims'] == sampler.n_like)
    weights = np.array([0.0, 0.0, 1/0.5**2]) + 1/np.array(MODEL_SIGMAS)**2
    mean = np.array(MODEL_MEANS)
    mean[2] = (5.2/0.1**2 + 5.0/0.5**2)/weights[2]
    steps = np.array([-1.96, -0.994, 0.0, 0.994, 1.96])
    last = [records[-1]['ranges']['uniform'], np.log10(records[-1]['ranges']['log']), \
        records[-1]['ranges']['norm']]
    for i in range(3):
        assert np.allclose(last[i], mean[i] + steps*weights[i]**-0.5, rtol=0, atol=0.12*weights[i]**-0.5)

    # The ranges at the end of the search are already close to the ones of the result
    explored = np.array([record['explored'] for record in records])
    for name in ('uniform', 'norm'):
        widths = np.array([record['ranges'][name][-1] - record['ranges'][name][0] for record in records])
        assert np.all(widths[1:][~explored[1:]] < 1.25*widths[:-1][~explored[1:]])
        assert np.all(widths < 1.1*widths[0])
        assert np.isclose(widths[~explored][-1], widths[-1], rtol=0.15)

    # The best solution so far never gets worse, and it is the best simulated sample without the prior
    points = {name: [record['best'][name] for record in records] for name in MODEL_FLAGS}
    likelihoods = [modelLogLikelihood(np.array([uniform, np.log10(log), norm]), with_prior=False) for \
        uniform, log, norm in zip(*points.values())]
    assert np.all(np.diff(likelihoods) >= -1e-9)
    samples = [Nautilus.priorNautilus(cube, MODEL_BOUNDS, MODEL_FLAGS) for cube in \
        np.concatenate(sampler.points)]
    assert np.isclose(likelihoods[-1], np.max([modelLogLikelihood(params, with_prior=False) for params in \
        samples]), rtol=0, atol=1e-9)



def testTimeLeft(followedRun):
    """ Check the estimated time to the end against the real one at all times of a run, that there is none at
        the beginning, and that the finished part of the run never decreases.
    """

    sampler, values, _ = followedRun
    assert [update['time_left'] for _, _, update in values[:3]] == [None]*3
    assert values[0][2] == {'f_live': 1.0, 'progress': None, 'time_left': None}

    known = [(n_sims, update) for n_sims, _, update in values if update['time_left'] is not None]
    assert known[0][0] < 0.25*sampler.n_like

    # A simulation takes 1 s
    inside = [update['time_left'][0] <= sampler.n_like - n_sims <= update['time_left'][1] \
        for n_sims, update in known]
    assert np.mean(inside) > 0.9
    for n_sims, update in known:
        assert update['time_left'][0] <= update['time_left'][1]
        assert abs(update['progress'] - n_sims/sampler.n_like) < 0.2

    progress = [update['progress'] for _, update in known]
    assert np.all(np.diff(progress) >= 0)
    assert 0.95 < progress[-1] <= FitProgress.MAX_PROGRESS

    # There are no live points after the search
    assert all([(update['f_live'] is None) == explored for _, explored, update in values])



def testMissedSolutionsAreNoticed():
    """ Check that a run is called stuck if its final sampling takes longer than the search and hardly gets
        effective samples, but not a usual one, one with few live points or one at the beginning of it.
    """


    def isStuck(n_search, n_final, n_eff, n_dim=16, explored=True):

        return FitProgress.hasMissedSolutions(SimpleNamespace(explored=explored, n_dim=n_dim, n_eff=n_eff, \
            shell_end_exp=np.array([n_search - 100, 100]), n_like=(n_search + n_final)))


    # Three runs of real meteors which were stuck
    assert isStuck(258000, 300000, 50)
    assert isStuck(77000, 154000, 636, n_dim=17)
    assert isStuck(124000, 3000000, 43, n_dim=15)

    # Usual runs with many and with few live points
    assert not isStuck(50000, 130000, 9000)
    assert not isStuck(1700, 6400, 4100, n_dim=4)

    # The number of effective samples can also fall in a usual run
    assert not isStuck(258000, 20000, 30)
    assert not isStuck(258000, 0, 0, explored=False)



def testFollowedRunHasTheSameSamples(tmp_path, monkeypatch):
    """ Check that the checkpoint of a run which is followed, stopped and resumed has the same data as the one
        of a run without this, and that the history and the time go on when the run is resumed.
    """

    monkeypatch.setattr(Nautilus, 'logLikelihoodDynesty', gaussianLogLikelihood)
    monkeypatch.setattr(Nautilus, 'N_EFFECTIVE', 2000)
    monkeypatch.setattr(Nautilus, 'PROGRESS_INTERVAL', 0.1)
    monkeypatch.setattr(FitProgress, 'UPDATE_INTERVAL', 0.0)
    monkeypatch.setattr(FitProgress, 'MAX_UPDATE_COST', 1.0)


    def _run(name, reportProgress):
        return Nautilus.runNautilus(str(tmp_path/name), None, BOUNDS, FLAGS, {}, n_live=300, seed=1, \
            verbose=False, reportProgress=reportProgress)


    expected = _run('event1_nautilus.h5', None)

    # Stop the run once in the search and once in the final sampling
    run_dir = str(tmp_path)
    n_records, statuses = [], []
    for explored in (False, True, None):

        run_status = FitRun.RunStatus(run_dir, 1, 2000)
        run_status.followParameters(BOUNDS, FLAGS, os.path.exists(str(tmp_path/'event2_nautilus.h5')))


        def _report(sampler):
            if (sampler.explored == explored) and (len(run_status.run_progress.records) \
                > (n_records or [3])[-1] + 3):
                FitRun.stopRun(run_dir)
            return run_status.reportProgress(sampler)


        try:
            results = _run('event2_nautilus.h5', _report)
        except Nautilus.RunStopped:
            run_status.update('stopped')
            run_status.removeStopFile()

        n_records.append(len(FitProgress.readHistory(run_dir)))
        statuses.append(FitRun.readStatus(run_dir))

    assert np.array_equal(results.samples, expected.samples)
    assert np.array_equal(results.logwt, expected.logwt)
    with h5py.File(str(tmp_path/'event1_nautilus.h5'), 'r') as f1, \
        h5py.File(str(tmp_path/'event2_nautilus.h5'), 'r') as f2:

        assert list(f1['sampler']) == list(f2['sampler'])
        for name in f1['sampler']:
            if not isinstance(f1['sampler'][name], h5py.Group):
                assert np.array_equal(f1['sampler'][name][()], f2['sampler'][name][()]), name

    # The history has all parts of the run
    records = FitProgress.readHistory(run_dir)
    assert (statuses[0]['explored'], statuses[1]['explored']) == (False, True)
    assert 0 < n_records[0] < n_records[1] < n_records[2]
    for name in ('time', 'n_sims'):
        assert np.all(np.diff([record[name] for record in records]) >= 0)
    assert 0 < statuses[0]['sampling_time'] < statuses[1]['sampling_time'] < statuses[2]['sampling_time']
    assert abs(records[-1]['time'] - statuses[2]['sampling_time']) < 1.0
    assert records[-1]['n_sims'] == results.ncall



def testHistoryIsBounded(tmp_path):
    """ Check that a long run has a limited number of records, with the first and the last one. """

    sampler = makeSampler()
    sampler.run(n_like_max=1000)
    progress = FitProgress.RunProgress(str(tmp_path), MODEL_BOUNDS, MODEL_FLAGS, 2000)

    times = np.arange(10.0, 100000.0, 50.0)
    for sampling_time in times:
        progress.updateHistory(sampler, sampling_time)
        assert len(progress.records) <= FitProgress.MAX_RECORDS

    records = FitProgress.readHistory(str(tmp_path))
    record_times = np.array([record['time'] for record in records])
    assert (record_times[0], record_times[-1]) == (times[0], times[-1])
    assert len(records) > FitProgress.MAX_RECORDS/4
    assert np.max(np.diff(record_times)) < 0.05*times[-1]
    assert (tmp_path/FitProgress.HISTORY_FILE).stat().st_size < 300000



def testUpdatesTakeLittleTime(tmp_path, monkeypatch):
    """ Check that the updates are made less often if they take long. """

    sampler = makeSampler()
    sampler.run(n_like_max=100)
    progress = FitProgress.RunProgress(str(tmp_path), MODEL_BOUNDS, MODEL_FLAGS, 2000)

    monkeypatch.setattr(progress, 'updateHistory', lambda *args: time.sleep(0.2))
    time_start = time.time()
    assert progress.update(sampler, 10.0) != {}
    assert progress.time_next - time_start > 0.2/FitProgress.MAX_UPDATE_COST
    assert progress.update(sampler, 20.0) == {}

    # The last update is always made
    assert progress.update(sampler, 30.0, last=True) != {}



def testHistoryThatCannotBeWritten(tmp_path, monkeypatch, capsys):
    """ Check that a run goes on if its history cannot be written or read. """

    sampler = makeSampler()
    sampler.run(n_like_max=100)
    progress = FitProgress.RunProgress(str(tmp_path), MODEL_BOUNDS, MODEL_FLAGS, 2000)


    def _fail(*args):
        raise OSError("no space")


    monkeypatch.setattr(FitProgress, 'writeFileAtomic', _fail)
    progress.updateHistory(sampler, 10.0)
    assert len(progress.records) == 1
    assert "no space" in capsys.readouterr().out

    (tmp_path/FitProgress.HISTORY_FILE).write_text("{\"records\": [")
    assert FitProgress.readHistory(str(tmp_path)) == []



def testNewRunForgetsTheOldOne(tmp_path):
    """ Check that a run which begins again in the same folder does not go on with the time, the progress and
        the ranges of the earlier run, and that a resumed one does.
    """

    sampler = makeSampler()
    sampler.run(n_like_max=100)
    run_dir = str(tmp_path)
    history_path = tmp_path/FitProgress.HISTORY_FILE

    for resumed in (True, False):

        FitProgress.RunProgress(run_dir, MODEL_BOUNDS, MODEL_FLAGS, 2000).updateHistory(sampler, 5000.0)
        FitRun.writeStatus(run_dir, {'state': 'finished', 'sampling_time': 5000.0, 'plot_time': 100.0, \
            'progress': 0.7, 'n_sims': 9000, 'explored': True, 'description': "a fit"})

        run_status = FitRun.RunStatus(run_dir, 1, 2000)
        run_status.followParameters(MODEL_BOUNDS, MODEL_FLAGS, resumed)
        assert history_path.exists() == resumed
        run_status.update('running')

        status = FitRun.readStatus(run_dir)
        assert (status['sampling_time'] > 4000.0) == resumed
        assert ('plot_time' in status, 'n_sims' in status, status.get('progress')) == \
            (resumed, resumed, 0.7 if resumed else None)
        assert (run_status.run_progress.progress, len(run_status.run_progress.records)) == \
            ((0.7, 1) if resumed else (None, 0))
        assert status['description'] == "a fit"



def testErrorInTheProgressDoesNotEndTheRun(tmp_path, monkeypatch, capsys):
    """ Check that a run goes on after any error in the estimates, which is only printed once. """

    sampler = makeSampler()
    sampler.run(n_like_max=100)
    run_status = FitRun.RunStatus(str(tmp_path), 1, 2000)
    run_status.followParameters(MODEL_BOUNDS, MODEL_FLAGS, False)
    run_status.update('running', time_left=[10.0, 20.0])


    def _fail(*args):
        raise ZeroDivisionError("a bad estimate")


    monkeypatch.setattr(run_status.run_progress, 'timeLeft', _fail)
    for _ in range(3):
        assert run_status.reportProgress(sampler)

    printed = capsys.readouterr()
    assert (printed.out + printed.err).count("ZeroDivisionError: a bad estimate") == 1
    status = FitRun.readStatus(str(tmp_path))
    assert (status['state'], status['n_sims'], status['time_left']) == ('running', 100, None)



def testFailedSimulationsAreLeftOut():
    """ Check that there are no estimates while the live points have failed simulations, and that the ranges
        only have the others.
    """

    sampler = makeSampler()
    sampler.run(n_like_max=600)
    ranges = FitProgress.currentRanges(sampler, MODEL_BOUNDS, MODEL_FLAGS)
    sampler.log_l = [np.where(points[:, 0] < 0.5, -np.inf, log_l) for points, log_l in \
        zip(sampler.points, sampler.log_l)]

    if FitProgress.searchSimsLeft(sampler, 1.0) is not None:
        assert np.sum(np.isfinite(np.concatenate(sampler.log_l))) >= 0.84*sampler.n_live

    failed = FitProgress.currentRanges(sampler, MODEL_BOUNDS, MODEL_FLAGS)
    assert (failed is None) or (failed['uniform'][0] >= 5.0 > ranges['uniform'][0])



def testExpectedRunTime():
    """ Check that the recorded runs are in the range which is expected before the start, and that more
        processes make a run shorter.
    """

    for n_dim, n_live, n_sims in RECORDED_RUNS:

        # Take the number of simulations out of the time
        low, high = FitProgress.expectedRunTime(n_dim, n_live, 1, 100.0)
        assert low/100.0 < n_sims < high/200.0, (n_dim, n_live)
        assert high < 25*low

    low, high = FitProgress.expectedRunTime(6, 500, 1, 1.0)
    assert np.allclose(FitProgress.expectedRunTime(6, 500, 10, 1.0), [low/10, high/10], rtol=0.05)
