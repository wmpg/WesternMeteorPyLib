""" Tests of the nautilus sampler: that it finds a known posterior and evidence, that its results can be used
    in place of the ones of dynesty, that a run can only be resumed with its own priors, and that the
    checkpoint of the right sampler is selected.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyNautilus.py -v
"""

from __future__ import print_function, division, absolute_import

import json
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
import wmpl.Dynesty.Nautilus as Nautilus
import wmpl.Dynesty.Plots as Plots
from wmpl.Dynesty.Results import priorVolumeFromWeights
from wmpl.Dynesty.Tests.test_DynestyGroundFrame import EXAMPLE_DIR, EXAMPLE_PICKLE


# Priors of a model with two parameters, where the second one is sampled in the logarithm
BOUNDS = [(1000.0, 3000.0), (-6.0, -4.0)]
FLAGS = {'rho': [], 'm_init': ['log']}



def gaussianLogLikelihood(guess_var, obs_metsim_obj, flags_dict, fix_var):
    """ Compute a Gaussian likelihood around rho = 1800 +/- 50 and log10(m_init) = -5.2 +/- 0.05. """

    return -0.5*((guess_var[0] - 1800)/50)**2 - 0.5*((guess_var[1] + 5.2)/0.05)**2



def testKnownPosteriorAndEvidence(tmp_path):
    """ Check the mean, the width and the evidence against the exact values, and that a finished run is loaded
        without computing the likelihood.
    """

    pytest.importorskip('nautilus')

    nautilus_file = str(tmp_path/'event_nautilus.h5')

    with patch.object(Nautilus, 'logLikelihoodDynesty', gaussianLogLikelihood):
        results = Nautilus.runNautilus(nautilus_file, None, BOUNDS, FLAGS, {'gamma': 1.0}, n_live=500, \
            seed=1, verbose=False)

    weights = results.importance_weights()
    mean = weights.dot(results.samples)
    stddev = np.sqrt(weights.dot((results.samples - mean)**2))

    assert np.isclose(np.sum(weights), 1.0)
    assert np.allclose(mean, [1800, -5.2], rtol=0, atol=[3.0, 0.003])
    assert np.allclose(stddev, [50, 0.05], rtol=0.04)

    # The evidence is the integral of the Gaussian divided by the size of the prior
    assert np.isclose(results.logz[-1], np.log(2*np.pi*50*0.05/(2000*2)), rtol=0, atol=0.05)

    # The likelihood and the prior volume are in the order used by the plots of dynesty
    assert np.all(np.diff(results.logl) >= 0)
    assert np.all(np.diff(results['logvol']) <= 0)
    assert np.isclose(results['logvol'][0], 0.0, rtol=0, atol=0.1)
    assert "ncall: {:d}".format(results.ncall) in results.summary()

    with patch.object(Nautilus, 'logLikelihoodDynesty', side_effect=AssertionError("computed")):
        restored = Nautilus.restoreNautilusResults(nautilus_file, BOUNDS, FLAGS, {'gamma': 1.0})

    assert np.array_equal(restored.samples, results.samples)
    assert np.array_equal(restored.logwt, results.logwt)



def testParametersWhichDependOnEachOther(tmp_path):
    """ Check the width and the evidence if a parameter with a normal prior and one with a uniform prior are
        only known relative to each other.
    """

    pytest.importorskip('nautilus')

    # Use a speed and a height which are not measured, but the speed is known to 1 m/s if the height is known
    bounds, flags_dict = [(500.0, 20000.0), (80000.0, 100000.0)], {'v_init': ['norm'], 'height': []}

    def _ridgeLogLikelihood(guess_var, obs_metsim_obj, flags_dict, fix_var):
        return -0.5*((guess_var[0] - 20000.0) - 0.2*(guess_var[1] - 90000.0))**2


    with patch.object(Nautilus, 'logLikelihoodDynesty', _ridgeLogLikelihood):
        results = Nautilus.runNautilus(str(tmp_path/'event_nautilus.h5'), None, bounds, flags_dict, {}, \
            n_live=300, seed=1, verbose=False)

    weights = results.importance_weights()
    mean = weights.dot(results.samples)
    stddev = np.sqrt(weights.dot((results.samples - mean)**2))

    assert np.allclose(mean, [20000.0, 90000.0], rtol=0, atol=[25.0, 125.0])
    assert np.allclose(stddev, [500.0, 2500.0], rtol=0.04)
    assert np.isclose(results.logz[-1], np.log(5.0*np.sqrt(2*np.pi)/20000.0), rtol=0, atol=0.05)

    # The likelihood is the one of the simulation, without the normal prior
    assert np.allclose(results.logl, [_ridgeLogLikelihood(sample, None, None, None) for sample in \
        results.samples], rtol=1e-6, atol=1e-6)



def testNormalPriorsInTheLikelihood():
    """ Check that the uniform samples have the normal priors with the weights from the likelihood. """

    bounds, flags_dict = [(500.0, 20000.0), (-6.0, -4.0)], {'v_init': ['norm'], 'm_init': ['log']}

    # Integrate the weights over the unit cube
    cube = (np.arange(20000) + 0.5)/20000
    params = np.array([Nautilus.priorNautilus(np.array([value, 0.25]), bounds, flags_dict) \
        for value in cube])
    weights = np.exp(Nautilus.logNormalPriors(params, bounds, flags_dict))/len(cube)

    assert np.isclose(np.sum(weights), 1.0)
    assert np.isclose(np.sum(weights*params[:, 0]), 20000.0)
    assert np.isclose(np.sum(weights*(params[:, 0] - 20000.0)**2), 500.0**2)
    assert np.allclose(params[:, 1], -5.5)



def testOlderVersionRefusesUniformSamples(tmp_path):
    """ Check that the record of a new run has another prior for an older version of the code, which compared
        the flags as they are, and the same prior for this version.
    """

    pytest.importorskip('nautilus')

    nautilus_file = str(tmp_path/'event_nautilus.h5')
    bounds, flags_dict = [(500.0, 20000.0), (-6.0, -4.0)], {'v_init': ['norm'], 'm_init': ['log']}

    # Start a run, which writes the record
    _, uniform_normal_priors = Nautilus.makeNautilusSampler(nautilus_file, None, bounds, flags_dict, {})
    assert uniform_normal_priors

    # Compare the flags with the ones an older version expects
    with open(Nautilus.priorsRecordPath(nautilus_file)) as f:
        run_sampled = json.load(f)['sampled']

    sampled = Nautilus.describePriors(bounds, flags_dict, {})['sampled']
    assert run_sampled[0] != sampled[0]
    assert run_sampled[1] == sampled[1]

    # This version takes the priors as the same
    Nautilus.checkPriorsOfTheRun(nautilus_file, bounds, flags_dict, {})



def testRunWithoutTheNormalPriorsInTheLikelihood(tmp_path, capsys):
    """ Check that a run which was started before the normal priors were in the likelihood is continued and
        loaded in its own way.
    """

    pytest.importorskip('nautilus')

    nautilus_file = str(tmp_path/'event_nautilus.h5')
    bounds, flags_dict = [(500.0, 20000.0), (-6.0, -4.0)], {'v_init': ['norm'], 'm_init': ['log']}

    # Write the record of the priors as it was written before
    with open(Nautilus.priorsRecordPath(nautilus_file), 'w') as f:
        json.dump(dict(Nautilus.describePriors(bounds, flags_dict, {}), n_live=300), f)

    def _logLikelihood(guess_var, obs_metsim_obj, flags_dict, fix_var):
        return -0.5*((guess_var[0] - 20500.0)/500.0)**2 - 0.5*((guess_var[1] + 5.2)/0.05)**2


    with patch.object(Nautilus, 'logLikelihoodDynesty', _logLikelihood):

        # Start the run as it was started before, so that there is a checkpoint
        Nautilus.nautilus.Sampler(Nautilus.priorDynesty, _logLikelihood, n_dim=2, \
            prior_kwargs={'bounds': bounds, 'flags_dict': flags_dict}, \
            likelihood_kwargs={'obs_metsim_obj': None, 'flags_dict': flags_dict, 'fix_var': {}}, \
            seed=1, filepath=nautilus_file, n_live=300).run(n_like_max=1000)

        results = Nautilus.runNautilus(nautilus_file, None, bounds, flags_dict, {}, verbose=False)

    assert "started with an older version" in capsys.readouterr().out

    weights = results.importance_weights()
    mean = weights.dot(results.samples)
    stddev = np.sqrt(weights.dot((results.samples - mean)**2))

    assert np.allclose(mean, [20250.0, -5.2], rtol=0, atol=[15.0, 0.003])
    assert np.allclose(stddev, [500.0/np.sqrt(2), 0.05], rtol=0.04)
    assert np.allclose(results.logl, [_logLikelihood(sample, None, None, None) for sample in \
        results.samples], rtol=1e-6, atol=1e-6)



def testPriorVolumeFromWeights():
    """ Check the prior volume of three samples, and that a sample without a likelihood has no volume. """

    logl = np.array([-np.inf, -3.0, -2.0, -1.0])
    logwt = np.log([1.0, 0.5, 0.3, 0.2]) + logl

    assert np.allclose(np.exp(priorVolumeFromWeights(logl, logwt)), [1.0, 1.0, 0.5, 0.2])

    # Dynesty has -1e300 instead of -inf
    logl[0] = -1e300
    logwt[0] = logl[0]
    assert np.allclose(np.exp(priorVolumeFromWeights(logl, logwt)), [1.0, 1.0, 0.5, 0.2])



def testUnfinishedRun(tmp_path):
    """ Check that a run interrupted after the search still has the right posterior, and that it can be loaded
        while another process has the checkpoint open, which does not change the checkpoint.
    """

    nautilus = pytest.importorskip('nautilus')

    nautilus_file = str(tmp_path/'event_nautilus.h5')
    original_run = nautilus.Sampler.run

    def runTheSearch(sampler, **kwargs):
        """ Stop the run when the search ends, and continue it with a few samples. """

        kwargs.update(n_eff=0, n_shell=0)
        original_run(sampler, **kwargs)
        kwargs.update(n_eff=Nautilus.N_EFFECTIVE, n_like_max=sampler.n_like + 1)
        original_run(sampler, **kwargs)

        # There are regions without a new sample
        assert sampler.explored
        assert np.any(sampler.shell_n == 0)


    with patch.object(Nautilus, 'logLikelihoodDynesty', gaussianLogLikelihood), \
        patch.object(nautilus.Sampler, 'run', runTheSearch):

        Nautilus.runNautilus(nautilus_file, None, BOUNDS, FLAGS, {}, n_live=500, seed=1, verbose=False)

    with open(nautilus_file, 'rb') as f:
        checkpoint = f.read()

    # Load the results while the run writes to the checkpoint
    with Nautilus.h5py.File(nautilus_file, 'r+'):
        results = Nautilus.restoreNautilusResults(nautilus_file, BOUNDS, FLAGS, {})

    with open(nautilus_file, 'rb') as f:
        assert f.read() == checkpoint

    mean = results.importance_weights().dot(results.samples)
    assert np.allclose(mean, [1800, -5.2], rtol=0, atol=[10.0, 0.01])
    assert np.isclose(results.logz[-1], np.log(2*np.pi*50*0.05/(2000*2)), rtol=0, atol=0.2)
    assert "not finished" in results.summary()



def testStoppedRunGoesOnAsBefore(tmp_path, monkeypatch):
    """ Check that the reports of the progress and a stop with a later resume do not change the samples. """

    pytest.importorskip('nautilus')

    monkeypatch.setattr(Nautilus, 'logLikelihoodDynesty', gaussianLogLikelihood)
    monkeypatch.setattr(Nautilus, 'N_EFFECTIVE', 2000)
    monkeypatch.setattr(Nautilus, 'PROGRESS_INTERVAL', 0.1)


    def runWithReports(name, reportProgress):

        return Nautilus.runNautilus(str(tmp_path/name), None, BOUNDS, FLAGS, {}, n_live=300, seed=1, \
            verbose=False, reportProgress=reportProgress)


    expected = runWithReports('event1_nautilus.h5', None)

    # Stop the run in the search and in the final sampling
    explored = []

    def stopTwice(sampler):

        explored.append(bool(sampler.explored))
        return not ((len(explored) == 2) or (sampler.explored and (explored.count(True) == 1)))

    n_stops = 0
    while True:
        try:
            results = runWithReports('event2_nautilus.h5', stopTwice)
            break
        except Nautilus.RunStopped:
            n_stops += 1

    assert (n_stops == 2) and (not explored[1])
    assert np.array_equal(results.samples, expected.samples)
    assert np.array_equal(results.logwt, expected.logwt)



def testNoteOfMissedSolutions(tmp_path, monkeypatch, capsys):
    """ Check that a run prints the advice to use more live points once if it is stuck, and only then, and
        that this does not change the samples.
    """

    pytest.importorskip('nautilus')

    monkeypatch.setattr(Nautilus, 'logLikelihoodDynesty', gaussianLogLikelihood)
    monkeypatch.setattr(Nautilus, 'N_EFFECTIVE', 2000)

    results = []
    for name, isStuck in (('usual', Nautilus.hasMissedSolutions), \
        ('stuck', lambda sampler: sampler.explored)):

        monkeypatch.setattr(Nautilus, 'hasMissedSolutions', isStuck)
        results.append(Nautilus.runNautilus(str(tmp_path/(name + '_nautilus.h5')), None, BOUNDS, FLAGS, {}, \
            n_live=300, seed=1, verbose=False))

        assert capsys.readouterr().out.count("more live points, e.g. -new --nlive 600") == (name == 'stuck')

    assert np.array_equal(results[0].samples, results[1].samples)



def testCheckpointIsKeptIfItCannotBeWritten(tmp_path, monkeypatch, capsys):
    """ Check that a checkpoint is not lost if it cannot be written, e.g. on a full disk, that the run goes on
        from the last copy if the checkpoint cannot be read, and that the samples are not changed by this.
    """

    nautilus = pytest.importorskip('nautilus')

    monkeypatch.setattr(Nautilus, 'logLikelihoodDynesty', gaussianLogLikelihood)
    monkeypatch.setattr(Nautilus, 'N_EFFECTIVE', 2000)
    nautilus_file = str(tmp_path/'event2_nautilus.h5')
    copy_file = nautilus_file + Nautilus.CHECKPOINT_COPY_SUFFIX


    def _run(file_path):
        return Nautilus.runNautilus(file_path, None, BOUNDS, FLAGS, {}, n_live=300, seed=1, verbose=False)


    # Run once without any protection of the checkpoint
    with monkeypatch.context() as m:
        m.setattr(Nautilus, 'protectCheckpoint', lambda sampler, nautilus_file: None)
        expected = _run(str(tmp_path/'event1_nautilus.h5'))

    # Fail in the middle of some of the writes and leave a file which cannot be read
    n_writes = {'write': 0, 'write_shell_update': 0}

    def failAt(name, number):

        writeFunc = getattr(nautilus.Sampler, name)

        def _write(sampler, file_path, *args, **kwargs):

            n_writes[name] += 1
            writeFunc(sampler, file_path, *args, **kwargs)
            if n_writes[name] == number:
                os.truncate(str(file_path), os.path.getsize(str(file_path))//2)
                raise OSError("No space left on device")

        monkeypatch.setattr(nautilus.Sampler, name, _write)

    failAt('write', 3)
    failAt('write_shell_update', 20)

    # The last checkpoint is still there if a new one could not be written
    with pytest.raises(OSError, match="No space"):
        _run(nautilus_file)
    assert n_writes['write'] == 3
    results = Nautilus.restoreNautilusResults(nautilus_file, BOUNDS, FLAGS, {})
    assert results.ncall > 100
    assert [name for name in os.listdir(str(tmp_path)) if name.startswith('.')] == []

    # The checkpoint is broken if it was changed in place, but there is a copy from the start of the run
    with pytest.raises(OSError, match="No space"):
        _run(nautilus_file)
    assert n_writes['write_shell_update'] == 20
    with pytest.raises((OSError, KeyError, RuntimeError)):
        Nautilus.makeNautilusSampler(nautilus_file, None, BOUNDS, FLAGS, {})
    assert os.path.isfile(copy_file)
    capsys.readouterr()

    # The plots can be made from the copy
    results_copy = Nautilus.restoreNautilusResults(nautilus_file, BOUNDS, FLAGS, {})
    assert results_copy.ncall >= results.ncall
    assert "so its last copy is used" in capsys.readouterr().out

    # The run goes on from the copy to the same samples
    results = _run(nautilus_file)
    assert "the run goes on from its copy of 20" in capsys.readouterr().out
    assert np.array_equal(results.samples, expected.samples)
    assert np.array_equal(results.logwt, expected.logwt)



def testCopiesOfTheCheckpoint(tmp_path, monkeypatch, capsys):
    """ Check that the copy is only made again after some time and is deleted when the run has finished, that
        a run without a readable copy is not started again, that a locked checkpoint is not replaced, and
        that a run goes on without a copy.
    """

    pytest.importorskip('nautilus')

    monkeypatch.setattr(Nautilus, 'logLikelihoodDynesty', gaussianLogLikelihood)
    monkeypatch.setattr(Nautilus, 'N_EFFECTIVE', 500)
    nautilus_file = str(tmp_path/'event_nautilus.h5')
    copy_file = nautilus_file + Nautilus.CHECKPOINT_COPY_SUFFIX
    args = (nautilus_file, None, BOUNDS, FLAGS, {})

    copied = []
    copyFile = Nautilus.shutil.copyfile

    def keepCopies(source, target):
        copied.append(source)
        return copyFile(source, target)

    monkeypatch.setattr(Nautilus.shutil, 'copyfile', keepCopies)
    Nautilus.runNautilus(*args, n_live=100, seed=1, verbose=False)
    assert copied == [nautilus_file]
    assert not os.path.exists(copy_file)

    monkeypatch.setattr(Nautilus, 'CHECKPOINT_COPY_INTERVAL', 0.0)
    os.remove(nautilus_file)
    Nautilus.runNautilus(*args, n_live=100, seed=1, verbose=False)
    assert len(copied) > 10

    # The copy of an unfinished run is not taken as another run
    copyFile(nautilus_file, copy_file)
    assert DynestyMetSim.selectRunFile(str(tmp_path/'event.dynesty'), str(tmp_path))[0] == nautilus_file

    # Another process writes to the checkpoint
    with open(nautilus_file, 'rb') as f:
        checkpoint = f.read()
    with patch.object(Nautilus, 'makeNautilusSampler', side_effect=BlockingIOError("locked")):
        with pytest.raises(BlockingIOError):
            Nautilus.runNautilus(*args, verbose=False)
    with open(nautilus_file, 'rb') as f:
        assert f.read() == checkpoint

    # There is no memory for the processes
    makeSampler = Nautilus.makeNautilusSampler

    def _failWithProcesses(*args, **kwargs):
        if kwargs.get('pool') is not None:
            raise OSError("Cannot allocate memory")
        return makeSampler(*args, **kwargs)

    with patch.object(Nautilus, 'makeNautilusSampler', side_effect=_failWithProcesses):
        with pytest.raises(OSError, match="Cannot allocate memory"):
            Nautilus.runNautilus(*args, verbose=False)
    with open(nautilus_file, 'rb') as f:
        assert f.read() == checkpoint

    # The copy is used by another program at the end of the run
    with patch.object(Nautilus.os, 'remove', side_effect=PermissionError("in use")):
        assert Nautilus.runNautilus(*args, verbose=False).ncall > 100
    assert "copy of the checkpoint could not be deleted" in capsys.readouterr().out

    # The error is given if there is no copy
    os.truncate(nautilus_file, len(checkpoint)//2)
    os.remove(copy_file)
    with pytest.raises((OSError, KeyError, RuntimeError)):
        Nautilus.runNautilus(*args, verbose=False)

    # The run does not end if there is no space for the copy
    os.remove(nautilus_file)
    monkeypatch.setattr(Nautilus.shutil, 'copyfile', failToCopy)
    assert Nautilus.runNautilus(*args, n_live=100, seed=1, verbose=False).ncall > 100
    assert "could not be copied: No space" in capsys.readouterr().out
    assert not os.path.isfile(copy_file)



def failToCopy(source, target):
    """ Fail as on a full disk. """

    raise OSError("No space left on device")



def slowLogLikelihood(guess_var, obs_metsim_obj, flags_dict, fix_var):
    """ Take 0.3 s for every sample, and make the file given as the observations at the start. """

    with open(obs_metsim_obj, 'w'):
        pass

    time.sleep(0.3)

    return 0.0



@pytest.mark.skipif(os.name == 'nt', reason="the signals are different on Windows")
def testInterruptedRunStops(tmp_path):
    """ Check that a run with several processes ends when it is interrupted once with Ctrl-C. """

    pytest.importorskip('nautilus')

    started_file = str(tmp_path/'started')

    # Do not ignore Ctrl-C, which is inherited if the tests are started in the background of a shell
    code = "\n".join([
        "import signal",
        "signal.signal(signal.SIGINT, signal.default_int_handler)",
        "import wmpl.Dynesty.Nautilus as Nautilus",
        "import wmpl.Dynesty.Tests.test_DynestyNautilus as T",
        "Nautilus.logLikelihoodDynesty = T.slowLogLikelihood",
        "Nautilus.runNautilus({!r}, {!r}, T.BOUNDS, T.FLAGS, {{}}, n_core=3, verbose=False)".format( \
            str(tmp_path/'event_nautilus.h5'), started_file),
        ])

    # Start the run in its own process group, so that the test is not interrupted
    process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL, \
        stderr=subprocess.DEVNULL, start_new_session=True)

    try:
        # Wait for the first simulations
        for _ in range(600):
            if os.path.isfile(started_file) or (process.poll() is not None):
                break
            time.sleep(0.1)

        assert process.poll() is None
        time.sleep(0.5)

        # Interrupt all processes of the run as Ctrl-C does
        os.killpg(process.pid, signal.SIGINT)
        assert process.wait(timeout=60) != 0

    # Stop all processes if the run hangs
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()



def testPriorsOfTheRunAreNotPlotted(tmp_path):
    """ Check that the file with the priors is not simulated as a MetSim solution. """

    (tmp_path/'event_nautilus.h5.priors.json').write_text("{}")

    with patch.object(Plots, 'loadConstants', side_effect=AssertionError("loaded")) as load:
        Plots.plotJSONDataVsObs(None, str(tmp_path))
        assert not load.called



def testRunKeepsItsPriors(tmp_path):
    """ Check that a run is not resumed or loaded with other priors, and that the changed one is named. """

    nautilus_file = str(tmp_path/'event_nautilus.h5')
    fixed_values = {'gamma': 1.0, 'sigma_EF0': np.nan, 'name_EF0': 'G'}

    with pytest.raises(ValueError, match="priors of .* are not known"):
        Nautilus.checkPriorsOfTheRun(nautilus_file, BOUNDS, FLAGS, fixed_values)

    with open(Nautilus.priorsRecordPath(nautilus_file), 'w') as f:
        Nautilus.json.dump(Nautilus.describePriors(BOUNDS, FLAGS, fixed_values), f)

    # The same priors are accepted, also with a missing value
    Nautilus.checkPriorsOfTheRun(nautilus_file, BOUNDS, FLAGS, fixed_values)

    with pytest.raises(ValueError, match="m_init"):
        Nautilus.checkPriorsOfTheRun(nautilus_file, [BOUNDS[0], (-6.0, -3.0)], FLAGS, fixed_values)

    with pytest.raises(ValueError, match="rho"):
        Nautilus.checkPriorsOfTheRun(nautilus_file, BOUNDS, dict(FLAGS, rho=['norm']), fixed_values)

    with pytest.raises(ValueError, match="gamma"):
        Nautilus.checkPriorsOfTheRun(nautilus_file, BOUNDS, FLAGS, dict(fixed_values, gamma=1.1))

    with pytest.raises(ValueError, match="another order"):
        Nautilus.checkPriorsOfTheRun(nautilus_file, BOUNDS[::-1], dict(list(FLAGS.items())[::-1]), \
            fixed_values)



def testRunIsSelected(tmp_path):
    """ Check that the last run is found in both folders, that nautilus is the default for a new run, and that
        every new run gets a new number.
    """

    in_folder = tmp_path/'in'
    out_folder = tmp_path/'out'
    in_folder.mkdir()
    out_folder.mkdir()

    def _select(**kwargs):
        run_file, existing_file, run_suffix = DynestyMetSim.selectRunFile(str(in_folder/'event.dynesty'), \
            str(out_folder), **kwargs)

        assert os.path.dirname(run_file) == str(in_folder)
        assert os.path.basename(existing_file) == os.path.basename(run_file)

        # Return the folder of the existing file too
        folder = os.path.basename(os.path.dirname(existing_file)) if os.path.isfile(existing_file) else None
        return os.path.basename(run_file), folder, run_suffix


    assert _select() == ('event_nautilus.h5', None, "")
    assert _select(resume=False) == ('event_nautilus.h5', None, "")
    assert _select(sampler='dynesty') == ('event.dynesty', None, "")

    # The files of other events are not runs of this one
    for name in ('event_2_nautilus.h5', 'event_n1x.dynesty', 'event_nautilus.h5.priors.json', \
        'other_event.dynesty', 'other_event.dynesty.ground_frame'):

        (out_folder/name).write_text("")
    assert _select(resume=False) == ('event_nautilus.h5', None, "")

    # Only a dynesty run exists, a run with nautilus is a new one
    (in_folder/'event.dynesty').write_text("")
    assert _select() == ('event.dynesty', 'in', "")
    assert _select(sampler='nautilus') == ('event_n1_nautilus.h5', None, "_n1")
    assert _select(resume=False) == ('event_n1_nautilus.h5', None, "_n1")

    # The new run is resumed after it was started
    (out_folder/'event_n1_nautilus.h5').write_text("")
    assert _select() == ('event_n1_nautilus.h5', 'out', "_n1")
    assert _select(sampler='dynesty') == ('event.dynesty', 'in', "")
    assert _select(sampler='dynesty', resume=False) == ('event_n2.dynesty', None, "_n2")

    # The numbers are not compared as text
    (out_folder/'event_n10.dynesty').write_text("")
    (out_folder/'event_n9_nautilus.h5').write_text("")
    assert _select() == ('event_n10.dynesty', 'out', "_n10")
    assert _select(sampler='nautilus') == ('event_n9_nautilus.h5', 'out', "_n9")
    assert _select(resume=False) == ('event_n11_nautilus.h5', None, "_n11")

    # A run which was just started has no checkpoint yet
    (out_folder/'event_n11_nautilus.h5.ground_frame').write_text("")
    assert _select(resume=False) == ('event_n12_nautilus.h5', None, "_n12")
    assert _select() == ('event_n10.dynesty', 'out', "_n10")

    # Nautilus is taken if both runs have the same number
    (out_folder/'event_n10_nautilus.h5').write_text("")
    assert _select() == ('event_n10_nautilus.h5', 'out', "_n10")



def testChangedPriorFileIsSaved(tmp_path):
    """ Check that a changed prior file does not replace the one of an earlier run. """

    out_folder = tmp_path/'out'
    out_folder.mkdir()
    prior_file = tmp_path/'my.prior'

    for i, text in enumerate(('rho,100,4000', 'rho,100,4000', 'rho,100,3000')):
        prior_file.write_text(text)
        DynestyMetSim.copyPriorFile(str(prior_file), str(out_folder), 'event_n{:d}'.format(i))

    assert sorted(os.listdir(str(out_folder))) == ['my.prior', 'prior_event_n2.txt']
    assert (out_folder/'my.prior').read_text() == 'rho,100,4000'
    assert (out_folder/'prior_event_n2.txt').read_text() == 'rho,100,3000'

    # A file which is already in the output folder is not copied
    DynestyMetSim.copyPriorFile(str(out_folder/'my.prior'), str(out_folder), 'event_n3')
    assert len(os.listdir(str(out_folder))) == 2



def testPriorsOnAnotherComputer(tmp_path):
    """ Check that a run can be loaded if the last digits of the priors are different, but not if a prior was
        changed, and that a nautilus run without the marker file is relative to the ground.
    """

    nautilus_file = str(tmp_path/'event_nautilus.h5')
    fixed_values = {'noise_lum': np.nan, 'rho': 1000.0}
    with open(Nautilus.priorsRecordPath(nautilus_file), 'w') as f:
        json.dump(Nautilus.describePriors(BOUNDS, FLAGS, fixed_values), f)

    new_bounds = [(low*(1 + 1e-14), high*(1 - 1e-14)) for low, high in BOUNDS]
    Nautilus.checkPriorsOfTheRun(nautilus_file, new_bounds, FLAGS, dict(fixed_values, rho=1000.0 + 1e-10))

    with pytest.raises(ValueError, match="rho"):
        Nautilus.checkPriorsOfTheRun(nautilus_file, BOUNDS, FLAGS, dict(fixed_values, rho=1000.1))

    with pytest.raises(ValueError, match="noise_lum"):
        Nautilus.checkPriorsOfTheRun(nautilus_file, BOUNDS, FLAGS, dict(fixed_values, noise_lum=1.0))

    with pytest.raises(ValueError, match="sigma"):
        Nautilus.checkPriorsOfTheRun(nautilus_file, BOUNDS, FLAGS, dict(fixed_values, sigma=np.nan))

    with patch.object(DynestyMetSim, 'restoreNautilusResults', return_value='results'):
        assert DynestyMetSim.restoreRunResults(nautilus_file, "", "") == ('results', True, nautilus_file)



def testLivePointsOfTheRun(tmp_path, capsys):
    """ Check that a resumed run keeps its number of live points. """

    pytest.importorskip('nautilus')

    nautilus_file = str(tmp_path/'event_nautilus.h5')
    assert Nautilus.makeNautilusSampler(nautilus_file, None, BOUNDS, FLAGS, {})[0].n_live == Nautilus.N_LIVE

    with patch.object(Nautilus, 'logLikelihoodDynesty', gaussianLogLikelihood):
        sampler, _ = Nautilus.makeNautilusSampler(nautilus_file, None, BOUNDS, FLAGS, {}, n_live=300, seed=1)
        sampler.run(n_like_max=1000)

    assert Nautilus.makeNautilusSampler(nautilus_file, None, BOUNDS, FLAGS, {})[0].n_live == 300
    assert capsys.readouterr().out == ""
    assert Nautilus.makeNautilusSampler(nautilus_file, None, BOUNDS, FLAGS, {}, n_live=500)[0].n_live == 300
    assert "300 live points, not 500" in capsys.readouterr().out



def testSimulationBatchSize():
    """ Check that every process gets enough simulations, but that there are not more than the live points. """

    # Nautilus itself uses 100 simulations
    for pool in (None, 1, 4):
        assert Nautilus.simulationBatchSize(pool, 2000) == 100

    # The number is a multiple of the number of processes
    assert Nautilus.simulationBatchSize(3, 2000) == 102
    assert Nautilus.simulationBatchSize(12, 2000) == 300
    assert Nautilus.simulationBatchSize(96, 2000) == 1920
    assert Nautilus.simulationBatchSize(48, 400) == 384

    # Every process gets a simulation even if there are fewer live points than processes
    assert Nautilus.simulationBatchSize(500, 400) == 500

    # The size of an MPI pool is one of its attributes
    assert Nautilus.simulationBatchSize(SimpleNamespace(size=12), 2000) == 300



def testRunContinuesWithOtherSettings(tmp_path):
    """ Check that a run made with the settings of nautilus itself can be finished with the ones of WMPL, and
        that its results are right.
    """

    nautilus = pytest.importorskip('nautilus')

    nautilus_file = str(tmp_path/'event_nautilus.h5')
    makeSampler = nautilus.Sampler

    def defaultSampler(*args, **kwargs):
        """ Make a sampler with the settings of nautilus. """

        del kwargs['n_batch'], kwargs['neural_network_kwargs']

        return makeSampler(*args, **kwargs)


    with patch.object(Nautilus, 'logLikelihoodDynesty', gaussianLogLikelihood):

        # Stop the run while it still searches for the regions of high likelihood
        with patch.object(nautilus, 'Sampler', defaultSampler):
            sampler, _ = Nautilus.makeNautilusSampler(nautilus_file, None, BOUNDS, FLAGS, {}, n_live=500, \
                seed=1)
            sampler.run(n_like_max=1500)

        assert not sampler.explored
        assert sampler.neural_network_kwargs == {}

        sampler, _ = Nautilus.makeNautilusSampler(nautilus_file, None, BOUNDS, FLAGS, {})
        assert sampler.n_like == 1500
        assert sampler.neural_network_kwargs == {'tol': Nautilus.NETWORK_TOLERANCE}

        results = Nautilus.runNautilus(nautilus_file, None, BOUNDS, FLAGS, {}, verbose=False)

    weights = results.importance_weights()
    assert np.allclose(weights.dot(results.samples), [1800, -5.2], rtol=0, atol=[3.0, 0.003])
    assert np.isclose(results.logz[-1], np.log(2*np.pi*50*0.05/(2000*2)), rtol=0, atol=0.05)



def testMissingNautilus(tmp_path, capsys):
    """ Check that a new run stops with a message which names both choices if nautilus is not installed, and
        that the observations are still shown.
    """

    pytest.importorskip('dynesty')

    pickle_file = os.path.join(EXAMPLE_DIR, EXAMPLE_PICKLE)

    with patch.object(DynestyMetSim, 'NAUTILUS_FOUND', False), \
        patch.object(DynestyMetSim, 'dynestyMainRun', side_effect=AssertionError("run")), \
        patch.object(DynestyMetSim, 'setupDynestyOutputDir', side_effect=RuntimeError("set up")):

        DynestyMetSim.setupDirAndRunDynesty(pickle_file, output_dir=str(tmp_path), only_plot=False)
        output = capsys.readouterr().out
        assert "pip install nautilus-sampler" in output
        assert "--sampler dynesty" in output

        with pytest.raises(RuntimeError, match="set up"):
            DynestyMetSim.setupDirAndRunDynesty(pickle_file, output_dir=str(tmp_path), only_plot=True)

        with pytest.raises(RuntimeError, match="set up"):
            DynestyMetSim.setupDirAndRunDynesty(pickle_file, output_dir=str(tmp_path), only_plot=False, \
                sampler='dynesty')
