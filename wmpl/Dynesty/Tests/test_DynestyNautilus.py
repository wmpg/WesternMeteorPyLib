""" Tests of the nautilus sampler: that it finds a known posterior and evidence, that its results can be used
    in place of the ones of dynesty, that a run can only be resumed with its own priors, and that the
    checkpoint of the right sampler is selected.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyNautilus.py -v
"""

from __future__ import print_function, division, absolute_import

import os
from unittest.mock import patch

import numpy as np
import pytest

import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
import wmpl.Dynesty.Nautilus as Nautilus
from wmpl.Dynesty.Results import priorVolumeFromWeights
from wmpl.Dynesty.Tests.test_DynestyGroundFrame import EXAMPLE_DIR, EXAMPLE_PICKLE


# Priors of a model with two parameters, where the second one is sampled in the logarithm
BOUNDS = [(1000.0, 3000.0), (-6.0, -4.0)]
FLAGS = {'rho': [], 'm_init': ['log']}



def gaussianLogLikelihood(guess_var, obs_metsim_obj, flags_dict, fix_var, timeout=20):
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



def testPriorVolumeFromWeights():
    """ Check the prior volume of three samples, and that a sample without a likelihood has no volume. """

    logl = np.array([-np.inf, -3.0, -2.0, -1.0])
    logwt = np.log([1.0, 0.5, 0.3, 0.2]) + logl

    assert np.allclose(np.exp(priorVolumeFromWeights(logl, logwt)), [1.0, 1.0, 0.5, 0.2])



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



def testSamplerOfTheRunIsSelected(tmp_path):
    """ Check that an existing run is found in both folders, that nautilus is the default, that a dynesty
        run is continued with dynesty, and that a new run of nautilus gets a new name.
    """

    in_folder = tmp_path/'in'
    out_folder = tmp_path/'out'
    in_folder.mkdir()
    out_folder.mkdir()

    dynesty_file = str(in_folder/'event.dynesty')
    nautilus_file = str(in_folder/'event_nautilus.h5')

    assert DynestyMetSim.selectRunFile(dynesty_file, str(out_folder)) == (nautilus_file, nautilus_file)
    assert DynestyMetSim.selectRunFile(dynesty_file, str(out_folder), sampler='dynesty') == \
        (dynesty_file, dynesty_file)

    # Only a dynesty run exists, in the output folder
    out_dynesty_file = out_folder/'event.dynesty'
    out_dynesty_file.write_text("")
    assert DynestyMetSim.selectRunFile(dynesty_file, str(out_folder)) == (dynesty_file, str(out_dynesty_file))
    assert DynestyMetSim.selectRunFile(dynesty_file, str(out_folder), resume=False)[0] == nautilus_file
    out_dynesty_file.unlink()

    # Only a nautilus run exists, in the output folder
    out_file = out_folder/'event_nautilus.h5'
    out_file.write_text("")
    assert DynestyMetSim.selectRunFile(dynesty_file, str(out_folder)) == (nautilus_file, str(out_file))
    assert DynestyMetSim.selectRunFile(dynesty_file, str(out_folder), sampler='dynesty')[0] == dynesty_file

    # Start a new run next to it
    run_file, _ = DynestyMetSim.selectRunFile(dynesty_file, str(out_folder), sampler='nautilus', resume=False)
    assert os.path.basename(run_file) == 'event_n1_nautilus.h5'

    # Both runs exist
    out_dynesty_file.write_text("")
    assert DynestyMetSim.selectRunFile(dynesty_file, str(out_folder))[0] == nautilus_file
    assert DynestyMetSim.selectRunFile(dynesty_file, str(out_folder), sampler='dynesty')[0] == dynesty_file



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
