""" Tests that samples MetSim cannot be run with are rejected before the simulation, that wrong fixed values
    stop the run at the start, and that a checkpoint which cannot be loaded does not stop the script.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestySampleChecks.py -v
"""

from __future__ import print_function, division, absolute_import

import os
from unittest.mock import patch

import numpy as np
import pytest
import scipy.stats

import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
import wmpl.Dynesty.Likelihood as Likelihood
from wmpl.Dynesty.Tests.test_DynestyGroundFrame import _observations
from wmpl.Dynesty.Tests.test_DynestyMetSim import makeObs


# Parameters close to the best fit of the example, with a fragment which erodes
SAMPLE = {'v_init': 67800.0, 'zenith_angle': 0.496, 'm_init': 2.6e-6, 'rho': 225.0, 'sigma': 3.8e-8, \
    'erosion_height_start': 115550.0, 'erosion_coeff': 2.95e-7, 'erosion_mass_index': 2.22, \
    'erosion_mass_min': 2.85e-11, 'erosion_mass_max': 9.6e-8, 'noise_lag': 10.9, 'noise_lum': 6.7, \
    'height_EF0': 113000.0, 'number_EF0': 2.0, 'mass_percent_EF0': 30.0, 'sigma_EF0': 3e-8, \
    'erosion_coeff_EF0': 3e-7, 'grain_mass_min_EF0': 1e-11, 'grain_mass_max_EF0': 1e-9, \
    'mass_index_EF0': 2.0}



def logLikelihood(sample, obs, flags=None):
    """ Compute the likelihood of a sample.

    Arguments:
        sample: [dict] Values of the sampled parameters.
        obs: [object] Observations.

    Keyword arguments:
        flags: [dict] Flags of the parameters which have any. None by default.

    Return:
        [float] Logarithm of the likelihood.
    """

    flags_dict = {var_name: [] for var_name in sample}
    flags_dict.update(flags if flags is not None else {})

    return DynestyMetSim.logLikelihoodDynesty(np.array(list(sample.values())), obs, flags_dict, {})



@pytest.mark.parametrize('var_name', list(SAMPLE))
def testValuesWhichAreNotFiniteAreRejected(var_name):
    """ Check that no simulation is run if a parameter is not finite. """

    with patch.object(Likelihood, 'runSimulationDynesty', side_effect=AssertionError("simulated")):
        for value in (np.nan, np.inf, -np.inf):
            assert logLikelihood(dict(SAMPLE, **{var_name: value}), makeObs()) == -np.inf



def testValuesOutsideOfThePhysicalLimitsAreRejected():
    """ Check that no simulation is run if a parameter is outside of its physical limits. """

    wrong_values = {'v_init': 0.0, 'm_init': -1e-6, 'rho': 0.0, 'sigma': -1e-8, 'erosion_coeff': -1e-7, \
        'erosion_mass_min': 0.0, 'zenith_angle': np.pi/2, 'noise_lag': 0.0, 'noise_lum': -1.0, \
        'number_EF0': 0.4, 'mass_percent_EF0': 100.1, 'grain_mass_max_EF0': 0.0}

    with patch.object(Likelihood, 'runSimulationDynesty', side_effect=AssertionError("simulated")):
        for var_name, value in wrong_values.items():
            assert logLikelihood(dict(SAMPLE, **{var_name: value}), makeObs()) == -np.inf, var_name

        # The smallest grains are larger than the largest ones
        assert logLikelihood(dict(SAMPLE, erosion_mass_min=1e-7), makeObs()) == -np.inf
        assert logLikelihood(dict(SAMPLE, grain_mass_min_EF0=1e-8), makeObs()) == -np.inf



def testGrainsAreComparedToTheFixedLimit():
    """ Check that a sampled grain mass is compared to the other limit if that one is fixed. """

    assert Likelihood.isPhysicalSample({'grain_mass_min_D1': 1e-10}, {'grain_mass_max_D1': 1e-9})
    assert not Likelihood.isPhysicalSample({'grain_mass_min_D1': 1e-8}, {'grain_mass_max_D1': 1e-9})

    # The limits of another entry are not used
    assert Likelihood.isPhysicalSample({'grain_mass_min_D1': 1e-8}, {'grain_mass_max_D0': 1e-9})



def testProcessesCanBeTurnedOff():
    """ Check that zero ablation and erosion, which turn the processes off, are allowed and simulated. """

    for var_name in Likelihood.NON_NEGATIVE_PARAMETERS:
        assert Likelihood.isPhysicalValue(var_name, 0.0), var_name

    obs = _observations()
    for var_name in ('sigma', 'sigma_EF0', 'erosion_coeff_EF0'):
        assert np.isfinite(logLikelihood(dict(SAMPLE, **{var_name: 0.0}), obs)), var_name



def testErrorsInTheCodeAreNotHidden():
    """ Check that an error which is not caused by the sample stops the run. """

    for error in (AttributeError, KeyError, TypeError, ValueError):
        with patch.object(Likelihood, 'runSimulationDynesty', side_effect=error("bug")):
            with pytest.raises(error):
                logLikelihood({'v_init': 16000.0}, makeObs())



def testTheSampleOfTheCallerIsNotChanged():
    """ Check that a sample in the logarithm is not changed, and gives the likelihood of its linear value. """

    obs = _observations()

    sample = dict(SAMPLE, noise_lag=np.log10(SAMPLE['noise_lag']))
    values = np.array(list(sample.values()))
    values_copy = np.array(values)
    flags_dict = {var_name: ['log'] if var_name == 'noise_lag' else [] for var_name in sample}

    log_likelihood = DynestyMetSim.logLikelihoodDynesty(values, obs, flags_dict, {})

    assert np.array_equal(values, values_copy)
    assert np.isclose(log_likelihood, logLikelihood(SAMPLE, obs), rtol=0, atol=1e-6)



def testNoiseWhichWasNotEstimatedStopsTheRun(tmp_path):
    """ Check that the run is not started if the noise is neither sampled nor known. """

    dynesty_file = str(tmp_path/'event.dynesty')

    for noise in (np.nan, 0.0):
        with pytest.raises(ValueError, match='noise_lag'):
            DynestyMetSim.dynestyMainRun(dynesty_file, makeObs(noise_lag=noise), [(1e4, 2e4)], \
                {'v_init': []}, {'noise_lum': 1.0})



def testWrongFixedValuesStopTheRun():
    """ Check that a wrong fixed value is reported before the run, and that the names and the values which are
        taken from the main fragment are not.
    """

    DynestyMetSim.checkFixedValues({'rho': 1000.0, 'sigma': 0.0, 'sigma_EF0': np.nan, 'number_EF0': 1, \
        'name_EF0': 'G', 'erosion_grain_distribution': 'gamma', 'erosion_on': True, \
        'disruption_height': None})

    for var_name, value in (('rho', -1.0), ('v_init', np.nan), ('height_D0', np.nan), \
        ('mass_percent_D0', 120)):

        with pytest.raises(ValueError, match=var_name):
            DynestyMetSim.checkFixedValues({var_name: value})



def testEndsOfTheUnitCubeAreFinite():
    """ Check that the ends of the unit cube give finite values, and that the other values do not change. """

    bounds = [(500.0, 67000.0), (5.0, 10.0), (-12.0, -9.0)]
    flags_dict = {'v_init': ['norm'], 'noise_lag': ['invgamma'], 'erosion_mass_min': ['log']}

    for value in (0.0, 1.0):
        assert np.all(np.isfinite(DynestyMetSim.priorDynesty(np.full(3, value), bounds, flags_dict)))

    middle = DynestyMetSim.priorDynesty(np.full(3, 0.5), bounds, flags_dict)
    assert np.isclose(middle[0], 67000.0)
    assert middle[2] == -10.5



def testPriorsFollowTheDistributions():
    """ Check that the normal and the inverse gamma prior are the same as in scipy.stats. """

    bounds = [(500.0, 67000.0), (5.0, 10.0)]
    flags_dict = {'v_init': ['norm'], 'noise_lag': ['invgamma']}

    for value in (1e-9, 0.01, 0.3, 0.5, 0.9, 1.0 - 1e-9):

        params = DynestyMetSim.priorDynesty(np.full(2, value), bounds, flags_dict)

        # The second value of the inverse gamma prior is its mode
        expected = [scipy.stats.norm.ppf(value, loc=67000.0, scale=500.0), \
            scipy.stats.invgamma.ppf(value, 5.0, scale=10.0*6.0)]

        assert np.allclose(params, expected, rtol=1e-12, atol=0)



def testCheckpointWhichCannotBeLoaded(tmp_path):
    """ Check that a checkpoint which cannot be loaded gives no results and is explained in the log. """

    pytest.importorskip('dynesty')

    dynesty_file = str(tmp_path/'event.dynesty')
    backup_file = str(tmp_path/'event_posterior_backup.pkl.gz')
    log_file = str(tmp_path/'log.txt')

    with open(dynesty_file, 'wb') as f:
        f.write(b"not a checkpoint")

    # Without a backup, and with a backup which is broken too
    assert DynestyMetSim.restoreRunResults(dynesty_file, backup_file, log_file) is None

    with open(backup_file, 'wb') as f:
        f.write(b"not a backup")

    assert DynestyMetSim.restoreRunResults(dynesty_file, backup_file, log_file) is None

    assert os.path.isfile(log_file)
    with open(log_file) as f:
        log = f.read()

    assert "version of dynesty" in log
    assert "No backup dynesty file found" in log
    assert "Error loading the backup dynesty file" in log
