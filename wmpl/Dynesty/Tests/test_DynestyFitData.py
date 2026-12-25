""" Tests that the light curve and the lag can be fitted together or alone, and that an existing run keeps the
    data it was started with.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyFitData.py -v
"""

from __future__ import print_function, division, absolute_import

from types import SimpleNamespace

import numpy as np
import pytest

import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
from wmpl.Dynesty.Tests.test_DynestyGroundFrame import _observations
from wmpl.Dynesty.Tests.test_DynestyMetSim import makeObs
from wmpl.Dynesty.Tests.test_DynestySampleChecks import SAMPLE, logLikelihood



def testLikelihoodsOfTheDataAddUp():
    """ Check that both data are fitted by default, and that their likelihoods add up. """

    obs = _observations()
    log_likelihood_both = logLikelihood(SAMPLE, obs)

    log_likelihoods = {}
    for fit_data in (('lum', 'lag'), ('lum', ), ('lag', )):
        obs.fit_data = fit_data
        log_likelihoods[fit_data] = logLikelihood(SAMPLE, obs)

    assert np.isfinite(log_likelihood_both)
    assert log_likelihoods[('lum', 'lag')] == log_likelihood_both
    assert np.isclose(log_likelihoods[('lum', )] + log_likelihoods[('lag', )], log_likelihood_both, \
        rtol=0, atol=1e-9)



def testDataWhichIsNotFittedIsNotUsed():
    """ Check that the data which is not fitted can be wrong or missing. """

    obs = _observations()

    obs.fit_data = ('lum', )
    log_likelihood = logLikelihood(SAMPLE, obs)
    obs.length = np.full_like(obs.length, np.nan)
    assert logLikelihood(SAMPLE, obs) == log_likelihood

    obs = _observations()

    obs.fit_data = ('lag', )
    log_likelihood = logLikelihood(SAMPLE, obs)
    obs.luminosity = np.full_like(obs.luminosity, np.nan)
    obs.height_lum = np.zeros_like(obs.height_lum)
    assert logLikelihood(SAMPLE, obs) == log_likelihood



def testUnusedNoiseIsNotSampled():
    """ Check that only the noise of the data which is not fitted is removed from the parameters. """

    bounds = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
    flags_dict = {'noise_lag': ['invgamma'], 'v_init': [], 'noise_lum': ['invgamma']}

    new_bounds, new_flags, fixed = DynestyMetSim.removeUnusedNoise(bounds, flags_dict, {}, ('lum', ))
    assert new_bounds == [(3.0, 4.0), (5.0, 6.0)]
    assert list(new_flags) == ['v_init', 'noise_lum']

    _, _, fixed = DynestyMetSim.removeUnusedNoise([], {}, {'noise_lum': 1.0, 'rho': 1000.0}, ('lag', ))
    assert fixed == {'rho': 1000.0}

    assert DynestyMetSim.removeUnusedNoise(bounds, flags_dict, {}, ('lum', 'lag')) == \
        (bounds, flags_dict, {})



def testFitDataOption():
    """ Check that the names are read in any order, and that an unknown name is an error. """

    assert DynestyMetSim.parseFitData("lag, LUM") == ('lum', 'lag')
    assert DynestyMetSim.parseFitData("lag") == ('lag', )
    assert DynestyMetSim.parseFitData("wake,lum") == ('lum', 'wake')

    for text in ("", "lum,weight", "lumlag"):
        with pytest.raises(ValueError, match="Unknown data"):
            DynestyMetSim.parseFitData(text)



def testRunKeepsItsData(tmp_path):
    """ Check that the fitted data of a run is read from its marker, that older runs fitted both, and that a
        run is not resumed with other data.
    """

    pytest.importorskip('dynesty')

    dynesty_file = tmp_path/'event.dynesty'
    assert DynestyMetSim.readFittedData(str(dynesty_file)) is None

    # A run without a marker, and with the marker of an older version
    dynesty_file.write_text("")
    assert DynestyMetSim.readFittedData(str(dynesty_file)) == ('lum', 'lag')

    marker_file = tmp_path/'event.dynesty.ground_frame'
    marker_file.write_text("MetSim simulated relative to the ground\n")
    assert DynestyMetSim.readFittedData(str(dynesty_file)) == ('lum', 'lag')

    marker_file.write_text("MetSim simulated relative to the ground\nFitted data: lag\n")
    assert DynestyMetSim.readFittedData(str(dynesty_file)) == ('lag', )

    with pytest.raises(ValueError, match="fits lag and not lum"):
        DynestyMetSim.dynestyMainRun(str(dynesty_file), makeObs(fit_data=('lum', )), [(1e4, 2e4)], \
            {'v_init': []}, {})

    # The marker is not changed
    assert DynestyMetSim.readFittedData(str(dynesty_file)) == ('lag', )



def testFixedParametersInThePlots():
    """ Check that a parameter which is fixed has its fixed value in all samples. """

    samples = np.array([[1.0, 2.0], [3.0, 4.0]])
    const = SimpleNamespace(rho=1000, m_init=5.0)

    assert np.array_equal(DynestyMetSim.parameterSamples('m_init', samples, ['v_init', 'm_init'], const), \
        [2.0, 4.0])
    assert np.array_equal(DynestyMetSim.parameterSamples('rho', samples, ['v_init', 'm_init'], const), \
        [1000.0, 1000.0])
