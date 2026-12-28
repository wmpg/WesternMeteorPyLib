""" Tests that the residuals for a least-squares fit are the ones of the likelihood.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyResiduals.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from wmpl.Dynesty.Likelihood import logLikelihoodDynesty, residualsDynesty
from wmpl.Dynesty.Tests.test_DynestyFinalMass import simulateExample
from wmpl.Dynesty.Tests.test_DynestyGroundFrame import _observations
from wmpl.Dynesty.Tests.test_DynestySampleChecks import SAMPLE
from wmpl.Dynesty.Tests.test_DynestyUSG import NOISE, loadEvent, makeEvent



def noiseTerm(noise):
    """ Compute the part of the log-likelihood which only depends on the noise.

    Arguments:
        noise: [ndarray] Noise of every point.

    Return:
        [float] Sum over all points.
    """

    return -np.sum(np.log(np.sqrt(2*np.pi)*np.asarray(noise)))



def residualsAndLogLikelihood(values, obs, fixed_values=None):
    """ Compute the residuals and the likelihood of the same sample.

    Arguments:
        values: [dict] Values of the sampled parameters.
        obs: [object] Observations.

    Keyword arguments:
        fixed_values: [dict] Values of the other parameters. None by default.

    Return:
        residuals, log_likelihood: [tuple] The residuals (ndarray), and the log-likelihood (float).
    """

    arguments = (list(values.values()), obs, {name: [] for name in values}, fixed_values or {})

    return residualsDynesty(*arguments), logLikelihoodDynesty(*arguments)



@pytest.mark.parametrize('noise_lum_rel', [0.0, 0.2])
@pytest.mark.parametrize('fit_data', [('lum', 'lag'), ('lum', ), ('lag', )])
def testResidualsGiveTheLikelihood(fit_data, noise_lum_rel):
    """ Check that the sum of the squared residuals is the likelihood without the terms of the noise. """

    obs = _observations()
    obs.fit_data = fit_data
    values = dict(SAMPLE, noise_lum_rel=noise_lum_rel) if noise_lum_rel else SAMPLE
    residuals, log_likelihood = residualsAndLogLikelihood(values, obs)

    n_points, noise_term = 0, 0.0
    if 'lum' in fit_data:
        n_points += len(obs.luminosity)
        noise_term += noiseTerm(np.hypot(SAMPLE['noise_lum'], noise_lum_rel*obs.luminosity))
    if 'lag' in fit_data:
        n_points += len(obs.length)
        noise_term += noiseTerm(np.full(len(obs.length), SAMPLE['noise_lag']))

    assert len(residuals) == n_points
    assert np.isclose(-0.5*np.sum(residuals**2) + noise_term, log_likelihood, rtol=1e-12)



def testResidualsOfTheFinalMass(tmp_path):
    """ Check that the final mass and its lower limit are one residual each. """

    obs, fixed_values, simulation = simulateExample(tmp_path)
    residuals, log_likelihood = residualsAndLogLikelihood({}, obs, fixed_values)
    mass = simulation.frag_main.m

    # Compare a mass which is two sigmas too low, and limits which are met and not met
    for final_mass, expected, noise_term in (({'final_mass': mass*np.exp(0.2)}, -2.0, noiseTerm(0.1)), \
        ({'final_mass_min': mass/2}, 0.0, 0.0), ({'final_mass_min': mass}, np.sqrt(2*np.log(2)), 0.0)):

        with_mass, log_likelihood_mass = residualsAndLogLikelihood({}, obs, dict(fixed_values, \
            final_mass_error=0.1, **final_mass))

        assert np.array_equal(with_mass[:-1], residuals)
        assert np.isclose(with_mass[-1], expected, atol=1e-5)
        assert np.isclose(log_likelihood_mass - log_likelihood, -0.5*with_mass[-1]**2 + noise_term, atol=1e-6)



def testResidualsOfUSGLightCurve(tmp_path):
    """ Check that the light before and after a USG fireball is only compared with the upper limit. """

    usg_file, const, peak_height = makeEvent(tmp_path, noise=NOISE)
    obs, fixed_values = loadEvent(usg_file, peak_height, const)
    values = {'m_init': const.m_init, 'noise_lum': NOISE, 'noise_lum_rel': 0.05}
    residuals, log_likelihood = residualsAndLogLikelihood(values, obs, fixed_values)

    fitted = np.asarray(obs.lum_fitted)
    noise_term = noiseTerm(np.hypot(NOISE, 0.05*obs.luminosity[fitted]))
    assert 0 < np.count_nonzero(~fitted)
    assert np.isclose(-0.5*np.sum(residuals**2) + noise_term, log_likelihood, rtol=1e-12)

    # The limit is not reached by the simulation
    assert np.all((residuals[~fitted] >= 0) & (residuals[~fitted] < 0.5))



def testNoResidualsOfRejectedSamples():
    """ Check that there are no residuals if the likelihood is zero, and that the wake has none. """

    obs = _observations()

    # Take a negative density, a simulation which ends too high, and one which begins too low
    for name, value in (('rho', -100.0), ('sigma', 1e-6), ('h_init', 100000.0)):

        for fit_data in (('lum', 'lag'), ('lag', )):
            obs.fit_data = fit_data
            residuals, log_likelihood = residualsAndLogLikelihood(dict(SAMPLE, **{name: value}), obs)
            assert (residuals is None) and (log_likelihood == -np.inf)

    obs.fit_data = ('lum', 'wake')
    with pytest.raises(ValueError, match="wake has no residuals"):
        residualsDynesty(list(SAMPLE.values()), obs, {name: [] for name in SAMPLE}, {})
