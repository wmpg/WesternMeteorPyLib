""" Tests the recovered mass and the error of the magnitudes in the nested sampling.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyFinalMass.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from wmpl.Dynesty.DynestyMetSim import checkManualFit
from wmpl.Dynesty.Likelihood import FINAL_MASS_ERROR, checkFixedValues, logLikelihoodDynesty, \
    logLikelihoodFinalMass, runSimulationDynesty
from wmpl.Dynesty.Plots import describeFinalMass
from wmpl.Dynesty.Priors import loadPriorsAndGenerateBounds, removeUnusedNoise
from wmpl.Dynesty.Tests.test_DynestyCameras import loadExample
from wmpl.Dynesty.Tests.test_DynestyFitPriors import loadManualFit, manualFit



def simulateExample(tmp_path, const=None, **fixed):
    """ Simulate a manual fit of the example event without erosion and fragmentation, so that a part of the
        main fragment is left.

    Arguments:
        tmp_path: [Path object] Folder for the files.

    Keyword arguments:
        const: [Constants object] Constants of the manual fit. None by default, which takes the usual one.
        **fixed: Fixed values which are added to the ones of the manual fit.

    Return:
        obs, fixed_values, simulation: [tuple] Observations, the values of all parameters and the simulation.
    """

    if const is None:
        const = manualFit(fragmentation_entries=[], fragmentation_on=False, erosion_on=False, \
            m_init=1e-4, sigma=5e-9)

    obs, _, _, fixed_values, manual_fit = loadManualFit(tmp_path, const)
    fixed_values = dict(fixed_values, **manual_fit)
    fixed_values.update(noise_lum=obs.noise_lum, noise_lag=obs.noise_lag, **fixed)
    obs.disruption_on = False

    return obs, fixed_values, runSimulationDynesty([], obs, [], fixed_values)



def testFinalMassIsComparedWithTheMainFragment(tmp_path):
    """ Check the likelihood of a final mass, of its lower limit and of both together. """

    _, _, simulation = simulateExample(tmp_path)
    assert logLikelihoodFinalMass(simulation) == 0

    simulation.frag_main.m = 0.81
    highest = -0.5*np.log(2*np.pi*FINAL_MASS_ERROR**2)

    simulation.const.final_mass = 0.81
    assert np.isclose(logLikelihoodFinalMass(simulation), highest)

    # Two standard deviations of the given relative error
    simulation.const.final_mass_error = 0.1
    simulation.const.final_mass = 0.81*np.exp(0.2)
    assert np.isclose(logLikelihoodFinalMass(simulation), -0.5*np.log(2*np.pi*0.1**2) - 2)

    # A simulation above the lower limit is not penalized
    simulation.const.final_mass = None
    for final_mass_min, log_likelihood in ((0.2, 0), (0.81, np.log(0.5))):
        simulation.const.final_mass_min = final_mass_min
        assert np.isclose(logLikelihoodFinalMass(simulation), log_likelihood)

    simulation.const.final_mass_min = 1.5
    assert logLikelihoodFinalMass(simulation) < -15

    # The likelihood is low but finite if nothing is left of the main fragment
    simulation.frag_main.m = 0.0
    assert np.isfinite(logLikelihoodFinalMass(simulation))
    assert logLikelihoodFinalMass(simulation) < -1000



def testFinalMassIsUsedInTheLikelihood(tmp_path):
    """ Check that the final mass is added to the likelihood of the light curve and the lag. """

    obs, fixed_values, simulation = simulateExample(tmp_path)
    without_mass = logLikelihoodDynesty([], obs, {}, fixed_values)
    assert np.isfinite(without_mass)

    fixed_values.update(final_mass=1.05*simulation.frag_main.m, final_mass_error=0.05)
    with_mass = logLikelihoodDynesty([], obs, {}, fixed_values)
    assert np.isclose(with_mass - without_mass, \
        -0.5*np.log(2*np.pi*0.05**2) - 0.5*(np.log(1.05)/0.05)**2)



def testMagnitudeOffsetChangesTheBrightness(tmp_path):
    """ Check that a positive offset makes the simulation fainter, as if it was measured too faint, and that
        the rest of the simulation is the same.
    """

    _, _, simulation = simulateExample(tmp_path)
    obs, fixed_values, fainter = simulateExample(tmp_path, mag_offset=0.5)

    for part in ('', '_main', '_eroded'):
        luminosity, luminosity_fainter = [getattr(sim, 'luminosity{:s}_arr'.format(part)) \
            for sim in (simulation, fainter)]
        magnitude, magnitude_fainter = [getattr(sim, 'abs_magnitude{:s}'.format(part)) \
            for sim in (simulation, fainter)]

        assert np.allclose(luminosity_fainter, luminosity*10**(-0.2), equal_nan=True)
        assert np.allclose(magnitude_fainter, magnitude + 0.5, equal_nan=True)

    assert np.array_equal(simulation.leading_frag_length_arr, fainter.leading_frag_length_arr)
    assert simulation.frag_main.m == fainter.frag_main.m

    # The likelihood is the highest if the offset is the one of the measured magnitudes
    height = np.flip(simulation.leading_frag_height_arr)
    obs.luminosity = np.interp(obs.height_lum, height, np.flip(fainter.luminosity_arr))
    obs.fit_data = ('lum', )
    fixed_values.pop('mag_offset')
    log_likelihoods = [logLikelihoodDynesty([offset], obs, {'mag_offset': ['norm']}, fixed_values) \
        for offset in (0.0, 0.5, 1.0)]
    assert np.argmax(log_likelihoods) == 1



def testOptionsAreWrittenToThePriors(tmp_path):
    """ Check the lines made from the options with a manual fit, and that nothing is added without them. """

    _, _, flags_dict, fixed_values, _ = loadManualFit(tmp_path, manualFit())
    assert not (set(flags_dict) | set(fixed_values)) & {'mag_offset', 'final_mass', 'final_mass_min', \
        'final_mass_error'}

    obs, bounds, flags_dict, fixed_values, manual_fit = loadManualFit(tmp_path, manualFit(), \
        mag_offset=0.3, final_mass=0.81, final_mass_error=0.02)

    # The standard deviation and the mean are not swapped
    assert dict(zip(flags_dict, bounds))['mag_offset'] == (0.3, 0)
    assert flags_dict['mag_offset'] == ['norm']
    assert manual_fit['mag_offset'] == 0
    assert (fixed_values['final_mass'], fixed_values['final_mass_error']) == (0.81, 0.02)
    assert 'final_mass_min' not in fixed_values
    checkFixedValues(fixed_values)

    # The final mass of the manual fit is written at the start
    obs.disruption_on, obs.fit_data = False, ('lum', 'lag')
    messages = "\n".join(checkManualFit(manual_fit, obs, flags_dict, fixed_values))
    assert "Final mass of the main fragment in the manual fit" in messages

    # The offset does not change the likelihood if the light curve is not fitted
    _, flags_dict, fixed_values = removeUnusedNoise(bounds, flags_dict, fixed_values, ('lag', ))
    assert 'mag_offset' not in flags_dict
    assert 'final_mass' in fixed_values



def testEarlyEndOfTheSimulationIsReported(tmp_path):
    """ Check that there is a warning if the simulation of the manual fit ends while the main fragment is
        still fast.
    """

    const = manualFit(fragmentation_entries=[], fragmentation_on=False, erosion_on=False, m_init=1.0, \
        sigma=5e-9, h_kill=70000.0)

    for h_kill, is_warned in ((70000.0, True), (1000.0, False)):
        const.h_kill = h_kill
        obs, _, flags_dict, fixed_values, manual_fit = loadManualFit(tmp_path, const, final_mass=0.5)
        obs.disruption_on, obs.fit_data = False, ('lum', 'lag')

        messages = "\n".join(checkManualFit(manual_fit, obs, flags_dict, fixed_values))
        assert ("ends before the ablation stops" in messages) == is_warned



def testLostMainFragmentIsReported(tmp_path):
    """ Check that there is a warning if nothing is left of the main fragment of the manual fit. """

    # The main fragment is eroded away
    obs, _, flags_dict, fixed_values, manual_fit = loadManualFit(tmp_path, manualFit(), final_mass=0.5)
    obs.disruption_on, obs.fit_data = False, ('lum', 'lag')

    messages = "\n".join(checkManualFit(manual_fit, obs, flags_dict, fixed_values))
    assert "Nothing is left of the main fragment" in messages
    assert "ends before the ablation stops" not in messages



def testFinalMassCannotBeSampled(tmp_path):
    """ Check that a final mass which is given as a prior and not as a fixed value is an error, and also one
        which is not positive.
    """

    prior_file = tmp_path/'test.prior'
    prior_file.write_text("m_init,1,10,log\nfinal_mass,0.04,0.81,norm\n")

    with pytest.raises(ValueError, match='final_mass,0.8,fix'):
        loadPriorsAndGenerateBounds(loadExample(), str(prior_file))

    with pytest.raises(ValueError, match='final_mass'):
        checkFixedValues({'final_mass': 0.0})



def testFinalMassIsDescribed():
    """ Check the text with the final mass of the samples, which is left out for the faint meteors. """

    masses = np.linspace(0.7, 0.9, 201)
    text = describeFinalMass([{'final_mass': mass, 'final_speed': 990.0} for mass in masses] + [None])
    assert text == "Final mass of the main fragment: 0.8 95CI (0.705 - 0.895) kg at 1.0 km/s"

    # It is not the mass of a meteorite if the simulation ends too early
    text = describeFinalMass([{'final_mass': mass, 'final_speed': 12e3} for mass in masses])
    assert "at 12.0 km/s, where the simulation ends before the ablation stops" in text

    # The runs of older versions have no final mass
    for const_backups in ([{'final_mass': 1e-9, 'final_speed': 990.0}], \
        [{'rho_mass_weighted': 3500.0}], [None], []):
        assert describeFinalMass(const_backups) == ""
