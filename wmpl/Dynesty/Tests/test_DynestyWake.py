""" Tests of the comparison of the measured wake profiles with the simulated wake. """

from __future__ import print_function, division, absolute_import

import copy
import json
import pickle

import numpy as np
import pytest
import scipy.stats

from wmpl.Dynesty.DynestyMetSim import jsonDefault
from wmpl.Dynesty.Priors import DEFAULT_FIT_DATA, FIT_DATA_NOISE, addWakeNoise, boundsMinMaxFlags
from wmpl.Dynesty.Wake import WAKE_BACKGROUND_SIGMA, WAKE_EXTENSION, WAKE_NOISE_RANGE, WAKE_PSF, \
    WAKE_SCALE_SIGMA, WakeProfile, findWakeFiles, lightExtent, logLikelihoodWake, matchWakes, \
    measureBackgroundNoise, measurePointSpread, pointSpread, wakeHeightsToSimulate
from wmpl.MetSim.GUI import SimulationResults
from wmpl.MetSim.MetSimErosion import Constants, runSimulation
from wmpl.Utils.Math import scaleByNoise


# Heights of the wake profiles (m)
WAKE_HEIGHTS = (92000.0, 90000.0, 88000.0, 86000.0)

# Noise of the background and relative error of the simulated measurements
NOISE_FLOOR = 150.0
NOISE_WAKE = 0.05



def makeConstants(**kwargs):
    """ Make a meteoroid of 0.05 g at 23 km/s which erodes into grains.

    Keyword arguments:
        kwargs: [dict] Constants to change.

    Return:
        const: [Constants object] Constants of the simulation.
    """

    const = Constants()
    const.dens_co = np.array(const.dens_co)
    const.dt = 0.005
    const.v_init = 23000.0
    const.zenith_angle = np.radians(40.0)
    const.m_init = 5e-5
    const.rho = 800.0
    const.sigma = 3e-8
    const.erosion_on = True
    const.erosion_height_start = 100000.0
    const.erosion_coeff = 1e-7
    const.erosion_height_change = 50000.0
    const.erosion_coeff_change = 1e-7
    const.erosion_mass_index = 1.8
    const.erosion_mass_min = 1e-10
    const.erosion_mass_max = 1e-8
    const.disruption_on = False
    const.__dict__.update(kwargs)

    return const



def simulateWakes(const, profiles):
    """ Simulate the wake at the heights of the profiles.

    Arguments:
        const: [Constants object] Constants of the simulation.
        profiles: [list of WakeProfile objects] Measured profiles.

    Return:
        sim: [SimulationResults object] Simulation with the wakes.
    """

    const = copy.deepcopy(const)
    const.wake_heights = wakeHeightsToSimulate(profiles, const)
    const.wake_extension = WAKE_EXTENSION

    frag_main, results_list, wake_results = runSimulation(const, compute_wake=True)
    sim = SimulationResults(const, frag_main, results_list, [None]*len(results_list))
    sim.wake_results = wake_results

    return sim



def simulateProfiles(const, gain=1.0, seed=0, psf=WAKE_PSF):
    """ Simulate the measurement of the wake, with a different brightness scale and shift of every profile.

    Arguments:
        const: [Constants object] Constants of the simulation.

    Keyword arguments:
        gain: [float] Factor of the brightness of all profiles. 1 by default.
        seed: [int] Seed of the random numbers. 0 by default.
        psf: [tuple] Point spread function. WAKE_PSF by default.

    Return:
        profiles: [list of WakeProfile objects] Measured profiles.
    """

    rng = np.random.default_rng(seed)

    length = np.arange(-190.0, 38.0, 1.5)
    profiles = [WakeProfile('1', i, height, length, np.zeros(len(length)), NOISE_FLOOR, psf) \
        for i, height in enumerate(WAKE_HEIGHTS)]
    matched = matchWakes(profiles, simulateWakes(const, profiles))

    for profile, wakes in zip(profiles, matched):

        sim_length, sim_luminosity = profile.simulatedProfile(wakes)
        signal = rng.uniform(1e4, 3e4)*np.interp(length - rng.uniform(-5, 5), sim_length, \
            sim_luminosity/np.max(sim_luminosity))

        profile.intensity = gain*(signal*(1.0 + NOISE_WAKE*rng.normal(size=len(length))) \
            + NOISE_FLOOR*rng.normal(size=len(length)) + 100.0)
        profile.noise_floor = gain*NOISE_FLOOR

    return profiles



def testLikelihoodDoesNotDependOnTheGain():
    """ Check that the brightness units of the camera only add a constant to the log likelihood. """

    const = makeConstants()
    other_const = makeConstants(erosion_coeff=2e-7)

    differences = []
    for gain in (1.0, 0.01):
        profiles = simulateProfiles(const, gain=gain)
        differences.append(logLikelihoodWake(simulateWakes(const, profiles), profiles, NOISE_WAKE) \
            - logLikelihoodWake(simulateWakes(other_const, profiles), profiles, NOISE_WAKE))

    assert differences[0] > 10
    assert np.isclose(differences[0], differences[1], rtol=1e-6)



@pytest.mark.parametrize('name, factor', [('erosion_coeff', 1.5), ('erosion_coeff', 0.67), ('sigma', 1.5), \
    ('sigma', 0.67)])
def testTrueValuesAreMoreLikely(name, factor):
    """ Check that the likelihood of the wake is higher for the true values than for wrong ones. """

    const = makeConstants()
    profiles = simulateProfiles(const)
    wrong_const = makeConstants(**{name: factor*getattr(const, name)})

    assert logLikelihoodWake(simulateWakes(const, profiles), profiles, NOISE_WAKE) \
        > logLikelihoodWake(simulateWakes(wrong_const, profiles), profiles, NOISE_WAKE) + 10



def testTimeStep():
    """ Check that the simulated profiles hardly depend on the time step, although the grains are only
        released once in every step.
    """

    profiles = simulateProfiles(makeConstants())

    simulated = []
    for dt in (0.005, 0.001):
        matched = matchWakes(profiles, simulateWakes(makeConstants(dt=dt), profiles))
        simulated.append([profile.simulatedProfile(wakes)[1] for profile, wakes in zip(profiles, matched)])

    for coarse, fine in zip(*simulated):
        assert np.max(np.abs(coarse/np.max(coarse) - fine/np.max(fine))) < 0.01



def testShiftScaleAndBackground():
    """ Check that the shift, the brightness scale and the background of a profile are found. """

    length = np.arange(-190.0, 38.0, 1.5)
    sim_length = np.arange(-250.0, 80.0, 0.25)
    sim_luminosity = 7.0*pointSpread(sim_length, *WAKE_PSF)

    intensity = 20000.0*np.interp(length - 3.4, sim_length, sim_luminosity/np.max(sim_luminosity)) + 500.0
    profile = WakeProfile('1', 0, 90000.0, length, intensity, NOISE_FLOOR)
    _, (shift, scale, background) = profile.logLikelihood(sim_length, sim_luminosity, NOISE_WAKE, \
        return_fit=True)

    assert np.isclose(shift, 3.4, atol=0.11)
    assert np.isclose(scale, 20000.0, rtol=0.02)
    assert np.isclose(background, 500.0, atol=100.0)



def testIntegralOverTheScaleAndTheBackground():
    """ Check that the likelihood integrated over the brightness scale and the background is the same as if
        the integral is computed on a grid.
    """

    # Use a flat simulated wake, for which the shift does not matter
    length = np.arange(-190.0, 38.0, 1.5)
    intensity = 3000.0 + NOISE_FLOOR*np.random.default_rng(0).normal(size=len(length))
    profile = WakeProfile('1', 0, 90000.0, length, intensity, NOISE_FLOOR)
    log_likelihood = profile.logLikelihood(np.array([-1000.0, 1000.0]), np.ones(2), NOISE_WAKE)

    # Compute the residuals on a grid of the logarithm of the scale and of the background
    signal, floor_corr, error_corr = profile.prepared
    log_scale, background = np.meshgrid(np.log(3000.0) + np.arange(-1.2, 1.2, 0.01), \
        np.arange(-3000.0, 3000.0, 25.0))
    residuals = scaleByNoise(intensity[:, np.newaxis], NOISE_FLOOR, NOISE_WAKE) \
        - scaleByNoise(np.exp(log_scale.ravel()) + background.ravel(), NOISE_FLOOR, NOISE_WAKE)

    # Compute the likelihood with the covariance of the points
    total_noise = np.hypot(NOISE_FLOOR, NOISE_WAKE*signal)
    covariance = (NOISE_FLOOR**2*floor_corr + NOISE_WAKE**2*np.outer(signal, signal)*error_corr) \
        /np.outer(total_noise, total_noise)
    terms = scipy.stats.multivariate_normal.logpdf(residuals.T, cov=covariance) \
        + scipy.stats.norm.logpdf(log_scale.ravel(), np.log(np.max(signal)), WAKE_SCALE_SIGMA) \
        + scipy.stats.norm.logpdf(background.ravel(), 0, WAKE_BACKGROUND_SIGMA*NOISE_FLOOR) \
        - np.sum(np.log(np.hypot(NOISE_FLOOR, NOISE_WAKE*intensity)))

    assert np.isclose(log_likelihood, np.logaddexp.reduce(terms) + np.log(0.01*25.0), atol=0.1)



def testMeteoroidWhichDidNotReachTheHeight():
    """ Check that a simulation which ends above a measured wake has a finite but much lower likelihood. """

    const = makeConstants()
    profiles = simulateProfiles(const)
    small = simulateWakes(makeConstants(m_init=1e-9, erosion_on=False), profiles)

    assert matchWakes(profiles, small)[-1] == []

    log_likelihood = logLikelihoodWake(small, profiles, NOISE_WAKE)
    assert np.isfinite(log_likelihood)
    assert log_likelihood < logLikelihoodWake(simulateWakes(const, profiles), profiles, NOISE_WAKE) - 100



def testLightExtent():
    """ Check that the light of equal grains fills the space between them, and that other fragments stay
        where they are.
    """

    class Fragment(object):
        def __init__(self, m_init):
            self.m_init = m_init

    class SimulatedWake(object):
        frag_list = [Fragment(mass) for mass in (1e-9, 1e-3, 1e-9, 1e-9)]
        length_points = np.array([-10.0, 0.0, -30.0, -18.0])

    back, front = lightExtent(SimulatedWake())

    # The light ends halfway between the grains in the square root of the distance
    middle = -(np.sqrt(10.0) + np.sqrt(18.0))**2/4
    assert np.isclose(back[0], middle)
    assert np.allclose(front[1] - back[1], 0.25)
    assert np.isclose(back[0], front[3])
    assert np.isclose(back[3], front[2])



def testMeasuredPointSpreadAndNoise():
    """ Check that the point spread function and the noise of the background are measured on the profiles. """

    psf = (4.0, 18.0, 0.35)
    profiles = simulateProfiles(makeConstants(erosion_coeff=1e-9), psf=psf)

    noise = measureBackgroundNoise(profiles)
    assert np.isclose(noise, NOISE_FLOOR, rtol=0.35)

    core, halo, halo_part = measurePointSpread(profiles)
    assert np.isclose(core, psf[0], rtol=0.15)
    assert np.isclose(halo, psf[1], rtol=0.4)
    assert np.isclose(halo_part, psf[2], atol=0.12)



def testPointSpreadKeepsItsWings():
    """ Check that the background does not take the light of the wide part of the point spread function of
        bright wakes, which is still above the noise at the front end of the profiles.
    """

    psf = (4.0, 30.0, 0.45)
    profiles = simulateProfiles(makeConstants(erosion_coeff=1e-9), psf=psf)

    _, halo, halo_part = measurePointSpread(profiles)
    assert np.isclose(halo, psf[1], rtol=0.25)
    assert np.isclose(halo_part, psf[2], atol=0.08)



def testFilesOfOtherSites(tmp_path):
    """ Check that only the files of the sites in the trajectory are used. """

    class Observations(object):
        def __init__(self, station_id):
            self.station_id = station_id

    class Trajectory(object):
        def __init__(self, station_ids):
            self.observations = [Observations(station_id) for station_id in station_ids]

    for name in ('wid_01_028.txt', 'wid_02_027.txt', 'wid_03_030.txt', 'wid_G1_030.txt', 'ev_01.txt'):
        (tmp_path/name).write_text("")

    wake_files = findWakeFiles(Trajectory(['1', '2']), str(tmp_path))
    assert wake_files == [str(tmp_path/'wid_01_028.txt'), str(tmp_path/'wid_02_027.txt')]

    # The trajectory from the EMCCD cameras has none of the sites
    assert findWakeFiles(Trajectory(['01G', '02G']), str(tmp_path)) == []



def testSavedProfiles():
    """ Check that the profiles can be saved and give the same likelihood after they are loaded. """

    const = makeConstants()
    profiles = simulateProfiles(const)
    sim = simulateWakes(const, profiles)
    log_likelihood = logLikelihoodWake(sim, profiles, NOISE_WAKE)

    saved = json.loads(json.dumps(profiles, default=jsonDefault))
    for loaded in ([WakeProfile(**profile) for profile in saved], pickle.loads(pickle.dumps(profiles))):

        assert np.isclose(logLikelihoodWake(sim, loaded, NOISE_WAKE), log_likelihood, rtol=1e-12)



def testWakeNoiseIsSampled():
    """ Check that the error of the wake is only added if the wake is fitted and the error is not given. """

    bounds, flags_dict = [(1.0, 2.0)], {'m_init': ['log']}
    assert 'wake' in FIT_DATA_NOISE
    assert 'wake' not in DEFAULT_FIT_DATA

    assert addWakeNoise(bounds, flags_dict, {}, ('lum', 'lag')) == (bounds, flags_dict)
    assert addWakeNoise(bounds, flags_dict, {'noise_wake': 0.1}, ('lum', 'wake')) == (bounds, flags_dict)

    # The range is also used if the prior file has no limits
    limits = boundsMinMaxFlags('noise_wake', None, np.nan, np.nan, ['log'], {}, {})[:2]
    assert np.allclose(limits, np.log10(WAKE_NOISE_RANGE))

    new_bounds, new_flags = addWakeNoise(bounds, flags_dict, {}, ('lum', 'wake'))
    assert list(new_flags) == ['m_init', 'noise_wake']
    assert np.allclose(new_bounds[1], np.log10(WAKE_NOISE_RANGE))
