""" Tests of the comparison of the measured wake profiles with the simulated wake. """

from __future__ import print_function, division, absolute_import

import copy
import json
import os
import pickle
import shutil
import types

import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.stats

from wmpl.Dynesty import DynestyMetSim
from wmpl.Dynesty.DynestyMetSim import autoSetupDynestyFiles, constructConstants, describeRunSettings, \
    jsonDefault, runSimulationDynesty
from wmpl.Dynesty.Plots import plotSolutionWake, plotSummarySample, plotWake, plotWakeOverview
from wmpl.Dynesty.Priors import DEFAULT_FIT_DATA, FIT_DATA_NOISE, addWakeNoise, boundsMinMaxFlags
from wmpl.Dynesty.Tests.test_DynestyGroundFrame import EXAMPLE_DIR, EXAMPLE_PICKLE, _observations
from wmpl.Dynesty.Wake import WAKE_BACKGROUND_SIGMA, WAKE_COPY_FOLDER, WAKE_NOISE, WAKE_NOISE_RANGE, \
    WAKE_PSF, WAKE_SCALE_SIGMA, WakeError, WakeProfile, bestWakeNoise, chooseWakeProfiles, copyWakeFiles, \
    defaultPointSpread, findWakeFiles, findWakeFolder, lightExtent, logLikelihoodWake, matchWakes, \
    measureBackgroundNoise, measurePointSpread, pointSpread, wakeExtension, wakeHeightsToSimulate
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
    const.wake_extension = wakeExtension(profiles)

    frag_main, results_list, wake_results = runSimulation(const, compute_wake=True)
    sim = SimulationResults(const, frag_main, results_list, [None]*len(results_list))
    sim.wake_results = wake_results

    return sim



def simulateProfiles(const, gain=1.0, seed=0, psf=WAKE_PSF, spacing=1.5):
    """ Simulate the measurement of the wake, with a different brightness scale and shift of every profile.

    Arguments:
        const: [Constants object] Constants of the simulation.

    Keyword arguments:
        gain: [float] Factor of the brightness of all profiles. 1 by default.
        seed: [int] Seed of the random numbers. 0 by default.
        psf: [tuple] Point spread function. WAKE_PSF by default.
        spacing: [float] Distance between the points along the wake (m). 1.5 by default.

    Return:
        profiles: [list of WakeProfile objects] Measured profiles.
    """

    rng = np.random.default_rng(seed)

    length = np.arange(-190.0, 38.0, spacing)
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

    class SimulatedWake(object):
        mass_init_points = np.array([1e-9, 1e-3, 1e-9, 1e-9])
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



def testPointSpreadOfForeshortenedTracks():
    """ Check that the point spread function is also measured if there are few points in front of the leading
        fragment, and that the usual one gets wider with the spacing of the points.
    """

    psf = (7.0, 28.0, 0.43)
    profiles = simulateProfiles(makeConstants(erosion_coeff=1e-9), psf=psf, spacing=3.5)

    core, halo, halo_part = measurePointSpread(profiles)
    assert np.isclose(core, psf[0], rtol=0.15)
    assert np.isclose(halo, psf[1], rtol=0.3)
    assert np.isclose(halo_part, psf[2], atol=0.12)

    assert np.allclose(defaultPointSpread(profiles), (9.1, 47.95, WAKE_PSF[2]))
    assert np.allclose(defaultPointSpread(simulateProfiles(makeConstants())), (3.9, 20.55, WAKE_PSF[2]))

    # The light which is blurred into the compared part is simulated
    assert np.isclose(wakeExtension(profiles), 200.0 + 20.0 + 5*psf[1])



def testFilesOfOtherSites(tmp_path):
    """ Check that only the files of the sites in the trajectory are used. """

    class Observations(object):
        def __init__(self, station_id):
            self.station_id = station_id

    class Trajectory(object):
        def __init__(self, station_ids):
            self.observations = [Observations(station_id) for station_id in station_ids]

    for name in ('wid_01_028.txt', 'wid_02_027.txt', 'wid_03_030.txt', 'wid_G1_030.txt', 'ev_01.txt', \
        'wid_01_028 (copy).txt', 'wid_01_028_old.txt', 'wid_01_028.bak.txt'):

        (tmp_path/name).write_text("")

    wake_files = findWakeFiles(Trajectory(['1', '2']), str(tmp_path))
    assert wake_files == [str(tmp_path/'wid_01_028.txt'), str(tmp_path/'wid_02_027.txt')]

    # The tracking cameras of the sites have other names if they are combined with the EMCCD cameras
    assert findWakeFiles(Trajectory(['01G', "01T'-Mirfit", '02G', '02T']), str(tmp_path)) == wake_files
    assert findWakeFiles(Trajectory(['01G', "02T'-Mirfit"]), str(tmp_path)) == wake_files[1:]

    # The trajectory from the EMCCD cameras has none of the sites
    assert findWakeFiles(Trajectory(['01G', '02G', '01K', '11T', '01TX']), str(tmp_path)) == []



def _writeWake(folder, elev, azim, frames=(4, 7, 10), intensity=1000):
    """ Write wake files of site 1 for a meteor which moves on the given track.

    Arguments:
        folder: [Path] Folder for the files.
        elev: [ndarray] Elevations of the leading fragment in all frames (radians).
        azim: [ndarray] Azimuths of the leading fragment in all frames, +E of due N (radians).

    Keyword arguments:
        frames: [tuple of int] Frames for which the files are written.
        intensity: [float] Brightness of the leading fragment. 1000 by default.
    """

    folder.mkdir(parents=True, exist_ok=True)

    # Space the points by a small part of the motion between the frames, with positive numbers in the wake as in
    #   the files of mirfit
    numbers = np.arange(-40, 61)
    for frame in frames:

        track = frame + numbers/200.0
        theta = 90 - np.degrees(np.interp(track, np.arange(len(elev)), elev))
        phi = 90 - np.degrees(np.interp(track, np.arange(len(azim)), np.unwrap(azim)))
        light = intensity*np.exp(-np.abs(numbers)/np.where(numbers > 0, 10.0, 2.0))

        lines = ["{:d} {:.5f} {:+.5f} 100 95 0 0 {:.0f} 0 0 0 0".format(*values) \
            for values in zip(numbers, theta, phi, light)]
        (folder/'wid_01_{:03d}.txt'.format(frame)).write_text("# wid\n" + "\n".join(lines) + "\n")



def testFoundWakeFolder(tmp_path):
    """ Check that the wake of the meteor is found below the folder of its pickle file, and that the wakes of
        other meteors are not taken.
    """

    # A track 2 deg long, seen from one site
    elev, azim = np.radians(np.linspace(50, 48, 30)), np.radians(np.linspace(359, 361, 30)%360)
    obs = types.SimpleNamespace(station_id='1', elev_data=elev, azim_data=azim)
    pickle_file = tmp_path/'event'/'event_trajectory.pickle'
    pickle_file.parent.mkdir()
    with open(str(pickle_file), 'wb') as f:
        pickle.dump(types.SimpleNamespace(observations=[obs]), f)

    # There is no wake, or only one of a meteor in another part of the sky
    assert findWakeFolder([str(pickle_file)]) == ""
    _writeWake(tmp_path/'event'/'other_mir', elev + np.radians(2.0), azim)
    assert findWakeFolder([str(pickle_file)]) == ""

    # The names of the folders may have brackets
    wake_dir = tmp_path/'event'/'skyfit2 [1]'/'event_mir'
    _writeWake(wake_dir, elev, azim)
    assert findWakeFolder([str(pickle_file)]) == str(wake_dir)

    # The wake is found if the pickle file with its sites is in the folder of the other cameras, but not with
    #   other kinds of files
    json_file = tmp_path/'event'/'skyfit2 [1]'/'event.json'
    assert findWakeFolder([str(json_file), str(pickle_file)]) == str(wake_dir)
    assert findWakeFolder([str(json_file)]) == ""

    # A copy of the files does not matter, but the user has to choose between different ones
    _writeWake(tmp_path/'event'/'wake', elev, azim)
    assert os.path.basename(findWakeFolder([str(pickle_file)])) in ('event_mir', 'wake')
    _writeWake(tmp_path/'event'/'wake', elev, azim, intensity=900)
    with pytest.raises(WakeError, match="--wake"):
        findWakeFolder([str(pickle_file)])



def testFoundWakeIsFitted(tmp_path):
    """ Check that the wake below the folder of the pickle file is loaded without giving its folder. """

    shutil.copy(os.path.join(EXAMPLE_DIR, EXAMPLE_PICKLE), str(tmp_path))
    with open(str(tmp_path/EXAMPLE_PICKLE), 'rb') as f:
        traj = pickle.load(f, encoding='latin1')

    obs, = [obs for obs in traj.observations if obs.station_id.startswith('01T')]
    _writeWake(tmp_path/'event_mir', obs.elev_data, obs.azim_data)

    # The input is the folder or the file
    for input_path in (tmp_path, tmp_path/EXAMPLE_PICKLE):
        finder = autoSetupDynestyFiles(str(input_path), output_dir=str(tmp_path/'out'))
        obs_data = finder.obsInstance(finder.base_names[0])
        assert obs_data.available_data == DEFAULT_FIT_DATA + ('wake', )
        assert len(obs_data.wake_profiles) == 3

    # The other data are fitted if the files have no light, but not if the user asked for this wake
    _writeWake(tmp_path/'event_mir', obs.elev_data, obs.azim_data, intensity=0)
    for wake_dir, n_events in (("", 1), (str(tmp_path/'event_mir'), 0)):
        finder = autoSetupDynestyFiles(str(tmp_path/EXAMPLE_PICKLE), output_dir=str(tmp_path/'out'), \
            wake_dir=wake_dir)
        assert len(finder.base_names) == n_events
        if n_events:
            assert not getattr(finder.obsInstance(finder.base_names[0]), 'wake_profiles', None)



def testCopyOfTheLastRunIsFound(tmp_path):
    """ Check that the copy of the wake files is used in the output folder, but not for the observations. """

    elev, azim = np.radians(np.linspace(50, 48, 30)), np.radians(np.linspace(100, 102, 30))
    obs = types.SimpleNamespace(station_id='1', elev_data=elev, azim_data=azim)
    pickle_files = [tmp_path/'event'/'event.pickle', tmp_path/'event'/'out'/'event.pickle']
    for pickle_file in pickle_files:
        pickle_file.parent.mkdir()
        with open(str(pickle_file), 'wb') as f:
            pickle.dump(types.SimpleNamespace(observations=[obs]), f)

    # The wake was measured again after the first run
    wake_dir, copy_dir = tmp_path/'event'/'event_mir', tmp_path/'event'/'out'/WAKE_COPY_FOLDER
    _writeWake(wake_dir, elev, azim, frames=(4, 7, 10))
    copyWakeFiles([str(path) for path in sorted(wake_dir.glob('wid_*'))], str(copy_dir.parent))
    assert len(list(copy_dir.iterdir())) == 3
    _writeWake(wake_dir, elev, azim, frames=(4, 7, 10), intensity=900)

    assert findWakeFolder([str(pickle_files[0])]) == str(wake_dir)
    assert findWakeFolder([str(pickle_files[1])]) == str(copy_dir)

    # The files of the next run replace those of the first one
    copyWakeFiles([str(path) for path in sorted(wake_dir.glob('wid_*'))][:2], str(copy_dir.parent))
    assert sorted([path.name for path in copy_dir.iterdir()]) == ['wid_01_004.txt', 'wid_01_007.txt']
    assert '900' in (copy_dir/'wid_01_004.txt').read_text()

    # Nothing is copied if the files are already in the output folder
    copyWakeFiles([str(path) for path in wake_dir.glob('wid_*')], str(tmp_path/'event'))
    assert not (tmp_path/'event'/WAKE_COPY_FOLDER).exists()



def testOutputFolderHasTheWake(tmp_path):
    """ Check that a run saves the wake files and their plot, and that it can be set up again from its output
        folder without the original files.
    """

    pytest.importorskip('dynesty')

    event_dir = tmp_path/'event'
    event_dir.mkdir()
    shutil.copy(os.path.join(EXAMPLE_DIR, EXAMPLE_PICKLE), str(event_dir))
    with open(str(event_dir/EXAMPLE_PICKLE), 'rb') as f:
        traj = pickle.load(f, encoding='latin1')

    obs, = [obs for obs in traj.observations if obs.station_id.startswith('01T')]
    _writeWake(event_dir/'event_mir', obs.elev_data, obs.azim_data)

    DynestyMetSim.setupDirAndRunDynesty(str(event_dir/EXAMPLE_PICKLE), output_dir=str(tmp_path/'out'), \
        prior=os.path.join(EXAMPLE_DIR, 'stony_meteoroid.prior'), only_plot=True, cores=1)
    out_dir, = (tmp_path/'out').iterdir()
    assert len(list(out_dir.glob('*_measured_wake.png'))) == 1

    # Move the output folder and remove the original event
    finder = autoSetupDynestyFiles(str(event_dir/EXAMPLE_PICKLE))
    wake_settings = finder.obsInstance(finder.base_names[0]).wake_settings
    shutil.move(str(out_dir), str(tmp_path/'moved'))
    shutil.rmtree(str(event_dir))

    finder = autoSetupDynestyFiles(str(tmp_path/'moved'/EXAMPLE_PICKLE))
    obs_data = finder.obsInstance(finder.base_names[0])
    assert 'wake' in obs_data.available_data
    assert obs_data.wake_settings == wake_settings



def testMeasuredWakeIsPlotted(tmp_path, monkeypatch):
    """ Check that the measured wake is plotted without a simulation, and which frames are marked as fitted
        if the run does not fit the wake.
    """

    profiles = simulateProfiles(makeConstants())
    profiles[0].fitted = False

    titles = []
    close = plt.close
    monkeypatch.setattr(plt, 'close', lambda fig: (titles.extend([ax.get_title() for ax in fig.axes]), \
        close(fig)))

    for fit_data, n_not_fitted in ((('lum', 'lag', 'wake'), 1), (('lum', 'lag'), len(profiles))):
        titles.clear()
        plotWake(types.SimpleNamespace(wake_profiles=profiles, fit_data=fit_data), None, str(tmp_path), \
            'event_measured')
        assert os.path.isfile(str(tmp_path/'event_measured_wake.png'))
        assert sum(['not fitted' in title for title in titles]) == n_not_fitted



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

    # A prior with a peak has it at the usual error
    for flag, width in (('invgamma', 10), ('norm', WAKE_NOISE/2)):
        limits = boundsMinMaxFlags('noise_wake', None, np.nan, np.nan, [flag], {}, {})[:2]
        assert np.allclose(limits, (width, WAKE_NOISE))

    new_bounds, new_flags = addWakeNoise(bounds, flags_dict, {}, ('lum', 'wake'))
    assert list(new_flags) == ['m_init', 'noise_wake']
    assert np.allclose(new_bounds[1], np.log10(WAKE_NOISE_RANGE))



def testAllSimulationsOfTheRunHaveTheSameGrains(tmp_path):
    """ Check that the light curve, the lag and the saved constants of a run which fits the wake come from the
        same simulation as its wake.
    """

    obs = _observations()
    var_names = ['v_init', 'zenith_angle', 'm_init', 'erosion_height_start', 'erosion_coeff', \
        'erosion_mass_min', 'erosion_mass_max']
    guess = [obs.v_init, obs.zenith_angle, obs.m_init, float(np.max(obs.height_lum)), 1e-7, 1e-10, 1e-8]

    assert not constructConstants(guess, obs, var_names, {}).erosion_grain_fractions

    # Fit the wake too
    obs.fit_data = ('lum', 'lag', 'wake')
    obs.wake_profiles = [WakeProfile('1', 0, float(np.median(obs.height_lum)), np.arange(-190.0, 38.0, 1.5), \
        np.zeros(152), NOISE_FLOOR)]
    with_wake = runSimulationDynesty(guess, obs, var_names, {}, compute_wake=True)
    without_wake = runSimulationDynesty(guess, obs, var_names, {})
    assert np.array_equal(with_wake.luminosity_arr, without_wake.luminosity_arr)
    assert np.array_equal(with_wake.leading_frag_height_arr, without_wake.leading_frag_height_arr, \
        equal_nan=True)

    constructConstants(guess, obs, var_names, {}, dir_path=str(tmp_path), file_name='best_fit.json')
    with open(str(tmp_path/'best_fit.json')) as f:
        assert json.load(f)['erosion_grain_fractions']



def testChosenProfiles():
    """ Check that the fitted profiles are spread over the track of both sites and that only they count. """

    length = np.arange(-190.0, 38.0, 1.5)
    peaks = 1e4*(1.0 + np.random.default_rng(1).uniform(size=30))
    profiles = [WakeProfile(str(1 + i%2), i, 100e3 - 500.0*i, length, peak*np.exp(-0.5*(length/4)**2), \
        NOISE_FLOOR) for i, peak in enumerate(peaks)]

    # All profiles are fitted if there are not more than asked for
    for n_profiles in (0, 30, 40):
        chooseWakeProfiles(profiles, n_profiles)
        assert all([profile.fitted for profile in profiles])

    chooseWakeProfiles(profiles, 10)
    for site_id in ('1', '2'):

        fitted = np.array([profile.fitted for profile in profiles if profile.site_id == site_id])
        site_peaks = np.array([np.max(profile.intensity) for profile in profiles \
            if profile.site_id == site_id])

        # Check that the brightest profile of every three is taken
        assert np.all(np.sum(fitted.reshape(5, 3), axis=1) == 1)
        assert np.all(site_peaks[fitted] == np.max(site_peaks.reshape(5, 3), axis=1))

    # At least one profile of every site is taken
    chooseWakeProfiles(profiles, 1)
    assert sorted([profile.site_id for profile in profiles if profile.fitted]) == ['1', '2']

    # The site with more profiles gets the rest of the share of the other one
    for i, profile in enumerate(profiles):
        profile.site_id = '1' if i < 3 else '2'
    for n_profiles in (10, 20, 29):
        chooseWakeProfiles(profiles, n_profiles)
        assert sum([profile.fitted for profile in profiles]) == n_profiles
        assert all([profile.fitted for profile in profiles[:3]])

    # A star far behind the leading fragment does not count
    chooseWakeProfiles(profiles, 10)
    fitted = [profile.fitted for profile in profiles]
    star = profiles[fitted.index(False, 3)]
    star.intensity = star.intensity + 1e6*np.exp(-0.5*((length + 140)/4)**2)
    chooseWakeProfiles(profiles, 10)
    assert [profile.fitted for profile in profiles] == fitted



def testFittedProfilesArePlotted(tmp_path, monkeypatch):
    """ Check that all fitted profiles are plotted if there are more profiles than plots. """

    const = makeConstants()
    profiles = simulateProfiles(const)
    sim = simulateWakes(const, profiles)
    profiles = [copy.copy(profile) for profile in profiles for _ in range(5)]
    for i, profile in enumerate(profiles):
        profile.fitted = i in (1, 2, 11)

    # Count the plots of both kinds before the figure is closed
    titles = []
    close = plt.close
    monkeypatch.setattr(plt, 'close', lambda fig: (titles.extend([ax.get_title() for ax in fig.axes]), \
        close(fig)))
    plotWake(types.SimpleNamespace(wake_profiles=profiles, noise_wake=NOISE_WAKE), sim, str(tmp_path), \
        'event', max_plots=8)

    titles = [title for title in titles if title]
    assert len(titles) == 8
    assert sum(['not fitted' not in title for title in titles]) == 3



def testRunSettings():
    """ Check that the wake only belongs to the settings of a run which fits it. """

    obs = types.SimpleNamespace(camera_settings="01T lag", wake_settings="wake with 10 of 30 profiles", \
        fit_data=('lum', 'lag'))
    assert describeRunSettings(obs) == "01T lag"

    obs.fit_data = ('lum', 'lag', 'wake')
    assert describeRunSettings(obs) == "01T lag; wake with 10 of 30 profiles"



def testProfilesWhichAreNotFitted():
    """ Check that the profiles which are not fitted do not change the likelihood, also after saving. """

    const = makeConstants()
    profiles = simulateProfiles(const)
    sim = simulateWakes(const, profiles)
    log_likelihood = logLikelihoodWake(sim, profiles[1:], NOISE_WAKE)

    profiles[0].fitted = False
    profiles[0].intensity = profiles[0].intensity[::-1]
    loaded = [WakeProfile(**profile) for profile in json.loads(json.dumps(profiles, default=jsonDefault))]

    for used in (profiles, loaded):
        assert np.isclose(logLikelihoodWake(sim, used, NOISE_WAKE), log_likelihood, rtol=1e-12)



def testBestWakeNoise():
    """ Check that the relative error of the wake is found, and that it is large for a wrong simulation. """

    const = makeConstants()
    profiles = simulateProfiles(const)
    noise_wake = bestWakeNoise(simulateWakes(const, profiles), profiles)

    # The simulated noise is not correlated between the points, unlike in the likelihood
    assert NOISE_WAKE < noise_wake < 3*NOISE_WAKE

    wrong = makeConstants(erosion_coeff=3*const.erosion_coeff)
    assert bestWakeNoise(simulateWakes(wrong, profiles), profiles) > 2*noise_wake



def testCopyWakeFilesEdgeCases(tmp_path):
    """ Check that copyWakeFiles handles empty, array, and missing paths and returns the copied paths. """

    assert copyWakeFiles(None, str(tmp_path)) == []
    assert copyWakeFiles([], str(tmp_path)) == []
    assert copyWakeFiles([str(tmp_path/'missing'/'wid_01_001.txt')], str(tmp_path)) == []

    src_dir = tmp_path/'src'
    src_dir.mkdir()
    src_file = src_dir/'wid_01_004.txt'
    src_file.write_text("# wid\n")

    out_dir = tmp_path/'out'
    out_dir.mkdir()
    copied = copyWakeFiles(np.array([str(src_file)], dtype=str), str(out_dir))
    assert copied == [str(out_dir/WAKE_COPY_FOLDER/'wid_01_004.txt')]
    assert os.path.isfile(copied[0])

    # Calling again with paths already inside the output folder returns them without duplicating
    assert copyWakeFiles(copied, str(out_dir)) == copied



def testMovedObsDataJsonWithWake(tmp_path):
    """ Check that a moved obs_data JSON file with wake profiles can be loaded and plotted without the
        original wake files.
    """

    pytest.importorskip('dynesty')

    event_dir = tmp_path/'event'
    event_dir.mkdir()
    shutil.copy(os.path.join(EXAMPLE_DIR, EXAMPLE_PICKLE), str(event_dir))
    with open(str(event_dir/EXAMPLE_PICKLE), 'rb') as f:
        traj = pickle.load(f, encoding='latin1')

    obs, = [obs for obs in traj.observations if obs.station_id.startswith('01T')]
    _writeWake(event_dir/'event_mir', obs.elev_data, obs.azim_data)

    DynestyMetSim.setupDirAndRunDynesty(str(event_dir/EXAMPLE_PICKLE), output_dir=str(tmp_path/'out'), \
        prior=os.path.join(EXAMPLE_DIR, 'stony_meteoroid.prior'), only_plot=True, cores=1)
    out_dir, = (tmp_path/'out').iterdir()
    obs_json, = out_dir.glob('obs_data_*.json')

    # Move only the JSON and prior to a new folder without the original wake files
    moved_dir = tmp_path/'moved_json'
    moved_dir.mkdir()
    shutil.copy(str(obs_json), str(moved_dir))
    shutil.copy(os.path.join(EXAMPLE_DIR, 'stony_meteoroid.prior'), str(moved_dir))
    shutil.rmtree(str(event_dir))
    shutil.rmtree(str(tmp_path/'out'))

    DynestyMetSim.setupDirAndRunDynesty(str(moved_dir/obs_json.name), only_plot=True, cores=1)
    assert len(list(moved_dir.glob('*_measured_wake.png'))) == 1



def testShallowInputPicklePreferredOverOutputCopy(tmp_path):
    """ Check that scanning a directory which already contains an output subfolder prefers the top-level
        input pickle so the original wake folder is still found.
    """

    shutil.copy(os.path.join(EXAMPLE_DIR, EXAMPLE_PICKLE), str(tmp_path))
    with open(str(tmp_path/EXAMPLE_PICKLE), 'rb') as f:
        traj = pickle.load(f, encoding='latin1')

    obs, = [obs for obs in traj.observations if obs.station_id.startswith('01T')]
    _writeWake(tmp_path/'wake', obs.elev_data, obs.azim_data)

    # Put a copy of the pickle in an existing output subfolder without wake_files
    out_sub = tmp_path/'20191023_091225'
    out_sub.mkdir()
    shutil.copy(str(tmp_path/EXAMPLE_PICKLE), str(out_sub/EXAMPLE_PICKLE))

    finder = autoSetupDynestyFiles(str(tmp_path), output_dir=str(tmp_path))
    obs_data = finder.obsInstance(finder.base_names[0])
    assert 'wake' in obs_data.available_data
    assert len(obs_data.wake_profiles) == 3



@pytest.mark.parametrize('fit_wake', [True, False])
def testPosteriorSolutionWakePlots(tmp_path, fit_wake):
    """ Check that separate grid and MetSim-style stacked wake plots are created in fit_plots for best-fit,
        mode, mean, and median solutions, both when the wake is fitted and when it is only compared.
    """

    obs = _observations()
    const = makeConstants(v_init=obs.v_init, zenith_angle=obs.zenith_angle, m_init=obs.m_init, \
        erosion_height_start=float(np.max(obs.height_lum)), \
        erosion_height_change=float(np.min(obs.height_lum)))
    heights = np.linspace(float(np.max(obs.height_lum)) - 2000.0, float(np.min(obs.height_lum)) + 2000.0, 4)
    length = np.arange(-190.0, 38.0, 1.5)
    profiles = [WakeProfile('1', i, height, length, np.zeros(len(length)), NOISE_FLOOR, WAKE_PSF) \
        for i, height in enumerate(heights)]
    sim_ref = simulateWakes(const, profiles)
    for profile, wakes in zip(profiles, matchWakes(profiles, sim_ref)):
        sim_len, sim_lum = profile.simulatedProfile(wakes)
        profile.intensity = 1e4*np.interp(length, sim_len, sim_lum/np.max(sim_lum)) + 50.0
    obs.wake_profiles = profiles
    obs.noise_wake = NOISE_WAKE
    obs.fit_data = ('lum', 'lag', 'wake') if fit_wake else ('lum', 'lag')

    variables = ['v_init', 'zenith_angle', 'm_init', 'erosion_height_start', 'erosion_coeff', \
        'erosion_mass_min', 'erosion_mass_max']
    values = [obs.v_init, obs.zenith_angle, obs.m_init, float(np.max(obs.height_lum)), 1e-7, 1e-10, 1e-8]
    fixed_values = {'rho': 800.0, 'sigma': 3e-8, 'erosion_mass_index': 1.8}
    if fit_wake:
        variables.append('noise_wake')
        values.append(NOISE_WAKE)

    fit_plots = tmp_path/'fit_plots'
    plotSolutionWake(obs, values, variables, fixed_values, str(fit_plots), 'event_best_fit', \
        color_sim='tab:red', label_sim='Best Fit')

    for name, color in (('mode', 'red'), ('mean', 'blue'), ('median', 'cornflowerblue')):
        plotSummarySample(obs, values, variables, fixed_values, str(tmp_path), 'event', name, color)

    for solution in ('best_fit', 'mode', 'mean', 'median'):
        assert (fit_plots/'event_{:s}_wake.png'.format(solution)).is_file()
        assert (fit_plots/'event_{:s}_wake_overview.png'.format(solution)).is_file()
