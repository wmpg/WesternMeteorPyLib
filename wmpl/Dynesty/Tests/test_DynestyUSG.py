""" Tests the nested sampling of the USG/CNEOS fireballs, of which only the light curve is measured.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyUSG.py -v
"""

from __future__ import print_function, division, absolute_import

import json
import os
import types

import numpy as np
import pytest
import scipy.stats

import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
from wmpl.Dynesty.FitPriors import writePriorsFromFit
from wmpl.Dynesty.Likelihood import logLikelihoodDynesty, logLikelihoodLumPoints, \
    runSimulationDynesty, simulatedLuminosityUSG
from wmpl.Dynesty.Observations import KT_TNT, ObservationData, USG_ZERO_MAG_INTENSITY, \
    fireballAboveNoise
from wmpl.Dynesty.Plots import plotSimulatedLuminousEfficiency, plotUSGLightCurve, plotUSGSimulation
from wmpl.Dynesty.Priors import loadPriorsAndGenerateBounds
from wmpl.MetSim.GUI import SimulationResults, loadUSGInputFile, saveConstants
from wmpl.MetSim.MetSimErosion import Constants, runSimulation
from wmpl.Utils.AtmosphereDensity import getAtmDensityTable, ATM_TABLE_HT_MIN, ATM_TABLE_HT_MAX
from wmpl.Utils.Math import scaleByNoise
from wmpl.Utils.Physics import trapezoid
from wmpl.Utils.TrajConversions import date2JD


# Height of the peak (m), speed (m/s) and power of a zero-magnitude meteor (W) of the synthetic fireball
PEAK_HEIGHT = 30000.0
SPEED = 18000.0
P_0M = 3030.0

# Noise of the synthetic light curve (W)
NOISE = 2e8



def makeFireball():
    """ Make the constants of a fireball which slows down strongly before the end.

    Return:
        [Constants object] Constants of the simulation.
    """

    const = Constants()
    const.v_init, const.m_init, const.rho, const.sigma = SPEED, 1000.0, 3300.0, 0.01/1e6
    const.zenith_angle, const.erosion_on, const.disruption_on = np.radians(45), False, False
    const.lum_eff_type, const.lum_eff, const.P_0m, const.dt = 0, 5.0, P_0M, 0.01
    const.h_kill, const.v_kill = 1000.0, 3000.0

    # Take the atmosphere at the location and the time in the USG file
    const.atm_density_model = 'table'
    const.atm_table_ht, const.atm_table_log10_rho = getAtmDensityTable(np.radians(20), np.radians(30), \
        ATM_TABLE_HT_MIN, ATM_TABLE_HT_MAX, date2JD(2020, 1, 1, 10, 0, 0))

    return const



def writeUSGFile(file_path, time_data, luminosity, additional_lcs=False):
    """ Write a USG input file in the format of the MetSim GUI.

    Arguments:
        file_path: [str] Path to the file.
        time_data: [ndarray] Times (s).
        luminosity: [ndarray] Luminosity (W).

    Keyword arguments:
        additional_lcs: [bool] Write another light curve too. False by default.

    Return:
        [str] Path to the file.
    """

    intensity = luminosity/P_0M*USG_ZERO_MAG_INTENSITY
    with open(file_path, 'w') as f:
        f.write('time = "2020-01-01 10:00:00"\nlat, lon, ht = 20.0, 30.0, {:f}\n'.format(PEAK_HEIGHT/1000))
        f.write("azimuth, entry_angle, v = 120.0, 45.0, {:f}\nP_0m_bolo = {:f}\n".format(SPEED/1000, P_0M))
        f.write("usg_intensity_data = {!r}\n".format([(float(t), float(value)) \
            for t, value in zip(time_data, intensity)]))
        if additional_lcs:
            f.write("additional_lcs = {'GLM': [(-0.1, -15.0), (0.0, -16.0), (0.1, -15.0)]}\n")

    return str(file_path)



def makeEvent(tmp_path, noise=0.0, **kwargs):
    """ Simulate a fireball and write its light curve to a USG file, with the time counted from an arbitrary
        zero.

    Arguments:
        tmp_path: [Path object] Folder for the file.

    Keyword arguments:
        noise: [float] Standard deviation of the noise (W). 0 by default.
        **kwargs: Options of writeUSGFile.

    Return:
        usg_file, const, peak_height: [tuple] Path to the file, constants of the fireball and the height at
            the brightest point (m).
    """

    const = makeFireball()
    results = SimulationResults(const, *runSimulation(const, compute_wake=False))
    luminosity = np.nan_to_num(np.array(results.luminosity_arr, dtype=float))
    peak = np.argmax(luminosity)

    # Take the points around the peak, also after the end, with the luminosity averaged between the points
    time_data = np.arange(-2.0, 3.0, 0.02)
    energy = np.cumsum(luminosity)*const.dt
    observed = np.diff(np.interp(np.append(time_data, 3.0) - 0.01 + results.time_arr[peak], \
        results.time_arr, energy))/0.02
    observed += np.random.default_rng(1).normal(0, noise, len(observed))

    usg_file = writeUSGFile(tmp_path/'usg_event.txt', time_data + 5.0, observed, **kwargs)

    return usg_file, const, float(results.leading_frag_height_arr[peak])



def loadEvent(usg_file, peak_height, const):
    """ Load the light curve of a synthetic fireball for the likelihood.

    Arguments:
        usg_file: [str] Path to the USG file.
        peak_height: [float] Height at the peak (m).
        const: [Constants object] Constants of the fireball.

    Return:
        obs_data, fixed_values: [tuple] Observations, and all parameters of the fireball (dictionary).
    """

    obs_data = ObservationData(usg_file, lum_noise_prior=np.nan, usg_input=True)
    obs_data.fit_data, obs_data.disruption_on, obs_data.lum_eff_type = ('lum', ), False, 0
    obs_data.dt, obs_data.h_kill, obs_data.v_kill = const.dt, const.h_kill, const.v_kill

    fixed_values = {name: getattr(const, name) for name in ('v_init', 'rho', 'sigma', 'zenith_angle', \
        'erosion_on', 'lum_eff', 'gamma')}
    fixed_values['peak_height'] = peak_height

    return obs_data, fixed_values



def testLoadUSGFile(tmp_path):
    """ Check the loaded light curve, that the motion is not made up, and that no files are written next to
        the input file.
    """

    usg_file, const, _ = makeEvent(tmp_path, noise=NOISE, additional_lcs=True)
    obs_data = ObservationData(usg_file, lum_noise_prior=np.nan, usg_input=True)

    # The files of the loader are not written next to the input file
    assert os.listdir(str(tmp_path)) == ['usg_event.txt']

    # The time is zero at the peak
    assert obs_data.time_lum[np.argmax(obs_data.luminosity)] == 0
    assert obs_data.peak_height == pytest.approx(PEAK_HEIGHT)
    assert set(obs_data.stations_lum) == {'CNEOS'}

    # A file loaded after another one does not take its light curves
    other_file = writeUSGFile(tmp_path/'other.txt', obs_data.time_lum, obs_data.luminosity)
    _, traj = loadUSGInputFile(str(tmp_path), os.path.basename(other_file))
    assert [obs.station_id for obs in traj.observations] == ['CNEOS']

    # The points below zero are kept as noise, but have no magnitude
    assert np.any(obs_data.luminosity < 0)
    assert np.array_equal(np.isnan(obs_data.absolute_magnitudes), obs_data.luminosity <= 0)
    assert obs_data.noise_lum == pytest.approx(NOISE, rel=0.4)

    assert obs_data.available_data == ('lum', )
    assert np.all(np.isnan(obs_data.velocities)) and np.all(np.isnan(obs_data.lag))
    # Check the luminous efficiency from the total energy
    energy = np.sum(obs_data.luminosity)*0.02
    assert obs_data.lum_eff_brown == pytest.approx(12.12*(energy/KT_TNT)**0.115, rel=1e-3)



def testLikelihoodInTime(tmp_path):
    """ Check that the true fireball reproduces the light curve in time, which it does not with the heights
        computed at a constant speed, and that a wrong height of the peak or mass is less likely.
    """

    usg_file, const, peak_height = makeEvent(tmp_path)
    obs_data, fixed_values = loadEvent(usg_file, peak_height, const)

    results = runSimulationDynesty([const.m_init], obs_data, ['m_init'], fixed_values)
    luminosity, height = simulatedLuminosityUSG(results, obs_data)

    peak_luminosity = np.max(obs_data.luminosity)
    assert np.max(np.abs(luminosity - obs_data.luminosity)) < 0.02*peak_luminosity

    # There is no light after the end of the simulation
    assert (luminosity[-1] == 0) and np.isnan(height[-1])

    # The fireball is higher than it would be at a constant speed
    bright = np.isfinite(height) & (luminosity > 0.1*peak_luminosity) & (obs_data.time_lum > 0)
    height_constant_speed = obs_data.height_lum - PEAK_HEIGHT + peak_height
    assert np.max((height - height_constant_speed)[bright]) > 500


    obs_data.noise_lum = NOISE
    log_likelihood = lambda mass, **values: logLikelihoodDynesty([mass], obs_data, {'m_init': []}, \
        dict(fixed_values, **values))

    best = log_likelihood(const.m_init)
    assert np.isfinite(best)
    assert best > log_likelihood(1.1*const.m_init) + 10
    assert best > log_likelihood(const.m_init, peak_height=peak_height + 1000) + 10

    # A fireball which does not reach the height of the peak is rejected
    assert log_likelihood(const.m_init, peak_height=2000.0) == -np.inf



def testTimeStep(tmp_path):
    """ Check that the simulated light curve is not shifted in time by a long time step. """

    usg_file, const, peak_height = makeEvent(tmp_path)
    obs_data, fixed_values = loadEvent(usg_file, peak_height, const)

    # Compute the mean time of the light with a short and a long step
    mean_times = []
    for time_step in (0.002, 0.04):
        obs_data.dt = time_step
        results = runSimulationDynesty([const.m_init], obs_data, ['m_init'], dict(fixed_values, dt=time_step))
        assert results.const.dt == time_step

        luminosity, _ = simulatedLuminosityUSG(results, obs_data)
        mean_times.append(np.sum(luminosity*obs_data.time_lum)/np.sum(luminosity))

        # No light is lost between the points
        assert np.sum(luminosity) == pytest.approx(np.sum(obs_data.luminosity), rel=0.01)

    # A shift by half of the long step would be 20 ms
    assert abs(mean_times[1] - mean_times[0]) < 0.004



def testNoiseFloor(tmp_path):
    """ Check that the light curve is only fitted where the fireball is above the noise, and that the points
        around it are an upper limit.
    """

    usg_file, const, peak_height = makeEvent(tmp_path, noise=NOISE)
    obs_data, fixed_values = loadEvent(usg_file, peak_height, const)
    assert obs_data.noise_floor == pytest.approx(NOISE, rel=0.3)

    # All bright points are fitted, and those long after the fireball are not
    fitted = obs_data.lum_fitted
    assert np.all(fitted[obs_data.luminosity > 6*NOISE])
    assert not np.any(fitted[-20:])

    log_likelihood = lambda: logLikelihoodDynesty([const.m_init], obs_data, {'m_init': []}, fixed_values)
    best = log_likelihood()

    # The noise around the fireball does not change the likelihood
    luminosity = obs_data.luminosity.copy()
    obs_data.luminosity = np.where(fitted, luminosity, -5*luminosity)
    assert log_likelihood() == best
    obs_data.luminosity = luminosity

    # A simulation which is bright where nothing was seen is less likely
    obs_data.lum_fitted = fitted & (obs_data.time_lum < 0)
    obs_data.luminosity = np.where(obs_data.lum_fitted, luminosity, 0.0)
    assert log_likelihood() < best - 100



def testFaintPartBetweenFlares():
    """ Check that a faint part between two flares is fitted, and that a single noisy point is not. """

    luminosity = np.random.default_rng(3).normal(0, 1.0, 600)
    luminosity[200:250] += 30.0
    luminosity[350:400] += 30.0
    luminosity[500] = 10.0

    fireball = np.flatnonzero(fireballAboveNoise(luminosity, 1.0))
    assert abs(fireball[0] - 200) < 17
    assert abs(fireball[-1] - 399) < 17
    assert len(fireball) == fireball[-1] - fireball[0] + 1

    # All points are used if nothing is above the noise
    assert np.all(fireballAboveNoise(np.zeros(100), 1.0))



def testNoiseFloorOfUnusualLightCurves(tmp_path, capsys):
    """ Check the noise floor if the zero level is wrong, the light curve is smooth, or it
        is cut at both sides.
    """

    time_data = np.arange(-2.0, 2.0, 0.01)
    fireball = 1e10*np.exp(-0.5*(time_data/0.3)**2)
    noise = np.random.default_rng(4).normal(0, 1e7, len(time_data))

    def load(times, luminosity):
        obs_data = ObservationData(writeUSGFile(tmp_path/'usg.txt', times, luminosity), usg_input=True, \
            lum_noise_prior=np.nan)
        return obs_data, capsys.readouterr().out

    # Without problems, the noise floor is the scatter
    obs_data, output = load(time_data, fireball + noise)
    assert obs_data.noise_floor == pytest.approx(1e7, rel=0.3)
    assert "WARNING" not in output

    # Light below zero after the fireball
    obs_data, output = load(time_data, fireball + noise - 1e8*(time_data > 1.0))
    assert obs_data.noise_floor == pytest.approx(1e8, rel=0.1)
    assert "zero level" in output

    # Almost no scatter at the edges
    obs_data, _ = load(time_data, fireball + 1e-6*noise)
    assert obs_data.noise_floor == pytest.approx(1e7, rel=0.01)

    # Only the bright part
    bright = np.abs(time_data) < 0.3
    obs_data, output = load(time_data[bright], (fireball + noise)[bright])
    assert np.all(obs_data.lum_fitted)
    assert "no part without the fireball" in output



def testRelativeNoise(tmp_path):
    """ Check that the relative noise is added to the constant one, also for other light curves. """

    # Without a relative noise, the distribution is normal
    luminosity = np.array([-2.0, 0.0, 40.0])
    luminosity_sim = np.array([1.0, 0.0, 44.0])
    assert logLikelihoodLumPoints(luminosity, luminosity_sim, 3.0) \
        == pytest.approx(scipy.stats.norm.logpdf(luminosity, luminosity_sim, 3.0))

    # Faint points have the constant noise, and bright ones the relative noise
    assert logLikelihoodLumPoints(np.array([1.0]), np.array([0.0]), 3.0, 0.1) \
        == pytest.approx(scipy.stats.norm.logpdf(1.0, 0.0, 3.0), abs=1e-3)
    assert np.diff(scaleByNoise(np.array([1e6, 1.1e6]), 3.0, 0.1)) == pytest.approx(np.log(1.1)/0.1)

    # A simulation which is too bright is as likely as one which is too faint by the same factor
    too_bright, too_faint = logLikelihoodLumPoints(np.array([1e6, 1e6]), np.array([2e6, 5e5]), 3.0, 0.1)
    assert too_bright == pytest.approx(too_faint)

    # The likelihood is a probability density
    luminosity = np.linspace(-200, 1500, 100001)
    probability = np.exp(logLikelihoodLumPoints(luminosity, 100.0, 3.0, 0.3))
    assert trapezoid(probability, x=luminosity) == pytest.approx(1.0, abs=1e-3)

    # The likelihood is the highest for the true relative noise
    usg_file, const, peak_height = makeEvent(tmp_path, noise=NOISE)
    obs_data, fixed_values = loadEvent(usg_file, peak_height, const)
    results = runSimulationDynesty([const.m_init], obs_data, ['m_init'], fixed_values)
    luminosity, _ = simulatedLuminosityUSG(results, obs_data)
    obs_data.luminosity += np.random.default_rng(2).normal(0, 0.1, len(luminosity))*luminosity

    log_likelihoods = [logLikelihoodDynesty([noise], obs_data, {'noise_lum_rel': []}, \
        dict(fixed_values, m_init=const.m_init)) for noise in (0.01, 0.1, 0.5)]
    assert np.argmax(log_likelihoods) == 1



def testPeakHeightPrior(tmp_path):
    """ Check that the height of the peak is sampled around the reported one with a manual fit, and that the
        noise of the lag is left out.
    """

    usg_file, const, _ = makeEvent(tmp_path, noise=NOISE)
    saveConstants(const, str(tmp_path), 'fit.json')
    obs_data, _ = loadEvent(usg_file, PEAK_HEIGHT, const)

    prior_file, _, _ = writePriorsFromFit(str(tmp_path/'fit.json'), str(tmp_path), usg_input=True)
    bounds, flags_dict, _ = loadPriorsAndGenerateBounds(obs_data, prior_file)

    assert bounds[list(flags_dict).index('peak_height')] == pytest.approx((1000, PEAK_HEIGHT))
    assert flags_dict['peak_height'] == ['norm']
    assert 'noise_lag' not in flags_dict

    # The fitted height of an earlier run is a value of the manual fit, but the prior stays the same
    const.peak_height = PEAK_HEIGHT - 1500.0
    saveConstants(const, str(tmp_path), 'earlier.json')
    prior_file, _, manual_fit = writePriorsFromFit(str(tmp_path/'earlier.json'), str(tmp_path), \
        usg_input=True)
    bounds, flags_dict, fixed_values = loadPriorsAndGenerateBounds(obs_data, prior_file)
    assert bounds[list(flags_dict).index('peak_height')] == pytest.approx((1000, PEAK_HEIGHT))

    sample, _ = DynestyMetSim.simulateManualFit(manual_fit, obs_data, flags_dict, fixed_values)
    assert sample[list(flags_dict).index('peak_height')] == PEAK_HEIGHT - 1500.0

    # The height of the peak is not in the priors of other observations
    prior_file, _, _ = writePriorsFromFit(str(tmp_path/'fit.json'), str(tmp_path))
    with open(prior_file) as f:
        assert 'peak_height' not in f.read()



def testLuminousEfficiency(tmp_path, capsys):
    """ Check that the luminous efficiency of Brown et al. (2002) is used only if there is none in the prior
        file, and that a USG file is not fitted without a prior file.
    """

    usg_file, const, _ = makeEvent(tmp_path, noise=NOISE)

    # There is no default prior for fireballs
    finder = DynestyMetSim.autoSetupDynestyFiles(usg_file, usg_input=True)
    assert not finder.base_names
    assert "needs a prior file" in capsys.readouterr().out

    lines = ["m_init,100,10000,log", "noise_lum,1e7,1e10,log"] + ["{:s},{!r},fix".format(name, \
        float(getattr(const, name))) for name in ('v_init', 'zenith_angle', 'rho', 'sigma', 'rho_grain', \
        'gamma', 'shape_factor', 'erosion_height_start', 'erosion_coeff', 'erosion_mass_index')]
    prior_file = tmp_path/'test.prior'
    prior_file.write_text("\n".join(lines) + "\n")

    finder = DynestyMetSim.autoSetupDynestyFiles(usg_file, prior_file=str(prior_file), usg_input=True)
    fixed_values = finder.input_folder_file[0][4]
    obs_data = finder.obsInstance(finder.base_names[0])
    assert fixed_values['lum_eff_type'] == 0
    assert fixed_values['lum_eff'] == obs_data.lum_eff_brown

    prior_file.write_text("\n".join(lines + ["lum_eff_type,7,fix"]) + "\n")
    finder = DynestyMetSim.autoSetupDynestyFiles(usg_file, prior_file=str(prior_file), usg_input=True)
    fixed_values = finder.input_folder_file[0][4]
    assert (fixed_values['lum_eff_type'] == 7) and ('lum_eff' not in fixed_values)

    # A value without a type is a constant luminous efficiency, also if it is sampled
    for line, is_fixed in (("lum_eff,5,fix", True), ("lum_eff,1,20", False)):
        prior_file.write_text("\n".join(lines + [line]) + "\n")
        finder = DynestyMetSim.autoSetupDynestyFiles(usg_file, prior_file=str(prior_file), usg_input=True)
        flags_dict, fixed_values = finder.input_folder_file[0][3:5]
        assert fixed_values['lum_eff_type'] == 0
        assert ('lum_eff' in flags_dict) != is_fixed
        assert fixed_values.get('lum_eff') == (5 if is_fixed else None)



def testConstantEdges(tmp_path, capsys):
    """ Check that the noise is not zero if the light curve is filled with zeros. """

    # The simulated light curve has no noise, and there is no light after the fireball
    usg_file, _, _ = makeEvent(tmp_path)
    obs_data = ObservationData(usg_file, lum_noise_prior=np.nan, usg_input=True)
    assert obs_data.noise_lum > 0

    # Both edges are constant
    time_data = np.arange(0, 5.0, 0.02)
    luminosity = np.where(np.abs(time_data - 2.5) < 0.5, 1e10, 0.0)
    usg_file = writeUSGFile(tmp_path/'zeros.txt', time_data, luminosity)
    obs_data = ObservationData(usg_file, lum_noise_prior=np.nan, usg_input=True)
    assert obs_data.noise_lum == pytest.approx(0.01*np.max(obs_data.luminosity))
    assert "are constant" in capsys.readouterr().out



def testPlots(tmp_path):
    """ Check that the plots are made with and without a simulation. """

    usg_file, const, peak_height = makeEvent(tmp_path, noise=NOISE)
    obs_data, fixed_values = loadEvent(usg_file, peak_height, const)
    results = runSimulationDynesty([const.m_init], obs_data, ['m_init'], fixed_values)

    plotUSGLightCurve(obs_data, output_folder=str(tmp_path), file_name='data')
    plotUSGSimulation(obs_data, results, str(tmp_path), 'fit')
    plotSimulatedLuminousEfficiency(obs_data, results, str(tmp_path), 'fit')
    assert (tmp_path/'fit_lum_eff.png').exists()
    assert (tmp_path/'data_USG_light_curve.png').exists() and (tmp_path/'fit_USG_light_curve.png').exists()

    # There is no plot of a simulation which does not reach the peak
    results.const.peak_height = 2000.0
    plotUSGSimulation(obs_data, results, str(tmp_path), 'high')
    assert not (tmp_path/'high_USG_light_curve.png').exists()



def testRunUSG(tmp_path, monkeypatch):
    """ Check that a USG file and a manual fit are passed to the sampler, and only the light curve is. """

    usg_file, const, _ = makeEvent(tmp_path, noise=NOISE)
    os.makedirs(str(tmp_path/'fit'))
    saveConstants(const, str(tmp_path/'fit'), 'fit.json')

    runs = []
    monkeypatch.setattr(DynestyMetSim, 'dynestyMainRun', lambda *args, **kwargs: runs.append(args))

    # Run it from the folder of the file, only with its name
    monkeypatch.chdir(tmp_path)
    DynestyMetSim.runFromManualFit(os.path.join('fit', 'fit.json'), os.path.basename(usg_file), \
        fit_params=['m_init'], output_dir=str(tmp_path/'out'), sampler='dynesty', cores=1, \
        only_plot=False, usg_input=True)

    assert len(runs) == 1
    obs_data, flags_dict = runs[0][1], runs[0][3]
    assert obs_data.fit_data == ('lum', )
    assert list(flags_dict) == ['m_init', 'noise_lum_rel', 'peak_height']

    # The manual fit is plotted at the start, and the observations are saved with the run
    out_dir = tmp_path/'out'/'usg_event'
    assert (out_dir/'usg_event_manual_fit_USG_light_curve.png').exists()
    with open(str(out_dir/'obs_data_usg_event.json')) as f:
        assert json.load(f)['usg_input']
