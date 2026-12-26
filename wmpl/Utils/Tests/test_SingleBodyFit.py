""" Tests of the last fragmentation and of the single body below it found by wmpl.Utils.SingleBodyFit, and of
    the use of both by DynamicMassFit when no heights are given. The lengths of the synthetic fireball of
    SyntheticTrajectory are replaced by those of a body whose drag equation is integrated here, independently
    of the solution used in the fit.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_SingleBodyFit.py -v
"""

from __future__ import print_function, division, absolute_import

import contextlib
import copy
import functools
import io
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import scipy.integrate

import matplotlib
matplotlib.use('Agg')

from wmpl.Trajectory.Tests.SyntheticTrajectory import DragMeteor, observeMeteor
from wmpl.Utils.AtmosphereDensity import getAtmDensity_vect
from wmpl.Utils.DragFit import DragFit
from wmpl.Utils.DynamicMassFit import computeFragEndParams
from wmpl.Utils.Physics import ABLATION_COEFF_CHONDRITE, ballisticCoeffMass
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.SingleBodyFit import SINGLE_BODY_SPEED_TIME, SingleBodyFit, singleBodyMotion


# Heights of the fragmentations (m), the last one 5 km above the last point, the growth of the ballistic
#   coefficient in each of them, and its value at the first point (m^2/kg)
HT_FRAG_FIRST = 62000.0
HT_FRAG = 53000.0
K_GROWTH = 2.0
K_FIRST = 0.012

# Noise of the lengths (m), and a large ablation coefficient (s^2/m^2)
LEN_NOISE = 15.0
SIGMA_LARGE = 2e-8



@functools.lru_cache(maxsize=None)
def solvedFireball():
    """ Simulate, observe and solve the synthetic fireball, seen from 86 to 48 km (computed once).

    Return:
        (traj, drag_fit): [tuple] Solved trajectory and its drag fit, from which the geometry is taken.
    """

    with contextlib.redirect_stdout(io.StringIO()):
        traj = observeMeteor(DragMeteor(18000.0, 120.0, 45.0, 0.01, 0.05, 2.7, 6.0)).run()
        drag_fit = DragFit(traj)

    return traj, drag_fit



def observedBody(ht_frags, sigma, growth=K_GROWTH, noise=LEN_NOISE, noise_time=None, seed=1, \
    k_first=K_FIRST):
    """ Give the synthetic fireball the lengths of a body which ablates and fragments at the given heights.

    Arguments:
        ht_frags: [list] Heights of the fragmentations (m).
        sigma: [float] Ablation coefficient (s^2/m^2).

    Keyword arguments:
        growth: [float] Growth of the ballistic coefficient in every fragmentation. K_GROWTH by default.
        noise: [float] Noise of the lengths (m). LEN_NOISE by default.
        noise_time: [float] Correlation time of the noise (s). None by default, for independent points.
        seed: [int] Seed of the noise. 1 by default.
        k_first: [float] Ballistic coefficient at the first point (m^2/kg). K_FIRST by default.

    Return:
        (traj, k_last): [tuple] Trajectory and the ballistic coefficient at its last point (m^2/kg).
    """

    traj, geometry = solvedFireball()
    traj = copy.deepcopy(traj)

    len_frags = geometry.lengthAtHeight(np.array(ht_frags, dtype=np.float64))
    len_first, time_first = geometry.len_grid[geometry.i_first], np.min(geometry.time_data)
    vel_first = geometry.velocityAtLength(len_first)[0]
    vel_air_first = vel_first - geometry.v_rotation
    ht_grid = geometry.heightAtLength(geometry.len_grid)
    rho_grid = getAtmDensity_vect(np.full_like(ht_grid, traj.rend_lat), \
        np.full_like(ht_grid, traj.rend_lon), ht_grid, traj.jdt_ref)


    def ballisticCoeff(length, vel):
        n_frags = np.count_nonzero(length > len_frags)
        return k_first*growth**n_frags*np.exp(sigma*(vel_air_first**2 - (vel - geometry.v_rotation)**2)/6)


    def motion(_, state):
        length, vel = state
        drag = ballisticCoeff(length, vel)*np.interp(length, geometry.len_grid, rho_grid) \
            *(vel - geometry.v_rotation)**2
        return [vel, np.interp(length, geometry.len_grid, geometry.g_grid) - drag]


    time_last = np.max([np.max(obs.time_data) for obs in traj.observations])
    sol = scipy.integrate.solve_ivp(motion, (time_first, time_last), [len_first, vel_first], max_step=0.005, \
        dense_output=True)

    rng = np.random.default_rng(seed)
    for obs in traj.observations:

        time_data = np.array(obs.time_data)
        errors = rng.normal(0.0, noise, len(time_data))
        if noise_time is not None:
            corr = np.exp(-np.abs(time_data[:, None] - time_data[None, :])/noise_time)
            errors = np.linalg.cholesky(corr).dot(errors)

        obs.state_vect_dist = sol.sol(np.maximum(time_data, time_first))[0] + errors
        obs.model_ht = geometry.heightAtLength(obs.state_vect_dist)

    return traj, ballisticCoeff(*sol.y[:, -1])



def fitSingleBody(traj, **kwargs):
    """ Fit the single body without printing. """

    with contextlib.redirect_stdout(io.StringIO()):
        return SingleBodyFit(DragFit(traj), **kwargs)



def pointToPointSpeeds(fit, obs):
    """ Compute the speeds of a station relative to the ground between its consecutive points.

    Arguments:
        fit: [SingleBodyFit object] Fit, from which the speed of the air is taken.
        obs: [ObservedPoints object] Observations of the station.

    Return:
        (time_data, vel_ground): [tuple of ndarrays] Times of the second points (s) and speeds (m/s).
    """

    time_data = np.array(obs.time_data)

    return time_data[1:], np.diff(obs.state_vect_dist)/np.diff(time_data) - fit.v_rotation



def testTheWindowBeginsAtTheLastFragmentation():
    """ With two fragmentations the window begins at the last one, both are found within 1 km, and the
        ballistic coefficient of the last body is that of the truth.
    """

    traj, k_last = observedBody([HT_FRAG_FIRST, HT_FRAG], ABLATION_COEFF_CHONDRITE)
    fit = fitSingleBody(traj)
    ht_jumps = np.interp(fit.len_jumps, fit.len_grid, fit.ht_grid)

    assert len(ht_jumps) == 2
    assert np.all(np.abs(ht_jumps - [HT_FRAG_FIRST, HT_FRAG]) < 1000)
    assert abs(fit.windowHeight() - HT_FRAG) < 300
    assert abs(np.exp(fit.log_k_end)/k_last - 1) < 0.02



def testABodyWithoutFragmentationsIsUsedWhole():
    """ Without fragmentations no jump is found, and the window is the whole observed part. """

    traj, k_last = observedBody([], ABLATION_COEFF_CHONDRITE)
    fit = fitSingleBody(traj)

    assert len(fit.len_jumps) == 0
    assert fit.len_window == fit.len_grid[0]
    assert abs(np.exp(fit.log_k_end)/k_last - 1) < 0.01



def testNoJumpsAreTriedIfNotAllowed():
    """ Without any jumps allowed the whole observed part of a meteor which fragmented is a single body. """

    fit = fitSingleBody(observedBody([HT_FRAG], ABLATION_COEFF_CHONDRITE)[0], max_jumps=0)

    assert len(fit.len_jumps) == 0
    assert fit.len_window == fit.len_grid[0]
    assert fit.probabilities == pytest.approx([1.0])



def testStrongAblationIsNotAFragmentation():
    """ The gradual growth of the ballistic coefficient of a body which ablates four times as strongly as
        chondrites is not taken for a jump, and the ablation coefficient is found.
    """

    traj, k_last = observedBody([], SIGMA_LARGE)
    fit = fitSingleBody(traj)

    assert len(fit.len_jumps) == 0
    assert np.exp(fit.params[3]) == pytest.approx(SIGMA_LARGE, rel=0.2)
    assert abs(np.exp(fit.log_k_end)/k_last - 1) < 0.02



def testCorrelatedNoiseIsNotTakenForFragmentations():
    """ The drifts of the picks are not taken for fragmentations, but for fewer independent points, which
        widen the uncertainty of the ballistic coefficient.
    """

    traj, k_last = observedBody([], ABLATION_COEFF_CHONDRITE, noise_time=0.3)
    fit = fitSingleBody(traj)
    fit_white = fitSingleBody(observedBody([], ABLATION_COEFF_CHONDRITE)[0])

    assert len(fit.len_jumps) == 0
    assert fit.noise_fraction > 0.5
    assert fit.n_eff < 0.5*fit_white.n_eff
    assert fit.log_k_std > fit_white.log_k_std
    assert abs(fit.log_k_end - np.log(k_last)) < 3*fit.log_k_std



def testTheUncertaintyIncludesThatOfTheWindow():
    """ When the noise hides where the last fragmentation was, its interval of heights widens and the
        uncertainty of the mass grows beyond that of the fit with the window fixed.
    """

    traj, k_last = observedBody([HT_FRAG], ABLATION_COEFF_CHONDRITE, noise=100.0)
    fit = fitSingleBody(traj)
    ht_lo, ht_hi = np.interp([fit.len_window_hi, fit.len_window_lo], fit.len_grid, fit.ht_grid)

    assert ht_hi - ht_lo > 500
    assert ht_lo - 1000 < HT_FRAG < ht_hi + 1000
    assert fit.log_k_std > 1.2*fit.log_k_std_fit
    assert abs(fit.log_k_end - np.log(k_last)) < 3*fit.log_k_std

    mass, mass_lo, mass_hi = fit.dynamicMass(3500.0, 0.78, n_sigma=2)
    assert mass_lo < mass < mass_hi
    assert np.log(mass_hi/mass) == pytest.approx(6*fit.log_k_std)



def testTheLimitsOfTheWindowAreWhereTheChiSquaredGrowsByOne():
    """ The lengths of the last jump within 1 sigma have to end where chi2 is larger by 1, and not at the last
        step of the scan before it.
    """

    fit = fitSingleBody(observedBody([HT_FRAG], ABLATION_COEFF_CHONDRITE, noise=100.0)[0])
    free = np.arange(len(fit.params)) < len(fit.params) - 1

    for len_lim in (fit.len_window_lo, fit.len_window_hi):

        _, cost = fit._fit(np.r_[fit.params[:-1], len_lim], free=free, len_max=len_lim)
        assert (cost - fit.cost)/fit.chi2_red == pytest.approx(1, abs=0.05)



@pytest.mark.parametrize("duration", [0.2, 0.8])
def testPicksWhichStopMovingAreNotAFragmentation(duration):
    """ When the picks of the last camera stop moving, for less or for more than the time for which a body has
        to shine, they are left out with a warning, and the last body is that of the fit without them.
    """

    traj, _ = observedBody([HT_FRAG_FIRST], ABLATION_COEFF_CHONDRITE)
    fit = fitSingleBody(traj)
    assert fit.n_left_out == 0
    assert "WARNING" not in fit.summary()

    obs = max(traj.observations, key=lambda obs: obs.time_data[-1])
    time_stopped = np.arange(obs.time_data[-1], obs.time_data[-1] + duration, 0.02)[1:]
    n_stopped = len(time_stopped)
    obs.time_data = np.r_[obs.time_data, time_stopped]
    obs.state_vect_dist = np.r_[obs.state_vect_dist, np.full(n_stopped, obs.state_vect_dist[-1])]
    obs.model_ht = np.r_[obs.model_ht, np.full(n_stopped, obs.model_ht[-1])]
    obs.ignore_list = np.r_[obs.ignore_list, np.zeros(n_stopped)]
    fit_stopped = fitSingleBody(traj)

    assert n_stopped <= fit_stopped.n_left_out < n_stopped + 10
    assert fit_stopped.time_left_out == pytest.approx(duration, abs=0.1)
    assert "last {:d} points".format(fit_stopped.n_left_out) in fit_stopped.summary()
    assert abs(fit_stopped.windowHeight() - fit.windowHeight()) < 100
    assert abs(fit_stopped.log_k_end - fit.log_k_end) < 2*fit.log_k_std

    # Take no speed for an outlier, which leaves only those after the last body
    inliers = fit_stopped.speedInliers(*pointToPointSpeeds(fit_stopped, obs), n_sigma=1e3)
    assert np.all(inliers[:-n_stopped - 10]) and not np.any(inliers[-n_stopped:])



def testAMassWithoutDecelerationIsNotKnown(tmp_path):
    """ A body which is too heavy to decelerate measurably gets a warning instead of a mass, also from
        DynamicMassFit, and the usual one does not.
    """

    traj, _ = observedBody([], ABLATION_COEFF_CHONDRITE)
    fit = fitSingleBody(traj)

    assert fit.massIsDetermined()
    assert "the mass is not known" not in fit.summary()


    traj, _ = observedBody([], ABLATION_COEFF_CHONDRITE, k_first=1e-6)
    fit = fitSingleBody(traj)

    assert not fit.massIsDetermined()
    assert "the mass is not known" in fit.summary()

    # Run the program on it
    savePickle(traj, str(tmp_path), "synthetic_trajectory.pickle")
    res = subprocess.run([sys.executable, "-m", "wmpl.Utils.DynamicMassFit", \
        str(tmp_path/"synthetic_trajectory.pickle"), "--atmsw", "constant"], stdout=subprocess.PIPE, \
        stderr=subprocess.PIPE, universal_newlines=True, env=dict(os.environ, MPLBACKEND="Agg"))

    assert res.returncode == 1
    assert "The dynamic mass was not computed" in res.stderr
    assert "Traceback" not in res.stderr
    assert "Dynamic mass at" not in res.stdout



def testAFragmentationWithFewPointsBelowIsKept():
    """ A last body which shines long enough is kept however few its points are, with a warning. """

    traj, k_last = observedBody([HT_FRAG], ABLATION_COEFF_CHONDRITE)
    for obs in traj.observations:
        below = np.where(obs.model_ht < HT_FRAG)[0]
        obs.ignore_list[np.setdiff1d(below, below[::4])] = 1
    fit = fitSingleBody(traj)

    n_points = np.count_nonzero(fit.len_data > fit.len_window)
    assert fit.n_left_out == 0
    assert 5 <= n_points < 25
    assert "only {:d} points".format(n_points) in fit.summary()
    assert abs(fit.log_k_end - np.log(k_last)) < 3*fit.log_k_std



def testABodyWhichStopsKeepsMovingThroughTheAir():
    """ A body with an enormous drag stops relative to the air and not to the stars, as an air which overtook
        it would push it without limit.
    """

    len_grid = np.linspace(0, 20e3, 200)
    vel, time, log_k = singleBodyMotion(0.0, 15e3, -5.0, np.array([6.0]), np.array([10e3]), len_grid, \
        np.full(200, 0.05), np.zeros(200), 300.0, ABLATION_COEFF_CHONDRITE)

    assert np.all(np.isfinite(np.r_[vel, time, log_k]))
    assert np.min(vel) == pytest.approx(350.0)



def testTheProfileReplacesTheDensity():
    """ The ballistic coefficient goes as the inverse of the density of the atmosphere profile. """

    traj, _ = observedBody([], ABLATION_COEFF_CHONDRITE)
    fit = fitSingleBody(traj)
    ht_table = np.linspace(20e3, 120e3, 1000)
    rho_table = np.interp(ht_table, fit.ht_grid[::-1], np.log10(1.1*fit.rho_grid[::-1]))
    fit_profile = fitSingleBody(traj, atm_table=(ht_table, rho_table))

    assert np.exp(fit.log_k_end - fit_profile.log_k_end) == pytest.approx(1.1, rel=0.005)



@pytest.mark.parametrize("n_points", [0, 10])
def testTooFewPointsAreRefused(n_points):
    """ A trajectory with less points than the smallest model needs asks for the heights. """

    traj = copy.deepcopy(solvedFireball()[0])
    traj.observations = traj.observations[:1]
    n_ignored = len(traj.observations[0].time_data) - n_points
    traj.observations[0].ignore_list = np.array([0]*n_points + [1]*n_ignored)
    drag_fit = copy.copy(solvedFireball()[1])
    drag_fit.traj = traj

    with pytest.raises(ValueError, match="give the heights"):
        SingleBodyFit(drag_fit)



def testAHiddenFragmentationIsInTheUncertainty():
    """ When the noise hides whether the meteor fragmented, the ballistic coefficient is averaged over the
        numbers of jumps which are not excluded, with an uncertainty larger than that of the best one.
    """

    traj, k_last = observedBody([HT_FRAG], ABLATION_COEFF_CHONDRITE, growth=1.4, noise=150.0, \
        noise_time=0.3, seed=2)
    fit = fitSingleBody(traj)

    assert np.sum(fit.probabilities) == pytest.approx(1.0)
    assert np.max(fit.probabilities) < 0.95
    assert fit.log_k_std > 1.2*fit.log_k_std_fit
    assert abs(fit.log_k_end - np.log(k_last)) < 2*fit.log_k_std



def testTheSpeedIsALineAgainstTheAirCrossed():
    """ Against the mass of the air crossed the logarithm of the speed falls with the slope -K above and below
        a fragmentation, which is a kink, and the mean speeds of the stations follow it.
    """

    fit = fitSingleBody(observedBody([HT_FRAG], ABLATION_COEFF_CHONDRITE)[0])
    _, vel_ground, air_column = fit.airColumnMotion()
    slope = np.gradient(np.log(vel_ground), air_column)
    k_grid = np.exp(fit._solve(fit.params)[2])

    # Leave out the thin air, in which gravity is not negligible, and the nodes next to the jump
    dense = (fit.ht_grid < 65000) & (np.abs(fit.len_grid - fit.len_window) > 500)
    assert slope[dense] == pytest.approx(-k_grid[dense], rel=0.03)

    for obs in fit.drag_fit.traj.observations:
        time_data, vel_data = pointToPointSpeeds(fit, obs)
        vel_mean, column_mean = fit.meanSpeeds(time_data, vel_data)
        assert len(vel_mean) > 5
        assert vel_mean == pytest.approx(np.interp(column_mean, air_column, vel_ground), rel=0.03)



def testOutliersAreLeftOutOfTheSpeeds():
    """ The two speeds next to a bad pick are outliers from the motion, and an interval of which the speeds
        left cover less than a half has no mean speed.
    """

    traj = observedBody([HT_FRAG], ABLATION_COEFF_CHONDRITE)[0]
    fit = fitSingleBody(traj)
    obs = copy.deepcopy(traj.observations[0])
    obs.state_vect_dist[20] += 1000.0

    time_data, vel_data = pointToPointSpeeds(fit, obs)
    inliers = fit.speedInliers(time_data, vel_data, 5.0)
    assert np.where(~inliers)[0].tolist() == [19, 20]

    # Leave a single speed in one of the intervals
    intervals = np.floor(time_data/SINGLE_BODY_SPEED_TIME)
    kept = intervals != intervals[20]
    kept[20] = True
    n_all, n_kept = [len(fit.meanSpeeds(time_data[mask], vel_data[mask])[0]) for mask \
        in (np.full(len(kept), True), kept)]
    assert n_kept == n_all - 1

    assert len(fit.speedInliers(np.empty(0), np.empty(0), 3.0)) == 0
    assert len(fit.meanSpeeds(np.empty(0), np.empty(0))[0]) == 0



def testTheDarkFlightBeginsWhereTheSimulatedFragmentEnds():
    """ A body faster than 3 km/s at the last point begins its dark flight where the simulation which
        DynamicMassFit runs for given heights ends, and in the same direction.
    """

    fit = fitSingleBody(observedBody([HT_FRAG_FIRST], ABLATION_COEFF_CHONDRITE, growth=20.0)[0])
    state = fit.darkFlightState()
    _, ht, vel_ground, _ = fit.windowMotion()

    # Give the simulation the mass which has this ballistic coefficient with its Gamma*A
    mass = ballisticCoeffMass(np.exp(fit.log_k_end), 3500.0, 0.7*1.21)
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, lat, lon, ht_end, azim, elev = computeFragEndParams(fit.drag_fit.traj, mass, 3500.0, ht[-1], \
            vel_ground[-1], 0.7*1.21)

    assert state['propagated']
    assert state['vel_gnd'] == pytest.approx(3000.0, abs=1.0)
    assert np.degrees([state['lat'], state['lon']]) == pytest.approx([lat, lon], abs=0.001)
    assert state['ht'] == pytest.approx(1000*ht_end, abs=50.0)
    assert np.degrees([state['azim'], state['elev']]) == pytest.approx([azim, elev], abs=0.1)



def testDynamicMassFitFindsTheWindow(tmp_path):
    """ DynamicMassFit without heights reports the last fragmentation and the ballistic coefficient of the
        single body, and the last point as the beginning of the dark flight if the body is already slower
        than 3 km/s there.
    """

    traj, k_last = observedBody([HT_FRAG_FIRST], ABLATION_COEFF_CHONDRITE, growth=40.0)
    traj.file_name = "synthetic"
    savePickle(traj, str(tmp_path), "synthetic_trajectory.pickle")

    res = subprocess.run([sys.executable, "-m", "wmpl.Utils.DynamicMassFit", \
        str(tmp_path/"synthetic_trajectory.pickle"), "--atmsw", "constant"], stdout=subprocess.PIPE, \
        stderr=subprocess.PIPE, universal_newlines=True, env=dict(os.environ, MPLBACKEND="Agg"))
    assert res.returncode == 0, res.stderr

    ht_frag = float(re.search(r"Last fragmentation at ([\d.]+) km", res.stdout).group(1))
    vel_end, k_end = re.search(r"dark flight at ([\d.]+) km/s, with K = (\S+) m", res.stdout).groups()
    ht_single, ht_end = re.search(r"Single body from ([\d.]+) km to the last point at ([\d.]+) km", \
        res.stdout).groups()
    assert abs(ht_frag - HT_FRAG_FIRST/1000) < 0.3
    assert ht_single == "{:.2f}".format(ht_frag)
    assert abs(float(k_end)/k_last - 1) < 0.02
    assert float(vel_end) < 3
    assert "nan" not in res.stdout
    assert res.stdout.count("Ele MSL   = {:s} km".format(ht_end)) == 3
    assert (tmp_path/"synthetic_dyn_mass_fit.png").exists()
