""" Tests of the fit of the trajectories of objects bound to the Earth on synthetic re-entries.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricTrajectory.py -v
"""

from __future__ import print_function, division, absolute_import

import copy

import numpy as np

from wmpl.Trajectory.GeocentricForces import AtmosphereProfile
from wmpl.Trajectory.GeocentricTrajectory import GeocentricFit, GeocentricMeasurements, \
    GeocentricUncertainties, geocentricElements
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, observeReentry, solveStraight
from wmpl.Utils.Tests.OptionalModules import requires_rebound
from wmpl.Utils.TrajConversions import cartesian2Geo



def fitReentry(reentry, n_coeff, ablation=False, seed=2):
    """ Observe a synthetic re-entry and fit it, starting from the straight-line solution.

    Arguments:
        reentry: [GeocentricReentry] The object.
        n_coeff: [int] Number of values of the ballistic coefficient.

    Keyword arguments:
        ablation: [bool] Fit a ballistic coefficient which changes by ablation. False by default.
        seed: [int] Seed of the random numbers. 2 by default.

    Return:
        (fit, entry, clock_offsets): The fit, the state at the entry interface (time, position, velocity),
            and the true clock offsets of the stations (s).
    """

    traj, _, clock_offsets = observeReentry(reentry, 3, seed)
    measurements = GeocentricMeasurements(copy.deepcopy(traj))
    straight = solveStraight(traj)

    pos_mid = reentry.eciAtTime(0.5*(reentry.t_vis_end - reentry.t_vis_beg))[0]
    jd_mid = reentry.jdVisibleBeg()
    lat, lon, _ = cartesian2Geo(jd_mid, *pos_mid)

    fit = GeocentricFit(measurements, AtmosphereProfile(lat, lon, jd_mid), n_coeff=n_coeff, \
        ablation=ablation)
    fit.fit(straight['init'][0], straight['init'][1])

    return fit, fit.entryState(), clock_offsets



@requires_rebound
def testConstantBallisticCoefficientIsRecovered():
    """ The fit of a shallow re-entry recovers the ballistic coefficient within 5%, the speed at the entry
        interface within 5 m/s, the perigee height within 5 km and the clock offsets of the stations relative
        to the first one within 10 ms.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    fit, entry, clock_offsets = fitReentry(reentry, 1)

    assert entry is not None

    truth = geocentricElements(reentry.pos_entry, reentry.vel_entry)
    elem = geocentricElements(entry[1], entry[2])
    ballistic_coeff = fit.unpack(fit.params)[2][0]

    assert abs(ballistic_coeff/0.005 - 1) < 0.05
    assert abs(elem['speed'] - truth['speed']) < 0.005
    assert abs(elem['perigee_ht'] - truth['perigee_ht']) < 5.0

    # The offsets are fitted relative to the first station of the fit
    station_ids = [stat['station_id'] for stat in fit.measurements.stations]
    fitted = fit.unpack(fit.params)[3]
    for station_id, offset in zip(station_ids, fitted):
        expected = clock_offsets[station_id] - clock_offsets[station_ids[0]]
        assert abs(offset - expected) < 0.01



@requires_rebound
def testStateAtTheReferenceTimeIsTheFittedOne():
    """ The state of the fitted path at the reference time is the fitted state itself. """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    fit, _, _ = fitReentry(reentry, 1)

    pos, vel = fit.stateAt(fit.t_ref)
    assert np.allclose(pos, fit.params[0:3])
    assert np.allclose(vel, fit.params[3:6])



@requires_rebound
def testFragmentationIsFollowedByTwoCoefficients():
    """ With a fragmentation in the middle of the track, the fit with two ballistic coefficients finds the
        rise of the coefficient and recovers the speed at the entry interface within 10 m/s.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005, coeff_change=3.0)
    fit, entry, _ = fitReentry(reentry, 2)

    assert entry is not None

    truth = geocentricElements(reentry.pos_entry, reentry.vel_entry)
    elem = geocentricElements(entry[1], entry[2])
    coeff_1, coeff_2 = fit.unpack(fit.params)[2]

    assert coeff_2 > 1.6*coeff_1
    assert abs(elem['speed'] - truth['speed']) < 0.01



@requires_rebound
def testAblationIsFollowedByAChangingCoefficient():
    """ With a ballistic coefficient which grows over the track, the fit with ablation finds the growth and
        recovers the speed at the entry interface within 10 m/s.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005, coeff_end=3.0)
    fit, entry, _ = fitReentry(reentry, 1, ablation=True)

    assert entry is not None

    truth = geocentricElements(reentry.pos_entry, reentry.vel_entry)
    elem = geocentricElements(entry[1], entry[2])
    coeff_beg, coeff_end = fit.unpack(fit.params)[2]

    assert coeff_end > 1.6*coeff_beg
    assert abs(elem['speed'] - truth['speed']) < 0.01



@requires_rebound
def testDensityAlongTheTrackImprovesTheSpeed():
    """ With a true air density which changes along the track, the fit with the change modelled recovers the
        speed at the entry interface better than with one profile for the whole track.
    """

    # A strong change of the density along the track, 0.5 dex per 1000 km at all heights
    base = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    atmosphere = base.trackAtmosphere()
    atmosphere.gradient = np.full_like(atmosphere.gradient, 5e-4)
    atmosphere.gradient_list = [5e-4]*len(atmosphere.gradient_list)

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005, atmosphere=atmosphere)
    flat = AtmosphereProfile(*reentry.groundPoint(0.5*(reentry.t_vis_beg + reentry.t_vis_end)))

    traj, _, _ = observeReentry(reentry, 3, 2)
    measurements = GeocentricMeasurements(copy.deepcopy(traj))
    straight = solveStraight(traj)
    truth = geocentricElements(reentry.pos_entry, reentry.vel_entry)

    errors = {}
    for name, atm in [('along_track', atmosphere), ('flat', flat)]:
        fit = GeocentricFit(measurements, atm).fit(straight['init'][0], straight['init'][1])
        entry = fit.entryState()
        errors[name] = abs(np.linalg.norm(entry[2]) - truth['speed'])

    assert errors['along_track'] < 0.5*errors['flat']
    assert errors['along_track'] < 0.002



@requires_rebound
def testKeptPathGivesTheResidualsOfOtherTimingOffsets():
    """ The residuals with other timing offsets, which the fit takes from the path it kept, are the same as
        those of a new fit which propagates the path again.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    traj, _, _ = observeReentry(reentry, 3, 2)
    measurements = GeocentricMeasurements(copy.deepcopy(traj))
    straight = solveStraight(traj)

    fit = GeocentricFit(measurements, reentry.atmosphere)
    params = np.concatenate([straight['init'][0], straight['init'][1], [np.log10(0.005)], \
        np.zeros(len(measurements.stations) - 1)])
    fit.residuals(params)

    # A small clock correction only needs a short extension of the path
    times = np.array([fit.t_min - 0.005, fit.t_max])
    fit.modelStates(params, times)
    grid_t = next(iter(fit.grid_cache.values()))[0]
    assert fit.t_min - 0.051 < grid_t[0] <= times[0]

    # Reuse the path for small changes of the offsets
    fit.modelStates(params, times - 0.001)
    assert next(iter(fit.grid_cache.values()))[0] is grid_t

    # Changing one clock must leave the interpolation points of the other stations in place
    times = np.array([fit.t_min - 0.005, fit.t_max + 0.35])
    pos, vel = fit.modelStates(params, times)
    assert np.array_equal(next(iter(fit.grid_cache.values()))[0], grid_t)

    # Extending the path backward keeps the same measurements on exactly the same intervals
    extended = np.array([fit.t_min - 0.41, times[0], times[1]])
    new_pos, new_vel = fit.modelStates(params, extended)
    new_grid = next(iter(fit.grid_cache.values()))[0]
    assert new_grid[0] <= extended[0]
    assert np.array_equal(new_grid[-len(grid_t):], grid_t)
    assert np.allclose(new_pos[1:], pos, rtol=0, atol=1e-10)
    assert np.allclose(new_vel[1:], vel, rtol=0, atol=1e-10)

    shifted = params.copy()
    shifted[7:] = [0.3, -0.4][:len(shifted) - 7]

    kept = fit.residuals(shifted)
    fresh = GeocentricFit(measurements, reentry.atmosphere).residuals(shifted)

    assert len(fit.grid_cache) == 1
    assert np.allclose(kept, fresh, rtol=0, atol=1e-12)



def testAngularUncertaintiesAreCircular():
    """ The spread and the interval of an angle are circular: a tight cluster across 180 deg from the nominal
        value is not split in two.
    """

    unc = GeocentricUncertainties()
    unc.add('node', np.array([178.0, 179.0, 180.0, 181.0, 182.0]*4), 0.0, True)

    assert unc.node < 2.0
    assert 177.0 < unc.node_ci[0] < 180.0 < unc.node_ci[1] < 183.0

    # And across 0/360
    unc.add('peri', np.array([358.0, 359.0, 0.0, 1.0, 2.0]*4), 0.0, True)
    assert unc.peri < 2.0
    assert -3.0 < unc.peri_ci[0] < 0.0 < unc.peri_ci[1] < 3.0
