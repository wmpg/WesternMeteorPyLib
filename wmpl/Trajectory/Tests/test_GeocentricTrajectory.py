""" Tests of the fit of the trajectories of objects bound to the Earth on synthetic re-entries.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricTrajectory.py -v
"""

from __future__ import print_function, division, absolute_import

import copy

import numpy as np

from wmpl.Trajectory.GeocentricForces import AtmosphereProfile
from wmpl.Trajectory.GeocentricTrajectory import GeocentricFit, GeocentricMeasurements, geocentricElements
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, observeReentry, solveStraight
from wmpl.Utils.TrajConversions import cartesian2Geo



def fitReentry(reentry, n_beta, ablation=False, seed=2):
    """ Observe a synthetic re-entry and fit it, starting from the straight-line solution.

    Arguments:
        reentry: [GeocentricReentry] The object.
        n_beta: [int] Number of values of the ballistic coefficient.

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

    fit = GeocentricFit(measurements, AtmosphereProfile(lat, lon, jd_mid), n_beta=n_beta, ablation=ablation)
    fit.fit(straight['init'][0], straight['init'][1])

    return fit, fit.entryState(), clock_offsets



def testConstantBallisticCoefficientIsRecovered():
    """ The fit of a shallow re-entry recovers the ballistic coefficient within 5%, the speed at the entry
        interface within 5 m/s, the perigee height within 5 km and the clock offsets of the stations relative
        to the first one within 10 ms.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 100.0)
    fit, entry, clock_offsets = fitReentry(reentry, 1)

    assert entry is not None

    truth = geocentricElements(reentry.pos_entry, reentry.vel_entry)
    elem = geocentricElements(entry[1], entry[2])
    beta = fit.unpack(fit.params)[2][0]

    assert abs(beta/100.0 - 1) < 0.05
    assert abs(elem['speed'] - truth['speed']) < 0.005
    assert abs(elem['perigee_ht'] - truth['perigee_ht']) < 5.0

    # The offsets are fitted relative to the first station of the fit
    station_ids = [stat['station_id'] for stat in fit.measurements.stations]
    fitted = fit.unpack(fit.params)[3]
    for station_id, offset in zip(station_ids, fitted):
        expected = clock_offsets[station_id] - clock_offsets[station_ids[0]]
        assert abs(offset - expected) < 0.01



def testStateAtTheReferenceTimeIsTheFittedOne():
    """ The state of the fitted path at the reference time is the fitted state itself. """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 100.0)
    fit, _, _ = fitReentry(reentry, 1)

    pos, vel = fit.stateAt(fit.t_ref)
    assert np.allclose(pos, fit.params[0:3])
    assert np.allclose(vel, fit.params[3:6])



def testFragmentationIsFollowedByTwoCoefficients():
    """ With a fragmentation in the middle of the track, the fit with two ballistic coefficients finds the
        drop and recovers the speed at the entry interface within 10 m/s.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 100.0, beta_change=0.3)
    fit, entry, _ = fitReentry(reentry, 2)

    assert entry is not None

    truth = geocentricElements(reentry.pos_entry, reentry.vel_entry)
    elem = geocentricElements(entry[1], entry[2])
    beta_1, beta_2 = fit.unpack(fit.params)[2]

    assert beta_2 < 0.6*beta_1
    assert abs(elem['speed'] - truth['speed']) < 0.01



def testAblationIsFollowedByAChangingCoefficient():
    """ With a ballistic coefficient which decreases over the track, the fit with ablation finds the decrease
        and recovers the speed at the entry interface within 10 m/s.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 100.0, beta_end=0.3)
    fit, entry, _ = fitReentry(reentry, 1, ablation=True)

    assert entry is not None

    truth = geocentricElements(reentry.pos_entry, reentry.vel_entry)
    elem = geocentricElements(entry[1], entry[2])
    beta_beg, beta_end = fit.unpack(fit.params)[2]

    assert beta_end < 0.6*beta_beg
    assert abs(elem['speed'] - truth['speed']) < 0.01
