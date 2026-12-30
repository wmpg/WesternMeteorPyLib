""" Tests of the flight of a fragment released from the main body in wmpl.Utils.FragmentFlight, on a synthetic
    fireball bent by gravity and with drag against the rotating air, and a fragment integrated independently.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_FragmentFlight.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import functools

import numpy as np
import pytest

from wmpl.Utils.FragmentFlight import FragmentFlight, alongMotionDistance
from wmpl.Utils.Physics import EARTH_ROTATION_RATE, ballisticCoeffMass
from wmpl.Utils.Tests.FragmentSynthetic import K_SEP, PICK_DRIFT, T_END, T_SEP, SeparatedFragment, \
    fragmentPoints, separatedFragment, solutionTime, solvedMeteor


@functools.lru_cache(maxsize=None)
def _fittedFragment():
    """ Fit the flight of the fragment seen by one station (computed once).

    Return:
        [FragmentFit object] The fit.
    """

    return solvedMeteor()[1].fit(*fragmentPoints(separatedFragment()))



def testAlongMotionDistance():
    """ Check the distance ahead along the motion on a line of sight with a known closest point. """

    pos = np.zeros((1, 3))
    vel = np.array([[2000.0, 0.0, 0.0]])

    # The line of sight passes 30 m above the point 500 m ahead
    target = np.array([500.0, 0.0, 30.0])
    stat = np.array([100.0, -90000.0, 30.0])
    los = (target - stat)/np.linalg.norm(target - stat)

    ahead, off = alongMotionDistance(pos, vel, stat, los)

    assert ahead[0] == pytest.approx(500.0, abs=1e-3)
    assert off[0] == pytest.approx(30.0, abs=1e-3)



def testFlightMatchesAnIndependentIntegration():
    """ Check the flight of a fragment against an integration with another method and the density at every
        point, from the main body as solved.
    """

    meteor, flight = solvedMeteor()
    fragment = separatedFragment()

    times = np.array([2.5, 3.3, T_END])
    pos, _, k_obs = flight.fly(solutionTime(T_SEP), K_SEP, solutionTime(times))
    truth = fragment.eciAtTime(times - T_SEP)

    # The solved trajectory is off the true one by the noise, which the fragment inherits
    main_error = flight.mainState(solutionTime(T_SEP))[0][0] - meteor.eciAtTime(T_SEP)[0]
    error = np.linalg.norm(pos[:, 0] - truth - main_error, axis=1)
    lag = np.linalg.norm(meteor.eciAtTime(T_END) - truth[-1])

    assert lag > 500.0
    assert np.all(error < 0.02*lag)

    # The ballistic coefficient grows as the fragment ablates
    assert k_obs[-1, 0] == pytest.approx(fragment.solution.y[6, -1], rel=0.02)



def testBeforeTheSeparationTheFragmentMovesWithTheMainBody():
    """ Check that a fragment is at the main body until it separates, and behind it later. """

    _, flight = solvedMeteor()

    times = np.array([1.0, 1.9, 4.0])
    pos, vel, _ = flight.fly([T_SEP, 3.0], [K_SEP, K_SEP], times)
    main_pos, main_vel = flight.mainState(times)

    assert np.allclose(pos[:2], main_pos[:2, None], atol=1e-6)

    # The fragment which separated earlier is further behind
    motion = main_vel[2]/np.linalg.norm(main_vel[2])
    behind = np.dot(main_pos[2] - pos[2], motion)
    assert behind[0] > behind[1] > 0.0



def testThePointsAreProjectedOnThePathOverTheGround():
    """ Check that the point of the ground the main body passed over is on its path when it is seen later,
        with the lag it has travelled since.
    """

    _, flight = solvedMeteor()
    times = np.array([2.0, 3.0])

    # Take the places of the main body 0.5 s earlier, which moved with the ground since then
    angle = EARTH_ROTATION_RATE*0.5
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], \
        [0.0, 0.0, 1.0]])
    places = flight.mainState(times - 0.5)[0].dot(rotation.T)

    # See them from a station
    stat = places*(6371e3/np.linalg.norm(places, axis=1)[:, None]) + np.array([0.0, 60e3, 0.0])
    los = places - stat
    los /= np.linalg.norm(los, axis=1)[:, None]

    points = flight.projectPoints(times, stat, los)
    path = np.interp(times, flight.t_grid, flight.path_grid)

    assert np.all(np.abs(points['off']) < 1.0)
    path_before = np.interp(times - 0.5, flight.t_grid, flight.path_grid)
    assert np.allclose(points['lag'], path - path_before, atol=5.0)



def testTheFragmentIsRecoveredFromOneStation():
    """ Check that the true height of separation, ballistic coefficient and speed are within the 95 %
        intervals of a fragment seen by one station.
    """

    meteor, flight = solvedMeteor()
    fragment = separatedFragment()
    summary = _fittedFragment().summary()

    ht_sep = flight.heightAt(meteor.eciAtTime(T_SEP))[0]
    assert summary['ht_sep'][0] <= ht_sep <= summary['ht_sep'][-1]
    assert summary['k_sep'][0] <= K_SEP <= summary['k_sep'][-1]
    assert summary['k_last'][0] <= fragment.solution.y[6, -1] <= summary['k_last'][-1]



@pytest.mark.parametrize('drift', [0.0, PICK_DRIFT])
def testTheNoiseOfThePicksIsMeasuredOnTheMainBody(drift):
    """ Check the noise of the picks of every station against the simulated one, without and with a slow drift
        along the path.
    """

    _, flight = solvedMeteor(drift)

    # Take the errors at the points of the main body, which move at its speed
    for obs in flight.traj.observations:

        times = obs.time_data
        own_noise, _ = flight.noise[obs.station_id]
        _, _, drift_std = flight.pointErrors([obs.station_id]*len(times), times, obs.stat_eci_los, \
            obs.meas_eci_los)
        speed = np.linalg.norm(flight.mainState(times)[1], axis=1)

        assert 15.0 < np.degrees(own_noise)*3600 < 60.0
        assert 0.5*drift <= np.median(drift_std/speed) <= 2.0*drift

    assert (drift == 0) or (0.2 <= flight.drift_time <= 0.8)



def testAStationWhichDidNotSeeTheMainBodyGetsTheMedianNoise():
    """ Check that the noise of a station which is not in the solution is the median one of the others. """

    flight = copy.copy(solvedMeteor()[1])
    flight.noise = {'A': (1e-4, 2e-4), 'B': (3e-4, 4e-4), 'C': (6e-4, 5e-4)}
    _, times, stat, los = fragmentPoints(separatedFragment())

    errors = [flight.pointErrors([station_id]*len(times), times, stat, los) for station_id in ('B', 'New')]
    assert np.allclose(errors[0][0], errors[1][0])
    assert np.allclose(errors[0][2], errors[1][2])



@pytest.mark.parametrize('seed', [3, 5])
def testTheDriftOfThePicksIsInTheIntervals(seed):
    """ Check that the true height of separation and ballistic coefficient are within the 95 % intervals of
        two fragments whose picks drift slowly along the path. They would not be if the drift was taken as
        noise which is different in every point.
    """

    meteor, flight = solvedMeteor(PICK_DRIFT)
    points = fragmentPoints(separatedFragment(), drift=PICK_DRIFT, seed=seed)
    summary = flight.fit(*points).summary()

    ht_sep = flight.heightAt(meteor.eciAtTime(T_SEP))[0]
    assert summary['ht_sep'][0] <= ht_sep <= summary['ht_sep'][-1]
    assert summary['k_sep'][0] <= K_SEP <= summary['k_sep'][-1]

    # Take all of the noise as independent
    flight = copy.copy(flight)
    flight.noise = {station_id: (np.hypot(*noise), 0.0) for station_id, noise in flight.noise.items()}
    independent = flight.fit(*points).summary()['k_sep']

    assert not (independent[0] <= K_SEP <= independent[-1])
    assert independent[-1]/independent[0] < summary['k_sep'][-1]/summary['k_sep'][0]



def testTheSidewaysErrorsAreTheShiftsSeen():
    """ Check that the errors due to a velocity across the motion are the distances by which lines of sight
        to a fragment which has it pass ahead of the path, growing from the separation.
    """

    _, flight = solvedMeteor()
    times, t_sep = np.array([1.5, 2.5, 4.0]), 2.0
    pos, vel = flight.mainState(times)
    motion = vel/np.linalg.norm(vel, axis=1)[:, None]

    # Move the fragment across the motion at 60 m/s from its separation
    across = np.cross(motion, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across, axis=1)[:, None]
    moved = pos + 60.0*np.maximum(times - t_sep, 0.0)[:, None]*across

    # See it from a station on the ground, not perpendicular to the motion
    stat = pos[1]*(6371e3/np.linalg.norm(pos[1])) + np.array([60e3, 60e3, 0.0])
    los = moved - stat
    los /= np.linalg.norm(los, axis=1)[:, None]
    ahead, _ = alongMotionDistance(pos, vel, stat, los)

    errors = flight.sidewaysErrors(np.array([t_sep]), times, los)[0]
    shifts = np.sum(errors*across, axis=1)

    assert abs(ahead[2]) > 20.0
    assert np.allclose(np.abs(shifts), np.abs(ahead), rtol=0.01, atol=1e-3)
    assert np.all(shifts*ahead <= 0) or np.all(shifts*ahead >= 0)



@pytest.mark.parametrize('v_side', [(100.0, 0.0), (-100.0, 0.0), (60.0, 60.0), (-60.0, 60.0)])
def testAFragmentPushedSidewaysIsRecovered(v_side):
    """ Check that the true height of separation and ballistic coefficient are within the 95 % intervals of a
        fragment which left the main body at 85 to 100 m/s across the motion, as it is flown without that
        velocity.
    """

    meteor, flight = solvedMeteor()
    fragment = SeparatedFragment(meteor, T_SEP, K_SEP, v_side=v_side)
    summary = flight.fit(*fragmentPoints(fragment)).summary()

    # Check that the fragment moves away from where it would be without that velocity
    apart = fragment.eciAtTime(T_END - T_SEP) - separatedFragment().eciAtTime(T_END - T_SEP)
    assert np.linalg.norm(apart) > 150.0

    ht_sep = flight.heightAt(meteor.eciAtTime(T_SEP))[0]
    assert summary['ht_sep'][0] <= ht_sep <= summary['ht_sep'][-1]
    assert summary['k_sep'][0] <= K_SEP <= summary['k_sep'][-1]



@pytest.mark.parametrize('t_sep, k_sep', [(1.3, 0.0077), (2.0, 0.0016)])
def testTheTrueFlightIsAmongThoseWhichFit(t_sep, k_sep):
    """ Check that the true height of separation fits, with its own ballistic coefficient, for tracks with
        little noise, on which the height and the coefficient are the most correlated.
    """

    meteor, flight = solvedMeteor()
    fit = flight.fit(*fragmentPoints(SeparatedFragment(meteor, t_sep, k_sep), noise=10.0))

    ht_sep = flight.heightAt(meteor.eciAtTime(t_sep))[0]
    known = fit.summary(ht_min=ht_sep - 100.0, ht_max=ht_sep + 100.0)

    assert fit.deltaChi2(ht_sep) < 9.0
    assert known['k_sep'][2] == pytest.approx(k_sep, rel=0.03)



def testAKnownHeightOfSeparationGivesTheMass():
    """ Check that the mass is recovered if the height of separation is known, better than without it. """

    meteor, flight = solvedMeteor()
    fit = _fittedFragment()

    ht_sep = flight.heightAt(meteor.eciAtTime(T_SEP))[0]
    free = fit.summary()
    known = fit.summary(ht_min=ht_sep - 100.0, ht_max=ht_sep + 100.0)
    mass = ballisticCoeffMass(K_SEP, 3500.0, 0.78)

    assert known['mass_sep'][2] == pytest.approx(mass, rel=0.1)
    assert known['mass_sep'][0] <= mass <= known['mass_sep'][-1]
    assert known['mass_sep'][-1]/known['mass_sep'][0] < free['mass_sep'][-1]/free['mass_sep'][0]

    # A separation at the true height fits, and one outside the allowed heights is not defined
    assert fit.deltaChi2(ht_sep) < 4.0
    assert np.isnan(fit.deltaChi2(fit.ht_range[1] + 1000.0))



def testTheGivenErrorsReplaceTheEstimatedOnes():
    """ Check that errors given by the user are used, and widen the intervals if they are larger. """

    _, flight = solvedMeteor()
    flight = copy.copy(flight)
    flight.errors = (200.0, 300.0)

    fit = flight.fit(*fragmentPoints(separatedFragment()))
    estimated = _fittedFragment().summary()['k_sep']
    given = fit.summary()['k_sep']

    assert np.all(fit.point_std == 200.0)
    assert np.all(np.linalg.norm(fit.shared_errors, axis=0) == 300.0)
    assert np.all(fit.drift_std == 0)
    assert not np.any(flight.sidewaysErrors(np.array([T_SEP]), np.array([T_END]), np.eye(3)[:1]))
    assert given[-1]/given[0] > estimated[-1]/estimated[0]
    assert given[0] <= K_SEP <= given[-1]



def testAFragmentSeenFromTheBeginningIsNotFitted():
    """ Check that no flight is fitted if the fragment is seen before the first point of the main body. """

    _, flight = solvedMeteor()
    station_ids, times, stat, los = fragmentPoints(separatedFragment())

    assert flight.fit(station_ids, times - times[0] + flight.t_beg - 0.1, stat, los) is None



def testASolutionWithFixedStationsIsRefused():
    """ Check that a solution in a frame which rotates with the Earth is refused. """

    _, flight = solvedMeteor()
    traj = copy.copy(flight.traj)
    traj.orbit_los_success = False

    with pytest.raises(ValueError):
        FragmentFlight(traj)
