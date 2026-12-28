""" Tests of the search for close encounters with the Moon of objects bound to the Earth, on synthetic paths
    which pass by the Moon or leave it before they enter the atmosphere.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricEncounters.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np

from wmpl.Rebound.GeocentricRebound import GeocentricPropagator, thirdBodyPositions, thirdBodyPositionsFast
from wmpl.Trajectory.GeocentricTrajectory import CAPTURE_FLAG, HILL_RADIUS_EARTH, LUNAR_HILL_RADIUS, \
    MOON_RADIUS, SURVIVAL_MIN_HT, GeocentricTrajectory, backwardCapture, backwardEncounter, chooseEncounter, \
    crossesMoon, earlierUnbound, encounterStatistics, insideMoon, moonEncounter, stateQuantities
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, entryOnOrbit, moonState, \
    observeReentry, propagatorFit
from wmpl.Utils.Tests.OptionalModules import requires_rebound
from wmpl.Utils.TrajConversions import geodeticHeight, jd2DynamicalTimeJDArray


# Julian date at which the synthetic objects are by the Moon
JD_MOON = 2460600.25

# Gravitational parameter of the Moon (km^3/s^2)
GM_MOON = 4902.8



def flybyScenario(offset):
    """ An object which passes the Moon at the given distance from its centre, moving perpendicular to the
        line from it, and falls to the Earth. The velocity is aimed so that the path, bent by the Moon,
        enters the atmosphere.

    Arguments:
        offset: [float] Distance from the centre of the Moon at the time 0 (km).

    Return:
        (prop, pos, vel): The propagator, and the position and velocity at the time 0 (km, km/s).
    """

    moon_pos, moon_vel = moonState(JD_MOON)
    radial = moon_pos/np.linalg.norm(moon_pos)
    prop = GeocentricPropagator(third_bodies=True, jd_ref=JD_MOON)

    # A velocity straight to the Earth, and the offset from the Moon perpendicular to the relative velocity
    pos = moon_pos.copy()
    for _ in range(5):
        vel = -1.0*pos/np.linalg.norm(pos)
        rel = vel - moon_vel
        side = np.cross(rel, np.cross(radial, rel))
        side /= np.linalg.norm(side)
        pos = moon_pos + offset*side

    # Aim against the pull of the Moon, so the path goes as deep into the atmosphere as it can
    times = np.arange(0.0, 4*86400.0, 300.0)
    best = None
    for correction in np.linspace(0.0, 0.4, 9):
        aimed = vel + correction*side
        positions, _ = prop.statesAtTimes(pos, aimed, 0.0, times, step=300.0)
        min_ht = np.min(geodeticHeight(positions))
        if (best is None) or (min_ht < best[0]):
            best = (min_ht, aimed)

    return prop, pos, best[1]



def testTableOfTheMoonStaysAccurateOverAYear():
    """ The table of the Moon over a year long search keeps the Moon within 50 m of the ephemeris, in the
        fixed axes of the propagation, the frame of date at its time 0. The frame of the date of each position
        would move the Moon by tens of km over the year, by the precession.
    """

    prop = GeocentricPropagator(third_bodies=True, jd_ref=JD_MOON)
    prop.prepareThirdBodies(-365*86400.0, 0.0)

    # Compare with the ephemeris at random times between the entries of the table
    t_check = -np.random.default_rng(1).uniform(0.0, 364*86400.0, 50)
    moon, _ = thirdBodyPositions(JD_MOON + t_check/86400.0, frame_jd=JD_MOON)
    errors = [np.linalg.norm(prop.moonAt(t) - pos) for t, pos in zip(t_check, moon)]

    assert max(errors) < 0.05

    # A year back, the frame of date of the position and the one of the time 0 differ by the precession
    moon_fixed, _ = thirdBodyPositions([JD_MOON - 365.0], frame_jd=JD_MOON)
    moon_of_date, _ = thirdBodyPositions([JD_MOON - 365.0])
    assert 30.0 < np.linalg.norm(moon_fixed[0] - moon_of_date[0]) < 300.0
    assert np.linalg.norm(prop.moonAt(-365*86400.0) - moon_fixed[0]) < 0.05



def testLunarHitIsCheckedOnTheEphemeris():
    """ A position just inside the surface of the Moon is inside it, one just outside is not, by the ephemeris
        near the surface.
    """

    prop = GeocentricPropagator(third_bodies=True, jd_ref=JD_MOON)
    prop.prepareThirdBodies(-86400.0, 0.0)

    t = -43200.0
    moon, _ = thirdBodyPositions([JD_MOON + t/86400.0], frame_jd=JD_MOON)
    up = moon[0]/np.linalg.norm(moon[0])

    assert insideMoon(prop, JD_MOON, t, moon[0] + 0.999*MOON_RADIUS*up)
    assert not insideMoon(prop, JD_MOON, t, moon[0] + 1.001*MOON_RADIUS*up)
    assert not insideMoon(prop, JD_MOON, t, moon[0] + 2.0*MOON_RADIUS*up)



def testLunarCrossingBetweenStoredStatesIsFound():
    """ A path which crosses the Moon between two stored states outside it, 2 lunar radii from its centre on
        either side, reaches its surface, while a path which passes 1.5 lunar radii from it does not.
    """

    prop = GeocentricPropagator(third_bodies=True, jd_ref=JD_MOON)
    prop.prepareThirdBodies(-86400.0, 0.0)

    # A step of 10 minutes back in time, straight through the centre of the Moon
    t_prev, t = -43200.0, -43800.0
    moon_prev, moon_now = prop.moonAt(t_prev), prop.moonAt(t)
    across = np.cross(moon_now, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across)

    def _step(miss):
        side = miss*MOON_RADIUS*np.cross(across, moon_now/np.linalg.norm(moon_now))
        pos_prev = moon_prev + 2*MOON_RADIUS*across + side
        pos = moon_now - 2*MOON_RADIUS*across + side
        vel = (pos_prev - pos)/(t_prev - t)
        return (t_prev, pos_prev, vel), pos, vel

    previous, pos, vel = _step(0.0)
    assert not insideMoon(prop, JD_MOON, t, pos)
    assert not insideMoon(prop, JD_MOON, t_prev, previous[1])
    assert crossesMoon(prop, JD_MOON, previous, t, pos, vel)

    previous, pos, vel = _step(1.5)
    assert not crossesMoon(prop, JD_MOON, previous, t, pos, vel)



@requires_rebound
def testFlybyOfTheMoonIsAFlaggedCloseEncounter():
    """ An object which passed 20 000 km from the centre of the Moon is flagged as a close encounter, not as
        an intersection, with the closest approach of its forward path and the time of it.
    """

    prop, pos, vel = flybyScenario(20000.0)
    t_entry, pos_entry, vel_entry = prop.heightCrossing(pos, vel, 0.0, 122.0, 10*86400.0, step=60.0)

    # The closest approach of the forward path, sampled finely
    times = np.linspace(-0.5*86400, 0.5*86400, 2001)
    positions, _ = prop.statesAtTimes(pos, vel, 0.0, times, step=60.0)
    moon, _ = thirdBodyPositions(JD_MOON + times/86400.0)
    dist = np.linalg.norm(positions - moon, axis=1)
    k = int(np.argmin(dist))

    encounter = moonEncounter(propagatorFit(JD_MOON), t_entry, pos_entry, vel_entry, encounter_days=30.0)

    assert encounter['close'] and (not encounter['intersects'])
    assert abs(encounter['min_distance'] - dist[k]) < 0.05*dist[k]
    assert abs(encounter['min_lunar_hill'] - encounter['min_distance']/LUNAR_HILL_RADIUS) < 1e-9
    assert abs(encounter['days_before_entry'] - (t_entry - times[k])/86400.0) < 0.01
    assert 1.0 < encounter['rel_speed'] < 2.0

    # The position of the object at the approach is at that distance from the Moon
    moon_approach, _ = thirdBodyPositions([encounter['jd']])
    approach = np.linalg.norm(np.array(encounter['position']) - moon_approach[0])
    assert abs(approach - encounter['min_distance']) < 1.0



@requires_rebound
def testLunarEjectaIntersectTheMoon():
    """ An object launched from just above the surface of the Moon toward the Earth is found to intersect the
        Moon, with the backward path stopped at its surface at the time of the launch.
    """

    moon_pos, moon_vel = moonState(JD_MOON)
    radial = moon_pos/np.linalg.norm(moon_pos)

    # The speed far from the Moon cancels its motion around the Earth, so the object falls to the Earth
    vel_inf = -moon_vel - 1.5*radial
    launch_dir = vel_inf/np.linalg.norm(vel_inf)
    launch_speed = np.sqrt(np.dot(vel_inf, vel_inf) + 2*GM_MOON/(MOON_RADIUS + 60.0))
    pos = moon_pos + (MOON_RADIUS + 60.0)*launch_dir
    vel = moon_vel + launch_speed*launch_dir

    prop = GeocentricPropagator(third_bodies=True, jd_ref=JD_MOON)
    t_entry, pos_entry, vel_entry = prop.heightCrossing(pos, vel, 0.0, 122.0, 10*86400.0, step=60.0)

    encounter = moonEncounter(propagatorFit(JD_MOON), t_entry, pos_entry, vel_entry, encounter_days=30.0)

    assert encounter['intersects'] and encounter['close']
    assert encounter['end_reason'] == 'moon'
    assert abs(encounter['days_before_entry'] - t_entry/86400.0) < 0.01



@requires_rebound
def testDecayingObjectHasNoCloseEncounter():
    """ A satellite decaying from a low orbit is not flagged, in the nominal solution and in the Monte Carlo
        runs, and its search stops after one revolution or at the atmosphere.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    traj, _, _ = observeReentry(reentry, 3, 2)
    traj.run()

    # The orbit at the entry interface has its perigee inside the Earth, as after a deorbit burn, so the
    #   survival test is switched off to search for the close encounters
    geo_traj = GeocentricTrajectory(traj, mc_runs=4, mc_runs_density=4, atmosphere=reentry.atmosphere, \
        drag_models=['constant'], find_survival=False, verbose=False).run()

    encounter = geo_traj.encounter
    assert (not encounter['close']) and (not encounter['intersects'])
    assert encounter['end_reason'] in ['one_revolution', 'atmosphere']
    assert encounter['min_lunar_hill'] > 3

    assert geo_traj.encounter_mc['n_runs'] == 4
    assert geo_traj.encounter_mc['close_fraction'] == 0.0

    text = geo_traj.reportText()
    assert "CLOSE ENCOUNTER: none, closest approach to the Moon" in text
    assert "INTERSECTS THE MOON" not in text

    # It meets the capture criterion at the entry, but stayed bound for the whole backward span, so it is not
    #   flagged as a possible temporarily captured object
    backward = geo_traj.capture['backward']
    assert geo_traj.capture['met'] and (not backward['earlier_unbound']) and (backward['mc_fraction'] == 0.0)
    assert backward['flag'].startswith("bound for the whole backward span")
    assert geo_traj.flags['temporary_capture']['state'] == 'does not apply'
    assert "[X] possible temporarily captured object" not in text



@requires_rebound
def testSearchGoesThroughPassagesAboveTheSurvivalHeight():
    """ The search for close encounters goes on through an earlier perigee passage through the upper air
        which stays above the survival height, as for an orbit with the perigee at 100 km, and stops at one
        which goes lower, as for the perigee at 60 km.
    """

    pos, vel = entryOnOrbit(200000.0, 100.0, JD_MOON)
    encounter = moonEncounter(propagatorFit(JD_MOON), 0.0, pos, vel, encounter_days=10.0)
    assert encounter['passages'] and (encounter['span_days'] > 5.0)
    assert all([SURVIVAL_MIN_HT <= ht < 122.0 for _, ht in encounter['passages']])

    pos, vel = entryOnOrbit(200000.0, 60.0, JD_MOON)
    encounter = moonEncounter(propagatorFit(JD_MOON), 0.0, pos, vel, encounter_days=10.0)
    assert (encounter['end_reason'] == 'atmosphere') and (not encounter['passages'])
    assert encounter['span_days'] < 5.0



def testEncounterStatisticsOfTheRuns():
    """ The fractions of the Monte Carlo runs with a close encounter and an intersection, the spread of the
        closest distance and the coherent time are computed from the runs.
    """

    runs = []
    for i, dist in enumerate([1000.0, 20000.0, 100000.0, 300000.0]):
        runs.append({'min_distance': dist, 'close': dist < 3*LUNAR_HILL_RADIUS, \
            'intersects': dist < MOON_RADIUS, 'coherent_days': float(i)})

    stats = encounterStatistics(runs)

    # The closest approach of the whole path of a run, not of its last encounter, which is given apart
    stats_path = encounterStatistics([dict(runs[2], closest_lunar_hill=0.1)])
    assert stats_path['min_distance'][1] == 0.1*LUNAR_HILL_RADIUS
    assert stats_path['last_distance'][1] == runs[2]['min_distance']

    # And of the closer of the paths of the two bounds of the speed
    both = dict(runs[2], closest_lunar_hill=2.0, by_bound={'upper': {'closest_lunar_hill': 2.0}, \
        'lower': {'closest_lunar_hill': 0.01}})
    assert encounterStatistics([both])['min_distance'][1] == 0.01*LUNAR_HILL_RADIUS

    assert stats['n_runs'] == 4
    assert stats['close_fraction'] == 0.75
    assert stats['intersects_fraction'] == 0.25
    assert np.isclose(stats['min_distance'][1], np.median([1000.0, 20000.0, 100000.0, 300000.0]))
    assert np.isclose(stats['coherent_days'][0], 1.5)
    assert encounterStatistics([]) is None

    # The runs which were not searched, as they did not survive their previous perigee passage, count as
    #   without a close encounter
    stats = encounterStatistics(runs[:1], n_total=10)
    assert (stats['n_runs'] == 10) and (stats['n_searched'] == 1)
    assert stats['close_fraction'] == 0.1 and stats['intersects_fraction'] == 0.1



def testCaptureFlagNeedsAnEarlierUnboundPath():
    """ An object bound at the entry is flagged as a possible temporarily captured object only if its path
        back from the entry was unbound or beyond three Hill radii earlier, in the nominal solution and in
        most Monte Carlo runs; otherwise it is said to be bound for the whole span, or not flagged if they
        disagree.
    """

    met = {'met': True}

    def _path(earlier):
        return {'span_days': 100.0, 'end_reason': 'left_hill' if earlier else 'limit', \
            'earlier_unbound': earlier, 'earlier_unbound_days': 90.0 if earlier else None}

    captured = backwardCapture(met, _path(True), [_path(True)]*3 + [_path(False)])
    assert (captured['flag'] == CAPTURE_FLAG) and (captured['mc_fraction'] == 0.75)

    bound = backwardCapture(met, _path(False), [_path(False)]*4)
    assert bound['flag'] == "bound for the whole backward span (100.00 days)"

    # The runs disagree with the nominal path
    assert backwardCapture(met, _path(True), [_path(False)]*4)['flag'] is None

    # Without the criterion at the entry, or without a backward path
    assert backwardCapture({'met': False}, _path(True), [])['flag'] is None
    assert backwardCapture(met, None, []) is None

    # The runs whose own state does not meet the criterion at the entry do not count
    runs = [dict(_path(True), capture_met=False)]*4
    assert backwardCapture(met, _path(True), runs)['mc_fraction'] == 0.0
    assert backwardCapture(met, _path(True), runs)['flag'] is None

    # The runs which were not searched support neither outcome: one run of 100 searched, and none
    few = backwardCapture(met, _path(False), [_path(True)], n_runs=100)
    assert (few['mc_fraction'] == 0.01) and (few['mc_fraction_bound'] == 0.0) and (few['flag'] is None)
    assert few['n_searched'] == 1
    assert backwardCapture(met, _path(True), [], n_runs=100)['flag'] is None
    assert backwardCapture(met, _path(True), [])['flag'] == CAPTURE_FLAG



def testEarlierUnboundCountsOnlyThePathAboveTheAir():
    """ A backward path is unbound earlier if its geocentric energy turns positive above the entry interface,
        or if it left three Hill radii, but not if the energy turns positive only where the backward path is
        back in the air, where the drag propagated backward adds energy.
    """

    radius = 6378.137 + 200.0
    times = -np.arange(5.0)*86400.0
    positions = np.tile([radius, 0.0, 0.0], (5, 1))
    bound_speed = 0.9*np.sqrt(2*398600.4418/radius)
    velocities = np.tile([0.0, bound_speed, 0.0], (5, 1))

    _, days = earlierUnbound(times, positions, velocities, 'limit', 0.0)
    assert days is None

    # Unbound three days before the entry, above the air
    fast = velocities.copy()
    fast[3] *= 1.2
    _, days = earlierUnbound(times, positions, fast, 'limit', 0.0)
    assert days == 3.0

    # Unbound only at the last point, which is back in the air
    air = positions.copy()
    air[4] = [6378.137 + 100.0, 0.0, 0.0]
    fast_air = velocities.copy()
    fast_air[4] *= 1.2
    _, days = earlierUnbound(times, air, fast_air, 'atmosphere', 0.0)
    assert days is None

    # Left three Hill radii
    _, days = earlierUnbound(times, positions, velocities, 'left_hill', 0.0)
    assert days == 4.0

    # Unbound only by the Moon three days before the entry
    moon_dist = np.full(5, 1e6)
    moon_dist[3] = 5000.0
    _, days = earlierUnbound(times, positions, fast, 'limit', 0.0, moon_dist=moon_dist)
    assert days is None

    # Beyond three Hill radii two days before the entry, on an excursion which came back
    far = positions.copy()
    far[2] = [3.5*HILL_RADIUS_EARTH, 0.0, 0.0]
    _, days = earlierUnbound(times, far, velocities, 'limit', 0.0)
    assert days == 2.0



def testTheLastCloseEncounterOfEitherBoundIsChosen():
    """ Of the backward paths from the two bounds of the speed at the entry interface, the one whose last
        close encounter with the Moon is the most recent is chosen, and without one the path of the fitted
        state.
    """

    def _path(bound, hill, days):
        return {'bound': bound, 'min_lunar_hill': hill, 'days_before_entry': days, 'close': hill < 3.0, \
            'intersects': False, 'end_reason': 'limit'}

    chosen = chooseEncounter([_path('upper', 2.5, 40.0), _path('lower', 0.8, 12.0)])
    assert (chosen['bound'] == 'lower') and (chosen['bounds']['upper'][0] == 2.5)

    assert chooseEncounter([_path('upper', 2.5, 4.0), _path('lower', 0.8, 12.0)])['bound'] == 'upper'
    assert chooseEncounter([_path('upper', 5.0, 4.0), _path('lower', 6.0, 12.0)])['bound'] == 'upper'
    assert chooseEncounter([_path('upper', 5.0, 4.0), _path('lower', 1.0, 12.0)])['bound'] == 'lower'

    # A path to the surface of the Moon of the bound not chosen is kept
    hit = _path('lower', 0.01, 12.0)
    hit['intersects'] = True
    chosen = chooseEncounter([_path('upper', 2.5, 4.0), hit])
    assert (chosen['bound'] == 'upper') and chosen['intersects']



def testUnboundStateHasNoPathBack():
    """ The path back to the Moon is not searched from a state at the entry interface unbound under both
        bounds of the speed, as an unbound object only passes the Moon by chance.
    """

    pos = np.array([6378.137 + 122.0, 0.0, 0.0])
    unbound = stateQuantities(pos, np.array([-1.0, 11.5, 0.0]), JD_MOON)
    solution = {'entry': unbound, 'entry_upper': unbound, 'entry_lower': unbound}

    assert backwardEncounter(None, solution, 10.0) is None



def testTheMoonIsAtTheDynamicalTimeOfTheUtcDate():
    """ The Moon is taken from the ephemeris at the dynamical time of a UTC date, about 69 s later in 2024,
        which moves it by about 70 km. The fast table gives the same position.
    """

    jd_tt = jd2DynamicalTimeJDArray([JD_MOON])[0]
    assert abs((jd_tt - JD_MOON)*86400.0 - 69.184) < 0.01

    moon, _ = thirdBodyPositions([JD_MOON])
    moon_fast, _ = thirdBodyPositionsFast([JD_MOON])
    assert np.linalg.norm(moon[0] - moon_fast[0]) < 0.05

    # Evaluated at the UTC date, the Moon would be about 70 km away
    moon_utc, _ = thirdBodyPositions([JD_MOON - (jd_tt - JD_MOON)])
    assert 40.0 < np.linalg.norm(moon[0] - moon_utc[0]) < 100.0
