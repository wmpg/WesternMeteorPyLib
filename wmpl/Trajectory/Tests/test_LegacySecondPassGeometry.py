""" Tests that the legacy solver computes the Julian dates and the geometry of the observations at the times
    moved by the second pass of the timing fit.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_LegacySecondPassGeometry.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np

from wmpl.Trajectory.Trajectory import ObservedPoints, Trajectory, trajNoiseGenerator
from wmpl.Trajectory.Tests.SyntheticTrajectory import observeStraightMeteor, straightMeteorPoints, \
    STRAIGHT_JDT_REF
from wmpl.Utils.TrajConversions import cartesian2Geo


# The station whose clock is behind and by how much (s), of which the first pass of the timing fit leaves
#   about 1% to the second pass
CLOCK_STATION = 'B'
CLOCK_OFFSET = -2.0



def solveStraightMeteor(clock_offset, drag_fit_timing=False):
    """ Solve the straight synthetic meteor, practically without noise, with the clock of one station behind.

    Arguments:
        clock_offset: [float] Seconds by which the clock of CLOCK_STATION is ahead.

    Keyword arguments:
        drag_fit_timing: [bool] Use the drag-coupled solver. False by default, the legacy solver.

    Return:
        traj: [Trajectory object] Solved trajectory.
    """

    traj, _, _ = observeStraightMeteor(noise=1e-6, clock_offsets={CLOCK_STATION: clock_offset}, \
        drag_fit_timing=drag_fit_timing, max_toffset=5.0, calc_orbit=False)
    traj.run()

    return traj



def countGeometryUpdates(monkeypatch):
    """ Count the calls of ObservedPoints.updateJulianDates which recompute the geometry and those which do
        not.

    Arguments:
        monkeypatch: [MonkeyPatch] Pytest fixture.

    Return:
        counts: [dict] Number of calls with and without the geometry, updated as the calls are made.
    """

    counts = {'geometry': 0, 'dates': 0}
    update = ObservedPoints.updateJulianDates

    def countingUpdate(self, jdt_ref, geometry=True):
        counts['geometry' if geometry else 'dates'] += 1
        update(self, jdt_ref, geometry=geometry)

    monkeypatch.setattr(ObservedPoints, 'updateJulianDates', countingUpdate)

    return counts



def testJulianDatesFollowTheCorrectedTimes():
    """ After the solution, the Julian date of each point is its time from the reference Julian date. """

    traj = solveStraightMeteor(CLOCK_OFFSET)

    for obs in traj.observations:
        assert np.max(np.abs(obs.JD_data - (traj.jdt_ref + obs.time_data/86400.0)))*86400 < 1e-6



def testPointsOfTheShiftedStationAreAtTheirTruePositions():
    """ The points of the station whose times the second pass moved are on the true trajectory, which they
        are about 11 m above if its lines of sight are not computed at the moved times.
    """

    traj = solveStraightMeteor(CLOCK_OFFSET)
    times, points, _, _ = straightMeteorPoints()

    # Geographical coordinates of the true points
    truth = np.array([cartesian2Geo(STRAIGHT_JDT_REF + t/86400.0, *point) for t, point in zip(times, points)])
    lat_true, lon_true, ht_true = truth.T

    obs = [obs for obs in traj.observations if obs.station_id == CLOCK_STATION][0]
    ht_diff = obs.model_ht - ht_true
    horiz_diff = 6371e3*np.hypot(obs.model_lat - lat_true, (obs.model_lon - lon_true)*np.cos(lat_true))

    assert np.max(np.abs(ht_diff)) < 2.0
    assert np.max(horiz_diff) < 3.0

    # The beginning height is the true one
    assert abs(traj.rbeg_ele - 85000.0) < 2.0



def testMonteCarloInputsWithoutNoiseAreTheMeasurements():
    """ A Monte Carlo sample without noise has the measured azimuths and elevations, as the lines of sight it
        is sampled from are at the Julian dates of the points.
    """

    traj = solveStraightMeteor(CLOCK_OFFSET)

    _, traj_mc, _ = next(trajNoiseGenerator(traj, 0.0))

    for obs, obs_mc in zip(traj.observations, traj_mc.observations):
        ang_diff = np.hypot((obs_mc.azim_data - obs.azim_data)*np.cos(obs.elev_data), \
            obs_mc.elev_data - obs.elev_data)
        assert np.max(ang_diff) < 1e-10



def testMonteCarloRunUsesTheGeometryAtItsTimes():
    """ In a Monte Carlo run the observations without noise, which the final quantities are computed on, take
        the times of the run and the geometry at those times.
    """

    traj = solveStraightMeteor(CLOCK_OFFSET)

    # Move the times of the shifted station of the sample by 50 ms, which its timing fit has to correct
    _, traj_mc, orig_obs = next(trajNoiseGenerator(traj, 1.0))
    obs_mc = [obs for obs in traj_mc.observations if obs.station_id == CLOCK_STATION][0]
    obs_mc.time_data = obs_mc.time_data + 0.05
    traj_mc.observations = [ObservedPoints(traj_mc.jdt_ref, obs.azim_data, obs.elev_data, obs.time_data, \
        obs.lat, obs.lon, obs.ele, 2, station_id=obs.station_id) for obs in traj_mc.observations]

    traj_mc.run(_mc_run=True, _orig_obs=orig_obs)

    for obs in traj_mc.observations:
        assert np.max(np.abs(obs.JD_data - (traj_mc.jdt_ref + obs.time_data/86400.0)))*86400 < 1e-6

        # The positions of the station are at the Julian dates of the points, to the 1 ms below which only the
        #   dates are updated (the Earth turns by under 0.5 m in it), while the 50 ms move is about 17 m
        obs_check = ObservedPoints(traj_mc.jdt_ref, obs.azim_data, obs.elev_data, obs.time_data, obs.lat, \
            obs.lon, obs.ele, 2, station_id=obs.station_id)
        assert np.max(np.linalg.norm(obs.stat_eci_los - obs_check.stat_eci_los, axis=1)) < 0.5



def testWithoutClockErrorOnlyTheDatesAreUpdated(monkeypatch):
    """ When the second pass moves the times by less than 1 ms, only the Julian dates are updated. """

    counts = countGeometryUpdates(monkeypatch)
    solveStraightMeteor(0.0)

    assert counts['geometry'] == 0
    assert counts['dates'] > 0



def testDragSolverIsNotChanged(monkeypatch):
    """ The drag-coupled solver, which iterates the timing fit and updates the geometry itself, does not go
        through the update of the legacy solver.
    """

    calls = []
    refresh = Trajectory._refreshObservationTimes

    def countingRefresh(self):
        calls.append(1)
        return refresh(self)

    monkeypatch.setattr(Trajectory, '_refreshObservationTimes', countingRefresh)

    traj = solveStraightMeteor(CLOCK_OFFSET, drag_fit_timing=True)

    assert traj.drag_fit_timing
    assert not calls
