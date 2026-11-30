""" Tests of the lengths along the trail and of the velocities computed from them for every station.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_LengthsAndVelocities.py -v
"""

from __future__ import print_function, division, absolute_import

import tempfile

import numpy as np
import scipy.optimize

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from wmpl.Trajectory.Trajectory import jacchiaLagFunc
from wmpl.Utils.DragFit import DragFit, plotDragFit
from wmpl.Trajectory.Tests.SyntheticTrajectory import STRAIGHT_DURATION, STRAIGHT_N_POINTS, \
    STRAIGHT_V_INIT, observeStraightMeteor
from wmpl.Utils.Math import medianStddev


# Noise of the measurements (rad), 20 arcsec
NOISE = np.radians(20.0/3600)

# Distance between two points of the straight meteor (m)
SPACING = STRAIGHT_V_INIT*STRAIGHT_DURATION/(STRAIGHT_N_POINTS - 1)



def observeEdited(edit=None, **kwargs):
    """ Observe the straight meteor of SyntheticTrajectory and edit the observations of the stations.

    Keyword arguments:
        edit: [function] Called with the observations of every station, changes them in place. None by
            default.
        kwargs: [dict] Passed to the Trajectory object.

    Return:
        traj: [Trajectory object] Trajectory object with the edited observations, not yet solved.
    """

    traj, _, _ = observeStraightMeteor(noise=NOISE, seed=1, filter_picks=False, **kwargs)

    for obs in traj.observations:
        obs.meas1, obs.meas2 = np.array(obs.azim_data), np.array(obs.elev_data)
        if edit is not None:
            edit(obs)

    # Add the observations again to recompute the lines of sight
    obs_list = traj.observations
    traj.observations = []
    for obs in obs_list:
        traj.infillWithObs(obs)

    return traj



def swapFirstPicks(obs):
    """ Swap the directions of the first two picks of station A, keeping their times. """

    if obs.station_id == 'A':
        obs.meas1[[0, 1]] = obs.meas1[[1, 0]]
        obs.meas2[[0, 1]] = obs.meas2[[1, 0]]



def testLengthsAreSignedAlongTheMotion():
    """ Check that a point which projects before the first point of its station has a negative length.
        Before the fix, the length was the distance from the first point, so the second point of station A
        was about 1900 m after it instead of before it.
    """

    for drag_fit_timing in [True, False]:

        traj = observeEdited(edit=swapFirstPicks, drag_fit_timing=drag_fit_timing).run()

        obs = traj.observations[0]
        assert obs.length[1] < 0
        assert abs(obs.length[1] + SPACING) < 0.2*SPACING

        # The lengths differ from the distances from the state vector only by a constant
        assert np.allclose(obs.length, obs.state_vect_dist - obs.state_vect_dist[0], rtol=0, atol=1e-6)

        # The meteor moves backwards between the swapped points
        assert obs.velocities[1] < 0
        assert abs(obs.velocities[2] - 2*STRAIGHT_V_INIT) < 0.2*STRAIGHT_V_INIT



def ignoreMovedPicks(obs):
    """ Move the first 3 picks of station A by 0.3 deg in elevation and ignore them. """

    if obs.station_id == 'A':
        obs.meas2[:3] += np.radians(0.3)
        obs.ignore_list[:3] = 1



def testIgnoredPicksAreNotFittedForTheStation():
    """ Check that the line fitted to the first part of a station in the legacy solver and the Jacchia fit
        of the station leave out its ignored picks. Before the fix, the 3 ignored picks moved by 0.3 deg
        changed the velocity of station A by 1100 m/s.
    """

    clean = observeEdited(drag_fit_timing=False).run()
    moved = observeEdited(edit=ignoreMovedPicks, drag_fit_timing=False).run()

    # The velocity of the station without the ignored picks changes only by the noise
    assert abs(moved.observations[0].v_init - clean.observations[0].v_init) < 20.0

    # The Jacchia fit of the station is fitted to the used picks only, in both solvers
    for traj in [moved, observeEdited(edit=ignoreMovedPicks).run()]:

        obs = traj.observations[0]
        used = obs.ignore_list == 0
        jacchia_fit, _ = scipy.optimize.curve_fit(jacchiaLagFunc, obs.time_data[used], obs.lag[used], \
            p0=np.zeros(2))

        assert np.allclose(obs.jacchia_fit, np.abs(jacchia_fit), rtol=1e-9, atol=1e-12)



def ignoreSlowStation(obs):
    """ Run the clock of station C 30% slow and ignore the station. """

    if obs.station_id == 'C':
        obs.time_data = 1.3*obs.time_data
        obs.ignore_station = True



def testIgnoredStationDoesNotSetTheMedianVelocity():
    """ Check that without timing estimation, the legacy solver takes the initial velocity and its standard
        deviation as the median of the used stations only. Before the fix, the ignored station C with a slow
        clock was in the median too.
    """

    traj = observeEdited(edit=ignoreSlowStation, drag_fit_timing=False, estimate_timing_vel=False).run()

    used = [obs for obs in traj.observations if not obs.ignore_station]
    assert [obs.station_id for obs in used] == ['A', 'B']

    assert abs(traj.v_init - np.median([obs.v_init for obs in used])) < 1e-6
    assert abs(traj.v_init_stddev - medianStddev([obs.v_init_stddev for obs in used])) < 1e-9



def repeatTime(obs):
    """ Give the 11th point of every station the time of the 10th. """

    obs.time_data = np.copy(obs.time_data)
    obs.time_data[10] = obs.time_data[9]



def testNoTimeBetweenPointsGivesNaNVelocity(tmp_path):
    """ Check that two points at the same time get a NaN point-to-point velocity, and that the plots are
        still made. Before the fix, the velocity was the length between the points divided by the machine
        precision, about 1e19 m/s.
    """

    for drag_fit_timing in [True, False]:

        traj = observeEdited(edit=repeatTime, drag_fit_timing=drag_fit_timing).run()

        for obs in traj.observations:
            assert np.isnan(obs.velocities[10])
            assert np.all(np.isfinite(np.delete(obs.velocities, 10)))

    traj.savePlots(str(tmp_path), 'repeated_time', show_plots=False)

    # The plot of the drag fit is also made
    fig = plotDragFit(DragFit(traj), show=False)
    assert np.all(np.isfinite(fig.axes[1].get_xlim()))
    plt.close(fig)



def testAverageVelocitiesAreTheLineFitsOfThePreviousPoints():
    """ Check that the average velocity up to each point is the slope of the least squares line through the
        first 4 points, or through all points up to it after the first 4.
    """

    traj, _, _ = observeStraightMeteor(noise=NOISE, seed=1)
    traj = traj.run()

    # Compare with the slopes of the lines fitted by numpy
    for obs in traj.observations:
        for i in range(len(obs.time_data)):
            n = max(i + 1, 4)
            slope = np.polyfit(obs.time_data[:n], obs.length[:n], 1)[0]
            assert abs(obs.velocities_prev_point[i] - slope) < 1e-6*abs(slope)



if __name__ == "__main__":

    testLengthsAreSignedAlongTheMotion()
    testIgnoredPicksAreNotFittedForTheStation()
    testIgnoredStationDoesNotSetTheMedianVelocity()
    testNoTimeBetweenPointsGivesNaNVelocity(tempfile.mkdtemp())
    testAverageVelocitiesAreTheLineFitsOfThePreviousPoints()

    print("All tests passed.")
