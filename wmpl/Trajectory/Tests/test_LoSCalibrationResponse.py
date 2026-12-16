""" Tests of the response of the least squares and Huber line-of-sight fit of wmpl.Trajectory.Trajectory to
    a calibration error of a station across its track (calibrationResponse): agreement with solving again
    with the error, the share the residuals see with two and three stations, Monte Carlo preservation, and
    report output.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_LoSCalibrationResponse.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')

from wmpl.Trajectory.Trajectory import angleResidualsMeasurements2Line, calibrationMove
from wmpl.Trajectory.Tests.SyntheticTrajectory import observeStraightMeteor
from wmpl.Utils.Math import vectNorm
from wmpl.Utils.TrajConversions import eci2RaDec, raDec2AltAz


ARCMIN = np.radians(1.0/60.0)


def _solve(n_stations, noise_arcsec, los_fit, station=None, shape=None):
    """ Solve the straight meteor of SyntheticTrajectory from its first stations, with a calibration error of
        1 arcmin of one station across its track.

    Arguments:
        n_stations: [int] Number of stations used, from the first.
        noise_arcsec: [float] Standard deviation of the noise of the picks (arcsec).
        los_fit: [str] Line-of-sight fit method.

    Keyword arguments:
        station: [int] Index of the station with the calibration error. None by default, for no error.
        shape: [str] 'offset' to move all its lines of sight by the same angle, or 'tilt' to move them from -1
            to +1 arcmin over the meteor. None by default.

    Return:
        [Trajectory object] Solved trajectory.
    """

    traj, _, _ = observeStraightMeteor(noise=np.radians(noise_arcsec/3600.0), seed=1, los_fit=los_fit, \
        calc_orbit=False, drag_fit_timing=False)
    obs_list = traj.observations[:n_stations]

    # Move the picks along the normal of the plane of the station, linearly in time for the tilt
    if station is not None:
        obs = obs_list[station]
        n_points = len(obs.time_data)
        error = ARCMIN*(np.ones(n_points) if (shape == 'offset') else np.linspace(-1.0, 1.0, n_points))
        azim, elev = np.array(obs.azim_data), np.array(obs.elev_data)
        for i in range(n_points):
            ra, dec = eci2RaDec(vectNorm(obs.meas_eci_los[i] + error[i]*obs.plane_N))
            azim[i], elev[i] = raDec2AltAz(ra, dec, obs.JD_data[i], obs.lat, obs.lon)
        obs.meas1, obs.meas2 = azim, elev

    # Reinitialize the observations so the ECI lines of sight reflect the moved picks
    traj.observations = []
    for obs in obs_list:
        traj.infillWithObs(obs)

    return traj.run()



def _lineMove(traj, moved):
    """ Compute how far the line of a trajectory moved from another at the ends of the meteor.

    Arguments:
        traj: [Trajectory object] Reference solved trajectory.
        moved: [Trajectory object] Solved trajectory to compare.

    Return:
        (move, radiant): [tuple] Largest distance at the two ends of the meteor (m), and the angle between the
            radiants (rad).
    """

    middle, half_length, radiant, _ = traj.los_frame
    moved_radiant = vectNorm(moved.radiant_eci_mini)

    move = max(np.linalg.norm(np.cross(end - moved.state_vect_mini, moved_radiant)) \
        for end in (middle - half_length*radiant, middle + half_length*radiant))
    angle = np.arccos(np.clip(np.dot(vectNorm(traj.radiant_eci_mini), moved_radiant), -1.0, 1.0))

    return move, angle



def _visibleShare(traj, moved, station, shape):
    """ Compute the share of the square sum of a calibration error of 1 arcmin left in the residuals.

    Arguments:
        traj: [Trajectory object] Solved trajectory without the error.
        moved: [Trajectory object] Solved trajectory with the error.
        station: [int] Index of the station with the error.
        shape: [str] 'offset' or 'tilt'.

    Return:
        [float] Share of the square sum of the error.
    """

    weights = [obs.weight for obs in traj.observations]
    residuals = angleResidualsMeasurements2Line(traj.observations, traj.state_vect_mini, \
        traj.radiant_eci_mini, weights=weights)
    moved_residuals = angleResidualsMeasurements2Line(moved.observations, moved.state_vect_mini, \
        moved.radiant_eci_mini, weights=weights)

    n_points = len(traj.observations[station].time_data)
    shape_sum = n_points if (shape == 'offset') else np.sum(np.linspace(-1.0, 1.0, n_points)**2)

    return np.sum((moved_residuals - residuals)**2)/(ARCMIN**2*shape_sum*weights[station])



def testLeastSquaresResponseMatchesSolvingAgain():
    """ Check that the response of the least squares fit to 1 arcmin of offset or tilt of a station matches
        solving again with the error, and that the residuals see none of it with two stations and part of
        it with three.
    """

    for n_stations in (2, 3):

        traj = _solve(n_stations, 3.0, 'least_squares')
        assert sorted(traj.los_calibration) == list(range(n_stations))

        for station in (0, n_stations - 1):
            for shape in ('offset', 'tilt'):

                coords, visible = traj.los_calibration[station][shape]
                move, radiant = calibrationMove(coords*ARCMIN, traj.los_frame)

                moved = _solve(n_stations, 3.0, 'least_squares', station=station, shape=shape)
                move_solved, radiant_solved = _lineMove(traj, moved)

                assert abs(move/move_solved - 1.0) < 0.02
                assert abs(radiant/radiant_solved - 1.0) < 0.03
                assert abs(visible - _visibleShare(traj, moved, station, shape)) < 0.02

                if n_stations == 2:
                    assert visible < 0.05
                else:
                    assert 0.05 < visible < 0.7



def testHuberResponseMatchesSolvingAgain():
    """ Check that the response of the default Huber fit matches solving again with 1 arcmin of offset or tilt
        of a station at 30 arcsec of noise, and that the residuals see none of it with two stations.
    """

    for n_stations in (2, 3):

        traj = _solve(n_stations, 30.0, 'huber')

        for shape in ('offset', 'tilt'):

            coords, _ = traj.los_calibration[0][shape]
            move, _ = calibrationMove(coords*ARCMIN, traj.los_frame)

            moved = _solve(n_stations, 30.0, 'huber', station=0, shape=shape)
            move_solved, _ = _lineMove(traj, moved)

            assert abs(move/move_solved - 1.0) < 0.1

        if n_stations == 2:
            for response in traj.los_calibration.values():
                assert all(visible < 0.05 for _, visible in response.values())



def testMonteCarloKeepsCalibrationResponse():
    """ Check that monteCarloTrajectory keeps the calibration response of the measured lines of sight rather
        than that of a noisy Monte Carlo draw.
    """

    module = sys.modules['wmpl.Trajectory.Trajectory']

    traj, _, _ = observeStraightMeteor(noise=np.radians(10.0/3600.0), seed=1, los_fit='huber', \
        calc_orbit=True, drag_fit_timing=False)
    traj = traj.run()

    # Build synthetic MC runs without the calibration response
    def _mockRuns(*args, **kwargs):
        runs = [copy.deepcopy(traj) for _ in range(2)]
        for run in runs:
            run.los_calibration = None
        return runs

    original = module.parallelComputeGenerator
    module.parallelComputeGenerator = _mockRuns
    try:
        traj_best, _ = module.monteCarloTrajectory(traj, mc_runs=2, plot_results=False, mc_cores=1)
    finally:
        module.parallelComputeGenerator = original

    assert traj_best is not traj
    assert traj_best.los_calibration is traj.los_calibration



def testReportHasCalibrationResponse():
    """ Check that saveReport prints the calibration response of every station for huber and least_squares
        fits, and omits it for angles.
    """

    for los_fit in ('angles', 'least_squares', 'huber'):

        traj, _, _ = observeStraightMeteor(noise=np.radians(10.0/3600.0), seed=1, los_fit=los_fit, \
            calc_orbit=True, drag_fit_timing=False)
        traj = traj.run()

        report = traj.saveReport(None, None, save_results=False, verbose=False)
        has_table = "moved by 1 arcmin of calibration error" in report
        assert has_table == (los_fit != 'angles')

        if has_table:
            table = report.split("moved by 1 arcmin of calibration error")[1].split("\n\n")[0]
            for obs in traj.observations:
                assert "\n {:<14s}".format(obs.station_id) in table
