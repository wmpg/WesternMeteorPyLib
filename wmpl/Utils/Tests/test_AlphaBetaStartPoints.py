""" Tests of the start points for a strewn field model, which AlphaBeta gives in the form of Table 1 of
    Moilanen et al. (2021).

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_AlphaBetaStartPoints.py -v
"""

from __future__ import print_function, division, absolute_import

import contextlib
import io
import os
import subprocess
import sys

import numpy as np
import pytest

from wmpl.Trajectory.Tests.SyntheticTrajectory import DragMeteor, observeMeteor
from wmpl.Utils.AlphaBeta import trajectoryStartPoints, airSpeedAlongPath
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.TrajConversions import latLonAlt2ECEF, enu2ECEF, ecef2LatLonAlt



def straightPath(lat, lon, ht, azim, slope, length_data):
    """ Compute the coordinates of points on a straight line, fixed to the ground.

    Arguments:
        lat: [float] Latitude of the origin (rad).
        lon: [float] Longitude of the origin (rad).
        ht: [float] Height of the origin (m).
        azim: [float] Azimuth of the motion at the origin, +E of due N (rad).
        slope: [float] Slope below the horizontal at the origin (rad).
        length_data: [ndarray] Distances from the origin (m).

    Return:
        [ndarray] Rows of latitude (rad), longitude (rad) and height (m).
    """

    motion = np.array(enu2ECEF(lat, lon, np.cos(slope)*np.sin(azim), np.cos(slope)*np.cos(azim), \
        -np.sin(slope)))
    origin = np.array(latLonAlt2ECEF(lat, lon, ht))

    return np.array([ecef2LatLonAlt(*(origin + length*motion)) for length in length_data])



@pytest.mark.parametrize('azim, lon', [(353.0, 34.8), (90.0, 179.95), (200.0, -119.4)])
def testStartPointOfAStraightLine(azim, lon):
    """ Check that the position and the direction at a height are recovered on a straight line, also across the
        180 deg meridian.

    Arguments:
        azim: [float] Azimuth of the motion at the start point (deg).
        lon: [float] Longitude of the start point (deg).
    """

    # Points on both sides of the start point at the distance of 0
    length_data = np.linspace(-30000.0, 20000.0, 200)
    lat_data, lon_data, ht_data = straightPath(np.radians(41.0), np.radians(lon), 30000.0, \
        np.radians(azim), np.radians(42.0), length_data).T

    length, lat, lon_start, azim_start, slope = trajectoryStartPoints(length_data, lat_data, lon_data, \
        ht_data, [30000.0])

    assert length[0] == pytest.approx(0.0, abs=1.0)
    assert np.degrees(lat[0]) == pytest.approx(41.0, abs=1e-5)
    assert np.degrees(lon_start[0]) == pytest.approx(lon, abs=1e-5)
    assert np.degrees(azim_start[0]) == pytest.approx(azim, abs=0.01)
    assert np.degrees(slope[0]) == pytest.approx(42.0, abs=0.01)

    # A height which was not observed has no start point
    with pytest.raises(ValueError):
        trajectoryStartPoints(length_data, lat_data, lon_data, ht_data, [90000.0])



@pytest.mark.parametrize('lagfit', ['full', 'simple'])
def testCommandLineStartPoints(tmp_path, lagfit):
    """ Check the start points of the CLI against the synthetic meteor, whose drag is known.

    Arguments:
        tmp_path: [Path] Temporary directory of pytest.
        lagfit: [str] Fit of the lag.
    """

    # The meteor comes from the east, so it moves towards the west
    meteor = DragMeteor(15000.0, 90.0, 45.0, 0.005, 0.005, 2.7, 10.0, ground_drag=True)
    traj = observeMeteor(meteor, noise=0.0, fps=10.0)
    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    savePickle(traj, str(tmp_path), 'start_trajectory.pickle')

    # Take a height in the observed range, and one outside of it
    ht_start = 0.5*(traj.rbeg_ele + traj.rend_ele)
    res = subprocess.run([sys.executable, '-m', 'wmpl.Utils.AlphaBeta', \
        os.path.join(str(tmp_path), 'start_trajectory.pickle'), '--hideplots', '--saveplots', '--errors', \
        '--lagfit', lagfit, '--startht', "{:.6f}".format(ht_start/1000), '150'], capture_output=True, \
        text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    assert "NOTE: No start points at 150 km" in res.stdout

    with open(os.path.join(str(tmp_path), traj.file_name + "_alpha_beta_start_points.csv")) as f:
        header, row = [line.strip().split(',') for line in f]
    values = dict(zip(header, [float(value) for value in row]))

    # Velocity over the ground and deceleration, from the points of the solution around the height
    ht, length, t = np.hstack([[obs.model_ht, obs.state_vect_dist, obs.time_data] \
        for obs in traj.observations])
    near = np.abs(ht - ht_start) < 6000
    coeffs = np.polyfit(t[near] - np.mean(t[near]), length[near], 4)
    t_start = np.interp(ht_start, np.sort(ht[near]), (t[near] - np.mean(t[near]))[np.argsort(ht[near])])
    vel = np.polyval(np.polyder(coeffs), t_start) \
        - airSpeedAlongPath(traj.state_vect_mini, traj.radiant_eci_mini)

    assert values['V (m/s)'] == pytest.approx(vel, rel=0.01)
    assert values['V 95% low'] <= values['V (m/s)'] <= values['V 95% high']
    assert values['Decel 95% low'] <= values['Decel (m/s^2)'] <= values['Decel 95% high']
    assert values['Decel (m/s^2)'] == pytest.approx(-np.polyval(np.polyder(coeffs, 2), t_start), rel=0.1)
    assert values['Azim (deg)'] == pytest.approx(270.0, abs=2.0)
    assert values['Slope (deg)'] == pytest.approx(45.0, abs=1.5)
    assert np.degrees(traj.rend_lon) < values['Lon (deg)'] < np.degrees(traj.rbeg_lon)
