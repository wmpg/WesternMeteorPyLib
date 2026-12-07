""" Tests that a Monte Carlo run of the drag-coupled solver without noise reproduces the nominal solution.

A Monte Carlo run starts from the clocks and the fit of the nominal solution. Its first pass fitted the line
and the clocks without the gravity drop, which on a long shallow meteor moves the lengths of the stations by
hundreds of metres, and the second pass did not bring them back. The runs were then centred away from the
nominal solution, so that the nominal initial velocity and K were outside their own Monte Carlo ranges.

The nominal solution itself stopped once the clocks did not move by more than 5 ms between passes, while
the speeds of the gravity drop, which each pass takes from the previous one, were still changing. Another
pass, as in a Monte Carlo run, then moved the end speed by 4.6 m/s.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_DragMonteCarloNominal.py -v
"""

from __future__ import print_function, division, absolute_import

import contextlib
import io

import numpy as np

import matplotlib
matplotlib.use('Agg')

from wmpl.Trajectory.Tests.SyntheticTrajectory import GravityDragMeteor, STATIONS, observeMeteor
from wmpl.Trajectory.Trajectory import _MCTrajSolve, trajNoiseGenerator


# A long shallow meteor, which the gravity drops by about 1 km (m/s, deg, deg, kg, s, m)
SHALLOW_V_INIT = 33000.0
SHALLOW_AZIM = 90.0
SHALLOW_ELEV = 3.0
SHALLOW_MASS = 0.05
SHALLOW_DURATION = 15.0
SHALLOW_HT_BEG = 100000.0



def _solveShallowMeteor():
    """ Solve the long shallow meteor with the drag-coupled solver, without Monte Carlo runs.

    Return:
        traj: [Trajectory object] Solved trajectory.
    """

    meteor = GravityDragMeteor(SHALLOW_V_INIT, SHALLOW_AZIM, SHALLOW_ELEV, SHALLOW_MASS, SHALLOW_DURATION, \
        ht_beg=SHALLOW_HT_BEG, air_rotation=True)

    traj = observeMeteor(meteor, noise=10.0, stations=STATIONS, clock_offsets={'B': 0.3}, \
        gravity_correction=True, max_toffset=5.0)

    with contextlib.redirect_stdout(io.StringIO()):
        return traj.run()



def _zeroNoiseRun(traj):
    """ Do one Monte Carlo run of the solved trajectory without adding noise to the observations.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        traj_mc: [Trajectory object] Solution of the Monte Carlo run.
    """

    _, traj_mc, observations = next(trajNoiseGenerator(traj, 0.0))

    with contextlib.redirect_stdout(io.StringIO()):
        return _MCTrajSolve([0, traj_mc, observations])



def testZeroNoiseRunKeepsVelocityKAndClocks():
    """ Check that a Monte Carlo run without noise keeps the initial velocity, the initial K and the clocks
        of the nominal solution. Before the fix the run was 64 m/s slower, its K_0 was 2.5 times smaller
        and the clock of C moved by 0.24 ms.
    """

    traj = _solveShallowMeteor()
    traj_mc = _zeroNoiseRun(traj)

    assert abs(traj_mc.v_init - traj.v_init) < 2.0

    log_k0_diff = traj_mc.drag_timing_fit.log_k_grid[0] - traj.drag_timing_fit.log_k_grid[0]
    assert abs(log_k0_diff) < 0.01

    clock_diff = np.array(traj_mc.time_diffs_final) - np.array(traj.time_diffs_final)
    assert np.max(np.abs(clock_diff)) < 1e-4



def testZeroNoiseRunKeepsTheSpeeds():
    """ Check that a Monte Carlo run without noise keeps the speeds of the nominal solution all along the
        meteor. Before the fix the nominal solution stopped one pass early, and the run moved the end speed
        by 4.6 m/s.
    """

    traj = _solveShallowMeteor()
    traj_mc = _zeroNoiseRun(traj)

    drag_fit = traj.drag_timing_fit
    vel_mc = traj_mc.drag_timing_fit.velocityAtLength(drag_fit.len_grid)
    assert np.max(np.abs(vel_mc - drag_fit.vel_grid)) < 2.0
