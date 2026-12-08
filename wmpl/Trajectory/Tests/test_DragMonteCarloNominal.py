""" Tests that a Monte Carlo run of the drag-coupled solver without noise reproduces the nominal solution.

A Monte Carlo run starts from the clocks and the fit of the nominal solution, and applies the gravity drop
from its first pass with the speeds of the nominal fit. On a long shallow meteor the drop moves the lengths
of the stations by hundreds of metres, so a run which fits its first pass without it is centred away from
the nominal solution. The nominal solution repeats its passes until the clocks and the speeds of the
gravity drop, which each pass takes from the previous one, have converged, so another pass does not move
them. The report gives K of the nominal fit with the 95% range of the Monte Carlo runs.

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
from wmpl.Trajectory.Trajectory import _MCTrajSolve, _updateDragMCResults, trajNoiseGenerator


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
        of the nominal solution.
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
        meteor.
    """

    traj = _solveShallowMeteor()
    traj_mc = _zeroNoiseRun(traj)

    drag_fit = traj.drag_timing_fit
    vel_mc = traj_mc.drag_timing_fit.velocityAtLength(drag_fit.len_grid)
    assert np.max(np.abs(vel_mc - drag_fit.vel_grid)) < 2.0



def testReportGivesTheNominalKWithTheMonteCarloRange(tmp_path):
    """ Check that the report of the best Monte Carlo run gives K of the nominal fit at the beginning and the
        end, with the 95% range of the Monte Carlo runs, and not K of the run itself.
    """

    traj = _solveShallowMeteor()

    # Solve a few Monte Carlo runs with noise
    mc_list = []
    for _, traj_mc, observations in trajNoiseGenerator(traj, 1.0):
        with contextlib.redirect_stdout(io.StringIO()):
            mc_list.append(_MCTrajSolve([0, traj_mc, observations]))
        if len(mc_list) == 4:
            break

    traj_best = mc_list[0]
    _updateDragMCResults(traj, traj_best, [traj] + mc_list)

    drag_fit = traj_best.drag_timing_fit
    k_nominal = traj.drag_timing_fit.ballisticCoeffAtLength(drag_fit.len_grid)
    assert np.allclose(drag_fit.nominal_k_grid, k_nominal)
    assert np.all(drag_fit.mc_k_lo95 <= drag_fit.mc_k_hi95)

    with contextlib.redirect_stdout(io.StringIO()):
        report = traj_best.saveReport(str(tmp_path), 'report.txt', verbose=False, save_results=False)

    assert "K = {:.2e} m^2/kg (MC 95% {:.2e} - {:.2e})".format(k_nominal[0], drag_fit.mc_k_lo95[0], \
        drag_fit.mc_k_hi95[0]) in report
    assert "K = {:.2e} m^2/kg (MC 95% {:.2e} - {:.2e})".format(k_nominal[-1], drag_fit.mc_k_lo95[-1], \
        drag_fit.mc_k_hi95[-1]) in report

