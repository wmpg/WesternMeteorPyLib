""" Tests of the limit on the growth of K where the air thins along the path, as on the ascending part of an
    Earth-grazer.

The 2020-09-22 Earth-grazer ascended by 6 km over its last 45 km, where only one station saw it, faint. Its
last picks lagged behind the meteor, and the drag fit followed them by growing K by a factor of 5e4 and
slowing the meteor from 33.2 to 26.3 km/s at 107 km, which the thinning air cannot do.

The tests solve a synthetic grazer which passes its lowest point and ascends, seen at the end by one station
whose last picks lag behind the meteor.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_DragThinAir.py -v
"""

from __future__ import print_function, division, absolute_import

import contextlib
import io
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')

from wmpl.Trajectory.Tests.SyntheticTrajectory import DragMeteor, GravityDragMeteor, observeMeteor
from wmpl.Utils.DragVelocity import DRAG_VEL_RAMP_MAX
from wmpl.Utils.Math import vectMag


# Station ID, latitude (deg), longitude (deg), elevation (m) and the observed part of the visible
#   trajectory (fractions of the visible duration) of the stations along the grazer, the last one alone at
#   the end
GRAZER_STATIONS = [
    ('A', 45.8, 15.3, 200.0, 0.0, 0.45),
    ('B', 44.3, 16.3, 300.0, 0.0, 0.55),
    ('C', 45.8, 18.5, 250.0, 0.3, 0.8),
    ('D', 44.3, 19.8, 150.0, 0.4, 0.85),
    ('E', 45.6, 22.0, 100.0, 0.6, 1.0),
]

# Velocity (m/s), azimuth (deg), elevation (deg), mass (kg), duration (s) and beginning height (m) of the
#   grazer, which descends to 90.6 km and ascends to 96.6 km
GRAZER_V_INIT = 33000.0
GRAZER_AZIM = 90.0
GRAZER_ELEV = 3.0
GRAZER_MASS = 0.5
GRAZER_DURATION = 20.0
GRAZER_HT_BEG = 100000.0

# Fraction of the duration at which the picks of the last station start lagging, and the lag at the end (s)
TAIL_FRAC = 0.95
TAIL_LAG = 0.1



def _solveGrazer(tail_lag=0.0):
    """ Solve the synthetic grazer with the drag-coupled solver.

    Keyword arguments:
        tail_lag: [float] Lag of the last pick of station E behind the meteor (s), which grows quadratically
            from TAIL_FRAC of the duration. 0 by default.

    Return:
        (traj, meteor):
            - traj: [Trajectory object] Solved trajectory.
            - meteor: [GravityDragMeteor object] Synthetic grazer.
    """

    meteor = GravityDragMeteor(GRAZER_V_INIT, GRAZER_AZIM, GRAZER_ELEV, GRAZER_MASS, GRAZER_DURATION, \
        ht_beg=GRAZER_HT_BEG, air_rotation=True)

    # Make the picks at the end of station E lag behind the meteor, as on a fading meteor
    t_tail = TAIL_FRAC*GRAZER_DURATION
    delays = {'E': lambda t: tail_lag*(np.clip(t - t_tail, 0.0, None)/(GRAZER_DURATION - t_tail))**2}

    traj = observeMeteor(meteor, noise=20.0, stations=GRAZER_STATIONS, delays=delays, \
        gravity_correction=True, max_toffset=5.0)

    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    return traj, meteor



def _trueEndVelocity(traj, meteor):
    """ Compute the true velocity of the grazer at the end of the drag fit.

    Arguments:
        traj: [Trajectory object] Solved trajectory.
        meteor: [GravityDragMeteor object] Synthetic grazer.

    Return:
        [float] True velocity at the end of the drag fit (m/s).
    """

    return vectMag(meteor.velocityAtTime(np.array([traj.drag_timing_fit.time_grid[-1]]))[0])



def testLaggingTailDoesNotBlowUpK(tmp_path):
    """ Check that the lagging picks at the end of the ascending grazer do not blow K up, and that the
        report notes the limit. Before the fix K grew by a factor of 960 and the end velocity was 7.2 km/s
        too low.
    """

    traj, meteor = _solveGrazer(tail_lag=TAIL_LAG)
    drag_fit = traj.drag_timing_fit

    k_ratio = np.exp(drag_fit.log_k_grid[-1] - drag_fit.log_k_grid[0])
    assert k_ratio < 10.0

    assert abs(drag_fit.vel_grid[-1] - _trueEndVelocity(traj, meteor)) < 500.0

    # Check that the limit is reported
    assert np.any(drag_fit.thinAirLimitedRamps())
    traj.saveReport(str(tmp_path), 'report.txt', uncertainties=None, verbose=False)
    with open(os.path.join(str(tmp_path), 'report.txt')) as f:
        assert "K growth limit" in f.read()



def testGrazerWithoutLagKeepsEndVelocity():
    """ Check that the limit does not change the grazer with all picks on the meteor, whose end velocity
        and K are recovered.
    """

    traj, meteor = _solveGrazer()
    drag_fit = traj.drag_timing_fit

    assert abs(drag_fit.vel_grid[-1] - _trueEndVelocity(traj, meteor)) < 50.0
    assert np.exp(drag_fit.log_k_grid[-1] - drag_fit.log_k_grid[0]) < 1.5



def testDescendingMeteorHasNoLimit():
    """ Check that the growth of K is not limited on a meteor which descends into ever denser air. """

    meteor = DragMeteor(18000.0, 120.0, 45.0, 0.008, 0.02, 2.7, 6.0, ground_drag=True)
    traj = observeMeteor(meteor, noise=10.0, gravity_correction=False, max_toffset=5.0)

    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    assert np.all(traj.drag_timing_fit.ramp_max == DRAG_VEL_RAMP_MAX)
