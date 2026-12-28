""" Tests of the conversion of a solved trajectory to JSON in wmpl.Trajectory.Trajectory.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_TrajectoryToJson.py -v
"""

from __future__ import print_function, division, absolute_import

import json

import numpy as np
import pytest

import matplotlib
matplotlib.use('Agg')

from wmpl.Trajectory.Tests.SyntheticTrajectory import observeStraightMeteor


@pytest.mark.parametrize('monte_carlo', [False, True])
def testSolvedTrajectoryToJson(monte_carlo):
    """ A solved trajectory is converted to JSON, including the drag fit and the arrays inside tuples. """

    traj, _, _ = observeStraightMeteor(drag_fit_timing=True, calc_orbit=True, monte_carlo=monte_carlo, \
        mc_runs=3, mc_cores=1)
    traj = traj.run()

    # Make sure the trajectory has the objects which have to be converted
    assert isinstance(traj.los_frame, tuple)
    assert traj.drag_timing_fit is not None
    assert (traj.uncertainties is not None) == monte_carlo

    traj_dict = json.loads(traj.toJson())

    # Compare the frame, which is a tuple of numbers and arrays
    assert len(traj_dict['los_frame']) == len(traj.los_frame)
    for json_value, value in zip(traj_dict['los_frame'], traj.los_frame):
        assert np.array_equal(json_value, value)

    # Compare a tuple of plain numbers and the parameters of the drag fit
    assert traj_dict['radiant_eq'] == list(traj.radiant_eq)
    assert traj_dict['drag_timing_fit']['DragTimingFit']['len_first'] == traj.drag_timing_fit.len_first
