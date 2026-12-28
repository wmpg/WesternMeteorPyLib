""" Tests of the part of the meteor at which the sliding fit for the initial velocity starts (v_init_part,
    -p/--velpart): it is a fraction of the points between 0 and 0.8, the end of the scan, and a value outside
    this range, such as a percentage, is rejected instead of silently leaving the scan empty.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_InitialVelocityPart.py -v
"""

from __future__ import print_function, division, absolute_import

import contextlib
import io

import numpy as np
import pytest

import matplotlib
matplotlib.use('Agg')

from wmpl.Trajectory.Trajectory import V_INIT_PART_MAX, checkVInitPart
from wmpl.Trajectory.Tests.SyntheticTrajectory import STRAIGHT_V_INIT, observeStraightMeteor


# Values outside the range, a percentage, the end of the scan and beyond it, zero, negative and NaN
INVALID_PARTS = [50.0, 40.0, V_INIT_PART_MAX, 1.0, 0.0, -0.25, np.nan]

# Fractions inside the range
VALID_PARTS = [0.05, 0.25, 0.4, 0.5, 0.79]



def testAPercentageIsRejectedByTheSolver():
    """ A percentage given instead of a fraction raises an error which says that it is a fraction. """

    with pytest.raises(ValueError, match='fraction.*not a percentage'):
        observeStraightMeteor(v_init_part=50.0, drag_fit_timing=False)



def testValuesOutsideTheScanAreRejected():
    """ Every value for which the scan up to 0.8 would be empty, or which is not positive, raises an error,
        with both the drag-coupled and the legacy solver.
    """

    for v_init_part in INVALID_PARTS:

        with pytest.raises(ValueError):
            checkVInitPart(v_init_part)

        for drag_fit_timing in [True, False]:
            with pytest.raises(ValueError):
                observeStraightMeteor(v_init_part=v_init_part, drag_fit_timing=drag_fit_timing)



def testFractionsInsideTheScanAreAccepted():
    """ Fractions inside the range are kept as given, and the default is 0.25. """

    for v_init_part in VALID_PARTS:

        checkVInitPart(v_init_part)

        traj, _, _ = observeStraightMeteor(v_init_part=v_init_part)
        assert traj.v_init_part == v_init_part

    traj, _, _ = observeStraightMeteor(v_init_part=None)
    assert traj.v_init_part == 0.25



def testTheLegacySolverScansFromTheLastValidFraction():
    """ The legacy solver started just below the end of the scan still fits the initial velocity of a
        straight meteor.
    """

    traj, _, _ = observeStraightMeteor(v_init_part=0.79, drag_fit_timing=False)
    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    assert traj is not None
    assert abs(traj.v_init - STRAIGHT_V_INIT) < 100.0



def testTheDragSolverDoesNotUseThePart():
    """ The drag-coupled solver, the default, gives the same initial velocity for any valid fraction. """

    v_init_list = []
    for v_init_part in [0.25, 0.4]:

        traj, _, _ = observeStraightMeteor(v_init_part=v_init_part)
        with contextlib.redirect_stdout(io.StringIO()):
            traj = traj.run()

        v_init_list.append(traj.v_init)

    assert v_init_list[0] == v_init_list[1]
