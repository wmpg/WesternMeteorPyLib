""" Tests of the Monte Carlo uncertainties when some runs are below the escape velocity, so they have no
    geocentric orbit.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_MCUncertaintiesBelowEscape.py -v
"""

from __future__ import print_function, division, absolute_import

import copy

import numpy as np

from wmpl.Trajectory.Trajectory import calcMCUncertainties
from wmpl.Trajectory.Tests.AggregateTestArchive import solvedTrajectory



def withoutGeocentricOrbit(traj):
    """ Copy of a trajectory whose orbit has no geocentric part, as for a run below the escape velocity.

    Arguments:
        traj: [Trajectory object] Solved trajectory with an orbit.

    Return:
        [Trajectory object] Copy with the geocentric and heliocentric values of the orbit set to None.
    """

    traj_below = copy.deepcopy(traj)
    for name in ["ra_g", "dec_g", "v_g", "L_g", "B_g", "v_h", "L_h", "B_h", "a", "e", "i", "peri", "node", \
        "q", "Q", "Tj"]:
        setattr(traj_below.orbit, name, None)

    return traj_below



def testRunsWithoutGeocentricOrbitAreLeftOutOfTheOrbitUncertainties(solvedTrajectory):
    """ A run below the escape velocity does not stop the uncertainties, and the orbit uncertainties come
        from the other runs.
    """

    traj_list = [copy.deepcopy(solvedTrajectory) for _ in range(3)]
    traj_list[1].orbit.ra_g += np.radians(0.1)
    traj_list.append(withoutGeocentricOrbit(solvedTrajectory))

    un = calcMCUncertainties(traj_list, solvedTrajectory)

    expected = calcMCUncertainties(traj_list[:3], solvedTrajectory)
    assert np.isclose(un.ra_g, expected.ra_g)
    assert un.ra_g > 0
    assert np.isclose(un.v_init, np.std([traj.v_init for traj in traj_list]))



def testOrbitUncertaintiesAreSkippedWithoutTwoGeocentricOrbits(solvedTrajectory):
    """ With fewer than two runs with a geocentric orbit, the orbit uncertainties are not computed, while
        the others are.
    """

    traj_list = [copy.deepcopy(solvedTrajectory), withoutGeocentricOrbit(solvedTrajectory), \
        withoutGeocentricOrbit(solvedTrajectory)]

    un = calcMCUncertainties(traj_list, solvedTrajectory)

    assert un.ra_g is None
    assert un.v_init is not None
