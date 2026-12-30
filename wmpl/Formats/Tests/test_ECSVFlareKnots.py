""" Tests for the flares of ECSV files in the drag fit of the solver: every station gives the time of the
    first point of each of its flares, also of a point not used in its trajectory, and the solver puts a knot
    of K there.

Run with pytest:
    python -m pytest wmpl/Formats/Tests/test_ECSVFlareKnots.py -v
"""

from __future__ import print_function, division, absolute_import

from types import SimpleNamespace

import numpy as np

from wmpl.Formats.ECSV import loadECSVs
from wmpl.Formats.GenericFunctions import flareTimes
from wmpl.Trajectory.Tests.SyntheticEvent import FPS, FRAGMENT_START, N_FRAMES, flagFrames, solveMain, \
    writeEvent


# Frame of the first flare
FLARE = FRAGMENT_START



def testEveryStationGivesTheTimesOfTheFirstPointsOfItsFlares(tmp_path):
    """ Check that a flare on three consecutive points gives the time of its first point, also when that
        point is not used in the trajectory, in the times of the points after they are normalized to the
        first point of the event.
    """

    paths = writeEvent(tmp_path, clocks={'XX0002': 0.040})
    flagFrames(paths, 'XX0002', flares=[FLARE, FLARE + 1, FLARE + 2, FLARE + 8], unused=[FLARE])
    flagFrames(paths, 'XX0001', flares=[FLARE + 4])

    _, meteor_list = loadECSVs(paths)
    times = {meteor.station_id: flareTimes(meteor) for meteor in meteor_list}

    assert np.allclose(times['XX0002'], np.array([FLARE, FLARE + 8])/FPS + 0.040, atol=1e-4)
    assert np.allclose(times['XX0001'], [(FLARE + 4)/FPS], atol=1e-4)
    assert times['XX0003'] is None



def testALongTimeWithoutPointsStartsAnotherFlare():
    """ Check that a flare goes on after two missing points and not after three, whatever the usual step. """

    for step in (0.04, 0.12):
        times = step*np.array([0, 1, 2, 5, 9, 10])
        meteor = SimpleNamespace(time_data=times, flare_data=[False, False, True, True, True, False])
        assert np.allclose(flareTimes(meteor), times[[2, 4]])



def testTheSolverPutsAKnotAtTheFlaresOfTheFiles(tmp_path):
    """ Check that the flare of the three stations on the same frame gives the stations one knot of K at the
        height of the flare, and none with flare_knots=False.
    """

    paths = writeEvent(tmp_path)
    for name in ('XX0001', 'XX0002', 'XX0003'):
        flagFrames(paths, name, flares=[FLARE + 4])

    traj = solveMain(paths, tmp_path)
    assert all(len(obs.flare_index) == 1 for obs in traj.observations)

    info = traj.flare_knot_info
    assert info['stations'] == [['XX0001', 'XX0002', 'XX0003']]

    # The knot is at the height of the flare points on the trajectory
    ht_flare = np.mean([obs.model_ht[FLARE + 4] for obs in traj.observations])
    assert abs(info['hts'][0] - ht_flare) < 20.0

    traj_free = solveMain(paths, tmp_path, flare_knots=False)
    assert traj_free.flare_knot_info is None
    assert not np.any(traj_free.drag_timing_fit.is_knot_ramp)



def testAFlareAfterTheLastUsedPointOfItsStationGivesNoKnot(tmp_path):
    """ Check that a flare on a point not used in the trajectory gives a knot between the used points of its
        station, and none after the last one, where it has no place on the trajectory.
    """

    paths = writeEvent(tmp_path)
    flagFrames(paths, 'XX0002', flares=[FLARE + 4], unused=[FLARE + 4])
    flagFrames(paths, 'XX0003', flares=[N_FRAMES - 2], unused=range(N_FRAMES - 6, N_FRAMES))

    info = solveMain(paths, tmp_path).flare_knot_info

    assert info['stations'] == [['XX0002']]
