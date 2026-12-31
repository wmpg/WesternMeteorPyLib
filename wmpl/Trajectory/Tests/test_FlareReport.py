""" Tests of the flares of a meteor in the ECSV files of its stations (FlareHeights.joinFlares()): which
    points of a station are one flare, and which flares of different stations are the same one. Also of their
    report and of the clock its times refer to.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_FlareReport.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np

from wmpl.Trajectory.FlareHeights import flareHeights, flareReport, joinFlares, timeReferenceStr
from wmpl.Trajectory.Tests.SyntheticEvent import FRAGMENT_START, flaggedEvent, flagFrames, flarePoint, \
    mainPoint, solveMain, writeEvent


# First flagged frame, a multiple of the steps between the picks used below
FIRST = 6*(FRAGMENT_START//6)



def flareCount(dir_path, flagged, **kwargs):
    """ Count the flares of the event of flaggedEvent().

    Arguments:
        dir_path: [Path] Directory of the files.
        flagged: [list] Frames flagged as flares.

    Keyword arguments:
        **kwargs: Options of flaggedEvent().

    Return:
        [int] Number of flares.
    """

    paths, traj = flaggedEvent(dir_path, flagged, **kwargs)

    return max(flare['number'] for flare in flareHeights(traj, paths))



def joinedNumbers(*flares):
    """ Join flare points, and give the number of the flare of each one in the order given. """

    joinFlares(flares)

    return [flare['number'] for flare in flares]



def testAPointNotFlaggedSeparatesTwoFlares(tmp_path):
    """ Check that a point which is not flagged between flagged ones of a 25 fps camera separates two flares,
        although they are only 80 ms apart, and that flagged consecutive frames are one flare.
    """

    assert flareCount(tmp_path/"apart", [FIRST, FIRST + 1, FIRST + 3]) == 2
    assert flareCount(tmp_path/"together", [FIRST, FIRST + 1, FIRST + 2]) == 1



def testFlaresOfPointsPickedOnFewerFramesAreOneFlare(tmp_path):
    """ Check that flagged points picked every third frame, with no point between them, are one flare,
        although they are 120 ms apart.
    """

    assert flareCount(tmp_path, [FIRST, FIRST + 3, FIRST + 6], step=3) == 1



def testAFrameWithoutAPointInAFlareDoesNotSeparateIt(tmp_path):
    """ Check that two frames left without a point inside a flare, e.g. as it saturated, do not separate it,
        as no point which is not flagged lies between its points.
    """

    assert flareCount(tmp_path, [FIRST, FIRST + 1, FIRST + 4], unpicked=[FIRST + 2, FIRST + 3]) == 1



def testThreeFramesWithoutAPointSeparateTwoFlares(tmp_path):
    """ Check that flagged points in consecutive rows, but with three frames missing between them, are two
        flares.
    """

    unpicked = [FIRST + 1, FIRST + 2, FIRST + 3]
    assert flareCount(tmp_path, [FIRST, FIRST + 4], unpicked=unpicked) == 2



def testTheFlaresOfTheStationsAreJoinedByTheirTimes():
    """ Check that the flares of three stations at the same times are the same flares, whatever the order of
        their points, and that one seen by a single station is another one.
    """

    assert joinedNumbers(flarePoint('B', 30), flarePoint('A', 10), flarePoint('A', 11), \
        flarePoint('B', 11, late=0.01), flarePoint('C', 31), flarePoint('C', 50)) == [2, 1, 1, 1, 2, 3]



def testFlaresAtMostTwoFramesOfTheSlowerCameraApartAreJoined():
    """ Check that flares of a 25 fps and a 13 fps camera 0.14 s apart are joined, as they are less than two
        frames of the slower camera apart, and that those of two 25 fps cameras are not.
    """

    assert joinedNumbers(flarePoint('A', 10), flarePoint('B', 7, frame_dt=0.075, late=0.015)) == [1, 1]
    assert joinedNumbers(flarePoint('A', 10), flarePoint('B', 13, late=0.02)) == [1, 2]



def testTwoFlaresOfOneStationAreNeverJoined():
    """ Check that two flares which one station separates stay apart when the flare of another station lasts
        from the first one to the second one.
    """

    assert joinedNumbers(flarePoint('A', 10), flarePoint('A', 12), flarePoint('B', 10), flarePoint('B', 11), \
        flarePoint('B', 12)) == [1, 2, 1, 1, 1]



def testTheReportListsTheFlaresAndTheirPoints():
    """ Check that the report gives every flare once with its first point in time and its stations, and every
        point, with their uncertainties, and without them when there are no Monte Carlo runs.
    """

    flares = [flarePoint('A', 11), flarePoint('B', 10, late=0.01), flarePoint('B', 11, late=0.01), \
        flarePoint('A', 30)]
    flares[-1]['used'] = False
    joinFlares(flares)

    events, points = flareReport(flares, clock_str="Times from a clock.\n").split("Points (")

    assert "Times from a clock." in events
    rows = [line.split() for line in events.splitlines() if line.startswith((" 1 ", " 2 "))]
    assert [(row[1], row[-1]) for row in rows] == [("0.4100", "B"), ("1.2000", "A")]
    assert "A, B" in events

    rows = [line for line in points.splitlines() if line.startswith((" 1 ", " 2 "))]
    assert len(rows) == 4
    assert "1.2000 +/- 0.0115 78.000 +/- 0.115 15.000 +/- 0.030 50.0 +/- 0.9" in " ".join(rows[-1].split())
    assert [row.split()[-1] for row in rows] == ["yes", "yes", "yes", "no"]

    # Without the Monte Carlo runs
    for flare in flares:
        flare.update(t_std=None, ht_std=None, v_std=None, p_std=None)

    report = flareReport(flares)
    assert "+/-" not in report
    assert "Without the Monte Carlo runs" in report



def testTheTimesReferToTheStationWithoutATimeOffset(tmp_path):
    """ Check that the clock of the report is the one of the station whose time offset is zero, also when the
        solver rejects a pick of it and then takes another station as the reference.
    """

    # The clock of XX0002 is 0.3 s late, and a point of XX0001 is 1 km off
    paths = writeEvent(tmp_path, clocks={'XX0002': 0.3, 'XX0003': -0.2})
    flagFrames(paths, 'XX0001', clicked={FIRST: mainPoint(FIRST) + np.array([0.0, 0.0, 1000.0])})

    for drag_fit_timing in (False, True):

        traj = solveMain(paths, tmp_path, estimate_timing_vel=True, drag_fit_timing=drag_fit_timing)

        assert np.sum(traj.observations[0].ignore_list) == 1
        assert np.allclose(traj.time_diffs_final, [0.0, -0.3, 0.2], atol=0.01)
        assert "the clock of station XX0001," in timeReferenceStr(traj)



def testTheTimesReferToTheStationsWithFixedTimeOffsets(tmp_path):
    """ Check that the times are said to be from the clocks of the stations with fixed time offsets, and from
        that of each station without the timing estimation.
    """

    paths = writeEvent(tmp_path)

    traj = solveMain(paths, tmp_path, estimate_timing_vel=True, fixed_times="XX0002:0.0,XX0003:0.0")
    assert "fixed time offsets: XX0002, XX0003." in timeReferenceStr(traj)

    assert "the clock of each station" in timeReferenceStr(solveMain(paths, tmp_path))
