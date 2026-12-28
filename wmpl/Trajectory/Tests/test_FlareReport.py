""" Tests of the report of the flares of ECSV files (FlareHeights.flareReport()): which points of a station
    are one flare, how the flares of different stations compare, and which of them are taken as the same flare
    of the event.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_FlareReport.py -v
"""

from __future__ import print_function, division, absolute_import

from collections import OrderedDict
from types import SimpleNamespace

from wmpl.Trajectory.FlareHeights import flareHeights, flareReport, timeReferenceStations
from wmpl.Trajectory.Tests.SyntheticEvent import FRAGMENT_START, flaggedEvent, flarePoint


# First flagged frame, a multiple of the steps between the picks used below
FIRST = 6*(FRAGMENT_START//6)



def flareCount(dir_path, flagged, **kwargs):
    """ Count the flares the report gives for the event of flaggedEvent().

    Arguments:
        dir_path: [Path] Directory of the files.
        flagged: [list] Frames flagged as flares.

    Keyword arguments:
        **kwargs: Options of flaggedEvent().

    Return:
        [int] Number of flares in the report.
    """

    paths, traj = flaggedEvent(dir_path, flagged, **kwargs)

    return flareReport(flareHeights(traj, paths)).count("point(s)")



def eventRows(flares):
    """ Take the rows of the flares of the event from the report of the given flare points.

    Arguments:
        flares: [list] (station ID, time) of every flare point.

    Return:
        (joined, alone): [tuple] Lines of the flares of the event joined from several stations, and of those
            seen by one station.
    """

    report = flareReport([flarePoint(station_id, t) for station_id, t in flares])
    lines = report.split("Flares of the event")[1].splitlines()

    joined = [line for line in lines if line.startswith("      Flares ")]
    alone = [line for line in lines if line.startswith("      Flare ")]

    return joined, alone



def testAPointNotFlaggedSeparatesTwoFlares(tmp_path):
    """ Check that a point which is not flagged between flagged ones of a 25 fps camera separates two flares,
        although they are only 80 ms apart, and that flagged consecutive frames are one flare.
    """

    assert flareCount(tmp_path/"apart", [FIRST, FIRST + 1, FIRST + 3]) == 2
    assert flareCount(tmp_path/"together", [FIRST, FIRST + 1, FIRST + 2]) == 1



def testFlaresOfPointsPickedOnFewerFramesAreOneFlare(tmp_path):
    """ Check that flagged points picked every second or third frame, with no point between them, are one
        flare, although they are 80 and 120 ms apart.
    """

    assert flareCount(tmp_path/"second", [FIRST, FIRST + 2, FIRST + 4], step=2) == 1
    assert flareCount(tmp_path/"third", [FIRST, FIRST + 3, FIRST + 6], step=3) == 1



def testAFrameWithoutAPointInAFlareDoesNotSeparateIt(tmp_path):
    """ Check that two frames left without a point inside a flare, e.g. as it saturated, do not separate it,
        as no point which is not flagged lies between its points, 120 ms apart on a camera picked on every
        frame.
    """

    assert flareCount(tmp_path/"gap", [FIRST, FIRST + 1, FIRST + 4], unpicked=[FIRST + 2, FIRST + 3]) == 1



def testPointsWithoutRowsAreOneFlareWithinOneAndAHalfFrames():
    """ Check that flare points whose rows are not known are one flare when at most 1.5 frames apart, and two
        otherwise.
    """

    assert flareReport([flarePoint('A', 0.50), flarePoint('A', 0.54)]).count("point(s)") == 1
    assert flareReport([flarePoint('A', 0.50), flarePoint('A', 0.58)]).count("point(s)") == 2



def testTheFlaresOfDifferentStationsAreCompared():
    """ Check that flares of two stations whose times overlap and heights agree are consistent, that a flare
        seen at another time is not, and that without the Monte Carlo runs there are no verdicts.
    """

    # Station A sees one flare, station B the same one and a second one 0.6 s later
    flares = [flarePoint(station_id, t) for station_id, t in [('A', 0.50), ('A', 0.54), ('B', 0.52), \
        ('B', 0.56), ('B', 1.20), ('B', 1.24)]]

    report = flareReport(flares, ref_stations=['A'])

    assert "clock of the reference station A" in report
    assert report.count("point(s)") == 3
    assert " 1 A -  2 B: times overlap, heights +0.000 km apart" in report
    assert "consistent" in report
    assert " 3 B -  1 A: 0.660 s apart" in report and "NOT consistent" in report

    # Without the Monte Carlo runs there are no uncertainties
    for flare in flares:
        flare.update(t_std=None, ht_std=None, t_std_mc=None, ht_std_mc=None)

    report = flareReport([flares[0], flares[2]])
    comparison = report.split("compared")[-1]

    assert "times overlap" in comparison
    assert ("sigma" not in comparison) and ("consistent" not in comparison)
    assert "Without the Monte Carlo runs the flares of different stations are not joined." in report
    assert "Flares of the event" not in report



def testFlaresOneFrameOfTheSlowerCameraApartAreConsistent():
    """ Check that the same flare marked one frame apart by a 13 fps and a 25 fps camera is consistent, and
        two frames apart not.
    """

    one = flareReport([flarePoint('A', 0.5, frame_dt=0.075), flarePoint('B', 0.575)])
    two = flareReport([flarePoint('A', 0.5, frame_dt=0.075), flarePoint('B', 0.65)])

    assert " 1 A -  2 B: 0.075 s apart" in one
    assert "(0.0 and 0.0 sigma): consistent" in one
    assert "NOT consistent" in two



def testTheRealErrorOfTheTimeOffsetsIsAddedWhenTheSolverEstimatedThem():
    """ Check that the real error of the time offsets is added to the uncertainty of the time between the
        flares of two stations when the solver estimated the offset of one of them, and not when the offsets
        were not estimated or both are fixed. Two 25 fps cameras 0.091 s apart are 3.1 sigma apart without
        it, after taking off a frame, and 2.9 sigma with it.
    """

    flares = [flarePoint('A', 0.5), flarePoint('B', 0.591)]

    # The solver estimated the offset of B
    estimated = flareReport(flares, ref_stations=['A'])
    assert "(2.9 and 0.0 sigma): consistent" in estimated
    assert "real error of\nthe time offsets the solver estimated, 7 ms" in estimated

    # The offsets were not estimated, or both are fixed
    for ref_stations in ([], ['A', 'B']):
        report = flareReport(flares, ref_stations=ref_stations)
        assert "(3.1 and 0.0 sigma): NOT consistent" in report
        assert "real error" not in report

    # The same for heights 250 m apart at the same time, 3.5 sigma without it and 2.5 sigma with it
    above = flarePoint('B', 0.5)
    above['ht'] += 250.0
    flares = [flarePoint('A', 0.5), above]

    assert "(0.0 and 2.5 sigma): consistent" in flareReport(flares, ref_stations=['A'])
    assert "(0.0 and 3.5 sigma): NOT consistent" in flareReport(flares, ref_stations=[])



def testTheFlaresOfTwoAndThreeStationsAreJoined():
    """ Check that the same flares seen by two and by three stations are each one flare of the event. """

    joined, alone = eventRows([('A', 0.50), ('A', 1.20), ('B', 0.52), ('B', 1.21), ('C', 1.22)])

    assert alone == []
    assert len(joined) == 2
    assert "1 A, 3 B:" in joined[0]
    assert "2 A, 4 B, 5 C:" in joined[1]



def testAFlareConsistentWithTwoFlaresIsAmbiguous():
    """ Check that a flare consistent with two flares of another station is not joined, and that the three of
        them are ambiguous.
    """

    joined, alone = eventRows([('A', 0.50), ('B', 0.46), ('B', 0.54)])

    assert joined == []
    assert len(alone) == 3
    assert all("ambiguous" in line for line in alone)
    assert any("1 A only, ambiguous: it could be flare(s) 2 B, 3 B" in line for line in alone)



def testFlaresAreOnlyJoinedWhenEachIsTheOnlyConsistentOneOfTheOther():
    """ Check that two flares are not joined when only one of them has the other as its only consistent flare:
        A1 is consistent only with B1, but B1 also with A2, which is also consistent with B2.
    """

    joined, alone = eventRows([('A', 0.50), ('A', 0.62), ('B', 0.56), ('B', 0.68)])

    assert joined == []
    assert len(alone) == 4



def testAGroupWithTwoFlaresOfOneStationIsLeftAlone():
    """ Check that a chain of joined flares which would hold two flares of one station is left alone as
        ambiguous: A1 with B1, B1 with C1 and C1 with A2, each the only consistent one of the other.
    """

    joined, alone = eventRows([('A', 0.50), ('B', 0.58), ('C', 0.66), ('A', 0.74)])

    assert joined == []
    assert len(alone) == 4
    assert all("ambiguous" in line for line in alone)



def testTwoFlaresOnePointApartWhichOneFlareCouldBeAreNoted():
    """ Check that the report notes two flares of one station with a single point not flagged between them,
        when a flare of another station could be either, and not when two points are between them or they
        are in different files.
    """

    flares = [flarePoint(station_id, t, row=row) for station_id, t, row in [('A', 0.50, 20), \
        ('A', 0.54, 21), ('A', 0.58, 22), ('B', 0.48, 10), ('B', 0.52, 11)]]

    report = flareReport(flares + [flarePoint('B', 0.60, row=13)])
    assert "1 A only, ambiguous: it could be flare(s) 2 B, 3 B" in report
    assert "Flares 2 and 3 of B are one point apart: if they are one flare, flag the point between them" \
        in report

    assert "one point apart" not in flareReport(flares + [flarePoint('B', 0.60, row=14)])
    assert "one point apart" not in flareReport(flares + [flarePoint('B', 0.60, row=13, \
        ecsv_file='B_2.ecsv')])



def testTimeReferenceStations():
    """ Check that the times refer to the clocks of the stations whose time offsets are not estimated, the
        reference station or the ones with fixed offsets, and that the Monte Carlo runs always estimate them.
    """

    def solution(estimate_timing_vel, stations_time_dict):
        """ Make a stand-in for a solution with the given timing. """

        return SimpleNamespace(estimate_timing_vel=estimate_timing_vel, \
            stations_time_dict=OrderedDict(stations_time_dict))


    # The reference station and the stations with fixed offsets
    assert timeReferenceStations(solution(True, [('A', True), ('B', 0), ('C', True)])) == ['B']
    assert timeReferenceStations(solution(True, [('A', 0.1), ('B', 0.0), ('C', True)])) == ['A', 'B']

    # Without the timing estimation, the times are those of the clock of every station
    no_timing = solution(False, [])
    assert timeReferenceStations(no_timing) == []
    assert "times from the clock of each station" in flareReport([], ref_stations=[])

    # The Monte Carlo runs estimate them anyway, with their own reference station
    assert timeReferenceStations(no_timing, mc_trajs=[solution(True, [('A', 0), ('B', True)])]) == ['A']
