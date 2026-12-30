""" Tests of the matching of the additional fragments between stations, by where their projections on the main
    trajectory are along its path at the same times, whatever their numbers
    (FragmentProjections.fragmentMatches()). The events have no noise and a known truth, and are solved with
    the real solver.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_FragmentMatching.py -v
"""

from __future__ import print_function, division, absolute_import

import re
import shutil

import numpy as np

from wmpl.Trajectory.FragmentProjections import fragmentMatches, fragmentMatchReport
from wmpl.Trajectory.FragmentTrajectories import mainFlight
from wmpl.Trajectory.Tests.SyntheticEvent import DIRECTION, FRAGMENT_START, N_FRAMES, solveMain, writeEvent



def behind(distance, first=0, last=N_FRAMES):
    """ Give the displacement of a fragment behind the main one on its path, see writeEvent().

    Arguments:
        distance: [float] Distance behind the main fragment (m).

    Keyword arguments:
        first: [int] First frame on which it is seen. 0 by default, for the first one of the fragments.
        last: [int] Last frame on which it is seen. N_FRAMES by default, for the last one of the event.

    Return:
        [function] The displacement on every frame (m), None on those on which it is not seen.
    """

    return lambda i: -distance*DIRECTION if (first <= i <= last) else None



def reportRows(report):
    """ Keep the rows of the tables of a report of the matches, without its explanation.

    Arguments:
        report: [str] Report from fragmentMatchReport().

    Return:
        [str] The rows.
    """

    return "\n".join(line for line in report.splitlines() if line.startswith("  "))



def testCrossedNumbersAreMatched(tmp_path):
    """ Check that two fragments numbered the other way round by the second station are matched by where they
        are, and that the report notes it, while a station not in the main trajectory is left out.
    """

    paths = writeEvent(tmp_path, {'XX0001': {1: behind(800.0), 2: behind(2500.0)}, \
        'XX0002': {1: behind(2500.0), 2: behind(800.0)}, 'XX0004': {1: behind(800.0)}})

    matches = fragmentMatches(mainFlight(solveMain(paths, tmp_path)), paths, [1, 2])

    assert [match['stations'] for match in matches] == [('XX0001', 'XX0002')]

    pairs = matches[0]['pairs']
    assert [(pair[0], pair[1]) for pair in pairs] == [(1, 2), (2, 1)]
    assert all(pair[2] < 20.0 for pair in pairs)
    assert all(pair[3] is None for pair in pairs)

    # The same numbers are as far apart as the fragments
    assert abs(matches[0]['distance'][0, 0] - 1700.0) < 50.0

    rows = reportRows(fragmentMatchReport(matches))
    assert rows.count("NOTE: different numbers") == 2
    assert "NOTE: different numbers (1 at XX0002: 1.70 km)" in rows
    assert "ambiguous" not in rows



def testRightNumbersCloseToEachOtherAreAmbiguous(tmp_path):
    """ Check that fragments with the same numbers are matched, and that two fragments closer to each other
        than the margin are ambiguous, while two files of one camera are one station.
    """

    fragments = {1: behind(800.0), 2: behind(1100.0)}
    paths = writeEvent(tmp_path, {'XX0001': fragments, 'XX0002': fragments})

    # A second file of the camera of the first station
    second = str(tmp_path/"XX0001_second.ecsv")
    shutil.copy(paths[0], second)
    paths.append(second)

    matches = fragmentMatches(mainFlight(solveMain(paths, tmp_path)), paths, [1, 2])

    assert [match['stations'] for match in matches] == [('XX0001', 'XX0002'), ('XX0001_2', 'XX0002')]

    pairs = matches[0]['pairs']
    assert [(pair[0], pair[1]) for pair in pairs] == [(1, 1), (2, 2)]
    assert all(abs(pair[3] - 300.0) < 20.0 for pair in pairs)

    rows = reportRows(fragmentMatchReport(matches[:1]))
    assert "different numbers" not in rows
    assert rows.count("ambiguous") == 2



def testAFragmentFarFromItsNumberIsNotMatched(tmp_path):
    """ Check that a fragment further than the limit from the one with its number at the other station is not
        matched, and that the report notes it.
    """

    paths = writeEvent(tmp_path, {'XX0001': {1: behind(800.0)}, \
        'XX0002': {1: behind(3000.0), 2: behind(5000.0)}})

    matches = fragmentMatches(mainFlight(solveMain(paths, tmp_path)), paths, [1, 2])

    assert matches[0]['pairs'] == []

    rows = reportRows(fragmentMatchReport(matches))
    assert "NOTE: not matched, 1 at XX0002 is 2.20 km away" in rows
    assert "NOTE: not matched, 1 at XX0001 is 2.20 km away" in rows
    assert rows.count("not matched") == 3



def testAFragmentWhoseNumberIsMatchedWithAnotherOneSaysWhich(tmp_path):
    """ Check that a fragment whose number at the other station is close, but matched with another fragment,
        is reported as such and not noted as far.
    """

    paths = writeEvent(tmp_path, {'XX0001': {1: behind(800.0), 2: behind(1000.0)}, \
        'XX0002': {1: behind(1000.0)}})

    matches = fragmentMatches(mainFlight(solveMain(paths, tmp_path)), paths, [1, 2])

    assert [(pair[0], pair[1]) for pair in matches[0]['pairs']] == [(2, 1)]

    rows = reportRows(fragmentMatchReport(matches))
    assert re.search(r"not matched, 1 at XX0002 \(\d+ m away\) is matched with 2", rows)
    assert "NOTE: not matched" not in rows
    assert "NOTE: different numbers, ambiguous" in rows



def testFragmentsNotSeenAtTheSameTimesAreNotCompared(tmp_path):
    """ Check that two fragments which two stations see at the same times for less than the least overlap are
        not compared, and that the report says it.
    """

    paths = writeEvent(tmp_path, { \
        'XX0001': {1: behind(800.0, last=FRAGMENT_START + 10), 2: behind(2500.0)}, \
        'XX0002': {1: behind(800.0, first=FRAGMENT_START + 11), 2: behind(2500.0)}})

    matches = fragmentMatches(mainFlight(solveMain(paths, tmp_path)), paths, [1, 2])

    assert [(pair[0], pair[1]) for pair in matches[0]['pairs']] == [(2, 2)]
    assert np.isnan(matches[0]['distance'][0, 0])

    rows = reportRows(fragmentMatchReport(matches))
    assert "not matched, 1 at XX0002 is not seen at the same times" in rows
    assert "not matched, 1 at XX0001 is not seen at the same times" in rows
