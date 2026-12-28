""" Tests of solving the additional fragments of ECSV files in wmpl.Trajectory.FragmentTrajectories: the
    station IDs and the time offsets they take from the main trajectory, and the solver options, which are
    given by the caller, so nothing about them is kept in the trajectory.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_FragmentTrajectories.py -v
"""

from __future__ import print_function, division, absolute_import

import sys
from types import SimpleNamespace

import numpy as np

import wmpl.Formats.GenericFunctions
import wmpl.Trajectory.FragmentTrajectories
from wmpl.Formats.ECSV import loadECSVs
from wmpl.Formats.Tests.SyntheticECSV import writeFragmentECSV
from wmpl.Trajectory.FragmentTrajectories import appliedTimeOffsets, fragmentStationOffsets, \
    originalPicksTrajectory, processFragments, solveFragmentTrajectories, solverStationIDs
from wmpl.Utils.Pickling import savePickle


# The modules themselves, to replace their functions in the tests (importing wmpl sets attributes of the
#   same names on the packages)
FRAGMENTS = sys.modules['wmpl.Trajectory.FragmentTrajectories']
GENERIC = sys.modules['wmpl.Formats.GenericFunctions']



def _solvedMain(ecsv_paths, offset):
    """ Make a solved main trajectory, whose times are those of the files shifted by the given offset.

    Arguments:
        ecsv_paths: [list] Paths of the ECSV files.
        offset: [float] Time offset of all stations (s).

    Return:
        [SimpleNamespace] The trajectory, with its observations.
    """

    _, meteors = loadECSVs(ecsv_paths, no_prepare=True)
    observations = [SimpleNamespace(station_id=meteor.station_id, \
        JD_data=meteor.jdt_ref + (np.array(meteor.time_data) + offset)/86400, \
        ignore_station=bool(np.all(meteor.ignore_list))) for meteor in meteors]

    return SimpleNamespace(observations=observations, uncertainties=None, output_dir='main_dir')



def _fakeSolver(calls):
    """ Make a stand-in for solveTrajectoryGeneric() which keeps what it was called with.

    Arguments:
        calls: [list] List to which the keyword arguments of every call are appended.

    Return:
        [function] The stand-in.
    """

    def solve(jdt_ref, meteor_list, dir_path, **kwargs):

        calls.append(dict(kwargs, dir_path=dir_path))

        return SimpleNamespace(uncertainties=None)

    return solve



def _twoStations(tmp_path):
    """ Write the ECSV files of two stations with fragment 1.

    Arguments:
        tmp_path: [Path] Directory of the files.

    Return:
        [list] Paths of the files.
    """

    return [writeFragmentECSV(tmp_path/"a.ecsv", "XX0001"), writeFragmentECSV(tmp_path/"b.ecsv", "XX0002")]



def testFragmentsGetTheOptionsGiven(tmp_path, monkeypatch):
    """ Check that a fragment is solved with the options of the main one, and with its time offsets fixed
        by default.
    """

    calls = []
    monkeypatch.setattr(FRAGMENTS, 'solveTrajectoryGeneric', _fakeSolver(calls))

    paths = _twoStations(tmp_path)
    solved = solveFragmentTrajectories(_solvedMain(paths, 0.25), paths, mc_runs=7, monte_carlo=False, \
        estimate_timing_vel=True)

    assert [fragment for fragment, _ in solved] == [1]
    assert len(calls) == 1

    assert calls[0]['mc_runs'] == 7
    assert calls[0]['monte_carlo'] is False
    assert calls[0]['dir_path'].endswith('fragment_1')

    # The offsets of the main trajectory are fixed, with the timing estimation on for its residuals
    assert calls[0]['estimate_timing_vel'] is True

    # The times go through Julian dates, which resolve about 40 microseconds
    fixed = dict(entry.split(':') for entry in calls[0]['fixed_times'].split(','))
    assert sorted(fixed) == ['XX0001', 'XX0002']
    assert all(abs(float(offset) - 0.25) < 1e-4 for offset in fixed.values())



def testFragmentsKeepTheTimingOfTheMainOneWithoutTheTimingEstimation(tmp_path, monkeypatch):
    """ Check that without the timing estimation (-e, with or without the offsets of the stations), the
        fragments are solved with the same fixed offsets as the main one, and without the timing estimation.
    """

    paths = _twoStations(tmp_path)

    for estimate_timing_vel in [False, "XX0001:0.25,XX0002:0.25"]:

        calls = []
        monkeypatch.setattr(FRAGMENTS, 'solveTrajectoryGeneric', _fakeSolver(calls))

        solveFragmentTrajectories(_solvedMain(paths, 0.25), paths, \
            estimate_timing_vel=estimate_timing_vel, fixed_times=None)

        if estimate_timing_vel is False:
            assert calls[0]['estimate_timing_vel'] is False

        else:
            given = dict(entry.split(':') for entry in calls[0]['estimate_timing_vel'].split(','))
            assert {station_id: float(offset) for station_id, offset in given.items()} \
                == {'XX0001': 0.25, 'XX0002': 0.25}

        assert calls[0]['fixed_times'] is None



def testOffsetsGivenForTheMainFragmentAreRenamedForTheFragment(tmp_path, monkeypatch):
    """ Check that without the timing estimation, the offsets given per station are renamed to the station
        IDs of the fragment: the second file of a station, XX0001_2 in the main trajectory, is XX0001 in a
        fragment which is not in its first file.
    """

    paths = [writeFragmentECSV(tmp_path/"a1.ecsv", "XX0001", fragments=False), \
        writeFragmentECSV(tmp_path/"a2.ecsv", "XX0001"), writeFragmentECSV(tmp_path/"b.ecsv", "XX0002")]

    calls = []
    monkeypatch.setattr(FRAGMENTS, 'solveTrajectoryGeneric', _fakeSolver(calls))

    solveFragmentTrajectories(_solvedMain(paths, 0.0), paths, \
        estimate_timing_vel="XX0001:0.1,XX0001_2:0.7,XX0002:0", fixed_times=None)

    given = dict(entry.split(':') for entry in calls[0]['estimate_timing_vel'].split(','))
    assert {station_id: float(offset) for station_id, offset in given.items()} \
        == {'XX0001': 0.7, 'XX0002': 0.0}



def testOffsetsFixedForAStationOnlyInTheFragmentAreKept(tmp_path, monkeypatch):
    """ Check that the offset fixed on the command line for a station without points of the main fragment
        is kept for the fragment, with those of the main trajectory for the other stations.
    """

    paths = _twoStations(tmp_path) + [writeFragmentECSV(tmp_path/"c.ecsv", "XX0003")]

    # The main fragment points of the third station are all flagged as not to be used
    with open(paths[2]) as f:
        text = f.read()
    with open(paths[2], 'w') as f:
        f.write(text.replace(',True,', ',False,'))

    calls = []
    monkeypatch.setattr(FRAGMENTS, 'solveTrajectoryGeneric', _fakeSolver(calls))

    solveFragmentTrajectories(_solvedMain(paths, 0.25), paths, estimate_timing_vel=True, \
        fixed_times="XX0003:0.75")

    fixed = dict(entry.split(':') for entry in calls[0]['fixed_times'].split(','))
    assert {station_id: round(float(offset), 3) for station_id, offset in fixed.items()} \
        == {'XX0001': 0.25, 'XX0002': 0.25, 'XX0003': 0.75}



def testAFragmentSeenByOneStationInTwoFilesIsSkipped(tmp_path, monkeypatch):
    """ Check that a fragment in two files of the same station is not solved, as it needs two stations. """

    paths = [writeFragmentECSV(tmp_path/"a1.ecsv", "XX0001"), writeFragmentECSV(tmp_path/"a2.ecsv", "XX0001")]

    calls = []
    monkeypatch.setattr(FRAGMENTS, 'solveTrajectoryGeneric', _fakeSolver(calls))

    assert solveFragmentTrajectories(_solvedMain(paths, 0.0), paths) == []
    assert calls == []



def testFragmentsCanEstimateTheirOwnOffsets(tmp_path, monkeypatch):
    """ Check that with reuse_timing off, the options are passed on as they were given. """

    calls = []
    monkeypatch.setattr(FRAGMENTS, 'solveTrajectoryGeneric', _fakeSolver(calls))

    paths = _twoStations(tmp_path)
    solveFragmentTrajectories(_solvedMain(paths, 0.25), paths, reuse_timing=False, \
        estimate_timing_vel=True, fixed_times=None)

    assert calls[0]['estimate_timing_vel'] is True
    assert calls[0]['fixed_times'] is None



def testOtherSolversAreNotSupported(tmp_path, monkeypatch, capsys):
    """ Check that nothing is solved for the fragments if the main one was solved with another solver, or if
        the files have none, and that it is said.
    """

    calls = []
    monkeypatch.setattr(FRAGMENTS, 'solveTrajectoryGeneric', _fakeSolver(calls))

    paths = _twoStations(tmp_path)
    assert processFragments(None, paths, solver='gural1') == []
    assert "only be solved with the original solver" in capsys.readouterr().out

    path = writeFragmentECSV(tmp_path/"d.ecsv", "XX0004", fragments=False)
    assert processFragments(None, [path]) == []
    assert "no additional fragments" in capsys.readouterr().out

    assert calls == []



def testTheReturnedTrajectoryKeepsNothingAboutTheOptions(tmp_path, monkeypatch):
    """ Check that the generic solver sets no attribute on what it returns, so that nothing new reaches the
        pickles (AutoGUI saves the returned trajectory itself, with savePickle()), except the size of the
        systematic errors of the stations when it is given.
    """

    given = []

    class FakeTrajectory(object):

        # The generic solver sets what the files give about every station on its observations
        observations = [SimpleNamespace()]

        def __init__(self, *args, **kwargs):
            given.append(kwargs)

        def infillTrajectory(self, *args, **kwargs):
            pass

        def run(self):
            return self

    monkeypatch.setattr(GENERIC, 'Trajectory', FakeTrajectory)

    meteor = SimpleNamespace(ra_data=[], dec_data=[], time_data=[], latitude=0.0, longitude=0.0, height=0.0, \
        station_id='XX0001', mag_data=[], radec_per_point=False)
    traj = GENERIC.solveTrajectoryGeneric(2461000.5, [meteor], str(tmp_path), solver='original', mc_runs=7)

    assert vars(traj) == {}

    # The size of the systematic errors of the stations is set on the trajectory, not given to the solver
    size = {'sigma_c': 1e-4, 'sigma_g': 0.0}
    traj = GENERIC.solveTrajectoryGeneric(2461000.5, [meteor], str(tmp_path), solver='original', \
        mc_systematics=size)

    assert vars(traj) == {'mc_systematics': size}
    assert 'mc_systematics' not in given[-1]



def testAnOffsetGivenForAnotherFileIsNotTaken():
    """ Check that a file of a fragment which is not in the main trajectory does not take the offset given
        for another file of the main trajectory, whose ID it has in the fragment.
    """

    main_ids = {'a1.ecsv': 'A', 'a2.ecsv': 'A_2', 'b.ecsv': 'B'}
    meteors = [SimpleNamespace(ecsv_file=name) for name in ('a1.ecsv', 'a3.ecsv', 'b.ecsv')]

    offsets = fragmentStationOffsets({'A_2': 0.75, 'B': 0.0}, main_ids, ['A', 'A_2', 'B'], meteors)

    assert offsets == {'B': 0.0}



def testFragmentsGetTheSystematicErrorsOfTheMainOne(tmp_path, monkeypatch):
    """ Check that with the Monte Carlo runs and 3 stations the fragments get the size of the systematic
        errors of the stations measured on the main trajectory by default, and not when asked not to,
        without the Monte Carlo runs, or with 2 stations.
    """

    size = {'sigma_c': 1e-4, 'sigma_g': 1e-8}
    monkeypatch.setattr(FRAGMENTS, 'stationSystematicErrors', lambda traj: {'XX0001': (0.0, 1e-4)})
    monkeypatch.setattr(FRAGMENTS, 'systematicErrorSize', lambda traj, errors, meteors: size)

    three = _twoStations(tmp_path) + [writeFragmentECSV(tmp_path/"c.ecsv", "XX0003")]
    cases = [
        (three, {}, True),
        (three, {'systematics': False}, False),
        (three, {'monte_carlo': False}, False),
        (_twoStations(tmp_path), {}, False),
    ]

    for paths, options, expected in cases:

        calls = []
        monkeypatch.setattr(FRAGMENTS, 'solveTrajectoryGeneric', _fakeSolver(calls))
        solveFragmentTrajectories(_solvedMain(paths, 0.0), paths, **options)

        assert (calls[0].get('mc_systematics') is size) == expected



def testFragmentsGetTheCalibrationErrorAndTheEpochOfTheMainOne(tmp_path, monkeypatch):
    """ Check that the calibration error given on the command line is used for the stations of a fragment
        whose file does not give it, and that its points are converted as those of the main fragment.
    """

    given = []

    def solve(jdt_ref, meteor_list, dir_path, **kwargs):

        given.extend((meteor.calib_error, meteor.radec_per_point) for meteor in meteor_list)

        return SimpleNamespace(uncertainties=None)

    monkeypatch.setattr(FRAGMENTS, 'solveTrajectoryGeneric', solve)

    # Give the calibration error in the file of the second station
    paths = _twoStations(tmp_path)
    with open(paths[1]) as f:
        text = f.read()
    with open(paths[1], 'w') as f:
        f.write(text.replace("# - {image_file", "# - {calib_error_offset_arcsec: 20.0}\n# - {image_file"))

    solveFragmentTrajectories(_solvedMain(paths, 0.0), paths, calib_error=(1e-4, 0.0), \
        radec_per_point=False)

    assert given[0] == ((1e-4, 0.0), False)
    assert np.allclose(given[1][0], (np.radians(20.0/3600), 0.0)) and (given[1][1] is False)



def testSolverStationIDs():
    """ Check that a station added again gets the suffix _2, _3, ..., as in Trajectory.infillTrajectory(). """

    meteors = [SimpleNamespace(station_id=station_id) for station_id in ('A', 'B', 'A', 'A', 'B')]

    assert solverStationIDs(meteors) == ['A', 'B', 'A_2', 'A_3', 'B_2']

    # A station whose ID already ends in a suffix takes the next one, as in the solver
    meteors = [SimpleNamespace(station_id=station_id) for station_id in ('A', 'A_2', 'A')]

    assert solverStationIDs(meteors) == ['A', 'A_2', 'A_3']



def testAppliedTimeOffsetsOfAStationWithTwoFiles(tmp_path):
    """ Check that the offset applied to every observation is matched to its own input file, also when a
        station has two (e.g. one per video file), which the solver names XX0001 and XX0001_2.
    """

    path_a = writeFragmentECSV(tmp_path/"a.ecsv", "XX0001", fragments=False)
    path_b = writeFragmentECSV(tmp_path/"b.ecsv", "XX0001", fragments=False)

    # The second file has a point less, at other times
    with open(path_b) as f:
        lines = f.read().splitlines()
    with open(path_b, 'w') as f:
        f.write("\n".join(line.replace('2026-01-30T10:25:36.', '2026-01-30T10:25:37.') \
            for line in lines[:-1]) + "\n")

    _, meteors = loadECSVs([path_a, path_b], no_prepare=True)

    # Solved observations, with the times of the two files shifted by 0.25 s and -0.1 s
    observations = [SimpleNamespace(station_id=station_id, \
        JD_data=meteor.jdt_ref + (np.array(meteor.time_data) + shift)/86400) \
        for station_id, meteor, shift in zip(['XX0001', 'XX0001_2'], meteors, [0.25, -0.1])]

    offsets = appliedTimeOffsets(SimpleNamespace(observations=observations), meteors)

    assert sorted(offsets) == sorted([path_a, path_b])
    assert np.isclose(offsets[path_a], 0.25, atol=1e-4)
    assert np.isclose(offsets[path_b], -0.1, atol=1e-4)

    # A station the solver ignored has no offset to take
    observations[1].ignore_station = True

    assert sorted(appliedTimeOffsets(SimpleNamespace(observations=observations), meteors)) == [path_a]



def testOriginalPicksTrajectory(tmp_path):
    """ Check that with the Monte Carlo runs, for which the solver returns the best run, the solution with
        the original picks is the one saved with the results.
    """

    best = SimpleNamespace(uncertainties=SimpleNamespace(), save_results=True, output_dir=str(tmp_path), \
        file_name="20260130_102535", name="best run")
    savePickle(SimpleNamespace(name="original picks"), str(tmp_path), "20260130_102535_trajectory.pickle")

    assert originalPicksTrajectory(best).name == "original picks"

    # Without the Monte Carlo runs the solver returns the solution with the original picks itself
    no_mc = SimpleNamespace(**dict(best.__dict__, uncertainties=None))
    assert originalPicksTrajectory(no_mc) is no_mc

    # Without the saved results, there is no other solution than the given one
    not_saved = SimpleNamespace(**dict(best.__dict__, save_results=False))
    assert originalPicksTrajectory(not_saved) is not_saved
