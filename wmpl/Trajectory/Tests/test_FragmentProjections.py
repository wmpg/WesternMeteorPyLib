""" Tests of the additional fragments without a trajectory of their own, seen from one station or whose
    trajectory could not be solved or says little, which are projected on the main trajectory, each station on
    its own (FragmentProjections). The events have no noise and a known truth, and are solved with the real
    solver.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_FragmentProjections.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import shutil
from types import SimpleNamespace

import numpy as np

from wmpl.Formats.ECSV import loadECSVs
from wmpl.Trajectory.FragmentProjections import fragmentSights, poorFragmentTrajectories, \
    processProjections, unsolvedFragmentReport, unsolvedFragments
from wmpl.Trajectory.FragmentTrajectories import mainFlight
from wmpl.Trajectory.Tests.SyntheticEvent import DIRECTION, FPS, FRAGMENT_START, N_FRAMES, SPEED, \
    mainPoint, monteCarloRuns, onPath, solveMain, solveMainWithRuns, station, writeEvent
from wmpl.Utils.FragmentFlight import FRAGMENT_TIME_ERROR
from wmpl.Utils.Math import vectNorm
from wmpl.Utils.Pickling import loadPickle
from wmpl.Utils.TrajConversions import ecef2LatLonAlt


# Frame in the middle of the additional fragment
MIDDLE = (FRAGMENT_START + N_FRAMES)//2

# Noise of the picks, the one of every point and their drift along the path (rad), and correlation time of the
#   drift (s)
PICK_NOISE = ({'XX0001': (5e-5, 1e-4)}, 0.4)



def lineOfSightPlane(name, i):
    """ Compute the unit vectors normal to the path in the plane of the line of sight and the path, and across
        the line of sight, at a frame.

    Arguments:
        name: [str] Station code.
        i: [int] Frame number.

    Return:
        (in_plane, across): [tuple of ndarrays] The unit vectors.
    """

    los = mainPoint(i) - station(name)
    across = np.cross(los, DIRECTION)

    return np.cross(DIRECTION, across)/np.linalg.norm(np.cross(DIRECTION, across)), \
        across/np.linalg.norm(across)



def height(point):
    """ Compute the height of a point above the WGS84 ellipsoid.

    Arguments:
        point: [ndarray] ECEF position (m).

    Return:
        [float] Height (m).
    """

    return ecef2LatLonAlt(*point)[2]



def projectOffset(dir_path, offset, **kwargs):
    """ Project fragment 1 of an event seen from XX0001 on the main trajectory.

    Arguments:
        dir_path: [str] Directory of the files.
        offset: [function] Displacement of the fragment from the main one on every frame (m), see
            writeEvent().

    Keyword arguments:
        **kwargs: Keyword arguments of writeEvent().

    Return:
        (traj, frag): [tuple] The solved main trajectory, and the projection.
    """

    paths = writeEvent(dir_path, {'XX0001': {1: offset}}, **kwargs)
    traj = solveMain(paths, dir_path)

    return traj, unsolvedFragments(mainFlight(traj), paths, [1])[0]



def testAFragmentOnTheMainPathGetsTheHeightsOfTheMainOne(tmp_path):
    """ Check that a fragment on the main path gets the heights and times of the main fragment. """

    traj, frag = projectOffset(tmp_path, onPath)

    assert (frag['fragment'], frag['station_id'], frag['n_stations']) == (1, 'XX0001', 1)
    assert frag['n_points'] == N_FRAMES - FRAGMENT_START
    assert frag['std'] is None

    obs = [obs for obs in traj.observations if str(obs.station_id) == 'XX0001'][0]
    assert np.max(np.abs(frag['ht'] - obs.model_ht[FRAGMENT_START:])) < 1.0
    assert np.max(np.abs(frag['jd'] - obs.JD_data[FRAGMENT_START:]))*86400 < 1e-3

    assert np.max(np.abs(frag['off'])) < 5.0
    assert np.max(np.abs(frag['ahead'])) < 20.0
    assert frag['outside'] < 1e-3



def testAFragmentWhichFollowsTheMainOneOverTheGroundIsOnItsPath(tmp_path):
    """ Check that a fragment which passes 1 s after the main one over the same places is not seen off the
        path, nor moving away from it, and gets the heights of those places, although the Earth moved them by
        almost 300 m in the meantime.
    """

    late = int(FPS)
    traj, frag = projectOffset(tmp_path, lambda i: mainPoint(i - late) - mainPoint(i))

    # Heights of the main fragment 1 s earlier
    obs = [obs for obs in traj.observations if str(obs.station_id) == 'XX0001'][0]

    assert np.max(np.abs(frag['off'])) < 5.0
    assert abs(frag['off_rate']) < 2.0
    assert np.max(np.abs(frag['ht'] - obs.model_ht[FRAGMENT_START - late:-late])) < 5.0
    assert np.allclose(frag['ahead'], -SPEED*late/FPS, rtol=0, atol=20.0)



def testASeparationAcrossTheLineOfSightIsSeen(tmp_path):
    """ Check that a fragment 300 m off the path across the line of sight is seen 300 m off. """

    across = lineOfSightPlane('XX0001', MIDDLE)[1]
    _, frag = projectOffset(tmp_path, lambda i: 300.0*across)

    assert abs(abs(frag['off'][MIDDLE - FRAGMENT_START]) - 300.0) < 10.0



def testASeparationAlongTheLineOfSightIsNotSeenAndMovesTheHeightAsReported(tmp_path):
    """ Check that a fragment 300 m off the path in the plane of the path and the line of sight is not seen
        off, and that its height and how far ahead it is are off by what the report gives per metre.
    """

    in_plane = lineOfSightPlane('XX0001', MIDDLE)[0]
    traj, frag = projectOffset(tmp_path, lambda i: 300.0*in_plane)

    k = MIDDLE - FRAGMENT_START
    assert abs(frag['off'][k]) < 10.0

    # Take the height of the solver on the main path as the reference, above sea level
    obs = [obs for obs in traj.observations if str(obs.station_id) == 'XX0001'][0]
    true_height = obs.model_ht[MIDDLE] + height(mainPoint(MIDDLE) + 300.0*in_plane) \
        - height(mainPoint(MIDDLE))

    error = abs(frag['ht'][k] - true_height)
    assert error > 50.0
    assert abs(error - 300.0*frag['ht_per_m'][k]) < 0.05*error

    # How far ahead of the main one it appears, at the same distance along the path
    assert abs(abs(frag['ahead'][k]) - 300.0*abs(frag['ahead_per_m'][k])) < 0.05*abs(frag['ahead'][k])



def testAFragmentMovingAwayFromThePathGivesItsSpeedAcrossTheLineOfSight(tmp_path):
    """ Check that a fragment moving away from the path at 100 m/s across the line of sight is seen to. """

    across = lineOfSightPlane('XX0001', MIDDLE)[1]

    # Move away at 100 m/s from the first frame of the fragment
    _, frag = projectOffset(tmp_path, lambda i: 100.0*(i - FRAGMENT_START)/FPS*across)

    assert abs(np.sign(frag['off_last'])*frag['off_rate'] - 100.0) < 5.0
    assert abs(frag['off_first']) < 10.0



def testAFragmentBehindTheMainOneIsReportedBehind(tmp_path):
    """ Check that a fragment slowing down with respect to the main one is reported behind it, also when the
        main one slows down too.
    """

    duration = (N_FRAMES - 1 - FRAGMENT_START)/FPS

    for lag in (0.0, 5.0):

        dir_path = tmp_path/"lag_{:.0f}".format(lag)
        dir_path.mkdir()

        # Slow down at 200 m/s with respect to the main one, along the path
        _, frag = projectOffset(dir_path, lambda i: -200.0*(i - FRAGMENT_START)/FPS*DIRECTION, lag=lag)

        assert abs(frag['ahead_first']) < 20.0
        assert abs(frag['ahead_last'] + 200.0*duration) < 20.0



def testAFragmentSeenAfterTheMainOneIsComparedWithItsDragFit(tmp_path):
    """ Check that how far ahead of the main fragment a fragment is comes from the drag fit of the main one
        when that one is not seen any more.
    """

    paths = writeEvent(tmp_path)

    # Leave the last 10 frames of the main fragment out of the files
    for path in paths:
        with open(path) as f:
            lines = f.read().splitlines()
        with open(path, 'w') as f:
            f.write("\n".join(lines[:-10] + [",".join(['']*8 + line.split(',')[8:]) \
                for line in lines[-10:]]) + "\n")

    traj = solveMain(paths, tmp_path)

    frag = unsolvedFragments(mainFlight(traj), paths, [1])[0]
    assert abs(frag['outside'] - 10/FPS) < 1e-3
    assert abs(frag['ahead_last']) < 50.0

    report = unsolvedFragmentReport([frag], traj)
    assert "seen 0.40 s outside the main one, whose motion there is extrapolated" in report



def testTheTimeOffsetOfTheStationIsTheOneOfTheMainTrajectory(tmp_path, monkeypatch):
    """ Check that a clock 40 ms late at the station of the fragment, which is not the reference station, does
        not make it appear behind the main one, which at this speed would be 800 m, also in the Monte Carlo
        runs of the solver, so that only the error of the time offset is left in the uncertainty.
    """

    paths = writeEvent(tmp_path, {'XX0002': {1: onPath}}, clocks={'XX0002': 0.040})
    traj, runs = solveMainWithRuns(paths, tmp_path, monkeypatch, estimate_timing_vel=True)

    assert np.max(np.abs(traj.time_diffs_final)) > 0.03

    frag = unsolvedFragments(mainFlight(traj), paths, [1], mc_trajs=runs)[0]

    assert frag['station_id'] == 'XX0002'
    assert np.max(np.abs(frag['ahead'])) < 30.0
    assert np.max(frag['std']['t_rel']) < 1e-3
    assert abs(frag['std']['ahead_first'] - FRAGMENT_TIME_ERROR*SPEED) < 20.0



def testAFragmentOfTwoStationsWithoutATrajectoryIsProjectedFromEach(tmp_path):
    """ Check that a fragment seen from two stations whose trajectory could not be solved is projected from
        each of them, and that two files of one camera are one station.
    """

    paths = writeEvent(tmp_path, {'XX0001': {1: onPath}, 'XX0002': {1: onPath}})
    traj = solveMain(paths, tmp_path)

    solutions = unsolvedFragments(mainFlight(traj), paths, [1])

    assert sorted(frag['station_id'] for frag in solutions) == ['XX0001', 'XX0002']
    assert all(frag['n_stations'] == 2 for frag in solutions)
    assert "its trajectory could not be solved" in unsolvedFragmentReport(solutions, traj)

    # A second file of the camera of the only station of a fragment
    dir_one = tmp_path/"one"
    dir_one.mkdir()
    paths = writeEvent(dir_one)
    second = str(dir_one/"XX0001_second.ecsv")
    shutil.copy(paths[0], second)
    paths.append(second)

    solutions = unsolvedFragments(mainFlight(solveMain(paths, dir_one)), paths, [1])

    assert len(solutions) == 2
    assert all(frag['n_stations'] == 1 for frag in solutions)



def testAStationOutOfTheMainTrajectoryIsNotProjected(tmp_path, capsys):
    """ Check that a fragment whose only station is not in the main trajectory, with no time offset, is not
        projected.
    """

    paths = writeEvent(tmp_path, {'XX0004': {1: onPath}})

    assert unsolvedFragments(mainFlight(solveMain(paths, tmp_path)), paths, [1]) == []
    assert "Fragment 1 from XX0004 is not projected" in capsys.readouterr().out



def testTheReportWithAndWithoutTheMonteCarloRuns(tmp_path):
    """ Check that the report gives a fragment projected on the main trajectory with and without the Monte
        Carlo runs, and why it is projected.
    """

    across = lineOfSightPlane('XX0001', MIDDLE)[1]

    # Scatter the lines of sight, for the noise of the runs
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 15.0, N_FRAMES)
    paths = writeEvent(tmp_path, {'XX0001': {1: lambda i: (100.0 + noise[i])*across}})

    traj = solveMain(paths, tmp_path)
    flight = mainFlight(traj)

    report = unsolvedFragmentReport(unsolvedFragments(flight, paths, [1]), traj, clock_str="From a clock.\n")

    assert "Additional fragments projected on the main trajectory" in report
    assert "Fragment 1, from XX0001 (seen from one station)" in report
    assert "which one station cannot test" in report
    assert "From a clock." in report
    assert "Without the Monte Carlo runs" in report
    assert "+/-" not in report
    assert "extrapolated" not in report

    why = {1: "its stations converge by only 2.0 deg"}
    solutions = unsolvedFragments(flight, paths, [1], mc_trajs=monteCarloRuns(traj), why=why)

    assert np.all(solutions[0]['std']['ht'] > 0)
    assert solutions[0]['std']['off_last'] > 0

    report = unsolvedFragmentReport(solutions, traj)

    assert "Fragment 1, from XX0001 (its stations converge by only 2.0 deg)" in report
    assert "Without the Monte Carlo runs" not in report
    assert "They do not include a separation from\nthe main path" in report
    assert "+/-" in report



def testTheNoiseOfThePicksMovesThePointsAlongThePath(tmp_path):
    """ Check that points projected with the noise of the picks of their station scatter along the path as
        much as they should, and that their drift moves those which are close in time together.
    """

    paths = writeEvent(tmp_path)
    traj = solveMain(paths, tmp_path)
    flight = mainFlight(traj)

    _, input_meteors = loadECSVs(paths, no_prepare=True)
    _, (meteor, ) = loadECSVs(paths, no_prepare=True, fragment=1)


    def project(**kwargs):
        """ Project the fragment on the path, with the noise in the keyword arguments. """

        _, jd, stat, los = fragmentSights(traj, meteor, input_meteors, **kwargs)

        return flight.projectPoints((jd - traj.jdt_ref)*86400, stat, los)


    np.random.seed(1)
    lengths = np.array([project(noise_sigma=2.0, los_noise=1e-6, pick_noise=PICK_NOISE)['path'] \
        for _ in range(150)])

    # Compute the noise along the path at the distance of every point
    exact = project()
    own_noise, drift = PICK_NOISE[0]['XX0001']
    expected = 2.0*np.hypot(own_noise, drift)*exact['dist']*np.hypot(1.0, exact['cot_angle'])

    assert np.isclose(np.mean(np.std(lengths, axis=0)/expected), 1.0, atol=0.15)

    # Points one frame and 1 s apart
    corr = np.corrcoef(lengths.T)
    for step in (1, int(FPS)):
        expected_corr = drift**2/(own_noise**2 + drift**2)*np.exp(-step/FPS/PICK_NOISE[1])
        assert np.isclose(np.mean(np.diag(corr, step)), expected_corr, atol=0.15)



def testTheNoiseOfThePicksIsInTheUncertaintiesAlongThePath(tmp_path, monkeypatch):
    """ Check that the noise of the picks of the main fragment along the path, and their drift, widen the
        uncertainties of the heights and of how far ahead of it a fragment is, which the scatter of its points
        does not show, and not those of its distance off the path.
    """

    paths = writeEvent(tmp_path)
    traj = solveMain(paths, tmp_path)
    flight = mainFlight(traj)

    # Take the solution itself as all of the runs, so that only the noise of the picks is left
    stds = []
    for noise in ((1e-6, 0.0), (1e-4, 2e-4)):
        monkeypatch.setattr('wmpl.Trajectory.FragmentProjections.pickNoise', \
            lambda drag_fit, noise=noise: ({'XX0001': noise}, 0.4))
        np.random.seed(1)
        frag = unsolvedFragments(flight, paths, [1], mc_trajs=[traj]*60)[0]
        stds.append(frag['std'])

    # Length along the path of the drift at the last point, a part of which the fit at the end averages out
    dist = np.linalg.norm(mainPoint(N_FRAMES - 1) - station('XX0001'))
    drift_len = 2e-4*dist*np.hypot(1.0, frag['ahead_per_m'][-1])
    drift_std = np.sqrt(stds[1]['ahead_last']**2 - stds[0]['ahead_last']**2)

    assert abs(stds[0]['ahead_last'] - FRAGMENT_TIME_ERROR*SPEED) < 0.05*FRAGMENT_TIME_ERROR*SPEED
    assert 0.6*drift_len < drift_std < 1.2*drift_len
    assert stds[1]['ht'][-1] > 10*stds[0]['ht'][-1]
    assert stds[1]['off_last'] < 0.05*drift_len



def testPoorFragmentTrajectoriesAreFound():
    """ Check that the solved fragments whose stations converge by less than 3 deg, or whose trajectory is
        more than 1.5 km off the main path, are found, with why, and not the others.
    """

    def solution(offset, conv_angle):
        """ Make a solution along a straight path, this far off the main one, with this convergence angle. """

        along = 800.0*np.arange(20)
        obs = SimpleNamespace(JD_data=2461000.5 + np.arange(20)/FPS/86400, ignore_station=False, \
            model_eci=np.array([[6.5e6 - distance, offset, 0.0] for distance in along]), \
            ignore_list=np.zeros(20, dtype=int))

        return SimpleNamespace(observations=[obs], radiant_eci_mini=np.array([1.0, 0.0, 0.0]), \
            state_vect_mini=np.array([6.5e6, 0.0, 0.0]), jdt_ref=2461000.5, best_conv_inter=None \
            if (conv_angle is None) else SimpleNamespace(conv_angle=np.radians(conv_angle)))


    # Two poor fragments and two good ones
    main = solution(0.0, 40.0)
    fragment_trajs = [(1, solution(0.0, 2.0)), (2, solution(2000.0, 10.0)), (3, solution(300.0, 10.0)), \
        (4, solution(300.0, None))]

    assert poorFragmentTrajectories(main, fragment_trajs, None) == \
        {1: "its stations converge by only 2.0 deg", 2: "its trajectory is 2.0 km off the main path"}



def testTheProjectionsFlightsAndMatchesAreKeptWithTheResults(tmp_path):
    """ Check that the projections, the flights and the matches of fragments without a trajectory are added to
        the saved report, and that the projections and the flights are kept in the saved solution.
    """

    # Two fragments falling behind the main one, seen from two stations
    behind = {number: lambda i, a=accel: -0.5*a*((i - FRAGMENT_START)/FPS)**2*DIRECTION \
        for number, accel in [(1, 2000.0), (2, 9000.0)]}
    paths = writeEvent(tmp_path, {'XX0001': behind, 'XX0002': behind})
    traj = solveMain(paths, tmp_path, save_results=True)

    projections = processProjections(traj, paths, [], errors=(20.0, 20.0))
    assert [(frag['fragment'], frag['station_id']) for frag in projections] \
        == [(1, 'XX0001'), (1, 'XX0002'), (2, 'XX0001'), (2, 'XX0002')]

    with open(os.path.join(traj.output_dir, traj.file_name + '_report.txt')) as f:
        report = f.read()

    titles = ["Additional fragments projected on the main trajectory", \
        "Flights of the additional fragments from their separation", \
        "Additional fragments matched between stations"]
    assert [report.count(title) for title in titles] == [1, 1, 1]
    assert np.all(np.diff([report.index(title) for title in titles]) > 0)

    saved = loadPickle(traj.output_dir, traj.file_name + '_trajectory.pickle')
    assert len(saved.unsolved_fragments) == 4
    assert sorted(saved.fragment_flights) == [1, 2]
