""" Tests for how far ahead of the main fragment the comparison of the fragments of ECSV files puts each
    one, on a synthetic fireball which slows down, and for how far off the main path.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_FragmentComparison.py -v
"""

from __future__ import print_function, division, absolute_import

import functools
import re
import sys
from types import SimpleNamespace

import numpy as np

from wmpl.Trajectory.FragmentTrajectories import distanceAhead, fragmentComparison, mainDragFit, \
    monteCarloRuns, offMainPath, offMainPathSigma
from wmpl.Trajectory.Tests.SyntheticTrajectory import JDT_REF, GravityDragMeteor, observeMeteor
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.Tests.FragmentSynthetic import T_END, T_SEP, separatedFragment, solvedMeteor


# Frame rate (frames per second) and speed of the straight solutions (m/s)
FPS = 25.0
SPEED = 20000.0

# Time of the last point of the synthetic main fragment (s)
T_MAIN_END = 3.4



def _solution(times, model_eci):
    """ Make a solution with the given points.

    Arguments:
        times: [ndarray] Times of the points from JDT_REF (s).
        model_eci: [ndarray] ECI positions of the points (m), one row each.

    Return:
        [SimpleNamespace] The solution, with the attributes fragmentComparison() uses, along the X axis.
    """

    obs = SimpleNamespace(JD_data=JDT_REF + times/86400, model_eci=np.array(model_eci), time_data=times, \
        ignore_list=np.zeros(len(times), dtype=int), ignore_station=False)

    return SimpleNamespace(observations=[obs], radiant_eci_mini=np.array([1.0, 0.0, 0.0]), \
        state_vect_mini=np.array([6.5e6, 0.0, 0.0]), orbit=None, uncertainties=None, v_init=SPEED, \
        rbeg_ele=1e5, rend_ele=5e4, rbeg_jd=obs.JD_data[0], jdt_ref=JDT_REF)



def _straightSolution(times):
    """ Make a solution which moves down the X axis at a constant speed.

    Arguments:
        times: [ndarray] Times of the points (s).

    Return:
        [SimpleNamespace] The solution.
    """

    return _solution(times, [[6.5e6 - SPEED*t, 0.0, 0.0] for t in times])



def _runs(solution, sigma_y, sigma_z):
    """ Make Monte Carlo runs of a solution, with lines parallel to it and scattered across it with the given
        standard deviations, which their sample covariance matches exactly.

    Arguments:
        solution: [SimpleNamespace] Solution from _solution().
        sigma_y: [float] Standard deviation of the runs along the Y axis (m).
        sigma_z: [float] Standard deviation of the runs along the Z axis (m).

    Return:
        [list] The 12 runs, with the attributes offMainPathSigma() uses.
    """

    # Uncorrelated signs with a zero mean, scaled to a unit sample variance
    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]*3)*np.sqrt(11/12)

    return [SimpleNamespace(state_vect_mini=solution.state_vect_mini + np.array([0.0, sigma_y*sign_y, \
        sigma_z*sign_z]), radiant_eci_mini=solution.radiant_eci_mini) for sign_y, sign_z in signs]



def _saveRuns(dir_path, name, solution, runs):
    """ Save the Monte Carlo runs of a solution where the solver saves them, with its results.

    Arguments:
        dir_path: [Path] Directory of the results.
        name: [str] File name of the solution.
        solution: [SimpleNamespace] Solution from _solution().
        runs: [list] Runs from _runs().
    """

    savePickle(SimpleNamespace(mc_traj_list=runs), str(dir_path/'Monte Carlo'), \
        name + '_mc_uncertainties.pickle')
    solution.uncertainties, solution.save_results = SimpleNamespace(), True
    solution.output_dir, solution.file_name = str(dir_path), name



def _offsetSolution(solution, axis, offset):
    """ Move a solution across its path.

    Arguments:
        solution: [SimpleNamespace] Solution from _solution().
        axis: [int] Index of the ECI axis to move it along.
        offset: [float] Distance to move it (m).
    """

    shift = np.zeros(3)
    shift[axis] = offset

    solution.observations[0].model_eci += shift
    solution.state_vect_mini = solution.state_vect_mini + shift



@functools.lru_cache(maxsize=None)
def _mainFragment():
    """ Simulate a fireball which slows down strongly, and solve it with only its points until T_MAIN_END
        (computed once).

    Return:
        (meteor, traj, drag_fit): [tuple] The truth, the solution and its drag fit.
    """

    meteor = GravityDragMeteor(20000.0, 120.0, 45.0, 300.0, 5.0, ht_beg=80000.0, air_rotation=True)
    meteor.t_vis_end = T_MAIN_END
    traj = observeMeteor(meteor, gravity_correction=True).run()

    return meteor, traj, mainDragFit(traj)



def _slowerFragment(times, deceleration):
    """ Make a fragment which follows the main one behind it.

    Arguments:
        times: [ndarray] Times of the points (s).
        deceleration: [float] Deceleration relative to the main fragment since the first point (m/s^2).

    Return:
        [SimpleNamespace] The solution.
    """

    meteor, _, _ = _mainFragment()
    behind = 100.0 + deceleration*(times - times[0])**2/2

    return _solution(times, meteor.eciAtTime(times) + behind[:, None]*meteor.radiant_eci)



def testAFragmentFallingBehindIsReportedBehind():
    """ Check that a fragment 100 m behind the main one which falls further behind is put behind it. """

    _, traj, drag_fit = _mainFragment()
    times = np.arange(2.0, 3.0, 1/FPS)
    first, last = distanceAhead(traj, _slowerFragment(times, 1000.0), drag_fit)

    # The solution of the main fragment is within some metres of the truth
    assert abs(first + 100.0) < 20.0
    assert abs(last + 100.0 + 500.0*(times[-1] - times[0])**2) < 20.0



def testAFragmentStoppedByTheAirIsReportedWhereItIs():
    """ Check the distances of a fragment integrated on its own, which ends almost 5 km behind the main one,
        as its lag grows much faster at the end.
    """

    meteor, flight = solvedMeteor()
    fragment = separatedFragment()
    times = np.arange(T_SEP + 0.1, T_END, 1/FPS)
    eci = fragment.eciAtTime(times - T_SEP)
    ahead = distanceAhead(flight.traj, _solution(times, eci), flight.drag_fit)

    truth = np.dot(eci - meteor.eciAtTime(times), -flight.traj.radiant_eci_mini)
    assert truth[-1] < -4500.0
    assert np.allclose(ahead, truth[[0, -1]], rtol=0, atol=20.0)



def testAFragmentWhichFollowsTheMainOneOverTheGroundIsOnItsPath():
    """ Check that a fragment which passes 1 s after the main one over the same places, which the Earth moved
        by more than 100 m across the path in the meantime, is not put off the path.
    """

    meteor, traj, drag_fit = _mainFragment()
    times = np.arange(2.0, 3.0, 1/FPS)

    # Turn the places of the main fragment with the Earth during 1 s
    angle = 2*np.pi/86164.09053
    rotation = np.array([[np.cos(angle), np.sin(angle), 0.0], [-np.sin(angle), np.cos(angle), 0.0], \
        [0.0, 0.0, 1.0]])
    fragment = _solution(times, meteor.eciAtTime(times - 1.0).dot(rotation))

    assert np.all(np.array(offMainPath(traj, fragment, drag_fit)) < 10.0)
    assert np.all(np.array(offMainPath(traj, fragment, None)) > 100.0)



def testAFragmentWithFewPoints():
    """ Check that a fragment with 4 points of two stations on two frames is put where it is. """

    _, traj, drag_fit = _mainFragment()
    first, last = distanceAhead(traj, _slowerFragment(np.array([2.5, 2.5, 2.6, 2.6]), 0.0), drag_fit)

    assert abs(first + 100.0) < 20.0
    assert abs(last + 100.0) < 20.0



def testPastTheEndOfTheMainFragmentItsDragIsFollowed():
    """ Check that a fragment seen after the main one, which slows down by 5 km/s in the meanwhile, is put
        where it is from the drag of the main one, and that the report says it is extrapolated.
    """

    meteor, traj, drag_fit = _mainFragment()
    times = np.arange(T_MAIN_END - 0.5, T_MAIN_END + 0.5, 1/FPS)
    fragment = _slowerFragment(times, 0.0)
    first, last = distanceAhead(traj, fragment, drag_fit)

    speeds = np.linalg.norm(meteor.velocityAtTime(times[[0, -1]]), axis=1)
    assert speeds[0] - speeds[1] > 5000.0

    assert abs(first + 100.0) < 20.0
    assert abs(last + 100.0) < 100.0

    report = fragmentComparison(traj, [(1, fragment)], drag_fit)
    match = re.search(r"Ahead of the main one : ([+-]\d+) m at the fragment's first point, ([+-]\d+) m at", \
        report)
    assert np.allclose([float(value) for value in match.groups()], [first, last], atol=0.51)
    assert re.search(r"seen 0\.\d\d s outside the main one, whose motion there is extrapolated", report)



def testTheReportOnlyNotesAnExtrapolatedMotion():
    """ Check that nothing is noted for a fragment seen at the same time as the main one. """

    _, traj, drag_fit = _mainFragment()
    fragment = _slowerFragment(np.arange(2.0, 3.0, 1/FPS), 0.0)

    assert "extrapolated" not in fragmentComparison(traj, [(1, fragment)], drag_fit)



def testWithoutTheMotionOfTheMainFragmentTheDistanceIsNotKnown():
    """ Check that the comparison does not make up a distance ahead of the main fragment without its drag fit,
        or at times which the fit does not reach.
    """

    _, traj, drag_fit = _mainFragment()
    fragment = _slowerFragment(np.arange(2.0, 3.0, 1/FPS), 0.0)

    report = fragmentComparison(traj, [(1, fragment)], None)
    assert "Ahead of the main one : not known at the fragment's first point, not known at its last" in report

    # Move the last points to when the main fragment had already reached the ground
    fragment.observations[0].JD_data[-5:] += 1000.0/86400
    first, last = distanceAhead(traj, fragment, drag_fit)
    assert np.isfinite(first) and np.isnan(last)



def testAMotionWhichCannotBeModelledIsReported(monkeypatch, capsys):
    """ Check that a drag fit which fails gives none and says why. """

    def failedFit(traj, **kwargs):
        raise ValueError("The drag model could not be fitted")

    monkeypatch.setattr(sys.modules['wmpl.Trajectory.FragmentTrajectories'], 'DragFit', failedFit)

    assert mainDragFit(None) is None
    assert "The drag model could not be fitted" in capsys.readouterr().out



def testAFragmentFarOffTheMainPathIsNoted():
    """ Check that the comparison notes a fragment further off the main path than any fragment of the main
        one in simulations, and not one closer to it.
    """

    t = np.arange(0, 2.0, 1/FPS)
    main = _straightSolution(t)

    reports = []
    for offset in (1000.0, 2000.0):

        later = t[t >= 1.0]
        fragment = _straightSolution(later)
        fragment.observations[0].model_eci[:, 1] += offset

        reports.append(fragmentComparison(main, [(1, fragment)], None))

    assert "off the main path, where no fragment" not in reports[0]
    assert "more than 1.5 km off the main path" in reports[1]



def testAFragmentOfStationsHardlyConvergingIsNoted():
    """ Check that the comparison gives the convergence angle of the stations of a fragment, and notes one
        below the least the trajectory correlator takes, and that the distance off the main path it gives is
        that of offMainPath().
    """

    t = np.arange(0, 2.0, 1/FPS)
    main = _straightSolution(t)
    main.best_conv_inter = SimpleNamespace(conv_angle=np.radians(40.0))

    reports = []
    for conv_angle in (2.0, 10.0):

        later = t[t >= 1.0]
        fragment = _straightSolution(later)
        fragment.observations[0].model_eci[:, 1] += 300.0
        fragment.best_conv_inter = SimpleNamespace(conv_angle=np.radians(conv_angle))

        reports.append(fragmentComparison(main, [(1, fragment)], None))

    assert "Convergence angle     : 2.0 deg (main fragment: 40.0 deg)" in reports[0]
    assert "the least the trajectory correlator of WMPL takes" in reports[0]
    assert "Convergence angle     : 10.0 deg" in reports[1]
    assert "the least the trajectory correlator" not in reports[1]

    assert np.allclose(offMainPath(main, fragment, None), 300.0)
    assert "Off the main path     : 300 m at the fragment's first point, 300 m at its last" in reports[1]



def testTheDistanceOffTheMainPathIsGivenInSigma():
    """ Check that the distance off the main path is given in units of the uncertainties of both paths in its
        direction, which the scatter of their Monte Carlo runs gives.
    """

    t = np.arange(0, 2.0, 1/FPS)
    main = _straightSolution(t)
    main_runs = _runs(main, 10.0, 100.0)

    # The same distance across the narrow side of the uncertainties and across the wide one
    sigmas = []
    for axis in (1, 2):

        later = t[t >= 1.0]
        fragment = _straightSolution(later)
        _offsetSolution(fragment, axis, 300.0)

        sigmas.append(offMainPathSigma(main, fragment, main_runs, _runs(fragment, 20.0, 200.0), None))

    assert np.allclose(sigmas[0], 300.0/np.hypot(10.0, 20.0))
    assert np.allclose(sigmas[1], 300.0/np.hypot(100.0, 200.0))

    # Without enough runs of either trajectory, or without any scatter, there is none
    assert offMainPathSigma(main, fragment, main_runs[:9], _runs(fragment, 20.0, 200.0), None) == (None, None)
    assert offMainPathSigma(main, fragment, main_runs, _runs(fragment, 20.0, 200.0)[:9], None) == (None, None)
    assert offMainPathSigma(main, fragment, _runs(main, 0.0, 0.0), _runs(fragment, 0.0, 0.0), None) \
        == (None, None)

    # Nor with a run parallel to the plane across the main path, which never crosses it
    frag_runs = _runs(fragment, 20.0, 200.0)
    frag_runs[0].radiant_eci_mini = np.array([0.0, 1.0, 0.0])
    assert offMainPathSigma(main, fragment, main_runs, frag_runs, None) == (None, None)



def testTheComparisonGivesTheDistanceOffTheMainPathInSigma(tmp_path):
    """ Check that the comparison gives the distance off the main path in sigma with the Monte Carlo runs the
        solver saved with the results of both trajectories, and without them only in metres.
    """

    t = np.arange(0, 2.0, 1/FPS)
    main = _straightSolution(t)

    later = t[t >= 1.0]
    fragment = _straightSolution(later)
    _offsetSolution(fragment, 1, 300.0)

    _saveRuns(tmp_path, 'main', main, _runs(main, 10.0, 100.0))
    _saveRuns(tmp_path, 'fragment', fragment, _runs(fragment, 20.0, 200.0))

    assert len(monteCarloRuns(main)) == 12
    assert "Off the main path     : 300 m at the fragment's first point (13.4 sigma), 300 m at its last " \
        "(13.4 sigma)" in fragmentComparison(main, [(1, fragment)], None)

    # The runs are not loaded if the results were not saved, or are not there
    main.save_results = False
    assert monteCarloRuns(main) == []
    assert "Off the main path     : 300 m at the fragment's first point, 300 m at its last\n" \
        in fragmentComparison(main, [(1, fragment)], None)

    main.save_results, main.file_name = True, 'other'
    assert monteCarloRuns(main) == []

    main.uncertainties = None
    assert monteCarloRuns(main) == []



def testAFragmentFarOffTheMainPathWithinItsUncertaintyIsPoorlyConstrained(tmp_path):
    """ Check that a fragment further off the main path than the limit is noted as poorly constrained when it
        is within 3 sigma of it, and as not from the main one when it is further.
    """

    t = np.arange(0, 2.0, 1/FPS)
    main = _straightSolution(t)
    _saveRuns(tmp_path, 'main', main, _runs(main, 10.0, 10.0))

    reports = []
    for sigma_y in (1000.0, 100.0):

        later = t[t >= 1.0]
        fragment = _straightSolution(later)
        _offsetSolution(fragment, 1, 2000.0)
        _saveRuns(tmp_path, 'fragment', fragment, _runs(fragment, sigma_y, 10.0))

        reports.append(fragmentComparison(main, [(1, fragment)], None))

    assert "but within 3 sigma: its trajectory is poorly constrained" in reports[0]
    assert "where no fragment of the main one" not in reports[0]
    assert "where no fragment of the main one" in reports[1]
    assert "but within 3 sigma" not in reports[1]
