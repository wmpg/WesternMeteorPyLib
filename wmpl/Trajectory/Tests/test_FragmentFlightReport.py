""" Tests of the flights of the additional fragments of ECSV files from their separation from the main one, on
    a synthetic fireball whose fragment is integrated independently.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_FragmentFlightReport.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import functools

import numpy as np

from wmpl.Trajectory.FragmentTrajectories import fragmentFlights, fragmentFlightReport, mainFlight
from wmpl.Utils.Tests.FragmentSynthetic import K_SEP, PICK_DRIFT, T_SEP, SeparatedFragment, \
    observeFragment, separatedFragment, solvedMeteor


# Stations which see the fragment, close to each other so they hardly converge
CLOSE_STATIONS = [('A', 45.6, 14.6, 200.0, 0.35, 1.0), ('D', 45.61, 14.62, 300.0, 0.4, 0.95)]



@functools.lru_cache(maxsize=None)
def _flights():
    """ Fit the flight of the fragment seen by two close stations (computed once).

    Return:
        (meteor, flight, fits): [tuple] The main body, the flights from its trajectory, and the fits.
    """

    meteor, flight = solvedMeteor()
    fragment_obs = observeFragment(separatedFragment(), stations=CLOSE_STATIONS)

    return meteor, flight, fragmentFlights(flight, [(1, fragment_obs)])



def testTheFragmentOfTwoCloseStationsIsRecovered():
    """ Check that the height of separation and the ballistic coefficient are within the 95 % intervals. """

    meteor, flight, fits = _flights()
    summary = fits[1].summary()

    ht_sep = flight.heightAt(meteor.eciAtTime(T_SEP))[0]
    assert summary['ht_sep'][0] <= ht_sep <= summary['ht_sep'][-1]
    assert summary['k_sep'][0] <= K_SEP <= summary['k_sep'][-1]



def testTheReport():
    """ Check that the report gives the values of every fragment, without notes for one which fits. """

    _, _, fits = _flights()
    report = fragmentFlightReport(fits)

    assert "Fragment 1" in report
    assert "{:#.4g} (".format(fits[1].summary()['ht_sep'][2]/1000) in report
    assert "NOTE" not in report
    assert max([len(line) for line in report.split("\n")]) <= 110



def testTheReportSaysTheAblationCoefficient():
    """ Check that the report gives the ablation coefficient the flights assume, the default one and another
        one, with which the fragment loses more mass before its last point.
    """

    _, flight, fits = _flights()
    assert "an ablation coefficient of 0.005 s^2/km^2" in fragmentFlightReport(fits)

    fragment_obs = observeFragment(separatedFragment(), stations=CLOSE_STATIONS)
    fits_ablated = fragmentFlights(mainFlight(flight.traj, sigma=0.02e-6), [(1, fragment_obs)])
    assert "an ablation coefficient of 0.02 s^2/km^2" in fragmentFlightReport(fits_ablated)

    # Take the fraction of the mass left at the last point
    left, left_ablated = [fit.summary()['mass_last'][2]/fit.summary()['mass_sep'][2] \
        for fit in (fits[1], fits_ablated[1])]
    assert left_ablated < left



def testTheReportSaysTheDriftOfThePicks():
    """ Check that the report gives the errors of the points, with the drift of the picks if the ones of the
        main body have it.
    """

    _, _, fits = _flights()
    assert "Errors of the points" in fragmentFlightReport(fits)
    assert "of drift over" not in fragmentFlightReport(fits)

    _, flight = solvedMeteor(PICK_DRIFT)
    fragment_obs = observeFragment(separatedFragment(), stations=CLOSE_STATIONS, drift=PICK_DRIFT)
    fits_drift = fragmentFlights(flight, [(1, fragment_obs)])
    drift_std = np.median(fits_drift[1].drift_std)
    assert "{:.0f} m of drift over {:g} s".format(drift_std, flight.drift_time) \
        in fragmentFlightReport(fits_drift)



def testAFragmentWhichDoesNotFitIsNoted():
    """ Check that a fragment whose points are far off any flight from the main one is noted. """

    _, _, fits = _flights()
    fit = copy.copy(fits[1])
    fit.chi2 = fit.chi2 + 100.0*fit.n_points

    assert "does not move as one body" in fragmentFlightReport({1: fit})



def testAFragmentWhichBreaksUpAgainIsNoted():
    """ Check that a fragment which breaks up again while it is seen is noted, as its ballistic coefficient is
        wrong then, with picks whose drift hides most of its distance to the best flight.
    """

    # Double its ballistic coefficient in the middle of its track
    meteor, flight = solvedMeteor(PICK_DRIFT)
    fragment = SeparatedFragment(meteor, T_SEP, K_SEP, break_up=(3.6, 2.0))
    fragment_obs = observeFragment(fragment, stations=CLOSE_STATIONS, drift=PICK_DRIFT)
    fits = fragmentFlights(flight, [(1, fragment_obs)])
    summary = fits[1].summary()

    assert not (summary['k_sep'][0] <= K_SEP <= summary['k_sep'][-1])
    assert summary['chi2'] < 4.0*fits[1].n_points

    report = fragmentFlightReport(fits)
    assert "does not move as one body" in report
    assert "use its separation height, ballistic coefficient and mass" in report
    assert max([len(line) for line in report.split("\n")]) <= 110



def testAFragmentSeenAsEarlyAsTheMainOneIsReported():
    """ Check the report of a fragment without a flight, and that no report is given without fragments. """

    assert "Seen as early as the main fragment" in fragmentFlightReport({2: None})
    assert "Assumed" not in fragmentFlightReport({2: None})
    assert fragmentFlightReport({}) == ""
    assert fragmentFlights(None, []) == {}



def testAMainFragmentWithFixedStationsGivesNoFlights(monkeypatch, capsys):
    """ Check that a solution which cannot be flown from is reported instead of raising an error, also when
        its motion could not be modelled.
    """

    _, flight, _ = _flights()
    traj = copy.copy(flight.traj)
    traj.orbit_los_success = False

    assert mainFlight(traj) is None
    assert "with fixed stations" in capsys.readouterr().out

    monkeypatch.setattr('wmpl.Trajectory.FragmentTrajectories.mainDragFit', lambda traj: None)
    assert mainFlight(flight.traj) is None



def testAFragmentWithoutATrajectoryIsFlownToItsProjections():
    """ Check that the lines of sight of a fragment without a trajectory give the same flight as those of a
        solved one, and that a solved one is not taken twice.
    """

    _, flight, fits = _flights()
    fragment_obs = observeFragment(separatedFragment(), stations=CLOSE_STATIONS)
    projections = [{'fragment': 1, 'station_id': str(obs.station_id), 'jd': obs.JD_data, \
        'stat': obs.stat_eci_los, 'los': obs.meas_eci_los} for obs in fragment_obs.observations]

    unsolved = fragmentFlights(flight, [], projections=projections)
    solved = fragmentFlights(flight, [(1, fragment_obs)], projections=projections)

    assert np.allclose(unsolved[1].summary()['k_sep'], fits[1].summary()['k_sep'])
    assert solved[1].n_points == fits[1].n_points



def testTheReportGivesTheValuesAtTheFlares():
    """ Check the flare at which the fragment separated fits, and the ones much higher and lower do not, each
        one between the heights of its points.
    """

    meteor, flight, fits = _flights()

    ht_sep = flight.heightAt(meteor.eciAtTime(T_SEP))[0]
    flares = [{'number': number, 'ht': ht} for number, ht in [(1, ht_sep + 20000.0), (2, ht_sep + 100.0), \
        (2, ht_sep - 100.0), (3, 30000.0)]]
    lines = fragmentFlightReport(fits, flares=flares).split("\n")

    at_flares = [line for line in lines if " km: " in line]
    assert len(at_flares) == 3
    assert "does not fit" in at_flares[0]
    assert "{:.2f} - {:.2f} km: dchi2".format(ht_sep/1000 + 0.1, ht_sep/1000 - 0.1) in at_flares[1]
    assert float(at_flares[1].split("dchi2 ")[1].split(",")[0]) < 4.0
    assert "outside the heights" in at_flares[2]
