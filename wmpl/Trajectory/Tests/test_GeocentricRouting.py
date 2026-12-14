""" Tests of the checks of the geocentric solution: the split of the residuals along and across the motion,
    the physical bounds of a fit, the stations kept by the rejection, the fit without timing offsets, and
    the decision whether an object goes to the geocentric or to the normal pipeline.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricRouting.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np

from wmpl.Trajectory.GeocentricTrajectory import EXTRAPOLATION_MAX_LENGTH, GeocentricFit, \
    GeocentricTrajectory, extrapolationUncertain, losComponents, routingDecision, stateQuantities
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, observeReentry


# Julian date of the tests
JD_TEST = 2460600.25



def testResidualsSplitAlongAndAcrossTheMotion():
    """ A model position ahead of the measured one along the motion gives a residual along the motion only,
        and one beside it a residual across the motion only.
    """

    stat_pos = np.array([[6400.0, 0.0, 0.0]])
    meas_dir = np.array([[0.0, 0.0, 1.0]])
    model_vel = np.array([[0.0, 10.0, 0.0]])

    # 100 km away along the line of sight, moved 0.1 km along the motion and then across it
    ahead = losComponents(stat_pos + np.array([[0.0, 0.1, 100.0]]), model_vel, stat_pos, meas_dir)
    beside = losComponents(stat_pos + np.array([[0.1, 0.0, 100.0]]), model_vel, stat_pos, meas_dir)

    assert ahead[0, 0] > 0.9e-3
    assert abs(ahead[0, 1]) < 1e-6
    assert abs(beside[0, 0]) < 1e-6
    assert abs(beside[0, 1]) > 0.9e-3



def solvedTrajectory(**kwargs):
    """ A synthetic re-entry solved by the straight line.

    Keyword arguments:
        kwargs: Passed to GeocentricTrajectory.

    Return:
        [GeocentricTrajectory] The solver, not run.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    traj, _, _ = observeReentry(reentry, 3, 2)
    traj.run()

    return GeocentricTrajectory(traj, verbose=False, **kwargs)



def testFitWithoutTimingOffsets():
    """ All drag models are fitted with the timing offsets held, and a tight clock prior keeps the fitted
        offsets close to zero.
    """

    held = solvedTrajectory(mc_runs=0, find_apogee=False, fit_offsets=False).run()
    assert set(held.models) == {'constant', 'two_values', 'along_track', 'along_track_linear'}
    assert np.all(held.fit.unpack(held.fit.params)[3] == 0)
    assert held.nominal['entry'] is not None

    tight = solvedTrajectory(mc_runs=0, find_apogee=False, drag_models=['constant'], clock_sigma=1e-4).run()
    assert np.max(np.abs(tight.fit.unpack(tight.fit.params)[3])) < 1e-3



def testUnphysicalFitIsRejected():
    """ A fitted state with a speed or height outside the physical bounds is reported as not physical. """

    geo_traj = solvedTrajectory()
    geo_traj.measurements = geo_traj.makeMeasurements([])
    pos, vel = geo_traj.initialState()
    fit = GeocentricFit(geo_traj.measurements, None)
    n_offsets = len(geo_traj.measurements.stations) - 1

    def _params(pos, vel):
        return np.concatenate([pos, vel, [-2.0], np.zeros(n_offsets)])

    assert fit.unphysical(_params(pos, vel)) is None
    assert "speed" in fit.unphysical(_params(pos, 5*vel))
    assert "height" in fit.unphysical(_params(2*pos, vel))
    assert "finite" in fit.unphysical(_params(pos, np.nan*vel))



class StubMeasurements(object):
    def __init__(self, time_ranges):
        """ Measurements with only the times of the stations, for the station rejection. """

        self.stations = [{'station_id': 'S{:d}'.format(i), 'times': np.linspace(t_beg, t_end, 10)} \
            for i, (t_beg, t_end) in enumerate(time_ranges)]



    def timeRange(self):
        """ Earliest and latest time. """

        times = np.concatenate([stat['times'] for stat in self.stations])

        return np.min(times), np.max(times)



class StubFit(object):
    def __init__(self, rms_arcsec):
        """ A fit with the given RMS residuals of the stations. """

        self.params = None
        self.rms = np.radians(np.array(rms_arcsec)/3600)



    def stationResidualsRMS(self, params):
        """ RMS residuals (rad). """

        return self.rms



def testStationsCarryingTheTrackAreKept():
    """ A station with large residuals is rejected, unless without it the beginning or the end of the track
        would not be seen.
    """

    geo_traj = GeocentricTrajectory(None, verbose=False)
    geo_traj.fit = StubFit([300.0, 50.0, 60.0, 55.0])

    # The bad station sees the middle of the track
    geo_traj.measurements = StubMeasurements([(20.0, 50.0), (0.0, 60.0), (5.0, 100.0), (0.0, 100.0)])
    assert geo_traj.badStations() == ['S0']

    # The bad station alone sees the first half of the track
    geo_traj.measurements = StubMeasurements([(0.0, 60.0), (50.0, 100.0), (55.0, 100.0), (60.0, 100.0)])
    assert geo_traj.badStations() == []



def routedTrajectory(speed_first, speed_entry, length=100.0, bound_fraction=None, consistent=True):
    """ A solved trajectory with the given speeds at the first observed point at 80 km and at the entry
        interface, for the routing.

    Arguments:
        speed_first: [float] Speed at the first observed point (km/s).
        speed_entry: [float] Speed at the entry interface (km/s), or None if the propagation diverged.

    Keyword arguments:
        length: [float] Length of the extrapolation (km). 100 by default.
        bound_fraction: [float] Fraction of the Monte Carlo runs bound at both points, None without them.
        consistent: [bool] The fit agrees with the straight-line solution. True by default.

    Return:
        [GeocentricTrajectory] The trajectory with its nominal solution.
    """

    geo_traj = GeocentricTrajectory(None, verbose=False)

    def _state(speed, height):
        pos = np.array([6378.137 + height, 0.0, 0.0])
        return stateQuantities(pos, np.array([-1.0, speed, 0.0])*speed/np.sqrt(1 + speed**2), JD_TEST)

    entry = _state(speed_entry, 122.0) if speed_entry is not None else None
    geo_traj.nominal = {'first': _state(speed_first, 80.0), 'entry': entry, \
        'entry_status': 'ok' if entry is not None else 'diverged', \
        'extrapolation': {'length': length, 'duration': 10.0, 'drag_dv': 0.05}}

    if bound_fraction is not None:
        geo_traj.unbound_fraction = 1.0 - bound_fraction
        geo_traj.unbound_fraction_first = 1.0 - bound_fraction

    geo_traj.straight_check = {'consistent': consistent, 'v_avg_fit': speed_first, \
        'v_avg_straight': speed_first if consistent else 0.5*speed_first}

    return routingDecision(geo_traj)



def testRoutingByTheGeocentricSolution():
    """ An object unbound at the first observed point goes to the normal pipeline, one bound there goes by
        the Monte Carlo runs at the entry interface, one with a long extrapolation is taken as bound, and a
        fit which departs from the straight line is not trusted.
    """

    # Unbound at the first observed point (the escape speed at 80 km is about 11.07 km/s)
    unbound = routedTrajectory(11.5, 11.6)
    assert (not unbound['geocentric']) and (unbound['reason'] == "unbound at the first observed point")
    assert unbound['flag'] is None

    # Bound, most Monte Carlo runs bound at the entry interface
    bound = routedTrajectory(10.5, 10.6, bound_fraction=0.8)
    assert bound['geocentric']
    assert bound['flag'] == "heliocentric solution possible: 20% of MC runs unbound"

    # Bound at the first point, but most runs unbound at the entry interface
    likely = routedTrajectory(10.9, 11.2, bound_fraction=0.1)
    assert not likely['geocentric']
    assert likely['flag'] == "geocentric solution possible: 10% of MC runs bound"

    # Without Monte Carlo runs the nominal solution decides
    assert routedTrajectory(10.5, 10.6)['geocentric']
    assert not routedTrajectory(10.9, 11.2)['geocentric']

    # A diverged propagation counts as unbound at the entry interface
    assert not routedTrajectory(10.5, None)['geocentric']

    # A decaying satellite with a long extrapolation, whose orbit at the entry interface is uncertain
    satellite = routedTrajectory(7.5, 11.5, length=2*EXTRAPOLATION_MAX_LENGTH, bound_fraction=0.3)
    assert satellite['geocentric'] and ("long extrapolation" in satellite['reason'])

    # A fit which departs from the straight line
    departed = routedTrajectory(10.5, 10.6, bound_fraction=1.0, consistent=False)
    assert (not departed['geocentric']) and ("departs from the straight-line" in departed['reason'])



def testExtrapolationIsFlaggedAsUncertain():
    """ The orbit at the entry interface is flagged as uncertain for a long extrapolation, a large speed
        taken off by the drag, a large Monte Carlo spread or a diverged propagation, and not otherwise.
    """

    nominal = {'entry_status': 'ok', 'extrapolation': {'length': 100.0, 'duration': 10.0, 'drag_dv': 0.01}}
    assert extrapolationUncertain(nominal, {'entry': {'speed': 0.01}}) == []

    nominal['extrapolation']['length'] = 2*EXTRAPOLATION_MAX_LENGTH
    assert len(extrapolationUncertain(nominal, {})) == 1

    nominal['extrapolation']['drag_dv'] = 0.5
    assert len(extrapolationUncertain(nominal, {'entry': {'speed': 0.2}})) == 3

    assert len(extrapolationUncertain({'entry_status': 'diverged', 'extrapolation': None}, {})) == 1
