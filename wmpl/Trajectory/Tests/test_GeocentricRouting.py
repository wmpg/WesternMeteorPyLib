""" Tests of the checks of the geocentric solution: the split of the residuals along and across the motion,
    the physical bounds of a fit, the stations kept by the rejection, the fit without timing offsets, and
    the decision whether an object goes to the geocentric or to the normal pipeline.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricRouting.py -v
"""

from __future__ import print_function, division, absolute_import

import pickle

import numpy as np

from wmpl.Trajectory.GeocentricTrajectory import EXTRAPOLATION_MAX_LENGTH, GeocentricFit, \
    GeocentricTrajectory, extrapolationUncertain, losComponents, observedTimes, routingDecision, \
    stateQuantities
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, observeReentry
from wmpl.Utils.Tests.OptionalModules import requires_rebound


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



@requires_rebound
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



@requires_rebound
def testMonteCarloRunsEndAtTheirOwnLastMeasurement():
    """ The last observed point of each Monte Carlo run is at its own last measurement, with its own fitted
        timing offsets, not at the one of the nominal solution.
    """

    geo_traj = solvedTrajectory(mc_runs=3, density_shape_mc=False, drag_models=['constant'], \
        find_apogee=False, find_encounters=False, find_survival=False).run()
    t_nominal = geo_traj.observedTimeRange()[1]

    differences = []
    for res in geo_traj.mc_results:
        t_own = observedTimes(geo_traj.measurements, res['offsets'])[1]
        t_last = (res['last']['jd'] - geo_traj.measurements.jd_ref)*86400.0
        assert abs(t_last - t_own) < 1e-4
        differences.append(abs(t_own - t_nominal))

    # The runs move the last measurement by their own timing offsets
    assert max(differences) > 5e-4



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



def routedTrajectory(speed_first, speed_entry, speed_lower=None, length=100.0, bound_fraction=None, \
    bound_fraction_upper=None, consistent=True, descent=None):
    """ A solved trajectory with the given speeds at the first observed point at 80 km and at the entry
        interface, for the routing.

    Arguments:
        speed_first: [float] Speed at the first observed point (km/s).
        speed_entry: [float] Speed at the entry interface, the upper bound with K held (km/s), or None if the
            propagation diverged.

    Keyword arguments:
        speed_lower: [float] The lower bound of the speed at the entry interface, without the drag above the
            first observed point (km/s). None by default, in which case it is speed_entry.
        length: [float] Length of the extrapolation (km). 100 by default.
        bound_fraction: [float] Fraction of the Monte Carlo runs bound at the first observed point and at the
            entry interface under the lower bound, None without them.
        bound_fraction_upper: [float] Fraction of the runs bound at the entry interface under the upper bound.
            None by default, in which case it is bound_fraction.
        consistent: [bool] The fit agrees with the straight-line solution. True by default.
        descent: [float] The downward speed at the first observed point divided by the horizontal one. None
            by default, in which case the downward speed is 1 km/s.

    Return:
        [GeocentricTrajectory] The trajectory with its nominal solution.
    """

    geo_traj = GeocentricTrajectory(None, verbose=False)

    def _state(speed, height, descent=None):
        if descent is None:
            descent = 1.0/speed
        pos = np.array([6378.137 + height, 0.0, 0.0])
        return stateQuantities(pos, np.array([-descent, 1.0, 0.0])*speed/np.sqrt(1 + descent**2), JD_TEST)

    entry, lower = None, None
    if speed_entry is not None:
        entry = _state(speed_entry, 122.0)
        lower = _state(speed_lower if speed_lower is not None else speed_entry, 122.0)

    geo_traj.nominal = {'first': _state(speed_first, 80.0, descent), 'entry': entry, 'entry_upper': entry, \
        'entry_lower': lower, 'entry_status': 'ok' if entry is not None else 'diverged', \
        'extrapolation': {'length': length, 'duration': 10.0, 'drag_dv': 0.05}}

    if bound_fraction is not None:
        geo_traj.unbound_fraction = 1.0 - bound_fraction
        geo_traj.unbound_fraction_first = 1.0 - bound_fraction
        geo_traj.unbound_fraction_upper = 1.0 - (bound_fraction_upper if bound_fraction_upper is not None \
            else bound_fraction)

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
    assert bound['geocentric'] and bound['geocentric_upper']
    assert bound['flag'] == "heliocentric solution possible: 20% of MC runs unbound under the upper speed " \
        "bound"

    # Bound at the first point, but most runs unbound at the entry interface
    likely = routedTrajectory(10.9, 11.2, bound_fraction=0.1)
    assert not likely['geocentric']
    assert likely['flag'] == "geocentric solution possible: 10% of MC runs bound"

    # Without Monte Carlo runs the nominal solution decides
    assert routedTrajectory(10.5, 10.6)['geocentric']
    assert not routedTrajectory(10.9, 11.2)['geocentric']

    # A diverged propagation counts as unbound at the entry interface under the upper bound, while the lower
    #   bound keeps the energy of the first observed point
    diverged = routedTrajectory(10.5, None)
    assert diverged['geocentric'] and (not diverged['geocentric_upper'])
    assert diverged['reason'].endswith("(the propagation back to it diverged)")
    assert not routedTrajectory(11.5, None)['geocentric']

    # A decaying satellite with a long extrapolation, whose orbit at the entry interface is uncertain
    satellite = routedTrajectory(7.5, 11.5, length=2*EXTRAPOLATION_MAX_LENGTH, bound_fraction=0.3)
    assert satellite['geocentric'] and ("long extrapolation" in satellite['reason'])

    # A decaying satellite whose orbit at the first observed point stays below the entry interface, whose
    #   extrapolation with K held came out unbound at the entry interface
    low = routedTrajectory(7.6, 11.5, bound_fraction=1.0, bound_fraction_upper=0.0, descent=0.01)
    assert low['geocentric'] and low['geocentric_upper']
    assert low['reason'].endswith("(the orbit there stays below the entry interface)")

    # A fit which departs from the straight line
    departed = routedTrajectory(10.5, 10.6, bound_fraction=1.0, consistent=False)
    assert (not departed['geocentric']) and ("departs from the straight-line" in departed['reason'])



def testRoutingOnTheLowerSpeedBound():
    """ A near-escape object which is bound at the entry interface under the lower bound of the speed there
        (no drag above the first observed point) and unbound under the upper bound (K held at the first
        observed point) goes to the geocentric pipeline, with the decision of the upper bound reported.
    """

    # The escape speed at 122 km is about 11.07 km/s
    split = routedTrajectory(10.95, 11.10, speed_lower=11.05, bound_fraction=1.0, bound_fraction_upper=0.2)
    assert split['geocentric'] and (not split['geocentric_upper'])
    assert split['reason'] == "bound under the lower speed bound, unbound under the upper bound at the " \
        "entry interface"
    assert split['flag'] == "heliocentric solution possible: 80% of MC runs unbound under the upper speed " \
        "bound"
    assert (split['bound_fraction_entry'] == 1.0) and (abs(split['bound_fraction_entry_upper'] - 0.2) < 1e-9)

    # The same without Monte Carlo runs
    nominal = routedTrajectory(10.95, 11.10, speed_lower=11.05)
    assert nominal['geocentric'] and (not nominal['geocentric_upper'])

    # Unbound under both bounds
    assert not routedTrajectory(10.95, 11.20, speed_lower=11.10)['geocentric']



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



def testOlderPickleGetsTheNewAttributes():
    """ A solution pickled by an older version, without the attributes added since, loads with their
        defaults.
    """

    geo_traj = GeocentricTrajectory(None, verbose=False)
    for name in ['survival', 'entry_bound', 'entry_systematic', 'unbound_fraction_upper']:
        del geo_traj.__dict__[name]

    loaded = pickle.loads(pickle.dumps(geo_traj))
    assert (loaded.survival is None) and (loaded.entry_bound == 'upper') and (loaded.entry_systematic is None)
    assert loaded.unbound_fraction_upper is None
