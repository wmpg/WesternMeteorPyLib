""" Tests of the interpretation of objects bound to the Earth: the survival test of the previous perigee
    passage, the classes of the orbits, the rules which label an object, the flags and the report, on
    synthetic paths and on synthetic objects observed by stations and solved.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricInterpretation.py -v
"""

from __future__ import print_function, division, absolute_import

import types

import numpy as np

from wmpl.Rebound.GeocentricRebound import BallisticCoeffModel, GeocentricPropagator
from wmpl.Trajectory.GeocentricTrajectory import FLAG_TITLES, MC_RUNS_DENSITY, SURVIVAL_MIN_HT, \
    GeocentricTrajectory, apogeeClass, boundDecisions, boundState, captureState, classifySolution, \
    flagState, interpretSolution, lowerBoundUsed, matchedRuns, previousPerigee, stateQuantities
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, entryOnOrbit, makeDecay, \
    makeInterpretationCase, observeReentry, propagatorFit
from wmpl.Utils.Tests.OptionalModules import requires_rebound


# Julian date of the tests
JD_TEST = 2460600.25



@requires_rebound
def testDecayingOrbitsSurviveThePreviousPerigee():
    """ A decaying low orbit and a decaying transfer orbit passed their previous perigee at about 110 km, so
        they survived it, while a meteor at 10.6 km/s whose orbit goes deep into the Earth did not.
    """

    fit = propagatorFit(JD_TEST)

    for apogee_ht, orbit_class in [(200.0, 'LEO'), (36000.0, 'HEO/GTO')]:
        pos, vel = entryOnOrbit(apogee_ht, 110.0, JD_TEST)
        survival = previousPerigee(fit, 0.0, pos, vel)

        assert survival['survived'] and (survival['end_reason'] == 'atmosphere')
        assert 90.0 < survival['min_ht'] < 130.0
        assert apogeeClass(stateQuantities(pos, vel, JD_TEST)) == orbit_class

    # A steep meteor below the escape speed
    reentry = GeocentricReentry(20.0, 30.0, 90.0, 45.0, 10.6, 0.02)
    survival = previousPerigee(fit, 0.0, reentry.pos_entry, reentry.vel_entry)
    assert (survival['survived'] is False) and (survival['min_ht'] < -1000.0)
    assert not survival['lunar_close']



def classified(first, entry, survival, encounter=None, geocentric=True, length=100.0):
    """ Classify a made-up solution, with a short extrapolation by default. """

    extrapolation = {'length': length, 'drag_dv': 0.5, 'duration': 10.0}
    solution = {'first': first, 'entry': entry, 'survival': survival, 'encounter': encounter, \
        'apogee': None, 'extrapolation': extrapolation, 'coeffs': [0.01]}

    return classifySolution(solution, geocentric)



def testRulesOfTheInterpretation():
    """ A LEO orbit which did not survive its previous perigee is a possible controlled deorbit, a MEO one an
        artificial object with a MEO-like orbit, a high one is physically inconsistent, one which survived
        with the apogee inside the orbit of the Moon is an artificial re-entry and beyond it a possible
        natural capture, a path back to the Moon is lunar ejecta, and a solution which is not geocentric is
        a heliocentric meteor.
    """

    def _state(apogee_ht, perigee_ht):
        return stateQuantities(*entryOnOrbit(apogee_ht, perigee_ht, JD_TEST), JD_TEST)

    def _survival(min_ht, end_reason='atmosphere', lunar_close=False, moon_hill=None):
        if moon_hill is None:
            moon_hill = 2.0 if lunar_close else 10.0
        return {'end_reason': end_reason, 'survived': None if min_ht is None else min_ht >= SURVIVAL_MIN_HT, \
            'min_ht': min_ht, 'perigee_change': 1.0, 'lunar_close': lunar_close, 'moon_lunar_hill': moon_hill}

    leo = _state(400.0, 50.0)
    assert classified(leo, leo, _survival(50.0))['class'] == 'artificial_deorbit'

    # A medium orbit is too slow for a meteor with an underestimated speed
    meo = _state(15000.0, -3000.0)
    result = classified(meo, meo, _survival(-3000.0))
    assert (result['class'] == 'artificial_meo') and result['criteria']['artificial_reentry']
    assert not result['criteria']['controlled_deorbit']

    high = _state(80000.0, -4000.0)
    result = classified(high, high, _survival(-4000.0))
    assert result['class'] == 'inconsistent'
    assert result['criteria']['inconsistent'] and result['criteria']['previous_perigee_failed']

    # The same orbit with a close lunar encounter on the way back is not inconsistent
    assert classified(high, high, _survival(-4000.0, lunar_close=True))['class'] == 'lunar_ejecta'

    gto = _state(36000.0, 100.0)
    assert classified(gto, gto, _survival(105.0))['class'] == 'artificial_reentry'

    far = _state(900000.0, 50.0)
    result = classified(far, far, _survival(1000.0))
    assert (result['class'] == 'natural_capture') and result['criteria']['viable_candidate']

    assert classified(far, far, _survival(None, end_reason='moon'))['class'] == 'lunar_ejecta'
    assert classified(far, far, _survival(None, end_reason='left_hill'))['class'] == 'natural_capture'

    # A close encounter within a lunar Hill radius after the arrival from beyond three Hill radii of the
    #   Earth makes it lunar ejecta, a wider one is part of a capture
    arrived = _survival(None, end_reason='left_hill', lunar_close=True, moon_hill=0.5)
    assert classified(far, far, arrived)['class'] == 'lunar_ejecta'
    arrived = _survival(None, end_reason='left_hill', lunar_close=True, moon_hill=2.0)
    assert classified(far, far, arrived)['class'] == 'natural_capture'

    # The same on the longer path back: the last close encounter is more recent than the time the object was
    #   last unbound, or older than it
    encounter = {'intersects': False, 'close': True, 'min_lunar_hill': 0.5, 'days_before_entry': 10.0, \
        'earlier_unbound': True, 'earlier_unbound_days': 50.0}
    assert classified(far, far, _survival(1000.0), encounter=encounter)['class'] == 'lunar_ejecta'
    encounter['days_before_entry'] = 60.0
    assert classified(far, far, _survival(1000.0), encounter=encounter)['class'] == 'natural_capture'

    # The capture criterion on the state of the bound the path back is from: the apogee of the fitted state is
    #   beyond three Earth Hill radii, the one of the lower bound within them
    beyond = _state(6000000.0, 50.0)
    solution = {'first': far, 'entry': beyond, 'entry_upper': beyond, 'entry_lower': far, \
        'survival': _survival(1000.0), 'apogee': None, 'apogee_upper': None, 'apogee_lower': None, \
        'extrapolation': {'length': 100.0, 'drag_dv': 0.5, 'duration': 10.0}, 'coeffs': [0.01], \
        'encounter': {'intersects': False, 'close': False, 'min_lunar_hill': 5.0, 'days_before_entry': 10.0, \
        'earlier_unbound': True, 'earlier_unbound_days': 50.0, 'bound': 'lower'}}
    result = classifySolution(solution, True)
    assert result['criteria']['temporary_capture'] and (result['class'] == 'natural_capture')
    assert captureState(solution, solution['encounter'])[0] is far
    solution['encounter']['bound'] = 'upper'
    assert not classifySolution(solution, True)['criteria']['temporary_capture']
    assert captureState(solution, solution['encounter'])[0] is beyond

    # The survival test from the lower bound is interpreted with the orbit of the lower bound: survived with
    #   the apogee inside the orbit of the Moon is an artificial re-entry, whatever the apogee of the fitted
    #   state
    inside = _state(200000.0, 50.0)
    survival = _survival(1000.0)
    survival['bound'] = 'lower'
    solution = {'first': inside, 'entry': far, 'entry_upper': far, 'entry_lower': inside, \
        'survival': survival, 'encounter': None, 'apogee': None, \
        'extrapolation': {'length': 100.0, 'drag_dv': 0.5, 'duration': 10.0}, 'coeffs': [0.01]}
    assert classifySolution(solution, True)['class'] == 'artificial_reentry'
    survival['bound'] = 'upper'
    assert classifySolution(solution, True)['class'] == 'natural_capture'

    # The approach on the path of the survival test is compared with the last unbound time of the path of the
    #   same bound of the speed
    survival = _survival(1000.0, lunar_close=True, moon_hill=0.5)
    survival['moon_days'] = 20.0
    survival['bound'] = 'upper'
    encounter = {'intersects': False, 'close': False, 'min_lunar_hill': 5.0, 'days_before_entry': 20.0, \
        'earlier_unbound': True, 'earlier_unbound_days': 30.0, 'bound': 'lower', \
        'unbound_days': {'upper': 15.0, 'lower': 30.0}}
    assert classified(far, far, survival, encounter=encounter)['class'] != 'lunar_ejecta'
    survival['bound'] = 'lower'
    assert classified(far, far, survival, encounter=encounter)['class'] == 'lunar_ejecta'

    # The same when the approach within a lunar Hill radius is on the path of the survival test
    survival = _survival(1000.0, lunar_close=True, moon_hill=0.5)
    survival['moon_days'] = 60.0
    assert classified(far, far, survival, encounter=encounter)['class'] == 'natural_capture'
    survival['moon_days'] = 10.0
    assert classified(far, far, survival, encounter=encounter)['class'] == 'lunar_ejecta'
    assert classified(leo, leo, _survival(50.0), geocentric=False)['class'] == 'heliocentric'

    # A path back from a state at the entry interface extrapolated over a long grazing path is not used, so
    #   a decaying satellite whose extrapolation passes the Moon is still an artificial re-entry
    encounter = {'intersects': True, 'close': True, 'earlier_unbound': True}
    result = classified(leo, far, _survival(None, end_reason='moon'), encounter=encounter, length=5000.0)
    assert result['class'] == 'artificial_reentry'
    assert not (result['criteria']['close_lunar_encounter'] or result['criteria']['intersects_moon'])



def testFlagStatesFromTheMonteCarloFraction():
    """ A flag applies when at least 90% of the runs meet its criterion, does not apply at 10% or less, and
        is undetermined in between.
    """

    assert flagState(1.0) == 'applies'
    assert flagState(0.9) == 'applies'
    assert flagState(0.5) == 'undetermined'
    assert flagState(0.1) == 'does not apply'
    assert flagState(0.0) == 'does not apply'



def testClassUnderBothSpeedBounds():
    """ An object bound under the lower bound of the speed at the entry interface and unbound under the upper
        bound is classified from the lower bound, and is a heliocentric meteor under the upper bound, so the
        two decide differently. A physically inconsistent bound orbit under the lower bound says the same as
        the upper bound, a heliocentric meteor. A flag is undetermined when the two bounds decide it
        differently.
    """

    def _survival(min_ht):
        return {'end_reason': 'atmosphere', 'survived': min_ht >= SURVIVAL_MIN_HT, 'min_ht': min_ht, \
            'perigee_change': 1.0, 'lunar_close': False, 'moon_lunar_hill': 10.0}

    def _solution(apogee_ht, perigee_ht, min_ht, factor=1.05):
        pos, vel = entryOnOrbit(apogee_ht, perigee_ht, JD_TEST)
        lower = stateQuantities(pos, vel, JD_TEST)
        upper = stateQuantities(pos, factor*vel, JD_TEST)
        return {'first': lower, 'entry': upper, 'entry_upper': upper, 'entry_lower': lower, \
            'survival': _survival(min_ht), 'encounter': None, 'apogee': None, 'apogee_upper': None, \
            'apogee_lower': None, 'extrapolation': {'length': 100.0, 'drag_dv': 0.02, 'duration': 10.0}, \
            'coeffs': [0.05]}

    # A natural capture under the lower bound, unbound under the upper bound
    far = _solution(900000.0, 50.0, 1000.0)
    assert far['entry_lower']['bound'] and (not far['entry_upper']['bound'])
    lower, upper, split = boundDecisions(far, True, False)
    assert split and (lower['class'] == 'natural_capture') and (upper['class'] == 'heliocentric')
    assert lower['criteria']['viable_candidate'] and (not upper['criteria']['viable_candidate'])

    # Both bound
    both = dict(far, entry=far['entry_lower'], entry_upper=far['entry_lower'])
    lower, upper, split = boundDecisions(both, True, True)
    assert (not split) and (lower is upper) and (lower['class'] == 'natural_capture')

    # Routed geocentric under the upper bound by the runs, with the nominal state unbound under it: the class
    #   is from the lower bound, which the path back is from
    lower, upper, split = boundDecisions(far, True, True)
    assert (not split) and (lower['class'] == 'natural_capture')

    # Physically inconsistent under the lower bound
    high = _solution(80000.0, -4000.0, -4000.0)
    lower, upper, split = boundDecisions(high, True, False)
    assert split and (lower['class'] == 'inconsistent') and (upper is lower)

    # An MEO orbit under the lower bound which did not survive its previous perigee is not an artificial
    #   object, which would be unbound under the upper bound, but physically inconsistent
    meo = _solution(15000.0, -3000.0, -3000.0, factor=1.2)
    assert not meo['entry_upper']['bound']
    lower, upper, split = boundDecisions(meo, True, False)
    assert split and (lower['class'] == 'inconsistent') and (upper is lower)
    assert not lower['criteria']['artificial_reentry']
    assert classifySolution(dict(meo, entry=meo['entry_lower']), True)['class'] == 'artificial_meo'

    # Both bound, routed geocentric only under the lower bound by the runs: the class under the lower bound is
    #   from the evidence of the path of the lower bound, which misses the Moon, while the one of the upper
    #   bound hits it
    both = dict(far, entry=far['entry_lower'], entry_upper=far['entry_lower'])
    hit = {'close': True, 'intersects': True, 'min_lunar_hill': 0.01, 'days_before_entry': 5.0, \
        'earlier_unbound': False, 'earlier_unbound_days': None}
    miss = {'close': False, 'intersects': False, 'min_lunar_hill': 8.0, 'days_before_entry': 3.0, \
        'earlier_unbound': False, 'earlier_unbound_days': None}
    both['encounter'] = dict(hit, bound='upper', by_bound={'upper': hit, 'lower': miss}, span_days=30.0, \
        end_reason='moon')
    lower, upper, split = boundDecisions(both, True, False)
    assert split and (lower['class'] != 'lunar_ejecta') and (not lower['criteria']['intersects_moon'])

    assert boundState(1.0, 0.0) == ('undetermined', True)
    assert boundState(1.0, 0.95) == ('applies', False)
    assert boundState(0.0, 0.05) == ('does not apply', False)



@requires_rebound
def testLowerBoundPathBackHasNoDrag():
    """ The path back of the lower bound of the speed at the entry interface has no drag above it, while the
        fitted state keeps K. With a K at the limit of its range, the drag above 122 km adds energy on the way
        back and raises the apogee, which for a faster state makes the object seem to come from beyond the
        Hill sphere.
    """

    reentry = GeocentricReentry(20.0, 30.0, 90.0, 45.0, 10.6, 0.02, density_along_track=True)
    fit = types.SimpleNamespace(measurements=types.SimpleNamespace(jd_ref=JD_TEST), params=None, j4=True, \
        propagator=lambda params, third_bodies=False: GeocentricPropagator(atmosphere=reentry.atmosphere, \
        ballistic_coeff=BallisticCoeffModel('constant', np.log10(20.0)), third_bodies=third_bodies, \
        jd_ref=JD_TEST))

    pos, vel = entryOnOrbit(90000.0, -3000.0, JD_TEST)
    with_drag = previousPerigee(fit, 0.0, pos, vel)
    without = previousPerigee(fit, 0.0, pos, vel, drag=False)

    apogee_dist = stateQuantities(pos, vel, JD_TEST)['apogee_dist']
    assert abs(without['apogee_dist'] - apogee_dist) < 0.01*apogee_dist
    assert with_drag['apogee_dist'] > 1.1*apogee_dist
    assert (without['survived'] is False) and (without['min_ht'] < -1000.0)



def testDensityModelIsComparedOnMatchedSeeds():
    """ The runs of the measurements and of the density model are compared on the seeds for which both
        succeeded, and the runs of an older version without seeds are all kept.
    """

    measurement = [{'seed': seed} for seed in [0, 1, 2, 4, 5]]
    density = [{'seed': seed} for seed in [3, 2, 0, 1]]
    matched_m, matched_d = matchedRuns(measurement, density)
    assert [res['seed'] for res in matched_m] == [0, 1, 2]
    assert [res['seed'] for res in matched_d] == [0, 1, 2]

    older = [{}, {}]
    assert matchedRuns(older, density) == (older, density)



def testDensityModelRunsAreThirtyByDefault():
    """ The density model has 30 Monte Carlo runs by default, whatever the number of the runs of the
        measurements, the number given otherwise, and none when it is switched off or without runs.
    """

    assert MC_RUNS_DENSITY == 30
    assert GeocentricTrajectory(None, mc_runs=100, verbose=False).densityRuns() == 30
    assert GeocentricTrajectory(None, mc_runs=10, verbose=False).densityRuns() == 30
    assert GeocentricTrajectory(None, mc_runs=100, mc_runs_density=5, verbose=False).densityRuns() == 5
    assert GeocentricTrajectory(None, mc_runs=100, density_shape_mc=False, verbose=False).densityRuns() == 0
    assert GeocentricTrajectory(None, mc_runs=0, verbose=False).densityRuns() == 0



def solveCase(traj, **kwargs):
    """ Solve a synthetic case with few Monte Carlo runs. """

    traj.run()
    options = {'mc_runs': 4, 'mc_runs_density': 4, 'drag_models': ['constant'], 'encounter_days': 60.0, \
        'verbose': False}
    options.update(kwargs)

    return GeocentricTrajectory(traj, **options).run()



@requires_rebound
def testShortMeteorBelowEscapeIsInconsistent():
    """ A short meteor at 10.6 km/s, whose previous perigee was deep inside the Earth, is labelled physically
        inconsistent and is not propagated further back: no previous apogee and no search for close
        encounters, in the nominal solution and in the Monte Carlo runs. The report has the header, the
        flags and the interpretation.
    """

    reentry = GeocentricReentry(20.0, 30.0, 90.0, 45.0, 10.6, 0.02, density_along_track=True)
    traj, _, _ = observeReentry(reentry, 4, 7)
    geo_traj = solveCase(traj)

    assert geo_traj.routing['geocentric']
    assert geo_traj.interpretation_class == 'inconsistent'
    assert "km inside the Earth" in geo_traj.interpretation['label']
    assert geo_traj.flags['inconsistent']['state'] == 'applies'
    assert geo_traj.flags['viable_candidate']['state'] == 'does not apply'

    assert not geo_traj.propagated_back
    assert (geo_traj.nominal['apogee'] is None) and (geo_traj.encounter is None)
    assert all([('encounter' not in res) and (res['apogee'] is None) for res in geo_traj.mc_results \
        + geo_traj.mc_results_density])

    # The runs of the density model are reported next to the decisions of the runs of the measurements, on
    #   the seeds for which both succeeded
    assert 0 < geo_traj.density_mc['n_runs'] <= 4
    measurement, density = matchedRuns(geo_traj.mc_results, geo_traj.mc_results_density)
    assert [res['seed'] for res in measurement] == [res['seed'] for res in density]
    assert geo_traj.interpretation['density']['n_runs'] == len(density)
    assert geo_traj.flags['inconsistent']['density']['state'] in ['applies', 'undetermined', 'does not apply']
    assert geo_traj.interpretation['density']['n_runs'] == geo_traj.density_mc['n_runs']

    text = geo_traj.reportText()
    assert text.startswith("GEOCENTRIC TRAJECTORY SOLUTION")
    assert "Interpretation (class: inconsistent)" in text
    for _, title in FLAG_TITLES:
        assert title in text
    assert "Not computed: the object did not survive its previous perigee passage" in text
    assert "with the density-model uncertainty:" in text
    assert "(density model +/- " in text



@requires_rebound
def testDensityModelFractionsAreComparedOnMatchedSeeds():
    """ The report compares the class and the unbound runs of the density model with the measurement runs of
        the same seeds only, so measurement runs of other seeds which are unbound do not make a difference.
    """

    reentry = GeocentricReentry(20.0, 30.0, 90.0, 45.0, 10.6, 0.02, density_along_track=True)
    traj, _, _ = observeReentry(reentry, 4, 7)
    geo_traj = solveCase(traj, mc_runs=5, mc_runs_density=2)
    assert len(geo_traj.mc_results) == 5

    # Without a run of the density model, the seeds after the first two are unbound
    for res in geo_traj.mc_results:
        if res['seed'] >= 2:
            for name in ['first', 'entry', 'entry_upper', 'entry_lower']:
                res[name] = dict(res[name], bound=False)
    geo_traj.monteCarloSpread(2)
    geo_traj.interpretation, geo_traj.flags = interpretSolution(geo_traj)

    # All the runs of the measurements decide the class, and only the matched ones are compared
    assert geo_traj.interpretation['class'] == 'undetermined'
    assert geo_traj.unbound_fraction == 0.6
    assert geo_traj.interpretation['density']['measurements']['bound_fraction_entry'] == 1.0
    assert "the class would be" not in geo_traj.interpretation['text']

    # The flag is undetermined with all the runs, but applies with the matched ones
    flag = geo_traj.flags['inconsistent']
    assert (flag['state'] == 'undetermined') and (flag['density']['state'] == 'applies')
    assert "the same decision as the measurement runs of the same seeds (applies)" in flag['density']['text']

    text = geo_traj.reportText()
    assert "MC runs unbound: 60%" in text
    assert "(measurements alone: 0%, 0%)" in text



@requires_rebound
def testDeorbitIsNotInconsistent():
    """ A re-entry at 7.6 km/s whose orbit at the entry interface has its perigee inside the Earth, as after a
        deorbit burn, is labelled artificial and not inconsistent.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    traj, _, _ = observeReentry(reentry, 3, 2)
    geo_traj = solveCase(traj)

    assert geo_traj.interpretation_class in ['artificial_deorbit', 'artificial_reentry']
    assert geo_traj.flags['artificial_reentry']['state'] == 'applies'
    assert geo_traj.flags['inconsistent']['state'] == 'does not apply'



@requires_rebound
def testLowAndTransferOrbitDecaysAreArtificial():
    """ A decay from a low orbit and one from a geostationary transfer orbit, seen as timelapse data, survived
        their previous perigee passage and are labelled artificial re-entries.
    """

    for apogee_ht, perigee_ht in [(160.0, 140.0), (36000.0, 100.0)]:
        case = {'apogee_ht': apogee_ht, 'perigee_ht': perigee_ht, 'ballistic_coeff': 0.01, \
            'visible_beg_ht': 95.0, 'n_stations': 4, 'seed': 11}
        _, traj, _, _, _ = makeDecay(case)
        geo_traj = solveCase(traj, clock_sigma=0.2)

        assert geo_traj.interpretation_class == 'artificial_reentry'
        assert geo_traj.survival['survived']

        # An artificial object keeps the fitted state at the entry interface, with K held
        assert (geo_traj.entry_bound == 'upper') and (geo_traj.entry_systematic is None)
        assert geo_traj.nominal['entry'] is geo_traj.nominal['entry_upper']



@requires_rebound
def testNaturalCaptureAndLunarEjecta():
    """ An object which comes from an apogee at two thirds of the Hill radius, whose perigee the tides lowered
        into the atmosphere, is labelled a possible natural capture, and an object launched from the Moon is
        labelled possible lunar ejecta. The class and the flags are decided on the Monte Carlo runs of the
        measurements. The runs of the density model, whose error of the shape of the density profile spreads
        the speed at 122 km by tens of m/s across the escape speed, are only reported.
    """

    _, traj, _, _, _ = makeInterpretationCase({'kind': 'capture', 'n_stations': 4, 'seed': 202})
    geo_traj = solveCase(traj, encounter_days=10.0)
    assert geo_traj.interpretation_class == 'natural_capture'
    assert geo_traj.survival['survived']
    assert geo_traj.flags['viable_candidate']['state'] != 'does not apply'
    assert geo_traj.flags['viable_candidate']['density'] is not None

    _, traj, _, _, _ = makeInterpretationCase({'kind': 'ejecta', 'n_stations': 4, 'seed': 205})
    geo_traj = solveCase(traj, encounter_days=10.0)
    assert geo_traj.interpretation_class == 'lunar_ejecta'
    assert geo_traj.flags['lunar_ejecta']['state'] != 'does not apply'

    # The lower bound of the speed at the entry interface, from which the path back can also be analysed
    lower, upper = geo_traj.nominal['entry_lower'], geo_traj.nominal['entry_upper']
    assert lower['speed'] <= upper['speed']
    assert lowerBoundUsed(geo_traj.nominal) and ('upper' in geo_traj.encounter['bounds'])

    # The reported state of a natural object is the lower bound, with the difference of the upper bound as the
    #   systematic uncertainty, and the spread of the runs is the one of the lower bound
    assert (geo_traj.entry_bound == 'lower') and (geo_traj.nominal['entry'] is lower)
    assert abs(geo_traj.entry_systematic['speed'] - (upper['speed'] - lower['speed'])) < 1e-12
    speeds = [res['entry_lower']['speed'] for res in geo_traj.mc_results if res['entry_lower'] is not None]
    assert abs(geo_traj.mc_sigma['entry']['speed'] - np.std(speeds)) < 1e-12
    text = geo_traj.reportText()
    assert "Nominal: the lower bound of the speed" in text
    assert "{:.5f}".format(lower['speed']) in text
    assert "(systematic +{:.5f})".format(upper['speed'] - lower['speed']) in text



@requires_rebound
def testNearEscapeEjectaIsRoutedOnTheLowerSpeedBound():
    """ A synthetic lunar ejecta, bound at 11.024 km/s at the entry interface, whose K grows threefold over
        the visible track, comes out above the escape speed under the upper bound of the speed there (K held
        at the first observed point), which sent it to the heliocentric pipeline. Under the lower bound (no
        drag above the first observed point) it is bound, so it is routed geocentric, and as the two bounds
        decide differently it is undetermined, with the reason.
    """

    # The state at the entry interface of the lunar ejecta of seed 607 of the fourth bench
    reentry = GeocentricReentry(-22.877122933040948, -110.60108855242125, 100.25822395903435, \
        5.617775431741131, 11.024384537632644, 0.05559404435373361, coeff_end=3.0, \
        jd_entry=2460701.3549613324, density_along_track=True, visible_beg_ht=100.0, \
        max_duration=3.354738459732825)
    traj, _, _ = observeReentry(reentry, 6, 607)
    geo_traj = solveCase(traj, find_encounters=False)

    upper, lower = geo_traj.nominal['entry_upper'], geo_traj.nominal['entry_lower']
    assert (not upper['bound']) and lower['bound']
    assert abs(lower['speed'] - 11.024384537632644) < abs(upper['speed'] - 11.024384537632644)

    routing = geo_traj.routing
    assert routing['geocentric'] and (not routing['geocentric_upper'])
    assert routing['reason'].startswith("bound under the lower speed bound, unbound under the upper bound")

    assert geo_traj.interpretation_class == 'undetermined'
    label = geo_traj.interpretation['label']
    assert "bound under the lower speed bound, unbound under the upper bound" in label
    flag = geo_traj.flags['viable_candidate']
    assert (flag['state'] == 'undetermined') and (flag['mc_fraction'] == 1.0)
    assert flag['mc_fraction_upper'] == 0
    assert "unbound under the upper bound" in flag['bounds']
    assert geo_traj.flags['heliocentric']['state'] == 'undetermined'

    # The reported state is the lower bound, with the upper bound as the systematic uncertainty
    assert (geo_traj.entry_bound == 'lower') and (geo_traj.entry_systematic['speed'] > 0)
    assert "speed bounds: applies under the lower speed bound" in geo_traj.reportText()
