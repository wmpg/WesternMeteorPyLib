""" Tests of the interpretation of objects bound to the Earth: the survival test of the previous perigee
    passage, the classes of the orbits, the rules which label an object, the flags and the report, on
    synthetic paths and on synthetic objects observed by stations and solved.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricInterpretation.py -v
"""

from __future__ import print_function, division, absolute_import

from wmpl.Trajectory.GeocentricTrajectory import FLAG_TITLES, SURVIVAL_MIN_HT, GeocentricTrajectory, \
    apogeeClass, classifySolution, flagState, lowerBoundUsed, previousPerigee, stateQuantities
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, entryOnOrbit, makeDecay, \
    makeInterpretationCase, observeReentry, propagatorFit


# Julian date of the tests
JD_TEST = 2460600.25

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



def solveCase(traj, **kwargs):
    """ Solve a synthetic case with few Monte Carlo runs. """

    traj.run()
    options = {'mc_runs': 4, 'drag_models': ['constant'], 'encounter_days': 60.0, 'verbose': False}
    options.update(kwargs)

    return GeocentricTrajectory(traj, **options).run()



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

    # The runs of the density model are reported next to the decisions of the runs of the measurements
    assert 0 < geo_traj.density_mc['n_runs'] <= 4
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
    assert geo_traj.nominal['entry_lower']['speed'] <= geo_traj.nominal['entry']['speed']
    assert lowerBoundUsed(geo_traj.nominal) and ('upper' in geo_traj.encounter['bounds'])
