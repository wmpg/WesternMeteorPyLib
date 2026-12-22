""" Tests of the orbit computation.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_Orbit.py -v
"""

from __future__ import print_function, division, absolute_import

import os

import numpy as np
import pytest
from jplephem.spk import SPK

from wmpl.Config import config
from wmpl.Trajectory.GeocentricForces import GM_EARTH
from wmpl.Trajectory.Orbit import calcOrbit
from wmpl.Utils.Tests.OptionalModules import requires_erfa
from wmpl.Utils.TrajConversions import J2000_JD, AU, SUN_MU, geo2Cartesian, raDec2ECI


@requires_erfa
def testGeocentricRadiantIsOnTheMeanEcliptic():
    """ Check that the geocentric radiant is rotated to the J2000 ecliptic with the mean obliquity. """

    # ERFA is an optional module, only needed for the reference
    import erfa

    if not os.path.isfile(config.jpl_ephem_file):
        pytest.skip("DE430 ephemeris not found: {}".format(config.jpl_ephem_file))

    # Compute the orbit of a meteor with the radiant in the zenith
    jd = 2459274.41
    eci_ref = np.array(geo2Cartesian(np.radians(51.9), np.radians(-2.0), 90000.0, jd))
    orbit = calcOrbit(eci_ref/np.linalg.norm(eci_ref), 30000.0, 30000.0, eci_ref, jd)

    # Rotate the geocentric radiant with the IAU 1980 mean obliquity
    rot_M = erfa.rx(erfa.obl80(J2000_JD.days, 0.0), np.eye(3))
    radiant_ecl = np.dot(rot_M, raDec2ECI(orbit.ra_g, orbit.dec_g))

    assert np.allclose(raDec2ECI(orbit.L_g, orbit.B_g), radiant_ecl, rtol=0.0, atol=1e-9)



@requires_erfa
def testOrbitMatchesAnIndependentComputation():
    """ Check the orbital elements against the state of the meteoroid computed with ERFA and DE430. """

    # ERFA is an optional module, only needed for the reference
    import erfa

    if not os.path.isfile(config.jpl_ephem_file):
        pytest.skip("DE430 ephemeris not found: {}".format(config.jpl_ephem_file))

    # Compute the orbit of a meteor with the radiant off the zenith
    jd = 2459274.41
    eci_ref = np.array(geo2Cartesian(np.radians(51.9), np.radians(-2.0), 90000.0, jd))
    radiant_eci = np.array(raDec2ECI(np.radians(120.0), np.radians(25.0)))
    orbit = calcOrbit(radiant_eci, 35000.0, 35000.0, eci_ref, jd)

    # Heliocentric velocity of the Earth from DE430 in the ICRF (km/s)
    jpl_ephem_data = SPK.open(config.jpl_ephem_file)
    _, vel_emb = jpl_ephem_data[0, 3].compute_and_differentiate(orbit.jd_dyn)
    _, vel_earth = jpl_ephem_data[3, 399].compute_and_differentiate(orbit.jd_dyn)
    _, vel_sun = jpl_ephem_data[0, 10].compute_and_differentiate(orbit.jd_dyn)
    vel_earth_helio = (vel_emb + vel_earth - vel_sun)/86400.0

    # Heliocentric velocity of the meteoroid, rotated to the J2000 ecliptic with the IAU 1976 mean obliquity
    rot_M = erfa.rx(erfa.obl80(J2000_JD.days, 0.0), np.eye(3))
    vel_met = np.dot(rot_M, vel_earth_helio - orbit.v_g/1000.0*np.array(raDec2ECI(orbit.ra_g, orbit.dec_g)))
    pos_met = np.array(orbit.meteor_pos)

    # Orbital elements from the state vector
    h_vect = np.cross(pos_met, vel_met)
    e_vect = np.cross(vel_met, h_vect)/SUN_MU - pos_met/np.linalg.norm(pos_met)
    incl = np.arccos(h_vect[2]/np.linalg.norm(h_vect))
    node = np.arctan2(h_vect[0], -h_vect[1])%(2*np.pi)
    q = np.dot(h_vect, h_vect)/SUN_MU/(1.0 + np.linalg.norm(e_vect))/AU

    assert np.degrees(orbit.i) == pytest.approx(np.degrees(incl), abs=1e-8)
    assert np.degrees(orbit.node) == pytest.approx(np.degrees(node), abs=1e-8)
    assert orbit.e == pytest.approx(np.linalg.norm(e_vect), abs=1e-9)
    assert orbit.q == pytest.approx(q, abs=1e-10)



class ZeroUncertainties(object):
    def __init__(self, bound_fraction):
        """ Stand-in for the Monte Carlo uncertainties, all zero and without confidence intervals, with the
            given fraction of the runs below the escape velocity.

        Arguments:
            bound_fraction: [float] Fraction of the Monte Carlo runs below the escape velocity.
        """

        self.bound_fraction = bound_fraction


    def __getattr__(self, name):
        """ Return a zero uncertainty for every parameter, and no confidence interval. """

        if name.endswith('_ci'):
            raise AttributeError(name)

        return 0.0



def _zenithOrbit(v_init, dv_pre_atm=0.0):
    """ Compute the orbit of a meteor with the radiant in the zenith, without the correction for the
        rotation of the Earth, so the velocity at infinity is the given velocity.

    Arguments:
        v_init: [float] Initial velocity (m/s).

    Keyword arguments:
        dv_pre_atm: [float] Pre-atmospheric velocity correction (m/s). 0.0 by default.

    Return:
        (orbit, eci_ref):
            - orbit: [Orbit object] The computed orbit.
            - eci_ref: [ndarray] ECI coordinates of the reference point (m).
    """

    jd = 2459274.41
    eci_ref = np.array(geo2Cartesian(np.radians(51.9), np.radians(-2.0), 90000.0, jd))
    orbit = calcOrbit(eci_ref/np.linalg.norm(eci_ref), v_init, v_init, eci_ref, jd, dv_pre_atm=dv_pre_atm)

    return orbit, eci_ref



def testEscapeVelocityUsesTheGeocentricGravitationalParameter():
    """ Check that the escape test uses the WGS84 GM of the Earth which the geocentric solver uses, so an
        object just below that escape velocity is bound and one just above it is not.
    """

    if not os.path.isfile(config.jpl_ephem_file):
        pytest.skip("DE430 ephemeris not found: {}".format(config.jpl_ephem_file))

    # Escape velocity at the reference point from the GM of the geocentric solver (m/s)
    _, eci_ref = _zenithOrbit(30000.0)
    v_esc = 1000*np.sqrt(2*GM_EARTH/(np.linalg.norm(eci_ref)/1000))

    orbit_below, _ = _zenithOrbit(v_esc - 0.01)
    orbit_above, _ = _zenithOrbit(v_esc + 0.01)

    assert orbit_below.ra_g is None
    assert orbit_below.isBound()
    assert orbit_below.v_esc == pytest.approx(v_esc, rel=1e-12)

    assert not orbit_above.isBound()
    assert orbit_above.v_g == pytest.approx(np.sqrt((v_esc + 0.01)**2 - v_esc**2), rel=1e-6)



def testReportOfAnObjectBoundToTheEarth():
    """ Check that the report of an object below the escape velocity gives its velocity at infinity with
        the pre-atmospheric correction, the escape velocity and says that it is bound to the Earth.
    """

    orbit, _ = _zenithOrbit(9950.0, dv_pre_atm=50.0)
    report = orbit.__repr__()

    assert "Bound to the Earth (v < v_esc): no heliocentric orbit, solve with " \
        "wmpl.Trajectory.GeocentricTrajectory" in report
    assert "  Vinf   =  10.00000 km/s (+0.0500 km/s pre-atm drag corr)" in report
    assert "  Vesc   = {:>9.5f} km/s".format(orbit.v_esc/1000) in report
    assert "Radiant (geocentric, J2000)" not in report
    assert orbit.isBound()



def testReportFlagsAPossibleGeocentricSolution():
    """ Check that the report of a meteor with a heliocentric orbit says that a geocentric solution is
        possible only if some Monte Carlo runs are below the escape velocity.
    """

    if not os.path.isfile(config.jpl_ephem_file):
        pytest.skip("DE430 ephemeris not found: {}".format(config.jpl_ephem_file))

    orbit, _ = _zenithOrbit(11500.0)

    report = orbit.__repr__(uncertainties=ZeroUncertainties(0.25))
    assert "Geocentric solution possible: 25.0% of MC runs bound (Vinf < Vesc)" in report

    assert "Geocentric solution possible" not in orbit.__repr__(uncertainties=ZeroUncertainties(0.0))
    assert "Geocentric solution possible" not in orbit.__repr__()
    assert "Bound to the Earth" not in orbit.__repr__()
