""" Tests of the orbit computation.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_Orbit.py -v
"""

from __future__ import print_function, division, absolute_import

import os

import erfa
import numpy as np
import pytest
from jplephem.spk import SPK

from wmpl.Config import config
from wmpl.Trajectory.Orbit import calcOrbit
from wmpl.Utils.TrajConversions import J2000_JD, AU, SUN_MU, geo2Cartesian, raDec2ECI


def testGeocentricRadiantIsOnTheMeanEcliptic():
    """ Check that the geocentric radiant is rotated to the J2000 ecliptic with the mean obliquity. """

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



def testOrbitMatchesAnIndependentComputation():
    """ Check the orbital elements against the state of the meteoroid computed with ERFA and DE430. """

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
