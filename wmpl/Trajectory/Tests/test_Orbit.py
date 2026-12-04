""" Tests of the orbit computation.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_Orbit.py -v
"""

from __future__ import print_function, division, absolute_import

import os

import erfa
import numpy as np
import pytest

from wmpl.Config import config
from wmpl.Trajectory.Orbit import calcOrbit
from wmpl.Utils.TrajConversions import J2000_JD, geo2Cartesian, raDec2ECI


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
