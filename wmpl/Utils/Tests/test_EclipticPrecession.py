""" Tests of the precession of ecliptic coordinates and orbital elements, against ERFA.

eclipticRectangularPrecession() used the time from the final epoch instead of the time from J2000, so it was only
correct when the final epoch was J2000. precessOrbit() returned retrograde orbits as prograde.
"""

from __future__ import print_function, division, absolute_import

import erfa
import numpy as np
import pytest

from wmpl.Utils.MeanOrbit import precessOrbit
from wmpl.Utils.TrajConversions import J2000_JD, eclipticRectangularPrecession


J2000 = J2000_JD.days

# Julian dates in 1819, 1956, 2026 and 2100
DATES = [2385800.5, 2435813.5, 2461400.5, 2488069.5]

ARCSEC = np.radians(1/3600.0)



def _eclipticPrecession(start_jd, end_jd):
    """ Rotation matrix between the mean ecliptics and equinoxes of two dates (IAU 1976), from ERFA. """

    matrix = np.eye(3)

    # From the first date to J2000, and from there to the second date
    for jd, inverse in ((start_jd, True), (end_jd, False)):

        # Ecliptic of J2000 -> equator of J2000 -> equator of date -> ecliptic of date
        rotation = erfa.rx(erfa.obl80(jd, 0.0), np.eye(3))
        rotation = np.dot(rotation, erfa.pmat76(jd, 0.0))
        rotation = np.dot(rotation, erfa.rx(erfa.obl80(J2000, 0.0), np.eye(3)).T)

        matrix = np.dot(rotation.T if inverse else rotation, matrix)

    return matrix



@pytest.mark.parametrize('jd', DATES)
@pytest.mark.parametrize('to_j2000', [True, False])
def testRectangularPrecessionAgreesWithERFA(jd, to_j2000):
    """ Both directions between J2000 and the date agree with ERFA. """

    start_jd, end_jd = (jd, J2000) if to_j2000 else (J2000, jd)

    # Rotated axes, one per column
    computed = np.array(eclipticRectangularPrecession(start_jd, end_jd, *np.eye(3)))

    assert np.max(np.abs(computed - _eclipticPrecession(start_jd, end_jd))) < 0.05*ARCSEC



def testRectangularPrecessionBetweenTwoDates():
    """ The precession between two dates is the same as the one through J2000, and it can be inverted. """

    vector = np.array([0.3, -0.8, 0.52])

    direct = eclipticRectangularPrecession(DATES[0], DATES[3], *vector)
    through_j2000 = eclipticRectangularPrecession(J2000, DATES[3], \
        *eclipticRectangularPrecession(DATES[0], J2000, *vector))

    assert np.allclose(direct, through_j2000, atol=0.05*ARCSEC)
    assert np.allclose(eclipticRectangularPrecession(DATES[3], DATES[0], *direct), vector, atol=0.05*ARCSEC)



@pytest.mark.parametrize('incl', [5.0, 60.0, 89.999, 95.0, 162.0, 175.0])
def testPrecessedOrbitAgreesWithERFA(incl):
    """ The precessed node, inclination and argument of perihelion describe the rotated orbit, also when it
        is retrograde. """

    def orbitFrame(i, node, peri):
        """ Directions of the pole of the orbit and of the perihelion. """

        pole = np.array([np.sin(i)*np.sin(node), -np.sin(i)*np.cos(node), np.cos(i)])
        perihelion = np.array([np.cos(node)*np.cos(peri) - np.sin(node)*np.sin(peri)*np.cos(i), \
            np.sin(node)*np.cos(peri) + np.cos(node)*np.sin(peri)*np.cos(i), np.sin(peri)*np.sin(i)])

        return pole, perihelion


    elements = np.array([0.95, 0.7, np.radians(incl), np.radians(234.0), np.radians(170.0)])

    q, e, i, node, peri = precessOrbit(elements, DATES[1], final_jde=J2000)

    assert (q, e) == (0.95, 0.7)

    rotation = _eclipticPrecession(DATES[1], J2000)
    for before, after in zip(orbitFrame(*elements[2:]), orbitFrame(i, node, peri)):
        assert np.allclose(np.dot(rotation, before), after, atol=0.05*ARCSEC)
