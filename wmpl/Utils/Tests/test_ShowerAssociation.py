""" Tests of the shower table and the association in wmpl.Utils.ShowerAssociation.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_ShowerAssociation.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from wmpl.Utils.ShowerAssociation import associateShower, gmn_iau_codes, gmn_shower_list, iau_shower_list, \
    matchShowers


# Maxima of well known showers (code, solar longitude, Sun-centered ecliptic longitude and latitude, velocity)
KNOWN_SHOWERS = [
    ('QUA', 283.2, 277.0, 63.7, 40.4),
    ('LYR', 32.3, 240.9, 56.7, 46.6),
    ('ETA', 46.2, 293.4, 7.7, 65.6),
    ('SDA', 127.0, 208.8, -7.4, 40.6),
    ('PER', 140.0, 283.2, 38.4, 59.0),
    ('ORI', 208.6, 246.6, -7.6, 66.2),
    ('LEO', 235.5, 272.4, 10.3, 70.1),
    ('GEM', 262.0, 208.1, 10.5, 33.9),
    ('URS', 270.6, 218.7, 72.0, 33.0),
]



def _closestLine(la_sun, L_g, B_g, v_g):
    """ Find the best line of the table for one meteor, one line after the other.

    Arguments:
        la_sun: [float] Solar longitude (radians).
        L_g: [float] Geocentric ecliptic longitude (radians).
        B_g: [float] Geocentric ecliptic latitude (radians).
        v_g: [float] Geocentric velocity (m/s).

    Return:
        [int] Index of the line, -1 if there is none.
    """

    best_line, best_closeness = -1, np.inf
    for i, (sol, lon, lat, vel, radius, _) in enumerate(gmn_shower_list):

        # Compute the differences relative to their limits
        sol_part = abs(np.degrees(la_sun - sol + np.pi)%360 - 180)
        cos_angle = np.sin(lat)*np.sin(B_g) + np.cos(lat)*np.cos(B_g)*np.cos(L_g - la_sun - lon)
        radius_part = np.arccos(min(cos_angle, 1.0))/radius
        velocity_part = abs(vel - v_g)/vel/0.1

        if max(sol_part, radius_part, velocity_part) > 1:
            continue

        closeness = sol_part + radius_part + velocity_part
        if closeness < best_closeness - 1e-12:
            best_line, best_closeness = i, closeness


    return best_line



def testKnownShowers():
    """ Check that meteors at the maxima of the major showers get the right shower. """

    for code, sol, lon, lat, vel in KNOWN_SHOWERS:
        shower = associateShower(np.radians(sol), np.radians(lon + sol), np.radians(lat), 1000*vel)

        assert shower is not None, code
        assert shower.IAU_code == code



def testTableIsValid():
    """ Check the ranges of the values in the table, and that there are no jumps in the radiants of the
        showers.
    """

    sol, lon, lat, vel, radius, _ = gmn_shower_list.T

    assert np.all((sol >= 0) & (sol < 2*np.pi))
    assert np.all((lon >= 0) & (lon < 2*np.pi))
    assert np.all(np.abs(lat) <= np.pi/2)
    assert np.all((vel > 7e3) & (vel < 74e3))
    assert np.all((radius >= np.radians(0.99)) & (radius <= np.radians(5.01)))

    for code in np.unique(gmn_iau_codes):

        # The Arids have two radiants at the same time, and the Southern Taurids are given as the annual
        #   shower and the resonant swarm
        if code in ('ARD', 'STA'):
            continue

        lines = gmn_shower_list[gmn_iau_codes == code]

        # Compute the steps between neighbouring lines, with the longest gap of the year in front
        first = np.argmax(np.diff(lines[:, 0], prepend=lines[-1, 0] - 2*np.pi))
        lines = np.roll(lines, -first, axis=0)
        steps = np.degrees(np.diff(lines[:, 0])%(2*np.pi))

        # The same solar longitude must not be there twice
        assert np.all(steps > 0.1), code

        cos_angles = np.sin(lines[1:, 2])*np.sin(lines[:-1, 2]) \
            + np.cos(lines[1:, 2])*np.cos(lines[:-1, 2])*np.cos(np.diff(lines[:, 1]))
        jumps = np.degrees(np.arccos(np.clip(cos_angles, -1, 1)))

        # There are only gaps where the radiant of a shower crosses the one of another shower
        assert np.all(steps < 10), code

        # The radiants of the slowest showers move by up to 5 deg per day
        assert np.all(jumps[steps < 0.3] < 1.0), code



def testCodesAgreeWithNumbers():
    """ Check that every number has one code, and that it is the code of the IAU table if it is there. """

    iau_codes = {int(line[1]): line[3].strip() for line in iau_shower_list}

    for number in np.unique(gmn_shower_list[:, 5]):
        codes = np.unique(gmn_iau_codes[gmn_shower_list[:, 5] == number])

        assert len(codes) == 1
        if number < 9000:
            assert iau_codes.get(int(number), codes[0]) == codes[0]

    assert len(np.unique(gmn_iau_codes)) == len(np.unique(gmn_shower_list[:, 5]))



def testMatchShowersFindsTheClosestLine():
    """ Check the association of many meteors at once against a search line by line. """

    rng = np.random.default_rng(1)

    # Take random lines of the table and move the meteors away from them, also across the end of the year
    n_meteors = 40
    lines = gmn_shower_list[rng.integers(0, len(gmn_shower_list), n_meteors)]
    lines[:5] = gmn_shower_list[:5]
    lines[5:10] = gmn_shower_list[-5:]

    la_sun = (lines[:, 0] + np.radians(rng.normal(0, 1.0, n_meteors)))%(2*np.pi)
    L_g = lines[:, 1] + la_sun + np.radians(rng.normal(0, 2.0, n_meteors))
    B_g = np.clip(lines[:, 2] + np.radians(rng.normal(0, 2.0, n_meteors)), -np.pi/2, np.pi/2)
    v_g = lines[:, 3]*rng.normal(1, 0.05, n_meteors)

    best_lines = matchShowers(la_sun, L_g, B_g, v_g)
    expected = [_closestLine(*orbit) for orbit in zip(la_sun, L_g, B_g, v_g)]

    assert list(best_lines) == expected
    assert np.any(best_lines >= 0)
    assert np.any(best_lines < 0)

    # The function for one meteor has to give the same shower
    for i, best_line in enumerate(best_lines):
        shower = associateShower(la_sun[i], L_g[i], B_g[i], v_g[i])

        assert (shower is None) == (best_line < 0)
        if shower is not None:
            assert shower.IAU_no == int(gmn_shower_list[best_line, 5])
            assert shower.IAU_code == gmn_iau_codes[best_line]



def testMeteorsWithoutAnOrbitAreSporadic():
    """ Check that missing values do not give an association, also next to meteors of a shower. """

    _, sol, lon, lat, vel = KNOWN_SHOWERS[7]
    la_sun, L_g, B_g = np.radians([sol, sol]), np.radians([lon + sol, np.nan]), np.radians([lat, lat])

    best_lines = matchShowers(la_sun, L_g, B_g, np.array([1000*vel, 1000*vel]))

    assert gmn_iau_codes[best_lines[0]] == 'GEM'
    assert best_lines[1] == -1



@pytest.mark.parametrize('max_radius, code', [(1.0, None), (6.0, 'GEM')])
def testFixedRadius(max_radius, code):
    """ Check that a given radius is used instead of the one in the table. """

    # A meteor 3 deg from the radiant of the Geminids
    _, sol, lon, lat, vel = KNOWN_SHOWERS[7]
    shower = associateShower(np.radians(sol), np.radians(lon + sol), np.radians(lat + 3.0), 1000*vel, \
        max_radius=max_radius)

    assert (shower.IAU_code if shower is not None else None) == code
