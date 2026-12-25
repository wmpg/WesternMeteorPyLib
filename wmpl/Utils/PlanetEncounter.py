""" Speeds at which meteoroids on heliocentric orbits enter the atmospheres of the planets. """

from __future__ import print_function, division, absolute_import

import argparse

import numpy as np

from wmpl.Utils.OrbitClassification import calcTisserand
from wmpl.Utils.TrajConversions import AU, SUN_MU


# Semi-major axis (AU) and eccentricity of the orbits of the planets at J2000, their gravitational
#   parameters (km^3/s^2) and mean radii (km)
PLANETS = {
    'venus': (0.72333566, 0.00677672, 324858.59, 6051.8),
    'earth': (1.00000261, 0.01671123, 398600.44, 6371.0),
    'mars': (1.52371034, 0.09339410, 42828.37, 3389.5),
    }



def encounterSpeedAtDistance(a, e, incl, r, planet, outbound, planet_outbound):
    """ Compute the speed of a meteoroid relative to a planet which it meets at the given distance from the Sun,
        without the gravity of the planet.

    Arguments:
        a: [float or ndarray] Semi-major axis of the meteoroid (AU), negative for a hyperbolic orbit.
        e: [float or ndarray] Eccentricity of the meteoroid.
        incl: [float or ndarray] Inclination of the meteoroid to the orbital plane of the planet (radians).
        r: [float or ndarray] Distance from the Sun (AU).
        planet: [str] Name of the planet, a key of PLANETS.
        outbound: [bool] True if the meteoroid moves away from the Sun, False if it moves towards it.
        planet_outbound: [bool] True if the planet moves away from the Sun, False if it moves towards it.

    Return:
        [float or ndarray] Relative speed (km/s), nan if one of them never gets to this distance.
    """

    a_planet, e_planet = PLANETS[planet][:2]
    mu = SUN_MU/AU

    # Compute the transverse and radial speeds, which are not defined outside of the orbit
    with np.errstate(invalid='ignore'):
        v_trans = np.sqrt(mu*a*(1.0 - e**2))/r
        v_rad = np.sqrt(mu*(2.0/r - 1.0/a) - v_trans**2)
        v_trans_planet = np.sqrt(mu*a_planet*(1.0 - e_planet**2))/r
        v_rad_planet = np.sqrt(mu*(2.0/r - 1.0/a_planet) - v_trans_planet**2)

    # Take the difference of the speeds, as the meteoroid is at its node when it meets the planet
    dv_rad = (v_rad if outbound else -v_rad) - (v_rad_planet if planet_outbound else -v_rad_planet)
    dv_trans = v_trans*np.cos(incl) - v_trans_planet
    dv_normal = v_trans*np.sin(incl)

    return np.sqrt(dv_rad**2 + dv_trans**2 + dv_normal**2)



def planetEntrySpeed(a, e, incl, planet='mars', ht=100.0):
    """ Compute the speed at which a meteoroid enters the atmosphere of a planet.

        A meteoroid can only meet a planet at a node of its orbit, so the speed depends on the semi-major axis,
        the eccentricity and the inclination, and not on the other elements. For a planet on a circular orbit
        it follows from the Tisserand parameter T as U = v_planet*sqrt(3 - T). The orbits of the planets are
        not circular, so the speed is different if they meet at another distance from the Sun, by up to
        several km/s for Mars.

    Arguments:
        a: [float] Semi-major axis of the meteoroid (AU), negative for a hyperbolic orbit.
        e: [float] Eccentricity of the meteoroid.
        incl: [float] Inclination of the meteoroid to the orbital plane of the planet (radians).

    Keyword arguments:
        planet: [str] Name of the planet: 'venus', 'earth' or 'mars'. 'mars' by default.
        ht: [float] Height above the surface at which the speed is given (km). 100 km by default.

    Return:
        (v_mean, v_min, v_max):
            - v_mean: [float] Speed if the planet were on a circular orbit (km/s), nan if the meteoroid
                does not cross this orbit.
            - v_min: [float] Lowest speed anywhere on the orbit of the planet (km/s), nan if they never meet.
            - v_max: [float] Highest speed anywhere on the orbit of the planet (km/s), nan if they never meet.
    """

    a_planet, e_planet, gm_planet, radius = PLANETS[planet]

    # Compute the square of the escape speed at the given height
    v_esc_sq = 2.0*gm_planet/(radius + ht)

    # Find the distances from the Sun at which they can meet
    q = a*(1.0 - e)
    q_aphelion = a*(1.0 + e) if (e < 1) else np.inf
    r_min = max(q, a_planet*(1.0 - e_planet))
    r_max = min(q_aphelion, a_planet*(1.0 + e_planet))

    if r_min > r_max:
        return np.nan, np.nan, np.nan

    # Compute the speed on a circular orbit of the planet
    v_mean = np.nan
    if q <= a_planet <= q_aphelion:
        tisserand = calcTisserand(a, e, incl, a_planet=a_planet)
        v_mean = float(np.sqrt(SUN_MU/(AU*a_planet)*(3.0 - tisserand) + v_esc_sq))

    # Go through all distances and directions, just inside of the limits where the radial speeds are zero
    r = np.linspace(r_min, r_max, 1001)*(1.0 + np.linspace(1e-12, -1e-12, 1001))
    speeds = [encounterSpeedAtDistance(a, e, incl, r, planet, outbound, planet_outbound) \
        for outbound in (True, False) for planet_outbound in (True, False)]
    speeds = np.sqrt(np.array(speeds)**2 + v_esc_sq)

    return v_mean, float(np.nanmin(speeds)), float(np.nanmax(speeds))



if __name__ == "__main__":


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Compute the speed at which a meteoroid on the given heliocentric orbit enters the atmosphere of a planet.")

    arg_parser.add_argument('a', metavar='A', type=float, help='Semi-major axis (AU).')

    arg_parser.add_argument('e', metavar='E', type=float, help='Eccentricity.')

    arg_parser.add_argument('incl', metavar='INCL', type=float, \
        help='Inclination to the orbital plane of the planet (deg).')

    arg_parser.add_argument('--planet', metavar='PLANET', type=str, choices=sorted(PLANETS), default='mars', \
        help='Planet: venus, earth or mars. Mars by default.')

    arg_parser.add_argument('--ht', metavar='HEIGHT', type=float, default=100.0, \
        help='Height above the surface at which the speed is given (km). 100 km by default.')

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    ############################

    v_mean, v_min, v_max = planetEntrySpeed(cml_args.a, cml_args.e, np.radians(cml_args.incl), \
        planet=cml_args.planet, ht=cml_args.ht)

    if np.isnan(v_min):
        print("The meteoroid does not reach the orbit of {:s}.".format(cml_args.planet.capitalize()))

    else:

        if not np.isnan(v_mean):
            print("Entry speed on a circular orbit of {:s}: {:.2f} km/s".format( \
                cml_args.planet.capitalize(), v_mean))

        print("Range along the orbit of {:s}: {:.2f} to {:.2f} km/s".format(cml_args.planet.capitalize(), \
            v_min, v_max))
