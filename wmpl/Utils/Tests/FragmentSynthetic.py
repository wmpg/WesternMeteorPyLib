""" A synthetic fragment released from the main body of a meteor, for the tests of its flight. The main body
    is bent by gravity and slowed by the rotating air, and the fragment is integrated independently of the
    code tested.
"""

from __future__ import print_function, division, absolute_import

import contextlib
import functools
import io

import numpy as np
import scipy.integrate

from wmpl.Trajectory.Tests.SyntheticTrajectory import JDT_REF, GravityDragMeteor, observeMeteor
from wmpl.Utils.AtmosphereDensity import getAtmDensity
from wmpl.Utils.FragmentFlight import FragmentFlight
from wmpl.Utils.Math import vectNorm
from wmpl.Utils.Physics import ABLATION_COEFF_CHONDRITE
from wmpl.Utils.TrajConversions import EARTH, G, cartesian2Geo


# Time of the separation (s), ballistic coefficient at the separation (m^2/kg) and time of the last point (s)
T_SEP = 2.0
K_SEP = 0.004
T_END = 4.4

# The station which sees the fragment, in the last part of its flight
FRAGMENT_STATIONS = [('A', 45.6, 14.6, 200.0, 0.35, 1.0)]



class SeparatedFragment(object):
    def __init__(self, meteor, t_sep, k_sep, sigma=ABLATION_COEFF_CHONDRITE, t_end=T_END, v_side=(0.0, 0.0)):
        """ Integrate the motion of a fragment released from a synthetic meteor, in ECI coordinates.

        Arguments:
            meteor: [GravityDragMeteor object] The meteor.
            t_sep: [float] Time of the separation (s).
            k_sep: [float] Ballistic coefficient at the separation (m^2/kg).

        Keyword arguments:
            sigma: [float] Ablation coefficient (s^2/m^2). ABLATION_COEFF_CHONDRITE by default.
            t_end: [float] End of the integration (s). T_END by default.
            v_side: [tuple] Velocities the fragment gets across the motion at the separation, one horizontal
                and the other perpendicular to it (m/s). (0.0, 0.0) by default.
        """

        # The visible part begins at the separation
        self.t_vis_beg, self.t_vis_end = 0.0, t_end - t_sep
        self.t_sep = t_sep
        self.air_rotation = True

        omega = np.array([0.0, 0.0, 2*np.pi/86164.09053])

        def derivatives(t, state):

            pos, vel, k = state[:3], state[3:6], state[6]
            vel_air = vel - np.cross(omega, pos)
            speed = np.sqrt(np.sum(vel_air**2))

            # Take the density at the point itself
            lat, lon, ht = cartesian2Geo(JDT_REF, *pos)
            rho = getAtmDensity(lat, lon, ht, JDT_REF)

            acc = -k*rho*speed*vel_air - G*EARTH.MASS*pos/np.sum(pos**2)**1.5

            return np.r_[vel, acc, sigma*k**2*rho*speed**3/3.0]

        # Add the velocity across the motion to that of the meteor
        pos, vel = meteor.eciAtTime(t_sep)[0], meteor.velocityAtTime(t_sep)[0]
        horizontal = vectNorm(np.cross(vel, pos))
        vel = vel + v_side[0]*horizontal + v_side[1]*vectNorm(np.cross(horizontal, vel))

        state = np.r_[pos, vel, k_sep]
        self.solution = scipy.integrate.solve_ivp(derivatives, (t_sep, t_end), state, rtol=1e-9, atol=1e-6, \
            dense_output=True)



    def eciAtTime(self, time_arr):
        """ Compute the ECI coordinates at the given times from the separation.

        Arguments:
            time_arr: [ndarray] Times (s).

        Return:
            [ndarray] ECI coordinates (m), one row per time.
        """

        return self.solution.sol(np.atleast_1d(time_arr) + self.t_sep)[:3].T



@functools.lru_cache(maxsize=None)
def solvedMeteor():
    """ Simulate, observe and solve the main body, and prepare the flights of its fragments (computed once).

    Return:
        (meteor, flight):
            - meteor: [GravityDragMeteor object] The truth.
            - flight: [FragmentFlight object] The flights from its solved trajectory.
    """

    # The air of the synthetic meteor is about 5 times denser than the MSIS one, so its mass is larger
    meteor = GravityDragMeteor(18000.0, 120.0, 45.0, 5000.0, T_END, ht_beg=80000.0, air_rotation=True)

    traj = observeMeteor(meteor, gravity_correction=True)
    with contextlib.redirect_stdout(io.StringIO()):
        traj = traj.run()

    return meteor, FragmentFlight(traj)



def solutionTime(time_arr):
    """ Convert times from the beginning of the synthetic meteor to those from the reference time of its
        solved trajectory, which the solver moves to the first point.

    Arguments:
        time_arr: [float or ndarray] Times (s).

    Return:
        [float or ndarray] Times (s).
    """

    return time_arr + (JDT_REF - solvedMeteor()[1].traj.jdt_ref)*86400.0



@functools.lru_cache(maxsize=None)
def separatedFragment():
    """ Integrate the fragment of the synthetic fireball (computed once).

    Return:
        [SeparatedFragment object] The truth.
    """

    return SeparatedFragment(solvedMeteor()[0], T_SEP, K_SEP)



def observeFragment(fragment, stations=FRAGMENT_STATIONS, noise=30.0):
    """ Observe a fragment from its separation, at the Julian date it happened.

    Arguments:
        fragment: [SeparatedFragment object] The fragment.

    Keyword arguments:
        stations: [list] Stations as in SyntheticTrajectory.STATIONS. FRAGMENT_STATIONS by default.
        noise: [float] Noise of the points (arcsec). 30 by default.

    Return:
        [Trajectory object] Trajectory with the observations, not solved.
    """

    return observeMeteor(fragment, stations=stations, noise=noise, seed=2, \
        jdt_ref=JDT_REF + fragment.t_sep/86400.0)



def fragmentPoints(fragment, **kwargs):
    """ Compute the lines of sight to a fragment.

    Arguments:
        fragment: [SeparatedFragment object] The fragment.

    Keyword arguments:
        **kwargs: Keyword arguments of observeFragment().

    Return:
        (station_ids, times, stat, los): [tuple] The lines of sight, as FragmentFlight.fit() takes them.
    """

    observations = observeFragment(fragment, **kwargs).observations

    station_ids = [obs.station_id for obs in observations for _ in obs.time_data]
    times = np.concatenate([obs.time_data for obs in observations]) + fragment.t_sep
    stat = np.vstack([obs.stat_eci_los for obs in observations])
    los = np.vstack([obs.meas_eci_los for obs in observations])

    return station_ids, solutionTime(times), stat, los
