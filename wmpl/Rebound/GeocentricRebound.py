""" Propagation of objects bound to the Earth with REBOUND, in an Earth-centred frame: the central gravity of
    the Earth is integrated by REBOUND (IAS15), and the oblateness of the Earth (J2, J4), the drag of the
    rotating air and optionally the tides of the Moon and the Sun are added as additional forces.

The frame is the Earth-centred inertial frame of date of WMPL (see wmpl.Trajectory.GeocentricForces), the
units are km, km/s and s, and the masses are gravitational parameters (G = 1).

REBOUNDx is not used here: it owns the additional forces of the simulation, so its gravitational harmonics
cannot be combined with the drag, and the J2 and J4 terms are added with the drag instead.
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import rebound
from jplephem.spk import SPK

from wmpl.Config import config
from wmpl.Trajectory.GeocentricForces import GM_EARTH, geodeticHeight, perturbingAccelerationScalar
from wmpl.Utils.TrajConversions import eciJ2000ToDate


# Gravitational parameters of the Moon and the Sun (km^3/s^2), DE430
GM_MOON = 4902.800066
GM_SUN = 1.32712440041939e11

# Step of the table of the positions of the Moon and the Sun (s)
THIRD_BODY_STEP = 60.0

# Default step of the stored states, between which the states are interpolated (s)
OUTPUT_STEP = 1.0

# Smallest step of IAS15 (s), which keeps a stiff propagation deep in the air from stalling
MIN_STEP = 1e-3



def thirdBodyPositions(jd_arr):
    """ Compute the positions of the Moon and the Sun relative to the Earth from the DE430 ephemeris, in the
        Earth-centred inertial frame of date.

    Arguments:
        jd_arr: [ndarray] Julian dates (TDB is taken as UTC, a difference of about a minute which is
            negligible for the tides).

    Return:
        (moon, sun):
            - moon: [ndarray] Positions of the Moon (km), shape (N, 3).
            - sun: [ndarray] Positions of the Sun (km), shape (N, 3).
    """

    jpl_ephem_data = SPK.open(config.jpl_ephem_file)

    moon_list, sun_list = [], []
    for jd in np.atleast_1d(jd_arr):

        # The Earth and the Moon relative to the Earth-Moon barycentre, and the barycentre relative to the Sun
        earth = jpl_ephem_data[3, 399].compute(jd)
        moon = jpl_ephem_data[3, 301].compute(jd)
        emb = jpl_ephem_data[0, 3].compute(jd)
        sun = jpl_ephem_data[0, 10].compute(jd)

        moon_list.append(eciJ2000ToDate(jd, np.array(moon - earth)))
        sun_list.append(eciJ2000ToDate(jd, np.array(sun - emb - earth)))

    jpl_ephem_data.close()

    return np.array(moon_list), np.array(sun_list)



class GeocentricPropagator(object):
    def __init__(self, atmosphere=None, beta=None, j4=True, third_bodies=False, jd_ref=None):
        """ Propagator of an object near the Earth.

        Keyword arguments:
            atmosphere: [AtmosphereProfile] Air density profile. None by default, which means no drag.
            beta: [float or function] Ballistic coefficient (kg/m^2), or a function of the time (s) which
                returns it. None by default, which means no drag.
            j4: [bool] Include the J4 term of the gravity. True by default.
            third_bodies: [bool] Include the tides of the Moon and the Sun. Needs jd_ref. False by default.
            jd_ref: [float] Julian date of the time 0 of the propagation. None by default.
        """

        self.atmosphere = atmosphere
        self.beta = beta
        self.j4 = j4
        self.third_bodies = third_bodies
        self.jd_ref = jd_ref

        if third_bodies and (jd_ref is None):
            raise ValueError("The tides of the Moon and the Sun need the Julian date of the time 0")

        self.third_body_table = None



    def betaAt(self, t):
        """ Ballistic coefficient at the given time.

        Arguments:
            t: [float] Time (s).

        Return:
            [float] Ballistic coefficient (kg/m^2), or None if there is no drag.
        """

        if callable(self.beta):
            return self.beta(t)

        return self.beta



    def prepareThirdBodies(self, t_min, t_max):
        """ Tabulate the positions of the Moon and the Sun over the time range of a propagation.

        Arguments:
            t_min: [float] Earliest time (s).
            t_max: [float] Latest time (s).
        """

        times = np.arange(t_min - THIRD_BODY_STEP, t_max + 2*THIRD_BODY_STEP, THIRD_BODY_STEP)
        moon, sun = thirdBodyPositions(self.jd_ref + times/86400.0)
        self.third_body_table = (times, moon, sun)



    def thirdBodyAcceleration(self, t, pos):
        """ Compute the tidal acceleration of the Moon and the Sun in the Earth-centred frame.

        Arguments:
            t: [float] Time (s).
            pos: [ndarray] Position of the object (km).

        Return:
            [ndarray] Acceleration (km/s^2).
        """

        times, moon, sun = self.third_body_table

        acc = np.zeros(3)
        for gm, table in [(GM_MOON, moon), (GM_SUN, sun)]:
            body = np.array([np.interp(t, times, table[:, k]) for k in range(3)])
            diff = body - pos
            acc += gm*(diff/np.linalg.norm(diff)**3 - body/np.linalg.norm(body)**3)

        return acc



    def additionalAcceleration(self, t, pos, vel):
        """ Compute the acceleration other than the central gravity of the Earth.

        Arguments:
            t: [float] Time (s).
            pos: [tuple] Position relative to the centre of the Earth (km).
            vel: [tuple] Inertial velocity (km/s).

        Return:
            [tuple or ndarray] Acceleration (km/s^2).
        """

        # The oblateness and drag terms only, as REBOUND integrates the central term
        acc = perturbingAccelerationScalar(pos[0], pos[1], pos[2], vel[0], vel[1], vel[2], \
            beta=self.betaAt(t), atmosphere=self.atmosphere, j4=self.j4)

        if self.third_bodies:
            return np.array(acc) + self.thirdBodyAcceleration(t, np.asarray(pos))

        return acc



    def buildSimulation(self, pos, vel, t0):
        """ Make a REBOUND simulation with the Earth at the origin and the object as a test particle.

        Arguments:
            pos: [ndarray] Position of the object relative to the centre of the Earth (km).
            vel: [ndarray] Inertial velocity of the object (km/s).
            t0: [float] Time of the state (s).

        Return:
            [rebound.Simulation] The simulation.
        """

        sim = rebound.Simulation()
        sim.G = 1.0
        sim.integrator = "ias15"
        sim.ri_ias15.min_dt = MIN_STEP
        sim.t = t0
        sim.add(m=GM_EARTH)
        sim.add(m=0.0, x=pos[0], y=pos[1], z=pos[2], vx=vel[0], vy=vel[1], vz=vel[2])
        sim.N_active = 1

        # Keep the Earth at the origin, as the object has no mass
        def _forces(sim_pointer):

            sim_c = sim_pointer.contents
            part = sim_c.particles[1]
            acc = self.additionalAcceleration(sim_c.t, (part.x, part.y, part.z), (part.vx, part.vy, part.vz))
            part.ax += acc[0]
            part.ay += acc[1]
            part.az += acc[2]

        sim.additional_forces = _forces
        sim.force_is_velocity_dependent = 1

        # Keep a reference to the callback, which REBOUND does not hold
        sim._wmpl_forces = _forces

        return sim



    def propagateGrid(self, pos, vel, t0, t_end, step=OUTPUT_STEP):
        """ Propagate a state to the given time, storing the states at a regular step.

        Arguments:
            pos: [ndarray] Position relative to the centre of the Earth (km).
            vel: [ndarray] Inertial velocity (km/s).
            t0: [float] Time of the state (s).
            t_end: [float] Time to propagate to (s), before or after t0.

        Keyword arguments:
            step: [float] Step of the stored states (s). OUTPUT_STEP by default.

        Return:
            (times, positions, velocities): [ndarray] Times (s) in the direction of the propagation, positions
                (km) and velocities (km/s) at these times, including t0 and t_end.
        """

        if self.third_bodies and ((self.third_body_table is None) \
            or (min(t0, t_end) < self.third_body_table[0][0]) \
            or (max(t0, t_end) > self.third_body_table[0][-1])):
            self.prepareThirdBodies(min(t0, t_end), max(t0, t_end))

        n_steps = max(1, int(np.ceil(abs(t_end - t0)/step)))
        times = np.linspace(t0, t_end, n_steps + 1)

        sim = self.buildSimulation(pos, vel, t0)
        if t_end < t0:
            sim.dt = -abs(sim.dt)

        positions = np.zeros((len(times), 3))
        velocities = np.zeros((len(times), 3))
        for i, t in enumerate(times):
            if i > 0:
                sim.integrate(t, exact_finish_time=1)

            part = sim.particles[1]
            positions[i] = (part.x, part.y, part.z)
            velocities[i] = (part.vx, part.vy, part.vz)

        return times, positions, velocities



    def statesAtTimes(self, pos, vel, t0, times, step=OUTPUT_STEP):
        """ Propagate a state to the given times, before and after the time of the state, interpolating the
            stored states with cubic Hermite polynomials.

        Arguments:
            pos: [ndarray] Position relative to the centre of the Earth (km).
            vel: [ndarray] Inertial velocity (km/s).
            t0: [float] Time of the state (s).
            times: [ndarray] Times to compute the states at (s).

        Keyword arguments:
            step: [float] Step of the stored states (s). OUTPUT_STEP by default.

        Return:
            (positions, velocities): [ndarray] Positions (km) and velocities (km/s), shape (N, 3).
        """

        times = np.atleast_1d(np.asarray(times, dtype=float))

        # At the time of the state itself there is nothing to propagate
        if np.all(times == t0):
            return np.tile(np.asarray(pos, dtype=float), (len(times), 1)), \
                np.tile(np.asarray(vel, dtype=float), (len(times), 1))

        grid_t, grid_pos, grid_vel = [t0], [np.asarray(pos, dtype=float)], [np.asarray(vel, dtype=float)]

        # Propagate backward and forward from the time of the state as far as needed
        if np.min(times) < t0:
            back_t, back_pos, back_vel = self.propagateGrid(pos, vel, t0, np.min(times), step=step)
            grid_t = list(back_t[::-1]) + grid_t[1:]
            grid_pos = list(back_pos[::-1]) + grid_pos[1:]
            grid_vel = list(back_vel[::-1]) + grid_vel[1:]

        if np.max(times) > t0:
            fwd_t, fwd_pos, fwd_vel = self.propagateGrid(pos, vel, t0, np.max(times), step=step)
            grid_t = grid_t + list(fwd_t[1:])
            grid_pos = grid_pos + list(fwd_pos[1:])
            grid_vel = grid_vel + list(fwd_vel[1:])

        return hermiteInterpolate(np.array(grid_t), np.array(grid_pos), np.array(grid_vel), times)



    def heightCrossing(self, pos, vel, t0, height, t_limit, step=OUTPUT_STEP):
        """ Propagate a state until the object crosses the given height, forward or backward in time.

        Arguments:
            pos: [ndarray] Position relative to the centre of the Earth (km).
            vel: [ndarray] Inertial velocity (km/s).
            t0: [float] Time of the state (s).
            height: [float] Height above the ellipsoid (km).
            t_limit: [float] Time at which to stop if the height is not crossed (s), before or after t0.

        Keyword arguments:
            step: [float] Step of the stored states (s). OUTPUT_STEP by default.

        Return:
            (t, pos, vel): Time (s), position (km) and velocity (km/s) at the crossing, or None if the height
                is not crossed before t_limit.
        """

        if self.third_bodies:
            self.prepareThirdBodies(min(t0, t_limit), max(t0, t_limit))

        sim = self.buildSimulation(pos, vel, t0)
        direction = 1.0 if t_limit > t0 else -1.0
        sim.dt = direction*abs(sim.dt)

        # Step until the height difference changes sign, so the propagation stops at the first crossing
        times = [t0]
        positions = [np.asarray(pos, dtype=float)]
        velocities = [np.asarray(vel, dtype=float)]
        heights = [float(geodeticHeight(positions[0])) - height]
        while True:

            if direction*(t_limit - times[-1]) <= 0:
                return None

            t_next = times[-1] + direction*min(step, abs(t_limit - times[-1]))
            sim.integrate(t_next, exact_finish_time=1)

            part = sim.particles[1]
            times.append(t_next)
            positions.append(np.array([part.x, part.y, part.z]))
            velocities.append(np.array([part.vx, part.vy, part.vz]))
            heights.append(float(geodeticHeight(positions[-1])) - height)

            if np.sign(heights[-1]) != np.sign(heights[-2]):
                break

        times, positions, velocities = np.array(times), np.array(positions), np.array(velocities)
        i = len(times) - 2

        # Find the time of the crossing on the interpolated segment by bisection
        t_a, t_b = times[i], times[i + 1]
        for _ in range(60):
            t_mid = 0.5*(t_a + t_b)
            pos_mid, _ = hermiteInterpolate(times[i:i + 2], positions[i:i + 2], velocities[i:i + 2], \
                np.array([t_mid]))
            if np.sign(geodeticHeight(pos_mid[0]) - height) == np.sign(heights[i]):
                t_a = t_mid
            else:
                t_b = t_mid

        t_cross = 0.5*(t_a + t_b)
        pos_c, vel_c = hermiteInterpolate(times[i:i + 2], positions[i:i + 2], velocities[i:i + 2], \
            np.array([t_cross]))

        return t_cross, pos_c[0], vel_c[0]



def hermiteInterpolate(grid_t, grid_pos, grid_vel, times):
    """ Interpolate states between stored ones with cubic Hermite polynomials, which use the positions and the
        velocities at both ends of an interval.

    Arguments:
        grid_t: [ndarray] Times of the stored states (s), monotonic.
        grid_pos: [ndarray] Positions of the stored states (km), shape (M, 3).
        grid_vel: [ndarray] Velocities of the stored states (km/s), shape (M, 3).
        times: [ndarray] Times to interpolate at (s), within the stored ones.

    Return:
        (positions, velocities): [ndarray] Interpolated positions (km) and velocities (km/s), shape (N, 3).
    """

    # Sort the grid by time, as a backward propagation stores it in reverse
    order = np.argsort(grid_t)
    grid_t, grid_pos, grid_vel = grid_t[order], grid_pos[order], grid_vel[order]

    i = np.clip(np.searchsorted(grid_t, times, side='right') - 1, 0, len(grid_t) - 2)
    h = (grid_t[i + 1] - grid_t[i])[:, None]
    s = ((times - grid_t[i])[:, None])/h

    p0, p1 = grid_pos[i], grid_pos[i + 1]
    m0, m1 = grid_vel[i]*h, grid_vel[i + 1]*h

    h00 = 2*s**3 - 3*s**2 + 1
    h10 = s**3 - 2*s**2 + s
    h01 = -2*s**3 + 3*s**2
    h11 = s**3 - s**2

    positions = h00*p0 + h10*m0 + h01*p1 + h11*m1

    # Derivatives of the basis functions give the velocities
    d00 = 6*s**2 - 6*s
    d10 = 3*s**2 - 4*s + 1
    d01 = -6*s**2 + 6*s
    d11 = 3*s**2 - 2*s

    velocities = (d00*p0 + d10*m0 + d01*p1 + d11*m1)/h

    return positions, velocities
