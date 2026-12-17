""" Propagation of objects bound to the Earth with REBOUND, in an Earth-centred frame: REBOUND (IAS15)
    integrates the central gravity of the Earth, REBOUNDx adds its oblateness (the J2 and J4 gravitational
    harmonics), and one REBOUNDx custom force adds the drag of the rotating air and optionally the tides of
    the Moon and the Sun. The drag fades out with height, so one simulation covers both the observed part in
    the air and the orbit above it.

The frame is the Earth-centred inertial frame of date of WMPL (see wmpl.Trajectory.GeocentricForces), the
units are km, km/s and s, and the masses are gravitational parameters (G = 1).

REBOUND and REBOUNDx are optional dependencies of WMPL, imported only when a propagation is made.
"""

from __future__ import print_function, division, absolute_import

import ctypes
import math

import numpy as np
from jplephem.spk import SPK

from wmpl.Config import config
from wmpl.Trajectory.GeocentricForces import DRAG_TOP_HT, GM_EARTH, J2_EARTH, J4_EARTH, MAX_ALONG_TRACK, \
    OMEGA_EARTH, R_EQ_EARTH, R_MEAN_EARTH, dragAccelerationScalar
from wmpl.Utils.Math import hermiteInterpolate
from wmpl.Utils.OSTools import keepSigintHandler
from wmpl.Utils.TrajConversions import EARTH, eciJ2000ToDate, geodeticHeight, jd2DynamicalTimeJDArray


# Gravitational parameters of the Moon and the Sun (km^3/s^2), DE430
GM_MOON = 4902.800066
GM_SUN = 1.32712440041939e11

# Shortest step of the table of the positions of the Moon and the Sun (s), the number of entries above which
#   the step grows for long propagations, and the longest step, at which the linear interpolation moves the
#   Moon by about 20 m
THIRD_BODY_STEP = 60.0
THIRD_BODY_MAX_POINTS = 5000
THIRD_BODY_MAX_STEP = 120.0

# Default step of the stored states, between which the states are interpolated (s)
OUTPUT_STEP = 1.0

# Step of the backward propagation, as a fraction of the time to cross the geocentric distance at the speed
#   of the object, and its limits (s)
BACKWARD_STEP_FRAC = 0.01
BACKWARD_STEP_MIN = 2.0
BACKWARD_STEP_MAX = 600.0

# Limit the radial drop per step (km) when returning to the atmosphere below this height (km)
BACKWARD_AIR_HT = 220.0
BACKWARD_AIR_DROP = 2.5

# Interval of the rotations from J2000 to the frame of date of a long series of positions of the Moon and the
#   Sun, between which the rotation is interpolated (days)
THIRD_BODY_ROTATION_INTERVAL = 1.0

# Smallest step of IAS15 (s), which keeps a stiff propagation deep in the air from stalling
MIN_STEP = 1e-3



def thirdBodyPositions(jd_arr, frame_jd=None):
    """ Compute the positions of the Moon and the Sun relative to the Earth from the DE430 ephemeris, in the
        Earth-centred inertial frame of date.

    Arguments:
        jd_arr: [ndarray] UTC Julian dates. The ephemeris is evaluated at the dynamical time (see
            jd2DynamicalTimeJDArray()) and rotated to the frame of date at the UTC date.

    Keyword arguments:
        frame_jd: [float] The Julian date of one frame of date for all positions, as the fixed axes of a
            propagation from a state at that date. None by default, in which case each position is in the
            frame of its own date.

    Return:
        (moon, sun):
            - moon: [ndarray] Positions of the Moon (km), shape (N, 3).
            - sun: [ndarray] Positions of the Sun (km), shape (N, 3).
    """

    jpl_ephem_data = SPK.open(config.jpl_ephem_file)

    jd_arr = np.atleast_1d(np.asarray(jd_arr, dtype=float))
    jd_dyn_arr = jd2DynamicalTimeJDArray(jd_arr)

    moon_list, sun_list = [], []
    for jd, jd_dyn in zip(jd_arr, jd_dyn_arr):

        # The Earth and the Moon relative to the Earth-Moon barycentre, and the barycentre relative to the Sun
        earth = jpl_ephem_data[3, 399].compute(jd_dyn)
        moon = jpl_ephem_data[3, 301].compute(jd_dyn)
        emb = jpl_ephem_data[0, 3].compute(jd_dyn)
        sun = jpl_ephem_data[0, 10].compute(jd_dyn)

        jd_frame = jd if frame_jd is None else frame_jd
        moon_list.append(eciJ2000ToDate(jd_frame, np.array(moon - earth)))
        sun_list.append(eciJ2000ToDate(jd_frame, np.array(sun - emb - earth)))

    jpl_ephem_data.close()

    return np.array(moon_list), np.array(sun_list)



# Codes of the models of the ballistic coefficient in the compiled force
COEFF_MODEL_CODES = {'constant': 0, 'switch': 1, 'linear': 2, 'ramp': 3}

# The compiled drag force, loaded when it is first needed
_COMPILED_FORCE = {'module': None, 'tried': False}



def compiledForce():
    """ Load the compiled drag force (GeocentricDragCy) and set its constants and the layout of REBOUND, the
        first time it is needed.

    Return:
        [module] The compiled module, or None if it cannot be built or loaded, in which case the force in
            Python is used.
    """

    if _COMPILED_FORCE['tried']:
        return _COMPILED_FORCE['module']

    _COMPILED_FORCE['tried'] = True

    try:
        import rebound

        from wmpl.Utils.CythonBuild import installPyximport
        installPyximport()
        from wmpl.Rebound import GeocentricDragCy

        # The particle and simulation structures differ between REBOUND versions, so take their layout
        #   from the library itself
        GeocentricDragCy.setConstants(EARTH.EQUATORIAL_RADIUS/1000.0, EARTH.POLAR_RADIUS/1000.0, \
            OMEGA_EARTH, R_MEAN_EARTH, MAX_ALONG_TRACK, DRAG_TOP_HT, ctypes.sizeof(rebound.Particle), \
            rebound.Particle.x.offset, rebound.Particle.vx.offset, rebound.Particle.ax.offset, \
            rebound.Particle.r.offset, rebound.Simulation.t.offset)

        _COMPILED_FORCE['module'] = GeocentricDragCy

    except Exception as e:
        print("The compiled drag force is not available, the drag is computed in Python: {:s}".format( \
            repr(e)))

    return _COMPILED_FORCE['module']



def thirdBodyPositionsFast(jd_arr, frame_jd=None):
    """ Compute the positions of the Moon and the Sun relative to the Earth from the DE430 ephemeris, in the
        Earth-centred inertial frame of date, for a long series of Julian dates. The rotation from J2000 to
        the frame of date is computed every THIRD_BODY_ROTATION_INTERVAL days and interpolated linearly
        between, which moves the Moon by about 10 m.

    Arguments:
        jd_arr: [ndarray] UTC Julian dates, see thirdBodyPositions().

    Keyword arguments:
        frame_jd: [float] The Julian date of one frame of date for all positions, see thirdBodyPositions().
            None by default.

    Return:
        (moon, sun):
            - moon: [ndarray] Positions of the Moon (km), shape (N, 3).
            - sun: [ndarray] Positions of the Sun (km), shape (N, 3).
    """

    jd_arr = np.atleast_1d(np.asarray(jd_arr, dtype=float))
    jd_dyn = jd2DynamicalTimeJDArray(jd_arr)

    jpl_ephem_data = SPK.open(config.jpl_ephem_file)
    earth = jpl_ephem_data[3, 399].compute(jd_dyn)
    moon_j2000 = np.atleast_2d((jpl_ephem_data[3, 301].compute(jd_dyn) - earth).T)
    sun_j2000 = np.atleast_2d((jpl_ephem_data[0, 10].compute(jd_dyn) - jpl_ephem_data[0, 3].compute(jd_dyn) \
        - earth).T)
    jpl_ephem_data.close()

    # All in one frame of date
    if frame_jd is not None:
        rot = np.array([eciJ2000ToDate(frame_jd, axis) for axis in np.eye(3)]).T
        return moon_j2000.dot(rot.T), sun_j2000.dot(rot.T)

    # Rotations at regular dates which cover the series
    jd_beg = np.min(jd_arr)
    n_nodes = int(np.floor((np.max(jd_arr) - jd_beg)/THIRD_BODY_ROTATION_INTERVAL)) + 2
    jd_nodes = jd_beg + THIRD_BODY_ROTATION_INTERVAL*np.arange(n_nodes)
    rot_nodes = np.array([np.array([eciJ2000ToDate(jd, axis) for axis in np.eye(3)]).T for jd in jd_nodes])

    # Interpolate the rotation linearly between the two nearest dates
    pos = (jd_arr - jd_beg)/THIRD_BODY_ROTATION_INTERVAL
    idx = np.clip(np.floor(pos).astype(int), 0, n_nodes - 2)
    weight = (pos - idx)[:, None, None]
    rot = (1.0 - weight)*rot_nodes[idx] + weight*rot_nodes[idx + 1]

    moon = np.einsum('nij,nj->ni', rot, moon_j2000)
    sun = np.einsum('nij,nj->ni', rot, sun_j2000)

    return moon, sun



class CompiledSlot(object):
    def __init__(self, module, slot):
        """ The slot of the parameters of one simulation in the compiled force, freed when this object is
            deleted with the other objects the simulation needs.

        Arguments:
            module: [module] The compiled module.
            slot: [int] The slot.
        """

        self.module = module
        self.slot = slot



    def __del__(self):
        """ Free the slot. """

        try:
            self.module.releaseSlot(self.slot)
        except Exception:
            pass



class BallisticCoeffModel(object):
    def __init__(self, model, log_coeff_1, log_coeff_2=0.0, t_switch=0.0, width=1.0, slope=0.0, t_ref=0.0, \
        duration=1.0):
        """ Ballistic coefficient K which changes with time, described by its parameters so that the compiled
            drag force can use it, and callable for the force in Python.

        Arguments:
            model: [str] 'constant', 'switch' (two values with a smooth change at t_switch), 'linear' (the
                log10 changes by slope over the time from t_ref to t_ref + duration, constant outside) or
                'ramp' (K itself changes linearly over that time, by a factor of 10**slope).
            log_coeff_1: [float] Log10 of K (m^2/kg), the first one or the one at t_ref.

        Keyword arguments:
            log_coeff_2: [float] Log10 of the second K, for 'switch'. 0 by default.
            t_switch: [float] Time of the change (s), for 'switch'. 0 by default.
            width: [float] Width of the change (s), for 'switch'. 1 by default.
            slope: [float] Change of the log10 over the duration, for 'linear' and 'ramp'. 0 by default.
            t_ref: [float] Beginning of the change (s), for 'linear' and 'ramp'. 0 by default.
            duration: [float] Duration of the change (s), for 'linear' and 'ramp'. 1 by default.
        """

        self.model = model
        self.log_coeff_1 = float(log_coeff_1)
        self.log_coeff_2 = float(log_coeff_2)
        self.t_switch = float(t_switch)
        self.width = float(width)
        self.slope = float(slope)
        self.t_ref = float(t_ref)
        self.duration = float(duration)



    def __call__(self, t):
        """ Ballistic coefficient K (m^2/kg) at the given time (s). """

        if self.model == 'switch':
            arg = min(max((t - self.t_switch)/self.width, -50.0), 50.0)
            return 10**(self.log_coeff_1 + (self.log_coeff_2 - self.log_coeff_1)/(1.0 + math.exp(-arg)))

        if self.model == 'linear':
            frac = min(max((t - self.t_ref)/self.duration, 0.0), 1.0)
            return 10**(self.log_coeff_1 + self.slope*frac)

        if self.model == 'ramp':
            frac = min(max((t - self.t_ref)/self.duration, 0.0), 1.0)
            return 10**self.log_coeff_1*(1.0 + (10**self.slope - 1.0)*frac)

        return 10**self.log_coeff_1



class GeocentricPropagator(object):
    def __init__(self, atmosphere=None, ballistic_coeff=None, harmonics=True, j4=True, third_bodies=False, \
        jd_ref=None, compiled=True):
        """ Propagator of an object near the Earth.

        Keyword arguments:
            atmosphere: [AtmosphereProfile] Air density profile. None by default, which means no drag.
            ballistic_coeff: [float or function] Ballistic coefficient K (m^2/kg) of the drag equation
                dv/dt = -K*rho*v^2, or a function of the time (s) which returns it. None by default, which
                means no drag.
            harmonics: [bool] Include the oblateness of the Earth (J2, and J4 if j4 is True). True by default.
            j4: [bool] Include the J4 term of the gravity. True by default.
            third_bodies: [bool] Include the tides of the Moon and the Sun. Needs jd_ref. False by default.
            jd_ref: [float] Julian date of the time 0 of the propagation, needed for the tides and for the
                change of the air density along the track. None by default, in which case the time 0 is the
                Julian date of the air density profile.
            compiled: [bool] Compute the drag with the compiled force when it is available, the ballistic
                coefficient is a number or a BallisticCoeffModel, and there are no tides. True by default.
        """

        self.atmosphere = atmosphere
        self.ballistic_coeff = ballistic_coeff
        self.harmonics = harmonics
        self.j4 = j4
        self.third_bodies = third_bodies
        self.jd_ref = jd_ref
        self.compiled = compiled

        if third_bodies and (jd_ref is None):
            raise ValueError("The tides of the Moon and the Sun need the Julian date of the time 0")

        self.third_body_table = None

        # Time of the time 0 of the propagation since the Julian date of the air density profile (s), which
        #   turns the positions into the Earth-fixed frame for the change of the density along the track
        self.atmosphere_dt = 0.0
        if (atmosphere is not None) and (jd_ref is not None):
            self.atmosphere_dt = (jd_ref - atmosphere.jd)*86400.0



    def ballisticCoeffAt(self, t):
        """ Ballistic coefficient at the given time.

        Arguments:
            t: [float] Time (s).

        Return:
            [float] Ballistic coefficient K (m^2/kg), or None if there is no drag.
        """

        if callable(self.ballistic_coeff):
            return self.ballistic_coeff(t)

        return self.ballistic_coeff



    def prepareThirdBodies(self, t_min, t_max):
        """ Tabulate the positions of the Moon and the Sun over the time range of a propagation, in the fixed
            axes of the propagation, the frame of date at the Julian date of the time 0.

        Arguments:
            t_min: [float] Earliest time (s).
            t_max: [float] Latest time (s).
        """

        step = min(max(THIRD_BODY_STEP, (t_max - t_min)/THIRD_BODY_MAX_POINTS), THIRD_BODY_MAX_STEP)
        times = np.arange(t_min - step, t_max + 2*step, step)
        moon, sun = thirdBodyPositionsFast(self.jd_ref + times/86400.0, frame_jd=self.jd_ref)
        self.third_body_table = (times, np.ascontiguousarray(moon), np.ascontiguousarray(sun))
        self.third_body_step = step



    def thirdBodyTableAt(self, t, table):
        """ Interpolate a table of the tides linearly at one time, from the index on its regular step, which
            is much faster than a search on a long table.

        Arguments:
            t: [float] Time (s), within the table.
            table: [ndarray] Positions at the times of the table (km), shape (N, 3).

        Return:
            [ndarray] Position (km).
        """

        times = self.third_body_table[0]
        i = min(max(int((t - times[0])//self.third_body_step), 0), len(times) - 2)
        frac = (t - times[i])/(times[i + 1] - times[i])

        return table[i] + frac*(table[i + 1] - table[i])



    def moonAt(self, t):
        """ Position of the Moon relative to the Earth from the table of the tides.

        Arguments:
            t: [float] Time (s), within the table.

        Return:
            [ndarray] Position of the Moon (km).
        """

        return self.thirdBodyTableAt(t, self.third_body_table[1])



    def thirdBodyAcceleration(self, t, pos):
        """ Compute the tidal acceleration of the Moon and the Sun in the Earth-centred frame.

        Arguments:
            t: [float] Time (s).
            pos: [ndarray] Position of the object (km).

        Return:
            [ndarray] Acceleration (km/s^2).
        """

        _, moon, sun = self.third_body_table

        acc = np.zeros(3)
        for gm, table in [(GM_MOON, moon), (GM_SUN, sun)]:
            body = self.thirdBodyTableAt(t, table)
            diff = body - pos
            acc += gm*(diff/np.linalg.norm(diff)**3 - body/np.linalg.norm(body)**3)

        return acc



    def hasCustomForce(self):
        """ Whether the drag or the tides are included, which REBOUNDx adds as a custom force. """

        return ((self.ballistic_coeff is not None) and (self.atmosphere is not None)) or self.third_bodies



    def customAcceleration(self, t, pos, vel):
        """ Compute the acceleration by the drag and the tides, which the custom force adds.

        Arguments:
            t: [float] Time (s).
            pos: [tuple] Position relative to the centre of the Earth (km).
            vel: [tuple] Inertial velocity (km/s).

        Return:
            [tuple or ndarray] Acceleration (km/s^2).
        """

        acc = (0.0, 0.0, 0.0)

        ballistic_coeff = self.ballisticCoeffAt(t)
        if (ballistic_coeff is not None) and (self.atmosphere is not None):
            acc = dragAccelerationScalar(pos[0], pos[1], pos[2], vel[0], vel[1], vel[2], ballistic_coeff, \
                self.atmosphere, dt=t + self.atmosphere_dt)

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
            (sim, extras): The REBOUND simulation, and the REBOUNDx objects (the extras, the forces and the
                function of the custom force), which the caller must keep while the simulation is used, as the
                C library does not hold Python references to them.
        """

        # REBOUND and REBOUNDx are optional dependencies, imported only when a propagation is made
        try:
            import rebound
            import reboundx
        except ImportError:
            raise ImportError("REBOUND and REBOUNDx are needed to propagate objects bound to the Earth, " \
                "install them with pip install rebound reboundx")

        sim = rebound.Simulation()
        sim.G = 1.0
        sim.integrator = "ias15"

        # Set the minimum step of IAS15 in REBOUND 4 and 5
        if hasattr(sim, 'ri_ias15'):
            sim.ri_ias15.min_dt = MIN_STEP
        elif hasattr(sim.integrator, 'min_dt'):
            sim.integrator.min_dt = MIN_STEP

        sim.t = t0
        sim.add(m=GM_EARTH)
        sim.add(m=0.0, x=pos[0], y=pos[1], z=pos[2], vx=vel[0], vy=vel[1], vz=vel[2])
        sim.N_active = 1

        rebx = reboundx.Extras(sim)
        harmonics = None
        custom = None

        # The oblateness of the Earth, about the z axis of the frame
        if self.harmonics:
            harmonics = rebx.load_force('gravitational_harmonics')
            rebx.add_force(harmonics)
            sim.particles[0].params['R_eq'] = R_EQ_EARTH
            sim.particles[0].params['J2'] = J2_EARTH
            if self.j4:
                sim.particles[0].params['J4'] = J4_EARTH

        _custom = None
        if self.hasCustomForce():

            # The compiled drag force reads its parameters from a slot, whose number is kept in the radius of
            #   the object, and which is freed with the objects returned with the simulation
            slot = self.compiledSlot()
            if slot is not None:
                sim.particles[1].r = float(slot.slot)
                custom = rebx.create_force('wmpl_drag')
                custom.force_type = 'vel'
                custom.update_accelerations = compiledForce().forceAddress()
                rebx.add_force(custom)

                return sim, (rebx, harmonics, custom, slot)

            # Drag and tides on the object, which depend on its velocity
            def _custom(sim_pointer, force, particles, n_particles):

                part = particles[1]
                acc = self.customAcceleration(sim_pointer.contents.t, (part.x, part.y, part.z), \
                    (part.vx, part.vy, part.vz))
                part.ax += acc[0]
                part.ay += acc[1]
                part.az += acc[2]

            custom = rebx.create_force('wmpl_drag')
            custom.force_type = 'vel'
            custom.update_accelerations = _custom
            rebx.add_force(custom)

        return sim, (rebx, harmonics, custom, _custom)



    def compiledSlot(self):
        """ Store the parameters of the drag in the compiled force, if it can be used for this propagation.

        Return:
            [CompiledSlot] The slot of the parameters, or None if the drag is computed in Python.
        """

        if (not self.compiled) or self.third_bodies or (self.atmosphere is None) \
            or (self.ballistic_coeff is None):
            return None

        # A coefficient which is not positive, as zero for no drag, is left to the force in Python
        coeff = self.ballistic_coeff
        if isinstance(coeff, BallisticCoeffModel):
            model = coeff
        elif isinstance(coeff, (int, float, np.floating)) and (coeff > 0) and np.isfinite(coeff):
            model = BallisticCoeffModel('constant', math.log10(coeff))
        else:
            return None

        module = compiledForce()
        if module is None:
            return None

        atm = self.atmosphere
        has_track = atm.hasTrack()
        gradient = None
        if atm.gradient is not None:
            gradient = np.ascontiguousarray(atm.gradient, dtype=np.float64)
        e1 = atm.e1 if has_track else (1.0, 0.0, 0.0)
        e2 = atm.e2 if has_track else (0.0, 1.0, 0.0)
        s_mid = atm.s_mid if has_track else 0.0
        gst = atm.gst if has_track else 0.0

        # The profiles at points along the track of a long track
        node_s, node_log10_rho = None, None
        if atm.node_s is not None:
            node_s = np.ascontiguousarray(atm.node_s, dtype=np.float64)
            node_log10_rho = np.ascontiguousarray(atm.node_log10_rho, dtype=np.float64)

        slot = module.registerParams(np.ascontiguousarray(atm.table_ht, dtype=np.float64), \
            np.ascontiguousarray(atm.table_log10_rho, dtype=np.float64), gradient, e1, e2, s_mid, gst, \
            self.atmosphere_dt, COEFF_MODEL_CODES[model.model], model.log_coeff_1, model.log_coeff_2, \
            model.t_switch, model.width, model.slope, model.t_ref, model.duration, node_s=node_s, \
            node_log10_rho=node_log10_rho)

        if slot < 0:
            return None

        return CompiledSlot(module, slot)



    def stateGrid(self, pos, vel, t0, t_min, t_max, step=OUTPUT_STEP, back_step=None):
        """ Propagate a state backward and forward to cover a time range, storing the states at a regular
            step, from which states at any time in the range are interpolated.

        Arguments:
            pos: [ndarray] Position relative to the centre of the Earth (km).
            vel: [ndarray] Inertial velocity (km/s).
            t0: [float] Time of the state (s).
            t_min: [float] Beginning of the range (s).
            t_max: [float] End of the range (s).

        Keyword arguments:
            step: [float] Step of the stored states (s). OUTPUT_STEP by default.
            back_step: [float] Step before t0 (s). None by default to use step in both directions.

        Return:
            (grid_t, grid_pos, grid_vel): [ndarray] Increasing times (s), positions (km) and velocities
                (km/s).
        """

        grid_t, grid_pos, grid_vel = [t0], [np.asarray(pos, dtype=float)], [np.asarray(vel, dtype=float)]

        # Propagate backward and forward from the time of the state as far as needed
        if t_min < t0:
            if back_step is None:
                back_step = step
            back_t, back_pos, back_vel = self.propagateGrid(pos, vel, t0, t_min, step=back_step)
            grid_t = list(back_t[::-1]) + grid_t[1:]
            grid_pos = list(back_pos[::-1]) + grid_pos[1:]
            grid_vel = list(back_vel[::-1]) + grid_vel[1:]

        if t_max > t0:
            fwd_t, fwd_pos, fwd_vel = self.propagateGrid(pos, vel, t0, t_max, step=step)
            grid_t = grid_t + list(fwd_t[1:])
            grid_pos = grid_pos + list(fwd_pos[1:])
            grid_vel = grid_vel + list(fwd_vel[1:])

        return np.array(grid_t), np.array(grid_pos), np.array(grid_vel)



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

        sim, _extras = self.buildSimulation(pos, vel, t0)
        if t_end < t0:
            sim.dt = -abs(sim.dt)

        positions = np.zeros((len(times), 3))
        velocities = np.zeros((len(times), 3))
        for i, t in enumerate(times):
            if i > 0:
                with keepSigintHandler():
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

        grid = self.stateGrid(pos, vel, t0, np.min(times), np.max(times), step=step)

        return hermiteInterpolate(grid[0], grid[1], grid[2], times)



    def eventCrossing(self, pos, vel, t0, event, t_limit, step=OUTPUT_STEP):
        """ Propagate a state until a function of the state changes its sign, forward or backward in time.

        Arguments:
            pos: [ndarray] Position relative to the centre of the Earth (km).
            vel: [ndarray] Inertial velocity (km/s).
            t0: [float] Time of the state (s).
            event: [function] Function of the position and the velocity which returns a float, whose change of
                sign is the event.
            t_limit: [float] Time at which to stop if the event does not happen (s), before or after t0.

        Keyword arguments:
            step: [float] Step of the stored states (s), within which the event is found by bisection.
                OUTPUT_STEP by default.

        Return:
            (t, pos, vel): Time (s), position (km) and velocity (km/s) of the event, or None if it does not
                happen before t_limit.
        """

        if self.third_bodies:
            self.prepareThirdBodies(min(t0, t_limit), max(t0, t_limit))

        sim, _extras = self.buildSimulation(pos, vel, t0)
        direction = 1.0 if t_limit > t0 else -1.0
        sim.dt = direction*abs(sim.dt)

        # Step until the function changes sign, so the propagation stops at the first event
        times = [t0]
        positions = [np.asarray(pos, dtype=float)]
        velocities = [np.asarray(vel, dtype=float)]
        values = [event(positions[0], velocities[0])]
        while True:

            if direction*(t_limit - times[-1]) <= 0:
                return None

            t_next = times[-1] + direction*min(step, abs(t_limit - times[-1]))
            with keepSigintHandler():
                sim.integrate(t_next, exact_finish_time=1)

            part = sim.particles[1]
            times.append(t_next)
            positions.append(np.array([part.x, part.y, part.z]))
            velocities.append(np.array([part.vx, part.vy, part.vz]))
            values.append(event(positions[-1], velocities[-1]))

            if np.sign(values[-1]) != np.sign(values[-2]):
                break

        times, positions, velocities = np.array(times), np.array(positions), np.array(velocities)
        i = len(times) - 2

        # Find the time of the event on the interpolated segment by bisection
        t_a, t_b = times[i], times[i + 1]
        for _ in range(60):
            t_mid = 0.5*(t_a + t_b)
            pos_mid, vel_mid = hermiteInterpolate(times[i:i + 2], positions[i:i + 2], velocities[i:i + 2], \
                np.array([t_mid]))
            if np.sign(event(pos_mid[0], vel_mid[0])) == np.sign(values[i]):
                t_a = t_mid
            else:
                t_b = t_mid

        t_cross = 0.5*(t_a + t_b)
        pos_c, vel_c = hermiteInterpolate(times[i:i + 2], positions[i:i + 2], velocities[i:i + 2], \
            np.array([t_cross]))

        return t_cross, pos_c[0], vel_c[0]



    def propagateBackward(self, pos, vel, t0, t_limit, stop):
        """ Propagate a state backward in time, storing the states at a step which shrinks close to the
            Earth, until a stop condition is met or t_limit is reached.

        Arguments:
            pos: [ndarray] Position relative to the centre of the Earth (km).
            vel: [ndarray] Inertial velocity (km/s).
            t0: [float] Time of the state (s).
            t_limit: [float] Earliest time (s), before t0.
            stop: [function] Function of the time, position and velocity which returns the reason to stop
                as a string, or None to go on.

        Return:
            (times, positions, velocities, reason): [ndarray] Decreasing times (s), positions (km) and
                velocities (km/s), and the reason of the stop, or 'limit' if t_limit was reached.
        """

        if self.third_bodies:
            self.prepareThirdBodies(t_limit, t0)

        sim, _extras = self.buildSimulation(pos, vel, t0)
        sim.dt = -abs(sim.dt)

        times = [t0]
        positions = [np.asarray(pos, dtype=float)]
        velocities = [np.asarray(vel, dtype=float)]
        reason = 'limit'
        while times[-1] > t_limit:

            # A step short enough to follow the object close to the Earth, and close to the Moon with the
            #   tides
            earth_dist = np.linalg.norm(positions[-1])
            r = earth_dist
            if self.third_bodies:
                r = min(r, np.linalg.norm(positions[-1] - self.moonAt(times[-1])))
            speed = max(np.linalg.norm(velocities[-1]), 1e-3)
            step = min(max(BACKWARD_STEP_FRAC*r/speed, BACKWARD_STEP_MIN), BACKWARD_STEP_MAX)

            # Check for entry before backward drag grows large on a steep return to the atmosphere
            if (self.atmosphere is not None) and (earth_dist < R_EQ_EARTH + BACKWARD_AIR_HT):
                radial_speed = np.dot(positions[-1], velocities[-1])/earth_dist
                if radial_speed > 0:
                    step = min(step, BACKWARD_AIR_DROP/radial_speed)

            t_next = max(times[-1] - step, t_limit)
            with keepSigintHandler():
                sim.integrate(t_next, exact_finish_time=1)

            part = sim.particles[1]
            times.append(t_next)
            positions.append(np.array([part.x, part.y, part.z]))
            velocities.append(np.array([part.vx, part.vy, part.vz]))

            stop_reason = stop(t_next, positions[-1], velocities[-1])
            if stop_reason is not None:
                reason = stop_reason
                break

        return np.array(times), np.array(positions), np.array(velocities), reason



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

        return self.eventCrossing(pos, vel, t0, lambda p, v: float(geodeticHeight(p)) - height, t_limit, \
            step=step)



    def apsisCrossing(self, pos, vel, t0, t_limit, step=OUTPUT_STEP):
        """ Propagate a state until the object passes an apsis (apogee or perigee), where its radial velocity
            changes sign, forward or backward in time.

        Arguments:
            pos: [ndarray] Position relative to the centre of the Earth (km).
            vel: [ndarray] Inertial velocity (km/s).
            t0: [float] Time of the state (s).
            t_limit: [float] Time at which to stop if no apsis is passed (s), before or after t0.

        Keyword arguments:
            step: [float] Step of the stored states (s). OUTPUT_STEP by default.

        Return:
            (t, pos, vel): Time (s), position (km) and velocity (km/s) at the apsis, or None if none is passed
                before t_limit.
        """

        return self.eventCrossing(pos, vel, t0, lambda p, v: float(np.dot(p, v)), t_limit, step=step)
