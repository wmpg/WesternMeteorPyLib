""" Implementations of frequently used equations. """

from __future__ import print_function, division, absolute_import

import warnings

import numpy as np
import scipy.integrate

# Import the correct scipy.integrate.trapezoid function
try:
    from scipy.integrate import trapezoid
except ImportError:
    from scipy.integrate import trapz as trapezoid

from wmpl.Utils.AtmosphereDensity import getAtmDensity_vect
from wmpl.Utils.GeoidHeightEGM96 import mslToWGS84Height, wgs84toMSLHeight
from wmpl.Utils.TrajConversions import EARTH, G, ecef2ENU, ecef2LatLonAlt, enu2ECEF, latLonAlt2ECEF


# Product of the drag coefficient Gamma and the shape factor A assumed for the masses of fireballs by default
GAMMA_A = 0.78

# Default single-body ablation coefficient for chondritic fireballs (s^2/m^2, i.e. 0.005 s^2/km^2)
ABLATION_COEFF_CHONDRITE = 5e-9

# Mapping of luminous efficiency model names to the integer lum_eff_type codes used by
# wmpl.MetSim.MetSimErosionCyTools.luminousEfficiency().
LUM_EFF_MODELS = {
    'constant':          0,
    'rc2001':            1,  # ReVelle & Ceplecha (2001), Type I
    'rc2001_t1':         1,
    'rc2001_t2':         2,
    'rc2001_t3':         3,
    'borovicka2013':     4,  # Borovicka et al. (2013), Kosice
    'kosice':            4,
    'camo':              5,  # CAMO faint meteors (Subasinghe 2018 & Brown 2020)
    'ceplecha_mccrosky': 6,  # Ceplecha & McCrosky (1976)
    'cm1976':            6,
    'borovicka2020':     7,  # Borovicka et al. (2020), Two strengths
    'pecina_ceplecha':   8,  # Pecina & Ceplecha (1983)
    'pc1983':            8,
    'rc2001_velocity':   9,
    'borovicka2026':    10,
    'iron':             10,
}


def dynamicPressure(lat, lon, height, jd, velocity, gamma=1.0, atm_dens=None):
    """ Calculate dynamic pressure at the given point on meteor's trajectory. 

    Either a single set of values can be given (i.e. every argument is a float number), or all arguments 
    must be numpy arrays.
        
    Arguments:
        lat: [float] Latitude of the meteor (radians).
        lon: [float] Longitude of the meteor (radians).
        height: [float] Height of the meteor (meters).
        jd: [float] Julian date of the meteor.
        velocity: [float] Velocity of the meteor (m/s).

    Keyword arguments:
        gamma: [flot] Drag coefficient. 1 by default.
        atm_dens: [float or ndarray] Air density at the points (kg/m^3), e.g. from an atmosphere profile. If
            None, the density of the MSIS model is used. None by default.


    Return:
        dyn_pressure: [float] Dynamic pressure in Pascals.

    """

    # Get the atmospheric densities at every heights, unless they are given
    if atm_dens is None:
        atm_dens = getAtmDensity_vect(lat, lon, height, jd)

    # Calculate the dynamic pressure
    dyn_pressure = atm_dens*gamma*velocity**2

    return dyn_pressure


def dynamicMass(bulk_density, lat, lon, height, jd, velocity, decel, gamma=1.0, shape_factor=1.21, \
    atm_dens=None):
    """ Calculate dynamic mass at the given point on meteor's trajectory. 
    
    Either a single set of values can be given (i.e. every argument is a float number), or all arguments 
    must be numpy arrays.
        
    Arguments:
        bulk_density: [float] Bulk density of the meteoroid in kg/m^3.
        lat: [float] Latitude of the meteor (radians).
        lon: [float] Longitude of the meteor (radians).
        height: [float] Height of the meteor (meters).
        jd: [float] Julian date of the meteor.
        velocity: [float] Velocity of the meteor (m/s).
        decel: [float] Deceleration in m/s^2.

    Keyword arguments:
        gamma: [flot] Drag coefficient. 1 by default.
        shape_factor: [float] Shape factor of the body. 1.21 (sphere) by default, for faint meteors. For
            fireballs, use gamma = 1 and shape_factor = GAMMA_A (0.78), as the fireball tools in WMPL
            do. Other values:
            - sphere      = 1.21
            - hemisphere  = 1.92
            - cube        = 1.0
            - brick 2:3:5 = 1.55
        atm_dens: [float] Air density at the point (kg/m^3), e.g. from an atmosphere profile. If None, the
            density of the MSIS model is used. None by default.

    Return:
        dyn_mass: [float] Dynamic mass in kg.


    """

    # Calculate the atmosphere density at the given point, unless it is given
    if atm_dens is None:
        atm_dens = getAtmDensity_vect(lat, lon, height, jd)

    # Calculate the dynamic mass
    dyn_mass = (1.0/(bulk_density**2))*((gamma*shape_factor*(velocity**2)*atm_dens)/decel)**3

    return dyn_mass


def ballisticCoeffMass(ballistic_coeff, bulk_density, gamma_a):
    """ Calculate the mass of a body from its ballistic coefficient K = Gamma*A/(m^(1/3)*rho_m^(2/3)), the
        coefficient of the drag equation dv/dt = -K*rho_atm*v^2. This is the dynamic mass, as
        K = decel/(rho_atm*v^2).

    Arguments:
        ballistic_coeff: [float or ndarray] Ballistic coefficient K (m^2/kg).
        bulk_density: [float] Bulk density of the body (kg/m^3).
        gamma_a: [float] Product of the drag coefficient Gamma and the shape factor A.

    Return:
        [float or ndarray] Mass (kg).
    """

    return (gamma_a/(ballistic_coeff*bulk_density**(2.0/3)))**3


def calcIntensity(mag_abs, P_0m=840.0):
    """ Calculate the radiated power (intensity) from absolute magnitudes.

    Arguments:
        mag_abs: [float or ndarray] Absolute magnitudes.

    Keyword arguments:
        P_0m: [float] Power of a zero-magnitude meteor (W). See calcRadiatedEnergy() for details.

    Return:
        intens: [float or ndarray] Radiated power (W).

    """

    return P_0m*10**(-0.4*mag_abs)


def calcRadiatedEnergy(time, mag_abs, P_0m=840.0):
    """ Calculate the radiated energy given the light curve.

    Arguments:
        time: [ndarray] Time of individual magnitude measurement (s).
        mag_abs: [nadrray] Absolute magnitudes (i.e. apparent meteor magnitudes @100km).

    Keyword arguments:
        P_0m: [float] Power output of a zero absolute magnitude meteor. 840W by default, as that is the R
            bandpass for a T = 4500K black body meteor. See: Weryk & Brown, 2013 - "Simultaneous radar and 
            video meteors - II. Photometry and ionisation" for more details.

    Return:
        initens_int: [float] Total radiated energy (J).

    """


    # Calculate the intensities from absolute magnitudes
    intens = calcIntensity(mag_abs, P_0m=P_0m)

    # # Interpolate I
    # intens_interpol = scipy.interpolate.PchipInterpolator(time, intens)

    # x_data = np.linspace(np.min(time), np.max(time), 1000)
    # plt.plot(x_data, intens_interpol(x_data))
    # plt.scatter(time, intens/(velocity**2))
    # plt.show()

    # Integrate the interpolated I
    #intens_int = intens_interpol.integrate(np.min(time), np.max(time))

    # Integrate with the trapezoidal rule, as Simpson's rule can go negative on unevenly spaced points
    intens_int = trapezoid(intens, x=time)

    return intens_int


def calcMass(time, mag_abs, velocity, tau=0.007, P_0m=840.0, lum_eff_mass=-1, v_init=None, lum_eff=0.7):
    """ Calculates the mass of a meteoroid from the time and absolute magnitude.

    Arguments:
        time: [ndarray] Time of individual magnitude measurement (s).
        mag_abs: [ndarray] Absolute magnitudes (i.e. apparent meteor magnitudes @100km).
        velocity: [float or ndarray] Average velocity of the meteor, or velocity at every point of the meteor
            in m/s.

    Keyword arguments:
        tau: [float or int or str] Luminous efficiency selector.
            - float: constant luminous efficiency as a ratio (not percent!). 0.007 (i.e. 0.7%) by default
              (Ceplecha & McCrosky, 1976).
            - int (Python or numpy integer): velocity-dependent lum_eff_type code passed to
              wmpl.MetSim.MetSimErosionCyTools.luminousEfficiency() (0 - constant, 1/2/3 - ReVelle &
              Ceplecha 2001 Type I/II/III, 4 - Borovicka 2013, 5 - CAMO, 6 - Ceplecha & McCrosky 1976,
              7 - Borovicka 2020, 8 - Pecina & Ceplecha 1983, 9 - ReVelle & Ceplecha 2001 velocity term,
              10 - Borovicka 2026 irons). tau is then computed per velocity point.
              Code 0 ('constant') is always 0.7%: give another constant efficiency as a float. Code 9 is
              scaled to lum_eff at 15 km/s.
            - str: model name mapped to the above codes (see LUM_EFF_MODELS), e.g. 'rc2001'.
        P_0m: [float] Power output of a zero absolute magnitude meteor. 840W by default, as that is the R
            bandpass for a T = 4500K black body meteor. See: Weryk & Brown, 2013 - "Simultaneous radar and
            video meteors - II. Photometry and ionisation" for more details.
            NOTE: the RC2001, Ceplecha & McCrosky 1976, Borovicka 2013 (Kosice), Borovicka 2020 and
            Pecina-Ceplecha models are paired with a zero-magnitude power of P_0m = 1500 W (Borovicka et
            al. 2013, p. 1768, after Ceplecha et al. 1998, p. 365; Borovicka et al. 2022; the cm1976 law
            has 1500 W baked into its unit conversion in luminousEfficiency()); set P_0m accordingly when
            using those models. A warning is raised if a different P_0m is used with them. The same holds
            for the RC2001 velocity term and the Borovicka 2026 irons model (Borovicka et al. 2026, Sect. 6).
        lum_eff_mass: [float] Meteoroid mass (kg) at which the mass-dependent luminous efficiency models
            are evaluated. Ignored for a float tau and for the models without a mass term (0, 6, 8, 9 and 10).
            - -1 (default): the mass is iterated to self-consistency (compute mass -> recompute tau ->
              repeat until convergence).
            - >= 0: the models are evaluated at this fixed mass. 0 does not switch the mass term off, it
              takes its small-mass limit (tanh -> -1): RC2001 Type I at 20 km/s gives tau = 1.39% at
              0 kg and 4.38% at 1 kg. The mass term vanishes at 1 kg for RC2001 and Borovicka 2013 and
              2020, and at 1 mg for CAMO.
        v_init: [float or None] Pre-atmospheric velocity (m/s) used by the ReVelle & Ceplecha (2001)
            deceleration correction in the luminous efficiency calculation. Only affects the RC2001
            models of types 1, 2 and 3. Default is None.
            - None: the deceleration correction is not applied.
            - -1: estimate the pre-atmospheric velocity as the median velocity over the first 25% of
              points (robust to measurement noise). Requires a velocity array.
            - >0: use the supplied value as the pre-atmospheric velocity.
            The correction is held at its dv = 0.1 km/s value for velocities within 0.1 km/s of
            v_init or above it (see luminousEfficiency() for details).
            NOTE: the velocity array should represent a fitted deceleration curve (i.e. a physically
            consistent monotonic velocity evolution) rather than individual noisy measurements.
        lum_eff: [float] Reference efficiency at 15 km/s for type 9 (percent). 0.7 by default.
            Ignored for the other models and a constant tau.

    Return:
        mass: [float] Photometric mass of the meteoroid in kg.

    """

    # Theory:
    # I = P_0m*10^(-0.4*M_abs)
    #
    # General (velocity and/or tau vary along the trajectory):
    #   M = integral(2*I/(tau*v^2) dt)
    #
    # For constant velocity and luminous efficiency this reduces to:
    #   M = (2/(tau*v^2))*integral(I dt)
    #
    # If tau is constant but velocity varies along the trajectory:
    #   M = (2/tau)*integral(I/v^2 dt)

    if len(time) != len(mag_abs):
        raise ValueError("time and mag_abs must have the same length.")

    # If a velocity array is given, it must have the same length as the photometric measurements
    if np.ndim(velocity) > 0 and len(velocity) != len(time):
        raise ValueError("Velocity array length ({:d}) does not match the number of time/magnitude "
            "measurements ({:d}).".format(len(velocity), len(time)))

    if lum_eff_mass < 0 and lum_eff_mass != -1:
        raise ValueError("lum_eff_mass must be >= 0, or -1 for self-consistent iteration.")

    # Constant luminous efficiency (tau given directly as a ratio), as a numpy integer is a model code
    if not isinstance(tau, str) and not isinstance(tau, (bool, int, np.integer)):

        # Constant velocity
        if np.ndim(velocity) == 0:
            intens_int = calcRadiatedEnergy(time, mag_abs, P_0m=P_0m)
            return (2.0/(tau*float(velocity)**2))*intens_int

        # Velocity array
        else:
            intens = calcIntensity(mag_abs, P_0m=P_0m)
            vel_arr = np.asarray(velocity, dtype=float)
            dm_dt = 2.0*intens/(tau*vel_arr**2)
            return trapezoid(dm_dt, x=time)

    # Velocity-dependent model: resolve the lum_eff_type code.
    if isinstance(tau, str):
        key = tau.strip().lower()
        if key not in LUM_EFF_MODELS:
            raise ValueError("Unknown luminous efficiency model: {!r}".format(tau))
        lum_eff_type = LUM_EFF_MODELS[key]
    else:
        lum_eff_type = int(tau)

    # These models are calibrated for a zero-magnitude power of 1500 W (see the P_0m docstring note),
    #   so warn if a different value is used with them
    if (lum_eff_type in [1, 2, 3, 4, 6, 7, 8, 9, 10]) and (P_0m != 1500.0):
        warnings.warn("The chosen luminous efficiency model (lum_eff_type={:d}) is calibrated for "
            "a zero-magnitude power of P_0m = 1500 W, but P_0m = {:g} W was given. "
            "No correction is applied - the radiated power will be off by a factor of {:.2f} "
            "compared to using the calibrated value, and so will the mass at a fixed luminous "
            "efficiency (a mass-dependent efficiency iterated with lum_eff_mass=-1 changes it "
            "further).".format(lum_eff_type, P_0m, P_0m/1500.0))

    # Compute the luminous efficiency using an analytical velocity-dependent function.
    from wmpl.Utils.CythonBuild import installPyximport
    installPyximport()
    from wmpl.MetSim.MetSimErosionCyTools import luminousEfficiency

    # Radiated power at every measurement point
    intens = calcIntensity(mag_abs, P_0m=P_0m)


    # Convert velocity to an array for the velocity-dependent luminous efficiency calculations.
    vel_arr = np.atleast_1d(np.asarray(velocity, dtype=float))

    # Resolve the pre-atmospheric velocity used by the ReVelle & Ceplecha (2001) deceleration
    # correction (only affects the RC2001 models, types 1-3)
    if v_init is None:

        # Disable the deceleration correction
        v_init_eff = -1.0

    elif v_init == -1:

        # A scalar velocity carries no deceleration information to estimate v_init from
        if np.ndim(velocity) == 0:
            raise ValueError("v_init=-1 requires a velocity array to estimate the pre-atmospheric "
                "velocity.")

        # Estimate the pre-atmospheric velocity as the median velocity over the first 25% of points,
        # which is robust to measurement noise (unlike e.g. the maximum velocity)
        v_init_eff = float(np.median(vel_arr[:max(1, len(vel_arr)//4)]))

    elif v_init > 0:

        v_init_eff = float(v_init)

        # The deceleration correction is floored for velocities within 0.1 km/s of v_init, so warn
        # if the given v_init leaves the fastest points on the floor
        if v_init_eff < np.max(vel_arr) + 100:
            print("WARNING: v_init = {:.1f} m/s is within 100 m/s of the maximum given velocity. "
                "The ReVelle & Ceplecha (2001) deceleration correction will be held at its floor "
                "at the fastest points.".format(v_init_eff))

    else:
        raise ValueError("v_init must be None, -1 (automatic estimate), or > 0, "
            "got {}".format(v_init))

    def _mass_for(mass_assumed):
        """ Compute the photometric mass given an assumed meteoroid mass for the lum. eff. models. """

        # Evaluate the efficiency at each speed
        reference = lum_eff if lum_eff_type == 9 else 0.7
        tau_arr = np.array([luminousEfficiency(lum_eff_type, reference, v, mass_assumed, v_init_eff) \
            for v in vel_arr])

        # Integrate the instantaneous mass-loss rate dm/dt = 2*I/(tau*v^2)
        dm_dt = 2.0*intens/(tau_arr*vel_arr**2)

        return trapezoid(dm_dt, x=time)


    # Neither the velocity model nor the iron model depends on mass
    if lum_eff_type in (9, 10):
        return _mass_for(1.0)

    # Evaluate the model at the given mass
    if lum_eff_mass >= 0:
        return _mass_for(lum_eff_mass)

    # Otherwise iterate to a self-consistent mass: the luminous efficiency depends on the mass, which
    # is the quantity being solved for. Convergence is measured as a fraction of the first mass
    # estimate, so it behaves consistently across orders of magnitude (e.g. ~1e-7 kg meteoroids) and
    # does not divide by an evolving (possibly tiny) iterate.
    rel_tol = 1e-4

    # Seed the iteration with the luminous efficiency evaluated at a mass of 1 kg. The mass term of
    # the models is bounded, so this seed lands within a small factor of the true mass at any scale.
    mass = _mass_for(1.0)
    mass_ref = abs(mass)

    for _ in range(50):
        mass_new = _mass_for(mass)
        if abs(mass_new - mass) < rel_tol*mass_ref:
            mass = mass_new
            break
        mass = mass_new
    else:
        print("WARNING: luminous efficiency self-consistency iteration did not converge "
            "after 50 iterations.")

    return mass


def calcKB(lat, lon, ht_beg, jd, v, zenith_angle, gmn_correction=False):
    """ Calculate the Celpecha (1958) KB parameter.
    
    Arguments:
        lat: [float] Latitude of the meteor (radians).
        lon: [float] Longitude of the meteor (radians).
        ht_beg: [float] Beginning height of the meteor (meters).
        jd: [float] Julian date of the meteor.
        v: [float] Velocity of the meteor (m/s).
        zenith_angle: [float] Zenith angle of the meteor (radians).

    Keyword arguments:
        gmn_correction: [bool] Apply the correction for GMN data. False by default.
            The correction is described in:
            Cordonnier et al. (2024) - Meteor persisent trains

    Return:
        kb: [float] KB parameter.
    
    """

    # Get the atmospheric density at the meteor begin height
    rho_a = getAtmDensity_vect(lat, lon, ht_beg, jd)

    # Convert atmospheric density from kg/m^3 to g/cm^3
    rho_a /= 1000.0

    # Convert speed from m/s to cm/s
    v *= 100.0

    # Calculate the KB parameter
    kb = np.log10(rho_a) + 2.5*np.log10(v) - 0.5*np.log10(np.cos(zenith_angle))

    # Apply the GMN correction
    if gmn_correction:
        kb -= 0.1

    return kb



def lightCurveHeights(obs):
    """ Compute the heights of the points of a station for its light curve. The positions of the points which
        are ignored in the trajectory are not reliable, so their heights are interpolated at their times
        between the points which are used. The ones before the first used point or after the last one keep
        their heights.

    Arguments:
        obs: [ObservedPoints object] Observations of one station of a solved trajectory.

    Return:
        [ndarray] Heights (m).
    """

    time_data = np.array(obs.time_data)
    heights = np.array(obs.model_ht, dtype=np.float64)
    used = np.array(obs.ignore_list) == 0

    # Interpolate the heights of the ignored points between the used ones
    if np.any(used):
        between = ~used & (time_data > np.min(time_data[used])) & (time_data < np.max(time_data[used]))
        heights[between] = np.interp(time_data[between], time_data[used], heights[used])

    return heights



def trajectoryLightCurve(traj, mag_limit=8.0):
    """ Extract the light curve of a solved trajectory, as AggregateAndPlot.computeMass() takes it for the
        photometric mass.

    The absolute magnitudes of the stations that are not ignored and brighter than mag_limit are sorted by
    time, and the points of different stations closer than a frame are merged into the brightest one, which
    mitigates saturation if the photometric calibration is good.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Keyword arguments:
        mag_limit: [float] Fainter magnitudes are left out. 8.0 by default.

    Return:
        time_arr: [ndarray] Times in the time of the trajectory (s), or None if there are no magnitudes.
        mag_arr: [ndarray] Absolute magnitudes, or None.
        ht_arr: [ndarray] Heights (m), or None.
    """

    from wmpl.Utils.Math import mergeClosePoints

    time_mag_ht = []
    avg_t_diff_max = 0
    for obs in traj.observations:

        # Skip ignored stations and stations without magnitudes or heights
        if obs.ignore_station or (obs.absolute_magnitudes is None) or (obs.model_ht is None):
            continue

        # Compute average time difference
        if len(obs.time_data) >= 2:
            avg_t_diff_max = max(avg_t_diff_max, np.median(obs.time_data[1:] - obs.time_data[:-1]))

        # Convert magnitudes to floats (mapping None to NaN) before filtering missing and faint points
        abs_mags = np.array([np.nan if mag is None else float(mag) for mag in obs.absolute_magnitudes], \
            dtype=np.float64)
        mag_filter = np.isfinite(abs_mags) & (abs_mags < mag_limit)
        if not np.any(mag_filter):
            continue

        for t, mag, ht in zip(obs.time_data[mag_filter], abs_mags[mag_filter], \
            lightCurveHeights(obs)[mag_filter]):

            if np.isfinite(ht):
                time_mag_ht.append([t, mag, ht])

    if len(time_mag_ht) == 0:
        return None, None, None

    time_mag_ht = np.array(sorted(time_mag_ht, key=lambda x: x[0]))

    # Take the brightest magnitudes of points closer than a frame
    time_arr, mag_arr = mergeClosePoints(time_mag_ht[:, 0], time_mag_ht[:, 1], avg_t_diff_max, method='min')
    time_arr, mag_arr = np.array(time_arr), np.array(mag_arr)

    # Interpolate the heights at the merged times
    ht_arr = np.interp(time_arr, time_mag_ht[:, 0], time_mag_ht[:, 2])

    return time_arr, mag_arr, ht_arr



def earthRotationSpeed(traj):
    """ Compute the speed of the Earth's rotation along a trajectory, the difference between the inertial
        initial speed and the one relative to the ground, as Orbit takes it for v_avg_norot.

    Arguments:
        traj: [Trajectory object] Solved trajectory with an orbit.

    Return:
        [float] Speed of the rotation along the trajectory (m/s). 0 without an orbit or its v_init_norot, and
            for a solution with fixed stations, whose speeds are already relative to the ground.
    """

    orbit = getattr(traj, 'orbit', None)
    if (getattr(orbit, 'v_init', None) is None) or (getattr(orbit, 'v_init_norot', None) is None):
        return 0.0

    return orbit.v_init - orbit.v_init_norot



# Rotation rate of the Earth (rad/s)
EARTH_ROTATION_RATE = 2*np.pi/86164.09053



def earthRotationVelocity(eci_pos):
    """ Compute the velocity of the ground at the given ECI positions.

    Arguments:
        eci_pos: [ndarray] ECI position(s) (m), shape (3,) or (N, 3).

    Return:
        [ndarray] Velocity of the ground (m/s), from the rotation about the z axis of the ECI frame of date.
    """

    eci_pos = np.asarray(eci_pos, dtype=float)

    return EARTH_ROTATION_RATE*np.stack([-eci_pos[..., 1], eci_pos[..., 0], np.zeros_like(eci_pos[..., 0])], \
        axis=-1)



def groundFixed(vectors, times):
    """ Rotate ECI vectors to the frame fixed to the ground which matches ECI at the reference time.

    Arguments:
        vectors: [ndarray] ECI vectors, one row each.
        times: [ndarray] Their times from the reference time (s).

    Return:
        [ndarray] The rotated vectors.
    """

    vectors, angle = np.asarray(vectors), EARTH_ROTATION_RATE*np.asarray(times)
    x, y, z = vectors.T

    return np.column_stack([x*np.cos(angle) + y*np.sin(angle), y*np.cos(angle) - x*np.sin(angle), z])



def groundSpeed(traj, eci_pos, vel):
    """ Compute the speed relative to the ground of points on a trajectory, from the speeds along the fitted
        line that the solver measures in the ECI frame.

        The solver's speeds include the component of the Earth's rotation along the motion, while drag acts on
        the speed relative to the air. Relative to the ground the body moves along the ground-fixed direction
        of the radiant, so the speed along the line is the ground speed projected on the line plus the
        rotation velocity projected on it.

    Arguments:
        traj: [Trajectory object] Solved trajectory.
        eci_pos: [ndarray] ECI position(s) of the point(s) (m), shape (3,) or (N, 3).
        vel: [float or ndarray] Speed(s) along the fitted line in the ECI frame (m/s).

    Return:
        [float or ndarray] Speed(s) relative to the ground (m/s).
    """

    motion = -traj.radiant_eci_mini

    # Ground-fixed direction of motion at the state vector
    direction_ground = traj.v_init*motion - earthRotationVelocity(traj.state_vect_mini)
    direction_ground /= np.sqrt(np.dot(direction_ground, direction_ground))

    return (vel - np.dot(earthRotationVelocity(eci_pos), motion))/np.dot(direction_ground, motion)



def groundAlphaBetaFit(traj):
    """ Fit the speeds of a solved trajectory relative to the ground with a robust alpha-beta fit
        (AlphaBeta.fitAlphaBeta(method='robust')).

    The heights are rescaled to the exponential atmosphere of the alpha-beta model, as the AlphaBeta command
    line does, and the Earth's rotation along the path is taken off the speeds.

    Arguments:
        traj: [Trajectory object] Solved trajectory with an orbit and point velocities.

    Return:
        velocityAt: [function] Speed relative to the ground (m/s) at the given heights (m), latitudes and
            longitudes (radians), velocityAt(hts, lats, lons).
    """

    # AlphaBeta imports this module, so it is imported here
    from wmpl.Utils.AlphaBeta import alphaBetaVelocity, fitAlphaBeta, rescaleHeightToExponentialAtmosphere

    v_rotation = earthRotationSpeed(traj)

    # Collect the measured points as the AlphaBeta command line does
    ht_data, lat_data, lon_data, vel_data = [], [], [], []
    for obs in traj.observations:

        if obs.ignore_station:
            continue

        filter_mask = (obs.ignore_list == 0) & (obs.velocities != 0) & np.isfinite(obs.velocities)

        ht_data += obs.model_ht[filter_mask].tolist()
        lat_data += obs.model_lat[filter_mask].tolist()
        lon_data += obs.model_lon[filter_mask].tolist()
        vel_data += obs.velocities[filter_mask].tolist()

    ht_rescaled = rescaleHeightToExponentialAtmosphere(np.array(lat_data), np.array(lon_data), \
        np.array(ht_data), traj.jdt_ref)

    v_init, alpha, beta = fitAlphaBeta(np.array(vel_data) - v_rotation, ht_rescaled, \
        v_init=(traj.orbit.v_init - v_rotation), method='robust')

    def velocityAt(hts, lats, lons):
        return alphaBetaVelocity(rescaleHeightToExponentialAtmosphere(lats, lons, hts, traj.jdt_ref), alpha, \
            beta, v_init)

    return velocityAt



def groundDragFit(traj):
    """ Compute the speeds of a solved trajectory relative to the ground from its drag fit (DragFit.DragFit).

    The drag fit fits the drag equation, with a ballistic coefficient that can only grow, to the lengths and
    times of the points and continues it above and below them. Its speeds are inertial, so the Earth's
    rotation along the path is taken off them. In fireballs simulated with MetSim (2 to 7 fragmentations), it
    gave the maximum dynamic pressure within 0.9 % in the median and 2.3 % at the 90th percentile, against
    2.4 % and 5.3 % for the robust alpha-beta fit.

    Arguments:
        traj: [Trajectory object] Solved trajectory with an orbit.

    Return:
        velocityAt: [function] Speed relative to the ground (m/s) at the given heights (m) on the descending
            part of the trajectory, NaN outside the drag fit, velocityAt(hts, lats, lons). The latitudes and
            longitudes are not used.
    """

    # DragFit imports this module, so it is imported here
    from wmpl.Utils.DragFit import DragFit

    v_rotation = earthRotationSpeed(traj)

    drag_fit = DragFit(traj)

    def velocityAt(hts, lats, lons):
        return drag_fit.velocityAtHeight(np.asarray(hts, dtype=float)) - v_rotation

    return velocityAt



# Fits of the speed of a trajectory relative to the ground, by name
GROUND_VELOCITY_FITS = {'drag': groundDragFit, 'alphabeta': groundAlphaBetaFit}

# Descriptions of the fits in the warning of calcPf()
GROUND_VELOCITY_FIT_NAMES = {
    'drag': "the drag fit of the trajectory (wmpl.Utils.DragFit) to the lengths and times of its points",
    'alphabeta': "a robust alpha-beta fit (fitAlphaBeta(method='robust')) of the observed speeds"}



def groundVelocityFit(traj, velocity_fit='drag'):
    """ Fit the speeds of a solved trajectory relative to the ground with the drag fit or the robust
        alpha-beta fit. If the drag model cannot be fitted, the alpha-beta fit is made instead, with a
        warning.

    Arguments:
        traj: [Trajectory object] Solved trajectory with an orbit and point velocities.

    Keyword arguments:
        velocity_fit: [str] 'drag' for groundDragFit() or 'alphabeta' for groundAlphaBetaFit(). 'drag' by
            default.

    Return:
        velocity_at: [function] The fit, velocity_at(hts, lats, lons).
        velocity_fit: [str] Name of the fit that was made.
    """

    if velocity_fit not in GROUND_VELOCITY_FITS:
        raise ValueError("velocity_fit must be one of {:s}, not {:s}".format( \
            ", ".join(GROUND_VELOCITY_FITS), repr(velocity_fit)))

    # Fall back to the alpha-beta fit if the drag model cannot be fitted
    if velocity_fit == 'drag':
        try:
            return groundDragFit(traj), 'drag'

        except ValueError as e:
            warnings.warn("The drag model could not be fitted ({:s}), so the speeds relative to the ground " \
                "come from a robust alpha-beta fit.".format(str(e)))
            velocity_fit = 'alphabeta'

    return GROUND_VELOCITY_FITS[velocity_fit](traj), velocity_fit



def trajectoryLatLon(traj, hts):
    """ Interpolate the latitudes and longitudes along a trajectory at the given heights.

    Arguments:
        traj: [Trajectory object] Solved trajectory.
        hts: [ndarray] Heights between the beginning and the end of the trajectory (m).

    Return:
        lats: [ndarray] Latitudes (radians).
        lons: [ndarray] Longitudes (radians).
    """

    frac = (np.asarray(hts) - traj.rbeg_ele)/(traj.rend_ele - traj.rbeg_ele)
    lats = traj.rbeg_lat + frac*(traj.rend_lat - traj.rbeg_lat)
    lons = traj.rbeg_lon + frac*((traj.rend_lon - traj.rbeg_lon + np.pi)%(2*np.pi) - np.pi)

    return lats, lons



def maxDynamicPressure(traj, n_heights=1000, velocity_at=None, velocity_fit='drag'):
    """ Compute the maximum dynamic pressure p = rho*v^2 along a solved trajectory, as Borovicka et al. (2022,
        Paper I) give it for the European Fireball Network.

    The pressure is evaluated over the whole trajectory, from its beginning to its end height, with the
    velocity fit extrapolated where there are no velocity measurements. The speeds are relative to the ground
    and the air density is the NRLMSISE one at the reference time of the trajectory. A ValueError is raised if
    the lowest point of the trajectory is more than 1 km below its end height, or if the velocity fit does not
    cover the whole trajectory.

    Arguments:
        traj: [Trajectory object] Solved trajectory with an orbit and point velocities.

    Keyword arguments:
        n_heights: [int] Number of heights evenly spaced between the beginning and the end. 1000 by default.
        velocity_at: [function] A fit from groundVelocityFit() to reuse. None by default, in which case it is
            made.
        velocity_fit: [str] Fit to make without velocity_at, see groundVelocityFit(). 'drag' by default.

    Return:
        p_max: [float] Maximum dynamic pressure (Pa).
        ht_p_max: [float] Height of the maximum (m).
        v_p_max: [float] Speed relative to the ground at the maximum (m/s).
    """

    # Reject trajectories whose lowest point is below the end, as the heights are sampled down to the end
    htmin_ele = getattr(traj, 'htmin_ele', None)
    if (htmin_ele is not None) and (htmin_ele < traj.rend_ele - 1000):
        raise ValueError("The lowest point of the trajectory, at {:.2f} km, is below its end height of " \
            "{:.2f} km (an Earth-grazer, or stations that disagree), so the maximum dynamic pressure is " \
            "not computed from it.".format(htmin_ele/1000, traj.rend_ele/1000))

    if velocity_at is None:
        velocity_at, _ = groundVelocityFit(traj, velocity_fit=velocity_fit)

    # Sample the whole trajectory, from the beginning to the end height
    hts = np.linspace(traj.rbeg_ele, traj.rend_ele, n_heights)
    lats, lons = trajectoryLatLon(traj, hts)

    vels = velocity_at(hts, lats, lons)

    # Check that the velocity fit covers the whole trajectory
    if not np.all(np.isfinite(vels)):
        raise ValueError("The velocity fit does not cover the trajectory between {:.2f} and {:.2f} km." \
            "".format(np.min(hts[~np.isfinite(vels)])/1000, np.max(hts[~np.isfinite(vels)])/1000))

    pressures = getAtmDensity_vect(lats, lons, hts, traj.jdt_ref)*vels**2

    i_max = np.argmax(pressures)

    return pressures[i_max], hts[i_max], vels[i_max]



def photometricMassBorovicka2022(traj, velocity_at=None, velocity_fit='drag'):
    """ Compute the initial photometric mass of Borovicka et al. (2022, Paper I, Eqs. 1 and 2) from the light
        curve of a solved trajectory (trajectoryLightCurve()).

    The luminous efficiency is the one of ReVelle & Ceplecha (2001) for type I fireballs without its mass and
    deceleration terms, with 1500 W for magnitude zero, integrated with the speed relative to the ground at
    each point of the light curve. In calcMass() that is tau='rc2001', lum_eff_mass=1.0 (where the mass term
    vanishes), v_init=None and P_0m=1500.

    The mass is only as good as the magnitudes of the trajectory. Saturated or uncalibrated video magnitudes
    of a bright fireball give a mass that is orders of magnitude too small.

    Arguments:
        traj: [Trajectory object] Solved trajectory with magnitudes.

    Keyword arguments:
        velocity_at: [function] A fit from groundVelocityFit() to reuse. None by default, in which case it is
            made.
        velocity_fit: [str] Fit to make without velocity_at, see groundVelocityFit(). 'drag' by default.

    Return:
        [float] Photometric mass (kg), or None if the trajectory has no magnitudes.
    """

    time_arr, mag_arr, ht_arr = trajectoryLightCurve(traj)
    if time_arr is None:
        return None

    if velocity_at is None:
        velocity_at, _ = groundVelocityFit(traj, velocity_fit=velocity_fit)

    vel_arr = velocity_at(ht_arr, *trajectoryLatLon(traj, ht_arr))

    # Check that the velocity fit covers every point of the light curve
    if not np.all(np.isfinite(vel_arr)):
        raise ValueError("The velocity fit does not cover {:d} of the {:d} points of the light curve, " \
            "between {:.2f} and {:.2f} km.".format(int(np.sum(~np.isfinite(vel_arr))), len(vel_arr), \
            np.min(ht_arr)/1000, np.max(ht_arr)/1000))

    return calcMass(time_arr, mag_arr, vel_arr, tau='rc2001', P_0m=1500.0, lum_eff_mass=1.0, v_init=None)



def averageZenithDistance(traj):
    """ Compute the zenith distance of the ground-fixed radiant at the average point of a trajectory, halfway
        in height between its beginning and its end (TrajConversions.derotatedRadiantAltAz()). The radiant of
        a solution with fixed stations is already fixed to the ground and is not derotated.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        [float] Zenith distance (radians).
    """

    from wmpl.Utils.TrajConversions import derotatedRadiantAltAz, eci2RaDec, geo2Cartesian, raDec2AltAz

    lat = (traj.rbeg_lat + traj.rend_lat)/2
    lon = traj.rbeg_lon + ((traj.rend_lon - traj.rbeg_lon + np.pi)%(2*np.pi) - np.pi)/2
    ht = (traj.rbeg_ele + traj.rend_ele)/2

    # The radiant of a solution with fixed stations is already fixed to the ground
    if getattr(traj, 'orbit_los_success', True) is False:
        ra, dec = eci2RaDec(traj.radiant_eci_mini)
        _, elev = raDec2AltAz(ra, dec, traj.jdt_ref, lat, lon)

    else:
        eci = np.array(geo2Cartesian(lat, lon, ht, traj.jdt_ref))
        _, elev, _ = derotatedRadiantAltAz(traj.v_init*traj.radiant_eci_mini, eci, traj.jdt_ref, lat, lon)

    return np.pi/2 - elev



def calcPf(p_max=None, zangle=None, mass=None, v_0=None, traj=None, velocity_fit='drag'):
    """ The Borovicka et al. (2022) Pf parameter calculation.

        Pf = 100*p_max/(cos(z)*m_phot^(1/3)*v_inf^(3/2)), p_max in MPa, m_phot in kg, v_inf in km/s

    The mass is always needed. p_max, zangle and v_0 are given, or derived from a trajectory.
        pf, pf_category = calcPf(p_max, zangle, mass, v_0)
        pf, pf_category = calcPf(mass=mass, traj=traj)

    References:
        Borovicka et al. (2022) - Data on 824 fireballs observed by the digital cameras of the European
            Fireball Network in 2017-2018. I. (catalogue, p_max, photometric mass, v_inf), A&A 667, A157.
            II. (Pf, its classes, Eq. 2), A&A 667, A158.

    NOTE: The mass is the initial photometric mass of Paper I (Eqs. 1 and 2), computed with the luminous
    efficiency of ReVelle & Ceplecha (2001) for type I fireballs without its mass and deceleration terms and a
    zero-magnitude power of 1500 W, integrated over the light curve with the speed of each point. In
    calcMass() that is calcMass(time, mag_abs, velocity, tau='rc2001', lum_eff_mass=1.0, P_0m=1500), within
    0.8 % of the luminous efficiency of Paper I at all speeds. Paper I gives these equations as the ones for a
    10 kg meteoroid, but with the mass term at 10 kg the luminous efficiency would be 2.25 times larger.
    photometricMassBorovicka2022() computes it from the light curve of a trajectory, which needs well
    calibrated and unsaturated magnitudes.

    Keyword arguments:
        p_max: [float] Maximum dynamic pressure p = rho*v^2 (Pa). Cannot be given together with traj.
        zangle: [float] Average zenith distance of the radiant (radians). Cannot be given together with traj.
        mass: [float] Initial photometric mass (kg), see the note above. Always needed.
        v_0: [float] Initial velocity v_inf relative to the ground (m/s). Cannot be given together with traj.
        traj: [Trajectory object] Solved trajectory, from which p_max, zangle and v_0 are derived, with a
            warning that gives the values. p_max is computed by maxDynamicPressure(), zangle by
            averageZenithDistance() and v_0 is orbit.v_init_norot. None by default.
        velocity_fit: [str] With traj, the fit of the speeds relative to the ground for p_max, see
            groundVelocityFit(). 'drag' by default.

    Return:
        (pf, pf_category): [tuple]
            - pf: [float] Pf parameter.
            - pf_category: [int] Pf category, from 1 (strongest) to 5 (weakest). Pf-I is above 0.85, Pf-II
              above 0.27, Pf-III above 0.085, Pf-IV above 0.027 and Pf-V below (Paper II).

    """

    if mass is None:
        raise ValueError("The initial photometric mass is needed, see the docstring of calcPf().")

    # Derive p_max, zangle and v_0 from the trajectory if provided
    if traj is not None:

        # Disallow mixing traj with explicit values, as it is ambiguous which should be used
        if (p_max is not None) or (zangle is not None) or (v_0 is not None):
            raise ValueError("Give either `traj`, or explicit p_max/zangle/v_0 values, not both.")

        if getattr(traj, 'orbit', None) is None:
            raise ValueError("The given trajectory does not have a computed orbit. Pass p_max, zangle and " \
                "v_0 explicitly instead.")

        velocity_at, velocity_fit = groundVelocityFit(traj, velocity_fit=velocity_fit)

        p_max, ht_p_max, v_p_max = maxDynamicPressure(traj, velocity_at=velocity_at)
        zangle = averageZenithDistance(traj)
        v_0 = traj.orbit.v_init - earthRotationSpeed(traj)

        warnings.warn("calcPf() with a trajectory: the maximum dynamic pressure, {:.4f} MPa at {:.2f} km " \
            "({:.3f} km/s), is estimated with {:s}, relative to the ground and extrapolated over the whole " \
            "trajectory. The average zenith distance of the radiant is {:.2f} deg and v_inf {:.3f} km/s, " \
            "relative to the ground.".format(p_max/1e6, ht_p_max/1000, v_p_max/1000, \
            GROUND_VELOCITY_FIT_NAMES[velocity_fit], np.degrees(zangle), v_0/1000))

    elif (p_max is None) or (zangle is None) or (v_0 is None):
        raise ValueError("Provide either `traj`, or all of p_max, zangle and v_0.")

    ### Convert units to match the paper ###

    # Pressure in MPa
    p_max = p_max/1e6

    # Entry speed in km/s
    v_0 = v_0/1e3

    ### ###

    # Calculate the Pf parameter
    pf = 100*p_max/(np.cos(zangle)*mass**(1/3.0)*v_0**(3/2))

    # Determine the Pf category
    if 0.85 < pf:
        pf_category = 1
    elif 0.27 < pf <= 0.85:
        pf_category = 2
    elif 0.085 < pf <= 0.27:
        pf_category = 3
    elif 0.027 < pf <= 0.085:
        pf_category = 4
    else:
        pf_category = 5


    return pf, pf_category


def calcPE(mass, rho_e=None, zangle=None, v_0=None, traj=None):
    """ The Ceplecha & McCrosky (1976) PE end-height structural criterion.

        PE = log10(rho_e) - 0.42*log10(m) + 1.49*log10(v) - 1.29*log10(cos(zangle))

    References:
        Ceplecha & McCrosky (1976) - Fireball end heights: A diagnostic for the structure of meteoric
            material, JGR 81, 6257.
        Ceplecha (1988) - Earth's influx of different populations of sporadic meteoroids from
            photographic and television data, BAICz 39, 221 (Eq. 2, group boundaries in Sec. 2e).

    NOTE: The mass MUST be the initial photometric mass computed with the Ceplecha & McCrosky (1976)
    luminous efficiency law to stay consistent with the original calibration. Compute it via
    calcMass() using tau='cm1976' (i.e. lum_eff_type=6) AND P_0m=1500, as the cm1976 law is defined
    for a panchromatic zero-magnitude power of 1500 W (see luminousEfficiency() in
    MetSimErosionCyTools.pyx).

    Arguments:
        mass: [float] Initial photometric mass m_inf (kg).

    Keyword arguments:
        rho_e: [float] Atmospheric mass density at the end height (kg/m^3). Cannot be given together
            with traj.
        zangle: [float] Radiant zenith angle (radians), measured from the local zenith
            (0 = vertical entry, pi/2 = horizontal entry). Cannot be given together with traj.
        v_0: [float] Initial (entry) velocity V_inf (m/s). Cannot be given together with traj.
        traj: [Trajectory] Optional solved WMPL Trajectory. If given, rho_e, zangle and v_0 are
            derived from it instead of being passed explicitly:
                - rho_e  <- getAtmDensity_vect at the end point (MSIS, kg/m^3)
                - zangle <- pi/2 - traj.orbit.elevation_apparent_norot (rad)
                - v_0    <- traj.v_init (m/s)

    Return:
        (pe, pe_group): [tuple]
            - pe: [float] PE criterion value.
            - pe_group: [str] Structural group: 'I', 'II', 'IIIa', 'IIIb'.

    """

    # Derive rho_e, zangle and v_0 from the trajectory if provided
    if traj is not None:

        # Disallow mixing traj with explicit values, as it is ambiguous which should be used
        if (rho_e is not None) or (zangle is not None) or (v_0 is not None):
            raise ValueError("Give either `traj`, or explicit rho_e/zangle/v_0 values, not both.")

        if (getattr(traj, 'orbit', None) is None) \
            or (traj.orbit.elevation_apparent_norot is None):
            raise ValueError("The given trajectory does not have a computed orbit, so the radiant "
                "zenith angle cannot be derived. Pass rho_e, zangle and v_0 explicitly instead.")

        # Atmospheric density at the end point. The original calibration used a 1970s CIRA-type
        # reference atmosphere, but the difference to NRLMSISE-00 at fireball end heights is
        # negligible (< ~0.03 dex) compared to the 0.65 dex PE group widths.
        rho_e  = float(getAtmDensity_vect(traj.rend_lat, traj.rend_lon,
                                          traj.rend_ele, traj.rend_jd))
        zangle = np.pi/2 - traj.orbit.elevation_apparent_norot
        v_0    = traj.v_init

    elif (rho_e is None) or (zangle is None) or (v_0 is None):
        raise ValueError("Provide either `traj`, or all of rho_e, zangle and v_0.")

    # Input validation
    if mass <= 0:
        raise ValueError("mass must be > 0.")
    if rho_e <= 0:
        raise ValueError("rho_e must be > 0.")
    if np.cos(zangle) <= 0:
        raise ValueError("zangle must satisfy cos(zangle) > 0.")
    if v_0 <= 0:
        raise ValueError("v_0 must be > 0.")

    # Least-squares coefficients (Ceplecha & McCrosky 1976)
    A = -0.42
    B =  1.49
    C = -1.29

    ### Convert to Ceplecha & McCrosky (1976) units ###
    rho_e_cgs = rho_e*1e-3   # kg/m^3 -> g/cm^3
    mass_g    = mass*1e3     # kg     -> g
    v_kms     = v_0/1e3      # m/s    -> km/s

    ### ###

    # PE
    pe = np.log10(rho_e_cgs) + A*np.log10(mass_g) + B*np.log10(v_kms) \
        + C*np.log10(np.cos(zangle))

    # Structural group (Ceplecha & McCrosky 1976; boundaries as in Ceplecha 1988, Sec. 2e)
    if pe > -4.60:
        pe_group = 'I'      # ordinary chondrites
    elif pe > -5.25:
        pe_group = 'II'     # early-type carbonaceous chondrites
    elif pe > -5.70:
        pe_group = 'IIIa'   # cometary
    else:
        pe_group = 'IIIb'   # cometary, Draconid-like (most friable)

    return pe, pe_group



def propagateSingleBodyAblation(lat, lon, ht, jd, azim, elev, vel_gnd, ballistic_coeff, v_end=3000.0, \
    ht_min=10000.0, sigma=ABLATION_COEFF_CHONDRITE, dt=0.01, max_time=30.0, atm_table=None):
    """ Propagate a single-body meteoroid fragment in 3D ECEF coordinates from an observed terminal state
        until it slows to v_end (typically 3 km/s, where ablation stops) or reaches ht_min.

        Integrates drag, classical single-body ablation (shape-change exponent mu = 2/3), central gravity,
        Coriolis and centrifugal accelerations in the Earth-fixed frame assuming still air. Because the drag
        and mass-loss equations are written directly in terms of the ballistic coefficient K =
        Gamma*A/(m^(1/3)*rho_m^(2/3)) and log mass fraction ln(m/m_init), the propagated trajectory and
        surviving mass fraction depend only on K and sigma and are independent of the assumed Gamma*A and
        bulk density.

    Arguments:
        lat: [float] Starting geodetic latitude (rad, +N).
        lon: [float] Starting geodetic longitude (rad, +E).
        ht: [float] Starting height MSL (m).
        jd: [float] Starting Julian date.
        azim: [float] Starting apparent ground-fixed radiant azimuth (rad, +E of due N).
        elev: [float] Starting apparent ground-fixed radiant elevation above local horizon (rad).
        vel_gnd: [float] Starting ground-relative speed (m/s).
        ballistic_coeff: [float] Starting ballistic coefficient K (m^2/kg).

    Keyword arguments:
        v_end: [float] Target ground-relative speed at which ablation ceases (m/s). 3000.0 by default.
        ht_min: [float] Minimum stopping height MSL (m). 10000.0 by default.
        sigma: [float] Classical ablation coefficient (s^2/m^2). ABLATION_COEFF_CHONDRITE (5e-9 s^2/m^2,
            i.e. 0.005 s^2/km^2) by default.
        dt: [float] Maximum RK4 integration time step (s). 0.01 by default.
        max_time: [float] Maximum integration duration (s). 30.0 by default.
        atm_table: [tuple] Optional atmosphere profile (table_ht, table_log10_rho) with heights in m MSL
            and log10 air density in kg/m^3. None by default (MSIS model).

    Return:
        [dict] Dictionary with keys 'jd', 'dt' (s), 'lat' (rad), 'lon' (rad, -pi..pi), 'ht' (m MSL), 'azim'
            (rad, +E of N), 'elev' (rad), 'vel_gnd' (m/s), 'decel' (m/s^2, positive magnitude),
            'mass_frac' (m_end/m_init), 'k_end' (m^2/kg), 'length' (m), 'propagated' (bool) and
            'stop_reason' (str: 'velocity', 'height', 'ablated', 'ascending' or 'max_time').
    """

    if (vel_gnd <= 0.0) or (ballistic_coeff <= 0.0) or (dt <= 0.0) or (max_time <= 0.0) or (sigma < 0.0):
        raise ValueError("Invalid single-body ablation parameters")

    lon_wrap = float((lon + np.pi)%(2.0*np.pi) - np.pi)

    # Build the vertical log-density lookup table from an external profile or MSIS
    if atm_table is not None:
        ht_tab = np.asarray(atm_table[0], dtype=np.float64)
        log_rho_tab = np.log(10.0)*np.asarray(atm_table[1], dtype=np.float64)
        if ht_tab[0] > ht_tab[-1]:
            ht_tab = ht_tab[::-1]
            log_rho_tab = log_rho_tab[::-1]
        if (ht > ht_tab[-1]) or (min(ht, ht_min) < ht_tab[0]):
            raise ValueError("Atmosphere profile ({:.1f} to {:.1f} km) does not cover integration range " \
                "({:.1f} to {:.1f} km)".format(ht_tab[0]/1000.0, ht_tab[-1]/1000.0, \
                min(ht, ht_min)/1000.0, ht/1000.0))
    else:
        ht_lo = max(min(ht, ht_min) - 2000.0, 0.0)
        ht_hi = max(ht, ht_min) + 2000.0
        ht_tab = np.linspace(ht_lo, ht_hi, 64)
        rho_tab = getAtmDensity_vect(np.full_like(ht_tab, lat), np.full_like(ht_tab, lon_wrap), ht_tab, \
            np.full_like(ht_tab, jd))
        log_rho_tab = np.log(np.maximum(rho_tab, 1e-30))

    # Convert starting MSL height to WGS84 ellipsoid height and build initial ECEF state
    ht_wgs84 = float(mslToWGS84Height(lat, lon_wrap, ht))
    r_vec = np.array(latLonAlt2ECEF(lat, lon_wrap, ht_wgs84), dtype=np.float64)
    rad_enu = np.array([np.sin(azim)*np.cos(elev), np.cos(azim)*np.cos(elev), np.sin(elev)], \
        dtype=np.float64)
    v_enu = -vel_gnd*rad_enu
    v_vec = np.array(enu2ECEF(lat, lon_wrap, v_enu[0], v_enu[1], v_enu[2]), dtype=np.float64)
    omega_vec = np.array([0.0, 0.0, EARTH_ROTATION_RATE], dtype=np.float64)
    u_val = 0.0
    t_cur = 0.0
    length = 0.0
    h_cur = float(ht)
    v_cur = float(vel_gnd)
    ht_ceiling = float(ht) + 5000.0
    u_min_ablate = -30.0


    def _ecef2MSL(r_in):
        """ Convert an ECEF position vector to geodetic latitude, longitude and MSL height. """

        lat_in, lon_in, h_wgs84_in = ecef2LatLonAlt(r_in[0], r_in[1], r_in[2])
        h_msl_in = float(wgs84toMSLHeight(lat_in, lon_in, h_wgs84_in))

        return float(lat_in), float(lon_in), h_msl_in


    def _derivs(r_in, v_in, u_in):
        """ Evaluate ECEF position, velocity and log-mass derivatives. """

        _, _, h_in = _ecef2MSL(r_in)
        rho_in = float(np.exp(np.interp(h_in, ht_tab, log_rho_tab)))
        v_mag = float(np.linalg.norm(v_in))
        k_in = ballistic_coeff*np.exp(-max(u_in, -36.0)/3.0)

        a_drag = -k_in*rho_in*v_mag*v_in
        r_mag = float(np.linalg.norm(r_in))
        a_grav = -(G*EARTH.MASS/r_mag**3)*r_in
        a_cor = -2.0*np.cross(omega_vec, v_in)
        a_cent = -np.cross(omega_vec, np.cross(omega_vec, r_in))
        a_tot = a_drag + a_grav + a_cor + a_cent
        du_dt = -sigma*k_in*rho_in*v_mag**3

        return v_in, a_tot, du_dt


    # Return the starting state directly when already at or below the stopping thresholds
    if (vel_gnd <= v_end) or (ht <= ht_min):
        _, a0, _ = _derivs(r_vec, v_vec, 0.0)
        stop_reason = 'velocity' if vel_gnd <= v_end else 'height'
        return {
            'jd': float(jd),
            'dt': 0.0,
            'lat': float(lat),
            'lon': lon_wrap,
            'ht': float(ht),
            'azim': float(azim%(2.0*np.pi)),
            'elev': float(elev),
            'vel_gnd': float(vel_gnd),
            'decel': float(-np.dot(a0, v_vec)/vel_gnd),
            'mass_frac': 1.0,
            'k_end': float(ballistic_coeff),
            'length': 0.0,
            'propagated': False,
            'stop_reason': stop_reason,
        }


    def _rk4Step(r_in, v_in, u_in, h_step):
        """ Advance the 3D state by one RK4 step of size h_step. """

        dr1, dv1, du1 = _derivs(r_in, v_in, u_in)
        dr2, dv2, du2 = _derivs(r_in + 0.5*h_step*dr1, v_in + 0.5*h_step*dv1, u_in + 0.5*h_step*du1)
        dr3, dv3, du3 = _derivs(r_in + 0.5*h_step*dr2, v_in + 0.5*h_step*dv2, u_in + 0.5*h_step*du2)
        dr4, dv4, du4 = _derivs(r_in + h_step*dr3, v_in + h_step*dv3, u_in + h_step*du3)

        r_out = r_in + (h_step/6.0)*(dr1 + 2.0*dr2 + 2.0*dr3 + dr4)
        v_out = v_in + (h_step/6.0)*(dv1 + 2.0*dv2 + 2.0*dv3 + dv4)
        u_out = u_in + (h_step/6.0)*(du1 + 2.0*du2 + 2.0*du3 + du4)

        return r_out, v_out, u_out


    # Integrate forward with adaptive-capped RK4 steps until a stopping threshold is reached
    stop_reason = 'max_time'
    while t_cur < max_time:

        rho_cur = float(np.exp(np.interp(h_cur, ht_tab, log_rho_tab)))
        k_cur = ballistic_coeff*np.exp(-max(u_val, -36.0)/3.0)
        rate_v = k_cur*rho_cur*v_cur
        rate_u = sigma*k_cur*rho_cur*v_cur**3
        dt_step = min(dt, max_time - t_cur, 0.05/max(rate_v, 1e-6), 0.05/max(rate_u, 1e-6))
        dt_step = max(dt_step, 1e-5)

        r_new, v_new, u_new = _rk4Step(r_vec, v_vec, u_val, dt_step)
        v_new_mag = float(np.linalg.norm(v_new))
        _, _, h_new = _ecef2MSL(r_new)

        # Stop cleanly if the fragment ablates completely
        if (u_new <= u_min_ablate) or (not np.isfinite(v_new_mag)) or (not np.isfinite(u_new)):
            u_val = u_min_ablate
            t_cur += dt_step
            stop_reason = 'ablated'
            break

        # Refine the final step when crossing the velocity or height threshold
        hit_v = v_new_mag <= v_end
        hit_h = h_new <= ht_min
        if hit_v or hit_h:
            frac_v = (v_cur - v_end)/(v_cur - v_new_mag) if (hit_v and (v_cur > v_new_mag)) else 1.0
            frac_h = (h_cur - ht_min)/(h_cur - h_new) if (hit_h and (h_cur > h_new)) else 1.0
            if hit_v and ((not hit_h) or (frac_v <= frac_h)):
                frac = float(np.clip(frac_v, 0.0, 1.0))
                stop_reason = 'velocity'
            else:
                frac = float(np.clip(frac_h, 0.0, 1.0))
                stop_reason = 'height'

            dt_sub = frac*dt_step
            if dt_sub > 0.0:
                r_vec, v_vec, u_val = _rk4Step(r_vec, v_vec, u_val, dt_sub)
                v_sub = float(np.linalg.norm(v_vec))
                length += 0.5*(v_cur + v_sub)*dt_sub
                v_cur = v_sub
                t_cur += dt_sub
                _, _, h_cur = _ecef2MSL(r_vec)
            break

        length += 0.5*(v_cur + v_new_mag)*dt_step
        r_vec, v_vec, u_val = r_new, v_new, u_new
        v_cur = v_new_mag
        h_cur = float(h_new)
        t_cur += dt_step

        # Abort if an ascending trajectory leaves the starting atmosphere layer
        if h_cur > ht_ceiling:
            stop_reason = 'ascending'
            break

    # Convert final ECEF state back to geodetic MSL coordinates and local ground-fixed radiant
    lat_f, lon_f, ht_f = _ecef2MSL(r_vec)
    lon_f = float((lon_f + np.pi)%(2.0*np.pi) - np.pi)
    v_f = float(np.linalg.norm(v_vec))
    e_rad, n_rad, u_rad = ecef2ENU(lat_f, lon_f, -v_vec[0], -v_vec[1], -v_vec[2])
    azim_f = float(np.arctan2(e_rad, n_rad)%(2.0*np.pi))
    elev_f = float(np.arcsin(np.clip(u_rad/max(v_f, 1e-9), -1.0, 1.0)))

    _, a_f, _ = _derivs(r_vec, v_vec, u_val)
    decel_f = float(-np.dot(a_f, v_vec)/max(v_f, 1e-9))
    mass_frac = 0.0 if stop_reason == 'ablated' else float(np.exp(u_val))
    k_end = float(np.inf) if stop_reason == 'ablated' else float(ballistic_coeff*np.exp(-u_val/3.0))

    return {
        'jd': float(jd + t_cur/86400.0),
        'dt': float(t_cur),
        'lat': float(lat_f),
        'lon': lon_f,
        'ht': float(ht_f),
        'azim': azim_f,
        'elev': elev_f,
        'vel_gnd': v_f,
        'decel': decel_f,
        'mass_frac': mass_frac,
        'k_end': k_end,
        'length': float(length),
        'propagated': True,
        'stop_reason': stop_reason,
    }



if __name__ == "__main__":

    import datetime

    from wmpl.Utils.TrajConversions import datetime2JD

    # Test the dynamic pressure function
    lat = np.radians(43)
    lon = np.radians(-81)
    height = 97000.0 # m 
    jd = datetime2JD(datetime.datetime(2018, 6, 15, 7, 15, 0))
    velocity = 41500 #m/s

    print('Dynamic pressure:', dynamicPressure(lat, lon, height, jd, velocity), 'Pa')



    # Test the KB function using an example GMN meteor (lambda-Sculptorid at  2023-12-12 12:46:23.484238)
    lat = np.radians(-30.904705)
    lon = np.radians(115.970139)
    ht_beg = 92.8401 # km
    jd = 2460291.03221625
    v_init = 14.70719 # km/s
    zenith_angle = np.radians(90 - 75.07381)

    print('KB:', calcKB(lat, lon, ht_beg*1000, jd, v_init*1000, zenith_angle, gmn_correction=True))



    ### Test the Pf function ###

    print()
    print("Borovicka et al. (2022) Pf parameter calculation:")

    # Test cases for Pf calculation
    pf_table = [
        # Label,              Pmax (MPa), Entry angle (deg), mass (kg), v_0 (km/s)
        ["Tagish Lake - C2u",       1.20,             18.00,  56_000.0,     15.80],
        ["Winchcombe  - CM2",       0.59,             41.87,      13.0,     13.61],
        ["Krizevci    -  H6",       3.70,             65.71,      50.0,     18.21],
        ["Novo Mesto  -  L5",      11.25,             47.85,    2500.0,     21.11],
        ["   2023CX1  - L56",       3.80,             49.09,     660.0,     14.04],
        ["   2024BX1  - Aub",       2.17,             75.56,     140.0,     15.20],
    ]

    # Test the Pf function - this value should return 1
    print("Pf test (should return ~1):", calcPf(1e6, 0, 1.0, 21.5e3))

    # Print the Pf parameters for the test cases
    for label, p_max, entry_angle, mass, v_0 in pf_table:

        pf, pf_category = calcPf(p_max*1e6, np.radians(90 - entry_angle), mass, v_0*1e3)

        print("  - {:s}: Pf = {:.2f}, Pf category = {:d}".format(label, pf, pf_category))

    ### ###



    ### Test the PE criterion ###

    print()
    print("Ceplecha & McCrosky (1976) PE criterion calculation:")

    # A 1 kg meteoroid at 15 km/s and a 45 deg zenith angle, ending at different heights - one test
    # case per structural group. The atmospheric density at the end height is computed using the
    # NRLMSISE-00 model. The fixed terms sum to
    # -0.42*log10(1000) + 1.49*log10(15) - 1.29*log10(cos(45 deg)) = +0.687, so the hand-checkable
    # expected value is PE = log10(rho_e in g/cm^3) + 0.687
    lat = np.radians(43)
    lon = np.radians(-81)
    jd = datetime2JD(datetime.datetime(2018, 6, 15, 7, 15, 0))

    pe_table = [
        # End height (m), expected PE, expected group
        [30000.0, -4.03,    'I'],
        [45000.0, -4.97,   'II'],
        [54000.0, -5.43, 'IIIa'],
        [63000.0, -5.91, 'IIIb'],
    ]

    for ht_end, pe_expected, group_expected in pe_table:

        # Compute the atmospheric density at the end height (kg/m^3)
        rho_e = float(getAtmDensity_vect(lat, lon, ht_end, jd))

        pe, pe_group = calcPE(1.0, rho_e=rho_e, zangle=np.radians(45), v_0=15e3)

        print("  - End ht {:2.0f} km: rho_e = {:.2e} kg/m^3, PE = {:.2f} (expected {:.2f}), "
            "group = {:>4s} (expected {:>4s})".format(ht_end/1000, rho_e, pe, pe_expected,
            pe_group, group_expected))

    ### ###