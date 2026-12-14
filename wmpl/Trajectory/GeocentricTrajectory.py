""" Trajectories of objects bound to the Earth (re-entering satellites and debris, captured natural objects):
    a fit of a path propagated under the gravity of the Earth and the drag of the air to the lines of sight of
    the stations, and the orbit around the Earth before the atmosphere.

This first version holds what the simulations of the atmospheric deceleration need: the measurements taken
from a Trajectory object, the fit of the state, the ballistic coefficient (one or two values) and the timing
offsets of the stations, and the osculating geocentric orbital elements.
"""

from __future__ import print_function, division, absolute_import

import time

import numpy as np
import scipy.optimize

from wmpl.Rebound.GeocentricRebound import GeocentricPropagator
from wmpl.Trajectory.GeocentricForces import GM_EARTH, OMEGA_EARTH, geodeticHeight


# Height of the entry interface, at which the speed and the orbit before the atmosphere are reported (km)
ENTRY_INTERFACE_HT = 122.0

# Scale of the residuals of the robust fit, in units of the noise of a station
ROBUST_SCALE = 3.0

# Range of the fitted ballistic coefficient (kg/m^2)
BETA_MIN = 1.0
BETA_MAX = 1e5

# Ballistic coefficients tried for the starting value of the fit (kg/m^2)
BETA_SCAN = 10**np.arange(0.0, 4.01, 0.5)

# Width of the prior which ties the two ballistic coefficients together (dex), which only matters when the
#   measurements do not constrain one of them
BETA_PRIOR_DEX = 1.0

# Width of the smooth change between the two ballistic coefficients, as a fraction of the observed time
SWITCH_WIDTH_FRAC = 0.02

# Starting times of the change between the two ballistic coefficients, as fractions of the observed time
SWITCH_STARTS = [0.25, 0.5, 0.75]

# Largest change of the ballistic coefficient over the observed time of an ablating object (dex)
MAX_ABLATION_DEX = 2.0

# Largest timing offset of a station (s)
MAX_OFFSET = 1.0

# Largest number of evaluations of a fit
MAX_EVALUATIONS = 500



def geocentricElements(pos, vel):
    """ Compute the osculating orbital elements around the Earth of a state, with distances in km.

    Arguments:
        pos: [ndarray] Position relative to the centre of the Earth (km).
        vel: [ndarray] Inertial velocity (km/s).

    Return:
        [dict] Semi-major axis 'a' (km, negative for an unbound orbit), eccentricity 'e', inclination 'i',
            longitude of the ascending node 'node', argument of perigee 'peri' and true anomaly 'true_anomaly'
            (deg, in the equatorial frame of date), perigee and apogee heights above the ellipsoid
            'perigee_ht' and 'apogee_ht' (km, the apogee is None for an unbound orbit), period 'period' (min)
            and mean motion 'mean_motion' (rev/day), both None for an unbound orbit, and the speed 'speed'
            (km/s).
    """

    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)

    r = np.linalg.norm(pos)
    v = np.linalg.norm(vel)
    h_vec = np.cross(pos, vel)
    h = np.linalg.norm(h_vec)
    node_vec = np.cross([0.0, 0.0, 1.0], h_vec)
    e_vec = np.cross(vel, h_vec)/GM_EARTH - pos/r
    e = np.linalg.norm(e_vec)

    energy = v**2/2 - GM_EARTH/r
    a = -GM_EARTH/(2*energy)

    incl = np.degrees(np.arccos(h_vec[2]/h))

    node = np.degrees(np.arctan2(node_vec[1], node_vec[0]))%360

    # Angles from the node, with the direction of motion given by the angular momentum
    peri = np.degrees(np.arctan2(np.dot(np.cross(node_vec, e_vec), h_vec)/h, np.dot(node_vec, e_vec)))%360
    true_anomaly = np.degrees(np.arctan2(np.dot(np.cross(e_vec, pos), h_vec)/h, np.dot(e_vec, pos)))%360

    # Heights of the perigee and apogee points above the ellipsoid
    p = h**2/GM_EARTH
    e_dir = e_vec/e if e > 0 else pos/r
    perigee_ht = float(geodeticHeight(e_dir*p/(1 + e)))
    apogee_ht = None
    period = None
    mean_motion = None
    if e < 1:
        apogee_ht = float(geodeticHeight(-e_dir*p/(1 - e)))
        period = 2*np.pi*np.sqrt(a**3/GM_EARTH)/60.0
        mean_motion = 1440.0/period

    return {'a': a, 'e': e, 'i': incl, 'node': node, 'peri': peri, 'true_anomaly': true_anomaly, \
        'perigee_ht': perigee_ht, 'apogee_ht': apogee_ht, 'period': period, 'mean_motion': mean_motion, \
        'speed': v}



def rotateAboutZ(vectors, angle):
    """ Rotate vectors about the z axis.

    Arguments:
        vectors: [ndarray] Vectors, shape (N, 3).
        angle: [float] Angle of the rotation, counterclockwise seen from +z (rad).

    Return:
        [ndarray] Rotated vectors, shape (N, 3).
    """

    cos_a, sin_a = np.cos(angle), np.sin(angle)

    return np.column_stack([cos_a*vectors[:, 0] - sin_a*vectors[:, 1], sin_a*vectors[:, 0] \
        + cos_a*vectors[:, 1], vectors[:, 2]])



class GeocentricMeasurements(object):
    def __init__(self, traj):
        """ Measurements of the stations taken from a Trajectory object, in the units of the geocentric fit.

        Arguments:
            traj: [Trajectory object] Trajectory with the observations infilled. The times are taken from the
                Julian dates of the points, so a trajectory solved or not can be given.
        """

        self.jd_ref = None
        self.stations = []

        observations = [obs for obs in traj.observations if not obs.ignore_station]
        self.jd_ref = min([np.min(obs.JD_data[obs.ignore_list == 0]) for obs in observations])

        for obs in observations:

            used = obs.ignore_list == 0
            if np.count_nonzero(used) < 2:
                continue

            self.stations.append({'station_id': str(obs.station_id), \
                'times': (obs.JD_data[used] - self.jd_ref)*86400.0, \
                'stat_pos': obs.stat_eci_los[used]/1000.0, \
                'meas_dir': obs.meas_eci_los[used]})



    def timeRange(self):
        """ Earliest and latest time of the measurements.

        Return:
            (t_min, t_max): [float] Times from jd_ref (s).
        """

        all_times = np.concatenate([stat['times'] for stat in self.stations])

        return np.min(all_times), np.max(all_times)



class GeocentricFit(object):
    def __init__(self, measurements, atmosphere, n_beta=1, ablation=False, fit_offsets=True, j4=True):
        """ Fit of a path propagated under the gravity of the Earth and the drag of the air to the measured
            lines of sight.

        Arguments:
            measurements: [GeocentricMeasurements] Measurements of the stations.
            atmosphere: [AtmosphereProfile] Air density profile.

        Keyword arguments:
            n_beta: [int] Number of values of the ballistic coefficient, 1 for a constant one, or 2 for one
                which changes smoothly at a fitted time, as after a fragmentation. 1 by default.
            ablation: [bool] With one value, let the logarithm of the ballistic coefficient change linearly
                over the observed time, as for an object which loses mass. It is constant before the observed
                part. False by default.
            fit_offsets: [bool] Fit the timing offsets of the stations other than the first one. True by
                default.
            j4: [bool] Include the J4 term of the gravity. True by default.
        """

        self.measurements = measurements
        self.atmosphere = atmosphere
        if ablation and (n_beta != 1):
            raise ValueError("The ablation is only fitted with one ballistic coefficient")

        self.n_beta = n_beta
        self.ablation = ablation
        self.fit_offsets = fit_offsets
        self.j4 = j4

        self.t_min, self.t_max = measurements.timeRange()
        self.t_ref = self.t_min
        self.switch_width = max(1.0, SWITCH_WIDTH_FRAC*(self.t_max - self.t_min))

        # Number of parameters of the ballistic coefficient, one value (and its change by ablation) or two
        #   values and the time of the change
        if n_beta == 1:
            self.n_beta_params = 2 if ablation else 1
        else:
            self.n_beta_params = 3

        # Noise of each station (rad), updated from the residuals
        self.station_sigma = np.full(len(measurements.stations), np.radians(1.0/3600))

        self.params = None
        self.n_evaluations = 0
        self.runtime = None
        self.success = False



    def unpack(self, params):
        """ Split the parameters of the fit.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            (pos, vel, betas, offsets): State at t_ref (km, km/s), ballistic coefficients (kg/m^2) and timing
                offsets of the stations (s), the first one being 0. With ablation, the ballistic coefficients
                are the ones at the beginning and at the end of the observed part.
        """

        pos = params[0:3]
        vel = params[3:6]
        betas = 10**params[6:6 + self.n_beta]
        if self.ablation:
            betas = np.array([10**params[6], 10**(params[6] + params[7])])

        offsets = np.zeros(len(self.measurements.stations))
        if self.fit_offsets:
            offsets[1:] = params[6 + self.n_beta_params:]

        return pos, vel, betas, offsets



    def switchTime(self, params):
        """ Time of the change between the two ballistic coefficients (s), or None for a constant one. """

        if self.n_beta == 1:
            return None

        return params[8]



    def propagator(self, params):
        """ Make the propagator with the ballistic coefficient given by the parameters.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            [GeocentricPropagator] The propagator.
        """

        if self.ablation:

            # Change the logarithm of the coefficient linearly over the observed time only
            log_beta, slope, t_ref, duration = params[6], params[7], self.t_ref, self.t_max - self.t_min

            def beta(t):
                return 10**(log_beta + slope*min(max((t - t_ref)/duration, 0.0), 1.0))

        elif self.n_beta == 1:
            beta = 10**params[6]

        else:

            # Change the logarithm of the coefficient smoothly, so the fit can move the time of the change
            log_beta_1, log_beta_2, t_switch, width = params[6], params[7], params[8], self.switch_width

            def beta(t):
                arg = np.clip((t - t_switch)/width, -50.0, 50.0)
                return 10**(log_beta_1 + (log_beta_2 - log_beta_1)/(1.0 + np.exp(-arg)))

        return GeocentricPropagator(atmosphere=self.atmosphere, beta=beta, j4=self.j4)



    def losResiduals(self, params, weighted=True):
        """ Compute the residuals of the lines of sight: the component of the direction to the model position
            perpendicular to the measured direction, for every point.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Keyword arguments:
            weighted: [bool] Divide by the noise of the station. True by default.

        Return:
            [ndarray] Residuals (rad, or in units of the noise), three per point.
        """

        self.n_evaluations += 1

        pos, vel, _, offsets = self.unpack(params)

        # A station whose clock is ahead measured the object at an earlier time
        true_times = [stat['times'] - off for stat, off in zip(self.measurements.stations, offsets)]
        all_times = np.concatenate(true_times)

        model_pos, _ = self.propagator(params).statesAtTimes(pos, vel, self.t_ref, all_times)

        res_list = []
        i = 0
        for stat, off, sigma in zip(self.measurements.stations, offsets, self.station_sigma):

            n = len(stat['times'])

            # Rotate the station and the measured directions, which were computed from the local horizontal
            #   coordinates at the recorded time, back to the true time of the measurements
            angle = -OMEGA_EARTH*off
            stat_pos = rotateAboutZ(stat['stat_pos'], angle)
            meas = rotateAboutZ(stat['meas_dir'], angle)

            model_dir = model_pos[i:i + n] - stat_pos
            model_dir /= np.linalg.norm(model_dir, axis=1)[:, None]
            perp = model_dir - np.sum(model_dir*meas, axis=1)[:, None]*meas

            res_list.append((perp/sigma if weighted else perp).ravel())
            i += n

        return np.concatenate(res_list)



    def residuals(self, params):
        """ Compute the weighted residuals of the fit: those of the lines of sight, and for two ballistic
            coefficients the prior which ties them together.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            [ndarray] Residuals in units of their noise.
        """

        res = self.losResiduals(params)

        if self.n_beta == 2:
            res = np.append(res, (params[6] - params[7])/BETA_PRIOR_DEX)

        return res



    def stationResidualsRMS(self, params):
        """ Compute the angular RMS residual of every station.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            [ndarray] RMS residuals (rad).
        """

        res = self.losResiduals(params, weighted=False)

        rms = []
        i = 0
        for stat in self.measurements.stations:
            n = 3*len(stat['times'])
            rms.append(np.sqrt(np.sum(res[i:i + n]**2)/len(stat['times'])))
            i += n

        return np.array(rms)



    def bounds(self):
        """ Bounds of the parameters: the ballistic coefficients, the time of the change and the offsets.

        Return:
            (lower, upper): [ndarray] Lower and upper bounds.
        """

        n_params = 6 + self.n_beta_params + (len(self.measurements.stations) - 1 if self.fit_offsets else 0)
        lower = np.full(n_params, -np.inf)
        upper = np.full(n_params, np.inf)

        lower[6:6 + self.n_beta] = np.log10(BETA_MIN)
        upper[6:6 + self.n_beta] = np.log10(BETA_MAX)

        if self.ablation:
            lower[7] = -MAX_ABLATION_DEX
            upper[7] = MAX_ABLATION_DEX

        if self.n_beta == 2:
            margin = 0.1*(self.t_max - self.t_min)
            lower[8] = self.t_min + margin
            upper[8] = self.t_max - margin

        lower[6 + self.n_beta_params:] = -MAX_OFFSET
        upper[6 + self.n_beta_params:] = MAX_OFFSET

        return lower, upper



    def solve(self, params, loss):
        """ Run the least squares fit from the given parameters.

        Arguments:
            params: [ndarray] Starting parameters.
            loss: [str] Loss function of scipy.optimize.least_squares, 'linear' or 'huber'.

        Return:
            [OptimizeResult] The result.
        """

        lower, upper = self.bounds()
        params = np.clip(params, lower + 1e-9, upper - 1e-9)

        # Scale of the parameters for the trust region
        if self.n_beta == 2:
            beta_scale = [0.3, 0.3, 1.0]
        else:
            beta_scale = [0.3]*self.n_beta_params

        x_scale = np.array([1.0]*3 + [0.01]*3 + beta_scale + [0.05]*(len(params) - 6 - self.n_beta_params))

        return scipy.optimize.least_squares(self.residuals, params, x_scale=x_scale, loss=loss, \
            f_scale=ROBUST_SCALE, diff_step=1e-7, max_nfev=MAX_EVALUATIONS, bounds=(lower, upper))



    def updateNoise(self, params):
        """ Take the RMS residual of each station as its noise. """

        self.station_sigma = np.maximum(self.stationResidualsRMS(params), np.radians(1.0/3600))



    def fit(self, pos, vel, beta=None, offsets=None):
        """ Fit the path, starting from the given state.

        Arguments:
            pos: [ndarray] Initial position at t_ref (km).
            vel: [ndarray] Initial velocity at t_ref (km/s).

        Keyword arguments:
            beta: [float] Initial ballistic coefficient (kg/m^2). None by default, in which case the one of
                BETA_SCAN which fits best with the initial state is taken.
            offsets: [ndarray] Initial timing offsets of the stations (s). None by default, which means zero.

        Return:
            self
        """

        t_start = time.time()

        if offsets is None:
            offsets = np.zeros(len(self.measurements.stations))

        # With two ballistic coefficients or with ablation, start from the fit with a constant one
        if (self.n_beta == 2) or self.ablation:
            single = GeocentricFit(self.measurements, self.atmosphere, n_beta=1, \
                fit_offsets=self.fit_offsets, j4=self.j4).fit(pos, vel, beta=beta, offsets=offsets)
            self.n_evaluations += single.n_evaluations
            self.station_sigma = single.station_sigma.copy()

            if self.ablation:
                self.fitAblation(single.params)
            else:
                self.fitTwoCoefficients(single.params)

        else:
            self.fitOneCoefficient(pos, vel, beta, offsets)

        self.runtime = time.time() - t_start

        return self



    def fitOneCoefficient(self, pos, vel, beta, offsets):
        """ Fit with a constant ballistic coefficient: a least squares fit with equal weights from the
            starting state, then a robust fit with the noise of each station taken from the residuals.

        Arguments:
            pos: [ndarray] Initial position at t_ref (km).
            vel: [ndarray] Initial velocity at t_ref (km/s).
            beta: [float] Initial ballistic coefficient (kg/m^2), or None to scan BETA_SCAN.
            offsets: [ndarray] Initial timing offsets of the stations (s).
        """

        def _params(beta_start):
            params = list(pos) + list(vel) + [np.log10(beta_start)]
            if self.fit_offsets:
                params += list(offsets[1:])
            return np.array(params, dtype=float)

        # Take the ballistic coefficient which fits best with the initial state
        if beta is None:
            costs = [np.sum(self.residuals(_params(beta_scan))**2) for beta_scan in BETA_SCAN]
            beta = BETA_SCAN[int(np.argmin(costs))]

        result = self.solve(_params(beta), 'linear')

        self.updateNoise(result.x)
        result = self.solve(result.x, 'huber')

        self.updateNoise(result.x)
        self.params = result.x
        self.success = result.success



    def fitAblation(self, single_params):
        """ Fit with a ballistic coefficient which changes by ablation, starting from the fit with a constant
            one.

        Arguments:
            single_params: [ndarray] Parameters of the fit with a constant ballistic coefficient.
        """

        params = np.concatenate([single_params[:7], [0.0], single_params[7:]])
        result = self.solve(params, 'huber')

        self.updateNoise(result.x)
        result = self.solve(result.x, 'huber')

        self.updateNoise(result.x)
        self.params = result.x
        self.success = result.success



    def fitTwoCoefficients(self, single_params):
        """ Fit with two ballistic coefficients, starting from the fit with one and from several times of the
            change, and keep the best fit.

        Arguments:
            single_params: [ndarray] Parameters of the fit with one ballistic coefficient.
        """

        best = None
        for frac in SWITCH_STARTS:

            t_switch = self.t_min + frac*(self.t_max - self.t_min)
            params = np.concatenate([single_params[:7], [single_params[6], t_switch], single_params[7:]])

            result = self.solve(params, 'huber')
            if (best is None) or (result.cost < best.cost):
                best = result

        # Refit the best one with the noise from its residuals
        self.updateNoise(best.x)
        result = self.solve(best.x, 'huber')

        self.updateNoise(result.x)
        self.params = result.x
        self.success = result.success



    def stateAt(self, t):
        """ State of the fitted path at the given time.

        Arguments:
            t: [float] Time from the reference Julian date of the measurements (s).

        Return:
            (pos, vel): [ndarray] Position (km) and velocity (km/s).
        """

        pos, vel, _, _ = self.unpack(self.params)
        pos_t, vel_t = self.propagator(self.params).statesAtTimes(pos, vel, self.t_ref, np.array([t]))

        return pos_t[0], vel_t[0]



    def entryState(self, height=ENTRY_INTERFACE_HT, t_limit=3600.0):
        """ Propagate the fitted path backward to the entry interface, with the ballistic coefficient fitted
            at the beginning of the observed part.

        Keyword arguments:
            height: [float] Height of the entry interface (km). ENTRY_INTERFACE_HT by default.
            t_limit: [float] Longest time to propagate backward (s). 3600 by default.

        Return:
            (t, pos, vel): Time (s), position (km) and velocity (km/s) at the entry interface, or None if the
                path does not reach that height.
        """

        pos, vel, _, _ = self.unpack(self.params)

        return self.propagator(self.params).heightCrossing(pos, vel, self.t_ref, height, self.t_ref - t_limit)
