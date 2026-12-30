""" Flight of a fragment which separated from the main body of a meteor, to get its ballistic coefficient and
its mass from how far it lags behind the main body.

An additional fragment is often seen by one station only, or by stations which hardly converge for its few
points, so it has no useful trajectory of its own. The path of the main body is known much better, and the
fragment follows it closely, as it left it with the same velocity. Every line of sight to the fragment then
gives a position along the path, and the lag of the fragment behind the main body at the same time tells how
much more the air slowed it down.

A fragment is released from the main body at a height, with the position and the velocity the main body had
there (wmpl.Utils.DragFit), and flies on its own under the drag, the gravity and the mass loss by ablation:

    dv/dt = -K*rho*v_air*|v_air| - GM*r/r**3
    dm/dt = -sigma*K*rho*|v_air|**3*m

where v_air is the velocity relative to the air, which rotates with the Earth, rho the MSIS air density,
sigma the ablation coefficient and K = Gamma*A/(m**(1/3)*rho_m**(2/3)) the ballistic coefficient, which grows
as m**(-1/3). There is no wind. The heights of separation and the values of K which bring the fragment to
where it was seen are weighted by the likelihood of the measured positions along the path. A break-up also
pushes the fragments sideways, by an unknown velocity which is part of the errors of these positions.

The picks of a fragment have the noise of those of the main body from the same station, measured about its
drag fit. A part of it drifts slowly, e.g. as the picks follow the wake or as the image saturates, so the
points close in time are off together. If they were taken as independent, the intervals would be too narrow.

The lag alone does not fix the height of separation well, as a heavier fragment which separated higher arrives
at the same place as a lighter one which separated lower. If the height is known, e.g. from a flare, K and the
mass are known much better.

The mass follows from K for an assumed bulk density and Gamma*A, as the dynamic mass of the main body does.
The mass at the separation also depends on the assumed ablation coefficient, which the lag does not fix.
"""

from __future__ import print_function, division, absolute_import

import copy

import numpy as np

from wmpl.Utils.AtmosphereDensity import getAtmDensity_vect
from wmpl.Utils.DragFit import BULK_DENSITY, DragFit
from wmpl.Utils.GeoidHeightEGM96 import mslToWGS84Height
from wmpl.Utils.Math import correlatedNoise, vectNorm, weightedQuantiles
from wmpl.Utils.Physics import ABLATION_COEFF_CHONDRITE, GAMMA_A, ballisticCoeffMass, \
    earthRotationVelocity, groundFixed
from wmpl.Utils.TrajConversions import EARTH, G, cartesian2Geo, geodeticHeight


# Range of the ballistic coefficient at the separation (m^2/kg), from tens of tonnes to a fraction of a gram
FRAGMENT_K_MIN = 1e-4
FRAGMENT_K_MAX = 5e-2

# Integration step (s)
FRAGMENT_FLIGHT_STEP = 0.01

# Error of the time offset between two stations (s), measured on simulated fireballs with estimated offsets
FRAGMENT_TIME_ERROR = 0.007

# Standard deviation of each of the two components of the velocity a fragment gets across the motion when it
#   separates (m/s), for speeds which are below 150 m/s in 95 % of the cases
FRAGMENT_SIDE_SPEED = 60.0

# Smallest noise of the picks of a station (rad), 0.1 arcsec
FRAGMENT_MIN_NOISE = np.radians(0.1/3600)

# Quantiles of the values of a fragment, the 95 % and the 68 % intervals and the median
FRAGMENT_QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)



def alongMotionDistance(pos, vel, stat, los):
    """ Compute how far ahead of given positions, along their direction of motion, a line of sight passes.

    Arguments:
        pos: [ndarray] Positions (m), one row each.
        vel: [ndarray] Velocities at the positions (m/s), one row each.
        stat: [ndarray] Position of the station (m), or one row for every position.
        los: [ndarray] Unit vector of the line of sight, or one row for every position.

    Return:
        (ahead, off):
            - ahead: [ndarray] Distances along the motion to the point closest to the line of sight (m).
            - off: [ndarray] Distances between the line of motion and the line of sight (m).
    """

    motion = vel/np.linalg.norm(vel, axis=-1, keepdims=True)
    from_station = stat - pos

    cos_angle = np.sum(motion*los, axis=-1)
    along_motion = np.sum(motion*from_station, axis=-1)
    along_los = np.sum(los*from_station, axis=-1)

    # Take the closest points of the two lines
    sin_sq = np.maximum(1.0 - cos_angle**2, 1e-12)
    ahead = (along_motion - cos_angle*along_los)/sin_sq
    dist = (cos_angle*along_motion - along_los)/sin_sq
    off = np.linalg.norm(from_station + dist[..., None]*los - ahead[..., None]*motion, axis=-1)

    return ahead, off



def lengthPerRadian(traj, obs):
    """ Compute the length along the path of a radian on the sky, at every point of a station.

    Arguments:
        traj: [Trajectory object] Solved trajectory.
        obs: [ObservedPoints object] One of its observations.

    Return:
        [ndarray] Lengths along the path (m).
    """

    from_station = np.array(obs.model_eci) - np.array(obs.stat_eci_los)
    dist = np.linalg.norm(from_station, axis=1)
    cos_angle = from_station.dot(traj.radiant_eci_mini)/dist

    return dist/np.sqrt(np.maximum(1.0 - cos_angle**2, 1e-12))



def pickNoise(drag_fit):
    """ Measure the noise of the picks of every station along the path, from how far its points of the main
        body are from the drag fit. A part of it is a drift, which the points close in time share (see
        wmpl.Utils.Math.correlatedNoise).

    Arguments:
        drag_fit: [DragFit object] Drag fit of the main body.

    Return:
        (noise, drift_time):
            - noise: [dict] {station_id: (own, drift)}, standard deviations of the noise which is different in
                every point and of the drift, as angles on the sky (rad).
            - drift_time: [float] Correlation time of the drift (s).
    """

    traj = drag_fit.traj

    station_ids, times, lengths, scale = [], [], [], []
    for obs in traj.observations:

        if obs.ignore_station:
            continue

        used = np.array(obs.ignore_list) == 0
        station_ids += [str(obs.station_id)]*np.count_nonzero(used)
        times.append(np.array(obs.time_data)[used])
        lengths.append(np.array(obs.state_vect_dist)[used])
        scale.append(lengthPerRadian(traj, obs)[used])

    station_ids = np.array(station_ids)
    times, lengths, scale = np.concatenate(times), np.concatenate(lengths), np.concatenate(scale)

    # Take the residuals as angles, with the derivatives of the fit, which follows a part of the drift
    residuals = (lengths - drag_fit.lengthAtTime(times))/scale
    derivatives = drag_fit.lengthDerivatives(times)/scale[:, None]
    known = np.isfinite(residuals) & np.all(np.isfinite(derivatives), axis=1)

    std_list, fraction, drift_time, _ = correlatedNoise(times[known], residuals[known], station_ids[known], \
        FRAGMENT_MIN_NOISE, derivatives=derivatives[known])
    noise = {station_id: (np.sqrt(1.0 - fraction)*std, np.sqrt(fraction)*std) \
        for station_id, std in zip(np.unique(station_ids[known]), std_list)}

    return noise, drift_time



def stationNoise(noise, station_id):
    """ Get the noise of the picks of a station, the median one if it has no points of the main body.

    Arguments:
        noise: [dict] Noise of the picks of every station, from pickNoise().
        station_id: [str] ID of the station.

    Return:
        (own, drift): [tuple of floats] Standard deviations of the noise of every point and of the drift
            (rad).
    """

    return noise.get(station_id, np.median(list(noise.values()), axis=0))



def driftCovariance(drift_std, times, drift_time):
    """ Compute the covariance of the drift of the picks of a station, which falls exponentially with the time
        between them.

    Arguments:
        drift_std: [ndarray] Standard deviations of the drift of the picks.
        times: [ndarray] Times of the picks (s).
        drift_time: [float] Correlation time of the drift (s).

    Return:
        [ndarray] Covariance matrix.
    """

    return np.outer(drift_std, drift_std)*np.exp(-np.abs(times[:, None] - times[None, :])/drift_time)



def stationErrors(traj, drag_fit, station_id, times, speed, n_points=15):
    """ Estimate the two errors along the path which all points of a fragment from a station share. One is how
        far off the modelled motion the points of the main body from the station are at that time, as the mean
        over the closest ones. The other is the error of the time offset of the station, which moves the
        points in proportion to their speed.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main body.
        drag_fit: [DragFit object] Drag fit of the main body.
        station_id: [str] ID of the station in the trajectory.
        times: [ndarray] Times of the points from the reference time of the trajectory (s).
        speed: [ndarray] Speeds at those times (m/s).

    Keyword arguments:
        n_points: [int] Number of points of the main body. 15 by default.

    Return:
        [ndarray] The two errors of every point (m), one row for each error. The first one is 0 if the station
            has no used points of the main body.
    """

    mismatch = 0.0
    for obs in traj.observations:

        used = np.array(obs.ignore_list) == 0
        if (str(obs.station_id) != str(station_id)) or (not np.any(used)):
            continue

        time_data, len_data = np.array(obs.time_data)[used], np.array(obs.state_vect_dist)[used]
        near = np.argsort(np.abs(time_data - np.mean(times)))[:n_points]
        mismatch = float(np.nanmean(len_data[near] - drag_fit.lengthAtTime(time_data[near])))
        break

    return np.array([np.full(len(times), mismatch), FRAGMENT_TIME_ERROR*speed])



class FragmentFlight(object):
    def __init__(self, traj, sigma=ABLATION_COEFF_CHONDRITE, drag_fit=None, errors=None):
        """ Prepare the motion of the main body and the air for the flights of its fragments.

        Arguments:
            traj: [Trajectory object] Solved trajectory of the main body.

        Keyword arguments:
            sigma: [float] Ablation coefficient of the fragments (s^2/m^2). ABLATION_COEFF_CHONDRITE by
                default.
            drag_fit: [DragFit object] Drag fit of the main body. None by default, in which case it is fitted.
            errors: [tuple] Error of the position of every point of a fragment along the path, and the error
                shared by all points of a station (m). None by default, in which case they are estimated (see
                pointErrors()).
        """

        # The frame of a solution with fixed stations rotates with the air
        if getattr(traj, 'orbit_los_success', True) is False:
            raise ValueError("The fragments cannot be flown from a solution with fixed stations")

        self.traj = traj
        self.sigma = sigma
        self.errors = errors
        self.drag_fit = DragFit(traj) if (drag_fit is None) else drag_fit

        # Measure the noise of the picks on the main body
        self.noise, self.drift_time = pickNoise(self.drag_fit) if (errors is None) else ({}, np.inf)

        # Tabulate the motion of the main body from its first point to the end of its model
        times = self.drag_fit.timeAtLength([self.drag_fit.len_first, self.drag_fit.len_last])
        t_end = np.nanmax(self.drag_fit.time_grid[self.drag_fit._valid])
        self.t_beg, self.t_last = times
        self.t_grid = np.linspace(self.t_beg, min(t_end, self.t_last + 3.0), 2000)
        pos_grid = self.drag_fit.eciAtLength(self.drag_fit.lengthAtTime(self.t_grid))

        # Height of the mean sea level above the ellipsoid at the middle of the path
        self.jd = traj.jdt_ref + np.mean(times)/86400.0
        self.lat, self.lon, _ = cartesian2Geo(self.jd, *pos_grid[len(pos_grid)//2])
        self.geoid_height = float(mslToWGS84Height(self.lat, self.lon, 0.0))

        self._setPath(pos_grid)

        # Tabulate the air density there
        self.atm_ht = np.arange(0.0, np.max(self.ht_grid) + 5000.0, 250.0)
        self.atm_log_rho = np.log(getAtmDensity_vect(np.full_like(self.atm_ht, self.lat), \
            np.full_like(self.atm_ht, self.lon), self.atm_ht, np.full_like(self.atm_ht, self.jd)))



    def _setPath(self, pos_grid):
        """ Set the path of the main body, and compute what is tabulated along it.

        Arguments:
            pos_grid: [ndarray] ECI positions of the main body at the times of the grid (m), one row each.
        """

        self.pos_grid = pos_grid
        self.vel_grid = np.gradient(self.pos_grid, self.t_grid, axis=0)
        self.ht_grid = self.heightAt(self.pos_grid)

        # Path of the main body over the ground, which the fragments follow later, and the distance along it
        self.ground_grid = groundFixed(self.pos_grid, self.t_grid)
        self.ground_dir_grid = np.gradient(self.ground_grid, self.t_grid, axis=0)
        self.ground_dir_grid /= np.linalg.norm(self.ground_dir_grid, axis=1)[:, None]
        steps = np.linalg.norm(np.diff(self.ground_grid, axis=0), axis=1)
        self.path_grid = np.r_[0.0, np.cumsum(steps)]



    def movedTo(self, traj):
        """ Move the path of the main body to another solution of its trajectory, e.g. one of the Monte Carlo
            runs, by a straight line in time fitted to the differences between the points of that solution
            and it, so one drag fit serves all runs. Only for projectPoints(), as the air stays the same.

        Arguments:
            traj: [Trajectory object] The other solution.

        Return:
            [FragmentFlight object] The flights from the moved path.
        """

        used = [obs for obs in traj.observations if not obs.ignore_station]
        jd = np.concatenate([obs.JD_data[obs.ignore_list == 0] for obs in used])
        eci = np.concatenate([obs.model_eci[obs.ignore_list == 0] for obs in used])

        # Fit the differences of the points on the grid
        times = (jd - self.traj.jdt_ref)*86400.0
        on_grid = (times >= self.t_grid[0]) & (times <= self.t_grid[-1])
        slope, offset = np.polyfit(times[on_grid], (eci - self.mainState(times)[0])[on_grid], 1)

        moved = copy.copy(self)
        moved._setPath(self.pos_grid + np.outer(self.t_grid, slope) + offset)

        return moved



    def heightAt(self, pos):
        """ Compute the heights above the mean sea level of ECI positions (m), one row each. """

        return 1000.0*geodeticHeight(np.asarray(pos)/1000.0) - self.geoid_height



    def mainState(self, time_arr):
        """ Compute the ECI positions and velocities of the main body.

        Arguments:
            time_arr: [ndarray] Times from the reference time of the trajectory (s).

        Return:
            (pos, vel): [tuple of ndarrays] Positions (m) and velocities (m/s), one row for every time.
        """

        time_arr = np.atleast_1d(time_arr)

        return tuple([np.column_stack([np.interp(time_arr, self.t_grid, grid[:, i]) for i in range(3)]) \
            for grid in (self.pos_grid, self.vel_grid)])



    def timeAtHeight(self, ht):
        """ Compute the times at which the main body passed heights above the mean sea level (m), on the
            descending part of its path.
        """

        i_low = np.argmin(self.ht_grid)

        return np.interp(-np.atleast_1d(ht), -self.ht_grid[:i_low + 1], self.t_grid[:i_low + 1])



    def _derivatives(self, pos, vel, log_mass, k_sep):
        """ Compute the acceleration and the rate of the logarithm of the mass of flying fragments.

        Arguments:
            pos: [ndarray] ECI positions (m), one row for every fragment.
            vel: [ndarray] ECI velocities (m/s), one row for every fragment.
            log_mass: [ndarray] Logarithms of the ratio of the masses to those at the separation.
            k_sep: [ndarray] Ballistic coefficients at the separation (m^2/kg).

        Return:
            (acc, log_mass_rate): [tuple of ndarrays] Accelerations (m/s^2) and rates (1/s).
        """

        # Take the velocity relative to the air, which rotates with the Earth
        vel_air = vel - earthRotationVelocity(pos)
        speed = np.linalg.norm(vel_air, axis=1)

        rho = np.exp(np.interp(self.heightAt(pos), self.atm_ht, self.atm_log_rho))
        drag = k_sep*np.exp(-log_mass/3.0)*rho*speed

        r = np.linalg.norm(pos, axis=1)
        acc = -drag[:, None]*vel_air - (G*EARTH.MASS/r**3)[:, None]*pos

        return acc, -self.sigma*drag*speed**2



    def fly(self, t_sep, k_sep, t_obs):
        """ Fly fragments from their separation, all at once. Before the separation a fragment moves with the
            main body.

        Arguments:
            t_sep: [ndarray] Times of the separation from the reference time of the trajectory (s).
            k_sep: [ndarray] Ballistic coefficients at the separation (m^2/kg).
            t_obs: [ndarray] Times at which the fragments are wanted (s).

        Return:
            (pos, vel, k_obs): [tuple of ndarrays] ECI positions (m) and velocities (m/s) of shape
                (times, fragments, 3), and ballistic coefficients (m^2/kg) of shape (times, fragments).
        """

        t_sep, k_sep = [arr.copy() for arr in np.broadcast_arrays(np.atleast_1d(np.asarray(t_sep, \
            dtype=np.float64)), np.atleast_1d(np.asarray(k_sep, dtype=np.float64)))]
        t_obs = np.atleast_1d(np.asarray(t_obs, dtype=np.float64))

        pos, vel = self.mainState(t_sep)
        log_mass = np.zeros(len(t_sep))

        # Start from the main body for the times before the separation
        pos_obs, vel_obs = [np.repeat(state[:, None, :], len(t_sep), axis=1) \
            for state in self.mainState(t_obs)]
        k_obs = np.repeat(k_sep[None, :], len(t_obs), axis=0)

        # Step through a regular grid of times and the times wanted
        steps = np.arange(np.min(t_sep), np.max(t_obs), FRAGMENT_FLIGHT_STEP)
        t_steps = np.unique(np.concatenate([steps, t_obs[t_obs > np.min(t_sep)]]))
        for t0, t1 in zip(t_steps[:-1], t_steps[1:]):

            # Fly the fragments already separated, from their separation in their first step
            sep = np.where(t_sep < t1)[0]
            dt = t1 - np.maximum(t_sep[sep], t0)
            dtv = dt[:, None]
            k, x0, v0, m0 = k_sep[sep], pos[sep], vel[sep], log_mass[sep]

            # Take a step of the 4th order Runge-Kutta method
            a1, m1 = self._derivatives(x0, v0, m0, k)
            v2 = v0 + dtv/2*a1
            a2, m2 = self._derivatives(x0 + dtv/2*v0, v2, m0 + dt/2*m1, k)
            v3 = v0 + dtv/2*a2
            a3, m3 = self._derivatives(x0 + dtv/2*v2, v3, m0 + dt/2*m2, k)
            v4 = v0 + dtv*a3
            a4, m4 = self._derivatives(x0 + dtv*v3, v4, m0 + dt*m3, k)

            pos[sep] = x0 + dtv/6*(v0 + 2*v2 + 2*v3 + v4)
            vel[sep] = v0 + dtv/6*(a1 + 2*a2 + 2*a3 + a4)
            log_mass[sep] = m0 + dt/6*(m1 + 2*m2 + 2*m3 + m4)

            # Keep the states at the times wanted
            for i in np.where(t_obs == t1)[0]:
                pos_obs[i, sep], vel_obs[i, sep] = pos[sep], vel[sep]
                k_obs[i, sep] = k_sep[sep]*np.exp(-log_mass[sep]/3.0)

        return pos_obs, vel_obs, k_obs



    def projectPoints(self, times, stat, los):
        """ Find the points of the path of the main body over the ground closest to lines of sight, and how
            far behind the main body they were.

        Arguments:
            times: [ndarray] Times of the lines of sight from the reference time of the trajectory (s).
            stat: [ndarray] ECI positions of the station (m), one row for every line of sight.
            los: [ndarray] ECI unit vectors of the lines of sight, one row each.

        Return:
            [dict] For every line of sight, in arrays: path (distance along the path, m), ht (height above
                the mean sea level, m), dist (distance from the station, m), off (distance between the line
                of sight and the path, m, with opposite signs on the two sides of it), cot_angle (cotangent
                of the angle between them) and lag (distance along the path behind the main body at the same
                time, m, NaN outside its modelled motion). A line of sight which passes beyond an end of the
                modelled path is compared with its straight continuation.
        """

        stat, los = groundFixed(stat, times), groundFixed(los, times)

        points = {name: np.zeros(len(times)) for name in ('path', 'ht', 'dist', 'off', 'cot_angle')}
        for i in range(len(times)):

            # Find the closest node of the path, and the closest point around it
            from_station = self.ground_grid - stat[i]
            across = from_station - np.outer(from_station.dot(los[i]), los[i])
            j = np.argmin(np.sum(across**2, axis=1))
            direction = self.ground_dir_grid[j]
            ahead = alongMotionDistance(self.ground_grid[j][None, :], direction[None, :], stat[i], los[i])[0]

            cos_angle = abs(np.dot(direction, los[i]))
            points['path'][i] = self.path_grid[j] + ahead[0]
            points['ht'][i] = self.heightAt(self.ground_grid[j] + ahead*direction)
            points['dist'][i] = np.linalg.norm(from_station[j])
            points['off'][i] = np.dot(from_station[j], vectNorm(np.cross(los[i], direction)))
            points['cot_angle'][i] = cos_angle/np.sqrt(max(1.0 - cos_angle**2, 1e-12))

        points['lag'] = np.interp(times, self.t_grid, self.path_grid, left=np.nan, right=np.nan) \
            - points['path']

        return points



    def pointErrors(self, station_ids, times, stat, los):
        """ Estimate the errors of the positions of a fragment along the path. Every point has its own, from
            the noise of its station on the main body (see pickNoise()), or from the scatter of the points
            about a smooth motion if it is larger. The points of a station close in time share its drift, and
            all of them share two others (see stationErrors()). The errors given to the object replace all of
            them.

        Arguments:
            station_ids: [list] ID of the station of every line of sight.
            times: [ndarray] Times of the lines of sight from the reference time of the trajectory (s).
            stat: [ndarray] ECI positions of the station (m), one row for every line of sight.
            los: [ndarray] ECI unit vectors of the lines of sight, one row each.

        Return:
            (point_std, shared, drift_std): [tuple of ndarrays] Standard deviations of the own errors (m),
                the two errors every point shares with all of its station (m), one row for each one, and
                standard deviations of the drift (m).
        """

        # Use the given errors
        if self.errors is not None:
            return np.full(len(times), float(self.errors[0])), np.outer([self.errors[1], 0.0], \
                np.ones(len(times))), np.zeros(len(times))

        station_ids = np.array([str(station_id) for station_id in station_ids])
        points = self.projectPoints(times, stat, los)

        # Length along the path of a radian on the sky
        scale = points['dist']*np.hypot(1.0, points['cot_angle'])

        point_std, shared, drift_std = np.zeros(len(times)), np.zeros((2, len(times))), np.zeros(len(times))
        for station_id in np.unique(station_ids):

            sel = station_ids == station_id
            t, path = times[sel] - np.mean(times[sel]), points['path'][sel]

            # Take the noise of the station on the main body, at the distance of the fragment
            own_noise, drift_noise = stationNoise(self.noise, station_id)
            drift_std[sel] = drift_noise*scale[sel]

            # Fit the motion with a polynomial of a degree which leaves enough points for the scatter
            degree = int(np.clip((len(np.unique(t)) - 1)//3, 0, 3))
            motion = np.polyfit(t, path, degree)
            scatter = 0.0
            if len(t) > degree + 2:

                # Leave out the part of the scatter which the drift is expected to give
                basis = np.linalg.qr(np.vander(t, degree + 1))[0]
                drift_cov = driftCovariance(drift_std[sel], t, self.drift_time)
                drift_part = np.trace(drift_cov) - np.sum(basis*drift_cov.dot(basis))
                res_sq = np.sum((path - np.polyval(motion, t))**2)
                scatter = np.sqrt(max(res_sq - drift_part, 0.0)/(len(t) - degree - 1))

            point_std[sel] = np.maximum(np.maximum(scatter, own_noise*scale[sel]), 1.0)

            # Take the speed of the main body if there are too few points
            speed = np.polyval(np.polyder(motion), t) if (degree > 0) else \
                np.linalg.norm(self.mainState(times[sel])[1], axis=1)

            # Errors common to the points of the station
            shared[:, sel] = stationErrors(self.traj, self.drag_fit, station_id, times[sel], speed)

        return point_std, shared, drift_std



    def sidewaysErrors(self, t_sep, times, los):
        """ Compute the errors of the positions of a fragment along the path due to the unknown velocity it
            got across the motion when it separated. It moves away from the path ever since, and a line of
            sight which is not perpendicular to the motion then passes ahead of it or behind it. The errors
            given to the object replace this one too.

        Arguments:
            t_sep: [ndarray] Times of the separation from the reference time of the trajectory (s).
            times: [ndarray] Times of the lines of sight (s).
            los: [ndarray] ECI unit vectors of the lines of sight, one row each.

        Return:
            [ndarray] Errors for a velocity of 1 sigma along every ECI axis (m), of shape (separations, lines
                of sight, 3). All points share them, also those of other stations.
        """

        if self.errors is not None:
            return np.zeros((len(t_sep), len(times), 3))

        # Compute the shift along the motion for a metre across it in every direction
        motion = self.mainState(times)[1]
        motion /= np.linalg.norm(motion, axis=1)[:, None]
        cos_angle = np.sum(motion*los, axis=1)[:, None]
        shift = cos_angle*(los - cos_angle*motion)/np.maximum(1.0 - cos_angle**2, 1e-12)

        # Multiply it by the distance from the path, which grows from the separation
        dist = FRAGMENT_SIDE_SPEED*np.maximum(times - t_sep[:, None], 0.0)

        return dist[:, :, None]*shift



    def fit(self, station_ids, times, stat, los, n_hts=40, n_k=25):
        """ Weight the heights of separation and the ballistic coefficients by how well the fragment arrives
            to where it was seen. All of the heights from the first point of the main body to the one it had
            at the first point of the fragment are equally likely beforehand, and so are all of the
            logarithms of the ballistic coefficient.

        Arguments:
            station_ids: [list] ID of the station of every line of sight.
            times: [ndarray] Times of the lines of sight from the reference time of the trajectory (s).
            stat: [ndarray] ECI positions of the station (m), one row for every line of sight.
            los: [ndarray] ECI unit vectors of the lines of sight, one row each.

        Keyword arguments:
            n_hts: [int] Number of heights of separation. 40 by default.
            n_k: [int] Number of ballistic coefficients at every height. 25 by default.

        Return:
            [FragmentFit object] The weighted flights. None if the fragment was already seen at the first
                point of the main body.
        """

        times, stat, los = np.asarray(times, dtype=np.float64), np.asarray(stat), np.asarray(los)
        last = np.argmax(times)

        # Separate the fragment between the first point of the main body and the first one of the fragment
        t_first = min(np.min(times), self.t_grid[-1])
        ht_low, ht_high = np.interp([t_first, self.t_beg], self.t_grid, self.ht_grid)
        if (t_first <= self.t_beg) or (ht_high <= ht_low):
            return None

        # Build the covariance of the points, which share some errors in every station
        point_std, shared, drift_std = self.pointErrors(station_ids, times, stat, los)
        ids = np.array([str(station_id) for station_id in station_ids])
        drift_cov = driftCovariance(drift_std, times, self.drift_time)
        cov = np.diag(point_std**2) + (shared.T.dot(shared) + drift_cov)*(ids[:, None] == ids[None, :])

        # Take the heights over the whole range first, and then over those which fit. The height and the
        #   ballistic coefficient are so correlated that the latter is narrowed down at every height
        hts = np.linspace(ht_low, ht_high, n_hts)
        log_k_low = np.full(n_hts, np.log(FRAGMENT_K_MIN))
        log_k_high = np.full(n_hts, np.log(FRAGMENT_K_MAX))
        for n_steps in (4, 3):

            # Add the errors which depend on the time since the separation, with the change of the
            #   determinant of the covariance, which is part of the likelihood
            t_sep = self.timeAtHeight(hts)
            sideways = self.sidewaysErrors(t_sep, times, los)
            cov_sep = cov + np.matmul(sideways, np.swapaxes(sideways, 1, 2))
            cov_inv = np.linalg.inv(cov_sep)
            log_det = np.linalg.slogdet(cov_sep)[1] - np.linalg.slogdet(cov)[1]

            for i_step in range(n_steps):

                log_k = np.linspace(log_k_low, log_k_high, n_k, axis=1)
                step_k = log_k[:, 1] - log_k[:, 0]

                # Compare every flight with the points
                pos, vel, k_obs = self.fly(np.repeat(t_sep, n_k), np.exp(log_k.ravel()), times)
                res = np.array([alongMotionDistance(pos[i], vel[i], stat[i], los[i])[0] \
                    for i in range(len(times))])
                res_sep = np.swapaxes(res.reshape(len(times), n_hts, n_k), 0, 1)
                chi2 = np.sum(res_sep*np.matmul(cov_inv, res_sep), axis=1) + log_det[:, None]

                if i_step == n_steps - 1:
                    break

                # Keep the coefficients which fit at every height, with a margin of one step
                good = chi2 - np.min(chi2, axis=1)[:, None] < 16.0
                log_k_low = np.maximum(np.min(np.where(good, log_k, np.inf), axis=1) - step_k, \
                    np.log(FRAGMENT_K_MIN))
                log_k_high = np.minimum(np.max(np.where(good, log_k, -np.inf), axis=1) + step_k, \
                    np.log(FRAGMENT_K_MAX))

            if n_steps == 3:
                break

            # Narrow the heights to those which fit, with a margin of one step
            fit_hts = hts[np.min(chi2, axis=1) - np.min(chi2) < 16.0]
            step_ht = hts[1] - hts[0]
            hts_fine = np.linspace(max(np.min(fit_hts) - step_ht, ht_low), \
                min(np.max(fit_hts) + step_ht, ht_high), n_hts)

            # Start from the coefficients at the neighbouring heights
            i_ht = np.clip(np.searchsorted(hts, hts_fine), 1, n_hts - 1)
            log_k_low = np.minimum(log_k_low[i_ht - 1], log_k_low[i_ht])
            log_k_high = np.maximum(log_k_high[i_ht - 1], log_k_high[i_ht])
            hts = hts_fine

        # Keep the state of every flight at the last point
        speed = np.linalg.norm(vel[last] - earthRotationVelocity(pos[last]), axis=1)

        return FragmentFit(np.repeat(hts, n_k), np.exp(log_k.ravel()), chi2.ravel(), len(times), \
            (ht_low, ht_high), prior=np.repeat(step_k, n_k), t_last=times[last], \
            ht_last=self.heightAt(pos[last]), vel_last=speed, k_last=k_obs[last], \
            rms=np.sqrt(np.mean(res**2, axis=0)), point_std=point_std, shared_errors=shared, \
            drift_std=drift_std, drift_time=self.drift_time, points=self.projectPoints(times, stat, los), \
            sigma=self.sigma)



class FragmentFit(object):
    def __init__(self, ht_sep, k_sep, chi2, n_points, ht_range, **attributes):
        """ Flights of a fragment weighted by how well they fit its points, from FragmentFlight.fit().

        Arguments:
            ht_sep: [ndarray] Heights of separation above the mean sea level (m), one for every flight.
            k_sep: [ndarray] Ballistic coefficients at the separation (m^2/kg).
            chi2: [ndarray] Chi-squares of the points, with the change of the determinant of their covariance.
            n_points: [int] Number of points.
            ht_range: [tuple] Lowest and highest heights of separation allowed (m).

        Keyword arguments:
            **attributes: Values of every flight: prior (its weight before the fit), ht_last (m), vel_last
                (relative to the ground, m/s) and k_last (m^2/kg) at the last point of the fragment, and rms
                (scatter of the residuals of the points, m). Also the time of that point t_last (s), the
                errors of the points (point_std, shared_errors and drift_std, m, and drift_time, s) and their
                projections, and the ablation coefficient sigma (s^2/m^2).
        """

        self.ht_sep, self.k_sep, self.chi2 = ht_sep, k_sep, chi2
        self.n_points, self.ht_range = n_points, ht_range

        for name, value in attributes.items():
            setattr(self, name, value)



    def deltaChi2(self, ht):
        """ Compute how much worse the fragment fits if it separated at a height than at the best one.

        Arguments:
            ht: [float] Height above the mean sea level (m).

        Return:
            [float] Difference of the least chi-squares, NaN for a height at which it could not separate.
        """

        if not (self.ht_range[0] <= ht <= self.ht_range[1]):
            return np.nan

        # Take the best flight at every height of the grid
        heights = np.unique(self.ht_sep)
        best = np.array([np.min(self.chi2[self.ht_sep == height]) for height in heights])

        # The heights left out of the last grid fit worse than its limit
        if (ht < heights[0]) or (ht > heights[-1]):
            return np.inf

        return float(np.interp(ht, heights, best) - np.min(self.chi2))



    def summary(self, ht_min=None, ht_max=None, gamma_a=GAMMA_A, bulk_density=BULK_DENSITY):
        """ Compute the values of the fragment, for a separation at any height or in a range of heights.

        Keyword arguments:
            ht_min: [float] Lowest height of separation (m). None by default, for no limit.
            ht_max: [float] Highest height of separation (m). None by default, for no limit.
            gamma_a: [float] Product of the drag coefficient and the shape factor. GAMMA_A by default.
            bulk_density: [float] Bulk density (kg/m^3). BULK_DENSITY by default.

        Return:
            [dict] FRAGMENT_QUANTILES of ht_sep (m), k_sep and k_last (m^2/kg), mass_sep and mass_last (kg),
                vel_last (m/s) and ht_last (m), with the least chi2 in the range and rms, the scatter of the
                residuals of that flight (m). None if no flight separated in the range.
        """

        # Take the heights of the grid in the range, or the closest one to a range narrower than its step
        heights = np.unique(self.ht_sep)
        ht_min = heights[0] if (ht_min is None) else ht_min
        ht_max = heights[-1] if (ht_max is None) else ht_max
        step = np.max(np.diff(heights)) if (len(heights) > 1) else 0.0
        in_range = heights[(heights >= ht_min) & (heights <= ht_max)]
        if len(in_range) == 0:

            in_range = heights[np.argmin(np.abs(heights - (ht_min + ht_max)/2))]
            if abs(in_range - (ht_min + ht_max)/2) > step:
                return None

        sel = np.isin(self.ht_sep, in_range)
        chi2_min = np.min(self.chi2[sel])
        weights = self.prior[sel]*np.exp(-0.5*(self.chi2[sel] - chi2_min))

        values = {name: getattr(self, name)[sel] for name in ('ht_sep', 'k_sep', 'k_last', 'vel_last', \
            'ht_last')}
        values['mass_sep'] = ballisticCoeffMass(values['k_sep'], bulk_density, gamma_a)
        values['mass_last'] = ballisticCoeffMass(values['k_last'], bulk_density, gamma_a)

        result = {name: weightedQuantiles(value, weights, FRAGMENT_QUANTILES) \
            for name, value in values.items()}
        best = np.where(sel)[0][np.argmin(self.chi2[sel])]
        result.update(chi2=chi2_min, rms=self.rms[best])

        return result
