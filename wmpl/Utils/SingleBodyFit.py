""" Fit of the last part of a trajectory, along which the meteor moved as a single body.

The dynamic mass of a fireball is that of the leading body after its last fragmentation. It follows from the
ballistic coefficient K = Gamma*A/(m**(1/3)*rho_m**(2/3)) of the drag equation (see wmpl.Utils.DragFit)

    dv/dt = -K*rho*v_air**2 + g_along

if all the points used belong to that body. A fragmentation makes K jump, so a window of heights which begins
above the last one mixes two bodies, and a window which begins far below it leaves out points of the body. The
uncertainty of the slope is no guide, as it falls with the length of the window and favours those which mix
two bodies. The beginning of the window is therefore a parameter of the model and not a choice: ln K only
jumps at unknown lengths, and the single body begins at the last jump. The window ends at the last point, as
nothing below the last jump belongs to another body.

Against the mass of the air crossed, the integral of rho*v_air*dt, the drag equation without gravity is

    d(ln v_air) = -K*rho*v_air*dt

so the logarithm of the speed of a single body falls along a line with the slope -K, which its ablation bends
a little, and a fragmentation is a kink. Against the time a single body does not follow a line, as its
deceleration changes with the air density and with the speed.

Between the jumps the body loses mass gradually with the ablation coefficient sigma, so K grows as m**(-1/3):

    K = K_jump*exp(sigma*(v_jump**2 - v_air**2)/6)

The coefficient is fitted too, as K at the last point depends on it, but it is held near the given value, as a
larger one can stand for the jumps.

The model is fitted to the lengths and not to the point-to-point speeds. The noise of consecutive speeds is
anticorrelated, as they share a point, so the slope of a line through them does not become more precise with a
higher frame rate, and its formal uncertainty is not the real one.

The errors of the picks are correlated over several frames, which would otherwise be taken for jumps, so the
correlation of a part of the noise of every station decays exponentially with the time between its points. The
jumps are added one by one, and the probability of every number of jumps follows from its Bayesian information
criterion, which counts the independent points and not all of them.

Neither the length of the last jump nor the number of jumps is certain, and the mass depends on both. K at the
last point is therefore averaged over the lengths which the last jump can have and over the numbers of jumps,
weighted by their probability, and its uncertainty includes that of the window.

The picks can stop following the meteor when it fades, and a body which stops needs a jump of K as well. The
body below the last jump has therefore to shine for some time. If it does not, the points below the jump are
left out and the rest is fitted again, so the mass is that of the body above it. A real fragmentation so close
to the last point cannot be told from such picks.
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import scipy.optimize

try:
    # If Numba is available, use the jit decorator with specified options
    from numba import njit

except ImportError:
    # If Numba is not available, define a no-op decorator that just returns the function unchanged
    def njit(func, *args, **kwargs):
        return func

from wmpl.Utils.AtmosphereDensity import atmDensTable, getAtmDensity_vect
from wmpl.Utils.DragFit import G_SURFACE
from wmpl.Utils.Physics import ABLATION_COEFF_CHONDRITE, ballisticCoeffMass, groundSpeed, \
    propagateSingleBodyAblation
from wmpl.Utils.TrajConversions import cartesian2Geo, derotatedRadiantAltAz


# Number of nodes of the grid along the observed part, and of the lengths at which a jump is tried
SINGLE_BODY_GRID_POINTS = 400
SINGLE_BODY_SCAN_POINTS = 60

# Bounds of ln K (m^2/kg) and the largest growth of ln K in a jump
SINGLE_BODY_LOG_K_BOUNDS = (-14.0, 2.0)
SINGLE_BODY_MAX_GROWTH = 6.0

# Factor by which the ablation coefficient differs from the given one at 1 sigma
SINGLE_BODY_SIGMA_FACTOR = 2.0

# Bayesian information criterion above the lowest one at which a number of jumps is excluded, where it is 20
#   times less probable
SINGLE_BODY_MAX_DELTA_BIC = 6.0

# Correlated fractions of the variance of the noise and correlation times (s) which are compared
SINGLE_BODY_NOISE_FRACTIONS = (0.0, 0.25, 0.5, 0.7, 0.85, 0.95)
SINGLE_BODY_NOISE_TIMES = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)

# Speed through the air below which a meteor does not shine (m/s), half of that at which its ablation stops
SINGLE_BODY_MIN_SPEED = 1500.0

# Probability of the models without a body at the end above which the points there are left out
SINGLE_BODY_MAX_LATE_PROB = 0.25

# Points below the last jump under which its uncertainty may be too small
SINGLE_BODY_FEW_POINTS = 25

# Standard deviation of ln K above which the mass is not determined, as it is then uncertain by more than a
#   factor of 400 (1 sigma)
SINGLE_BODY_LOG_K_STD_MAX = 2.0

# Time over which the speeds are averaged for plotting (s)
SINGLE_BODY_SPEED_TIME = 0.25



@njit
def singleBodyMotion(t_first, v_first, log_k_first, growths, len_jumps, len_grid, rho_grid, g_grid, \
    v_rotation, sigma):
    """ Compute the motion of a body which ablates and fragments along a line, by the exact solution of the
        energy equation for a constant drag and gravity in every cell of the grid (see wmpl.Utils.DragFit).

    Arguments:
        t_first: [float] Time at the first node of the grid (s).
        v_first: [float] Inertial speed at the first node (m/s).
        log_k_first: [float] Logarithm of the ballistic coefficient at the first node (m^2/kg).
        growths: [ndarray] Growths of ln K in the jumps.
        len_jumps: [ndarray] Lengths of the jumps (m).
        len_grid: [ndarray] Uniform grid of lengths (m).
        rho_grid: [ndarray] Air density at the grid (kg/m^3).
        g_grid: [ndarray] Component of gravity along the line at the grid (m/s^2).
        v_rotation: [float] Speed of the air along the line (m/s).
        sigma: [float] Ablation coefficient (s^2/m^2).

    Return:
        (vel, time, log_k):
            - vel: [ndarray] Inertial speeds (m/s).
            - time: [ndarray] Times (s).
            - log_k: [ndarray] Logarithms of the ballistic coefficient.
    """

    # Keep the body moving through the air, which turns with the Earth and would push a slower body
    vel_min = max(v_rotation, 0.0) + 50.0

    n = len(len_grid)
    vel, time, log_k = np.empty(n), np.empty(n), np.empty(n)
    vel[0], time[0], log_k[0] = v_first, t_first, log_k_first
    dlen = len_grid[1] - len_grid[0]
    vel_air_first = v_first - v_rotation

    for i in range(n - 1):

        # Spread every jump over one cell, so that the model changes smoothly with the length of the jump
        log_k_jumps = log_k_first
        for j in range(len(growths)):
            log_k_jumps += growths[j]*min(max((len_grid[i] - len_jumps[j])/dlen + 1.0, 0.0), 1.0)

        # Take the drag at the speed at the beginning of the cell, and again at the mean speed of the cell
        rho = 0.5*(rho_grid[i] + rho_grid[i + 1])
        g = 0.5*(g_grid[i] + g_grid[i + 1])
        vel_mean = vel[i]
        for _ in range(2):
            vel_air = vel_mean - v_rotation
            log_k_mean = log_k_jumps + sigma*(vel_air_first**2 - vel_air**2)/6
            a = 2*np.exp(min(log_k_mean, 5.0))*rho*vel_air*abs(vel_air)/vel_mean**2
            decay = np.exp(-min(a*dlen, 500.0))
            work = g*dlen if a*dlen < 1e-9 else g*(1 - decay)/a
            vel_end = max(np.sqrt(max(vel[i]**2*decay + 2*work, 0.0)), vel_min)
            vel_mean = 0.5*(vel[i] + vel_end)

        vel[i + 1] = vel_end
        time[i + 1] = time[i] + dlen/vel_mean
        log_k[i + 1] = log_k_jumps + sigma*(vel_air_first**2 - (vel_end - v_rotation)**2)/6

    return vel, time, log_k



class SingleBodyFit(object):
    def __init__(self, drag_fit, sigma=ABLATION_COEFF_CHONDRITE, max_jumps=4, min_points=5, min_time=0.5, \
        atm_table=None):
        """ Find the last fragmentation of a meteor from its motion, and fit the ballistic coefficient of the
            single body below it.

        Arguments:
            drag_fit: [DragFit object] Drag fit of the trajectory, from which the gravity along the trajectory
                and the first estimate of the motion are taken.

        Keyword arguments:
            sigma: [float] Ablation coefficient of the body (s^2/m^2), with all the gradual loss of mass,
                known within a factor of SINGLE_BODY_SIGMA_FACTOR. That of chondrites by default, which the
                simulation of the final part in DynamicMassFit uses.
            max_jumps: [int] Largest number of jumps of the ballistic coefficient. 4 by default.
            min_points: [int] Smallest number of points above the first and below the last jump. 5 by default.
            min_time: [float] Shortest time for which the body below the last jump has to shine (s), otherwise
                the points below the jump are left out. 0.5 by default.
            atm_table: [tuple] Air density table (table_ht, table_log10_rho) of an atmosphere profile (see
                loadAtmosphereProfile()), used at the heights it covers. None by default (MSIS model).
        """

        self.drag_fit = drag_fit
        self.sigma = sigma
        self.atm_table = atm_table
        self.v_rotation = drag_fit.v_rotation
        traj = drag_fit.traj

        # Get the used points with the index of their station
        used = [(obs, np.array(obs.ignore_list) == 0) for obs in traj.observations if not obs.ignore_station]
        self.time_data = np.concatenate([np.array(obs.time_data)[mask] for obs, mask in used])
        self.len_data = np.concatenate([np.array(obs.state_vect_dist)[mask] for obs, mask in used])
        self.ht_data = np.concatenate([np.array(obs.model_ht)[mask] for obs, mask in used])
        self.stations = np.concatenate([np.full(np.count_nonzero(mask), i) \
            for i, (_, mask) in enumerate(used)])

        # Fit the points again without those at the end which are not of the body, until none is left
        self.n_left_out, self.time_left_out, self.growth_left_out = 0, 0.0, 0.0
        while True:

            self._fitJumps(max_jumps, min_points)
            late, growth = self._pointsWithoutBody(min_time)
            if not np.any(late):
                break

            self.n_left_out += np.count_nonzero(late)
            self.time_left_out += np.max(self.time_data) - np.max(self.time_data[~late])
            self.growth_left_out = max(self.growth_left_out, growth)
            self.time_data, self.len_data, self.ht_data, self.stations = [data[~late] \
                for data in (self.time_data, self.len_data, self.ht_data, self.stations)]

        self._averageOverTheModels()



    def _fitJumps(self, max_jumps, min_points):
        """ Find the jumps of the ballistic coefficient along the used points.

        Arguments:
            max_jumps: [int] Largest number of jumps.
            min_points: [int] Smallest number of points above the first and below the last jump.
        """

        traj = self.drag_fit.traj

        # Leave at least one degree of freedom to the model with the most jumps
        if len(self.len_data) < max(2*min_points, 5 + 2*max_jumps):
            raise ValueError("There are too few points to find the last fragmentation, give the heights")

        # Take the heights of the solver, as DynamicMassFit does, since the drag fit computes its own gravity
        #   drop, which differs from that of the older solutions
        len_sorted, ind = np.unique(self.len_data, return_index=True)
        self.len_grid = np.linspace(len_sorted[0], len_sorted[-1], SINGLE_BODY_GRID_POINTS)
        self.ht_grid = np.interp(self.len_grid, len_sorted, self.ht_data[ind])
        self.g_grid = np.interp(self.len_grid, self.drag_fit.len_grid, self.drag_fit.g_grid)

        self.rho_grid = getAtmDensity_vect(np.full_like(self.ht_grid, traj.rend_lat), \
            np.full_like(self.ht_grid, traj.rend_lon), self.ht_grid, traj.jdt_ref)
        if self.atm_table is not None:
            inside = (self.ht_grid >= self.atm_table[0][0]) & (self.ht_grid <= self.atm_table[0][-1])
            self.rho_grid[inside] = atmDensTable(self.ht_grid[inside], *self.atm_table)

        # Search for the jumps where there are points on both sides, at lengths as dense as the points
        len_sorted = np.sort(self.len_data)
        self.len_scan = np.interp(np.linspace(min_points, len(len_sorted) - min_points - 1, \
            SINGLE_BODY_SCAN_POINTS), np.arange(len(len_sorted)), len_sorted)

        # Find the jumps with the noise about the drag fit, and again with the noise about the model with the
        #   most jumps, as a missed jump would be taken for correlated noise
        self._setNoise(self.drag_fit.lengthAtTime(self.time_data) - self.len_data)
        self._findJumps(max_jumps)
        params_most = self.models[-1][0]
        self._setNoise(self._model(params_most)[:-1], self._derivatives(params_most)[:-1])
        self._findJumps(max_jumps)



    def _pointsWithoutBody(self, min_time):
        """ Find the points at the end where there is most likely no body which shines, as the picks stopped
            following the meteor. They are those below the last jump of the most probable model whose body
            does not shine long enough there.

        Arguments:
            min_time: [float] Shortest time for which the body below the last jump has to shine (s).

        Return:
            (late, growth):
                - late: [ndarray] Mask of the points.
                - growth: [float] Growth of ln K in the jump above them.
        """

        # The body shines from the last jump to the last point, or until it is too slow
        late_models = []
        for (params, _), prob in zip(self.models, self.probabilities):

            if len(params) == 4:
                continue

            vel, time, _ = self._solve(params)
            time_end = np.interp(-SINGLE_BODY_MIN_SPEED, self.v_rotation - vel, time)
            if time_end - np.interp(params[-1], self.len_grid, time) < min_time:
                late_models.append((prob, params))

        if sum([prob for prob, _ in late_models]) < SINGLE_BODY_MAX_LATE_PROB:
            return np.full(len(self.len_data), False), 0.0

        _, params = max(late_models, key=lambda model: model[0])

        return self.len_data > params[-1], params[3 + (len(params) - 4)//2]



    def _setNoise(self, residuals, derivatives=None):
        """ Estimate the noise of the lengths from their residuals: the robust scatter of every station, and
            the fraction of its variance which is correlated and the correlation time, which are taken to be
            the same for all stations. They have the largest restricted likelihood, as the fitted parameters
            absorb a part of the correlated noise, which would come out too small and too short.

        Arguments:
            residuals: [ndarray] Residuals of the lengths (m).

        Keyword arguments:
            derivatives: [ndarray] Derivatives of the residuals by the fitted parameters, one column for each.
                None by default, if the residuals are not those of this model.
        """

        groups = [np.where(self.stations == i)[0] for i in np.unique(self.stations)]
        std_list = np.array([1.4826*np.median(np.abs(residuals[ind] - np.median(residuals[ind]))) \
            for ind in groups])

        # Give the median scatter to the stations with too few points for one, and at least 1 m to all
        few = np.array([len(ind) < 5 for ind in groups])
        if np.any(few) and not np.all(few):
            std_list[few] = np.median(std_list[~few])
        std_list = np.maximum(std_list, 1.0)

        residuals = np.copy(residuals)
        for ind, std in zip(groups, std_list):
            residuals[ind] = np.clip(residuals[ind], -4*std, 4*std)

        # Leave out the parameters with no effect, as the length of a jump with no growth
        n_dof = len(residuals)
        if derivatives is not None:
            derivatives = derivatives[:, np.any(derivatives != 0, axis=0)]
            n_dof -= derivatives.shape[1]

        best = None
        for fraction in SINGLE_BODY_NOISE_FRACTIONS:
            for corr_time in SINGLE_BODY_NOISE_TIMES:

                log_like = 0.0
                self.whitening = []
                for ind, std in zip(groups, std_list):
                    time_diff = np.abs(self.time_data[ind][:, None] - self.time_data[ind][None, :])
                    chol = np.linalg.cholesky((1 - fraction)*np.eye(len(ind)) \
                        + fraction*np.exp(-time_diff/corr_time))
                    log_like -= np.sum(np.log(np.diag(chol)))
                    self.whitening.append((ind, np.linalg.inv(chol)/std))

                # Leave the part of the residuals which the parameters cannot absorb
                res_white = self._whiten(residuals)
                if derivatives is not None:
                    q, r = np.linalg.qr(self._whiten(derivatives))
                    res_white = res_white - q.dot(q.T.dot(res_white))
                    log_like -= np.sum(np.log(np.maximum(np.abs(np.diag(r)), 1e-300)))

                scale = np.sqrt(max(np.sum(res_white**2)/n_dof, 1e-12))
                log_like -= n_dof*np.log(scale)

                if (best is None) or (log_like > best[0]):
                    best = (log_like, fraction, corr_time, scale, self.whitening)

        _, self.noise_fraction, self.noise_time, scale, whitening = best
        self.whitening = [(ind, matrix/scale) for ind, matrix in whitening]

        # Count the independent points, which would give the means of the stations the same uncertainties
        self.n_eff = sum([np.sum(matrix.dot(np.full(len(ind), std*scale))**2) \
            for (ind, matrix), std in zip(self.whitening, std_list)])



    def _whiten(self, residuals):
        """ Make the residuals of the lengths, or every column of their derivatives, independent and of unit
            variance.
        """

        res_white = np.empty_like(residuals)
        for ind, matrix in self.whitening:
            res_white[ind] = matrix.dot(residuals[ind])

        return res_white



    def _solve(self, params):
        """ Compute the motion along the grid (see singleBodyMotion).

        Arguments:
            params: [ndarray] Time (s) and speed (m/s) at the first point, ln K there and the logarithm of the
                ablation coefficient, followed by the growths of ln K in the jumps and by the lengths of the
                jumps (m).

        Return:
            (vel, time, log_k):
                - vel: [ndarray] Inertial speeds (m/s).
                - time: [ndarray] Times (s).
                - log_k: [ndarray] Logarithms of the ballistic coefficient.
        """

        growths, len_jumps = np.split(params[4:], 2)

        return singleBodyMotion(params[0], params[1], params[2], growths, len_jumps, self.len_grid, \
            self.rho_grid, self.g_grid, self.v_rotation, np.exp(params[3]))



    def _model(self, params):
        """ Compute the residuals of the lengths (m), followed by ln K at the last point. """

        vel, time, log_k = self._solve(params)

        # Continue the model with the speeds at its ends
        len_model = np.interp(self.time_data, time, self.len_grid)
        len_model += vel[0]*np.minimum(self.time_data - time[0], 0.0)
        len_model += vel[-1]*np.maximum(self.time_data - time[-1], 0.0)

        return np.r_[len_model - self.len_data, log_k[-1]]



    def _derivatives(self, params, free=None):
        """ Compute the derivatives of _model() by finite differences, one column for every parameter.

        Arguments:
            params: [ndarray] Parameters (see _solve).

        Keyword arguments:
            free: [ndarray] Mask of the parameters whose derivatives are computed. None by default, for all.

        Return:
            [ndarray] Derivatives.
        """

        n_jumps = (len(params) - 4)//2
        steps = np.diag(np.r_[1e-3, 1.0, 1e-3, 1e-2, np.full(n_jumps, 1e-3), np.full(n_jumps, 1.0)])
        if free is not None:
            steps = steps[free]

        nominal = self._model(params)

        return np.array([(self._model(params + step) - nominal)/np.sum(step) for step in steps]).T



    def _residuals(self, params):
        """ Compute the whitened residuals of the lengths, followed by that of the ablation coefficient. """

        return np.r_[self._whiten(self._model(params)[:-1]), \
            (params[3] - np.log(self.sigma))/np.log(SINGLE_BODY_SIGMA_FACTOR)]



    def _jacobian(self, params, free):
        """ Compute the derivatives of _residuals() by the free parameters. """

        sigma_row = (np.arange(len(params)) == 3)[free]/np.log(SINGLE_BODY_SIGMA_FACTOR)

        return np.vstack([self._whiten(self._derivatives(params, free)[:-1]), sigma_row])



    def _fit(self, params, free=None, len_max=None):
        """ Fit the model.

        Arguments:
            params: [ndarray] Initial parameters (see _solve).

        Keyword arguments:
            free: [ndarray] Mask of the parameters to fit. None by default, for all.
            len_max: [float] Largest length of the jumps (m). None by default, for the last one scanned.

        Return:
            (params, cost):
                - params: [ndarray] Fitted parameters.
                - cost: [float] Twice the robust cost of the residuals, which is chi2 without outliers.
        """

        n_jumps = (len(params) - 4)//2
        if free is None:
            free = np.full(len(params), True)
        if len_max is None:
            len_max = self.len_scan[-1]

        lower = np.r_[-np.inf, 200.0, SINGLE_BODY_LOG_K_BOUNDS[0], -np.inf, np.zeros(n_jumps), \
            np.full(n_jumps, self.len_scan[0])]
        upper = np.r_[np.inf, 1e5, SINGLE_BODY_LOG_K_BOUNDS[1], np.inf, \
            np.full(n_jumps, SINGLE_BODY_MAX_GROWTH), np.full(n_jumps, len_max)]
        scale = np.r_[0.01, 100.0, 0.1, 0.5, np.full(n_jumps, 0.1), np.full(n_jumps, 500.0)]


        def allParams(params_free):
            params_all = np.copy(params)
            params_all[free] = params_free
            return params_all


        res = scipy.optimize.least_squares(lambda params_free: self._residuals(allParams(params_free)), \
            np.clip(params, lower + 1e-6, upper - 1e-6)[free], \
            jac=lambda params_free: self._jacobian(allParams(params_free), free), \
            bounds=(lower[free], upper[free]), x_scale=scale[free], loss='soft_l1', f_scale=2.0, \
            ftol=1e-6, xtol=1e-6, max_nfev=60)

        return allParams(res.x), 2*res.cost



    def _findJumps(self, max_jumps):
        """ Add jumps one by one until their number is excluded by the Bayesian information criterion, and
            compute the probability of every number of jumps.

        Arguments:
            max_jumps: [int] Largest number of jumps.
        """

        # Start from the drag fit, with a constant K
        len_first = self.len_grid[0]
        time_first = self.drag_fit.timeAtLength(len_first)[0]
        vel_first = self.drag_fit.velocityAtLength(len_first)[0]
        self.models = [min([self._fit(np.array([time_first, vel_first, log_k, np.log(self.sigma)])) \
            for log_k in (-9.0, -7.0, -5.0)], key=lambda fit: fit[1])]
        self.chi2_red = self.models[0][1]/(len(self.len_data) - len(self.models[0][0]))
        delta_bic = np.zeros(1)

        # Penalize the growth and the length of every jump, and scale the costs by the scatter about the model
        #   with the most jumps
        for _ in range(max_jumps):

            self.models.append(self._addJump(self.models[-1][0]))
            costs = np.array([cost for _, cost in self.models])
            self.chi2_red = costs[-1]/(len(self.len_data) - len(self.models[-1][0]))
            bic = costs/self.chi2_red + 2*np.arange(len(costs))*np.log(max(self.n_eff, 2.0))
            delta_bic = bic - np.min(bic)

            if delta_bic[-1] > SINGLE_BODY_MAX_DELTA_BIC:
                break

        self.probabilities = np.exp(-0.5*delta_bic)/np.sum(np.exp(-0.5*delta_bic))
        self.params, self.cost = self.models[int(np.argmin(delta_bic))]



    def _addJump(self, params):
        """ Add a jump to the model where it lowers the cost the most.

        Arguments:
            params: [ndarray] Parameters of the model (see _solve).

        Return:
            (params, cost): Model with the new jump, with the jumps sorted by their length.
        """

        # Scan the lengths of the new jump, with the others at their place
        n_jumps = (len(params) - 4)//2 + 1
        params_new = np.insert(np.r_[params, 0.0], 3 + n_jumps, 0.3)
        free = np.arange(len(params_new)) < 4 + n_jumps
        scan = []
        for len_jump in self.len_scan:

            # Start from the fit at the previous length, with a jump which can grow again
            params_new = np.r_[params_new[:-1], len_jump]
            params_new[3 + n_jumps] = max(params_new[3 + n_jumps], 0.1)
            params_new, cost = self._fit(params_new, free=free)
            scan.append((params_new, cost))

        # Free the lengths of all jumps from the lowest local minima of the scan, as the older jumps were
        #   placed without the new one
        costs = np.array([cost for _, cost in scan])
        minima = np.where((costs <= np.r_[np.inf, costs[:-1]]) & (costs <= np.r_[costs[1:], np.inf]))[0]
        minima = minima[np.argsort(costs[minima])][:3]
        params_new, cost = min([self._fit(scan[i][0]) for i in minima], key=lambda fit: fit[1])

        growths, len_jumps = np.split(params_new[4:], 2)
        order = np.argsort(len_jumps)

        return np.r_[params_new[:4], growths[order], len_jumps[order]], cost



    def _covariance(self, params, free):
        """ Compute the covariance of the fitted parameters.

        Arguments:
            params: [ndarray] Fitted parameters (see _solve).
            free: [ndarray] Mask of the parameters which were fitted.

        Return:
            (cov, log_k_std):
                - cov: [ndarray] Covariance matrix of the free parameters.
                - log_k_std: [float] Standard deviation of ln K at the last point.
        """

        # Weight the points as the robust loss does
        jac = (1 + (self._residuals(params)[:, None]/2.0)**2)**(-0.25)*self._jacobian(params, free)

        # Normalize the columns, as the parameters have different units
        col_norm = np.maximum(np.linalg.norm(jac, axis=0), 1e-30)
        cov = np.linalg.pinv((jac/col_norm).T.dot(jac/col_norm))*self.chi2_red/np.outer(col_norm, col_norm)
        grad = self._derivatives(params, free)[-1]

        return cov, np.sqrt(max(grad.dot(cov).dot(grad), 0.0))



    def _averageOverTheLastJump(self, params, cost):
        """ Average ln K at the last point over the lengths of the last jump of a model, weighted by their
            likelihood.

        Arguments:
            params: [ndarray] Parameters of the model (see _solve).
            cost: [float] Cost of the model.

        Return:
            (log_k, log_k_std, log_k_std_fit, len_lim):
                - log_k: [float] Average ln K at the last point.
                - log_k_std: [float] Its standard deviation, with the scatter among the lengths.
                - log_k_std_fit: [float] Its standard deviation from the fits with the length fixed.
                - len_lim: [tuple] Lengths of the last jump within 1 sigma (m), the first one without jumps.
        """

        free = np.full(len(params), True)
        cov, log_k_std = self._covariance(params, free)
        log_k = self._model(params)[-1]

        # Without a jump the whole observed part is a single body
        if len(params) == 4:
            return log_k, log_k_std, log_k_std, (self.len_grid[0], self.len_grid[0])


        # Move the last jump away from its best length in both directions, until it is excluded at 4 sigma, in
        #   steps of a quarter of the uncertainty of its length
        free[-1] = False
        step = np.clip(0.25*np.sqrt(cov[-1, -1]), *(np.ptp(self.len_scan)*np.array([5e-4, 1e-2])))
        profile = [(params[-1], 0.0, log_k, self._covariance(params, free)[1])]
        for direction in (-1, 1):

            params_new, delta_chi2 = np.r_[params[:-1], params[-1] + direction*step], 0.0
            while (delta_chi2 < 16) and (self.len_scan[0] + step < params_new[-1] < self.len_scan[-1]):

                params_new, cost_new = self._fit(params_new, free=free, len_max=params_new[-1])
                delta_chi2 = max(cost_new - cost, 0.0)/self.chi2_red
                profile.append((params_new[-1], delta_chi2, self._model(params_new)[-1], \
                    self._covariance(params_new, free)[1]))
                params_new = np.r_[params_new[:-1], params_new[-1] + direction*step]

        len_arr, delta_chi2, log_k_arr, log_k_std_arr = np.array(sorted(profile)).T
        weights = np.exp(-0.5*delta_chi2)
        weights /= np.sum(weights)

        # Add the scatter of ln K among the lengths of the last jump to its uncertainty from the fits
        log_k = np.sum(weights*log_k_arr)
        log_k_var_fit = np.sum(weights*log_k_std_arr**2)
        log_k_std = np.sqrt(log_k_var_fit + np.sum(weights*(log_k_arr - log_k)**2))

        # Take the limits where chi2 grows by 1, between the steps, which are coarse against the window, and
        #   interpolate the root of its growth, which is a line for a parabola
        root = np.sqrt(delta_chi2)
        inside = np.where(root <= 1)[0]
        lo, hi = [max(inside[0] - 1, 0), inside[0]], [inside[-1], min(inside[-1] + 1, len(root) - 1)]
        len_lim = np.interp(-1, -root[lo], len_arr[lo]), np.interp(1, root[hi], len_arr[hi])

        return log_k, log_k_std, np.sqrt(log_k_var_fit), len_lim



    def _averageOverTheModels(self):
        """ Average ln K at the last point over the numbers of jumps, weighted by their probability. The
            window is that of the most probable number.
        """

        averages = [self._averageOverTheLastJump(*model) for model in self.models]
        best = int(np.argmax(self.probabilities))
        _, _, self.log_k_std_fit, (self.len_window_lo, self.len_window_hi) = averages[best]

        log_k_arr, log_k_std_arr = np.array([average[:2] for average in averages]).T
        self.log_k_end = np.sum(self.probabilities*log_k_arr)
        self.log_k_std = np.sqrt(np.sum(self.probabilities*(log_k_std_arr**2 \
            + (log_k_arr - self.log_k_end)**2)))

        self.len_jumps = self.params[4 + (len(self.params) - 4)//2:]
        self.len_window = self.params[-1] if len(self.len_jumps) else self.len_grid[0]



    def windowHeight(self):
        """ Height of the beginning of the single body (m), which is the first point if no jump was found. """

        return np.interp(self.len_window, self.len_grid, self.ht_grid)



    def windowMotion(self):
        """ Compute the motion of the single body, from the last jump to the last point.

        Return:
            (time, ht, vel_ground, decel):
                - time: [ndarray] Times relative to the reference Julian date (s).
                - ht: [ndarray] Heights (m).
                - vel_ground: [ndarray] Speeds relative to the ground (m/s).
                - decel: [ndarray] Decelerations by the drag (m/s^2).
        """

        vel, time, log_k = self._solve(self.params)
        window = self.len_grid >= self.len_window
        vel_ground = groundSpeed(self.drag_fit.traj, self.drag_fit.eciAtLength(self.len_grid[window]), \
            vel[window])

        # Scale K to the average over the lengths of the last jump, from which the mass is computed
        k = np.exp(log_k[window] - log_k[-1] + self.log_k_end)

        return time[window], self.ht_grid[window], vel_ground, k*self.rho_grid[window]*vel_ground**2



    def airColumnMotion(self):
        """ Compute the most probable motion from the first to the last point against the mass of the air
            crossed, along which the logarithm of the speed of a single body falls with the slope -K.

        Return:
            (time, vel_ground, air_column):
                - time: [ndarray] Times along the grid of lengths, relative to the reference Julian date (s).
                - vel_ground: [ndarray] Speeds relative to the ground (m/s).
                - air_column: [ndarray] Masses of the air crossed per unit of cross-section (kg/m^2).
        """

        vel, time, _ = self._solve(self.params)
        vel_ground = groundSpeed(self.drag_fit.traj, self.drag_fit.eciAtLength(self.len_grid), vel)

        mass_flux = self.rho_grid*vel_ground
        air_column = np.r_[0.0, np.cumsum(0.5*(mass_flux[1:] + mass_flux[:-1])*np.diff(time))]

        return time, vel_ground, air_column



    def speedInliers(self, time_data, vel_ground, n_sigma):
        """ Find the point-to-point speeds of a station which are not outliers from the most probable motion,
            nor after the last point of the body.

        Arguments:
            time_data: [ndarray] Times of the speeds (s).
            vel_ground: [ndarray] Speeds relative to the ground (m/s).
            n_sigma: [float] Largest residual, in units of the robust standard deviation of all residuals.

        Return:
            [ndarray] Mask of the speeds which are not outliers.
        """

        time, vel_model, _ = self.airColumnMotion()
        residuals = np.abs(vel_ground - np.interp(time_data, time, vel_model))

        return (time_data <= np.max(self.time_data)) \
            & (residuals <= n_sigma*1.4826*np.median(residuals if len(residuals) else [0.0]))



    def meanSpeeds(self, time_data, vel_ground):
        """ Average the point-to-point speeds of a station over SINGLE_BODY_SPEED_TIME, as their noise hides
            the kinks.

        Arguments:
            time_data: [ndarray] Times of the second points of the speeds (s).
            vel_ground: [ndarray] Speeds relative to the ground (m/s).

        Return:
            (vel_mean, air_column):
                - vel_mean: [ndarray] Mean speeds relative to the ground (m/s).
                - air_column: [ndarray] Masses of the air crossed per unit of cross-section (kg/m^2).
        """

        if len(time_data) < 2:
            return np.empty(0), np.empty(0)

        # Take the intervals of which the speeds cover at least a half
        time_step = np.median(np.diff(np.sort(time_data)))
        _, ind = np.unique(np.floor(time_data/SINGLE_BODY_SPEED_TIME), return_inverse=True)
        n_speeds = np.bincount(ind)
        covered = n_speeds*time_step >= 0.5*SINGLE_BODY_SPEED_TIME

        vel_mean = np.bincount(ind, weights=vel_ground)/n_speeds
        time_mean = np.bincount(ind, weights=time_data)/n_speeds - 0.5*time_step
        time, _, air_column = self.airColumnMotion()

        return vel_mean[covered], np.interp(time_mean[covered], time, air_column)



    def massIsDetermined(self):
        """ Check if the deceleration was measured well enough to know the mass.

        Return:
            [bool] False if the meteor did not decelerate measurably.
        """

        return self.log_k_std < SINGLE_BODY_LOG_K_STD_MAX



    def dynamicMass(self, bulk_density, gamma_a, n_sigma=1.0):
        """ Compute the dynamic mass of the single body at the last point, and its limits.

        Arguments:
            bulk_density: [float] Bulk density (kg/m^3).
            gamma_a: [float] Product of the drag coefficient Gamma and the shape factor A.

        Keyword arguments:
            n_sigma: [float] Number of standard deviations of the limits. 1 by default.

        Return:
            (mass, mass_lo, mass_hi): [tuple of floats] Mass and its limits (kg).
        """

        return tuple(ballisticCoeffMass(np.exp(self.log_k_end + n*self.log_k_std), bulk_density, gamma_a) \
            for n in (0.0, n_sigma, -n_sigma))



    def darkFlightState(self, n_sigma=0.0, vel_end=3000.0):
        """ Compute the state at which the dark flight begins, where the body has slowed down to the speed at
            which its ablation stops, or that of the last point if it is slower there. The body is propagated
            with its ballistic coefficient, so the state does not depend on Gamma*A nor on the density.

        Keyword arguments:
            n_sigma: [float] Number of standard deviations added to ln K. 0 by default.
            vel_end: [float] Speed relative to the ground at which the ablation stops (m/s). 3000 by default.

        Return:
            [dict] State and ballistic coefficient there, with the ratio of the mass to that at the last
                point, see wmpl.Utils.Physics.propagateSingleBodyAblation.
        """

        # Take the position and the speed of the last point
        traj = self.drag_fit.traj
        vel, time, _ = self._solve(self.params)
        eci = self.drag_fit.eciAtLength(self.len_grid)
        vel_ground = groundSpeed(traj, eci, vel)
        jd = traj.jdt_ref + time[-1]/86400
        lat, lon, _ = cartesian2Geo(jd, *eci[-1])

        # Derotate the radiant with the initial speed, as the drag does not turn the motion through the air
        azim, elev, _ = derotatedRadiantAltAz(traj.v_init*traj.radiant_eci_mini, eci[-1], jd, lat, lon)

        # Steepen it by the turn by gravity since the fitted line was tangent to the path, at the first point
        #   or about the middle if the solver did not model the gravity drop
        t_turn = time[0] if getattr(traj, 'gravity_correction', True) else (time[0] + time[-1])/2
        elev += G_SURFACE*np.cos(elev)*np.sum((np.diff(time)/vel_ground[1:])[time[1:] > t_turn])

        return propagateSingleBodyAblation(lat, lon, self.ht_grid[-1], jd, azim, elev, vel_ground[-1], \
            np.exp(self.log_k_end + n_sigma*self.log_k_std), v_end=vel_end, sigma=np.exp(self.params[3]), \
            atm_table=self.atm_table)



    def summary(self):
        """ Make a summary of the window and the ballistic coefficient.

        Return:
            [str] Summary, ready for printing.
        """

        ht_jumps = np.interp(self.len_jumps, self.len_grid, self.ht_grid)/1000
        ht_window, ht_lo, ht_hi = np.interp([self.len_window, self.len_window_hi, self.len_window_lo], \
            self.len_grid, self.ht_grid)/1000
        n_points = np.count_nonzero(self.len_data > self.len_window)

        out = []
        if len(ht_jumps):
            out.append("Jumps of the ballistic coefficient at {:s} km".format( \
                ", ".join(["{:.2f}".format(ht) for ht in ht_jumps])))
            out.append("Last fragmentation at {:.2f} km (1 sigma {:.2f} - {:.2f} km)".format( \
                ht_window, ht_lo, ht_hi))
        else:
            out.append("Most probably no fragmentation, the whole observed part is a single body")

        out.append("Single body from {:.2f} km to the last point at {:.2f} km, {:d} points".format( \
            ht_window, self.ht_grid[-1]/1000, n_points))

        window_std = np.sqrt(max(self.log_k_std**2 - self.log_k_std_fit**2, 0.0))
        out.append(("K at the last point = {:.3e} m^2/kg +/- {:.1f}% ({:.1f}% from the fit and {:.1f}% " \
            + "from the window)").format(np.exp(self.log_k_end), 100*self.log_k_std, \
            100*self.log_k_std_fit, 100*window_std))
        out.append("Probabilities of the numbers of jumps: {:s}".format( \
            ", ".join(["{:d} ({:.0f}%)".format(i, 100*prob) for i, prob in enumerate(self.probabilities)])))
        out.append(("Ablation coefficient = {:.4f} s^2/km^2, noise correlated over {:.2f} s in {:.0f}% of " \
            + "its variance").format(1e6*np.exp(self.params[3]), self.noise_time, 100*self.noise_fraction))

        if self.n_left_out:
            out.append(("WARNING: The last {:d} points ({:.2f} s) were left out, as K would have to grow " \
                + "by a factor of {:.0f} there. Either the picks stopped following the meteor, or it " \
                + "fragmented again and the mass is that before.").format(self.n_left_out, \
                self.time_left_out, np.exp(self.growth_left_out)))

        if len(ht_jumps) and (n_points < SINGLE_BODY_FEW_POINTS):
            out.append(("WARNING: There are only {:d} points below the last fragmentation, so the " \
                + "uncertainty may be too small.").format(n_points))

        if not self.massIsDetermined():
            out.append("WARNING: The deceleration is too small to be measured, so the mass is not known.")

        return "\n".join(out)
