import os
import sys

import numpy as np
import scipy.optimize
import matplotlib.pyplot as plt
from matplotlib.pyplot import cm
from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter

from wmpl.Utils.AtmosphereDensity import fitAtmPoly, addAtmosphereArguments, setAtmosphere
from wmpl.Utils.AtmosphereDensity import loadAtmosphereProfile, atmDensTable, msisModelName
from wmpl.Utils.DragFit import DragFit
from wmpl.Utils.Math import lineFunc, vectMag, rotateVector
from wmpl.Utils.TrajConversions import cartesian2Geo, derotatedRadiantAltAz
from wmpl.Utils.Physics import ABLATION_COEFF_CHONDRITE, GAMMA_A, dynamicMass, groundSpeed, \
    earthRotationVelocity, EARTH_ROTATION_RATE
from wmpl.Utils.Pickling import loadPickle
from wmpl.Utils.SingleBodyFit import SINGLE_BODY_SPEED_TIME, SingleBodyFit
from wmpl.MetSim.MetSimErosion import Constants, runSimulation, G0
from wmpl.MetSim.GUI import SimulationResults
from wmpl.Trajectory.Trajectory import applyGravityDrop, gravityDropOrigin, gravityDropVectors, \
    solutionDropTimeOrigin


def runFragSim(mass, density, lat, lon, jd, ht_beg, v_init, entry_angle, gamma_a, atm_table=None):
    """ Simulate a single-body fragment from the given point until it slows to 3 km/s or reaches 15 km.

    Arguments:
        mass: [float] Initial mass (kg).
        density: [float] Bulk density of the meteoroid (kg/m^3).
        lat: [float] Latitude of the starting point (deg).
        lon: [float] Longitude of the starting point (deg).
        jd: [float] Julian date of the starting point.
        ht_beg: [float] Starting height (m).
        v_init: [float] Starting speed (m/s).
        entry_angle: [float] Entry angle above the horizon (deg).
        gamma_a: [float] Product of the drag coefficient and the shape factor of the dynamic mass. Not used
            by the simulation, which keeps its own.

    Keyword arguments:
        atm_table: [tuple] Air density table (table_ht, table_log10_rho) of an atmosphere profile (see
            loadAtmosphereProfile()). None by default (MSIS model).

    Return:
        sr: [SimulationResults] Results of the simulation.
    """

    # Init simulation constants
    const = Constants()


    # Set minimum simulation height
    const.h_kill = 15000 # m 

    # Set minimum simulation speed
    const.v_kill = 3000 # m/s


    # Set meteoroid parameters
    const.m_init = mass
    const.v_init = v_init
    const.h_init = ht_beg
    const.rho = density
    #const.gamma = 1.0
    #const.shape_factor = 1.21

    # Gamma*A is fixed on purpose, not taken from gamma_a: with the same Gamma*A as the dynamic mass, the
    #   simulated velocity and path would not depend on gamma_a at all (only the mass scales as Gamma*A^3)
    const.shape_factor = 1.21
    const.gamma = 0.7
    

    # Ablation coeff of chondritic material
    const.sigma = 0.005/1e6

    # Zenith angle
    const.zenith_angle = np.radians(90 - entry_angle)

    # Use Borovicka 2020 luminous efficiency (not really used here)
    const.lum_eff_type = 7
    const.P_0m = 1210

    # Disable erosion and disruption (single-body only)
    const.erosion_on = False
    const.erosion_coeff = 0
    const.disruption_on = False
    const.fragmentation_on = False
    


    # Take the air density from the atmosphere profile if one is given
    if atm_table is not None:

        # Check that the profile covers the simulated heights, so the table is not extrapolated
        if (ht_beg > atm_table[0][-1]) or (const.h_kill < atm_table[0][0]):
            raise ValueError("The atmosphere profile ({:.1f} to {:.1f} km) does not cover the simulated " \
                "heights ({:.1f} to {:.1f} km)".format(atm_table[0][0]/1000, atm_table[0][-1]/1000, \
                const.h_kill/1000, ht_beg/1000))

        const.atm_table_ht, const.atm_table_log10_rho = atm_table

    else:

        # Fit the atmosphere density polynomial using the MSIS model. The location is given in degrees,
        #   while fitAtmPoly() takes it in radians. The simulation only descends from its starting height, and
        #   a 7th order polynomial fitted up to 180 km misses the stratosphere by 10-30%, so it is fitted
        #   below the starting height only
        const.dens_co = fitAtmPoly(np.radians(lat), np.radians(lon), const.h_kill, ht_beg, jd)

    # Run the simulation
    frag_main, results_list, wake_results = runSimulation(const)

    sr = SimulationResults(const, frag_main, results_list, wake_results)

    return sr




def interpolateHtVsTimeLen(traj, sample_step=0.1, show_plots=False):


    # Set begin and end heights    
    beg_ht = traj.rbeg_ele/1000
    end_ht = traj.rend_ele/1000


    if show_plots:
        fig, (ax_ht, ax_len) = plt.subplots(ncols=2, sharey=True)


    # Convert heights to meters
    beg_ht *= 1000
    end_ht *= 1000
    sample_step *= 1000

    ### Fit time vs. height

    time_data = []
    height_data = []
    len_data = []

    for obs in traj.observations:

        time_data += obs.time_data.tolist()
        height_data += obs.model_ht.tolist()
        len_data += obs.state_vect_dist.tolist()

        if show_plots:
            
            # Plot the station data
            ax_ht.scatter(obs.time_data, obs.model_ht/1000, label=obs.station_id, marker='x', zorder=3)
            ax_len.scatter(obs.state_vect_dist/1000, obs.model_ht/1000, label=obs.station_id, marker='x', zorder=3)


    height_data = np.array(height_data)
    time_data = np.array(time_data)
    len_data = np.array(len_data)

    # Sort the arrays by decreasing time
    arr_sort_indices = np.argsort(time_data)[::-1]
    height_data = height_data[arr_sort_indices]
    len_data = len_data[arr_sort_indices]
    time_data = time_data[arr_sort_indices]


    # Plot the non-smoothed time vs. height
    # if show_plots:
    #   plt.scatter(time_data, height_data/1000, label='Data')


    # Apply Savitzky-Golay to smooth out the height change
    height_data = scipy.signal.savgol_filter(height_data, 21, 5)

    if show_plots:

        ax_ht.scatter(time_data, height_data/1000, label='Savitzky-Golay filtered', marker='+', zorder=3)
        ax_len.scatter(len_data/1000, height_data/1000, label='Savitzky-Golay filtered', marker='+', zorder=3)


    # Sort the arrays by increasing heights (needed for interpolation)
    arr_sort_indices = np.argsort(height_data)
    height_data = height_data[arr_sort_indices]
    len_data = len_data[arr_sort_indices]
    time_data = time_data[arr_sort_indices]


    # Interpolate height vs. time
    ht_vs_time_interp = scipy.interpolate.PchipInterpolator(height_data, time_data)

    # Interpolate height vs. length
    ht_vs_len_interp = scipy.interpolate.PchipInterpolator(height_data, len_data)


    # Plot the interpolation
    if show_plots:

        ht_arr = np.linspace(np.min(height_data), np.max(height_data), 1000)
        time_arr = ht_vs_time_interp(ht_arr)
        len_arr = ht_vs_len_interp(ht_arr)


        ax_ht.plot(time_arr, ht_arr/1000, label='Interpolation', zorder=3)
        ax_len.plot(len_arr/1000, ht_arr/1000, label='Interpolation', zorder=3)


        ax_ht.legend()


        ax_ht.set_xlabel('Time (s)')
        ax_ht.set_ylabel('Height (km)')
        ax_len.set_xlabel('Length (km)')

        ax_ht.grid()
        ax_len.grid()

        plt.show()

    ###

    return ht_vs_time_interp, ht_vs_len_interp



def pointOnTrajectory(traj, length, t, air_rotation=None):
    """ Compute the ECI coordinates of a point on the fitted trajectory, including the gravity drop.

        The point lies at the given length from the state vector along the radiant, displaced by the gravity
        drop the solver models from the fitted line, across the path (see Trajectory.gravityDropTable).
        Solutions without the speeds for it were dropped vertically (see Trajectory.applyGravityDrop), of
        which only the component perpendicular to the line is applied, as the length absorbed the rest.

    Arguments:
        traj: [Trajectory] Solved trajectory.
        length: [float] Length from the state vector along the trajectory (m), positive towards the end.
        t: [float] Time of the point relative to the trajectory reference time (s).

    Keyword arguments:
        air_rotation: [bool] Take the drag against the rotating air into account in the drop. None by default,
            in which case the setting of the solution is used.

    Return:
        [ndarray] ECI coordinates of the point (m).
    """

    if air_rotation is None:
        air_rotation = getattr(traj, 'air_rotation', False)

    P = traj.state_vect_mini - length*traj.radiant_eci_mini

    # Solutions without the gravity correction have a straight fitted line and nothing to add
    if getattr(traj, 'gravity_correction', True):

        # Take the time from which the solver computed the drop
        t0 = solutionDropTimeOrigin(traj)

        # Drop the point across the path with the speeds of the solution
        if getattr(traj, 'gravity_vel', None) is not None:
            eci0 = gravityDropOrigin(traj.observations, traj.state_vect_mini, traj.radiant_eci_mini, \
                traj.gravity_vel, t0)
            P = P + gravityDropVectors(eci0, traj.radiant_eci_mini, [t - t0], traj.gravity_vel, t0, \
                getattr(traj, 'gravity_factor', 1.0), air_rotation=air_rotation)[0]

        else:

            drop = applyGravityDrop(P, t - t0, vectMag(traj.state_vect_mini), \
                getattr(traj, 'gravity_factor', 1.0), getattr(traj, 'v0z', None) or 0.0) - P

            # Keep only the component perpendicular to the fitted line
            P = P + drop - np.dot(drop, traj.radiant_eci_mini)*traj.radiant_eci_mini

    return P


def computeFragEndParams(traj, dyn_mass, density, hend, vend, gamma_a, atm_table=None):
    """ Propagate a fragment of the given dynamic mass from the evaluation point down to 3 km/s with the
        single-body ablation model, and compute where and in which direction it ends.

        The returned final azimuth and elevation are those of the apparent ground-fixed radiant (epoch of
        date), as traj.orbit.azimuth_apparent_norot and elevation_apparent_norot, evaluated at the final point
        and with the elevation steepened by the gravity turn along the path. They are the inputs a dark
        flight computation needs.

        The simulation works relative to the ground, so the body moves by the simulated length along the
        ground-fixed direction of motion, and with the ground under it in the ECI frame.

    Arguments:
        traj: [Trajectory] Solved trajectory.
        dyn_mass: [float] Dynamic mass at the evaluation point (kg).
        density: [float] Bulk density of the meteoroid (kg/m^3).
        hend: [float] Height of the evaluation point (m).
        vend: [float] Speed relative to the ground at the evaluation point (m/s), see groundSpeed().
        gamma_a: [float] Product of the drag coefficient and the shape factor used for the dynamic mass. Not
            used by the simulation itself, see runFragSim().

    Keyword arguments:
        atm_table: [tuple] Air density table (table_ht, table_log10_rho) of an atmosphere profile (see
            loadAtmosphereProfile()). None by default (MSIS model).

    Return:
        (sr, final_mass, final_lat, final_lon, final_ele, final_azim, final_elev): [tuple]
            sr: [SimulationResults] Results of the fragment simulation.
            final_mass: [float] Mass at the final point (kg).
            final_lat: [float] Latitude of the final point (deg, +N).
            final_lon: [float] Longitude of the final point (deg, +E).
            final_ele: [float] Height of the final point (km).
            final_azim: [float] Azimuth of the ground-fixed radiant at the final point (deg, +E of due N).
            final_elev: [float] Elevation of the ground-fixed radiant at the final point (deg).
    """

    jd = traj.jdt_ref
    lat = np.degrees(traj.rend_lat)
    lon = np.degrees(traj.rend_lon)

    entry_angle = np.degrees(traj.orbit.elevation_apparent_norot)

    # Fit an interpolation function from time to height
    ht_vs_time_interp, _ = interpolateHtVsTimeLen(traj, sample_step=0.1, show_plots=False)

    # # Compute the dynamic mass (upper range)
    # dyn_mass = dynamicMass(density, np.radians(lat), np.radians(lon), hend, jd, vend, decel, \
    #     gamma=1.0, shape_factor=gamma_a)

    # print("  vel        = {:.2f} km/s".format(vend/1000))
    # print("  decel      = {:.2f} km/s^2".format(decel/1000))
    # print("  dyn mass   = {:.3f} kg".format(dyn_mass))


    # Get the time at the observed point, and its length from the trajectory geometry. Interpolating the
    #   length instead mixes the smoothed heights with the raw lengths, which at shallow entry angles turns
    #   a small height difference into a large length difference
    meas_time = ht_vs_time_interp(hend)

    # The height along the line falls from the state vector until the point nearest the Earth's centre, at
    #   a length of state_vect.radiant, which brackets the root
    meas_len = scipy.optimize.brentq(lambda l: cartesian2Geo(traj.jdt_ref + meas_time/86400, \
        *pointOnTrajectory(traj, l, meas_time))[2] - hend, 0, \
        np.dot(traj.state_vect_mini, traj.radiant_eci_mini))
    

    # Run the simulation until ablation stops
    sr = runFragSim(dyn_mass, density, lat, lon, jd, hend, vend, entry_angle, gamma_a, atm_table=atm_table)

    # Extract the final height
    final_ht = 0
    if len(sr.brightest_height_arr) > 2:
        final_ht = sr.brightest_height_arr[-2]

    # Extract the total simulation time
    final_time = np.max(sr.time_arr)

    # Compute the total length and time since the first observed point on the trajectory
    total_len = meas_len + sr.frag_main.length
    total_time = meas_time + final_time


    ### Compute the final lat/lon ###

    # Take the ground-fixed direction of motion at the evaluation point
    direction_ground = -traj.v_init*traj.radiant_eci_mini \
        - earthRotationVelocity(pointOnTrajectory(traj, meas_len, meas_time))
    direction_ground /= vectMag(direction_ground)

    # Add the gravity drop from the evaluation time to the final time without the rotating air, as the
    #   rotation of the ground below already carries the point with the air
    drop_eci = pointOnTrajectory(traj, meas_len, meas_time) \
        + pointOnTrajectory(traj, meas_len, total_time, air_rotation=False) \
        - pointOnTrajectory(traj, meas_len, meas_time, air_rotation=False)

    # Move the simulated length along it with the gravity drop at the final time, and rotate the point with
    #   the ground to the final time
    final_eci = rotateVector(drop_eci + sr.frag_main.length*direction_ground, np.array([0.0, 0.0, 1.0]), \
        EARTH_ROTATION_RATE*final_time)

    t_obs = np.concatenate([obs.time_data for obs in traj.observations])

    # Compute exact time of the end
    final_jd = jd + total_time/86400

    # Compute the geo coordinates
    final_lat, final_lon, final_ele = cartesian2Geo(final_jd, *final_eci)

    ###


    ### Compute the final ground-fixed azimuth and elevation (as in Orbit.calcOrbit) ###

    # Derotate the fitted radiant at the final point. The radiant is the tangent of the path at its beginning
    #   (the solver models gravity as a drop from that line), so it is derotated with the initial velocity, as
    #   Orbit.calcOrbit does. Drag does not rotate the direction of motion relative to the air, so this
    #   ground-fixed direction holds along the path up to the gravity turn added below.
    final_azim, final_elev, _ = derotatedRadiantAltAz(traj.v_init*traj.radiant_eci_mini, final_eci, \
        final_jd, final_lat, final_lon)

    # Steepen the elevation by the gravity turn along the path, d(elev)/dt = g*cos(elev)/v, using the average
    #   speed over the observed part and the simulated speeds after it. The turn starts where the fitted radiant
    #   is tangent to the path: its beginning if the solver modelled the gravity drop, otherwise about its middle
    t_turn = 0.0 if getattr(traj, 'gravity_correction', True) else (np.min(t_obs) + np.max(t_obs))/2
    v_sim = sr.main_vel_arr[1:]
    g_final = G0/(1 + final_ele/sr.const.r_earth)**2
    final_elev += g_final*np.cos(final_elev)*((meas_time - t_turn)/traj.orbit.v_avg_norot \
        + np.sum(np.diff(sr.time_arr)[v_sim > 0]/v_sim[v_sim > 0]))

    ###



    print("  final mass     = {:.3f} kg".format(sr.frag_main.m))
    print("  final vel      = {:.3f} km/s".format(sr.frag_main.v/1000))
    print("  final ht (sim) = {:.3f} km".format(final_ht/1000))
    print("  total len      = {:.3f} km".format(total_len/1000))
    print("  total time     = {:.3f} s".format(total_time))
    print("  final lat      = {:.5f} deg".format(np.degrees(final_lat)))
    print("  final lon      = {:.5f} deg".format(np.degrees(final_lon)))
    print("  final ht       = {:.3f} km".format(final_ele/1000))
    print("  final azim     = {:.5f} deg".format(np.degrees(final_azim)))
    print("  final elev     = {:.5f} deg".format(np.degrees(final_elev)))


    return sr, sr.frag_main.m, np.degrees(final_lat), np.degrees(final_lon), final_ele/1000, \
        np.degrees(final_azim), np.degrees(final_elev)



def _robust_linear_fit(x, y, p0=(1.0, 1.0), loss='soft_l1', **kwargs):
    """ Fit a linear model y = m*x + c using robust least-squares optimization.
        Covariance is estimated from the linear model Jacobian and the robust (MAD) residual variance.

    Arguments:
        x: [ndarray] Independent variable.
        y: [ndarray] Dependent variable.
        p0: [tuple(float, float)] Initial guess for slope and intercept.
        loss: [str] Loss function for robust fitting (passed to least_squares).
        **kwargs: Additional arguments passed to least_squares (e.g. f_scale).

    Return:
        popt: [ndarray] Optimal parameters [m, c].
        pcov: [ndarray] 2x2 covariance matrix of the fit.
        perr: [ndarray] Standard deviations of parameters [sigma_m, sigma_c].
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    def residualFunc(params, xx, yy):
        m, c = params
        return yy - lineFunc(xx, m, c)

    res = scipy.optimize.least_squares(
        residualFunc, p0, args=(x, y), loss=loss, jac='2-point', **kwargs
    )
    if not res.success:
        raise RuntimeError("least_squares did not find a solution: " + res.message)

    popt = res.x

    # Use the Jacobian of the linear model, not res.jac, which is reweighted by the robust loss
    J = np.column_stack((x, np.ones_like(x)))

    # The normal matrix is singular when all points share the same time, in which case no slope is defined
    if np.ptp(x) == 0:
        raise RuntimeError("All points have the same time; the velocity slope and its covariance are "
            "undefined.")

    pcov = np.linalg.inv(J.T @ J)

    r_raw = y - lineFunc(x, *popt)

    # Use robust variance estimation (MAD), or the standard deviation if MAD is zero
    mad = np.median(np.abs(r_raw - np.median(r_raw)))
    resid_std = 1.4826*mad if mad > 0 else np.std(r_raw, ddof=1)

    s_sq = resid_std**2
    pcov = pcov*s_sq

    perr = np.sqrt(np.diag(pcov))
    
    return popt, pcov, perr


def fitVelocity(time_data, vel_data, p0=None, loss='soft_l1', sigma_clip=3.0):
    """ Perform a robust velocity fit and iterative outlier rejection.
        Uses robust least-squares (soft L1 loss) both before and after sigma-clipping.

    Arguments:
        time_data: [ndarray] Time data points.
        vel_data: [ndarray] Velocity data points.
        p0: [tuple(float, float)] Initial parameter guess (slope, intercept). None by default, for the
            least-squares line.
        loss: [str] Loss function for robust fitting.
        sigma_clip: [float] Outlier rejection threshold, in units of the robust (MAD) residual standard
            deviation.

    Return:
        popt: [ndarray] Final optimal parameters [m, c].
        pcov: [ndarray] 2x2 covariance matrix of the final fit.
        perr: [ndarray] Standard deviations of parameters [sigma_m, sigma_c].
        mask: [ndarray(bool)] Boolean mask of inlier points used in final fit.
    """

    # Initial robust fit
    # Start from the least-squares line, as the robust fit from a distant guess can run out of evaluations
    if p0 is None:
        p0 = np.polyfit(time_data, vel_data, 1)

    popt, pcov, perr = _robust_linear_fit(time_data, vel_data, p0=p0, loss=loss)

    yhat = lineFunc(np.asarray(time_data, dtype=float), *popt)
    resid = np.asarray(vel_data, dtype=float) - yhat

    # Compute robust std dev of residuals using MAD
    mad = np.median(np.abs(resid - np.median(resid)))
    resid_std = 1.4826*mad if mad > 0 else np.std(resid, ddof=1)
    if not np.isfinite(resid_std) or resid_std == 0:
        resid_std = np.finfo(float).eps

    # Outlier rejection - Create mask for points within sigma_clip * resid_std
    mask = np.abs(resid) < sigma_clip*resid_std

    print("Outlier rejection: kept {}/{} points.".format(np.count_nonzero(mask), len(mask)))
    print("Residual std dev: {:.3f}".format(resid_std))
    print(mask)
    print("Residuals:", resid)

    if np.count_nonzero(mask) < 2:
        return popt, pcov, perr, np.ones_like(mask, dtype=bool)

    # Final robust fit on clipped data
    popt2, pcov2, perr2 = _robust_linear_fit(
        np.asarray(time_data)[mask],
        np.asarray(vel_data)[mask],
        p0=popt,
        loss=loss,
        f_scale=resid_std
    )

    return popt2, pcov2, perr2, mask



if __name__ == "__main__":

    import argparse

    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Compute the final dynamic mass of a fireball. The final portion where the mass is measured begins below the last fragmentation, which is found from the motion, or its height range can be given. A simulation is run to propagate the fragment to a speed of 3 km/s and estimate the final mass and location.")

    arg_parser.add_argument('traj_path', metavar='TRAJ_PATH', type=str, \
        help="Path to the trajectory pickle file.")

    arg_parser.add_argument('ht_max', metavar='HT_MAX', nargs='?', \
        help='Top height in km taken to compute the dynamic mass (it should be close to the end of the fireball). If negative, e.g. -3, the last 3 km will be taken. If not given, the last fragmentation is found from the motion and the dynamic mass is that of the single body below it, see wmpl.Utils.SingleBodyFit.', \
        type=float, default=None)

    arg_parser.add_argument('ht_min', metavar='HT_MIN', nargs='?', \
        help='Bottom height in km taken to compute the dynamic mass. If set to -1, the last observed point will be taken, which is the default.', \
        type=float, default=-1)

    arg_parser.add_argument('--sigma', metavar='SIGMA', \
        help='Ablation coefficient in s^2/km^2 of the single body, with all its gradual loss of mass, if the heights are not given. Default is {:.3f} (chondrites).'.format(1e6*ABLATION_COEFF_CHONDRITE), \
        type=float, default=1e6*ABLATION_COEFF_CHONDRITE)

    arg_parser.add_argument('-d', '--dens', metavar='DENS', \
        help='Bulk density in kg/m^3 used to compute the final dynamic mass. Default is 3500 kg/m^3.', \
        type=float, default=3500)

    arg_parser.add_argument('-g', '--ga', metavar='GAMMA_A', \
        help='The product of the drag coefficient Gamma and the shape coefficient A. Used for computing the dynamic mass. Default is {:.2f}.'.format(GAMMA_A), \
        type=float, default=GAMMA_A)

    arg_parser.add_argument('-e', '--eval', metavar='EVAL_PT', \
        help='Point where to evaluate the dynamic mass (0 = ht_max, 1 = ht_min). Default is 0.5. Not used if the heights are not given, as the mass is then that at the last point.', \
        type=float, default=0.5)
    
    arg_parser.add_argument('--sigma_clip', metavar='SIGMA_CLIP', \
        help='Sigma threshold for outlier rejection in the velocity fit. If the heights are not given, the outliers are only left out of the plots. Default is 3.0.', \
        type=float, default=3.0)
    
    arg_parser.add_argument('--maxvel', metavar='MAX_VEL', \
        help='Maximum velocity in km/s to consider in the height window. Used to remove outliers. Default and upper limit is 73 km/s.', \
        type=float, default=None)
    
    arg_parser.add_argument('--maxmass', metavar='MAX_MASS', \
                            help='Maximum mass in kg for the dynamic mass measurements. Used to avoid inf values. Default is 50 kg.', \
                            type=float, default=50)

    arg_parser.add_argument('--atm_profile', metavar='PROFILE_PATH', type=str, default=None, \
        help='Take the air density from an atmosphere profile instead of the MSIS model, e.g. the ERA5 profile of the event that OpenDarkflight downloads. It is a CSV file in the format OpenDarkflight writes for model profiles (its wrf type), of which the height (m) and density (kg/m^3) columns are used. The winds are not used.')

    # Add the atmosphere model options
    addAtmosphereArguments(arg_parser)

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    # Apply the atmosphere model options
    setAtmosphere(cml_args)

    #########################

    # INPUTS

    # Point where to evaluate the dynamic mass (0 = ht_max, 1 = ht_min)
    eval_point = cml_args.eval

    # Meteoroid density (kg/m^3)
    bulk_density = cml_args.dens

    # Gamma*A factor
    gamma_a = cml_args.ga

    # Read the maximum velocity
    max_vel = cml_args.maxvel
    if max_vel is not None:
        max_vel *= 1000
    
    else:
        max_vel = 73_000
    

    # Load the air density table of the atmosphere profile, if given
    atm_table = None
    if cml_args.atm_profile is not None:
        atm_table = loadAtmosphereProfile(cml_args.atm_profile)

    # Load the trajectory
    traj = loadPickle(*os.path.split(os.path.abspath(cml_args.traj_path)))

    dir_path = os.path.dirname(cml_args.traj_path)


    # Find the last fragmentation from the motion if the heights are not given
    single_body = None
    if cml_args.ht_max is None:

        single_body = SingleBodyFit(DragFit(traj), sigma=cml_args.sigma/1e6, atm_table=atm_table)
        print()
        print(single_body.summary())
        print()

        # Stop if the body did not decelerate, as neither its mass nor its dark flight is known
        if not single_body.massIsDetermined():
            sys.exit("The dynamic mass was not computed. Give the heights HT_MAX and HT_MIN to compute it " \
                "from the deceleration between them.")

        ht_max = single_body.windowHeight()/1000

    # Top height (if negative, e.g. -3, the last 3 km from the bottom will be taken)
    elif cml_args.ht_max < 0:
        ht_max = traj.rend_ele/1000 - cml_args.ht_max
    else:
        ht_max = cml_args.ht_max

    # Bottom height (km, if -1, take the last point)
    ht_min = cml_args.ht_min

    if ht_max < ht_min:
        raise ValueError("The min height has to be lower than the max height! ht_max = {:.2f} km, ht_min = {:.2f} km".format(ht_max, ht_min))


    #################


    vel_data = []
    ht_data = []
    time_data = []



    # Add a plot in which the fragmentations are kinks if the last one was found from the motion
    if single_body is None:
        fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(10,6))
    else:
        fig, (ax1, ax2, ax3) = plt.subplots(ncols=3, figsize=(15,6))


    # Possible markers for the plot
    markers = ['x', '+', '.', '2']

    # Generate a list of colors to use for markers
    colors = cm.viridis(np.linspace(0, 0.8, len(traj.observations)))

    # Number of outliers which are left out of the plots
    n_outliers = 0
    
    for i, obs in enumerate(traj.observations):

        ignored = obs.ignore_list[1:] > 0


        # Speeds relative to the ground, which the drag depends on, from the solver's ECI speeds
        vel = groundSpeed(traj, obs.model_eci[1:][~ignored], obs.velocities[1:][~ignored])
        ht = obs.meas_ht[1:][~ignored]
        t = obs.time_data[1:][~ignored]

        # Only take velocities inside a reasonable range (the physical upper limit, or a lower --maxvel)
        vel_filter = (vel > 0) & (vel < min(max_vel, 73_000))

        # Filter out all data
        vel = vel[vel_filter]
        ht = ht[vel_filter]
        t = t[vel_filter]

        # Leave the outliers out of the plots, as the single body is fitted to the lengths
        if single_body is not None:
            inliers = single_body.speedInliers(t, vel, cml_args.sigma_clip)
            n_outliers += np.count_nonzero(~inliers)
            vel, ht, t = vel[inliers], ht[inliers], t[inliers]

        # Store all data
        vel_data += vel.tolist()
        ht_data += ht.tolist()
        time_data += t.tolist()

        # Plot all velocities vs height
        ax1.scatter(vel/1000, ht/1000, label=obs.station_id, marker=markers[i%len(markers)], 
                c=colors[i].reshape(1,-1))

        # Plot the mean velocities vs the mass of the air crossed
        if single_body is not None:
            vel_mean, air_column = single_body.meanSpeeds(t, vel)
            ax3.scatter(vel_mean/1000, air_column, marker=markers[i%len(markers)], c=colors[i].reshape(1,-1))


    # Mark the range of heights used
    ax1.axhline(y=ht_max, color='k', linestyle='dashed', label='Ht max')
    if ht_min > 0:
        ax1.axhline(y=ht_min, color='k', linestyle='dashed', label='Ht min')

    ax1.set_xlabel("Velocity relative to the ground (km/s)")
    ax1.set_ylabel("Height (km)")


    vel_data = np.array(vel_data)
    time_data = np.array(time_data)
    ht_data = np.array(ht_data)

    # Sort data by height
    ht_sort = np.argsort(ht_data)
    vel_data = vel_data[ht_sort]
    time_data = time_data[ht_sort]
    ht_data = ht_data[ht_sort]


    # Set up a velocity filter to remove outliers
    vel_filter = vel_data < max_vel


    # Only take data in the appropriate range of heights
    ht_filter = (ht_data/1000 >= ht_min) & (ht_data/1000 <= ht_max)
    vel_data = vel_data[ht_filter & vel_filter]
    time_data = time_data[ht_filter & vel_filter]
    ht_data = ht_data[ht_filter & vel_filter]

    # Plot the selected data
    ax2.scatter(vel_data/1000, time_data, s=5, label="Measurements")
    

    # Take the mass of the line through the speeds in the given range of heights
    if single_body is None:

        # Fit a line to the velocity data in the range
        popt_final, pcov_final, perr_final, vel_filter = fitVelocity(
            time_data, vel_data, loss='soft_l1', sigma_clip=cml_args.sigma_clip
        )

        vel_fit = popt_final
        vel_fit_cov = pcov_final
        vel_fit_std = perr_final
        decel_std = vel_fit_std[0]

        # Compute the standard deviations of the fit
        #vel_fit_std = np.sqrt(np.diag(vel_fit_cov))
        #decel_std = vel_fit_std[0]

        # # Remove 5 sigma outliers from the data and re-fit
        # vel_filter = np.abs(vel_data - lineFunc(time_data, *vel_fit)) < 5*decel_std
        # vel_fit, vel_fit_cov = scipy.optimize.curve_fit(lineFunc, time_data[vel_filter], vel_data[vel_filter])

        # Plot the selected outliers as an empty red circle
        ax2.scatter(vel_data[~vel_filter]/1000, time_data[~vel_filter], s=20, marker='o', facecolors='none',
            edgecolors='r', label="${:g}\\sigma$ outliers".format(cml_args.sigma_clip))



        print("Velocity fit params:", vel_fit)

        # Fit a line to the height data
        ht_fit, _ = scipy.optimize.curve_fit(lineFunc, time_data, ht_data)

        print("Height fit params:", ht_fit)

    
        # Plot the line on the height plot
        time_arr = np.linspace(np.min(time_data), np.max(time_data), 10)
        ax1.plot(lineFunc(time_arr, *vel_fit)/1000, lineFunc(time_arr, *ht_fit)/1000, label='Dyn mass fit', color='r')


        # Plot the line on the velocity plot
        ax2.plot(lineFunc(time_arr, *vel_fit)/1000, time_arr, label='Dyn mass fit', color='r')

        
        # Compute the evaluation point
        decel = -vel_fit[0]
        time_eval = np.min(time_data) + eval_point*(np.max(time_data) - np.min(time_data))
        vel_eval = lineFunc(time_eval, *vel_fit)

        # Take the height at the evaluation time from the solver's trajectory model (which includes the gravity
        #   drop), as computeFragEndParams() does. A line fitted to the measured heights is biased at the window
        #   centre by the curvature of the decelerating path and by the measurement noise
        ht_vs_time_interp, _ = interpolateHtVsTimeLen(traj)
        ht_eval = scipy.optimize.brentq(lambda h: ht_vs_time_interp(h) - time_eval, \
            *ht_vs_time_interp.x[[0, -1]])

        # Compute +/- 2 sigma deceleartion
        decel_lo = decel - 2*decel_std
        decel_hi = decel + 2*decel_std

        # Limit the deceleration to a minimum of 0
        if decel < 0:
            decel = 0
        if decel_lo < 0:
            decel_lo = 0
        if decel_hi < 0:
            decel_hi = 0

        # Take the air density at the evaluation point from the atmosphere profile, if given
        atm_dens = None
        if atm_table is not None:

            # Check that the profile reaches the evaluation point
            if (ht_eval < atm_table[0][0]) or (ht_eval > atm_table[0][-1]):
                raise ValueError("The atmosphere profile ({:.1f} to {:.1f} km) does not reach the evaluation " \
                    "point at {:.2f} km".format(atm_table[0][0]/1000, atm_table[0][-1]/1000, ht_eval/1000))

            atm_dens = atmDensTable(ht_eval, *atm_table)

        # Compute the dynamic mass (and +/- 2 sigma)
        dyn_mass = dynamicMass(bulk_density, traj.rend_lat, traj.rend_lon, ht_eval, traj.jdt_ref, \
            vel_eval, decel, gamma=1.0, shape_factor=gamma_a, atm_dens=atm_dens)
        dyn_mass_hi = dynamicMass(bulk_density, traj.rend_lat, traj.rend_lon, ht_eval, traj.jdt_ref, \
            vel_eval, decel_lo, gamma=1.0, shape_factor=gamma_a, atm_dens=atm_dens)
        dyn_mass_lo = dynamicMass(bulk_density, traj.rend_lat, traj.rend_lon, ht_eval, traj.jdt_ref, \
            vel_eval, decel_hi, gamma=1.0, shape_factor=gamma_a, atm_dens=atm_dens)


    # Take the mass of the single body at the last point
    else:

        time_arr, ht_arr, vel_arr, decel_arr = single_body.windowMotion()
        time_eval, ht_eval, vel_eval, decel = time_arr[-1], ht_arr[-1], vel_arr[-1], decel_arr[-1]
        decel_std = decel*single_body.log_k_std
        decel_lo, decel_hi = max(decel - 2*decel_std, 0), decel + 2*decel_std
        dyn_mass, dyn_mass_lo, dyn_mass_hi = single_body.dynamicMass(bulk_density, gamma_a, n_sigma=2)

        ax1.plot(vel_arr/1000, ht_arr/1000, label='Single body', color='r')
        ax1.plot([], [], label="{:d} outliers not shown".format(n_outliers), linestyle='none')
        ax2.plot(vel_arr/1000, time_arr, label='Single body', color='r')

        # Widen the velocity axis so that the legend with the stations does not cover the points
        ax1.set_xlim(right=1.9*ax1.get_xlim()[1])

        # Plot the motion vs the mass of the air crossed, along which the single body is almost a line
        _, vel_arr, air_column = single_body.airColumnMotion()
        window = single_body.len_grid >= single_body.len_window
        if len(single_body.len_jumps):
            ax3.plot(vel_arr/1000, air_column, label='Before the last fragmentation', color='k')
            ax3.axhline(y=air_column[window][0], color='k', linestyle='dashed', label='Last fragmentation')
        ax3.plot(vel_arr[window]/1000, air_column[window], color='r', \
            label="Single body, $K$ = {:.2e} m$^2$/kg".format(np.exp(single_body.log_k_end)))

        # Label the logarithmic axis with plain numbers
        ax3.set_xscale('log')
        ax3.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax3.xaxis.set_major_formatter(ScalarFormatter())
        ax3.xaxis.set_minor_locator(NullLocator())

        ax3.invert_yaxis()
        ax3.set_xlabel("Velocity relative to the ground, mean over {:.2f} s (km/s)".format( \
            SINGLE_BODY_SPEED_TIME))
        ax3.set_ylabel("Mass of the air crossed (kg/m$^2$)")
        ax3.legend()


    # Limit the dynamic mass to a 0 - maxmass range
    mass_max = cml_args.maxmass
    dyn_mass = np.clip(dyn_mass, 0, mass_max)
    dyn_mass_hi = np.clip(dyn_mass_hi, 0, mass_max)
    dyn_mass_lo = np.clip(dyn_mass_lo, 0, mass_max)


    final_decel = final_decel_hi = final_decel_lo = 0

    # Final values stay undefined (NaN) if the evaluation velocity is already below 3 km/s
    final_mass = final_mass_hi = final_mass_lo = np.nan
    final_lat = final_lat_hi = final_lat_lo = np.nan
    final_lon = final_lon_hi = final_lon_lo = np.nan
    final_ele = final_ele_hi = final_ele_lo = np.nan
    final_azim = final_azim_hi = final_azim_lo = np.nan
    final_elev = final_elev_hi = final_elev_lo = np.nan

    # Take the state in which the single body begins its dark flight
    if single_body is not None:

        states = [single_body.darkFlightState(n_sigma=n_sigma) for n_sigma in (0, -2, 2)]
        final_mass, final_mass_hi, final_mass_lo = [mass*state['mass_frac'] for mass, state \
            in zip((dyn_mass, dyn_mass_hi, dyn_mass_lo), states)]
        final_lat, final_lat_hi, final_lat_lo = [np.degrees(state['lat']) for state in states]
        final_lon, final_lon_hi, final_lon_lo = [np.degrees(state['lon']) for state in states]
        final_ele, final_ele_hi, final_ele_lo = [state['ht']/1000 for state in states]
        final_azim, final_azim_hi, final_azim_lo = [np.degrees(state['azim']) for state in states]
        final_elev, final_elev_hi, final_elev_lo = [np.degrees(state['elev']) for state in states]
        final_decel, final_decel_hi, final_decel_lo = [-state['decel'] for state in states]

    # Run the fragment until the final velocity of 3 km/s
    elif vel_eval > 3000:

        print()
        print("Running simulation down to 3 km/s...")
        print()
        print("  init vel = {:.2f} km/s".format(vel_eval/1000))
        print("  init ht  = {:.2f} km".format(ht_eval/1000))
        print("  decel   = {:.2f} km/s^2".format(decel/1000))
        print("  init mass = {:.3f} kg".format(dyn_mass))
        print()
        final_sr, final_mass, final_lat, final_lon, final_ele, final_azim, final_elev = \
            computeFragEndParams(traj, dyn_mass, bulk_density, ht_eval, vel_eval, gamma_a, \
                atm_table=atm_table)

        print()
        print("Running simulation down to 3 km/s (+2 sigma mass)...")
        print()
        print("  decel = {:.2f} km/s^2".format(decel_hi/1000))
        print("  init mass = {:.3f} kg".format(dyn_mass_hi))
        print()
        final_sr_hi, final_mass_hi, final_lat_hi, final_lon_hi, final_ele_hi, final_azim_hi, final_elev_hi = \
            computeFragEndParams(traj, dyn_mass_hi, bulk_density, ht_eval, vel_eval, gamma_a, \
                atm_table=atm_table)

        print()
        print("Running simulation down to 3 km/s (-2 sigma mass)...")
        print()
        print("  decel = {:.2f} km/s^2".format(decel_lo/1000))
        print("  init mass = {:.3f} kg".format(dyn_mass_lo))
        print()
        final_sr_lo, final_mass_lo, final_lat_lo, final_lon_lo, final_ele_lo, final_azim_lo, final_elev_lo = \
            computeFragEndParams(traj, dyn_mass_lo, bulk_density, ht_eval, vel_eval, gamma_a, \
                atm_table=atm_table)
        
        print()

        # Get the deceleration in the last point
        final_decel = (final_sr.main_vel_arr[-1] - final_sr.main_vel_arr[-2]) \
            /(final_sr.time_arr[-1] - final_sr.time_arr[-2])
        final_decel_hi = (final_sr_hi.main_vel_arr[-1] - final_sr_hi.main_vel_arr[-2]) \
            /(final_sr_hi.time_arr[-1] - final_sr_hi.time_arr[-2])
        final_decel_lo = (final_sr_lo.main_vel_arr[-1] - final_sr_lo.main_vel_arr[-2]) \
            /(final_sr_lo.time_arr[-1] - final_sr_lo.time_arr[-2])

        # Plot the simulated velocity until the end (time plot)
        ax2.plot(final_sr_lo.main_vel_arr/1000, final_sr_lo.time_arr + time_eval, label='Simulation (-2sigma)', color='k', linestyle='dashed')
        ax2.plot(final_sr.main_vel_arr/1000, final_sr.time_arr + time_eval, label='Simulation (nominal)', color='k', linestyle='solid')
        ax2.plot(final_sr_hi.main_vel_arr/1000, final_sr_hi.time_arr + time_eval, label='Simulation (+2sigma)', color='k', linestyle='dotted')

        # Plot the simulated velocity until the end (height plot)
        ax1.plot(final_sr.main_vel_arr/1000, final_sr.main_height_arr/1000, label='Simulation (nominal)', color='k', linestyle='solid')



    # Plot the evaluation point
    ax2.scatter(vel_eval/1000, time_eval, color='g', marker='o', s=50, \
        label="Dyn $m$ = [{:.3f}, {:.3f}, {:.3f}] kg\n"
        "Final $m$ = [{:.3f}, {:.3f}, {:.3f}] kg\n"
        "Decel = {:.2f} $\\pm$ {:.2f} km/s$^2$\n"
        "V = {:.2f} km/s\n"
        "h = {:.2f} km\n"
        "$\\rho_m$ = {:d} kg/m$^3$\n"
        "$\\Gamma A$ = {:.2f}".format( \
            dyn_mass_lo, dyn_mass, dyn_mass_hi, 
            final_mass_lo, final_mass, final_mass_hi, 
            decel/1000, decel_std/1000, 
            vel_eval/1000, 
            ht_eval/1000, 
            int(bulk_density), 
            gamma_a)
        )


    print()
    print("Density = {:d} kg/m^3".format(int(bulk_density)))
    print("Gamma*A = {:.2f}".format(gamma_a))

    # Print the source of the air density
    if atm_table is not None:
        print("Air density from the atmosphere profile: {:s}".format(cml_args.atm_profile))
    else:
        print("Air density from the {:s} model".format(msisModelName()))

    print("Decel = {:.2f} +/- {:.2f} km/s^2".format(decel/1000, decel_std/1000))
    print()
    print("Dynamic mass at {:.2f} km and {:.2f} km/s:".format(ht_eval/1000, vel_eval/1000))
    if single_body is None:
        print("(+/-2 sigma from the deceleration uncertainty only)")
    else:
        print("(+/-2 sigma from the uncertainties of the fit and of the beginning of the window)")
    print("-2sigma = {:.3f} kg".format(dyn_mass_lo))
    print("Nominal = {:.3f} kg".format(dyn_mass))
    print("+2sigma    = {:.3f} kg".format(dyn_mass_hi))
    print()
    if single_body is None:
        print("Simulation down to 3 km/s:")
    else:
        print("Beginning of the dark flight at {:.3f} km/s, with K = {:.3e} m^2/kg +/- {:.1f}%:".format( \
            states[0]['vel_gnd']/1000, states[0]['k_end'], 100*single_body.log_k_std))
    print("------------------------------------")
    print("Azim (+E of due N) and Elev: apparent ground-fixed radiant, epoch of date, gravity turn included")
    print("Final end coordinates (-2sigma mass)")
    print("Mass      = {:.3f} kg".format(final_mass_lo))
    print("Lat (+N)  = {:.5f} deg".format(final_lat_lo))
    print("Lon (+E)  = {:.5f} deg".format(final_lon_lo))
    print("Ele MSL   = {:.2f} km".format(final_ele_lo))
    print("Azim      = {:.5f} deg".format(final_azim_lo))
    print("Elev      = {:.5f} deg".format(final_elev_lo))
    print("End decel = {:.3f} km/s^2".format(final_decel_lo/1000))
    print("Final end coordinates (nominal mass)")
    print("Mass      = {:.3f} kg".format(final_mass))
    print("Lat (+N)  = {:.5f} deg".format(final_lat))
    print("Lon (+E)  = {:.5f} deg".format(final_lon))
    print("Ele MSL   = {:.2f} km".format(final_ele))
    print("Azim      = {:.5f} deg".format(final_azim))
    print("Elev      = {:.5f} deg".format(final_elev))
    print("End decel = {:.3f} km/s^2".format(final_decel/1000))
    print("Final end coordinates (+2sigma mass)")
    print("Mass      = {:.3f} kg".format(final_mass_hi))
    print("Lat (+N)  = {:.5f} deg".format(final_lat_hi))
    print("Lon (+E)  = {:.5f} deg".format(final_lon_hi))
    print("Ele MSL   = {:.2f} km".format(final_ele_hi))
    print("Azim      = {:.5f} deg".format(final_azim_hi))
    print("Elev      = {:.5f} deg".format(final_elev_hi))
    print("End decel = {:.3f} km/s^2".format(final_decel_hi/1000))


    ax2.invert_yaxis()
    ax2.set_ylabel("Time (s)")
    ax2.set_xlabel("Velocity relative to the ground (km/s)")
    
    ax1.legend()
    ax2.legend()

    # Add padding to the simulation axis so the legend fits
    ax2_y_min, ax2_y_max = ax2.get_ylim()
    if single_body is None:
        ax2.set_ylim(ax2_y_min, 0.75*ax2_y_max)
    else:
        ax2.set_ylim(ax2_y_min, ax2_y_max - 0.55*(ax2_y_min - ax2_y_max))


    plt.tight_layout()


    # Save plot to pickle directory
    plt.savefig(os.path.join(dir_path, traj.file_name + "_dyn_mass_fit.png"), dpi=300)

    plt.show()