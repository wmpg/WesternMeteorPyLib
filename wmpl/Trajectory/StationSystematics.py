""" Systematic errors of the stations of a meteor, measured from the residuals of its solved trajectory.

The Monte Carlo runs of the trajectory solver add independent noise to every point. A station whose
pointing is off by a fixed amount (its calibration, or the centroid of a saturated meteor) has the same
error at all its points, which does not average out with their number, so the uncertainties of a solution
do not include it. With three or more stations the others constrain the line of the trajectory, and the
residuals of each station show its own error across the line, as a constant and a slope along it.

Their size is used for the Monte Carlo runs of a fragment of the same meteor, seen by the same stations, whose
few points give no such redundancy (see wmpl.Formats.ECSV).
"""

from __future__ import print_function, division, absolute_import

import numpy as np

from wmpl.Utils.Math import findClosestPoints_vect, vectNorm
from wmpl.Utils.TrajConversions import geo2Cartesian, raDec2ECI


# Minimum number of points of a station to measure its systematic error
MIN_POINTS = 6



def crossTrackResiduals(traj, obs):
    """ Compute the signed residuals of the lines of sight of a station across the path of a solved
        trajectory, as the angle from each line of sight to the point the solver kept for it on the path,
        which is bent by gravity and moved by the rotating air as in the solution.

    Arguments:
        traj: [Trajectory object] Solved trajectory.
        obs: [ObservedPoints object] Observations of the station in the trajectory.

    Return:
        (residuals, along):
            - residuals: [ndarray] Angles in the direction of the normal to the line of sight and the motion
                (rad).
            - along: [ndarray] Positions of the points along the direction of motion (m).
    """

    direction = -vectNorm(traj.radiant_eci_mini)
    from_station = obs.model_eci - obs.stat_eci_los

    normals = np.cross(obs.meas_eci_los, direction)
    normals /= np.linalg.norm(normals, axis=1)[:, None]

    residuals = np.arctan2(np.sum(from_station*normals, axis=1), \
        np.sum(from_station*obs.meas_eci_los, axis=1))
    along = np.dot(obs.model_eci - traj.state_vect_mini, direction)

    return residuals, along



def stationSystematicErrors(traj):
    """ Measure the systematic error of each station of a solved trajectory across its line, as a robust
        straight line of the residuals against the position along the trajectory.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        [dict] {station ID: (slope (rad/m), constant (rad)) of the straight line}. Empty with fewer than 3
            distinct stations, whose residuals say nothing about the pointing.
    """

    used = [obs for obs in traj.observations if not getattr(obs, 'ignore_station', False)]

    # Several files of the same station are not independent
    if len(set((obs.lat, obs.lon, obs.ele) for obs in used)) < 3:
        return {}

    errors = {}
    for obs in used:

        keep = np.array(obs.ignore_list) == 0
        if np.sum(keep) < MIN_POINTS:
            continue

        residuals, along = [values[keep] for values in crossTrackResiduals(traj, obs)]

        # Start from the median of the slopes between all pairs of points (Theil-Sen), as a saturated stretch
        #   of the meteor can pull a least squares fit
        i, j = np.triu_indices(len(along), 1)
        d_along = along[j] - along[i]
        valid = np.abs(d_along) > 1e-6
        slope = np.median((residuals[j] - residuals[i])[valid]/d_along[valid])
        fit = np.array([slope, np.median(residuals - slope*along)])

        # Refit a few times without the outliers
        good = np.ones(len(residuals), dtype=bool)
        for _ in range(3):

            err = residuals - np.polyval(fit, along)
            scale = 1.4826*np.median(np.abs(err))
            good = np.abs(err) < 3*max(scale, 1e-9)

            if np.sum(good) < MIN_POINTS:
                good[:] = True
                break

            fit = np.polyfit(along[good], residuals[good], 1)

        errors[str(obs.station_id)] = tuple(np.polyfit(along[good], residuals[good], 1))

    return errors



def systematicErrorSize(traj, errors, meteors):
    """ Compute the typical size of the systematic errors of the stations at the position of a fragment along
        the trajectory, for its Monte Carlo runs.

    Arguments:
        traj: [Trajectory object] Solved trajectory the errors were measured on.
        errors: [dict] Systematic errors of its stations, see stationSystematicErrors().
        meteors: [list] MeteorObservation objects of the fragment, prepared for the solver.

    Return:
        [dict] Standard deviations of the constant across the line, 'sigma_c' (rad), and of its slope along
            the trajectory, 'sigma_g' (rad/m). None without errors.
    """

    if not errors:
        return None

    # Find the positions of the fragment along the line of the trajectory
    direction = -vectNorm(traj.radiant_eci_mini)
    along_list = []
    for meteor in meteors:

        meas = np.array(raDec2ECI(meteor.ra_data, meteor.dec_data)).T
        jds = meteor.jdt_ref + np.array(meteor.time_data)/86400.0
        stat = np.array([geo2Cartesian(meteor.latitude, meteor.longitude, meteor.height, jd) for jd in jds])
        line_points = findClosestPoints_vect(stat, meas, traj.state_vect_mini, traj.radiant_eci_mini)[1]
        along_list.append(np.dot(line_points - traj.state_vect_mini, direction))

    along_mid = np.median(np.concatenate(along_list))

    constants = np.array([np.polyval(fit, along_mid) for fit in errors.values()])
    slopes = np.array([fit[0] for fit in errors.values()])

    # The line of the trajectory absorbed 4 of the 2 parameters of every station
    n = len(errors)
    factor = n/max(n - 2, 1)

    return {'sigma_c': np.sqrt(np.mean(constants**2)*factor), 'sigma_g': np.sqrt(np.mean(slopes**2)*factor)}
