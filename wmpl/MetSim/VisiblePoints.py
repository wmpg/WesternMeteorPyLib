""" The observed points shown in the MetSim GUI. The plots and the fits take them from here, so the fits use
the points which are seen.
"""

from __future__ import print_function, division, absolute_import

import numpy as np

from wmpl.Utils.Physics import lightCurveHeights


# Magnitude in the trajectory file from which on the points are not shown, as they are mostly noise
FAINTEST_MAGNITUDE = 8.0



class VisiblePoints(object):
    def __init__(self, station_id, source, time_data, height_data, abs_mag_data=None, len_data=None, \
        lag_data=None, number=0):
        """ Visible points of one station from one file.

        Arguments:
            station_id: [str] Name of the station.
            source: [str] File with the points, 'trajectory', 'ECSV', '.met' or 'light curve'.
            time_data: [ndarray] Relative times (s).
            height_data: [ndarray] Heights (m).

        Keyword arguments:
            abs_mag_data: [ndarray] Absolute magnitudes. None by default, if these are points with lengths.
            len_data: [ndarray] Lengths, i.e. distances from the state vector (m). None by default, if they
                were not measured.
            lag_data: [ndarray] Lags of the trajectory solution (m). None by default.
            number: [int] Index of the observations in the trajectory, as a station can be there several
                times. 0 by default.
        """

        self.station_id = str(station_id)
        self.source = source
        self.number = number

        self.time_data = time_data
        self.height_data = height_data
        self.abs_mag_data = abs_mag_data
        self.len_data = len_data
        self.lag_data = lag_data


    def key(self):
        """ Identify the station and its file.

        Return:
            (source, station_id, number): [tuple] File with the points, name of the station and index of its
                observations in the trajectory.
        """

        return self.source, self.station_id, self.number



def visibleLightCurves(traj, ecsv_obs=None, met_obs=None, lc_data=None):
    """ Take the points of the light curve which the GUI shows. The magnitudes in the trajectory file are not
        shown if there is a separate light curve file, if their station was ignored, or if they are too faint.
        Those of the other points which were ignored in the trajectory are shown, as in its own light curve.

    Arguments:
        traj: [Trajectory object] Trajectory solution.

    Keyword arguments:
        ecsv_obs: [ECSVObservations object] Observations from ECSV files. None by default.
        met_obs: [MetObservations object] Observations from a .met file. None by default.
        lc_data: [LightCurveContainer object] Separate light curves. None by default.

    Return:
        [list] A list of VisiblePoints objects with magnitudes, one per station and file.
    """

    light_curves = []

    if lc_data is None:
        for i, obs in enumerate(traj.observations):

            # Skip the stations without magnitudes and the ones ignored in the trajectory
            if (obs.absolute_magnitudes is None) or np.all(obs.ignore_list):
                continue

            # Only skip the faint magnitudes here, as the invalid ones are skipped for all files below
            shown = np.nan_to_num(obs.absolute_magnitudes, nan=np.inf) < FAINTEST_MAGNITUDE

            light_curves.append(VisiblePoints(obs.station_id, 'trajectory', obs.time_data[shown], \
                lightCurveHeights(obs)[shown], abs_mag_data=obs.absolute_magnitudes[shown], number=i))


    # Add the stations of the additional files
    for source, container in [('ECSV', ecsv_obs), ('.met', met_obs), ('light curve', lc_data)]:

        if container is None:
            continue

        for site in container.sites:

            # Some sites have no times
            height_data = container.height_data[site]
            time_data = container.time_data.get(site, np.full(len(height_data), np.nan))

            light_curves.append(VisiblePoints(site, source, time_data, height_data, \
                abs_mag_data=container.abs_mag_data[site]))


    # Skip the points without a magnitude, and the stations without points
    for points in light_curves:

        valid = np.isfinite(points.abs_mag_data)
        points.time_data, points.height_data = points.time_data[valid], points.height_data[valid]
        points.abs_mag_data = points.abs_mag_data[valid]


    return [points for points in light_curves if len(points.abs_mag_data)]



def visibleLengths(traj, ecsv_obs=None, met_obs=None):
    """ Take the points with lengths which the GUI shows in the lag plot. The lengths of a .met file are only
        shown if they were measured with mirfit, and those of an ECSV file if they are to be used in the
        trajectory.

    Arguments:
        traj: [Trajectory object] Trajectory solution.

    Keyword arguments:
        ecsv_obs: [ECSVObservations object] Observations from ECSV files. None by default.
        met_obs: [MetObservations object] Observations from a .met file. None by default.

    Return:
        [list] A list of VisiblePoints objects, one per station and file. The lengths of USG data are None.
    """

    lengths = []

    for i, obs in enumerate(traj.observations):

        shown = obs.ignore_list == 0

        len_data = None
        if obs.state_vect_dist is not None:
            len_data = obs.state_vect_dist[shown]

        lengths.append(VisiblePoints(obs.station_id, 'trajectory', obs.time_data[shown], \
            obs.model_ht[shown], len_data=len_data, lag_data=obs.lag[shown], number=i))


    # Only the mirfit measurements of a .met file have precise positions
    if (met_obs is not None) and (not met_obs.met.mirfit):
        met_obs = None

    # Add the stations of the additional files
    for source, container in [('ECSV', ecsv_obs), ('.met', met_obs)]:

        if container is None:
            continue

        for site in container.sites:

            # Leave out the points which only give their magnitudes
            shown = np.ones(len(container.time_data[site]), dtype=bool)
            if source == 'ECSV':
                shown = container.used_data[site]

            lengths.append(VisiblePoints(site, source, container.time_data[site][shown], \
                container.height_data[site][shown], len_data=container.state_vect_dist_data[site][shown], \
                lag_data=container.lag_data[site][shown]))


    return [points for points in lengths if len(points.time_data)]



def fitInputRows(light_curves, lengths):
    """ Combine the points into the input data of the fits. A point with a magnitude and a length gives two
        rows, as the magnitudes and the lengths are fitted separately.

    Arguments:
        light_curves: [list] A list of VisiblePoints objects with magnitudes.
        lengths: [list] A list of VisiblePoints objects with lengths. Those without them are skipped.

    Return:
        [ndarray] One row per magnitude or length with the height (m), the absolute magnitude, the relative
            time (s) and the length (m), sorted by height from the top. The magnitude or the length is NaN.
    """

    rows = [np.empty((0, 4))]

    for points in light_curves:
        rows.append(np.c_[points.height_data, points.abs_mag_data, points.time_data, \
            np.full(len(points.time_data), np.nan)])

    for points in lengths:
        if points.len_data is not None:
            rows.append(np.c_[points.height_data, np.full(len(points.time_data), np.nan), points.time_data, \
                points.len_data])

    rows = np.vstack(rows)

    return rows[np.argsort(rows[:, 0])[::-1]]
