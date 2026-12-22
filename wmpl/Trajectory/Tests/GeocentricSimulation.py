""" Synthetic re-entries of objects bound to the Earth, observed by GMN-like stations, and the comparison of
    the methods which recover the speed and the orbit before the atmosphere.

The objects are propagated under the gravity of the Earth (J2, J4) and the drag of the rotating air from the
entry interface, with a ballistic coefficient which is constant, changes once (a fragmentation), or decreases
steadily over the visible part (an ablating natural object). The methods are:
    a) the straight-line solver with the drag-coupled timing fit and its pre-atmosphere correction,
    b) the fit of a path propagated with a constant ballistic coefficient, extrapolated back to the entry
       interface,
    c) as b) with two values of the ballistic coefficient and a fitted time of the change between them,
    d) as b) with the logarithm of the ballistic coefficient changing linearly over the observed part, as for
       an object which loses mass,
    and the full solver of GeocentricTrajectory, which fits all three from two starting states and chooses
    the drag model by the Bayesian information criterion.

Run the comparison with:
    python -m wmpl.Trajectory.Tests.GeocentricSimulation <output_dir> [--cores N] [--quick]
"""

from __future__ import print_function, division, absolute_import

import argparse
import copy
import datetime
import itertools
import json
import multiprocessing
import os
import time
import types

import numpy as np
import scipy.integrate
import scipy.optimize

from wmpl.Rebound.GeocentricRebound import GM_MOON, GeocentricPropagator, thirdBodyPositions
from wmpl.Trajectory.GeocentricForces import GM_EARTH, OMEGA_EARTH, R_MEAN_EARTH, AtmosphereProfile, \
    totalAcceleration
from wmpl.Trajectory.GeocentricTrajectory import ENTRY_INTERFACE_HT, MOON_RADIUS, GeocentricFit, \
    GeocentricMeasurements, GeocentricTrajectory, geocentricElements
from wmpl.Trajectory.Tests.SyntheticTrajectory import observeMeteor
from wmpl.Utils.TrajConversions import cartesian2Geo, datetime2JD, eci2RaDec, equatorialCoordDateToJ2000, \
    geo2Cartesian, geodeticHeight, jd2Date, raDec2AltAz


# Julian date of the entry of the synthetic objects
JD_ENTRY = 2460600.25

# Height at which the object becomes visible (km)
VISIBLE_BEG_HT = 100.0

# The visible part ends at this height (km), at this speed relative to the air (km/s), or after this time (s)
VISIBLE_END_HT = 30.0
VISIBLE_END_SPEED = 2.0
VISIBLE_MAX_DURATION = 150.0

# Lowest elevation (deg) and largest range (km) at which a station sees the object
STATION_MIN_ELEV = 15.0
STATION_MAX_RANGE = 600.0

# Noise of the measured directions (arcsec)
MEAS_NOISE = 45.0

# Largest number of points of a station, the frame rate being lowered for long tracks
MAX_STATION_POINTS = 750

# A curved fit has converged if its RMS residual is below this one (arcsec), 1.5 times the expected one of the
#   two components of the noise
CONVERGED_RMS = 1.5*np.sqrt(2)*MEAS_NOISE

# Realistic decays of satellites: apogee and perigee heights (km) of the orbit before the last pass, from
#   near-circular orbits which decay over a few revolutions to a deorbit burn, and geostationary transfer and
#   Molniya orbits whose apogee decays at a perigee of about 100 km, ballistic coefficients (m^2/kg), and
#   heights at which the object becomes visible (km)
DECAY_ORBITS = [(150.0, 120.0), (160.0, 140.0), (200.0, 110.0), (250.0, 100.0), (400.0, 70.0), (400.0, \
    50.0), \
    (36000.0, 100.0), (36000.0, 95.0), (39800.0, 105.0)]
DECAY_COEFFS = [0.003, 0.01]
DECAY_VISIBLE_HTS = [85.0, 95.0]

# Timelapse data of the decays: one point every few seconds, the noise of each of the azimuth and elevation
#   (arcsec, about 4 arcmin in total), the standard deviation of the clock errors (s), the longest visible
#   part (s), and the longest time from the previous apogee to the visible part (s)
TIMELAPSE_STEP = 5.0
TIMELAPSE_NOISE = 170.0
TIMELAPSE_CLOCK_SIGMA = 0.2
DECAY_MAX_DURATION = 200.0
DECAY_MAX_TIME = 30*86400.0

# Natural captures: the distance of the apogee of the last revolution from the centre of the Earth (km),
#   about two thirds of the Hill radius, which gives about 11.05 km/s at the entry interface, the height of
#   the previous perigee before the tides lowered it (km), the days of the previous perigee before the entry
#   (about one revolution), and the number of orientations of the orbit tried
CAPTURE_APOGEE_DIST = 1.0e6
CAPTURE_PERIGEE_HT = 1000.0
CAPTURE_DAYS_BEFORE = 45.0
CAPTURE_MAX_TRIES = 60

# Lunar ejecta: the days of the launch from the Moon before the entry, and the speed relative to the Moon far
#   from it, toward the Earth (km/s)
EJECTA_DAYS_BEFORE = 5.0
EJECTA_EXCESS_SPEED = 1.5

# Ballistic coefficient of the natural captures and the lunar ejecta (m^2/kg)
INTERPRETATION_COEFF = 0.02



class GeocentricReentry(object):
    def __init__(self, lat, lon, azim, gamma, speed, ballistic_coeff, coeff_change=None, coeff_end=None, \
        jd_entry=JD_ENTRY, atmosphere=None, density_along_track=False, visible_beg_ht=VISIBLE_BEG_HT, \
        max_duration=VISIBLE_MAX_DURATION):
        """ Propagate an object from the entry interface under the gravity of the Earth and the drag of the
            air.

        Arguments:
            lat: [float] Latitude of the entry point (deg).
            lon: [float] Longitude of the entry point (deg).
            azim: [float] Azimuth of the direction of motion at the entry point, +E of due N (deg).
            gamma: [float] Angle of the motion below the local horizontal at the entry point (deg).
            speed: [float] Inertial speed at the entry point (km/s).
            ballistic_coeff: [float] Ballistic coefficient K of the drag equation dv/dt = -K*rho*v^2 (m^2/kg).

        Keyword arguments:
            coeff_change: [float] If given, the ballistic coefficient is multiplied by this factor at the
                middle of the visible part, as after a fragmentation. None by default.
            coeff_end: [float] If given, the ballistic coefficient grows linearly over the visible part to
                this multiple of the initial one, as for an ablating object. None by default.
            jd_entry: [float] Julian date of the entry. JD_ENTRY by default.
            atmosphere: [AtmosphereProfile] Air density profile. None by default, in which case the MSIS one
                at the entry point is used.
            density_along_track: [bool] Without a given profile, let the density change along the track
                between the MSIS profiles at the beginning and end of the visible part, as the solver does.
                False by default.
            visible_beg_ht: [float] Height at which the object becomes visible (km). VISIBLE_BEG_HT by
                default.
            max_duration: [float] Longest visible part (s). VISIBLE_MAX_DURATION by default.
        """

        self.jd_entry = jd_entry
        self.air_rotation = True
        self.visible_beg_ht = visible_beg_ht
        self.max_duration = max_duration

        lat_r, lon_r = np.radians(lat), np.radians(lon)
        self.pos_entry = np.array(geo2Cartesian(lat_r, lon_r, 1000.0*ENTRY_INTERFACE_HT, jd_entry))/1000.0

        # Direction of motion from the local east-north-up frame, which is already in the inertial frame of
        #   date at the entry time
        up = self.pos_entry/np.linalg.norm(self.pos_entry)
        east = np.cross([0.0, 0.0, 1.0], up)
        east /= np.linalg.norm(east)
        north = np.cross(up, east)
        azim_r, gamma_r = np.radians(azim), np.radians(gamma)
        direction = np.cos(gamma_r)*(np.sin(azim_r)*east + np.cos(azim_r)*north) - np.sin(gamma_r)*up
        self.vel_entry = speed*direction

        self.atmosphere = atmosphere
        if atmosphere is None:
            self.atmosphere = AtmosphereProfile(lat_r, lon_r, jd_entry)

        self.ballistic_coeff = ballistic_coeff
        self.coeff_change = coeff_change
        self.coeff_end = coeff_end
        self.t_change = np.inf
        self.t_ramp = None

        self.solution = self.propagate()
        self.findVisiblePart()

        # With the density changing along the track, propagate again in it
        if (atmosphere is None) and density_along_track and (self.t_vis_end is not None):
            self.atmosphere = self.trackAtmosphere()
            self.solution = self.propagate()
            self.findVisiblePart()

        # With a fragmentation, propagate again with the change at the middle of the visible part
        if (coeff_change is not None) and (self.t_vis_end is not None):
            self.t_change = 0.5*(self.t_vis_beg + self.t_vis_end)
            self.solution = self.propagate()
            self.findVisiblePart()

        # With ablation, propagate again with the growth over the visible part found without it
        if (coeff_end is not None) and (self.t_vis_end is not None):
            self.t_ramp = (self.t_vis_beg, self.t_vis_end)
            self.solution = self.propagate()
            self.findVisiblePart()



    def groundPoint(self, t):
        """ Latitude and longitude (rad) and Julian date of the point under the object at the given time
            from the entry (s).
        """

        pos, _ = self.stateAtEntryTime(t)
        jd = self.jd_entry + t/86400.0
        lat, lon, _ = cartesian2Geo(jd, *(1000.0*pos[0]))

        return lat, lon, jd



    def trackAtmosphere(self):
        """ MSIS profile at the middle of the visible part, changing along the track to the ones at its
            beginning and end.

        Return:
            [AtmosphereProfile] The profile.
        """

        lat, lon, jd = self.groundPoint(0.5*(self.t_vis_beg + self.t_vis_end))

        return AtmosphereProfile(lat, lon, jd, track=(self.groundPoint(self.t_vis_beg), \
            self.groundPoint(self.t_vis_end)))



    def ballisticCoeffAt(self, t):
        """ Ballistic coefficient K at the given time from the entry (m^2/kg). """

        ballistic_coeff = self.ballistic_coeff*(self.coeff_change if t >= self.t_change else 1.0)

        if self.t_ramp is not None:
            frac = np.clip((t - self.t_ramp[0])/(self.t_ramp[1] - self.t_ramp[0]), 0.0, 1.0)
            ballistic_coeff *= 1.0 + frac*(self.coeff_end - 1.0)

        return ballistic_coeff



    def propagate(self, t_max=8000.0):
        """ Integrate the motion from the entry interface.

        Keyword arguments:
            t_max: [float] Longest time to integrate (s), more than a revolution, as a decaying satellite can
                stay below the entry interface for one. 8000 by default.

        Return:
            [OdeSolution] Dense solution of the state (km, km/s) as a function of the time from the entry (s).
        """

        # Time of the entry since the Julian date of the air density profile (s)
        atmosphere_dt = (self.jd_entry - self.atmosphere.jd)*86400.0

        def _derivative(t, y):
            return np.concatenate([y[3:], totalAcceleration(y[:3], y[3:], \
                ballistic_coeff=self.ballisticCoeffAt(t), atmosphere=self.atmosphere, dt=t + atmosphere_dt)])

        def _end(t, y):
            v_rel = y[3:] - OMEGA_EARTH*np.array([-y[1], y[0], 0.0])
            return min(geodeticHeight(y[:3]) - 15.0, np.linalg.norm(v_rel) - 1.0)

        _end.terminal = True

        result = scipy.integrate.solve_ivp(_derivative, (0.0, t_max), np.concatenate([self.pos_entry, \
            self.vel_entry]), method='DOP853', rtol=1e-11, atol=1e-11, dense_output=True, events=_end)

        self.t_last = result.t[-1]

        return result.sol



    def stateAtEntryTime(self, t):
        """ State at the given time from the entry (s): position (km) and velocity (km/s), shape (N, 3). """

        states = self.solution(np.atleast_1d(t))

        return states[:3].T, states[3:].T



    def findVisiblePart(self):
        """ Find the visible part of the trajectory, between the visible height and the end conditions. """

        times = np.arange(0.0, self.t_last, 0.1)
        pos, vel = self.stateAtEntryTime(times)
        heights = geodeticHeight(pos)
        v_air = OMEGA_EARTH*np.column_stack([-pos[:, 1], pos[:, 0], np.zeros(len(pos))])
        speeds = np.linalg.norm(vel - v_air, axis=1)

        below = np.where(heights <= self.visible_beg_ht)[0]
        if not len(below):
            self.t_vis_beg = self.t_vis_end = None
            return

        self.t_vis_beg = times[below[0]]

        ended = np.where((times > self.t_vis_beg) & ((heights < VISIBLE_END_HT) \
            | (speeds < VISIBLE_END_SPEED)))[0]
        t_end = times[ended[0]] if len(ended) else times[-1]
        self.t_vis_end = min(t_end, self.t_vis_beg + self.max_duration)



    def eciAtTime(self, time_arr):
        """ ECI coordinates (m) at times relative to the beginning of the visible part (s), as the synthetic
            observers of SyntheticTrajectory expect.
        """

        pos, _ = self.stateAtEntryTime(np.atleast_1d(time_arr) + self.t_vis_beg)

        return 1000.0*pos



    def jdVisibleBeg(self):
        """ Julian date of the beginning of the visible part. """

        return self.jd_entry + self.t_vis_beg/86400.0



def placeStations(reentry, n_stations, rng):
    """ Place stations along the visible part of a re-entry, on both sides of the ground track, and find the
        part each one sees.

    Arguments:
        reentry: [GeocentricReentry] The object.
        n_stations: [int] Number of stations.
        rng: [Generator] Random number generator.

    Return:
        [list] Stations in the form of SyntheticTrajectory.STATIONS: ID, latitude (deg), longitude (deg),
            elevation (m), and the beginning and end of the seen part as fractions of the visible duration.
            Only stations which see at least 2 s are kept.
    """

    duration = reentry.t_vis_end - reentry.t_vis_beg
    times = np.linspace(0.0, duration, 200)
    pos = reentry.eciAtTime(times)/1000.0
    jds = reentry.jdVisibleBeg() + times/86400.0

    stations = []
    for k in range(n_stations):

        # Ground point under the track, and the direction across the track on the ground
        frac = np.clip((k + 0.5)/n_stations + rng.uniform(-0.1, 0.1), 0.02, 0.98)
        i = int(frac*(len(times) - 1))
        lat, lon, _ = cartesian2Geo(jds[i], *(1000.0*pos[i]))
        i_next = min(i + 1, len(times) - 1)
        lat_n, lon_n, _ = cartesian2Geo(jds[i_next], *(1000.0*pos[i_next]))
        heading = np.arctan2(np.cos(lat)*(lon_n - lon), lat_n - lat)
        across = heading + np.pi/2*(1 if k%2 == 0 else -1)
        dist = rng.uniform(40.0, 150.0)/6371.0
        stat_lat = np.arcsin(np.sin(lat)*np.cos(dist) + np.cos(lat)*np.sin(dist)*np.cos(across))
        stat_lon = lon + np.arctan2(np.sin(across)*np.sin(dist)*np.cos(lat), \
            np.cos(dist) - np.sin(lat)*np.sin(stat_lat))

        # Directions of the track points from the station
        visible = np.zeros(len(times), dtype=bool)
        for j in range(len(times)):
            stat_pos = np.array(geo2Cartesian(stat_lat, stat_lon, 300.0, jds[j]))/1000.0
            diff = pos[j] - stat_pos
            dist_km = np.linalg.norm(diff)
            elev = np.degrees(np.arcsin(np.dot(diff, stat_pos/np.linalg.norm(stat_pos))/dist_km))
            visible[j] = (elev > STATION_MIN_ELEV) and (dist_km < STATION_MAX_RANGE)

        if not np.any(visible):
            continue

        seen = np.where(visible)[0]
        frac_beg, frac_end = seen[0]/(len(times) - 1), seen[-1]/(len(times) - 1)

        # Cut a random part off the ends, as a camera does not always see the whole track
        cut = rng.uniform(0.0, 0.15, 2)*(frac_end - frac_beg)
        frac_beg, frac_end = frac_beg + cut[0], frac_end - cut[1]

        if (frac_end - frac_beg)*duration >= 2.0:
            stations.append(('S{:d}'.format(k + 1), float(np.degrees(stat_lat)), \
                float(np.degrees(stat_lon)), 300.0, float(frac_beg), float(frac_end)))

    return stations



def stationsAlongTrack(reentry, parts, dist=120.0):
    """ Place one station by each given part of the visible track, at a distance across the track, as for a
        long pass whose parts are seen by different stations.

    Arguments:
        reentry: [GeocentricReentry] The object.
        parts: [list] Beginning and end of the part each station sees, as fractions of the visible duration.

    Keyword arguments:
        dist: [float] Distance of the stations from the ground track (km), alternately on both sides. 120 by
            default.

    Return:
        [list] Stations in the form of placeStations(): ID, latitude (deg), longitude (deg), elevation (m),
            and the beginning and end of the seen part.
    """

    duration = reentry.t_vis_end - reentry.t_vis_beg

    stations = []
    for k, (frac_beg, frac_end) in enumerate(parts):

        # Ground point under the middle of the part and the direction of the track there
        t_mid = 0.5*(frac_beg + frac_end)*duration
        pos = reentry.eciAtTime([t_mid, t_mid + 1.0])
        jd = reentry.jdVisibleBeg() + t_mid/86400.0
        lat, lon, _ = cartesian2Geo(jd, *pos[0])
        lat_n, lon_n, _ = cartesian2Geo(jd + 1.0/86400.0, *pos[1])
        heading = np.arctan2(np.cos(lat)*(lon_n - lon), lat_n - lat)

        # Move across the track on the great circle
        across = heading + np.pi/2*(1 if k%2 == 0 else -1)
        ang = dist/6371.0
        stat_lat = np.arcsin(np.sin(lat)*np.cos(ang) + np.cos(lat)*np.sin(ang)*np.cos(across))
        stat_lon = lon + np.arctan2(np.sin(across)*np.sin(ang)*np.cos(lat), \
            np.cos(ang) - np.sin(lat)*np.sin(stat_lat))

        stations.append(('XA{:04d}'.format(k + 1), float(np.degrees(stat_lat)), float(np.degrees(stat_lon)), \
            300.0, float(frac_beg), float(frac_end)))

    return stations



def writeRMSNights(reentry, stations, data_dir, noise=MEAS_NOISE, seed=0, frame_step=4, fps=25.0):
    """ Write the observations of an object as RMS night folders, which the correlator reads: for each
        station a folder <ID>/<ID>_YYYYMMDD_HHMMSS_000000/ with an FTPdetectinfo file and the recalibrated
        platepars. The seen part is cut into FF files of 256 frames, continuous across their boundaries, so
        the reader joins them into one observation as for a long fireball.

    Arguments:
        reentry: [GeocentricReentry] The object.
        stations: [list] Stations as given by placeStations() or stationsAlongTrack().
        data_dir: [str] Data folder of the correlator.

    Keyword arguments:
        noise: [float] Noise of the measured directions (arcsec). MEAS_NOISE by default.
        seed: [int] Seed of the noise. 0 by default.
        frame_step: [int] Every this many frames are measured. 4 by default.
        fps: [float] Frame rate. 25 by default.

    Return:
        [list] Paths to the written night folders.
    """

    rng = np.random.default_rng(seed)
    duration = reentry.t_vis_end - reentry.t_vis_beg
    jd_vis_beg = reentry.jdVisibleBeg()
    ff_len = 256/fps

    # The night begins on a whole second an hour before the object
    night_dt = jd2Date(jd_vis_beg - 1.0/24, dt_obj=True, tzinfo=datetime.timezone.utc).replace(microsecond=0)
    jd_night = datetime2JD(night_dt)

    night_paths = []
    for code, lat, lon, elev, frac_beg, frac_end in stations:

        lat_r, lon_r = np.radians(lat), np.radians(lon)

        # The seen part in seconds from the beginning of the night
        t_vis_night = (jd_vis_beg - jd_night)*86400.0
        t_beg, t_end = t_vis_night + frac_beg*duration, t_vis_night + frac_end*duration

        ff_blocks = []
        for ff_index in range(int(t_beg//ff_len), int(t_end//ff_len) + 1):

            frames = np.arange(2, 256, frame_step)
            times = ff_index*ff_len + frames/fps
            sel = (times >= t_beg) & (times <= t_end)

            # A part of an FF file with fewer than 3 points is not detected
            if np.count_nonzero(sel) < 3:
                continue

            frames, times = frames[sel], times[sel]
            jds = jd_night + times/86400.0

            # Directions from the station, of date, with noise, and in J2000 as RMS gives them
            pos = reentry.eciAtTime((jds - jd_vis_beg)*86400.0)
            points = []
            for frame, jd, obj_pos in zip(frames, jds, pos):

                stat_pos = np.array(geo2Cartesian(lat_r, lon_r, elev, jd))
                ra, dec = eci2RaDec(obj_pos - stat_pos)
                dec += np.radians(rng.normal(0.0, noise)/3600.0)
                ra += np.radians(rng.normal(0.0, noise)/3600.0)/np.cos(dec)
                azim, alt = raDec2AltAz(ra, dec, jd, lat_r, lon_r)
                ra_j2000, dec_j2000 = equatorialCoordDateToJ2000(jd, ra, dec)
                points.append((frame, np.degrees(ra_j2000)%360, np.degrees(dec_j2000), np.degrees(azim), \
                    np.degrees(alt)))

            ff_dt = night_dt + datetime.timedelta(seconds=ff_index*ff_len)
            ff_name = "FF_{:s}_{:s}_{:03d}_{:07d}.fits".format(code, ff_dt.strftime("%Y%m%d_%H%M%S"), \
                ff_dt.microsecond//1000, 256*ff_index)
            ff_blocks.append((ff_name, ff_dt, points))

        if not ff_blocks:
            continue

        night_name = "{:s}_{:s}_000000".format(code, night_dt.strftime("%Y%m%d_%H%M%S"))
        night_path = os.path.join(data_dir, code, night_name)
        os.makedirs(night_path, exist_ok=True)

        # The FTPdetectinfo file, one meteor for each FF file
        lines = ["Meteor Count = {:06d}".format(len(ff_blocks)), "-"*53, \
            "Processed with WMPL synthetic data", "-"*53, "FF  folder = " + night_name, \
            "CAL folder = " + night_name, "-"*53, "FF  file processed", "CAL file processed", \
            "Cam# Meteor# #Segments fps hnr mle bin Pix/fm Rho Phi", \
            "Per segment:  Frame# Col Row RA Dec Azim Elev Inten Mag Bcknd SNR NSatPx"]
        for ff_name, _, points in ff_blocks:
            lines += ["-"*55, ff_name, "Recalibrated with WMPL synthetic data", \
                "{:s} 0001 {:04d} {:07.2f} 000.0 000.0  00.0   1.0 0000.0 0000.0".format(code, len(points), \
                fps)]
            for frame, ra, dec, azim, alt in points:
                lines.append("{:09.4f} 0640.00 0360.00 {:10.6f} {:+10.6f} {:10.6f} {:+10.6f} 000001000 " \
                    "+00.00 000100 10.00 000000".format(frame, ra, dec, azim, alt))

        with open(os.path.join(night_path, "FTPdetectinfo_{:s}.txt".format(night_name)), 'w') as f:
            f.write("\n".join(lines) + "\n")

        # The recalibrated platepars, pointing at the middle of the seen part
        _, _, points_mid = ff_blocks[len(ff_blocks)//2]
        _, ra_mid, dec_mid, azim_mid, alt_mid = points_mid[len(points_mid)//2]
        platepars = {}
        for ff_name, ff_dt, _ in ff_blocks:
            platepars[ff_name] = {'station_code': code, 'lat': lat, 'lon': lon, 'elev': elev, \
                'JD': datetime2JD(ff_dt), 'RA_d': ra_mid, 'dec_d': dec_mid, 'az_centre': azim_mid, \
                'alt_centre': alt_mid, 'fov_h': 88.0, 'fov_v': 47.0, 'X_res': 1280, 'Y_res': 720, \
                'F_scale': 15.0, 'pos_angle_ref': 0.0, 'rotation_from_horiz': 0.0, 'auto_recalibrated': True}

        with open(os.path.join(night_path, "platepars_all_recalibrated.json"), 'w') as f:
            json.dump(platepars, f)

        night_paths.append(night_path)

    return night_paths



def observeReentry(reentry, n_stations, seed, noise=MEAS_NOISE, clock_sigma=0.05, step=None, \
    fit_straight_timing=True):
    """ Observe a re-entry from synthetic stations and make a trajectory object with the observations.

    Arguments:
        reentry: [GeocentricReentry] The object.
        n_stations: [int] Number of stations placed along the track.
        seed: [int] Seed of the random numbers.

    Keyword arguments:
        noise: [float] Noise of the measured directions (arcsec). MEAS_NOISE by default.
        clock_sigma: [float] Standard deviation of the clock offsets of the stations other than the first one
            (s). 0.05 by default.
        step: [float] Time between the points of a station (s), as of timelapse data. None by default, in
            which case video at 25 fps is taken, at a lower rate for long tracks.
        fit_straight_timing: [bool] Let the straight-line solver fit the timing offsets of the stations. True
            by default.

    Return:
        (traj, stations, clock_offsets): The unsolved Trajectory object, or None if fewer than two stations
            see the object, the stations, and the seconds by which the clock of each station is ahead.
    """

    rng = np.random.default_rng(seed)
    stations = placeStations(reentry, n_stations, rng)
    if len(stations) < 2:
        return None, stations, {}

    # Lower the frame rate of long tracks to keep the number of points manageable
    duration = reentry.t_vis_end - reentry.t_vis_beg
    fps = min(25.0, MAX_STATION_POINTS/duration)
    if step is not None:
        fps = 1.0/step

    clock_offsets = {stat[0]: (rng.normal(0.0, clock_sigma) if i > 0 else 0.0) \
        for i, stat in enumerate(stations)}

    traj = observeMeteor(reentry, noise=noise, fps=fps, seed=seed, stations=stations, \
        clock_offsets=clock_offsets, jdt_ref=reentry.jdVisibleBeg(), gravity_correction=True, \
        drag_fit_timing=True, pre_atm_correction=True, estimate_timing_vel=fit_straight_timing)

    return traj, stations, clock_offsets



def speedAtHeight(pos, vel, height):
    """ Speed at another height on the same orbit, from the conservation of energy without drag.

    Arguments:
        pos: [ndarray] Position (km).
        vel: [ndarray] Velocity (km/s).
        height: [float] Height (km).

    Return:
        [float] Speed at the given height (km/s).
    """

    r = np.linalg.norm(pos)
    r_target = r + height - float(geodeticHeight(pos))

    return np.sqrt(np.linalg.norm(vel)**2 + 2*GM_EARTH*(1.0/r_target - 1.0/r))



def elementErrors(elem, truth):
    """ Differences of the speed and of the orbital elements from the true ones.

    Arguments:
        elem: [dict] Elements from geocentricElements(), with the speed at the entry interface.
        truth: [dict] True elements.

    Return:
        [dict] Differences of the speed (m/s), perigee and apogee heights (km), inclination and node (deg),
            and period (min).
    """

    def _diff(key):
        if (elem.get(key) is None) or (truth.get(key) is None):
            return None
        return elem[key] - truth[key]

    node_diff = (elem['node'] - truth['node'] + 180.0)%360.0 - 180.0

    return {'dv': 1000.0*(elem['speed'] - truth['speed']), 'perigee_ht': _diff('perigee_ht'), \
        'apogee_ht': _diff('apogee_ht'), 'i': _diff('i'), 'node': node_diff, 'period': _diff('period')}



def solveStraight(traj):
    """ Method a): the straight-line solver with the drag-coupled timing fit and its pre-atmosphere
        correction.

    Arguments:
        traj: [Trajectory object] Unsolved trajectory.

    Return:
        [dict] Elements at the beginning of the track with the speed taken to the entry interface, the RMS of
            the line-of-sight residuals (arcsec) and the runtime (s).
    """

    t_start = time.time()
    traj.run()

    speed = (traj.v_init + traj.dv_pre_atm)/1000.0
    pos = traj.state_vect_mini/1000.0
    vel = -speed*traj.radiant_eci_mini

    elem = geocentricElements(pos, vel)
    elem['speed'] = speedAtHeight(pos, vel, ENTRY_INTERFACE_HT)
    elem['dv_pre_atm'] = traj.dv_pre_atm
    elem['res_rms'] = float(np.degrees(np.sqrt(np.mean([obs.ang_res_std**2 for obs in traj.observations \
        if not obs.ignore_station])))*3600)
    elem['runtime'] = time.time() - t_start
    elem['init'] = (pos, -traj.v_init/1000.0*traj.radiant_eci_mini)

    return elem



def solveCurved(measurements, atmosphere, init_pos, init_vel, n_coeff, ablation=False):
    """ Methods b) and c): the fit of the propagated path, extrapolated back to the entry interface.

    Arguments:
        measurements: [GeocentricMeasurements] Measurements of the stations.
        atmosphere: [AtmosphereProfile] Air density profile of the fit.
        init_pos: [ndarray] Initial position at the earliest measurement (km).
        init_vel: [ndarray] Initial velocity (km/s).
        n_coeff: [int] Number of values of the ballistic coefficient.

    Keyword arguments:
        ablation: [bool] Fit a ballistic coefficient which changes by ablation. False by default.

    Return:
        [dict] Elements and speed at the entry interface, fitted ballistic coefficients (m^2/kg), RMS of the
            residuals (arcsec), Bayesian information criterion and runtime (s), or None if the fitted path
            does not reach the entry interface.
    """

    fit = GeocentricFit(measurements, atmosphere, n_coeff=n_coeff, ablation=ablation).fit(init_pos, init_vel)
    entry = fit.entryState()
    if entry is None:
        return None

    _, pos, vel = entry
    elem = geocentricElements(pos, vel)
    elem['coeffs'] = [float(k) for k in fit.unpack(fit.params)[2]]
    elem['bic'] = float(fit.bic())
    elem['res_rms'] = float(np.degrees(np.sqrt(np.mean(fit.stationResidualsRMS(fit.params)**2)))*3600)
    elem['runtime'] = fit.runtime
    elem['n_evaluations'] = fit.n_evaluations
    elem['t_switch'] = fit.switchTime(fit.params)

    return elem



def runCase(case):
    """ Simulate one re-entry and solve it with all methods.

    Arguments:
        case: [dict] Parameters of the case: speed (km/s), gamma (deg), ballistic coefficient K
            'ballistic_coeff' (m^2/kg), 'coeff_change' or 'coeff_end', n_stations and seed.

    Return:
        [dict] The case, the true elements and the errors of each method, or a reason why it was skipped.
    """

    rng = np.random.default_rng(case['seed'])
    lat, lon, azim = rng.uniform(-50.0, 50.0), rng.uniform(-180.0, 180.0), rng.uniform(0.0, 360.0)

    reentry = GeocentricReentry(lat, lon, azim, case['gamma'], case['speed'], case['ballistic_coeff'], \
        coeff_change=case.get('coeff_change'), coeff_end=case.get('coeff_end'), density_along_track=True)

    out = dict(case)
    if reentry.t_vis_beg is None:
        out['skipped'] = "does not descend below {:.0f} km".format(VISIBLE_BEG_HT)
        return out

    out['duration'] = reentry.t_vis_end - reentry.t_vis_beg
    pos_beg, _ = reentry.stateAtEntryTime(reentry.t_vis_beg)
    pos_end, _ = reentry.stateAtEntryTime(reentry.t_vis_end)
    out['length'] = float(np.linalg.norm(pos_end[0] - pos_beg[0]))
    out['end_ht'] = float(geodeticHeight(pos_end[0]))

    traj, stations, _ = observeReentry(reentry, case['n_stations'], case['seed'])
    if traj is None:
        out['skipped'] = "fewer than two stations see it"
        return out

    out['n_seen'] = len(stations)

    truth = geocentricElements(reentry.pos_entry, reentry.vel_entry)

    measurements = GeocentricMeasurements(copy.deepcopy(traj))

    # The curved fits b to d use one profile at the middle of the observed track, while the true density also
    #   changes along the track
    pos_mid = reentry.eciAtTime(0.5*out['duration'])[0]
    jd_mid = reentry.jdVisibleBeg() + 0.5*out['duration']/86400.0
    lat_mid, lon_mid, _ = cartesian2Geo(jd_mid, *pos_mid)
    atmosphere = AtmosphereProfile(lat_mid, lon_mid, jd_mid)

    try:
        straight = solveStraight(traj)
        out['a'] = elementErrors(straight, truth)
        out['a']['res_rms'] = straight['res_rms']
        out['a']['runtime'] = straight['runtime']
        out['a']['dv_pre_atm'] = straight['dv_pre_atm']
        init_pos, init_vel = straight['init']
    except Exception as e:
        out['a'] = {'error': repr(e)}
        out['skipped'] = "straight-line solver failed, no initial state for the curved fit"
        return out

    for name, n_coeff, ablation in [('b', 1, False), ('c', 2, False), ('d', 1, True)]:
        try:
            curved = solveCurved(measurements, atmosphere, init_pos, init_vel, n_coeff, ablation=ablation)
            if curved is None:
                out[name] = {'error': "the fitted path does not reach the entry interface"}
                continue
            out[name] = elementErrors(curved, truth)
            for key in ['coeffs', 'res_rms', 'bic', 'runtime', 'n_evaluations', 't_switch']:
                out[name][key] = curved[key]
        except Exception as e:
            out[name] = {'error': repr(e)}

    # The full solver, from the solved straight line
    try:
        geo_traj = GeocentricTrajectory(traj, mc_runs=0, find_apogee=False, verbose=False).run()
        out['solver'] = elementErrors(geo_traj.nominal['entry'], truth)
        out['solver']['res_rms'] = float(np.degrees(np.sqrt(np.mean(geo_traj.fit.stationResidualsRMS( \
            geo_traj.fit.params)**2)))*3600)
        out['solver']['runtime'] = geo_traj.runtime
        out['solver']['model'] = geo_traj.model
    except Exception as e:
        out['solver'] = {'error': repr(e)}

    # Choose the curved model with the lowest Bayesian information criterion
    fitted = [name for name in ['b', 'd', 'c'] if 'error' not in out[name]]
    if fitted:
        chosen = min(fitted, key=lambda name: out[name]['bic'])
        out['auto'] = dict(out[chosen])
        out['auto']['model'] = chosen

    return out



def decayEntryState(lat, lon, azim, apogee_ht, perigee_ht, ballistic_coeff, jd_apogee=JD_ENTRY, \
    visible_beg_ht=VISIBLE_BEG_HT):
    """ Propagate a satellite from the apogee of an orbit which decays into the atmosphere, until it is below
        the height at which it becomes visible, and find the last crossing of the entry interface before it.

    Arguments:
        lat: [float] Latitude of the apogee (deg).
        lon: [float] Longitude of the apogee (deg).
        azim: [float] Azimuth of the direction of motion at the apogee, +E of due N (deg).
        apogee_ht: [float] Height of the apogee (km).
        perigee_ht: [float] Height of the perigee of the orbit without drag (km).
        ballistic_coeff: [float] Ballistic coefficient K (m^2/kg).

    Keyword arguments:
        jd_apogee: [float] Julian date of the apogee. JD_ENTRY by default.
        visible_beg_ht: [float] Height at which the object becomes visible (km). VISIBLE_BEG_HT by default.

    Return:
        [dict] The latitude, longitude (deg), azimuth (deg), angle below the horizontal (deg), speed (km/s)
            and Julian date 'lat', 'lon', 'azim', 'gamma', 'speed', 'jd' at the entry interface, the elements
            of the orbit at the apogee 'apogee', the last apogee before the entry interface
            'previous_apogee' (from geocentricElements()) and its height 'previous_apogee_ht' (km), or None
            if the object does not descend to the visible height within DECAY_MAX_TIME.
    """

    lat_r, lon_r = np.radians(lat), np.radians(lon)
    pos = np.array(geo2Cartesian(lat_r, lon_r, 1000.0*apogee_ht, jd_apogee))/1000.0

    # Horizontal velocity at the apogee from the vis-viva equation
    r_a = np.linalg.norm(pos)
    r_p = r_a - apogee_ht + perigee_ht
    speed = np.sqrt(GM_EARTH*(2.0/r_a - 2.0/(r_a + r_p)))
    up = pos/r_a
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    azim_r = np.radians(azim)
    vel = speed*(np.sin(azim_r)*east + np.cos(azim_r)*north)

    atmosphere = AtmosphereProfile(lat_r, lon_r, jd_apogee)

    def _derivative(t, y):
        return np.concatenate([y[3:], totalAcceleration(y[:3], y[3:], ballistic_coeff=ballistic_coeff, \
            atmosphere=atmosphere)])

    def _visible(t, y):
        return geodeticHeight(y[:3]) - visible_beg_ht

    _visible.terminal = True
    _visible.direction = -1

    result = scipy.integrate.solve_ivp(_derivative, (0.0, DECAY_MAX_TIME), np.concatenate([pos, vel]), \
        method='DOP853', rtol=1e-10, atol=1e-10, dense_output=True, events=_visible)
    if not len(result.t_events[0]):
        return None

    # The last crossing of the entry interface on the way down, and the last apogee before it
    t_vis = result.t_events[0][0]
    times = np.arange(0.0, t_vis, 1.0)
    states = result.sol(times)
    heights = geodeticHeight(states[:3].T)
    down = np.where((heights[:-1] > ENTRY_INTERFACE_HT) & (heights[1:] <= ENTRY_INTERFACE_HT))[0]
    t_entry = scipy.optimize.brentq(lambda t: geodeticHeight(result.sol(t)[:3]) - ENTRY_INTERFACE_HT, \
        times[down[-1]], times[down[-1] + 1])

    radial = np.sum(states[:3]*states[3:], axis=0)
    apogees = np.where((radial[:-1] > 0) & (radial[1:] <= 0) & (times[1:] < t_entry))[0]
    t_apogee = times[apogees[-1]] if len(apogees) else 0.0

    pos_entry, vel_entry = result.sol(t_entry)[:3], result.sol(t_entry)[3:]
    jd_entry = jd_apogee + t_entry/86400.0
    lat_e, lon_e, _ = cartesian2Geo(jd_entry, *(1000.0*pos_entry))

    # Angles of the motion at the entry interface from the radial direction, as GeocentricReentry takes them
    up = pos_entry/np.linalg.norm(pos_entry)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    speed_entry = np.linalg.norm(vel_entry)
    gamma = np.degrees(np.arcsin(-np.dot(vel_entry, up)/speed_entry))
    azim_e = np.degrees(np.arctan2(np.dot(vel_entry, east), np.dot(vel_entry, north)))%360

    state_apogee = result.sol(t_apogee)

    return {'lat': float(np.degrees(lat_e)), 'lon': float(np.degrees(lon_e)), 'azim': float(azim_e), \
        'gamma': float(gamma), 'speed': float(speed_entry), 'jd': float(jd_entry), \
        'apogee': geocentricElements(pos, vel), \
        'previous_apogee': geocentricElements(state_apogee[:3], state_apogee[3:]), \
        'previous_apogee_ht': float(geodeticHeight(state_apogee[:3])), 'decay_time': float(t_entry)}



def decayCaseGrid():
    """ Grid of realistic decays of satellites, observed as timelapse data.

    Return:
        [list] Cases for makeDecay(): apogee and perigee heights (km), ballistic coefficient (m^2/kg),
            visible height (km), number of stations and seed.
    """

    cases = []
    seed = 101
    for (apogee_ht, perigee_ht), ballistic_coeff in itertools.product(DECAY_ORBITS, DECAY_COEFFS):
        for visible_beg_ht in DECAY_VISIBLE_HTS:
            cases.append({'apogee_ht': apogee_ht, 'perigee_ht': perigee_ht, \
                'ballistic_coeff': ballistic_coeff, 'visible_beg_ht': visible_beg_ht, \
                'n_stations': 3 + seed%4, 'seed': seed})
            seed += 1

    return cases



def makeDecay(case):
    """ Simulate a realistic decay of a satellite and observe it with timelapse data.

    Arguments:
        case: [dict] A case of decayCaseGrid().

    Return:
        (reentry, traj, stations, clock_offsets, entry): The GeocentricReentry from the entry interface,
            the unsolved Trajectory object (None if fewer than two stations see it), the stations, the clock
            offsets (s) and the state of decayEntryState(), or None if the object does not decay.
    """

    rng = np.random.default_rng(case['seed'])
    lat, lon, azim = rng.uniform(-50.0, 50.0), rng.uniform(-180.0, 180.0), rng.uniform(0.0, 360.0)

    entry = decayEntryState(lat, lon, azim, case['apogee_ht'], case['perigee_ht'], case['ballistic_coeff'], \
        visible_beg_ht=case['visible_beg_ht'])
    if entry is None:
        return None

    reentry = GeocentricReentry(entry['lat'], entry['lon'], entry['azim'], entry['gamma'], entry['speed'], \
        case['ballistic_coeff'], jd_entry=entry['jd'], density_along_track=True, \
        visible_beg_ht=case['visible_beg_ht'], max_duration=DECAY_MAX_DURATION)
    if reentry.t_vis_beg is None:
        return None

    traj, stations, clock_offsets = observeReentry(reentry, case['n_stations'], case['seed'], \
        noise=TIMELAPSE_NOISE, clock_sigma=TIMELAPSE_CLOCK_SIGMA, step=TIMELAPSE_STEP, \
        fit_straight_timing=False)

    return reentry, traj, stations, clock_offsets, entry



def propagatorFit(jd_ref):
    """ A stand-in for a fit, whose propagator has the tides of the Moon and the Sun and no drag, for the
        functions which propagate a fitted path back from the entry interface.

    Arguments:
        jd_ref: [float] Julian date of the time 0.

    Return:
        [SimpleNamespace] The stand-in, with the attributes of a fit which the backward propagations use.
    """

    return types.SimpleNamespace(measurements=types.SimpleNamespace(jd_ref=jd_ref), params=None, j4=True, \
        propagator=lambda params, third_bodies=False: GeocentricPropagator(third_bodies=third_bodies, \
        jd_ref=jd_ref))



def entryOnOrbit(apogee_ht, perigee_ht, jd=JD_ENTRY):
    """ The state at the entry interface on the way down of an orbit with the given apogee and perigee heights
        above a sphere of the mean radius of the Earth, in the plane of the equator.

    Arguments:
        apogee_ht: [float] Height of the apogee (km).
        perigee_ht: [float] Height of the perigee (km), below the entry interface.

    Keyword arguments:
        jd: [float] Julian date, for the height of the entry interface above the ellipsoid. JD_ENTRY by
            default.

    Return:
        (pos, vel): [ndarray] Position (km) and velocity (km/s).
    """

    r_a, r_p = R_MEAN_EARTH + apogee_ht, R_MEAN_EARTH + perigee_ht
    a = 0.5*(r_a + r_p)
    e = (r_a - r_p)/(r_a + r_p)
    p = a*(1 - e**2)

    # The point at the height of the entry interface before the perigee
    r = np.linalg.norm(geo2Cartesian(0.0, 0.0, 1000.0*ENTRY_INTERFACE_HT, jd))/1000.0
    true_anomaly = -np.arccos((p/r - 1)/e)

    pos = r*np.array([np.cos(true_anomaly), np.sin(true_anomaly), 0.0])
    radial = np.sqrt(GM_EARTH/p)*e*np.sin(true_anomaly)
    transverse = np.sqrt(GM_EARTH/p)*(1 + e*np.cos(true_anomaly))
    vel = radial*pos/r + transverse*np.array([-np.sin(true_anomaly), np.cos(true_anomaly), 0.0])

    return pos, vel



def moonState(jd):
    """ Position and velocity of the Moon relative to the Earth, by differences of its positions one second
        apart.

    Arguments:
        jd: [float] Julian date.

    Return:
        (pos, vel): [ndarray] Position (km) and velocity (km/s).
    """

    moon, _ = thirdBodyPositions([jd - 1.0/86400, jd, jd + 1.0/86400])

    return moon[1], (moon[2] - moon[0])/2.0



def captureEntryState(rng, apogee_dist=CAPTURE_APOGEE_DIST, perigee_ht=CAPTURE_PERIGEE_HT, \
    jd_perigee=JD_ENTRY - CAPTURE_DAYS_BEFORE, max_tries=CAPTURE_MAX_TRIES):
    """ A natural object temporarily captured by the Earth, whose orbit reaches far into the Hill sphere: it
        passes a perigee above the atmosphere, and over the next revolution the tides of the Sun and the Moon
        lower the perigee so that the object enters the atmosphere at the next perigee. The orientation of the
        orbit is drawn until this happens.

    Arguments:
        rng: [Generator] Random number generator.

    Keyword arguments:
        apogee_dist: [float] Distance of the apogee from the centre of the Earth (km). CAPTURE_APOGEE_DIST by
            default.
        perigee_ht: [float] Height of the perigee of the previous revolution (km). CAPTURE_PERIGEE_HT by
            default.
        jd_perigee: [float] Julian date of the previous perigee. JD_ENTRY - CAPTURE_DAYS_BEFORE by default.
        max_tries: [int] Number of orientations to try. CAPTURE_MAX_TRIES by default.

    Return:
        [dict] The latitude, longitude (deg), azimuth (deg), angle below the horizontal (deg), speed (km/s)
            and Julian date 'lat', 'lon', 'azim', 'gamma', 'speed', 'jd' at the entry interface, and the
            elements at the previous perigee 'perigee', or None if no orientation enters the atmosphere.
    """

    r_p = R_MEAN_EARTH + perigee_ht
    speed = np.sqrt(GM_EARTH*(2.0/r_p - 2.0/(apogee_dist + r_p)))
    period = 2*np.pi*np.sqrt((0.5*(apogee_dist + r_p))**3/GM_EARTH)
    prop = GeocentricPropagator(third_bodies=True, jd_ref=jd_perigee)

    for _ in range(max_tries):

        # A random direction of the perigee and of the motion perpendicular to it
        pos = rng.normal(size=3)
        pos *= r_p/np.linalg.norm(pos)
        side = np.cross(pos, rng.normal(size=3))
        vel = speed*side/np.linalg.norm(side)

        # Follow the revolution with a coarse step past the apogee, then find the crossing of the entry
        #   interface from the last stored state before the next perigee
        times = np.arange(0.0, 1.3*period, 3600.0)
        positions, velocities = prop.statesAtTimes(pos, vel, 0.0, times, step=3600.0)
        heights = np.atleast_1d(geodeticHeight(positions))
        low = np.where((heights < 20000.0) & (times > 0.5*period))[0]
        if not len(low):
            continue

        k = max(low[0] - 1, 0)
        crossing = prop.heightCrossing(positions[k], velocities[k], times[k], ENTRY_INTERFACE_HT, \
            times[k] + 4*3600.0, step=1.0)
        if crossing is None:
            continue

        t_entry, pos_entry, vel_entry = crossing
        jd_entry = jd_perigee + t_entry/86400.0
        out = entryAngles(pos_entry, vel_entry, jd_entry)
        out['perigee'] = geocentricElements(pos, vel)

        return out

    return None



def ejectaEntryState(rng, jd_launch=JD_ENTRY - EJECTA_DAYS_BEFORE, excess_speed=EJECTA_EXCESS_SPEED, \
    max_tries=CAPTURE_MAX_TRIES):
    """ Lunar ejecta: an object launched from just above the surface of the Moon, which falls to the Earth.
        The speed far from the Moon cancels its motion around the Earth, and the direction of the excess
        speed is drawn until the object enters the atmosphere.

    Arguments:
        rng: [Generator] Random number generator.

    Keyword arguments:
        jd_launch: [float] Julian date of the launch. JD_ENTRY - EJECTA_DAYS_BEFORE by default.
        excess_speed: [float] Speed relative to the Moon far from it, toward the Earth (km/s).
            EJECTA_EXCESS_SPEED by default.
        max_tries: [int] Number of directions to try. CAPTURE_MAX_TRIES by default.

    Return:
        [dict] As captureEntryState(), with the state at the launch 'launch_pos' and 'launch_vel' (km, km/s),
            or None if no direction enters the atmosphere.
    """

    moon_pos, moon_vel = moonState(jd_launch)
    radial = moon_pos/np.linalg.norm(moon_pos)
    prop = GeocentricPropagator(third_bodies=True, jd_ref=jd_launch)

    for _ in range(max_tries):

        vel_inf = -moon_vel - excess_speed*radial + 0.1*rng.normal(size=3)
        launch_dir = vel_inf/np.linalg.norm(vel_inf)
        launch_speed = np.sqrt(np.dot(vel_inf, vel_inf) + 2*GM_MOON/(MOON_RADIUS + 60.0))
        pos = moon_pos + (MOON_RADIUS + 60.0)*launch_dir
        vel = moon_vel + launch_speed*launch_dir

        crossing = prop.heightCrossing(pos, vel, 0.0, ENTRY_INTERFACE_HT, 10*86400.0, step=60.0)
        if crossing is None:
            continue

        t_entry, pos_entry, vel_entry = crossing
        jd_entry = jd_launch + t_entry/86400.0
        out = entryAngles(pos_entry, vel_entry, jd_entry)
        if geocentricElements(pos_entry, vel_entry)['e'] >= 1:
            continue

        out['launch_pos'] = pos
        out['launch_vel'] = vel

        return out

    return None



def entryAngles(pos, vel, jd):
    """ The location and the angles of the motion of a state at the entry interface, as GeocentricReentry
        takes them.

    Arguments:
        pos: [ndarray] Position (km).
        vel: [ndarray] Inertial velocity (km/s).
        jd: [float] Julian date.

    Return:
        [dict] 'lat', 'lon', 'azim', 'gamma' (deg), 'speed' (km/s) and 'jd'.
    """

    lat, lon, _ = cartesian2Geo(jd, *(1000.0*pos))

    up = pos/np.linalg.norm(pos)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    speed = np.linalg.norm(vel)
    gamma = np.degrees(np.arcsin(-np.dot(vel, up)/speed))
    azim = np.degrees(np.arctan2(np.dot(vel, east), np.dot(vel, north)))%360

    return {'lat': float(np.degrees(lat)), 'lon': float(np.degrees(lon)), 'azim': float(azim), \
        'gamma': float(gamma), 'speed': float(speed), 'jd': float(jd)}



def interpretationCaseGrid():
    """ Cases of the interpretation of bound objects: natural captures from far in the Hill sphere, lunar
        ejecta, short meteors whose measured speed is below the escape speed, and objects on decaying high
        orbits seen at a perigee passage.

    Return:
        [list] Cases for makeInterpretationCase(), with the kind 'kind' ('capture', 'ejecta', 'meteor' or
            'decay'), the number of stations and the seed.
    """

    cases = []
    seed = 201
    for _ in range(4):
        cases.append({'kind': 'capture', 'n_stations': 3 + seed%3, 'seed': seed})
        seed += 1

    for _ in range(3):
        cases.append({'kind': 'ejecta', 'n_stations': 3 + seed%3, 'seed': seed})
        seed += 1

    for speed, gamma in itertools.product([10.4, 10.6, 10.8], [30.0, 60.0]):
        cases.append({'kind': 'meteor', 'speed': speed, 'gamma': gamma, 'ballistic_coeff': 0.02, \
            'n_stations': 3 + seed%3, 'seed': seed})
        seed += 1

    # A perigee passage of an object on a geostationary transfer orbit, before the apogee has decayed
    for ballistic_coeff in [0.01, 0.02]:
        cases.append({'kind': 'decay', 'apogee_ht': 36000.0, 'perigee_ht': 98.0, \
            'ballistic_coeff': ballistic_coeff, 'visible_beg_ht': 95.0, 'n_stations': 3 + seed%4, \
            'seed': seed})
        seed += 1

    return cases



def makeInterpretationCase(case):
    """ Simulate a case of interpretationCaseGrid() and observe it.

    Arguments:
        case: [dict] A case.

    Return:
        (reentry, traj, stations, clock_offsets, info): The GeocentricReentry from the entry interface, the
            unsolved Trajectory object (None if fewer than two stations see it), the stations, the clock
            offsets (s), and the state at the entry interface from captureEntryState(), ejectaEntryState()
            or decayEntryState() (None for a meteor), or None if the object does not enter.
    """

    if case['kind'] == 'decay':
        made = makeDecay(case)
        if made is None:
            return None
        return made

    rng = np.random.default_rng(case['seed'])
    info = None
    if case['kind'] == 'capture':
        info = captureEntryState(rng)
    elif case['kind'] == 'ejecta':
        info = ejectaEntryState(rng)

    if case['kind'] == 'meteor':
        lat, lon, azim = rng.uniform(-50.0, 50.0), rng.uniform(-180.0, 180.0), rng.uniform(0.0, 360.0)
        reentry = GeocentricReentry(lat, lon, azim, case['gamma'], case['speed'], case['ballistic_coeff'], \
            density_along_track=True)
    else:
        if info is None:
            return None
        reentry = GeocentricReentry(info['lat'], info['lon'], info['azim'], info['gamma'], info['speed'], \
            INTERPRETATION_COEFF, jd_entry=info['jd'], density_along_track=True)

    if reentry.t_vis_beg is None:
        return None

    traj, stations, clock_offsets = observeReentry(reentry, case['n_stations'], case['seed'])

    return reentry, traj, stations, clock_offsets, info



def caseGrid(quick=False):
    """ Grid of simulated re-entries.

    Keyword arguments:
        quick: [bool] A small grid for a quick check. False by default.

    Return:
        [list] Cases for runCase().
    """

    speeds = [7.6, 9.5, 10.8]
    gammas = [0.5, 3.0, 15.0, 30.0]
    coeffs = [0.05, 0.005, 0.0005]

    if quick:
        speeds, gammas, coeffs = [7.6], [3.0, 30.0], [0.005]

    cases = []
    seed = 1
    for speed, gamma, ballistic_coeff in itertools.product(speeds, gammas, coeffs):
        n_stations = 2 + seed%5
        cases.append({'speed': speed, 'gamma': gamma, 'ballistic_coeff': ballistic_coeff, \
            'n_stations': n_stations, 'seed': seed})
        seed += 1

    # Objects which fragment in the middle of the visible part, so the ballistic coefficient triples, and
    #   ablating objects whose ballistic coefficient grows to three times the initial one over the visible
    #   part
    if not quick:
        for speed, gamma, ballistic_coeff in itertools.product(speeds, [3.0, 15.0], coeffs):
            n_stations = 2 + seed%5
            cases.append({'speed': speed, 'gamma': gamma, 'ballistic_coeff': ballistic_coeff, \
                'coeff_change': 3.0, 'n_stations': n_stations, 'seed': seed})
            seed += 1

        for speed, gamma, ballistic_coeff in itertools.product(speeds, [3.0, 15.0], [0.05, 0.005]):
            n_stations = 2 + seed%5
            cases.append({'speed': speed, 'gamma': gamma, 'ballistic_coeff': ballistic_coeff, \
                'coeff_end': 3.0, 'n_stations': n_stations, 'seed': seed})
            seed += 1

    return cases



def summaryTable(results):
    """ Make a markdown table of the median and 90th percentile of the absolute errors of each method.

    Arguments:
        results: [list] Results of runCase().

    Return:
        [str] Markdown table.
    """

    keys = [('dv', "speed at 122 km (m/s)"), ('perigee_ht', "perigee height (km)"), \
        ('apogee_ht', "apogee height (km)"), ('i', "inclination (deg)"), ('node', "node (deg)"), \
        ('period', "period (min)"), ('runtime', "runtime (s)")]

    lines = ["| Quantity | a) straight line | b) curved, constant K | c) curved, two K values " \
        + "| d) curved, K changing along the track | auto (b, c or d by BIC) | solver |", \
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]

    for key, label in keys:
        cells = []
        for method in ['a', 'b', 'c', 'd', 'auto', 'solver']:
            values = [abs(res[method][key]) for res in results if (method in res) \
                and ('error' not in res[method]) and (res[method].get(key) is not None)]
            if values:
                cells.append("{:.3g} / {:.3g}".format(np.median(values), np.percentile(values, 90)))
            else:
                cells.append("-")
        lines.append("| {:s} | {:s} |".format(label, " | ".join(cells)))

    # Fraction of the curved fits which converged
    cells = ["-"]
    for method in ['b', 'c', 'd', 'auto', 'solver']:
        fits = [res[method] for res in results if method in res]
        n_conv = len([fit for fit in fits if ('error' not in fit) and (fit['res_rms'] < CONVERGED_RMS)])
        cells.append("{:d}/{:d}".format(n_conv, len(fits)))
    lines.append("| converged fits | {:s} |".format(" | ".join(cells)))

    return "\n".join(lines)



def breakdownTable(results, group_key, method_keys=('a', 'auto', 'solver')):
    """ Make a markdown table of the median absolute error of the speed at the entry interface and of the
        perigee height, per value of a parameter of the cases.

    Arguments:
        results: [list] Results of runCase().
        group_key: [str] Key of the case to group by, e.g. 'gamma'.

    Keyword arguments:
        method_keys: [tuple] Methods to show. The straight line, the automatic choice of the curved fits and
            the solver by default.

    Return:
        [str] Markdown table.
    """

    header = "| {:s} | N |".format(group_key) \
        + "".join([" {:s}) dv (m/s) | {:s}) perigee (km) |".format(m, m) for m in method_keys])
    lines = [header, "| ---: | ---: |" + " ---: | ---: |"*len(method_keys)]

    for value in sorted(set([res[group_key] for res in results])):
        group = [res for res in results if res[group_key] == value]
        cells = []
        for method in method_keys:
            for key in ['dv', 'perigee_ht']:
                values = [abs(res[method][key]) for res in group if (method in res) \
                    and ('error' not in res[method]) and (res[method].get(key) is not None)]
                cells.append("{:.3g}".format(np.median(values)) if values else "-")
        lines.append("| {:} | {:d} | {:s} |".format(value, len(group), " | ".join(cells)))

    return "\n".join(lines)



def caseType(res):
    """ Name of the type of a simulated object: 'constant', 'fragmenting' or 'ablating'. """

    if res.get('coeff_change') is not None:
        return 'fragmenting'

    if res.get('coeff_end') is not None:
        return 'ablating'

    return 'constant'



if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="Simulate re-entries of objects bound to the Earth and \
compare the methods which recover their speed and orbit before the atmosphere.")

    arg_parser.add_argument('output_dir', type=str, help="Directory for the results.")
    arg_parser.add_argument('--cores', type=int, default=8, help="Number of processes. 8 by default.")
    arg_parser.add_argument('--quick', action='store_true', help="Run a small grid.")

    cml_args = arg_parser.parse_args()

    if not os.path.isdir(cml_args.output_dir):
        os.makedirs(cml_args.output_dir)

    cases = caseGrid(quick=cml_args.quick)

    with multiprocessing.get_context('spawn').Pool(cml_args.cores) as pool:
        results = pool.map(runCase, cases, chunksize=1)

    with open(os.path.join(cml_args.output_dir, "geocentric_simulation_results.json"), 'w') as f:
        json.dump(results, f, indent=1, default=float)

    solved = [res for res in results if 'skipped' not in res]
    for res in solved:
        res['type'] = caseType(res)

    print("Median / 90th percentile of the absolute errors, {:d} of {:d} cases solved".format(len(solved), \
        len(results)))
    print(summaryTable(solved))
    print()
    print(breakdownTable(solved, 'gamma'))
    print()
    print(breakdownTable(solved, 'speed'))
    print()
    print(breakdownTable(solved, 'ballistic_coeff'))
    print()
    print(breakdownTable(solved, 'type'))
    print()
    print(breakdownTable(solved, 'n_seen'))
