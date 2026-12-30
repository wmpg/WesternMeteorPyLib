""" PyLIG trajectory solver

Estimates meteor trajectory from given observed points. 

"""

from __future__ import print_function, division, absolute_import

import time
import copy
import sys
import os
import datetime
import collections
import pickle
import json
from operator import attrgetter
import base64
import hashlib
import logging

import numpy as np
import scipy.optimize
import scipy.interpolate
import scipy.stats
import scipy.linalg

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.pyplot import cm
from wmpl.Utils.OSTools import importBasemap
Basemap = importBasemap()

try:
    # If Numba is available, use the jit decorator with specified options
    from numba import njit

except ImportError:
    # If Numba is not available, define a no-op decorator that just returns the function unchanged
    def njit(func, *args, **kwargs):
        return func
    

import wmpl
from wmpl.Trajectory.Orbit import calcOrbit
from wmpl.Utils.AtmosphereDensity import getAtmDensity_vect
from wmpl.Utils.DragVelocity import DRAG_VEL_ATM_POINTS, DRAG_VEL_GRID_POINTS, DRAG_VEL_LOG_K_BOUNDS, \
    DRAG_VEL_LOG_K_SCAN, DRAG_VEL_PHI_MAX, DRAG_VEL_RAMP_MAX, DRAG_VEL_V_BOUNDS, cumulativeTrapz, \
    fitDragVelocity
from wmpl.Utils.Math import vectNorm, vectMag, meanAngle, findClosestPoints, findClosestPoints_vect, \
    RMSD, angleBetweenSphericalCoords, angleBetweenVectors, lineFunc, normalizeAngleWrap, \
    confidenceInterval, medianStddev, isGraphConnected, integratedAutocorrTime
from wmpl.Utils.Misc import valueFormat
from wmpl.Utils.OSTools import mkdirP, wmplGitCommit, wmplGitInfo
from wmpl.Trajectory.SolverVersion import SOLVER_VERSION, formatSolverVersion
from wmpl.Utils.Physics import ABLATION_COEFF_CHONDRITE, GAMMA_A, ballisticCoeffMass, \
    earthRotationVelocity, propagateSingleBodyAblation
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.Plotting import savePlot, stationColors
from wmpl.Utils.PlotOrbits import plotOrbits
from wmpl.Utils.PlotCelestial import CelestialPlot
from wmpl.Utils.PlotMap import GroundMap
from wmpl.Utils.TrajConversions import EARTH, G, ecef2ENU, enu2ECEF, ecef2LatLonAlt, geo2Cartesian, \
    geo2Cartesian_vect, cartesian2Geo, altAz2RADec_vect, altAz2ENU, raDec2AltAz, raDec2AltAz_vect, \
    raDec2ECI, eci2RaDec, jd2Date, datetime2JD, derotatedRadiantAltAz
from wmpl.Utils.PyDomainParallelizer import parallelComputeGenerator


# Text size of image legends
LEGEND_TEXT_SIZE = 6

# Create or attach to the module logger (overridden per instance when Trajectory receives parentlogger)
log = logging.getLogger("wmpl_logger")


class ObservedPoints(object):
    def __init__(self, jdt_ref, meas1, meas2, time_data, lat, lon, ele, meastype, station_id=None, \
        excluded_time=None, ignore_list=None, ignore_station=False, magnitudes=None, fov_beg=None, \
        fov_end=None, obs_id=None, comment="", radec_jd=None):
        """ Structure for containing data of observations from individual stations.
        
        Arguments:
            jdt_ref: [float] reference Julian date for the measurements. All provided times should be given
                relative to this number. This is user selectable and can be the time of the first camera, or 
                the first measurement, or some average time for the meteor, but should be close to the time of 
                the meteor. This same reference date/time will be used on all camera measurements for the 
                purposes of computing local sidereal time and making geocentric coordinate transformations, 
                thus it is good that this time corresponds to the beginning of the meteor.
            meas1: [list or ndarray] First measurement array (azimuth or R.A., depending on meastype, see 
                meastype documentation for more information). Measurements should be given in radians.
            meas2: [list or ndarray] Second measurement array (altitude, zenith angle or declination, 
                depending on meastype, see meastype documentation for more information), in radians.
            time_data: [list or ndarray] Time in seconds from the reference Julian date.
            lat: [float] Latitude +N of station in radians.
            lon: [float] Longitude +E of station in radians.
            ele: [float] Elevation of station in meters.
            meastype: [float] Flag indicating the type of angle measurements the user is providing for meas1 
                and meas2 below. The following are all in radians:
                        1 = Right Ascension for meas1, Declination for meas2.
                        2 = Azimuth +east of due north for meas1, Elevation angle
                            above the horizon for meas2
                        3 = Azimuth +west of due south for meas1, Zenith angle for meas2
                        4 = Azimuth +north of due east for meas1, Zenith angle for meas2

        Keyword arguments:
            station_id: [str] Identification of the station. None by default, in which case a number will be
                assigned to the station by the program.
            excluded_time: [list] [excluded_time_min, excluded_time_max] A range of minimum and maximum 
                observation time which should be excluded from the optimization because the measurements are 
                missing in that portion of the time.
            ignore_list: [list or ndarray] A list of 0s and 1s which should be of the equal length as 
                the input data. If a particular data point is to be ignored, number 1 should be put,
                otherwise (if the point should be used) 0 should be used. E.g. the this should could look
                like this: [0, 0, 0, 1, 1, 0, 0], which would mean that the fourth and the fifth points
                will be ignored in trajectory estimation.
            ignore_station: [bool] If True, all data from the given station will not be taken into 
                consideration upon trajectory fitting, but they will still be shown on the graphs.
            magnitudes: [list] A list of apparent magnitudes of the meteor. None by default.
            fov_beg: [bool] True if the meteor began inside the FOV, False otherwise. None by default.
            fov_end: [bool] True if the meteor ended inside the FOV, False otherwise. None by default.
            obs_id: [int] Unique ID of the observation. This is to differentiate different observations from
                the same station.
            comment: [str] A comment about the observations. May be used to store RMS FF file number on which
                the meteor was observed.
            radec_jd: [ndarray] Only used with meastype 1. Julian date at which each R.A./Dec. was computed
                from the camera's azimuth and elevation. None by default, which means they were all
                computed at jdt_ref, as CAMS does. Give it for data that follows the passage of time during
                the meteor, as RMS does: otherwise each line of sight is rotated by the Earth's rotation
                since jdt_ref.
        """

        ### INPUT DATA ###
        ######################################################################################################

        self.meas1 = meas1
        self.meas2 = meas2

        # reference Julian date
        self.jdt_ref = jdt_ref

        self.time_data = time_data

        # Keep the absolute Julian date at which each R.A./Dec. was computed
        self.radec_jd = None
        if radec_jd is not None:
            self.radec_jd = np.array(radec_jd, dtype=np.float64)



        self.ignore_station = ignore_station

        # Set all points to be ignored if the station is ignored
        if self.ignore_station:
            ignore_list = np.ones(len(time_data), dtype=np.uint8)


        # Init the ignore list
        if ignore_list is None:
            self.ignore_list = np.zeros(len(time_data), dtype=np.uint8)

        else:

            self.ignore_list = np.array(ignore_list, dtype=np.uint8)

            # If all points are ignored, set this station as ignored
            if np.all(ignore_list):
                self.ignore_station = True



        # Store the number of measurement
        self.kmeas = len(self.time_data)

        # Calculate JD of each point
        self.JD_data = self.jdt_ref + self.time_data/86400.0

        # Station info
        self.lat = lat
        self.lon = lon
        self.ele = ele
        self.station_id = station_id

        # Observed points
        # - azim_data: azimuth +east of due north
        # - elev_data: elevation angle (altitude)
        self.azim_data = None
        self.elev_data = None

        # Equatorial coordinates
        self.ra_data = None
        self.dec_data = None

        # Apparent magnitude
        self.magnitudes = magnitudes

        # Meteor began/ended inside the FOV flags
        self.fov_beg = fov_beg
        self.fov_end = fov_end

        # Unique observation ID
        self.obs_id = obs_id

        # Observations comment (may be the FF file name)
        self.comment = comment

        # Scale of Bennett's formula with which the astrometry removed the refraction of a star, if the file
        #   says it (refraction_scale of CroatianMeteorNetwork/RMS#1239), or None for the station's height
        self.refraction_scale = None

        # True if the measurements were already raised to the refraction of the meteor at its distance
        self.meteor_refraction_applied = False

        # Error of the astrometric calibration at the meteor, (offset, tilt) in radians, or None if not known.
        #   The offset is common to all points, the tilt is the change from the middle of the track to its
        #   ends, both 1 sigma along one direction on the sky
        self.calib_error = None

        ######################################################################################################


        ### CALCULATED DATA ###
        ######################################################################################################

        # Angle between the station, the state vector, and the trajectory
        self.incident_angle = None

        # Weight for the station
        self.weight = None

        # Residuals from the fit
        self.h_residuals = None
        self.h_res_rms = None
        self.v_residuals = None
        self.v_res_rms = None

        # Calculated point to point velocities (in m/s)
        self.velocities = None

        # Average velocities including all previous points up to the current point (for first 4 points the
        #   velocity corresponds to the average velocity through those 4 points)
        self.velocities_prev_point = None

        # Calculated length along the path (meters)
        self.length = None

        # Distance from state vector (meters)
        self.state_vect_dist = None

        # Calculated lag (meters)
        self.lag = None

        # Line parameters used for lag calculation (first element is the line slope, i.e. velocity in m/s)
        self.lag_line = None

        # Initial velocity
        self.v_init = None

        # Direct fit standard deviation of the initial velocity
        self.v_init_stddev = None

        # Jacchia fit parameters for these observations
        self.jacchia_fit = None


        # Modelled RA and Dec
        self.model_ra = None
        self.model_dec = None

        # Modelled azimuth and elevation
        self.model_azim = None
        self.model_elev = None

        # Modelled values for the input type data
        self.model_fit1 = None
        self.model_fit2 = None

        # ECI coordinates of observed CPA to the radiant line, with the station fixed in time at jdt_ref
        self.meas_eci = None

        # ECI vector of observed CPA to the radiant line, with the station moving in time
        self.meas_eci_los = None

        # ECI coordinates of radiant CPA to the observed line of sight
        self.model_eci = None

        # Arrays for geo coords of closest points of approach of observed lines of sight to the radiant line
        #   (i.e. points on the LoS lines)
        self.meas_lat = None
        self.meas_lon = None
        self.meas_ht = None
        self.meas_range = None

        # Arrays for geo coords of closest points of approach of the radiant line to the observed lines of 
        #   sight (i.e. points on the trajectory)
        self.model_lat = None
        self.model_lon = None
        self.model_ht = None
        self.model_range = None

        # Coordinates of the first point (observed)
        self.rbeg_lat = None
        self.rbeg_lon = None
        self.rbeg_ele = None
        self.rbeg_jd = None

        # Coordinates of the last point (observed)
        self.rend_lat = None
        self.rend_lon = None
        self.rend_ele = None
        self.rend_jd = None

        # Coordinates of the lowest point (observed)
        self.htmin_lat = None
        self.htmin_lon = None
        self.htmin_ele = None
        self.htmin_jd = None

        # Absolute magnitudes
        self.absolute_magnitudes = None

        ######################################################################################################


        # If inputs are RA and Dec
        if meastype == 1:
            
            self.ra_data = meas1
            self.dec_data = meas2

            # Calculate azimuthal coordinates
            self.calcAzimuthal()


        # If inputs are azimuth +east of due north, and elevation angle
        elif meastype == 2:
            
            self.azim_data = meas1
            self.elev_data = meas2

        # If inputs are azimuth +west of due south, and zenith angle
        elif meastype == 3:

            self.azim_data = (meas1 + np.pi)%(2*np.pi)
            self.elev_data = np.pi/2.0 - meas2

        # If input are azimuth +north of due east, and zenith angle
        elif meastype == 4:

            self.azim_data = (np.pi/2.0 - meas1)%(2*np.pi)
            self.elev_data = np.pi/2.0 - meas2

        else:

            log.error("Measurement type 'meastype' = {} invalid!".format(meastype))
            sys.exit()

        

        # Calculate equatorial coordinates
        self.calcEquatorial()

        # Calculate the Earth-centered inertial coordinates of observed points
        self.calcECI()

        # Calculate position of the station in ECI coordinates (only for the reference JD, used for 
        # intersecting planes solution)
        self.x_stat, self.y_stat, self.z_stat = geo2Cartesian(self.lat, self.lon, self.ele, self.jdt_ref)
        self.stat_eci = np.array([self.x_stat, self.y_stat, self.z_stat])

        # Calculate positions of the station in ECI coordinates, for each JD of individual measurements
        # (used for the lines of sight least squares approach)
        self.stat_eci_los = np.ascontiguousarray(
            np.array(geo2Cartesian_vect(self.lat, self.lon, self.ele, self.JD_data)).T
            )

        # Fit a plane through the given points
        self.plane_N = self.planeFit()


        ### EXCLUDED POINTS ###
        ######################################################################################################

        self.excluded_time = excluded_time

        self.excluded_indx_range = []

        # Get the indices of measurements between which there is an excluded part of the trajectory
        if self.excluded_time is not None:

            # Get minimum and maximum excluded times
            excluded_time_min, excluded_time_max = min(self.excluded_time), max(self.excluded_time)


            # Make sure the excluded time is within the observations
            if (excluded_time_min >= np.min(self.time_data)) and (excluded_time_max <= np.max(time_data)):

                # Start from the first and the last used point, as the indices count only the used points
                excluded_indx_min = 0
                excluded_indx_max = np.count_nonzero(self.ignore_list == 0) - 1

                # Find indices of excluded times, taking the ignored points into account
                for i, t in enumerate(self.time_data[self.ignore_list == 0]):
                    
                    if t <= excluded_time_min:
                        excluded_indx_min = i

                    if t >= excluded_time_max:
                        excluded_indx_max = i
                        break


                self.excluded_indx_range = [excluded_indx_min, excluded_indx_max]

            else:

                log.warning('Excluded time range {} is outside the observation times!'.format( \
                    self.excluded_time))


        ######################################################################################################

        # ### PLOT RESULTS

        # fig = plt.figure()
        # ax = fig.add_subplot(111, projection='3d')

        # # Plot station position
        # ax.scatter(self.x_stat, self.y_stat, self.z_stat, s=50)

        # # Plot line of sight
        # #ax.scatter(self.x_stat + self.x_eci, self.y_stat + self.y_eci, self.z_stat + self.z_eci, c='red')
        # ax.quiver(self.x_stat, self.y_stat, self.z_stat, self.x_eci, self.y_eci, self.z_eci, length=1.0,
        #         normalize=True, arrow_length_ratio=0.1)

        # # ax.scatter(0, 0, 0, s=50)
        # # ax.scatter(self.x_eci, self.y_eci, self.z_eci, c='red')

        # d = -np.array([self.x_stat, self.y_stat, self.z_stat]).dot(self.plane_N)
        # #d = -np.array([0, 0, 0]).dot(self.plane_N)

        # print('d', d)

        # # create x,y
        # xx, yy = np.meshgrid(np.arange(self.x_stat - 1, self.x_stat + 2), np.arange(self.y_stat - 1, self.y_stat + 2))
        # #xx, yy = np.meshgrid(np.arange(-1, 2), np.arange(-1, 2))

        # # calculate corresponding z
        # z = (-self.plane_N[0]*xx - self.plane_N[1]*yy - d)*1.0/self.plane_N[2]

        # # Plot plane normal
        # ax.scatter(*(self.plane_N + self.stat_eci))

        # print('N:', self.plane_N)

        # print(z)

        # # plot the surface
        # ax.plot_surface(xx, yy, z, color='green', alpha=0.5)

        # ax.set_xlim([-1 + self.x_stat, 1 + self.x_stat])
        # ax.set_ylim([-1 + self.y_stat, 1 + self.y_stat])
        # ax.set_zlim([-1 + self.z_stat, 1 + self.z_stat])

        # plt.show()

        # ###



    def calcAzimuthal(self):
        """ Calculate azimuthal coordinates from right ascension and declination.

        For CAMS data the azimuthal to equatorial conversion was done without considering the flow of time
        during the meteor's appearance, so by default the JD is fixed to the reference time. Data that does
        account for it gives the time of each conversion in radec_jd. That is the time the R.A./Dec. was
        computed at, not JD_data: the timing offsets estimated later shift JD_data, and the azimuth and
        elevation the camera measured must stay fixed to the Earth when they do.
        """

        # Take the time at which the R.A./Dec. were computed
        if self.radec_jd is None:
            jdt_ref_vect = np.zeros_like(self.ra_data) + self.jdt_ref
        else:
            jdt_ref_vect = self.radec_jd

        # Calculate azimuth and elevation
        self.azim_data, self.elev_data = raDec2AltAz_vect(self.ra_data, self.dec_data, jdt_ref_vect, self.lat, 
            self.lon)



    def calcEquatorial(self):
        """ Calculates equatorial coordinates from the given azimuthal coordinates. """ 

        # Calculate RA and declination for the plane intersection method
        self.ra_data, self.dec_data = altAz2RADec_vect(self.azim_data, self.elev_data, self.jdt_ref, self.lat, 
            self.lon)

        # Calculate RA and declination for the line of sight method
        self.ra_data_los, self.dec_data_los = altAz2RADec_vect(self.azim_data, self.elev_data, self.JD_data, 
            self.lat, self.lon)



    def calcECI(self):
        """ Calculate Earth-centered inertial coordinates from RA and Dec. """

        # Calculate measurement ECI coordinates for the planes intersection method
        self.meas_eci = np.array(raDec2ECI(self.ra_data, self.dec_data)).T
        self.x_eci, self.y_eci, self.z_eci = self.meas_eci.T

        # Calculate measurement ECI coordinates for the line of sight method
        self.meas_eci_los = np.ascontiguousarray(np.array(raDec2ECI(self.ra_data_los, self.dec_data_los)).T)
        self.x_eci_los, self.y_eci_los, self.z_eci_los = self.meas_eci_los.T



    def updateJulianDates(self, jdt_ref, geometry=True):
        """ Compute the Julian dates of the points from their times, after the timing offsets moved the times,
            and the lines of sight and the positions of the station in ECI coordinates at those dates.

        Arguments:
            jdt_ref: [float] Reference Julian date of the times.

        Keyword arguments:
            geometry: [bool] Also compute the lines of sight and the positions of the station in ECI
                coordinates. True by default.
        """

        self.JD_data = jdt_ref + self.time_data/86400.0

        if geometry:

            # The azimuth and the elevation are fixed to the Earth, so the directions in ECI coordinates turn
            #   with the dates
            self.calcEquatorial()
            self.calcECI()

            self.stat_eci_los = np.ascontiguousarray(
                np.array(geo2Cartesian_vect(self.lat, self.lon, self.ele, self.JD_data)).T
                )



    def calibrationShift(self, errors):
        """ Compute how an error of the astrometric calibration moves the lines of sight, all together by an
            offset and by a change along the track.

        Arguments:
            errors: [ndarray] 2x2 array of the errors (radians). The first row is the offset at the middle of
                the track, the second one the change from the middle to the end of the track, both across and
                along the track.

        Return:
            [ndarray] Shifts of the unit vectors of the lines of sight in the horizontal frame of the station
                (east, north, up), one row per point.
        """

        directions = np.column_stack(altAz2ENU(self.azim_data, self.elev_data))

        # Take the direction of the track at its middle, or any direction if all points are at the same place
        middle = vectNorm(np.mean(directions, axis=0))
        along = directions[-1] - directions[0]
        if vectMag(along) < 1e-9:
            along = np.cross(middle, np.eye(3)[np.argmin(np.abs(middle))])
        along = vectNorm(along - np.dot(along, middle)*middle)
        normal = np.cross(middle, along)

        # Compute the position along the track, from -1 at one end to 1 at the other
        angles = np.arctan2(np.dot(directions, along), np.dot(directions, middle))
        half_length = max(np.ptp(angles)/2, 1e-9)
        position = (angles - (np.max(angles) + np.min(angles))/2)/half_length

        # Move the points across the track by the normal, and along the track by turning them around it
        across_shift, along_shift = (errors[0] + np.outer(position, errors[1])).T

        return across_shift[:, None]*normal + along_shift[:, None]*np.cross(normal, directions)



    def shiftDirections(self, shifts):
        """ Move the lines of sight and compute their coordinates again. The measurements become azimuths and
            elevations (meastype 2).

        Arguments:
            shifts: [ndarray] Shifts of the unit vectors of the lines of sight in the horizontal frame of the
                station (east, north, up), one row per point.
        """

        # Move the directions
        east, north, up = (np.column_stack(altAz2ENU(self.azim_data, self.elev_data)) + shifts).T
        self.azim_data = np.arctan2(east, north)%(2*np.pi)
        self.elev_data = np.arctan2(up, np.hypot(east, north))

        self.meas1 = np.copy(self.azim_data)
        self.meas2 = np.copy(self.elev_data)
        self.radec_jd = None

        # Compute the coordinates which depend on the directions
        self.calcEquatorial()
        self.calcECI()
        self.plane_N = self.planeFit()



    def planeFit(self):
        """ Fits a plane through station position and observed points, by SVD of the lines of sight. """

        # Take the lines of sight of the non-ignored points
        meas_eci = self.meas_eci[self.ignore_list == 0]

        # Use all points if fewer than 2 are used
        if len(meas_eci) < 2:
            meas_eci = self.meas_eci

        # Take the normal most perpendicular to the lines of sight (the reduced SVD does not build the N x N
        #   matrix of the left singular vectors, but it only gives the normal for 3 or more points)
        _, _, vh = np.linalg.svd(meas_eci, full_matrices=(len(meas_eci) < 3))
        N = vh[-1]

        # Norm the normal vector to unit length
        N = vectNorm(N)

        return N



def calibrationErrorFromArcsec(offset, tilt=None):
    """ Convert the error of the astrometric calibration given by the astrometry software to the one of
        ObservedPoints.calib_error.

    Arguments:
        offset: [float] Error common to all points of the meteor at the middle of the track (arcsec), 1 sigma
            along one direction on the sky. It may be a string.

    Keyword arguments:
        tilt: [float] Change of the error from the middle to the ends of the track (arcsec). None by default,
            which is no change.

    Return:
        [tuple] The offset and the tilt (radians). None if they are not both finite numbers of at least 0, or
            if they are both 0.
    """

    try:
        errors = [float(offset), 0.0 if (tilt is None) else float(tilt)]
    except (TypeError, ValueError):
        return None

    if (not np.all(np.isfinite(errors))) or (min(errors) < 0.0) or (max(errors) == 0.0):
        return None

    return tuple([float(np.radians(error/3600)) for error in errors])



def observedAngularLength(obs):
    """ Compute the angle between the first and the last used line of sight of a station.

    Arguments:
        obs: [ObservedPoints] Observations from a station.

    Return:
        [float] Angular length of the observed track (radians).
    """

    # Take the used points, or all points if fewer than 2 are used
    meas_eci = obs.meas_eci[obs.ignore_list == 0]
    if len(meas_eci) < 2:
        meas_eci = obs.meas_eci

    # Compute the angle from the chord, precise also for short tracks
    return 2*np.arcsin(min(vectMag(meas_eci[-1] - meas_eci[0])/2, 1.0))



class PlaneIntersection(object):
    def __init__(self, obs1, obs2):
        """ Calculate the plane intersection between two stations. 
            
        Arguments:
            obs1: [ObservedPoints] Observations from the first station.
            obs2: [ObservedPoints] Observations from the second station.

        """

        self.obs1 = obs1
        self.obs2 = obs2

        # Calculate the observed angular length of the track from the first station
        obsangle1 = observedAngularLength(self.obs1)

        # Calculate the observed angular length of the track from the second station
        obsangle2 = observedAngularLength(self.obs2)


        ### Calculate the angle between the pair of planes (convergence angle) ###
        ######################################################################################################
        
        # Calculate the cosine of the convergence angle
        ang_cos = np.dot(self.obs1.plane_N, self.obs2.plane_N)

        # Make sure the cosine is in the proper range
        self.conv_angle = np.arccos(np.abs(np.clip(ang_cos, -1, 1)))

        ######################################################################################################


        # Calculate the plane intersection radiant ECI vector
        self.radiant_eci = np.cross(self.obs1.plane_N, self.obs2.plane_N)
        self.radiant_eci = vectNorm(self.radiant_eci)

        # Take the used points of the first station, or all points if fewer than 2 are used
        meas_eci1 = self.obs1.meas_eci[self.obs1.ignore_list == 0]
        if len(meas_eci1) < 2:
            meas_eci1 = self.obs1.meas_eci

        # If the last measurement is closer to the radiant than the first point, reverse signs
        if np.dot(meas_eci1[0], self.radiant_eci) < np.dot(meas_eci1[-1], self.radiant_eci):
            self.radiant_eci = -self.radiant_eci

        # Calculate the radiant position in RA and Dec
        self.radiant_eq = eci2RaDec(self.radiant_eci)


        ###### Calculate the closest point of approach (CPA) from the stations to the radiant line,
        ###### that is, a vector pointing from each station to the radiant line, which magnitude
        ###### corresponds to the distance to the radiant line

        ### Calculate the unit vector pointing from the 1st station to the radiant line ###
        ######################################################################################################

        self.w1 = np.cross(self.radiant_eci, self.obs1.plane_N)

        # Normalize the vector
        self.w1 = vectNorm(self.w1)

        # Invert vector orientation if pointing towards the station, not the radiant line
        if np.dot(self.w1, self.obs1.meas_eci[0]) < 0:
            self.w1 = -self.w1
        
        ######################################################################################################


        ### Calculate the unit vector pointing from the 2nd station to the radiant line ###
        ######################################################################################################

        self.w2 = np.cross(self.radiant_eci, self.obs2.plane_N)

        # Normalize the vector
        self.w2 = vectNorm(self.w2)

        # Invert vector orientation if pointing towards the station, not the radiant line
        if np.dot(self.w2, self.obs2.meas_eci[0]) < 0:
            self.w2 = -self.w2
        ######################################################################################################


        ### Calculate the range from stations to the radiant line ###
        ######################################################################################################

        # Calculate the difference in position of the two stations
        stat_diff = self.obs1.stat_eci - self.obs2.stat_eci

        # Calculate the angle between the pointings to the radiant line
        stat_cosangle = np.dot(self.w1, self.w2)


        # Calculate the range from the 1st station to the radiant line
        stat_range1 = (stat_cosangle*np.dot(stat_diff, self.w2) - np.dot(stat_diff, self.w1))/(1.0 \
            - stat_cosangle**2)

        # Calculate the CPA vector for the 1st station
        self.rcpa_stat1 = stat_range1*self.w1


        # Calculate the range from the 2nd station to the radiant line
        stat_range2 = (np.dot(stat_diff, self.w2) - stat_cosangle*np.dot(stat_diff, self.w1))/(1.0 \
            - stat_cosangle**2)

        # Calculate the CPA vector for the 2nd station
        self.rcpa_stat2 = stat_range2*self.w2


        # Calculate the position of the CPA with respect to the first camera, in ECI coordinates
        self.cpa_eci = obs1.stat_eci + self.rcpa_stat1

        ######################################################################################################

        # Calculate the statistical weight of the radiant solution
        self.weight = obsangle1*obsangle2*np.sin(self.conv_angle)**2



    def show(self):
        """ Shows the intersection of the two planes in 3D. """

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        observations = [self.obs1, self.obs2]

        # Calculate one point on the meteor trajectory
        traj_point, _, _ = findClosestPoints(self.obs1.stat_eci, self.obs1.meas_eci[0], self.cpa_eci, \
            self.radiant_eci)

        # Calculate the plot limits
        x_min = min([self.obs1.x_stat, self.obs2.x_stat, traj_point[0]])
        x_max = max([self.obs1.x_stat, self.obs2.x_stat, traj_point[0]])
        y_min = min([self.obs1.y_stat, self.obs2.y_stat, traj_point[1]])
        y_max = max([self.obs1.y_stat, self.obs2.y_stat, traj_point[1]])
        z_min = min([self.obs1.z_stat, self.obs2.z_stat, traj_point[2]])
        z_max = max([self.obs1.z_stat, self.obs2.z_stat, traj_point[2]])

        # Normalize the plot limits so they are rectangular
        delta_x = x_max - x_min
        delta_y = y_max - y_min
        delta_z = z_max - z_min
        delta_max = max([delta_x, delta_y, delta_z])

        x_diff = delta_max - delta_x
        x_min -= x_diff/2
        x_max += x_diff/2

        y_diff = delta_max - delta_y
        y_min -= y_diff/2
        y_max += y_diff/2

        z_diff = delta_max - delta_z
        z_min -= z_diff/2
        z_max += z_diff/2


        # Convert meters to km
        x_min /= 1000
        x_max /= 1000
        y_min /= 1000
        y_max /= 1000
        z_min /= 1000
        z_max /= 1000

        # Calculate the quiver arrow length
        arrow_len = 0.2*np.sqrt((x_min - x_max)**2 + (y_min - y_max)**2 + (z_min - z_max)**2)

        # Plot stations and observations
        for obs in observations:

            # Station positions
            ax.scatter(obs.x_stat/1000, obs.y_stat/1000, obs.z_stat/1000, s=50)

            # Lines of sight
            ax.quiver(obs.x_stat/1000, obs.y_stat/1000, obs.z_stat/1000, obs.x_eci/1000, obs.y_eci/1000, \
                obs.z_eci/1000, length=arrow_len, normalize=True, arrow_length_ratio=0.1, color='blue')

            d = -np.array([obs.x_stat/1000, obs.y_stat/1000, obs.z_stat/1000]).dot(obs.plane_N)

            # Create x,y
            xx, yy = np.meshgrid(np.linspace(x_min, x_max, 10), np.linspace(y_min, y_max, 10))

            # Calculate corresponding z
            z = (-obs.plane_N[0]*xx - obs.plane_N[1]*yy - d)*1.0/obs.plane_N[2]

            # Plot plane normal
            ax.quiver(obs.x_stat/1000, obs.y_stat/1000, obs.z_stat/1000, *obs.plane_N, length=arrow_len/2, 
                normalize=True, arrow_length_ratio=0.1, color='green')

            # Plot the plane
            ax.plot_surface(xx, yy, z, alpha=0.25)


        # Plot the radiant state vector
        rad_x, rad_y, rad_z = -self.radiant_eci/1000
        rst_x, rst_y, rst_z = traj_point/1000
        ax.quiver(rst_x, rst_y, rst_z, rad_x, rad_y, rad_z, length=arrow_len, normalize=True, color='red', \
            arrow_length_ratio=0.1)

        ax.set_xlim([x_min, x_max])
        ax.set_ylim([y_min, y_max])
        ax.set_zlim([z_min, z_max])

        ax.set_xlabel('X (km)')
        ax.set_ylabel('Y (km)')
        ax.set_zlabel('Z (km)')

        # Change the size of ticks (make them smaller)
        ax.tick_params(axis='both', which='major', labelsize=8)


        plt.show()



def numStationsNotIgnored(observations):
    """ Take a list of ObservedPoints and returns the number of stations that are actually to be used and 
        are not ignored in the solution.

    Arguments: 
        observations: [list] A list of ObservedPoints objects.

    Return:
        [int] Number of stations that are used in the solution.

    """

    return len([obs for obs in observations if obs.ignore_station == False])



def dropTimeOrigin(observations):
    """ Find the first time of the used stations, from which the gravity drop is computed.

    Arguments:
        observations: [list] A list of ObservedPoints objects.

    Return:
        [float] First time of the used stations, or of all stations if none is used (s).
    """

    # Take the first times of the used stations
    times = [obs.time_data[0] for obs in observations if not obs.ignore_station]

    # Take all stations if none is used
    if not times:
        times = [obs.time_data[0] for obs in observations]


    return min(times)



def solutionDropTimeOrigin(traj):
    """ Find the time from which a solved trajectory computed the gravity drop.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        [float] Time of the beginning of the drop (s).
    """

    t0 = getattr(traj, 'gravity_t0', None)

    # Solutions from before the time was stored took the first time of all stations
    if t0 is None:
        t0 = min([obs.time_data[0] for obs in traj.observations])


    return t0



def gravityDropReference(observations, state_vect, radiant_eci, v_init=None):
    """ Compute the beginning point of the trajectory, from which the gravity drop is computed.

    applyGravityDrop takes r0 to be the distance of the beginning of the meteor from the centre of the Earth,
    and its drop model descends from there with the vertical velocity, from the earliest time. Each station
    gives the point on the radiant line closest to its first line of sight, skipping the ignored stations and
    picks. With the initial velocity, each point is moved back along the radiant line to the earliest time,
    and the median of the points is taken, so one station with a poor first pick does not set it. Without
    it, the highest point is taken.

    Arguments:
        observations: [list] A list of ObservedPoints objects.
        state_vect: [ndarray] (x, y, z) ECI coordinates of a point on the radiant line (meters).
        radiant_eci: [ndarray] (x, y, z) components of the unit radiant direction vector.

    Keyword arguments:
        v_init: [float] Initial velocity (m/s), used to move the point back to the earliest time. None by
            default, when it is not moved.

    Return:
        (eci0, r0): [tuple] ECI coordinates of the beginning point (meters), and its distance from the centre
            of the Earth (meters).
    """

    # Take the first pick which is not ignored of each station which is not ignored
    first_picks = []
    for obs in observations:

        used_picks = np.flatnonzero(np.array(obs.ignore_list) == 0)

        if (not obs.ignore_station) and len(used_picks):
            first_picks.append((obs, used_picks[0]))

    # Take the first picks of all stations if all are ignored
    if not first_picks:
        first_picks = [(obs, 0) for obs in observations]

    radiant_eci = vectNorm(radiant_eci)

    # Find the earliest time, from which the drop is computed
    t0 = dropTimeOrigin(observations)

    dist_list = []
    for obs, i in first_picks:

        # Calculate closest points of approach (observed line of sight to radiant line)
        _, rad_cpa, _ = findClosestPoints(obs.stat_eci_los[i], obs.meas_eci_los[i], state_vect, radiant_eci)

        # Compute the distance of the point along the radiant line, moved back to the earliest time
        dist = np.dot(rad_cpa - state_vect, radiant_eci)
        if v_init is not None:
            dist += v_init*(obs.time_data[i] - t0)

        dist_list.append(dist)

    # Take the median of the points, or the highest one without the initial velocity
    if v_init is not None:
        dist0 = np.median(dist_list)
    else:
        dist0 = max(dist_list)

    eci0 = state_vect + dist0*radiant_eci

    return eci0, vectMag(eci0)



def angleSumMeasurements2Line(observations, state_vect, radiant_eci, weights=None, gravity=False, \
                              gravity_factor=1.0, v0z=None, r0=None, gravity_vel=None, air_rotation=True, \
                              smoothing=0.0):
    """ Sum all angles between the radiant line and measurement lines of sight.

        This function is used as a cost function for the least squares radiant solution of Borovicka et 
        al. (1990). The difference from the original approach is that the distances from the radiant line
        have been replaced with angles.

    Arguments:
        observations: [list] A list of ObservedPoints objects which are containing meteor observations.
        state_vect: [3 element ndarray] Estimated position of the initial state vector in ECI coordinates.
        radiant_eci: [3 element ndarray] Unit 3D vector of the radiant in ECI coordinates.

    Keyword arguments:
        weights: [list] A list of statistical weights for every station. None by default.
        gravity: [bool] If True, the gravity drop will be taken into account.
        gravity_factor: [float] Factor by which the gravity correction will be multiplied. 1.0 by default.
        v0z: [float] Initial vertical velocity of the meteor. If None, 0.0 will be used.
        r0: [float] Distance of the beginning of the meteor from the centre of the Earth, for the gravity drop
            (see gravityDropReference). Fixed rather than taken from the line being fitted, so the cost stays
            continuous. If None, the distance of each point is used.
        gravity_vel: [tuple] Speeds of the meteor against time (see Trajectory.gravity_vel), with which the
            drop is computed across the path and slowed by the drag (see gravityDropTable). If None, the
            meteor is dropped vertically with applyGravityDrop, using v0z and r0.
        air_rotation: [bool] Take the drag against the air which rotates with the Earth into account in the
            drop across the path (see gravityDropTable). True by default.
        smoothing: [float] Smoothing of the angles near zero (rad). Each angle is replaced by
            sqrt(angle**2 + smoothing**2) - smoothing, which is smooth at zero, as the sum of the angles has
            a kink where an angle is zero, at which the Nelder-Mead minimization can stop (see
            nelderMeadLine). 0.0 by default, when the angles are not smoothed.

    Return:
        angle_sum: [float] Sum of angles between the estimated trajectory line and individual lines of sight.

    """

    # If the weights were not given, use 1 for every weight
    if weights is None:
        weights = np.ones(len(observations))

        # Set weights for stations that are not used to 0
        weights = np.array([w if (observations[i].ignore_station == False) else 0 \
            for i, w in enumerate(weights)])

    # Make sure there are weights larger than 0
    if sum(weights) <= 0:
        weights = np.ones(len(observations))

        # Set weights for stations that are not used to 0
        weights = np.array([w if (observations[i].ignore_station == False) else 0 \
            for i, w in enumerate(weights)])



    # Move the state vector to the beginning of the trajectory
    state_vect = moveStateVector(state_vect, radiant_eci, observations)

    # Make sure that the radiant vector is a contiguous array for faster calculations
    radiant_eci = np.ascontiguousarray(radiant_eci)

    # Find the earliest point in time
    t0 = dropTimeOrigin(observations)

    # Stack the points of all stations which are not ignored, with the weights of their stations
    used_masks = [np.array(obs.ignore_list) == 0 for obs in observations]
    stat_eci = np.concatenate([np.reshape(obs.stat_eci_los, (-1, 3))[used] \
        for obs, used in zip(observations, used_masks)])
    meas_eci = np.concatenate([np.reshape(obs.meas_eci_los, (-1, 3))[used] \
        for obs, used in zip(observations, used_masks)])
    time_rel = np.concatenate([np.array(obs.time_data, dtype=np.float64)[used] \
        for obs, used in zip(observations, used_masks)]) - t0
    point_weights = np.repeat(np.array(weights, dtype=np.float64), \
        [np.count_nonzero(used) for used in used_masks])

    # Get the ECI coordinates of the projections of the measurement lines of sight on the radiant line
    _, rad_cpa, _ = findClosestPoints_vect(stat_eci, meas_eci, state_vect, radiant_eci)

    # Take the gravity drop across the path into account if the speeds of the meteor are given, tabulated over
    #   the used points only so that the ignored points do not change it
    if gravity and (gravity_vel is not None):

        if len(time_rel):

            drops = gravityDropVectors(gravityDropOrigin(observations, state_vect, radiant_eci, \
                gravity_vel, t0), radiant_eci, time_rel, gravity_vel, t0, gravity_factor, \
                air_rotation=air_rotation)

            _, rad_cpa, _ = findClosestPoints_vect(stat_eci, meas_eci, rad_cpa + drops, radiant_eci)

    # Take the vertical gravity drop into account
    #   Note: here we assume that the acceleration due to gravity is fixed at the given height,
    #   which might cause an offset of a few meters for events longer than 5 seconds
    elif gravity:

        # Compute the model point modified due to gravity, assuming zero vertical velocity
        if v0z is None:
            v0z = 0.0

        # Take the distance of the beginning of the meteor, or of each point itself if it is not given
        if r0 is None:
            r0_points = np.linalg.norm(rad_cpa, axis=1)
        else:
            r0_points = np.full(len(time_rel), r0, dtype=np.float64)

        # If the distance is 0, set it to 1 to avoid a division by zero
        r0_points[r0_points == 0] = 1.0

        rad_cpa_grav = applyGravityDrop_vect(rad_cpa, time_rel, r0_points, gravity_factor, v0z)
        _, rad_cpa, _ = findClosestPoints_vect(stat_eci, meas_eci, rad_cpa_grav, radiant_eci)


    # Calculate the unit vectors pointing from the stations to the points on the trajectory, which are not
    #   finite for lines of sight parallel to the line
    station_rays = rad_cpa - stat_eci
    with np.errstate(invalid='ignore'):
        station_rays = station_rays/np.linalg.norm(station_rays, axis=1)[:, None]

    # Calculate the angles between the observed LoS and the radiant line from the chords between the
    #   unit vectors, which is precise for small angles
    chords = np.linalg.norm(station_rays - meas_eci, axis=1)
    angles = 2*np.arcsin(np.minimum(chords/2, 1.0))

    # Smooth the angles near zero, as sqrt(angle**2 + smoothing**2) - smoothing written without the
    #   cancellation of the difference
    if smoothing > 0:
        angles = angles**2/(np.sqrt(angles**2 + smoothing**2) + smoothing)

    angle_sum = np.sum(point_weights*angles)
    weights_sum = 1e-10 + np.sum(point_weights)


    return angle_sum/weights_sum




def minimizeAngleCost(params, observations, weights=None, gravity=False, gravity_factor=1.0, v0z=None, \
    r0=None, gravity_vel=None, air_rotation=True, smoothing=0.0):
    """ A helper function for minimization of angle deviations. """

    state_vect, radiant_eci = np.hsplit(params, 2)
    
    return angleSumMeasurements2Line(observations, state_vect, radiant_eci, weights=weights, gravity=gravity,\
        gravity_factor=gravity_factor, v0z=v0z, r0=r0, gravity_vel=gravity_vel, air_rotation=air_rotation, \
        smoothing=smoothing)




def calcSpatialResidual(jdt_ref, jd, state_vect, radiant_eci, stat, meas, gravity=False, gravity_factor=1.0, \
                        v0z=None, r0=None, drop=None):
    """ Calculate horizontal and vertical residuals from the radiant line, for the given observed point.

    Arguments:
        jd: [float] Julian date
        state_vect: [3 element ndarray] ECI position of the state vector
        radiant_eci: [3 element ndarray] radiant direction vector in ECI
        stat: [3 element ndarray] position of the station in ECI
        meas: [3 element ndarray] line of sight from the station, in ECI

    Keyword arguments:
        gravity: [bool] Apply the correction for Earth's gravity.
        gravity_factor: [float] Factor by which the gravity correction will be multiplied. 1.0 by default.
        v0z: [float] Initial vertical velocity of the meteor. If None, 0.0 will be used.
        r0: [float] Distance of the beginning of the meteor from the centre of the Earth, for the gravity drop
            (see gravityDropReference). If None, the distance of the point itself is used.
        drop: [ndarray] ECI vector of the gravity drop across the path at the point (see gravityDropTable).
            If None, the point is dropped vertically with applyGravityDrop, using v0z and r0.

    Return:
        (hres, vres): [tuple of floats] Residuals in horizontal and vertical direction from the radiant line.

    """


    # Note:
    #   This function has been tested (without the gravity influence part) and it produces good results


    meas = vectNorm(meas)

    # Calculate closest points of approach (observed line of sight to radiant line) from the state vector
    obs_cpa, rad_cpa, d = findClosestPoints(stat, meas, state_vect, radiant_eci)

    # Apply the gravity drop
    if gravity:

        # Compute the relative time
        t_rel = 86400*(jd - jdt_ref)

        # Correct the point on the trajectory for gravity
        if v0z is None:
            v0z = 0.0
        if r0 is None:
            r0 = vectMag(rad_cpa)

        if drop is not None:
            rad_cpa_grav = rad_cpa + drop
        else:
            rad_cpa_grav = applyGravityDrop(rad_cpa, t_rel, r0, gravity_factor, v0z)

        # ###########################

        # # Calculate closest points of approach (observed line of sight to radiant line) from the gravity corrected
        # # point
        obs_cpa, rad_cpa, d = findClosestPoints(stat, meas, rad_cpa_grav, radiant_eci)

        # Works by creating a dummy point ON the gravity dropped trajectory, 
        # then re-doing the find closest points fit to get better CPA vectors.
        # Note that the find closest points algorithm doesn't care whether it uses the state vector or a random point
        # further down the trajectory AS LONG AS it's gravity corrected.


    # Vector pointing from the point on the trajectory to the point on the line of sight
    p = obs_cpa - rad_cpa

    # Calculate geographical coordinates of the point on the trajectory (rad_cpa)
    # Used for lat/long of local ENU reference frame.
    lat, lon, elev = cartesian2Geo(jd, *rad_cpa)

    # Derive radiant azim/elev
    rad_RA,rad_Dec = eci2RaDec(radiant_eci)
    rad_azim,rad_elev = raDec2AltAz(rad_RA, rad_Dec, jd, lat, lon)

    # Form an orthogonal right handed reference frame in ENU coordinates, with the x axis pointing to the
    #   radiant, the y axis along the horizon 90 deg counter-clockwise from it and the z axis as x cross y

    # Azimx points towards the radiant
    azimx = rad_azim
    elevx = rad_elev

    # If radiant elevation is in the zenith, set reference frame x-axis to zero degrees azimuth (North)
    if np.abs(np.pi/2.0 - elevx) <= 10e-13:
        azimx = 0

    # If looking at the radiant azimy will be on your left along the horizon  
    azimy = (azimx - np.pi/2.0)%(2*np.pi)
    elevy = 0.0            

    # If looking towards the radiant, azim z is behind you
    azimz = (azimx + np.pi)%(2*np.pi)
    elevz = (np.pi/2.0) - elevx

    # Normalize the z axis back into [-pi/2, pi/2] when an ascending radiant drops below the horizon
    if elevz > np.pi/2.0:
        elevz = np.pi - elevz
        azimz = (azimz + np.pi)%(2*np.pi)

    # Find RA and Dec points in the sky that the 3 axes point towards.        
    rax,decx = altAz2RADec_vect(azimx, elevx, jd, lat, lon)
    ray,decy = altAz2RADec_vect(azimy, elevy, jd, lat, lon)
    raz,decz = altAz2RADec_vect(azimz, elevz, jd, lat, lon)

    # From these create unit vectors in ECI coordinates
    hx_eci = raDec2ECI(rax, decx)
    hy_eci = raDec2ECI(ray, decy)
    vz_eci = raDec2ECI(raz, decz)

    #  Calculate dot products to resolve p into its components
    ehx = np.dot(p, hx_eci)
    ehy = np.dot(p, hy_eci)

    # Explanation of the residuals:
    # The vertical residuals have a positive sign for any "measured" CPA point lying above the plane of the
    # fitted (model) trajectory. The reference frame x-axis points towards the radiant, and as you look
    # down the trajectory (radiant behind you) the y-axis points to your right. The horizontal residual is
    # effectively the dot product with the y-axis which therefore has a positive sign for measured CPA's to
    # the right of the model trajectory. Since the CPA vector is calculated to be perpendicular to the x-axis,
    # the dot product of this is vanishingly small. We retain the form of square root of the x & y axes dot
    # products for completeness, and this would also become important if a velocity model was used. It is
    # also important that z = x^y for right-handed axes.
                                                    
    # Calculate horizontal residuals
    # Looking along the trajectory (radiant behind you, you're on top of the trajectory), 
    # positive residuals are to the right
    hres = np.sign(ehy)*np.hypot(ehx, ehy)

    # Calculate vertical residuals
    # Looking along the trajectory (radiant behind you, you're on top of the trajectory), 
    # positive residuals are upwards
    vres = np.dot(p, vz_eci)
                                                    
    return hres, vres



def lineFuncLS(params, x, y, weights):
    """ Line defined by slope and intercept. Version for least squares.
    
    Arguments:
        params: [list] Line parameters 
        x: [float] Independent variable
        y: [float] Estimated values

    Keyword arguments:
        weight: [float] Weight of the residual.

    Return:
        [float]: line given by (m, k) evaluated at x

    """

    # Compute the residuals and apply weights (sqrt of weights is takes because the value will be squared in
    #   the LS function)
    return (lineFunc(x, *params) - y)*np.sqrt(weights)



# Smallest slow-down of a meteor which is described with the Jacchia model (m/s)
JACCHIA_DECEL_MIN = 1.0



def jacchiaLagFunc(t, a1, a2):
    """ Jacchia (1955) model for modeling lengths along the trail of meteors, modified to fit the lag (length 
        along the trail minus the linear part, estimated by fitting a line to the first part of observations, 
        where the length is still linear) instead of the length along the trail. 
    
    Arguments:
        t: [float] time in seconds at which the Jacchia function will be evaluated
        a1: [float] 1st acceleration term
        a2: [float] 2nd acceleration term

    Return:
        [float] Jacchia model defined by a1 and a2, estimated at point in time t

    """

    return -np.abs(a1)*np.exp(np.abs(a2)*t)



def jacchiaLengthFunc(t, a1, a2, v_init, k):
    """ Jacchia (1955) model for modelling lengths along the trail of meteors. 
    
    Arguments:
        t: [float] Time in seconds at which the Jacchia function will be evaluated.
        a1: [float] 1st deceleration term.
        a2: [float] 2nd deceleration term.
        v_init: [float] Initial velocity in m/s.
        k: [float] Initial offset in length.

    Return:
        [float] Jacchia model defined by a1 and a2, estimated at point in time t.

    """


    return k + v_init*t - np.abs(a1)*np.exp(np.abs(a2)*t)



def jacchiaVelocityFunc(t, a1, a2, v_init):
    """ Derivation of the Jacchia (1955) model, used for calculating velocities from the fitted model. 
    
    Arguments:
        t: [float] Time in seconds at which the Jacchia function will be evaluated.
        a1: [float] 1st deceleration term.
        a2: [float] 2nd deceleration term.
        v_init: [float] Initial velocity in m/s.

    Return:
        [float] velocity at time t

    """

    return v_init - np.abs(a1*a2)*np.exp(np.abs(a2)*t)



def fitJacchiaLagPoints(time_data, lag_data):
    """ Fit the Jacchia (1955) model to measured points of the lag.

    Arguments:
        time_data: [ndarray] Times of the points (s).
        lag_data: [ndarray] Lag of the points (m).

    Return:
        [ndarray] Parameters a1 (m) and a2 (1/s) of jacchiaLagFunc(), 0 if there is no deceleration.
    """

    # Start with no deceleration, and if the fit stays there, with a deceleration which grows 50 times over
    #   the track
    a2_start = 4.0/max(np.ptp(time_data), 1e-3)
    a1_start = max(-lag_data[np.argmax(time_data)], 1.0)*np.exp(-a2_start*np.max(time_data))

    for p0 in ([0.0, 0.0], [a1_start, a2_start]):

        try:
            jacchia_fit, _ = scipy.optimize.curve_fit(jacchiaLagFunc, time_data, lag_data, p0=p0)

        # If the maximum number of iterations has been reached, leave out the deceleration
        except RuntimeError:
            jacchia_fit = np.zeros(2)

        if np.all(jacchia_fit != 0):
            break

    return np.abs(jacchia_fit)



def fitJacchiaVelocity(time_data, vel_data, v_init):
    """ Describe a velocity profile with the Jacchia (1955) model, so that it can be computed from the initial
        velocity and two parameters with jacchiaVelocityFunc(). The velocity at the end is exact, and between
        the beginning and the end it is the closest one which the exponential function allows.

    Arguments:
        time_data: [ndarray] Times of the profile (s), ascending.
        vel_data: [ndarray] Velocities at these times (m/s).
        v_init: [float] Initial velocity (m/s).

    Return:
        [ndarray] Parameters a1 (m) and a2 (1/s), 0 if there is no deceleration.
    """

    decel_data = v_init - vel_data
    decel_end = decel_data[-1]
    time_end = time_data[-1]
    duration = time_end - time_data[0]

    if (duration <= 0) or (decel_end < JACCHIA_DECEL_MIN):
        return np.zeros(2)

    def _decelResidual(log_a2):
        return np.sum((decel_end*np.exp(np.exp(log_a2)*(time_data - time_end)) - decel_data)**2)

    # Fit how fast the deceleration grows towards the end
    a2 = np.exp(scipy.optimize.minimize_scalar(_decelResidual, method='bounded', \
        bounds=(np.log(0.01/duration), np.log(50.0/duration)), options={'xatol': 1e-6}).x)

    return np.array([decel_end*np.exp(-a2*time_end)/a2, a2])



def checkWeights(observations, weights):
    """ Check weight values and make sure they can be used. """

    # If the weights were not given, use 1 for every weight
    if weights is None:
        weights = np.ones(len(observations))

        # Set weights for stations that are not used to 0
        weights = np.array([w if (observations[i].ignore_station == False) else 0 \
            for i, w in enumerate(weights)])

    # Make sure there are weights larger than 0
    if sum(weights) <= 0:
        weights = np.ones(len(observations))

        # Set weights for stations that are not used to 0
        weights = np.array([w if (observations[i].ignore_station == False) else 0 \
            for i, w in enumerate(weights)])


    return weights



def pairTimingPoints(obs1, obs2, time1, time2):
    """ Take the points of two stations whose times are compared in the timing residuals. The points of the
        second station are compared to the times of the first station interpolated at their lengths.

    Arguments:
        obs1: [ObservedPoints object] First station.
        obs2: [ObservedPoints object] Second station.
        time1: [ndarray] Times of all points of the first station, with its time offset (s).
        time2: [ndarray] Times of all points of the second station, with its time offset (s).

    Return:
        (time1, len1, time2, len2): [tuple] Times (s) and lengths (m) of the used points of the first station,
            and of the points of the second station which are compared to them, or None if fewer than 4 points
            of the second station are within the lengths of the first station.
    """

    # Exclude ignored points
    len1 = obs1.state_vect_dist[obs1.ignore_list == 0]
    time1 = time1[obs1.ignore_list == 0]
    len2 = obs2.state_vect_dist[obs2.ignore_list == 0]
    time2 = time2[obs2.ignore_list == 0]

    # Find common points in length between both stations
    common_pts = np.where((len2 >= np.min(len1)) & (len2 <= np.max(len1)))


    # Do not compare the stations if there is no, or almost no overlap
    if len(common_pts[0]) < 4:
        return None


    # Take only the common points
    time2 = time2[common_pts]
    len2 = len2[common_pts]


    # If there are any excluded points in the reference observations, do not take their
    # pairs from the other site into consideration
    if obs1.excluded_indx_range:

        # Extract excluded indices
        excluded_indx_min, excluded_indx_max = obs1.excluded_indx_range

        # Get the range of lengths inside the exclusion zone
        len1_excluded_min = len1[excluded_indx_min]
        len1_excluded_max = len1[excluded_indx_max]

        # Select only those lengths in the other station which are outside the exclusion zone
        temp_arr = np.c_[time2, len2]
        temp_arr = temp_arr[~((temp_arr[:, 1] >= len1_excluded_min) \
            & (temp_arr[:, 1] <= len1_excluded_max))]

        time2, len2 = temp_arr.T


    return time1, len1, time2, len2



def comparedStationPairs(observations, weights=None):
    """ Find the pairs of used stations whose times are compared in the timing residuals, with at least one
        point and a weight.

    Arguments:
        observations: [list] A list of ObservedPoints objects.

    Keyword arguments:
        weights: [list] A list of statistical weights for every station. None by default, in which case the
            used stations have equal weights.

    Return:
        [list] Pairs of indices of the stations whose times are compared.
    """

    weights = checkWeights(observations, weights)

    compared_pairs = []
    for i, obs1 in enumerate(observations):
        for j, obs2 in enumerate(observations):

            if (j <= i) or obs1.ignore_station or obs2.ignore_station:
                continue

            pair_points = pairTimingPoints(obs1, obs2, obs1.time_data, obs2.time_data)

            # Take the pair only if a point is compared and the pair has a weight in the residuals
            if (pair_points is not None) and len(pair_points[2]) and (weights[i]*weights[j] > 0):
                compared_pairs.append((i, j))


    return compared_pairs



def numOffsetsAtLimit(observations, time_dict, time_offsets, max_toffset):
    """ Count the used stations whose estimated time offset is at the maximum time offset.

    Arguments:
        observations: [list] A list of ObservedPoints objects.
        time_dict: [dict] Time offset status of every station, True if the offset is estimated.
        time_offsets: [ndarray] Time offset of every station (s).
        max_toffset: [float] Maximum time offset (s).

    Return:
        [int] Number of used stations whose estimated time offset is at the maximum time offset.
    """

    return len([obs for obs, t_diff in zip(observations, time_offsets) if (not obs.ignore_station) \
        and isinstance(time_dict[str(obs.station_id)], bool) and np.isclose(np.abs(t_diff), max_toffset)])



def timingResiduals(params, observations, time_dict, weights=None, ret_stddev=False):
    """ Calculate the sum of absolute differences between timings of given stations using the length from
        respective stations.
    
    Arguments:
        params: [ndarray] Timing differences from the reference station (NOTE: reference station should NOT be 
            in this list).
        observations: [list] A list of ObservedPoints objects.
        time_dict: [dict] A dictionary of timing differences for every station. The keys are station IDs and
            the values are timing differences. If a fixed time difference is not given for a station, the
            timing difference is set to 0.

    Keyword arguments:
        weights: [list] A list of statistical weights for every station.
        ret_stddev: [bool] Returns the standard deviation instead of the cost function.
    
    Return:
        [float] Average absolute difference between the timings from all stations using the length for
            matching.

    """

    # Make sure weight values are OK
    weights = checkWeights(observations, weights)

    stat_count = 0

    state_vect_distances = []

    # Go through observations from all stations
    for i, obs in enumerate(observations):

        # Check if the station has a given fixed time offset and assign it
        if not isinstance(time_dict[str(obs.station_id)], bool):
            t_diff = time_dict[str(obs.station_id)]

        else:
            # Take the estimated time difference for all other stations
            t_diff = params[stat_count]
            stat_count += 1

        # Calculate the shifted time
        time_shifted = obs.time_data + t_diff

        # Add length to length list
        state_vect_distances.append([time_shifted,  obs.state_vect_dist])



    cost_sum = 0
    cost_point_count = 0
    weights_sum = 1e-10

    # Keep track of stations with confirmed overlaps
    confirmed_overlaps = []

    # Go through all pairs of observations (i.e. stations)
    for i in range(len(observations)):

        # Skip ignored stations
        if observations[i].ignore_station:
            continue

        for j in range(len(observations)):
            
            # Skip ignored stations
            if observations[j].ignore_station:
                continue


            # Skip pairing the same observations again
            if j <= i:
                continue

            # Take the points of both stations which are compared, skipping the pair if there is no, or almost
            #   no overlap
            pair_points = pairTimingPoints(observations[i], observations[j], state_vect_distances[i][0], \
                state_vect_distances[j][0])
            if pair_points is None:
                continue


            # Keep track of stations with confirmed overlaps
            confirmed_overlaps.append(observations[i].station_id)
            confirmed_overlaps.append(observations[j].station_id)

            time1, len1, time2, len2 = pair_points


            # Interpolate the first (i.e. reference length)
            len1_interpol = scipy.interpolate.interp1d(len1, time1)

            # Calculate the residuals using smooth approximation of L1 (absolute value) cost
            z = (len1_interpol(len2) - time2)**2

            # Calculate the cost function sum
            cost_sum += weights[i]*weights[j]*np.sum(2*(np.sqrt(1 + z) - 1))

            # Add the weight sum
            weights_sum += weights[i]*weights[j]

            # Add the total number of points to the cost counter
            cost_point_count += len(z)


    # Exclude stations with no time overlap with other stations
    if (len(observations) > 2):
        confirmed_overlaps = list(set(confirmed_overlaps))
        for obs in observations:
            if obs.station_id not in confirmed_overlaps:
                obs.ignore_station = True
                obs.ignore_list = np.ones(len(obs.time_data), dtype=np.uint8)


    # If no points were compared, return infinite
    if cost_point_count == 0:
        return np.inf

    # Calculate the standard deviation of the fit
    dist_stddev = np.sqrt(cost_sum/weights_sum/cost_point_count)

    if ret_stddev:

        # Returned for reporting the goodness of fit
        return dist_stddev

    else:

        # Returned for minimization
        return cost_sum/weights_sum/cost_point_count



# How many times to continue a line of sight minimization which ran out of function evaluations
LOS_CONTINUE_RUNS = 3



def stateVectorDiverged(new, old, limit=0.1):
    """ Check if the minimization took the state vector far from where it started. The move is measured
        relative to the magnitude of the state vector, because relative to each coordinate it is large for
        any small move when the coordinate is near 0.

    Arguments:
        new: [ndarray] (x, y, z) ECI coordinates of the minimized state vector (meters).
        old: [ndarray] (x, y, z) ECI coordinates of the initial state vector (meters).

    Keyword arguments:
        limit: [float] Largest move which is not a divergence, as a fraction of the magnitude of the initial
            state vector. 0.1 by default.

    Return:
        [bool] True if the state vector diverged.

    """

    return vectMag(new - old)/vectMag(old) > limit



def moveStateVector(state_vect, radiant_eci, observations):
    """ Moves the state vector position along the radiant line until it is before any points which are
        projected on it. This is used to make sure that lengths and lags are properly calculated.
    
    Arguments:
        state_vect: [ndarray] (x, y, z) ECI coordinates of the initial state vector (meters).
        radiant_eci: [ndarray] (x, y, z) components of the unit radiant direction vector.
        observations: [list] A list of ObservationPoints objects which hold measurements from individual
            stations.

    Return:
        rad_cpa_beg: [ndarray] (x, y, z) ECI coordinates of the beginning point of the trajectory.

    """

    rad_cpa_list = []
    radiant_ang_dist_list = []

    # Go through all non-ignored observations from all stations
    nonignored_observations = [obstmp for obstmp in observations if not obstmp.ignore_station]
    for obs in nonignored_observations:

        # Take the first point which is not ignored
        used_picks = np.flatnonzero(np.array(obs.ignore_list) == 0)
        first = used_picks[0] if len(used_picks) else 0

        # Calculate closest points of approach (observed line of sight to radiant line) of the first point
        # on the trajectory across all stations
        _, rad_cpa, _ = findClosestPoints(obs.stat_eci_los[first], obs.meas_eci_los[first], state_vect, \
            radiant_eci)

        rad_cpa_list.append(rad_cpa)


        # Compute angular distance from the first point to the radiant
        rad_ang_dist = angleBetweenVectors(radiant_eci, vectNorm(rad_cpa))
        radiant_ang_dist_list.append(rad_ang_dist)

        

    # # Choose the state vector with the largest height
    # rad_cpa_beg = rad_cpa_list[np.argmax([vectMag(rad_cpa_temp) for rad_cpa_temp in rad_cpa_list])]

    # Choose the state vector as the point of initial observation closest to the radiant
    rad_cpa_beg = rad_cpa_list[np.argmin([rad_ang_dist for rad_ang_dist in radiant_ang_dist_list])]


    return np.ascontiguousarray(rad_cpa_beg)



# Size of the first simplex of the line-of-sight fit, as a move of the line at the ends of the meteor (m)
LOS_SIMPLEX_SIZE = 100.0

# Size of the simplex at which a Nelder-Mead minimization of the line-of-sight fit stops (m)
LOS_SIMPLEX_TOLERANCE = 1e-3

# Largest move of the line by a fresh simplex at which the line-of-sight fit has converged (m)
LOS_RESTART_TOLERANCE = 1e-2

# Largest number of fresh simplices in the line-of-sight fit
LOS_MAX_SIMPLICES = 10

# Steps of the fresh simplices, along the coordinates and turned by a Hadamard matrix, used in turn
LOS_SIMPLEX_DIRECTIONS = [np.eye(4), 0.5*np.array([[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0], \
    [1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, 1.0]])]

# Smoothings of the angles of the line-of-sight fit near zero, in the minimizations before the exact one
#   (arcsec)
LOS_SMOOTHING = [10.0, 1.0, 0.1, 0.01]



def lineFrame(state_vect, radiant_eci, observations):
    """ Make a frame of the four degrees of freedom of a line: two rotations about the middle of the meteor
        and two shifts across the line, all as moves of the line at the ends of the meteor (m).

    Arguments:
        state_vect: [ndarray] (x, y, z) ECI coordinates of a point on the line (meters).
        radiant_eci: [ndarray] (x, y, z) components of the radiant direction vector.
        observations: [list] A list of ObservationPoints objects which hold measurements from individual
            stations.

    Return:
        (middle, half_length, radiant, axes):
            - middle: [ndarray] ECI coordinates of the middle of the observed part of the meteor (meters).
            - half_length: [float] Half of the length of the observed part of the meteor (meters).
            - radiant: [ndarray] Unit radiant vector of the line.
            - axes: [ndarray] Two unit vectors perpendicular to the radiant, as rows.
    """

    radiant = vectNorm(radiant_eci)

    # Project the first and the last used point of every used station on the line
    distances = []
    for obs in observations:

        if obs.ignore_station:
            continue

        used = np.where(np.array(obs.ignore_list) == 0)[0]
        if len(used) == 0:
            continue

        for i in (used[0], used[-1]):
            _, rad_cpa, _ = findClosestPoints(obs.stat_eci_los[i], obs.meas_eci_los[i], state_vect, radiant)
            distance = np.dot(rad_cpa - state_vect, radiant)

            # Skip a line of sight parallel to the line
            if np.isfinite(distance):
                distances.append(distance)

    # Take the middle of the observed part, and keep the half length above 1 m
    middle = np.array(state_vect, dtype=np.float64)
    half_length = 1.0
    if distances:
        middle = state_vect + radiant*(min(distances) + max(distances))/2
        half_length = max((max(distances) - min(distances))/2, 1.0)

    # Choose two axes perpendicular to the radiant
    reference = np.array([1.0, 0.0, 0.0])
    if np.abs(radiant[0]) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])

    axis_1 = vectNorm(np.cross(radiant, reference))
    axis_2 = np.cross(radiant, axis_1)


    return middle, half_length, radiant, np.array([axis_1, axis_2])



def lineFromFrame(coords, frame):
    """ Compute the line at the given coordinates of a frame made by lineFrame.

    Arguments:
        coords: [ndarray] Rotation (2) and shift (2) of the line, as moves at the ends of the meteor (meters).
        frame: [tuple] Frame of the coordinates, as returned by lineFrame.

    Return:
        [ndarray] ECI coordinates of a point on the line (meters) and the unit radiant vector, joined.
    """

    middle, half_length, radiant, axes = frame

    return np.r_[middle + np.dot(coords[2:], axes), vectNorm(radiant + np.dot(coords[:2], axes)/half_length)]



def nelderMeadLineRestarts(fun, x0, args, maxfev=None, fun_kwargs=None):
    """ Minimize a cost of a line with Nelder-Mead over the four coordinates of a line frame (see lineFrame),
        restarted with a fresh simplex until two in a row move the line by less than LOS_RESTART_TOLERANCE
        (see nelderMeadLine).

    Arguments:
        fun: [function] Cost of the line, called as fun(params, *args, **fun_kwargs), where params are the ECI
            coordinates of a point on the line (meters) and the radiant vector, joined.
        x0: [ndarray] Initial parameters of the line.
        args: [tuple] Arguments of the cost, starting with the list of ObservationPoints objects.

    Keyword arguments:
        maxfev: [int] Largest number of evaluations of the cost in all minimizations. None by default, when
            each minimization has the limit of the Nelder-Mead method of scipy.
        fun_kwargs: [dict] Keyword arguments of the cost. None by default.

    Return:
        [OptimizeResult] Result of the last Nelder-Mead minimization, with the parameters of the line and the
            iterations and evaluations of all minimizations. If the line still moved after LOS_MAX_SIMPLICES
            fresh simplices, the message says so.
    """

    if fun_kwargs is None:
        fun_kwargs = {}

    observations = args[0]
    params = np.array(x0, dtype=np.float64)
    simplex_size = LOS_SIMPLEX_SIZE
    still_runs = 0
    nit = 0
    nfev = 0

    for i in range(LOS_MAX_SIMPLICES):

        # Start from a fresh simplex around the current line
        frame = lineFrame(params[:3], params[3:], observations)
        directions = LOS_SIMPLEX_DIRECTIONS[i%len(LOS_SIMPLEX_DIRECTIONS)]
        simplex = np.vstack([np.zeros(4), simplex_size*directions])

        # Stop each minimization on the size of the simplex only
        options = {'initial_simplex': simplex, 'xatol': LOS_SIMPLEX_TOLERANCE, 'fatol': np.inf}

        # Give each minimization the evaluations which are left
        if maxfev is not None:
            options['maxfev'] = maxfev - nfev

        solution = scipy.optimize.minimize(lambda coords: fun(lineFromFrame(coords, frame), *args, \
            **fun_kwargs), np.zeros(4), method='Nelder-Mead', options=options)

        nit += solution.nit
        nfev += solution.nfev
        params = lineFromFrame(solution.x, frame)

        # Stop when no evaluations are left, or a minimization ran out of them
        if ((maxfev is not None) and (nfev >= maxfev)) or (not solution.success):
            break

        # Stop when two fresh simplices in a row converged without moving the line
        move = np.max(np.abs(solution.x))
        if solution.success and (move < LOS_RESTART_TOLERANCE):
            still_runs += 1
        else:
            still_runs = 0

        if still_runs >= 2:
            break

        # Scale the next simplex to the last move
        simplex_size = min(max(10*move, 1.0), LOS_SIMPLEX_SIZE)

    # Say when the line still moved after the last fresh simplex, which is kept as it lowered the cost
    if solution.success and (still_runs < 2):
        solution.message = "The line still moved after {:d} fresh simplices".format(LOS_MAX_SIMPLICES)

    solution.x = params
    solution.nit = nit
    solution.nfev = nfev


    return solution



def nelderMeadLine(fun, x0, args=(), maxfev=None, smoothing=None, **kwargs):
    """ Minimize a cost of a line with Nelder-Mead over the four coordinates of a line frame (see lineFrame).
        It is given to scipy.optimize.minimize as the method. With the six parameters of a state vector and a
        radiant, the simplex can collapse and stop short of the minimum (McKinnon 1998). The minimization is
        therefore restarted with a fresh simplex (Kelley 1999) until two in a row move the line by less than
        LOS_RESTART_TOLERANCE (see nelderMeadLineRestarts).

        The sum of the angles between the lines of sight and the line has a kink where an angle is zero, at
        which the simplex can also stop short of the minimum. The cost is therefore first minimized with the
        angles smoothed near zero by decreasing amounts (see angleSumMeasurements2Line), each time from the
        minimum of the one before, and then exactly.

        References:
            McKinnon, K. I. M. (1998). Convergence of the Nelder-Mead simplex method to a nonstationary
                point. SIAM Journal on Optimization, 9(1), 148-158.
            Kelley, C. T. (1999). Detection and remediation of stagnation in the Nelder-Mead algorithm using
                a sufficient decrease condition. SIAM Journal on Optimization, 10(1), 43-55.

    Arguments:
        fun: [function] Cost of the line, called as fun(params, *args), where params are the ECI coordinates
            of a point on the line (meters) and the radiant vector, joined. With the smoothing, it is also
            called as fun(params, *args, smoothing=smoothing), with the smoothing of the angles (rad).
        x0: [ndarray] Initial parameters of the line.

    Keyword arguments:
        args: [tuple] Arguments of the cost, starting with the list of ObservationPoints objects. It must
            be given.
        maxfev: [int] Largest number of evaluations of the cost in all minimizations. None by default, when
            each minimization has the limit of the Nelder-Mead method of scipy.
        smoothing: [list] Smoothings of the angles in the minimizations before the exact one (arcsec). None
            by default, when LOS_SMOOTHING is used. An empty list minimizes the exact cost only.
        kwargs: [dict] Other arguments given by scipy.optimize.minimize, not used.

    Return:
        [OptimizeResult] Result of the last Nelder-Mead minimization of the exact cost, with the point on the
            line moved to the beginning of the meteor, a unit radiant vector, and the iterations and
            evaluations of all minimizations. Its cost is never higher than at the start, which is returned
            if no minimization lowered it. If the line still moved after LOS_MAX_SIMPLICES fresh simplices,
            the success of the last minimization is kept and the message says so.
    """

    if smoothing is None:
        smoothing = LOS_SMOOTHING

    observations = args[0]

    # Compute the cost at the start, which the result must not exceed
    start_params = np.array(x0, dtype=np.float64)
    start_cost = fun(start_params, *args)
    nfev = 1
    nit = 0

    # Minimize the smoothed costs in turn, each with at most half of the evaluations which are left
    params = start_params
    for smoothing_arcsec in smoothing:

        maxfev_stage = None
        if maxfev is not None:
            maxfev_stage = (maxfev - nfev)//2

            if maxfev_stage < 1:
                break

        solution = nelderMeadLineRestarts(fun, params, args, maxfev=maxfev_stage, \
            fun_kwargs={'smoothing': np.radians(smoothing_arcsec/3600)})

        nit += solution.nit
        nfev += solution.nfev
        params = solution.x

    # Minimize the exact cost from the minimum of the last smoothed cost
    solution = nelderMeadLineRestarts(fun, params, args, maxfev=(None if maxfev is None else maxfev - nfev))
    nit += solution.nit
    nfev += solution.nfev
    params = solution.x

    # Keep the start if the minimizations did not lower its cost
    if np.isfinite(start_cost) and (not (solution.fun <= start_cost)):
        params = np.r_[start_params[:3], vectNorm(start_params[3:])]
        solution.fun = start_cost

    # Return the line with the state vector at the beginning of the meteor
    params[:3] = moveStateVector(params[:3], params[3:], observations)
    solution.x = params
    solution.nit = nit
    solution.nfev = nfev


    return solution



# Largest number of line frames made around the solution of the least squares line-of-sight fit
LOS_LSQ_MAX_FRAMES = 5

# Step of the numerical derivatives of the least squares line-of-sight fit, as a move of the line at the ends
#   of the meteor (m)
LOS_LSQ_DIFF_STEP = 1e-3

# Scale of the Huber loss of the least squares line-of-sight fit, in standard deviations of the residuals, for
#   which the fit keeps 95% of the efficiency of least squares with normal errors (Huber 1964)
LOS_HUBER_K = 1.345

# Unit of the residuals in the least squares line-of-sight fit (1 arcsec in radians), so that the tolerances
#   of scipy.optimize.least_squares, which are absolute for the gradient, act at the scale of the residuals
LOS_LSQ_RESIDUAL_UNIT = np.radians(1.0/3600)

# Points along a line of sight at which its refraction is integrated (m), closely spaced in the dense air near
#   the station and logarithmically spaced out beyond the air, with their trapezoidal weights
REFRACTION_PATH = np.r_[np.linspace(0.0, 20e3, 201)[:-1], np.geomspace(20e3, 3000e3, 300)]
REFRACTION_WEIGHTS = np.convolve(np.diff(REFRACTION_PATH), [0.5, 0.5])



def meteorRefraction(elev, dist, ele, scale=None):
    """ Compute how much to raise the elevations of points at finite distances that had the refraction of a
        star removed, as RMS's astrometry removes it from every pick. The light of a meteor crosses only the
        air below it, so it is bent less. The straight line to a point at distance D is
        (1/D) int_0^D (D - s) k ds from the arrival direction, and a star int_0^inf k ds, with k the curvature
        of the ray at distance s.
        k is integrated to first order along the apparent line of sight over a spherical Earth, in the ISA
        atmosphere (troposphere, isothermal above 11 km). The refraction of a star is the one RMS removes:
        Bennett's formula of the apparent elevation, times a scale for the station's height.

    Arguments:
        elev: [ndarray] Elevations with the refraction of a star removed (radians).
        dist: [ndarray] Distances from the station to the points (m).
        ele: [float] Height of the station above sea level (m).

    Keyword arguments:
        scale: [float] Scale of Bennett's formula the refraction was removed with, as the ECSV file gives it
            (refraction_scale). None by default, for the air density at the station's height, as RMS scales
            it.

    Return:
        [ndarray] Corrections to add to the elevations (radians).
    """

    if scale is None:
        scale = (1 - 2.25577e-5*ele)**4.25588

    # Find the apparent elevation and the refraction of a star there, held below -0.5 deg as RMS holds it, in
    #   20 steps which give it to double precision as each shrinks the error at least 4 times
    elev = np.asarray(elev, dtype=np.float64)
    elev_app = np.copy(elev)
    for _ in range(20):
        elev_deg = np.maximum(np.degrees(elev_app), -0.5)
        refraction = scale*np.radians(1.0/np.tan(np.radians(elev_deg + 7.31/(elev_deg + 4.4)))/60)
        elev_app = elev + refraction
    elev_app = elev_app[:, None]

    # Compute the weighted curvature of the ray along the line of sight, as the height gradient of the air
    #   density times the sine of the zenith angle (r0 cos(elev)/r)
    r = np.sqrt((6371e3 + ele)**2 + REFRACTION_PATH**2 + 2*(6371e3 + ele)*REFRACTION_PATH*np.sin(elev_app))
    ht = r - 6371e3
    density_gradient = np.where(ht < 11e3, 9.6003e-5*np.clip(1 - 2.25577e-5*ht, 0, None)**3.25588, \
        4.6845e-5*np.exp(-(ht - 11e3)/6341.62))
    curvature = density_gradient*np.cos(elev_app)/r*REFRACTION_WEIGHTS

    # Take the fraction of the star's refraction which bends the line to each point (all of it at infinity)
    dist = np.where(np.isfinite(dist) & (np.asarray(dist) > 0), dist, np.inf)[:, None]
    fraction = np.sum(curvature*np.clip(1 - REFRACTION_PATH/dist, 0, None), axis=1)/np.sum(curvature, axis=1)

    return (1 - fraction)*refraction



def _resolveLosWeights(observations, weights):
    """ Resolve station weights for line-of-sight fitting, falling back to unity on non-ignored stations.

    Arguments:
        observations: [list] List of ObservedPoints objects.
        weights: [list or None] Station statistical weights, or None.

    Return:
        [ndarray] Non-negative float64 weights, one per station.
    """

    if (weights is None) or (sum(weights) <= 0):
        weights = np.array([1.0 if (not obs.ignore_station) else 0.0 for obs in observations], \
            dtype=np.float64)
    else:
        weights = np.array(weights, dtype=np.float64)

    return weights



def angleResidualsMeasurements2Line(observations, state_vect, radiant_eci, weights=None, gravity=False, \
    gravity_factor=1.0, v0z=None, r0=None, gravity_vel=None, air_rotation=True):
    """ Compute the signed angles between the lines of sight and the radiant line, the residuals of the least
        squares line-of-sight fit. The angle of each point is taken between its line of sight and the plane
        through its station which holds the (dropped) line, i.e. across the line as seen from the station. It
        equals the unsigned angle of angleSumMeasurements2Line to third order, with a sign, so the residuals
        vary smoothly with the line. Each residual is multiplied by the square root of its station weight.

    Arguments:
        observations: [list] A list of ObservedPoints objects containing meteor observations.
        state_vect: [3 element ndarray] ECI position of a point on the line (meters).
        radiant_eci: [3 element ndarray] 3D vector of the radiant in ECI coordinates.

    Keyword arguments:
        weights: [list] Statistical weights for every station. None by default.
        gravity: [bool] If True, the gravity drop is taken into account. False by default.
        gravity_factor: [float] Factor by which the gravity correction is multiplied. 1.0 by default.
        v0z: [float] Initial vertical velocity of the meteor (m/s). If None, 0.0 is used.
        r0: [float] Distance of the beginning of the meteor from the centre of the Earth (meters). If None,
            the distance of each point is used.
        gravity_vel: [tuple] Speeds of the meteor against time (see Trajectory.gravity_vel), with which the
            drop is computed across the path and slowed by drag (see gravityDropTable). None by default.
        air_rotation: [bool] Take the drag against the rotating air into account in the drop across the path.
            True by default.

    Return:
        [ndarray] Signed weighted residuals of all used points of the weighted stations (radians).
    """

    weights = _resolveLosWeights(observations, weights)

    # Normalize radiant and place state vector at the beginning of the trajectory
    radiant_eci = np.ascontiguousarray(vectNorm(np.asarray(radiant_eci, dtype=np.float64)))
    state_vect = np.ascontiguousarray(np.asarray(state_vect, dtype=np.float64))
    state_vect = moveStateVector(state_vect, radiant_eci, observations)

    # Take the gravity drop origin from the first time of the used stations
    t0 = dropTimeOrigin(observations)

    # Stack used points from stations with positive weight only
    active = [(obs, weights[i], np.asarray(obs.ignore_list) == 0) \
        for i, obs in enumerate(observations) if weights[i] > 0]
    counts = [int(np.count_nonzero(used)) for _, _, used in active]
    if sum(counts) == 0:
        return np.empty(0, dtype=np.float64)

    stat_eci = np.concatenate([np.reshape(obs.stat_eci_los, (-1, 3))[used] for obs, _, used in active])
    meas_eci = np.concatenate([np.reshape(obs.meas_eci_los, (-1, 3))[used] for obs, _, used in active])
    time_rel = np.concatenate([np.asarray(obs.time_data, dtype=np.float64)[used] \
        for obs, _, used in active]) - t0
    point_weights = np.repeat(np.array([w for _, w, _ in active], dtype=np.float64), counts)

    # Project measurement lines of sight onto the radiant line
    _, rad_cpa, _ = findClosestPoints_vect(stat_eci, meas_eci, state_vect, radiant_eci)

    # Apply gravity and rotating-air drop across the path when speed curve is given
    if gravity and (gravity_vel is not None):
        drops = gravityDropVectors(gravityDropOrigin(observations, state_vect, radiant_eci, gravity_vel, \
            t0), radiant_eci, time_rel, gravity_vel, t0, gravity_factor, air_rotation=air_rotation)
        rad_cpa = rad_cpa + drops

    # Otherwise apply the vertical gravity drop
    elif gravity:
        if v0z is None:
            v0z = 0.0

        if r0 is None:
            r0_points = np.linalg.norm(rad_cpa, axis=1)
        else:
            r0_points = np.full(len(time_rel), r0, dtype=np.float64)

        r0_points[r0_points == 0] = 1.0
        rad_cpa = applyGravityDrop_vect(rad_cpa, time_rel, r0_points, gravity_factor, v0z)

    # Compute the normal of the plane through each station holding the shifted radiant line
    normals = np.cross(rad_cpa - stat_eci, radiant_eci)
    norms = np.linalg.norm(normals, axis=1)
    good = norms > 0.0

    # Calculate the signed angle between each line of sight and its station-line plane
    sin_angles = np.zeros(len(norms), dtype=np.float64)
    sin_angles[good] = np.einsum('ij,ij->i', meas_eci[good], normals[good])/norms[good]
    residuals = np.sqrt(point_weights)*np.arcsin(np.clip(sin_angles, -1.0, 1.0))

    return residuals



def minimizeAngleResiduals(params, observations, weights=None, gravity=False, gravity_factor=1.0, v0z=None, \
    r0=None, gravity_vel=None, air_rotation=True):
    """ Helper function for least squares minimization of signed angle deviations, with the arguments of
        minimizeAngleCost.
    """

    state_vect, radiant_eci = np.hsplit(params, 2)

    return angleResidualsMeasurements2Line(observations, state_vect, radiant_eci, weights=weights, \
        gravity=gravity, gravity_factor=gravity_factor, v0z=v0z, r0=r0, gravity_vel=gravity_vel, \
        air_rotation=air_rotation)



def residualStations(observations, weights=None):
    """ Find the station index of every residual returned by angleResidualsMeasurements2Line.

    Arguments:
        observations: [list] A list of ObservedPoints objects.

    Keyword arguments:
        weights: [list] Statistical weights for every station. None by default.

    Return:
        [ndarray] Index of the station of every residual in observations.
    """

    weights = _resolveLosWeights(observations, weights)

    stations = []
    for i, obs in enumerate(observations):
        if weights[i] > 0:
            stations += [i]*int(np.count_nonzero(np.asarray(obs.ignore_list) == 0))

    return np.array(stations, dtype=int)



def fitLineFrames(params, args, loss='linear', f_scale=1.0, maxfev=None):
    """ Fit a line to the residuals of angleResidualsMeasurements2Line with scipy.optimize.least_squares over
        the four coordinates of a line frame, updated around the solution until the move is below
        LOS_RESTART_TOLERANCE.

    Arguments:
        params: [ndarray] Initial line parameters (ECI state vector and radiant vector joined).
        args: [tuple] Arguments of minimizeAngleResiduals, starting with observations.

    Keyword arguments:
        loss: [str] Loss function of scipy.optimize.least_squares. 'linear' by default.
        f_scale: [float] Loss scale in units of LOS_LSQ_RESIDUAL_UNIT. 1.0 by default.
        maxfev: [int] Maximum number of residual evaluations. None by default.

    Return:
        (params, solution, nit, nfev): [tuple] Fitted line, OptimizeResult, frame count, and evaluations.
    """

    observations = args[0]
    nit = 0
    nfev = 0

    for _ in range(LOS_LSQ_MAX_FRAMES):

        # Build a four-coordinate frame around the current line
        frame = lineFrame(params[:3], params[3:], observations)

        # Give each fit the remaining evaluation budget
        max_nfev = None
        if maxfev is not None:
            max_nfev = max(maxfev - nfev, 1)

        solution = scipy.optimize.least_squares(lambda coords: minimizeAngleResiduals(\
            lineFromFrame(coords, frame), *args)/LOS_LSQ_RESIDUAL_UNIT, np.zeros(4), method='trf', \
            loss=loss, f_scale=f_scale, diff_step=LOS_LSQ_DIFF_STEP, max_nfev=max_nfev)

        nit += 1
        nfev += solution.nfev
        params = lineFromFrame(solution.x, frame)

        # Stop when the line no longer moves or the evaluation budget is exhausted
        if (np.max(np.abs(solution.x)) < LOS_RESTART_TOLERANCE) \
            or ((maxfev is not None) and (nfev >= maxfev)):
            break

    return params, solution, nit, nfev



def leastSquaresLine(fun, x0, args=(), maxfev=None, loss='linear', refraction=None, **kwargs):
    """ Fit a line to the lines of sight by least squares of signed across-track angles (see
        angleResidualsMeasurements2Line), with the scipy.optimize.minimize interface of nelderMeadLine. With
        the Huber loss, an initial smooth-L1 (soft_l1) pass at 1 arcsec scale finds a robust seed unaffected
        by gross station outliers, then the line is refitted with the Huber loss scaled to LOS_HUBER_K times
        the MAD standard deviation of the Stage-1 residuals (Huber 1964).

        References:
            Huber, P. J. (1964). Robust estimation of a location parameter. The Annals of Mathematical
                Statistics, 35(1), 73-101.

    Arguments:
        fun: [function] Cost of the line which nelderMeadLine minimizes (see minimizeAngleCost). Evaluated at
            the solution for reporting compatibility.
        x0: [ndarray] Initial parameters of the line (ECI state vector and radiant vector joined).

    Keyword arguments:
        args: [tuple] Arguments of the cost, starting with observations and station weights.
        maxfev: [int] Maximum number of residual evaluations per stage. None by default.
        loss: [str] 'linear' for least squares, or 'huber'. 'linear' by default.
        refraction: [function] Called with the first line (the soft-L1 seed, or the least squares fit) to
            correct the lines of sight for the refraction of a meteor at their distances, and returns True if
            it did (see Trajectory.correctMeteorRefraction). The line is then fitted to the corrected lines of
            sight. None by default.
        kwargs: [dict] Extra arguments passed by scipy.optimize.minimize, unused.

    Return:
        [OptimizeResult] Fit result with the state vector moved to the meteor beginning, unit radiant vector,
            formal per-station sandwich covariance of the line frame, frame tuple, and weighted residuals
            (radians).
    """

    observations = args[0]
    fit_args = tuple(args)

    # Fit directly with linear least squares or seed Huber from a robust soft-L1 pass
    f_scale_rad = None
    if loss == 'linear':
        params, solution, nit, nfev = fitLineFrames(np.array(x0, dtype=np.float64), fit_args, \
            maxfev=maxfev)

        # Refit the lines of sight corrected for the refraction of a meteor at the distances of this line
        if (refraction is not None) and refraction(params):
            params, solution, fit_nit, fit_nfev = fitLineFrames(params, fit_args, maxfev=maxfev)
            nit += fit_nit
            nfev += fit_nfev

    else:

        # Use a smooth-L1 seed at 1 arcsec scale so a miscalibrated station cannot inflate the MAD scale
        params, solution, nit, nfev = fitLineFrames(np.array(x0, dtype=np.float64), fit_args, \
            loss='soft_l1', f_scale=1.0, maxfev=maxfev)

        # Correct the lines of sight for the refraction of a meteor at the distances of the robust seed, and
        #   refit the seed to the corrected ones so the Huber scale below is not inflated by the correction
        if (refraction is not None) and refraction(params):
            params, solution, seed_nit, seed_nfev = fitLineFrames(params, fit_args, loss='soft_l1', \
                f_scale=1.0, maxfev=maxfev)
            nit += seed_nit
            nfev += seed_nfev

        # Scale the Huber threshold to LOS_HUBER_K times the MAD standard deviation of Stage-1 residuals
        f_scale = 1.0
        sigma = 1.4826*np.median(np.abs(minimizeAngleResiduals(params, *fit_args)))/LOS_LSQ_RESIDUAL_UNIT
        if sigma > 0:
            f_scale = LOS_HUBER_K*sigma
        f_scale_rad = f_scale*LOS_LSQ_RESIDUAL_UNIT

        params, solution, fit_nit, fit_nfev = fitLineFrames(params, fit_args, loss=loss, f_scale=f_scale, \
            maxfev=maxfev)
        nit += fit_nit
        nfev += fit_nfev

    # Compute the residual Jacobian at the solution by central differences in a local line frame
    frame = lineFrame(params[:3], params[3:], observations)
    residuals = minimizeAngleResiduals(lineFromFrame(np.zeros(4), frame), *fit_args)
    jac = np.zeros((len(residuals), 4))
    for i in range(4):
        step = np.zeros(4)
        step[i] = LOS_LSQ_DIFF_STEP
        jac[:, i] = (minimizeAngleResiduals(lineFromFrame(step, frame), *fit_args) \
            - minimizeAngleResiduals(lineFromFrame(-step, frame), *fit_args))/(2*LOS_LSQ_DIFF_STEP)

    nfev += 9

    # Compute the per-station M-estimator sandwich covariance of the four frame coordinates
    covariance = None
    stations = residualStations(observations, fit_args[1] if (len(fit_args) > 1) else None)
    n_res = len(residuals)
    if n_res > 4:

        # Apply the Huber influence function and its derivative so outliers do not inflate the covariance
        if (loss == 'huber') and (f_scale_rad is not None):
            psi = np.clip(residuals, -f_scale_rad, f_scale_rad)
            psi_prime = (np.abs(residuals) <= f_scale_rad).astype(np.float64)
            if np.count_nonzero(psi_prime) < 6:
                psi_prime = np.where(np.abs(residuals) <= f_scale_rad, 1.0, \
                    f_scale_rad/np.maximum(np.abs(residuals), 1e-30))
        else:
            psi = residuals
            psi_prime = np.ones(n_res, dtype=np.float64)

        bread = (jac.T*psi_prime).dot(jac)
        if np.linalg.cond(bread) < 1.0/np.finfo(np.float64).eps:

            meat = np.zeros((4, 4))
            for i in np.unique(stations):
                station_mask = stations == i
                station_jac = jac[station_mask]
                meat += np.mean(psi[station_mask]**2)*station_jac.T.dot(station_jac)

            bread_inv = np.linalg.inv(bread)
            covariance = bread_inv.dot(meat).dot(bread_inv)*n_res/(n_res - 4)

    # Return the line with the state vector placed at the beginning of the meteor
    params[:3] = moveStateVector(params[:3], params[3:], observations)
    params[3:] = vectNorm(params[3:])

    result = scipy.optimize.OptimizeResult(x=params, fun=fun(params, *args), success=bool(solution.success), \
        status=solution.status, message=solution.message, nit=nit, nfev=nfev, covariance=covariance, \
        frame=frame, residuals=residuals)

    return result




class MCUncertainties(object):
    def __init__(self, mc_traj_list):
        """ Container for standard deviations and confidence intervals of trajectory parameters calculated 
        using Monte Carlo. 
        """

        # Confidence interval value (95%)
        self.ci = 95

        # A list with all trajectory objects calculated via Monte Carlo
        self.mc_traj_list = mc_traj_list

        # State vector position
        self.state_vect_mini = None
        self.state_vect_mini_ci = None
        self.x = None
        self.x_ci = None
        self.y = None
        self.y_ci = None
        self.z = None
        self.z_ci = None

        # Velocity state vector
        self.vx = None
        self.vx_ci = None
        self.vy = None
        self.vy_ci = None
        self.vz = None
        self.vz_ci = None

        # Radiant vector
        self.radiant_eci_mini = None
        self.radiant_eci_mini_ci = None

        # Beginning/ending points
        self.rbeg_lon = None
        self.rbeg_lon_ci = None
        self.rbeg_lon_m = None
        self.rbeg_lat = None
        self.rbeg_lat_ci = None
        self.rbeg_lat_m = None
        self.rbeg_ele = None
        self.rbeg_ele_ci = None
        self.rbeg_ele_wgs84 = None
        self.rbeg_ele_wgs84_ci = None

        self.rend_lon = None
        self.rend_lon_ci = None
        self.rend_lon_m = None
        self.rend_lat = None
        self.rend_lat_ci = None
        self.rend_lat_m = None
        self.rend_ele = None
        self.rend_ele_ci = None
        self.rend_ele_wgs84 = None
        self.rend_ele_wgs84_ci = None

        # Lowest height point (used for grazers)
        self.htmin_lon = None
        self.htmin_lon_ci = None
        self.htmin_lon_m = None
        self.htmin_lat = None
        self.htmin_lat_ci = None
        self.htmin_lat_m = None
        self.htmin_ele = None
        self.htmin_ele_ci = None
        self.htmin_ele_wgs84 = None
        self.htmin_ele_wgs84_ci = None

        # Apparent radiant position (radians)
        self.ra = None
        self.ra_ci = None
        self.dec = None
        self.dec_ci = None

        # Apparent azimuth and altitude
        self.azimuth_apparent = None
        self.azimuth_apparent_ci = None
        self.elevation_apparent = None
        self.elevation_apparent_ci = None

        # Estimated average velocity
        self.v_avg = None
        self.v_avg_ci = None

        # Estimated initial velocity
        self.v_init = None
        self.v_init_ci = None

        # Longitude of the reference point on the trajectory (rad)
        self.lon_ref = None
        self.lon_ref_ci = None

        # Latitude of the reference point on the trajectory (rad)
        self.lat_ref = None
        self.lat_ref_ci = None

        # Height of the reference point on the trajectory (meters)
        self.ht_ref = None
        self.ht_ref_ci = None

        # Geocentric latitude of the reference point (rad)
        self.lat_geocentric = None
        self.lat_geocentric_ci = None

        # Apparent zenith angle (before the correction for Earth's gravity)
        self.zc = None
        self.zc_ci = None

        # Zenith distance of the geocentric radiant (after the correction for Earth's gravity)
        self.zg = None
        self.zg_ci = None

        # Velocity at infinity
        self.v_inf = None
        self.v_inf_ci = None

        # Geocentric velocity (m/s)
        self.v_g = None
        self.v_g_ci = None

        # Geocentric radiant position (radians)
        self.ra_g = None
        self.ra_g_ci = None
        self.dec_g = None
        self.dec_g_ci = None

        # Ecliptic coordinates of the radiant (radians)
        self.L_g = None
        self.L_g_ci = None
        self.B_g = None
        self.B_g_ci = None

        # Sun-centered ecliptic rectangular coordinates of the average position on the meteor's trajectory 
        # (in kilometers)
        self.meteor_pos = None
        self.meteor_pos_ci = None

        # Helioventric velocity of the meteor (m/s)
        self.v_h = None
        self.v_h_ci = None

        # Corrected heliocentric velocity vector of the meteoroid using the method of Sato & Watanabe (2014)
        self.v_h_x = None
        self.v_h_x_ci = None
        self.v_h_y = None
        self.v_h_y_ci = None
        self.v_h_z = None
        self.v_h_z_ci = None

        # Corrected ecliptci coordinates of the meteor using the method of Sato & Watanabe (2014)
        self.L_h = None
        self.L_h_ci = None
        self.B_h = None
        self.B_h_ci = None

        # Solar longitude (radians)
        self.la_sun = None
        self.la_sun_ci = None

        # Semi-major axis (AU)
        self.a = None
        self.a_ci = None

        # Eccentricty
        self.e = None
        self.e_ci = None

        # Inclination (radians)
        self.i = None
        self.i_ci = None

        # Argument of perihelion (radians)
        self.peri = None
        self.peri_ci = None

        # Ascending node (radians)
        self.node = None
        self.node_ci = None

        # Longitude of perihelion (radians)
        self.pi = None
        self.pi_ci = None

        # Latitude of perihelion (radians)
        self.b = None
        self.b_ci = None

        # Perihelion distance (AU)
        self.q = None
        self.q_ci = None

        # Aphelion distance (AU)
        self.Q = None
        self.Q_ci = None

        # True anomaly at the moment of contact with Earth (radians)
        self.true_anomaly = None
        self.true_anomaly_ci = None

        # Exxentric anomaly (radians)
        self.eccentric_anomaly = None
        self.eccentric_anomaly_ci = None

        # Mean anomaly (radians)
        self.mean_anomaly = None
        self.mean_anomaly_ci = None

        # Calculate the date and time of the last perihelion passage (datetime object)
        self.last_perihelion = None
        self.last_perihelion_ci = None

        # Mean motion in the orbit (rad/day)
        self.n = None
        self.n_ci = None

        # Orbital period
        self.T = None
        self.T_ci = None

        # Tisserand's parameter with respect to Jupiter
        self.Tj = None
        self.Tj_ci = None

        # Fraction of the Monte Carlo runs below the escape velocity, which have no heliocentric orbit
        self.bound_fraction = None

# Preserve compatibility with pickle files generated before the typo fix
MCUncertanties = MCUncertainties



def calcMCUncertainties(traj_list, traj_best, nominal_bound=False):
    """ Takes a list of trajectory objects and returns the standard deviation of every parameter. 

    Arguments:
        traj_list: [list] A list of Trajectory objects, each is the result of an individual Monte Carlo run.
        traj_best: [Trajectory object] Trajectory which is chosen to the be the best of all MC runs.

    Keyword arguments:
        nominal_bound: [bool] The nominal solution is bound to the Earth, so the uncertainties of the
            apparent radiant come from all runs with an orbit, also the ones below the escape velocity.
            Otherwise they come only from the runs with a geocentric orbit. False by default.

    Return:
        un: [MCUncertainties object] Object containing the uncertainty of every calculated parameter.
    """


    # Init a new container for uncertainties
    un = MCUncertainties(traj_list)

    # Initial velocity
    un.v_init = np.std([traj.v_init for traj in traj_list])
    un.v_init_ci = confidenceInterval([traj.v_init for traj in traj_list], un.ci)

    # State vector
    un.x = np.std([traj.state_vect_mini[0] for traj in traj_list])
    un.x_ci = confidenceInterval([traj.state_vect_mini[0] for traj in traj_list], un.ci)
    un.y = np.std([traj.state_vect_mini[1] for traj in traj_list])
    un.y_ci = confidenceInterval([traj.state_vect_mini[1] for traj in traj_list], un.ci)
    un.z = np.std([traj.state_vect_mini[2] for traj in traj_list])
    un.z_ci = confidenceInterval([traj.state_vect_mini[2] for traj in traj_list], un.ci)

    un.state_vect_mini = np.array([un.x, un.y, un.z])
    un.state_vect_mini_ci = np.array([un.x_ci, un.y_ci, un.z_ci])


    rad_x = np.std([traj.radiant_eci_mini[0] for traj in traj_list])
    rad_x_ci = confidenceInterval([traj.radiant_eci_mini[0] for traj in traj_list], un.ci)
    rad_y = np.std([traj.radiant_eci_mini[1] for traj in traj_list])
    rad_y_ci = confidenceInterval([traj.radiant_eci_mini[1] for traj in traj_list], un.ci)
    rad_z = np.std([traj.radiant_eci_mini[2] for traj in traj_list])
    rad_z_ci = confidenceInterval([traj.radiant_eci_mini[2] for traj in traj_list], un.ci)

    un.radiant_eci_mini = np.array([rad_x, rad_y, rad_z])
    un.radiant_eci_mini_ci = np.array([rad_x_ci, rad_y_ci, rad_z_ci])

    # Velocity state vector from the spread of the runs
    un.vx = np.std([traj.v_init*traj.radiant_eci_mini[0] for traj in traj_list])
    un.vx_ci = confidenceInterval([traj.v_init*traj.radiant_eci_mini[0] for traj in traj_list], un.ci)
    un.vy = np.std([traj.v_init*traj.radiant_eci_mini[1] for traj in traj_list])
    un.vy_ci = confidenceInterval([traj.v_init*traj.radiant_eci_mini[1] for traj in traj_list], un.ci)
    un.vz = np.std([traj.v_init*traj.radiant_eci_mini[2] for traj in traj_list])
    un.vz_ci = confidenceInterval([traj.v_init*traj.radiant_eci_mini[2] for traj in traj_list], un.ci)


    # Beginning/ending points. The errors in meters use the meridian (M) and the prime vertical (N) radii of
    #   curvature at the height of the point
    N_beg = EARTH.EQUATORIAL_RADIUS/np.sqrt(1.0 - (EARTH.E**2)*np.sin(traj_best.rbeg_lat)**2)
    M_beg = N_beg*(1.0 - EARTH.E**2)/(1.0 - (EARTH.E**2)*np.sin(traj_best.rbeg_lat)**2)
    un.rbeg_lon = scipy.stats.circstd([traj.rbeg_lon for traj in traj_list])
    un.rbeg_lon_ci = confidenceInterval([traj.rbeg_lon for traj in traj_list], un.ci, angle=True)
    un.rbeg_lon_m = np.sin(un.rbeg_lon)*np.cos(traj_best.rbeg_lat)*(N_beg + traj_best.rbeg_ele_wgs84)
    un.rbeg_lat = np.std([traj.rbeg_lat for traj in traj_list])
    un.rbeg_lat_ci = confidenceInterval([traj.rbeg_lat for traj in traj_list], un.ci)
    un.rbeg_lat_m = np.sin(un.rbeg_lat)*(M_beg + traj_best.rbeg_ele_wgs84)
    un.rbeg_ele = np.std([traj.rbeg_ele for traj in traj_list])
    un.rbeg_ele_ci = confidenceInterval([traj.rbeg_ele for traj in traj_list], un.ci)
    un.rbeg_ele_wgs84 = np.std([traj.rbeg_ele_wgs84 for traj in traj_list])
    un.rbeg_ele_wgs84_ci = confidenceInterval([traj.rbeg_ele_wgs84 for traj in traj_list], un.ci)

    N_end = EARTH.EQUATORIAL_RADIUS/np.sqrt(1.0 - (EARTH.E**2)*np.sin(traj_best.rend_lat)**2)
    M_end = N_end*(1.0 - EARTH.E**2)/(1.0 - (EARTH.E**2)*np.sin(traj_best.rend_lat)**2)
    un.rend_lon = scipy.stats.circstd([traj.rend_lon for traj in traj_list])
    un.rend_lon_ci = confidenceInterval([traj.rend_lon for traj in traj_list], un.ci, angle=True)
    un.rend_lon_m = np.sin(un.rend_lon)*np.cos(traj_best.rend_lat)*(N_end + traj_best.rend_ele_wgs84)
    un.rend_lat = np.std([traj.rend_lat for traj in traj_list])
    un.rend_lat_ci = confidenceInterval([traj.rend_lat for traj in traj_list], un.ci)
    un.rend_lat_m = np.sin(un.rend_lat)*(M_end + traj_best.rend_ele_wgs84)
    un.rend_ele = np.std([traj.rend_ele for traj in traj_list])
    un.rend_ele_ci = confidenceInterval([traj.rend_ele for traj in traj_list], un.ci)
    un.rend_ele_wgs84 = np.std([traj.rend_ele_wgs84 for traj in traj_list])
    un.rend_ele_wgs84_ci = confidenceInterval([traj.rend_ele_wgs84 for traj in traj_list], un.ci)

    # Lowest point
    N_end = EARTH.EQUATORIAL_RADIUS/np.sqrt(1.0 - (EARTH.E**2)*np.sin(traj_best.htmin_lat)**2)
    M_end = N_end*(1.0 - EARTH.E**2)/(1.0 - (EARTH.E**2)*np.sin(traj_best.htmin_lat)**2)
    un.htmin_lon = scipy.stats.circstd([traj.htmin_lon for traj in traj_list])
    un.htmin_lon_ci = confidenceInterval([traj.htmin_lon for traj in traj_list], un.ci, angle=True)
    un.htmin_lon_m = np.sin(un.htmin_lon)*np.cos(traj_best.htmin_lat)*(N_end + traj_best.htmin_ele_wgs84)
    un.htmin_lat = np.std([traj.htmin_lat for traj in traj_list])
    un.htmin_lat_ci = confidenceInterval([traj.htmin_lat for traj in traj_list], un.ci)
    un.htmin_lat_m = np.sin(un.htmin_lat)*(M_end + traj_best.htmin_ele_wgs84)
    un.htmin_ele = np.std([traj.htmin_ele for traj in traj_list])
    un.htmin_ele_ci = confidenceInterval([traj.htmin_ele for traj in traj_list], un.ci)
    un.htmin_ele_wgs84 = np.std([traj.htmin_ele_wgs84 for traj in traj_list])
    un.htmin_ele_wgs84_ci = confidenceInterval([traj.htmin_ele_wgs84 for traj in traj_list], un.ci)


    # Take the apparent radiant of an object bound to the Earth from all runs with an orbit, also the ones
    #   below the escape velocity, otherwise only from the runs with a geocentric orbit
    app_list = [traj for traj in traj_list if (traj.orbit is not None) \
        and (nominal_bound or (traj.orbit.ra_g is not None))]

    if (traj_best.orbit is not None) and (len(app_list) > 1):

        # Apparent ECI
        un.ra = scipy.stats.circstd([traj.orbit.ra for traj in app_list])
        un.ra_ci = confidenceInterval([traj.orbit.ra for traj in app_list], un.ci, angle=True)
        un.dec = np.std([traj.orbit.dec for traj in app_list])
        un.dec_ci = confidenceInterval([traj.orbit.dec for traj in app_list], un.ci)
        un.v_avg = np.std([traj.orbit.v_avg for traj in app_list])
        un.v_avg_ci = confidenceInterval([traj.orbit.v_avg for traj in app_list], un.ci)
        un.v_inf = np.std([traj.orbit.v_inf for traj in app_list])
        un.v_inf_ci = confidenceInterval([traj.orbit.v_inf for traj in app_list], un.ci)
        un.azimuth_apparent = scipy.stats.circstd([traj.orbit.azimuth_apparent for traj in app_list])
        un.azimuth_apparent_ci = confidenceInterval([traj.orbit.azimuth_apparent for traj in app_list], \
            un.ci, angle=True)
        un.elevation_apparent = np.std([traj.orbit.elevation_apparent for traj in app_list])
        un.elevation_apparent_ci = confidenceInterval([traj.orbit.elevation_apparent for traj in app_list], \
            un.ci)

        # Apparent ground-fixed
        un.ra_norot = scipy.stats.circstd([traj.orbit.ra_norot for traj in app_list])
        un.ra_norot_ci = confidenceInterval([traj.orbit.ra_norot for traj in app_list], un.ci, angle=True)
        un.dec_norot = np.std([traj.orbit.dec_norot for traj in app_list])
        un.dec_norot_ci = confidenceInterval([traj.orbit.dec_norot for traj in app_list], un.ci)
        un.v_avg_norot = np.std([traj.orbit.v_avg_norot for traj in app_list])
        un.v_avg_norot_ci = confidenceInterval([traj.orbit.v_avg_norot for traj in app_list], un.ci)
        un.v_init_norot = np.std([traj.orbit.v_init_norot for traj in app_list])
        un.v_init_norot_ci = confidenceInterval([traj.orbit.v_init_norot for traj in app_list], un.ci)
        un.azimuth_apparent_norot = scipy.stats.circstd([traj.orbit.azimuth_apparent_norot for traj \
            in app_list])
        un.azimuth_apparent_norot_ci = confidenceInterval([traj.orbit.azimuth_apparent_norot for traj \
            in app_list], un.ci, angle=True)
        un.elevation_apparent_norot = np.std([traj.orbit.elevation_apparent_norot for traj in app_list])
        un.elevation_apparent_norot_ci = confidenceInterval([traj.orbit.elevation_apparent_norot for traj \
            in app_list], un.ci)

        # Reference point on the meteor trajectory
        un.lon_ref = scipy.stats.circstd([traj.orbit.lon_ref for traj in app_list])
        un.lon_ref_ci = confidenceInterval([traj.orbit.lon_ref for traj in app_list], un.ci, angle=True)
        un.lat_ref = np.std([traj.orbit.lat_ref for traj in app_list])
        un.lat_ref_ci = confidenceInterval([traj.orbit.lat_ref for traj in app_list], un.ci)
        un.lat_geocentric = np.std([traj.orbit.lat_geocentric for traj in app_list])
        un.lat_geocentric_ci = confidenceInterval([traj.orbit.lat_geocentric for traj in app_list], un.ci)
        un.ht_ref = np.std([traj.orbit.ht_ref for traj in app_list])
        un.ht_ref_ci = confidenceInterval([traj.orbit.ht_ref for traj in app_list], un.ci)
        un.ht_ref_wgs84 = np.std([traj.orbit.ht_ref_wgs84 for traj in app_list])
        un.ht_ref_wgs84_ci = confidenceInterval([traj.orbit.ht_ref_wgs84 for traj in app_list], un.ci)


    # Take the orbit uncertainties only from the runs with a geocentric orbit, which runs below the escape
    #   velocity do not have
    orb_list = [traj for traj in traj_list if (traj.orbit is not None) and (traj.orbit.ra_g is not None)]

    if (traj_best.orbit is not None) and (len(orb_list) > 1):

        # Geocentric
        un.ra_g = scipy.stats.circstd([traj.orbit.ra_g for traj in orb_list])
        un.ra_g_ci = confidenceInterval([traj.orbit.ra_g for traj in orb_list], un.ci, angle=True)
        un.dec_g = np.std([traj.orbit.dec_g for traj in orb_list])
        un.dec_g_ci = confidenceInterval([traj.orbit.dec_g for traj in orb_list], un.ci)
        un.v_g = np.std([traj.orbit.v_g for traj in orb_list])
        un.v_g_ci = confidenceInterval([traj.orbit.v_g for traj in orb_list], un.ci)

        # Meteor position in Sun-centred rectangular coordinates
        meteor_pos_x = np.std([traj.orbit.meteor_pos[0] for traj in orb_list])
        meteor_pos_x_ci = confidenceInterval([traj.orbit.meteor_pos[0] for traj in orb_list], un.ci)
        meteor_pos_y = np.std([traj.orbit.meteor_pos[1] for traj in orb_list])
        meteor_pos_y_ci = confidenceInterval([traj.orbit.meteor_pos[1] for traj in orb_list], un.ci)
        meteor_pos_z = np.std([traj.orbit.meteor_pos[2] for traj in orb_list])
        meteor_pos_z_ci = confidenceInterval([traj.orbit.meteor_pos[2] for traj in orb_list], un.ci)

        un.meteor_pos = np.array([meteor_pos_x, meteor_pos_y, meteor_pos_z])
        un.meteor_pos_ci = np.array([meteor_pos_x_ci, meteor_pos_y_ci, meteor_pos_z_ci])

        # Zenith angles
        un.zc = np.std([traj.orbit.zc for traj in orb_list])
        un.zc_ci = confidenceInterval([traj.orbit.zc for traj in orb_list], un.ci)
        un.zg = np.std([traj.orbit.zg for traj in orb_list])
        un.zg_ci = confidenceInterval([traj.orbit.zg for traj in orb_list], un.ci)


        # Ecliptic geocentric
        un.L_g = scipy.stats.circstd([traj.orbit.L_g for traj in orb_list])
        un.L_g_ci = confidenceInterval([traj.orbit.L_g for traj in orb_list], un.ci, angle=True)
        un.B_g = np.std([traj.orbit.B_g for traj in orb_list])
        un.B_g_ci = confidenceInterval([traj.orbit.B_g for traj in orb_list], un.ci)
        un.v_h = np.std([traj.orbit.v_h for traj in orb_list])
        un.v_h_ci = confidenceInterval([traj.orbit.v_h for traj in orb_list], un.ci)

        # Ecliptic heliocentric
        un.L_h = scipy.stats.circstd([traj.orbit.L_h for traj in orb_list])
        un.L_h_ci = confidenceInterval([traj.orbit.L_h for traj in orb_list], un.ci, angle=True)
        un.B_h = np.std([traj.orbit.B_h for traj in orb_list])
        un.B_h_ci = confidenceInterval([traj.orbit.B_h for traj in orb_list], un.ci)
        un.v_h_x = np.std([traj.orbit.v_h_x for traj in orb_list])
        un.v_h_x_ci = confidenceInterval([traj.orbit.v_h_x for traj in orb_list], un.ci)
        un.v_h_y = np.std([traj.orbit.v_h_y for traj in orb_list])
        un.v_h_y_ci = confidenceInterval([traj.orbit.v_h_y for traj in orb_list], un.ci)
        un.v_h_z = np.std([traj.orbit.v_h_z for traj in orb_list])
        un.v_h_z_ci = confidenceInterval([traj.orbit.v_h_z for traj in orb_list], un.ci)

        # Orbital elements
        un.la_sun = scipy.stats.circstd([traj.orbit.la_sun for traj in orb_list])
        un.la_sun_ci = confidenceInterval([traj.orbit.la_sun for traj in orb_list], un.ci, angle=True)
        un.a = np.std([traj.orbit.a for traj in orb_list])
        un.a_ci = confidenceInterval([traj.orbit.a for traj in orb_list], un.ci)
        un.e = np.std([traj.orbit.e for traj in orb_list])
        un.e_ci = confidenceInterval([traj.orbit.e for traj in orb_list], un.ci)
        un.i = np.std([traj.orbit.i for traj in orb_list])
        un.i_ci = confidenceInterval([traj.orbit.i for traj in orb_list], un.ci)
        un.peri = scipy.stats.circstd([traj.orbit.peri for traj in orb_list])
        un.peri_ci = confidenceInterval([traj.orbit.peri for traj in orb_list], un.ci, angle=True)
        un.node = scipy.stats.circstd([traj.orbit.node for traj in orb_list])
        un.node_ci = confidenceInterval([traj.orbit.node for traj in orb_list], un.ci, angle=True)
        un.pi = scipy.stats.circstd([traj.orbit.pi for traj in orb_list])
        un.pi_ci = confidenceInterval([traj.orbit.pi for traj in orb_list], un.ci, angle=True)
        un.b = np.std([traj.orbit.b for traj in orb_list])
        un.b_ci = confidenceInterval([traj.orbit.b for traj in orb_list], un.ci)
        un.q = np.std([traj.orbit.q for traj in orb_list])
        un.q_ci = confidenceInterval([traj.orbit.q for traj in orb_list], un.ci)
        un.Q = np.std([traj.orbit.Q for traj in orb_list])
        un.Q_ci = confidenceInterval([traj.orbit.Q for traj in orb_list], un.ci)
        un.true_anomaly = scipy.stats.circstd([traj.orbit.true_anomaly for traj in orb_list])
        un.true_anomaly_ci = confidenceInterval([traj.orbit.true_anomaly for traj in orb_list], un.ci, \
            angle=True)
        un.eccentric_anomaly = scipy.stats.circstd([traj.orbit.eccentric_anomaly for traj in orb_list])
        un.eccentric_anomaly_ci = confidenceInterval([traj.orbit.eccentric_anomaly for traj in orb_list], \
            un.ci, angle=True)
        un.mean_anomaly = scipy.stats.circstd([traj.orbit.mean_anomaly for traj in orb_list])
        un.mean_anomaly_ci = confidenceInterval([traj.orbit.mean_anomaly for traj in orb_list], un.ci, \
            angle=True)

        # Last perihelion uncertainty (days)
        last_perihelion_list = [datetime2JD(traj.orbit.last_perihelion) for traj \
            in orb_list if isinstance(traj.orbit.last_perihelion, datetime.datetime)]
        if len(last_perihelion_list):
            un.last_perihelion = np.std(last_perihelion_list)
            un.last_perihelion_ci = confidenceInterval(last_perihelion_list, un.ci)
        else:
            un.last_perihelion = np.nan
            un.last_perihelion_ci = (np.nan, np.nan)
        

        # Mean motion in the orbit (rad/day)
        un.n = np.std([traj.orbit.n for traj in orb_list])
        un.n_ci = confidenceInterval([traj.orbit.n for traj in orb_list], un.ci)

        # Orbital period
        un.T = np.std([traj.orbit.T for traj in orb_list])
        un.T_ci = confidenceInterval([traj.orbit.T for traj in orb_list], un.ci)

        # Tisserand's parameter
        un.Tj = np.std([traj.orbit.Tj for traj in orb_list])
        un.Tj_ci = confidenceInterval([traj.orbit.Tj for traj in orb_list], un.ci)
    

    return un



def calcCovMatrices(mc_traj_list, nominal_bound=False):
    """ Calculate the covariance matrix between orbital elements, and initial state vector using all Monte 
        Carlo trajectories. The covariance matrix is weighted by the timing residuals.

        The orbital covariance matrix is calculated with the angles in degrees and the initial state vector
        matrix in meters and meters per second.

    Arguments:
        mc_traj_list: [list] A list of Trajectory objects from Monte Carlo runs.

    Keyword arguments:
        nominal_bound: [bool] The nominal solution is bound to the Earth, so the state vector covariance
            comes from all runs, which mostly have no heliocentric orbit, and the orbital covariance is not
            computed. False by default.

    Return:
        orbit_cov, state_vect_cov: [tuple of ndarrays] Orbital and initial state vector covariance matrices.
    """

    def _timingWeights(traj_list):
        """ Weights of the runs by their timing residuals, relative to the lowest one. """

        # Extract timing residuals, without the errors of the calibration if the run has them
        timing_res_list = np.array([traj.timing_res if (getattr(traj, 'mc_timing_res', None) is None) \
            else traj.mc_timing_res for traj in traj_list])

        # Make sure the timing residual is not 0
        timing_res_list[timing_res_list == 0] = 1e-10

        # Calculate the weights using timing residuals
        return np.min(timing_res_list)/timing_res_list


    # Filter out those trajectories for which the last perihelion time could not be estimated
    orbit_traj_list = [traj for traj in mc_traj_list if traj.orbit.last_perihelion is not None]

    # The state vector covariance of an object bound to the Earth comes from all runs, as most of them have
    #   no heliocentric orbit, otherwise from the runs with a good orbit
    if nominal_bound:
        state_traj_list = mc_traj_list
        orbit_traj_list = []
    else:
        state_traj_list = orbit_traj_list

    # If there are no good runs, do not estimate the covariance matrix
    if not state_traj_list:
        return np.zeros((6, 6)) - 1, np.zeros((6, 6)) - 1

    orbit_cov = np.zeros((6, 6)) - 1
    if orbit_traj_list:

        weights = _timingWeights(orbit_traj_list)

        # Extract orbit elements
        e_list = np.array([traj.orbit.e for traj in orbit_traj_list])
        q_list = np.array([traj.orbit.q for traj in orbit_traj_list])
        tp_list = np.array([datetime2JD(traj.orbit.last_perihelion) for traj in orbit_traj_list])
        node_list = np.degrees(normalizeAngleWrap(np.array([traj.orbit.node for traj in orbit_traj_list])))
        peri_list = np.degrees(normalizeAngleWrap(np.array([traj.orbit.peri for traj in orbit_traj_list])))
        i_list = np.degrees(normalizeAngleWrap(np.array([traj.orbit.i for traj in orbit_traj_list])))

        # Calculate the orbital covariance (angles in degrees)
        orbit_input = np.c_[e_list, q_list, tp_list, node_list, peri_list, i_list].T
        orbit_cov = np.cov(orbit_input, aweights=weights)


    weights = _timingWeights(state_traj_list)

    # Extract initial state vectors
    state_vect_list = np.array([traj.state_vect_mini for traj in state_traj_list])
    initial_vel_vect_list = np.array([traj.v_init*traj.radiant_eci_mini for traj in state_traj_list])

    # Calculate initial state vector covariance
    state_vect_input = np.hstack([state_vect_list, initial_vel_vect_list]).T
    state_vect_cov = np.cov(state_vect_input, aweights=weights)


    return orbit_cov, state_vect_cov




def sampleMCVelocities(traj_list, nominal_bound=False):
    """ Sample the initial velocity of every trajectory within the standard deviation of its direct fit,
        and recompute the orbit. Used for the Monte Carlo uncertainties when the timing is not estimated or
        when the drag-coupled solver is used, as line-of-sight noise perturbations only vary the geometry
        while fitting the unperturbed original observations.

    Arguments:
        traj_list: [list] A list of Trajectory objects.

    Keyword arguments:
        nominal_bound: [bool] The nominal solution is bound to the Earth, so the first positive draw is
            kept on either side of the escape velocity. False by default, in which case a draw which drops a
            geocentric orbit below the escape velocity is sampled again.

    Return:
        [list] A list of copies of the Trajectory objects, with sampled velocities and orbits.
    """

    traj_list_sampled = []

    for traj in traj_list:

        traj_sampled = copy.copy(traj)

        has_valid_v = (traj.v_init is not None) and np.isfinite(traj.v_init)
        has_valid_std = (traj.v_init_stddev is not None) and np.isfinite(traj.v_init_stddev) \
            and (traj.v_init_stddev > 0.0)
        had_orbit = (traj.orbit is not None)
        had_valid_orbit = had_orbit and (traj.orbit.ra_g is not None)

        if has_valid_v and has_valid_std:

            los_ok = bool(getattr(traj, 'orbit_los_success', traj.los_mini_status))

            # Resample if a draw is non-positive or drops a valid orbit below escape velocity
            for _ in range(10):

                v_cand = traj.v_init + np.random.normal(0.0, traj.v_init_stddev)
                if v_cand <= 0.0:
                    continue

                if not had_orbit:
                    traj_sampled.v_init = v_cand
                    break

                orbit_cand = calcOrbit(traj.radiant_eci_mini, v_cand, traj.v_avg, traj.state_vect_mini, \
                    traj.rbeg_jd, stations_fixed=(not los_ok), reference_init=los_ok, \
                    v_init_stddev_direct=traj.v_init_stddev, dv_pre_atm=getattr(traj, 'dv_pre_atm', 0.0))

                if (not had_valid_orbit) or nominal_bound or (orbit_cand.ra_g is not None):
                    traj_sampled.v_init = v_cand
                    traj_sampled.orbit = orbit_cand
                    break

        traj_list_sampled.append(traj_sampled)


    return traj_list_sampled



def sampledVelocityBound(traj, rng):
    """ Check if a velocity drawn within the standard deviation of the direct fit of the initial velocity
        of a trajectory, as sampleMCVelocities() draws it, is below the escape velocity.

    Arguments:
        traj: [Trajectory object] Trajectory with an orbit.
        rng: [Generator] Random number generator of the draw, apart from the one of the Monte Carlo runs.

    Return:
        (bound, bound_no_pre_atm):
            - bound: [bool] True if the drawn velocity is below the escape velocity. Without a valid
                velocity and standard deviation, or a positive draw, the orbit of the trajectory decides.
            - bound_no_pre_atm: [bool] The same without the pre-atmospheric velocity correction, which
                the gate after the Monte Carlo runs may revoke.
    """

    has_valid_v = (traj.v_init is not None) and np.isfinite(traj.v_init)
    has_valid_std = (traj.v_init_stddev is not None) and np.isfinite(traj.v_init_stddev) \
        and (traj.v_init_stddev > 0.0)

    if not (has_valid_v and has_valid_std):
        return traj.orbit.isBound(), traj.orbit.isBound()

    # Draw a positive velocity
    v_cand = None
    for _ in range(10):

        v_draw = traj.v_init + rng.normal(0.0, traj.v_init_stddev)
        if v_draw > 0.0:
            v_cand = v_draw
            break

    if v_cand is None:
        return traj.orbit.isBound(), traj.orbit.isBound()

    # Compute the orbit with the drawn velocity, with and without the pre-atmospheric correction
    los_ok = bool(getattr(traj, 'orbit_los_success', traj.los_mini_status))
    dv_pre_atm = getattr(traj, 'dv_pre_atm', 0.0)
    bound_list = []
    for dv in ([dv_pre_atm, 0.0] if dv_pre_atm != 0.0 else [dv_pre_atm]):
        orbit_cand = calcOrbit(traj.radiant_eci_mini, v_cand, traj.v_avg, traj.state_vect_mini, \
            traj.rbeg_jd, stations_fixed=(not los_ok), reference_init=los_ok, \
            v_init_stddev_direct=traj.v_init_stddev, dv_pre_atm=dv)
        bound_list.append(orbit_cand.isBound())

    return bound_list[0], bound_list[-1]



def trajNoiseGenerator(traj, noise_sigma, geometric_uncert=False):
    """ Given a base trajectory object and the observation uncertainty, this generator will generate
        new trajectory objects with noise-added observations.

        If the error of the astrometric calibration of any station is known (ObservedPoints.calib_error), it
        is drawn for every trajectory as well, with an offset and a tilt in two directions per station. The
        draws are given in traj_mc.mc_calib_errors, and _MCTrajSolve() applies them.
    
    Arguments:
        traj: [Trajectory] Trajectory instance.
        noise_sigma: [float] Standard deviations of noise to add to the data.

    Keyword arguments:
        geometric_uncert: [bool] If True, the runs are kept whatever their timing residuals, see
            checkMCTrajectories(). Otherwise the errors of the calibration are only applied to the runs which
            that function keeps. False by default.

    Yields:
        [counter, traj_mc, traj.observations]:
            - counter: [int] Number of trajectories generated since the generator init.
            - traj_mc: [Trajectory] Trajectory object with added noise
            - traj.observations: [list] A list of original noise-free ObservedPoints.
    """


    counter = 0

    # Draw the errors of the calibration with a random number generator of their own, seeded by the state of
    #   the global one, so the noise of the points is the same as without them
    calib_errors = [getattr(obs, 'calib_error', None) for obs in traj.observations]
    calib_rng = None
    if any([calib_error is not None for calib_error in calib_errors]):
        rng_state = np.random.get_state()
        calib_rng = np.random.default_rng(np.append(rng_state[1], rng_state[2]))

    # Do mc_runs Monte Carlo runs
    while True:

        # Make a copy of the original trajectory object
        traj_mc = copy.deepcopy(traj)

        # Set the measurement type to alt/az
        traj_mc.meastype = 2
        
        # Reset the observation points
        traj_mc.observations = []

        # Reinitialize the observations with points sampled using a Gaussian kernel
        for obs in traj.observations:


            azim_noise_list = []
            elev_noise_list = []

            # Draw a systematic error of the station for this run, if its size is given, as a cross-track
            #   constant and slope along the trajectory, the same for all its points
            systematics = getattr(traj, 'mc_systematics', None)
            if systematics is not None:

                along = traj.v_init*(np.array(obs.time_data) - np.mean(obs.time_data))
                sigma_c, sigma_g = systematics['sigma_c'], systematics['sigma_g']

                # Take out the error of the calibration if it is known, as it is drawn on its own
                calib_error = getattr(obs, 'calib_error', None)
                if calib_error is not None:
                    calib_offset, calib_tilt = calib_error
                    sigma_c = np.sqrt(max(sigma_c**2 - calib_offset**2, 0.0))
                    sigma_g = np.sqrt(max(sigma_g**2 - (2*calib_tilt/max(np.ptp(along), 1.0))**2, 0.0))

                constant = np.random.normal(0, sigma_c)
                slope = np.random.normal(0, sigma_g)
                systematic_offsets = iter(constant + slope*along)

            # Go through all ECI unit vectors of measurement LoS, add the noise and calculate alt/az coords
            for jd, rhat in zip(obs.JD_data, obs.meas_eci_los):

                # Unit vector pointing from the station to the meteor observation point in ECI coordinates
                rhat = vectNorm(rhat)

                ### Add noise to simulated coordinates (taken over from Gural solver source)

                zhat = np.array([0.0, 0.0, 1.0])
                uhat = vectNorm(np.cross(rhat, zhat))
                vhat = vectNorm(np.cross(uhat, rhat))

                # # sqrt(2)/2*noise in each orthogonal dimension
                # NOTE: This is a bad way to do it because the estimated fit residuals are already estimated
                #   in the perpendicular direction to the trajectory line
                # sigma = noise_sigma*np.abs(obs.ang_res_std)/np.sqrt(2.0)

                # # Make sure sigma is positive, if not set it to 1/sqrt(2) degrees
                # if (sigma < 0) or np.isnan(sigma):
                #     sigma = np.radians(1)/np.sqrt(2)

                # Compute noise level to add to observations
                sigma = noise_sigma*np.abs(obs.ang_res_std)

                # Make sure sigma is positive, if not set it to 1 degree
                if (sigma < 0) or np.isnan(sigma):
                    sigma = np.radians(1)

                # Add noise to observations
                meas_eci_noise = rhat + np.random.normal(0, sigma)*uhat + np.random.normal(0, sigma)*vhat

                # Add the systematic error of the station across the trajectory
                if systematics is not None:
                    meas_eci_noise += next(systematic_offsets)*vectNorm(np.cross(rhat, traj.radiant_eci_mini))

                # Normalize to a unit vector
                meas_eci_noise = vectNorm(meas_eci_noise)

                ###

                # Calculate RA, Dec for the given point
                ra, dec = eci2RaDec(meas_eci_noise)

                # Calculate azimuth and altitude of this direction vector
                azim, elev = raDec2AltAz(ra, dec, jd, obs.lat, obs.lon)

                azim_noise_list.append(azim)
                elev_noise_list.append(elev)

        
        
            # Fill in the new trajectory object - the time is assumed to be absolute
            traj_mc.infillTrajectory(azim_noise_list, elev_noise_list, obs.time_data, obs.lat, obs.lon, \
                obs.ele, station_id=obs.station_id, excluded_time=obs.excluded_time, \
                ignore_list=obs.ignore_list, magnitudes=obs.magnitudes, fov_beg=obs.fov_beg, \
                fov_end=obs.fov_end, obs_id=obs.obs_id, comment=obs.comment)
            traj_mc.observations[-1].flare_index = getattr(obs, 'flare_index', None)

            # Keep the refraction scale and whether the measurements were corrected for the refraction of the
            #   meteor, so the noisy measurements are not corrected again
            traj_mc.observations[-1].refraction_scale = getattr(obs, 'refraction_scale', None)
            traj_mc.observations[-1].meteor_refraction_applied = getattr(obs, 'meteor_refraction_applied', \
                False)

            # Keep the error of the calibration
            traj_mc.observations[-1].calib_error = getattr(obs, 'calib_error', None)

            
        # Do not show plots or perform additional optimizations
        traj_mc.verbose = False
        traj_mc.filter_picks = False
        traj_mc.show_plots = False
        traj_mc.save_results = False

        # Estimate the timing only if it was estimated in the original solution
        traj_mc.estimate_timing_vel = traj.estimate_timing_vel

        # Draw the errors of the calibration, which move all points of a station together
        if calib_rng is not None:
            traj_mc.mc_calib_errors = [None if (calib_error is None) \
                else np.reshape(calib_error, (2, 1))*calib_rng.standard_normal((2, 2)) \
                for calib_error in calib_errors]

            # Take the timing residuals above which the run is rejected anyway, if there is such a limit
            traj_mc.mc_timing_limit = None if geometric_uncert else traj.timing_res

        # Return the modified trajectory object
        yield [counter, traj_mc, traj.observations]

        counter += 1



def checkMCTrajectories(mc_results, timing_res=np.inf, geometric_uncert=False, nominal_bound=False, \
    counts=None, sample_rng=None):
    """ Filter out MC computed trajectories and only return successful ones. 
    
    Arguments:
        mc_results: [list] A list of Trajectory objects computed with added noise.

    Keyword arguments:
        timing_res: [float] Timing residual from the original LoS trajectory fit.
        geometric_uncert: [bool] If True, all MC runs will be taken to estimate the uncertainty, not just
            the ones with the better cost function value than the pure geometric solution. Use this when
            the lag is not reliable.
        nominal_bound: [bool] The nominal solution is bound to the Earth, so the runs below the escape
            velocity, which have no geocentric orbit, are kept. False by default, in which case only the
            runs with a geocentric orbit are kept.
        counts: [dict] If given, the number of runs which passed the other checks and have an orbit is added
            to its 'runs' entry, and the number of them below the escape velocity to its 'bound' entry, and
            without the pre-atmospheric velocity correction to its 'bound_no_pre_atm' entry. None by
            default.
        sample_rng: [Generator] If given, a run is counted as below the escape velocity by a velocity drawn
            within the direct-fit uncertainty of its initial velocity (see sampledVelocityBound()), as the
            velocities of the runs are sampled later, rather than by its own velocity. None by default.

    Returns:
        [list] A filtered list of trajectories.

    """


    if not geometric_uncert:

        # Take only those solutions which have the timing residuals <= than the initial solution
        mc_results = [mc_traj for mc_traj in mc_results if (mc_traj.timing_res is not None) \
            and (mc_traj.timing_res <= timing_res)]

    ##########

    # Reject those solutions for which LoS angle minimization failed
    mc_results = [mc_traj for mc_traj in mc_results if mc_traj.los_mini_status == True]

    # Count the runs below the escape velocity among the ones with an orbit, with the errors of the
    #   calibration if the runs have them
    if counts is not None:
        count_runs = [getattr(mc_traj, 'calib_run', None) or mc_traj for mc_traj in mc_results]
        orbit_runs = [mc_traj for mc_traj in count_runs if getattr(mc_traj, 'orbit', None) is not None]
        counts['runs'] += len(orbit_runs)

        if sample_rng is None:
            bound_list = [(mc_traj.orbit.isBound(), mc_traj.orbit.isBound()) for mc_traj in orbit_runs]
        else:
            bound_list = [sampledVelocityBound(mc_traj, sample_rng) for mc_traj in orbit_runs]

        counts['bound'] += sum([int(bound) for bound, _ in bound_list])
        counts['bound_no_pre_atm'] += sum([int(bound) for _, bound in bound_list])

    # Keep the runs below the escape velocity if the nominal solution is bound to the Earth
    if nominal_bound:
        mc_results = [mc_traj for mc_traj in mc_results if (getattr(mc_traj, 'orbit', None) is not None) \
            and (mc_traj.orbit.isBound() or (mc_traj.orbit.ra_g is not None))]

    # Reject those solutions for which the orbit could not be calculated
    else:
        mc_results = [mc_traj for mc_traj in mc_results if (getattr(mc_traj, 'orbit', None) is not None) \
            and (mc_traj.orbit.ra_g is not None) and (mc_traj.orbit.dec_g is not None)]

    log.info('{} successful MC runs done...'.format(len(mc_results)))

    return mc_results



def _MCTrajSolve(params):
    """ Internal function. Does a Monte Carlo run of the given trajectory object. Used as a function for
        parallelization. 

        If the errors of the calibration were drawn (traj.mc_calib_errors), a run which is kept is also solved
        with them on top of the same noise, and this second solution is stored in traj.calib_run. The first
        one decides if the run is kept and which run is the best, so a run is not rejected for a larger
        common error of its stations. The second one gives the uncertainties.

    Arguments:
        params: [list]
            - i: [int] Number of MC run to be printed out.
            - traj: [Trajectory object] Trajectory object on which the run will be performed.
            - observations: [list] A list of observations with no noise.

    Return:
        traj: [Trajectory object] Trajectory object with the MC solution.

    """

    i, traj, observations = params

    # NOTE: as this is in a spawned or forked child process, no logger is available
    print('Run No. {}'.format(i + 1))

    # Clear nominal solution fields so a failed MC run is never mistaken for a valid clone of traj
    traj.los_mini_status = False
    traj.orbit = None
    traj.timing_res = None
    traj.timing_minimization_successful = False

    # Copy the run before it is solved, if the errors of the calibration were drawn
    traj_calib = None
    if getattr(traj, 'mc_calib_errors', None) is not None:
        traj_calib, observations_calib = copy.deepcopy(traj), copy.deepcopy(observations)
        del traj.mc_calib_errors, traj.mc_timing_limit

    traj.run(_mc_run=True, _orig_obs=observations)

    # Solve the run with the errors of the calibration, unless it will be rejected
    if (traj_calib is not None) and traj.los_mini_status and ((traj_calib.mc_timing_limit is None) \
        or ((traj.timing_res is not None) and (traj.timing_res <= traj_calib.mc_timing_limit))):

        for obs, obs_noise, errors in zip(observations_calib, traj_calib.observations, \
            traj_calib.mc_calib_errors):

            # Take the times of this run, as other runs may have changed the ones of the shared observations
            obs.time_data = np.copy(obs_noise.time_data)
            obs.updateJulianDates(traj_calib.jdt_ref)

            # The lengths are computed on the observations with no noise, so they are moved as well
            if errors is not None:
                shifts = obs.calibrationShift(errors)
                obs.shiftDirections(shifts)
                obs_noise.shiftDirections(shifts)

        traj_calib.run(_mc_run=True, _orig_obs=observations_calib)
        traj_calib.mc_timing_res = traj.timing_res
        traj.calib_run = traj_calib

    return traj



def calibrationErrorRuns(mc_results, traj, nominal_bound=False):
    """ Take the Monte Carlo runs with the errors of the astrometric calibration of the stations, which give
        the uncertainties if the error of any station is known.

    Arguments:
        mc_results: [list] Trajectory objects of the Monte Carlo runs with the noise of the points only, which
            may include the original one.
        traj: [Trajectory object] Original solution.

    Keyword arguments:
        nominal_bound: [bool] The nominal solution is bound to the Earth, so the runs below the escape
            velocity are kept. False by default.

    Return:
        [list] Trajectory objects of the runs with the errors of the calibration, and the original one if it
            was given. The given list if there are no such runs.
    """

    calib_runs = [mc_traj.calib_run for mc_traj in mc_results \
        if getattr(mc_traj, 'calib_run', None) is not None]
    if not calib_runs:
        return mc_results

    # Detach the runs, so they are not saved with the best run
    for mc_traj in mc_results:
        if hasattr(mc_traj, 'calib_run'):
            del mc_traj.calib_run

    # Keep the runs with a solution, whatever their timing residuals
    calib_runs = checkMCTrajectories(calib_runs, geometric_uncert=True, nominal_bound=nominal_bound)
    if len(calib_runs) < 2:
        log.warning('Not enough good Monte Carlo runs with the errors of the calibration, they are not used!')
        return mc_results

    return calib_runs + [mc_traj for mc_traj in mc_results if mc_traj is traj]



def timingWeightedRun(mc_results, traj):
    """ Choose the Monte Carlo run nearest the mean of the runs weighted by the likelihood of their timing
        residuals, exp(-chi2/2), rather than the run with the lowest timing residuals (Vida et al. 2020).

    References:
        Vida, D., Gural, P. S., Brown, P. G., Campbell-Brown, M., & Wiegert, P. (2020). Estimating
            trajectories of meteors: an observational Monte Carlo approach - I. Theory. MNRAS, 491(2),
            2688-2705.

    Arguments:
        mc_results: [list] Trajectory objects of the Monte Carlo runs, which may include the original one.
        traj: [Trajectory object] Original solution, whose timing residuals set the residual variance scale.

    Return:
        [int] Index of the chosen run in mc_results.
    """

    # Collect fallback timing residuals (mean abs s for drag fit, mean square s^2 for legacy)
    raw_timing_res = np.array([np.inf if (traj_tmp.timing_res is None) else traj_tmp.timing_res \
        for traj_tmp in mc_results], dtype=np.float64)
    raw_finite = np.isfinite(raw_timing_res)
    lowest = int(np.argmin(np.where(raw_finite, raw_timing_res, np.inf)))

    # Use drag-fit RMS timing residuals and effective independent count n_data/tau_int when available
    df_orig = getattr(traj, 'drag_timing_fit', None)
    drag_fits = [getattr(traj_tmp, 'drag_timing_fit', None) for traj_tmp in mc_results]
    drag_ok = [(df_tmp is not None) and np.isfinite(df_tmp.res_rms_s) for df_tmp in drag_fits]
    use_drag = (df_orig is not None) and np.isfinite(df_orig.res_rms_s) and (df_orig.res_rms_s > 0.0) \
        and (sum(drag_ok) >= 3)

    if use_drag:

        res_sq = np.array([df_tmp.res_rms_s**2 if ok else np.inf for df_tmp, ok in zip(drag_fits, drag_ok)], \
            dtype=np.float64)
        ref_sq = float(df_orig.res_rms_s**2)
        tau_int = float(max(getattr(df_orig, 'res_tau_int', 1.0), 1.0))
        n_eff = float(df_orig.n_data)/tau_int

    else:

        res_sq = raw_timing_res
        ref_sq = float(traj.timing_res) if (traj.timing_res is not None) else np.nan
        n_eff = float(sum([int(np.count_nonzero(np.asarray(obs.ignore_list) == 0)) \
            for obs in getattr(traj, 'observations', []) if not obs.ignore_station]))

    # Keep only runs with finite residual scale and valid geometry and speed features
    valid = np.isfinite(res_sq) & np.array([(traj_tmp.radiant_eci_mini is not None) \
        and (traj_tmp.state_vect_mini is not None) and (traj_tmp.v_init is not None) \
        and np.all(np.isfinite(traj_tmp.radiant_eci_mini)) \
        and np.all(np.isfinite(traj_tmp.state_vect_mini)) and np.isfinite(traj_tmp.v_init) \
        for traj_tmp in mc_results], dtype=bool)

    # Fall back to the lowest timing residual if the residuals cannot be scaled
    if (not np.isfinite(ref_sq)) or (ref_sq <= 0.0) or (n_eff <= 0.0) or (np.count_nonzero(valid) < 3):
        return lowest

    # Weight the runs by the likelihood of their timing residuals relative to the lowest run
    chi2 = n_eff*res_sq[valid]/ref_sq
    weights = np.exp(-0.5*(chi2 - np.min(chi2)))
    weights /= np.sum(weights)

    # Extract radiants and state vectors of valid runs
    runs = [traj_tmp for traj_tmp, ok in zip(mc_results, valid) if ok]
    radiants = np.array([vectNorm(traj_tmp.radiant_eci_mini) for traj_tmp in runs])
    state_vects = np.array([traj_tmp.state_vect_mini for traj_tmp in runs])

    # Build two orthonormal directions across the weighted mean radiant
    mean_radiant_raw = np.sum(weights[:, None]*radiants, axis=0)
    if np.linalg.norm(mean_radiant_raw) <= 0.0:
        return lowest
    mean_radiant = vectNorm(mean_radiant_raw)
    axis = np.zeros(3)
    axis[np.argmin(np.abs(mean_radiant))] = 1.0
    across1 = vectNorm(np.cross(mean_radiant, axis))
    across2 = np.cross(mean_radiant, across1)

    # Describe each run by its radiant and position across the line, and its initial velocity
    offsets = state_vects - np.sum(weights[:, None]*state_vects, axis=0)
    features = np.column_stack([np.dot(radiants, across1), np.dot(radiants, across2), \
        np.dot(offsets, across1), np.dot(offsets, across2), [traj_tmp.v_init for traj_tmp in runs]])

    # Scale each feature by its spread over the runs
    spread = np.std(features, axis=0)
    spread[spread == 0.0] = 1.0

    # Return the run nearest the weighted mean
    mean_features = np.sum(weights[:, None]*features, axis=0)
    distances = np.sum(((features - mean_features)/spread)**2, axis=1)

    return int(np.flatnonzero(valid)[np.argmin(distances)])



def monteCarloTrajectory(traj, mc_runs=None, mc_pick_multiplier=1, noise_sigma=1, geometric_uncert=False, \
    plot_results=True, mc_cores=None, max_runs=None, cancel_check=None):
    """ Estimates uncertainty in the trajectory solution by doing Monte Carlo runs. The MC runs are done
        in parallel on all available computer cores.

        The uncertainty is taken as the standard deviation of angular measurements. Each point is sampled
        mc_pick_multiplier times using a symmetric 2D Gaussian kernel.

        If the error of the astrometric calibration of any station is known (ObservedPoints.calib_error), the
        uncertainties also have the common error of all points of a station. The solution is the same as
        without it.

    Arguments:
        traj: [Trajectory object] initial trajectory on which Monte Carlo runs will be performed

    Keyword arguments:
        mc_runs: [int] A fixed number of Monte Carlo simulations. None by default. If it is given, it will
            override mc_pick_multiplier.
        mc_pick_multiplier: [int] Number of MC samples that will be taken for every point. 1 by default.
        noise_sigma: [float] Number of standard deviations to use for adding Gaussian noise to original 
            measurements.
        geometric_uncert: [bool] If True, all MC runs will be taken to estimate the uncertainty, not just
            the ones with the better cost function value than the pure geometric solution. Use this when
            the lag is not reliable.
        plot_results: [bool] Plot the trajectory and orbit spread. True by default.
        mc_cores: [int] Number of CPU cores to use for Monte Carlo parallel processing. None by default,
            which means that all available cores will be used.
        max_runs: [int] Maximum number of runs. None by default, which will limit the runs to 10x req_num.
    """



    ### DO MONTE CARLO RUNS ###
    ##########################################################################################################

    # If a fixed number of Monte Carlo simulations is given, use it
    if mc_runs is not None:

        mc_runs = mc_runs

    else:

        # Calculate the total number of Monte Carlo runs, so every point is sampled mc_pick_multiplier times.
        mc_runs = sum([len(obs.time_data) for obs in traj.observations])
        mc_runs = mc_runs*mc_pick_multiplier


    log.info("Doing {} successful Monte Carlo runs...".format(mc_runs))


    # Runs with systematic errors of the stations cannot be judged by their timing residuals
    with_systematics = getattr(traj, 'mc_systematics', None) is not None
    if with_systematics:
        geometric_uncert = True

    # Init the trajectory noise generator
    traj_generator = trajNoiseGenerator(traj, noise_sigma, geometric_uncert=geometric_uncert)

    # Keep the runs below the escape velocity if the nominal solution is bound to the Earth
    nominal_bound = (traj.orbit is not None) and traj.orbit.isBound()

    # The velocities are sampled within their direct-fit uncertainty when the runs only vary the geometry
    sample_velocities = (not traj.estimate_timing_vel) or (getattr(traj, 'drag_timing_fit', None) is not None)

    # Count the runs below the escape velocity before they are filtered, by a velocity drawn as it is
    #   sampled later if the velocities are sampled, with a random number generator of its own
    mc_counts = {'runs': 0, 'bound': 0, 'bound_no_pre_atm': 0}
    sample_rng = np.random.default_rng(0) if sample_velocities else None

    # Run the MC solutions
    results_check_kwagrs = {"timing_res": traj.timing_res, "geometric_uncert": geometric_uncert, \
        "nominal_bound": nominal_bound, "counts": mc_counts, "sample_rng": sample_rng}
    mc_results = parallelComputeGenerator(traj_generator, _MCTrajSolve, checkMCTrajectories, mc_runs, \
        results_check_kwagrs=results_check_kwagrs, n_proc=mc_cores, max_runs=max_runs, \
        cancel_check=cancel_check)


    # If there are no MC runs which were successful, recompute using geometric uncertainties
    if len(mc_results) < 2:
        log.info("No successful MC runs, computing geometric uncertanties...")

        # Run the MC solutions
        geometric_uncert = True
        results_check_kwagrs["geometric_uncert"] = geometric_uncert
        traj_generator = trajNoiseGenerator(traj, noise_sigma, geometric_uncert=geometric_uncert)
        mc_counts.update(runs=0, bound=0, bound_no_pre_atm=0)
        mc_results = parallelComputeGenerator(traj_generator, _MCTrajSolve, checkMCTrajectories, mc_runs, \
            results_check_kwagrs=results_check_kwagrs, n_proc=mc_cores, max_runs=max_runs, \
            cancel_check=cancel_check)


    # Add the original trajectory in the Monte Carlo results, if it is the one which has the best length match
    if (traj.orbit.ra_g is not None) or nominal_bound:
        mc_results.append(traj)

    
    ##########################################################################################################


    # Break the function if there are no trajectories to process
    if len(mc_results) < 2:
        log.warning('!!! Not enough good Monte Carlo runs for uncertaintly estimation!')
        return traj, None


    # With systematic errors of the stations the runs are not better solutions, so keep the original one
    if with_systematics:
        traj_best = traj

    # Choose the run nearest the mean of the runs weighted by their timing residuals, among the runs bound
    #   to the Earth if the nominal solution is bound, so the chosen run has no heliocentric orbit either
    elif nominal_bound:
        bound_runs = [mc_traj for mc_traj in mc_results if mc_traj.orbit.isBound()]
        traj_best = bound_runs[timingWeightedRun(bound_runs, traj)]

    else:
        best_traj_ind = timingWeightedRun(mc_results, traj)

        # Choose the best trajectory
        traj_best = mc_results[best_traj_ind]

    # Assign geometric uncertainty flag, if it was changed
    traj_best.geometric_uncert = geometric_uncert

    # Keep the formal LoS covariance from the measured lines of sight rather than a noisy MC draw
    traj_best.los_covariance = getattr(traj, 'los_covariance', None)
    traj_best.los_frame = getattr(traj, 'los_frame', None)

    # Take the uncertainties from the runs with the errors of the calibration, if they are known
    mc_results = calibrationErrorRuns(mc_results, traj, nominal_bound=nominal_bound)

    # Attach Monte Carlo drag uncertainties and re-evaluate the pre-atmospheric velocity gate
    pre_atm_revoked = False
    if getattr(traj, 'drag_timing_fit', None) is not None:
        pre_atm_revoked = _updateDragMCResults(traj, traj_best, mc_results)

    # Sample the initial velocity within its direct-fit uncertainty when MC runs only vary the geometry
    if sample_velocities:
        mc_results = sampleMCVelocities(mc_results, nominal_bound=nominal_bound)

    log.info('Computing uncertainties...')

    # Calculate the standard deviation of every trajectory parameter
    uncertainties = calcMCUncertainties(mc_results, traj_best, nominal_bound=nominal_bound)

    # Store the fraction of the runs below the escape velocity, without the pre-atmospheric correction if
    #   the gate revoked it
    if mc_counts['runs'] > 0:
        bound_key = 'bound_no_pre_atm' if pre_atm_revoked else 'bound'
        uncertainties.bound_fraction = mc_counts[bound_key]/mc_counts['runs']

    log.info('Computing covariance matrices...')

    # Calculate orbital and initial state vector covariance matrices (angles in degrees)
    traj_best.orbit_cov, traj_best.state_vect_cov = calcCovMatrices(mc_results, nominal_bound=nominal_bound)


    ### PLOT RADIANT SPREAD (Vg color and length stddev) ###
    ##########################################################################################################

    # Plot the spread of the geocentric radiant and the orbit only if the nominal solution has them
    plot_orbit = (traj.orbit is not None) and (not nominal_bound) and plot_results

    if plot_orbit:

        ra_g_list = np.array([traj_temp.orbit.ra_g for traj_temp in mc_results])
        dec_g_list = np.array([traj_temp.orbit.dec_g for traj_temp in mc_results])
        v_g_list = np.array([traj_temp.orbit.v_g for traj_temp in mc_results])/1000
        timing_res_list = np.array([traj_temp.timing_res for traj_temp in mc_results])

        # Color code Vg and length standard deviation
        for plt_flag in ['vg', 'time_res']:

            # Init a celestial plot
            m = CelestialPlot(ra_g_list, dec_g_list, projection='stere', bgcolor='w')

            if plt_flag == 'vg':

                # Plot all MC radiants (geocentric velocities)
                m.scatter(ra_g_list, dec_g_list, c=v_g_list, s=2)

                m.colorbar(label='$V_g$ (km/s)')


                if traj.orbit.ra_g is not None:
                    
                    # Plot original radiant
                    m.scatter(traj.orbit.ra_g, traj.orbit.dec_g, s=20, facecolors='none', edgecolors='r')


                if traj_best.orbit.ra_g is not None:
                    
                    # Plot MC best radiant
                    m.scatter(traj_best.orbit.ra_g, traj_best.orbit.dec_g, s=20, facecolors='none', edgecolors='g')



            elif plt_flag == 'time_res':

                timing_res_list_ms = 1000*timing_res_list

                v_min = np.min(timing_res_list_ms)
                v_max = np.max(timing_res_list_ms)

                # Determine the limits of the colorbar if there are more points
                if len(timing_res_list) > 4:

                    v_max = np.median(timing_res_list_ms) + 2*np.std(timing_res_list_ms)


                # Plot all MC radiants (length fit offsets)
                m.scatter(ra_g_list, dec_g_list, c=timing_res_list_ms, s=2, vmin=v_min, vmax=v_max)

                m.colorbar(label='Time residuals (ms)')


                # Plot original radiant
                m.scatter(traj.orbit.ra_g, traj.orbit.dec_g, s=20, facecolors='none', edgecolors='r')

                # Plot MC best radiant
                m.scatter(traj_best.orbit.ra_g, traj_best.orbit.dec_g, s=20, facecolors='none', edgecolors='g')



            plt.title('Monte Carlo - geocentric radiant')
            # plt.xlabel('$\\alpha_g (\\degree)$')
            # plt.ylabel('$\\delta_g (\\degree)$')

            # plt.tight_layout()

            if traj.save_results:
                savePlot(plt, traj.file_name + '_monte_carlo_eq_' + plt_flag + '.' + traj.plot_file_type, \
                    output_dir=traj.output_dir)


            if traj.show_plots:
                plt.show()

            else:
                plt.clf()
                plt.close()

    ##########################################################################################################



    ### PLOT ORBITAL ELEMENTS SPREAD ###
    ##########################################################################################################

    if plot_orbit:

        a_list = np.array([traj_temp.orbit.a for traj_temp in mc_results])
        incl_list = np.array([traj_temp.orbit.i for traj_temp in mc_results])
        e_list = np.array([traj_temp.orbit.e for traj_temp in mc_results])
        peri_list = np.array([traj_temp.orbit.peri for traj_temp in mc_results])
        q_list = np.array([traj_temp.orbit.q for traj_temp in mc_results])

        fig = plt.figure()

        ax1 = fig.add_subplot(2, 2, 1)
        ax2 = fig.add_subplot(2, 2, 2, sharey=ax1)
        ax3 = fig.add_subplot(2, 2, 3)
        ax4 = fig.add_subplot(2, 2, 4, sharey=ax3)

        # Compute the number of bins
        nbins = int(np.ceil(np.sqrt(len(a_list))))
        if nbins < 10:
            nbins = 10

        # Semimajor axis vs. inclination
        ax1.hist2d(a_list, np.degrees(incl_list), bins=nbins)
        ax1.set_xlabel('a (AU)')
        ax1.set_ylabel('Inclination (deg)')
        plt.setp(ax1.get_xticklabels(), rotation=30, horizontalalignment='right')
        #ax1.get_xaxis().get_major_formatter().set_useOffset(False)
        ax1.ticklabel_format(useOffset=False)

        # Plot the first solution and the MC solution
        if traj.orbit.a is not None:
            ax1.scatter(traj.orbit.a, np.degrees(traj.orbit.i), c='r', linewidth=1, edgecolors='w')

        if traj_best.orbit.a is not None:
            ax1.scatter(traj_best.orbit.a, np.degrees(traj_best.orbit.i), c='g', linewidth=1, edgecolors='w')



        # Plot argument of perihelion vs. inclination
        ax2.hist2d(np.degrees(peri_list), np.degrees(incl_list), bins=nbins)
        ax2.set_xlabel('peri (deg)')
        plt.setp(ax2.get_xticklabels(), rotation=30, horizontalalignment='right')
        #ax2.get_xaxis().get_major_formatter().set_useOffset(False)
        ax2.ticklabel_format(useOffset=False)

        # Plot the first solution and the MC solution
        if traj.orbit.peri is not None:
            ax2.scatter(np.degrees(traj.orbit.peri), np.degrees(traj.orbit.i), c='r', linewidth=1, \
                edgecolors='w')

        if traj_best.orbit.peri is not None:
            ax2.scatter(np.degrees(traj_best.orbit.peri), np.degrees(traj_best.orbit.i), c='g', linewidth=1, \
                edgecolors='w')

        ax2.tick_params(
            axis='y',          # changes apply to the y-axis
            which='both',      # both major and minor ticks are affected
            left='off',        # ticks along the left edge are off
            labelleft='off')   # labels along the left edge are off


        # Plot eccentricity vs. perihelion distance
        ax3.hist2d(e_list, q_list, bins=nbins)
        ax3.set_xlabel('Eccentricity')
        ax3.set_ylabel('q (AU)')
        plt.setp(ax3.get_xticklabels(), rotation=30, horizontalalignment='right')
        #ax3.get_xaxis().get_major_formatter().set_useOffset(False)
        ax3.ticklabel_format(useOffset=False)

        # Plot the first solution and the MC solution
        if traj.orbit.e is not None:
            ax3.scatter(traj.orbit.e, traj.orbit.q, c='r', linewidth=1, edgecolors='w')

        if traj_best.orbit.e is not None:
            ax3.scatter(traj_best.orbit.e, traj_best.orbit.q, c='g', linewidth=1, edgecolors='w')

        # Plot argument of perihelion vs. perihelion distance
        ax4.hist2d(np.degrees(peri_list), q_list, bins=nbins)
        ax4.set_xlabel('peri (deg)')
        plt.setp(ax4.get_xticklabels(), rotation=30, horizontalalignment='right')
        #ax4.get_xaxis().get_major_formatter().set_useOffset(False)
        ax4.ticklabel_format(useOffset=False)

        # Plot the first solution and the MC solution
        if traj.orbit.peri is not None:
            ax4.scatter(np.degrees(traj.orbit.peri), traj.orbit.q, c='r', linewidth=1, edgecolors='w')

        if traj_best.orbit.peri is not None:
            ax4.scatter(np.degrees(traj_best.orbit.peri), traj_best.orbit.q, c='g', linewidth=1, \
                edgecolors='w')
            

        ax4.tick_params(
            axis='y',          # changes apply to the y-axis
            which='both',      # both major and minor ticks are affected
            left='off',        # ticks along the left edge are off
            labelleft='off')   # labels along the left edge are off
        

        plt.tight_layout()
        plt.subplots_adjust(wspace=0)


        if traj.save_results:
            savePlot(plt, traj.file_name + '_monte_carlo_orbit_elems.' + traj.plot_file_type, 
                output_dir=traj.output_dir)


        if traj.show_plots:
            plt.show()

        else:
            plt.clf()
            plt.close()

    ##########################################################################################################


    return traj_best, uncertainties


def copyUncertainties(traj_source, traj_target, copy_mc_traj_instances=False):
    """ Copy uncertainties from one trajectory to the other. 
    
    Arguments:
        traj_source: [Trajectory object] Trajectory object with uncertainties.
        traj_target: [Trajectory object] Trajectory object to which uncertainties will be copied.

    Keyword arguments:
        copy_mc_traj_instances: [bool] Copy all trajectory instances generated during the MC procedure.
            This will make the trajectory pickle file very large. False by default.

    Return:
        traj_target: [Trajectory object] Target trajectory object with copied uncertainties.
    """

    # Copy covariance matrices
    traj_target.orbit_cov, traj_target.state_vect_cov = copy.deepcopy(traj_source.orbit_cov), \
        copy.deepcopy(traj_source.state_vect_cov)

    # Copy uncertainties
    traj_target.uncertainties = copy.deepcopy(traj_source.uncertainties)

    # Handle individual trajectory instances
    if not copy_mc_traj_instances:
        if traj_target.uncertainties is not None:
            del traj_target.uncertainties.mc_traj_list
            traj_target.uncertainties.mc_traj_list = []


    return traj_target




@njit
def applyGravityDrop(eci_coord, t, r0, gravity_factor, vz):
    """ Given the ECI position of the meteor and the duration of flight, this function calculates the
        drop caused by gravity and returns ECI coordinates of the meteor corrected for gravity drop. As
        gravitational acceleration changes with height, the rate of drop changes too. We assumed that the vertical
        component of the meteor's velocity is constant to derive the modified drop equation.

    Arguments:
        eci_coord: [ndarray] (x, y, z) ECI coordinates of the meteor at the given time t (meters).
        t: [float] Time of meteor since the beginning of the trajectory. Negative before the beginning, where
            the meteor is below the line too, as the path is a parabola about the beginning.
        r0: [float] Distance from the centre of the Earth of the beginning of the meteor.
        gravity_factor: [float] Factor by which the gravity drop will be multiplied.
        vz: [float] Vertical component of the meteor's velocity.

    """

    # Define the mass of the Earth
    earth_mass = 5.9722e24 # kg

    # The derived drop function does not work for small vz's, thus the classical drop function is used
    if abs(vz) < 100:

        # Make sure r0 is not 0
        if r0 == 0:
            r0 = 1e-10

        # Calculate gravitational acceleration at given ECI coordinates
        g = G*earth_mass/r0**2

        # Calculate the amount of gravity drop from a straight trajectory
        drop = (1.0/2)*g*t**2


    else:

        if r0 == 0:
            r0 = 1e-10

        # Compute the denominator to check it's not 0
        denominator = r0 + vz*t
        if denominator == 0:
            denominator = 1e-10

        # Compute the drop using a drop model with a constant vertical velocity
        drop = (G*earth_mass/vz**2)*(r0/denominator + np.log(denominator/r0) - 1)


    # Apply gravity drop to ECI coordinates
    return eci_coord - gravity_factor*drop*vectNorm(eci_coord)



def applyGravityDrop_vect(eci_coords, t, r0, gravity_factor, vz):
    """ Apply the gravity drop to many points at once, as applyGravityDrop does to one.

    Arguments:
        eci_coords: [ndarray] (x, y, z) ECI coordinates of the meteor (meters), one point per row.
        t: [ndarray] Times of the points since the beginning of the trajectory (s).
        r0: [ndarray] Distances from the centre of the Earth of the beginning of the meteor, one per point
            (meters).
        gravity_factor: [float] Factor by which the gravity drop will be multiplied.
        vz: [float] Vertical component of the meteor's velocity (m/s).

    Return:
        [ndarray] ECI coordinates of the points corrected for the gravity drop, one point per row.
    """

    # Make sure r0 is not 0
    r0 = np.where(r0 == 0, 1e-10, r0)

    # Use the classical drop function for small vz's
    if abs(vz) < 100:
        drop = (1.0/2)*(G*EARTH.MASS/r0**2)*t**2

    # Compute the drop using a drop model with a constant vertical velocity, which is not finite for points
    #   which are not finite
    else:
        denominator = r0 + vz*t
        denominator = np.where(denominator == 0, 1e-10, denominator)

        with np.errstate(invalid='ignore'):
            drop = (G*EARTH.MASS/vz**2)*(r0/denominator + np.log(denominator/r0) - 1)

    # Apply gravity drop to ECI coordinates, which are not finite for lines of sight parallel to the line
    with np.errstate(invalid='ignore'):
        units = eci_coords/np.linalg.norm(eci_coords, axis=1)[:, None]

    return eci_coords - (gravity_factor*drop)[:, None]*units



# Number of times at which the gravity drop is tabulated over the trajectory
GRAVITY_DROP_POINTS = 1001

# Lowest speed of the velocity from which the drag slowing the gravity drop is computed (m/s)
GRAVITY_DROP_MIN_VEL = 1000.0

# Smallest number of used points to which the drag equation is fitted for the speeds of the gravity drop
GRAVITY_VEL_MIN_POINTS = 12



def gravityDropVelocity(time_table, vel, t0, t_drop):
    """ Take the speed of the meteor at the given times from a table of speeds against time.

    Arguments:
        time_table: [ndarray] Times of the table, as the times of the observations (s), increasing.
        vel: [ndarray] Speeds of the table (m/s).
        t0: [float] Time of the origin of the gravity drop, as the times of the observations (s).
        t_drop: [ndarray] Times from the origin of the gravity drop (s).

    Return:
        [ndarray] Speeds at the given times (m/s), the end speeds outside of the table.
    """

    return np.interp(np.asarray(t_drop, dtype=np.float64) + t0, time_table, vel)



def gravityDropTable(state_vect, radiant_eci, time_rel, vel, gravity_factor, air_rotation=True):
    """ Compute the drop of the meteor below the fitted line by gravity at the given times. Only gravity
        across the path drops the meteor below the line, as gravity along the path changes the speed, which
        the lengths along the line already have. The drag slows the speed of the drop as it slows the meteor,
        so the speed across the path follows dw/dt = g_across - (a_drag/v)*w, with the speed and the line
        tangent to the path at the origin. The air rotates with the Earth, so the drag also pulls the meteor
        towards the velocity u of the air across the path, as
        dw/dt = g_across + a_drag/(v - u_along)*(u_across - w).

    Arguments:
        state_vect: [ndarray] ECI coordinates of the point on the line at the origin of the drop (m).
        radiant_eci: [ndarray] Unit vector of the radiant in ECI, against the motion.
        time_rel: [ndarray] Times from the origin of the drop (s), increasing, with one of them 0.
        vel: [ndarray] Speeds of the meteor at those times (m/s).
        gravity_factor: [float] Factor by which gravity is multiplied.

    Keyword arguments:
        air_rotation: [bool] Take the drag against the air which rotates with the Earth into account. If
            False, the air is at rest in ECI. True by default.

    Return:
        drop: [ndarray] ECI vectors of the drop at the given times (m), one row per time.
    """

    time_rel = np.asarray(time_rel, dtype=np.float64)
    vel = np.maximum(np.asarray(vel, dtype=np.float64), GRAVITY_DROP_MIN_VEL)
    motion = -vectNorm(np.asarray(radiant_eci, dtype=np.float64))

    # Index of the origin, from which the drop is integrated in both directions
    i0 = int(np.argmin(np.abs(time_rel)))

    def cumulative(y):
        """ Integrate the given values over the times with the trapezoidal rule, from 0 at the origin. """

        steps = 0.5*(y[1:] + y[:-1])*np.diff(time_rel).reshape((-1,) + (1,)*(y.ndim - 1))
        integral = np.concatenate([np.zeros((1,) + y.shape[1:]), np.cumsum(steps, axis=0)])

        return integral - integral[i0]

    # Points along the line, from which gravity is taken
    points = state_vect + np.outer(cumulative(vel), motion)
    r = np.linalg.norm(points, axis=1)
    g = -gravity_factor*G*EARTH.MASS*points/r[:, None]**3

    # Split gravity into the parts along and across the path
    g_along = np.dot(g, motion)
    g_across = g - np.outer(g_along, motion)

    # Take the velocity of the air, which rotates with the Earth, at the points along the line
    air = earthRotationVelocity(points) if air_rotation else np.zeros_like(points)
    air_along = np.dot(air, motion)
    air_across = air - np.outer(air_along, motion)

    # The drag decelerates the meteor by the change of the speed, without the gravity along the path, against
    #   the speed relative to the air
    drag_rate = np.maximum(g_along - np.gradient(vel, time_rel), 0.0)/np.maximum(vel - air_along, \
        GRAVITY_DROP_MIN_VEL)

    # Integrate the speed of the drop with the factor by which the drag damps it, and then the drop
    damping = np.exp(-cumulative(drag_rate))
    w = damping[:, None]*cumulative((g_across + drag_rate[:, None]*air_across)/damping[:, None])
    drop = cumulative(w)

    return drop



def gravityDropOrigin(observations, state_vect, radiant_eci, gravity_vel, t0):
    """ Compute the point on the line at the origin of the gravity drop, from the first used picks of the used
        stations moved back to the origin with the speed (see gravityDropReference).

    Arguments:
        observations: [list] A list of ObservedPoints objects.
        state_vect: [ndarray] ECI coordinates of a point on the line (m).
        radiant_eci: [ndarray] Unit vector of the radiant in ECI.
        gravity_vel: [tuple] Speeds of the meteor against time, see Trajectory.gravity_vel.
        t0: [float] Time of the origin of the drop (s).

    Return:
        [ndarray] ECI coordinates of the point (m).
    """

    v0 = gravityDropVelocity(*gravity_vel, t0, [0.0])[0]
    eci0, _ = gravityDropReference(observations, state_vect, radiant_eci, v_init=v0)

    return eci0



def gravityDropVectors(state_vect, radiant_eci, t_drop, gravity_vel, t0, gravity_factor, air_rotation=True):
    """ Compute the drop of the meteor below the fitted line by gravity at the given times, from a table of
        its speeds (see gravityDropTable).

    Arguments:
        state_vect: [ndarray] ECI coordinates of the point on the line at the origin of the drop (m).
        radiant_eci: [ndarray] Unit vector of the radiant in ECI, against the motion.
        t_drop: [ndarray] Times from the origin of the drop (s).
        gravity_vel: [tuple] Times (s) and speeds (m/s) of the meteor, see Trajectory.gravity_vel.
        t0: [float] Time of the origin of the drop, as the times of the observations (s).
        gravity_factor: [float] Factor by which gravity is multiplied.

    Keyword arguments:
        air_rotation: [bool] Take the drag against the air which rotates with the Earth into account (see
            gravityDropTable). True by default.

    Return:
        drop: [ndarray] ECI vectors of the drop at the given times (m), one row per time.
    """

    t_drop = np.atleast_1d(np.asarray(t_drop, dtype=np.float64))

    # There is no drop at the origin
    if np.all(t_drop == 0):
        return np.zeros((len(t_drop), 3))

    # Tabulate the drop between the earliest and the latest time, with the origin among the times
    time_grid = np.union1d(np.linspace(min(np.min(t_drop), 0.0), max(np.max(t_drop), 0.0), \
        GRAVITY_DROP_POINTS), [0.0])
    vel = gravityDropVelocity(*gravity_vel, t0, time_grid)
    drop_grid = gravityDropTable(state_vect, radiant_eci, time_grid, vel, gravity_factor, \
        air_rotation=air_rotation)

    return np.column_stack([np.interp(t_drop, time_grid, drop_grid[:, i]) for i in range(3)])



def generateTrajectoryID(traj):
    """ Given trajectory parameters, generate a unique trajectory ID. 
    
    Arguments:
        traj: [Trajectory object]

    Return:
        traj_id: [str] Trajectory ID in the YYYYMMDDHHMMSS_#hash format.

    """

    # Get the timestamp
    timestamp = jd2Date(traj.jdt_ref, dt_obj=True).strftime("%Y%m%d%H%M%S")

    # Serialize the measurements and stick them into the hashing function
    hashable_string = "{:.10f}".format(traj.jdt_ref) + str(traj.jdt_ref) + str(traj.rbeg_lat) \
        + str(traj.rbeg_lon) + str(traj.rbeg_ele) + str(traj.rend_lat) + str(traj.rend_lon) \
        + str(traj.rend_ele)

    # Make an MD5 hash and only take the first 5 characters
    hasher = hashlib.md5(hashable_string.encode())
    hash_str = base64.urlsafe_b64encode(hasher.digest()).decode()[:5]
    hash_str = hash_str.replace(";", "0").replace(",", '1').replace("_", '2').replace("-", '3')

    traj_id = timestamp + "_" + hash_str

    return traj_id


def addTrajectoryID(traj):
    """ Checks if the trajectory ID is present or not, and add it if it's missing. """

    if (traj.traj_id is None) or (traj.traj_id == "None"):
        traj.traj_id = generateTrajectoryID(traj)

    return traj



# Maximum length grid size used when solving the drag equation on very long trajectories
DRAG_TRAJ_MAX_GRID_POINTS = 400

# Target grid spacing along the trajectory (m)
DRAG_TRAJ_GRID_STEP = 500.0

# Minimum unobserved length gap to treat as a separate gap window (m)
DRAG_TRAJ_MIN_GAP = 2000.0

# Factor of the local point spacing above which an intra-station gap splits an observed window
DRAG_TRAJ_GAP_FACTOR = 3.0

# Entry angle below which the automatic choice uses the drag-coupled solver (deg)
DRAG_AUTO_MAX_ENTRY_ANGLE = 10.0

# Minimum duration of a deep meteor for which the automatic choice uses the drag-coupled solver (s)
DRAG_AUTO_MIN_DURATION = 2.0

# Maximum end height of a long meteor for which the automatic choice uses the drag-coupled solver (m)
DRAG_AUTO_MAX_END_HT = 50000.0

# Minimum unobserved gap for the automatic choice, as a fraction of the observed length
DRAG_AUTO_MIN_GAP_FRAC = 0.1

# Minimum number of points on each side of an unobserved gap for the automatic choice
DRAG_AUTO_MIN_GAP_POINTS = 3

# Maximum number of fixed-point iterations for the rotating-air drag scale
DRAG_TRAJ_AIR_MAX_ITER = 10

# Speed convergence tolerance for the rotating-air drag scale (m/s)
DRAG_TRAJ_AIR_TOL = 1e-6

# Default convergence tolerance on incremental station time offsets between coupled passes (s)
DRAG_TRAJ_DT_TOL = 5e-3

# Convergence tolerance on the largest change of the model speeds between coupled passes (m/s)
DRAG_TRAJ_DV_TOL = 1.0

# Default maximum number of coupled LoS and drag-timing iterations
DRAG_TRAJ_MAX_ITER = 4

# Default upper bound on initial ballistic coefficient K_0 (m^2/kg) to prevent high-altitude noise overfitting
#   on short faint meteors (ramps still allow K to grow above K_0 during fragmentation)
DRAG_TRAJ_MAX_K0 = 10.0

# Valid methods for handling early-track deceleration in the drag-coupled initial velocity fit
DRAG_INITIAL_VELOCITY_METHODS = (
    'full_drag_fit',
    'constant_early_velocity',
    'early_decel_from_late_drag',
    'early_decel_from_photometric_mass',
)

# Default fraction of track length with zero drag in the faint-meteor early-velocity methods
DRAG_EARLY_ZERO_FRAC = 0.4

# Smallest improvement of the chi-square for which the full drag fit replaces the one with zero early drag
DRAG_EARLY_MIN_DCHI2 = 4.0

# Fractional track position where late-track K is sampled for early_decel_from_late_drag
DRAG_LATE_K_REF_FRAC = 0.8

# Ratio K_early / K(0.8) from MetSim erosion profiles for early_decel_from_late_drag
DRAG_LATE_K_RATIO = 0.55

# Upper cap on K_early estimated from late-track drag, and on K at the first point for which the full drag fit
#   replaces the one with zero early drag (m^2/kg)
DRAG_LATE_K_MAX = 1.3

# Empirical single-body coefficient Gamma*A/rho_m^(2/3) for photometric-mass K scaling (m^2*kg^(-2/3))
DRAG_PHOTOMETRIC_K_COEFF = 0.022

# Physical bounds on single-body K_body derived from photometric mass (m^2/kg)
DRAG_PHOTOMETRIC_K_MIN = 0.03
DRAG_PHOTOMETRIC_K_MAX = 2.0

# Smallest number of used points after a flare, from all stations, to give it a knot of K
DRAG_TRAJ_FLARE_MIN_POINTS = 5

# Largest shift of the initial velocity by the knots of K at the flares (standard deviations)
DRAG_TRAJ_FLARE_MAX_DV_SIGMA = 1.0

# Relative tolerance on the cost of the fit with the knots at the flares over the fit without them
DRAG_TRAJ_FLARE_COST_TOL = 1e-2

# Evaluation limits for exploratory cold starts and final or warm-started least-squares refinements
DRAG_TRAJ_EXPLORE_MAX_NFEV = 80
DRAG_TRAJ_REFINE_MAX_NFEV = 250
DRAG_TRAJ_WARM_MAX_NFEV = 100

# Default bulk density (kg/m^3) and physical gating thresholds for terminal dynamic mass reporting
DRAG_TRAJ_BULK_DENSITY = 3500.0
DRAG_TRAJ_TERM_MASS_MAX_HT = 50000.0
DRAG_TRAJ_TERM_MASS_MAX_VEL = 10000.0
DRAG_TRAJ_TERM_MASS_ABLATION_VEL = 4000.0
DRAG_TRAJ_TERM_MASS_MIN_DV = 500.0
DRAG_TRAJ_TERM_MASS_MIN_DV_FRAC = 0.05
DRAG_TRAJ_TERM_MASS_MAX_LOG_K_STD = 1.0

# Physical gating thresholds for applying the pre-atmospheric air-column drag correction to the orbit
DRAG_TRAJ_PRE_ATM_TOP_HT = 250000.0
DRAG_TRAJ_PRE_ATM_MAX_HT_END = 70000.0
DRAG_TRAJ_PRE_ATM_MAX_K0 = 0.1
DRAG_TRAJ_PRE_ATM_MIN_DV = 500.0
DRAG_TRAJ_PRE_ATM_MIN_DV_FRAC = 0.03
DRAG_TRAJ_PRE_ATM_MAX_LOG_K_STD = 1.5
DRAG_TRAJ_PRE_ATM_MAX_DV_FRAC = 0.15

# Thresholds for reporting dark-flight initial conditions and single-body ablation to 3 km/s
DRAG_TRAJ_DARKFLIGHT_MAX_HT = 35000.0
DRAG_TRAJ_DARKFLIGHT_MIN_MASS = 0.01
DRAG_TRAJ_DARKFLIGHT_END_VEL = 3000.0
DRAG_TRAJ_DARKFLIGHT_MIN_HT = 10000.0
DRAG_TRAJ_DARKFLIGHT_SIGMA = ABLATION_COEFF_CHONDRITE

# Minimum dynamic pressure (Pa) required to report a dynamical K-change episode
DRAG_TRAJ_CHANGE_MIN_DYN_PRES = 2000.0

# Smallest upper bound of a ramp of ln K where the air thins along the path, which keeps the bounds of the fit
#   apart
DRAG_TRAJ_THIN_AIR_RAMP_MIN = 1e-3



def measurementTypeText(meastype):
    """ The line of a report which says what the measured coordinates are.

    Arguments:
        meastype: [int] Type of the measurements, 1 to 4, as in Trajectory.

    Return:
        [str] The line, ending with a new line.
    """

    out_str = 'Input measurement type: '

    # Write out measurement type
    if meastype == 1:
        out_str += 'Right Ascension for meas1, Declination for meas2, epoch of date\n'

    elif meastype == 2:
        out_str += 'Azimuth +east of due north for meas1, Elevation angle above the horizon for meas2\n'

    elif meastype == 3:
        out_str += 'Azimuth +west of due south for meas1, Zenith angle for meas2\n'

    elif meastype == 4:
        out_str += 'Azimuth +north of due east for meas1, Zenith angle for meas2\n'

    return out_str



def reportFooter(report_time=None, wmpl_commit=None):
    """ The last lines of a report: when it was made, and the commit of the WMPL version.

    Keyword arguments:
        report_time: [datetime] Time at which the report was made. None by default, in which case it is now.
        wmpl_commit: [str] Commit of the WMPL which computed the solution. None by default, in which case it
            is the commit of this copy of WMPL, found from the location of the package.

    Return:
        [str] The lines, each ending with a new line.
    """

    if report_time is None:
        report_time = datetime.datetime.now(datetime.timezone.utc)

    out_str = "Report generated by the Western Meteor Physics Library (WMPL) on {:s} UTC\n".format( \
        str(report_time))

    if wmpl_commit is None:
        wmpl_commit = wmplGitCommit()

    out_str += "WMPL version commit: {:s}\n".format(wmpl_commit)

    return out_str



def _formatPressure(dyn_pres_pa):
    """ Format dynamic pressure in MPa when >= 100 kPa, otherwise in kPa.

    Arguments:
        dyn_pres_pa: [float] Dynamic pressure (Pa).

    Return:
        [str] Human-readable ASCII pressure string.
    """

    if dyn_pres_pa >= 1e5:
        return "{:.2f} MPa".format(dyn_pres_pa/1e6)

    return "{:.1f} kPa".format(dyn_pres_pa/1e3)



def _stationSubIntervals(len_arr, gap_factor=DRAG_TRAJ_GAP_FACTOR, min_gap_m=DRAG_TRAJ_MIN_GAP):
    """ Split one station's length array into contiguous observed sub-intervals at large internal gaps.

    Arguments:
        len_arr: [ndarray] Observed lengths along the trajectory for one station (m).

    Keyword arguments:
        gap_factor: [float] Multiple of the station's median length step above which a gap splits the
            interval. DRAG_TRAJ_GAP_FACTOR by default.
        min_gap_m: [float] Minimum internal gap length (m). DRAG_TRAJ_MIN_GAP by default.

    Return:
        [list] List of (len_beg, len_end) tuples (m).
    """

    if len(len_arr) == 0:
        return []

    # Sort observed lengths and handle single-point stations
    len_sorted = np.sort(np.asarray(len_arr, dtype=np.float64))
    if len(len_sorted) < 2:
        return [(float(len_sorted[0]), float(len_sorted[0]))]

    # Locate internal gaps exceeding both the minimum length and the scaled median spacing
    diffs = np.diff(len_sorted)
    pos_diffs = diffs[diffs > 0]
    med_step = float(np.median(pos_diffs)) if len(pos_diffs) else 0.0
    gap_thresh = max(min_gap_m, gap_factor*med_step)
    splits = np.where(diffs > gap_thresh)[0]

    # Collect contiguous sub-intervals between splits
    intervals = []
    start = 0
    for split_ind in splits:
        intervals.append((float(len_sorted[start]), float(len_sorted[split_ind])))
        start = split_ind + 1
    intervals.append((float(len_sorted[start]), float(len_sorted[-1])))

    return intervals



def findObservedWindows(len_list, gap_factor=DRAG_TRAJ_GAP_FACTOR, min_gap_m=DRAG_TRAJ_MIN_GAP):
    """ Identify contiguous observed length windows and unobserved gaps from station length arrays.

    Arguments:
        len_list: [list] List of 1D ndarrays of observed lengths along the trajectory per station (m).

    Keyword arguments:
        gap_factor: [float] Multiple of a station's median length step above which an internal gap splits
            its coverage into separate windows. DRAG_TRAJ_GAP_FACTOR by default.
        min_gap_m: [float] Minimum gap length (m) considered an unobserved gap. DRAG_TRAJ_MIN_GAP by default.

    Return:
        (windows, gaps):
            - windows: [list] Sorted list of (len_beg, len_end) tuples of observed windows (m).
            - gaps: [list] Sorted list of (gap_beg, gap_end) tuples of unobserved gaps (m).
    """

    # Collect all contiguous sub-intervals across stations
    intervals = []
    for len_arr in len_list:
        intervals.extend(_stationSubIntervals(len_arr, gap_factor=gap_factor, min_gap_m=min_gap_m))

    if not intervals:
        return [], []

    # Merge overlapping or nearly touching intervals across stations
    intervals.sort()
    merged = [list(intervals[0])]
    for beg, end in intervals[1:]:
        if beg <= merged[-1][1] + 0.25*min_gap_m:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([beg, end])

    # Extract observed windows and the unobserved gaps between consecutive windows
    windows = [(w[0], w[1]) for w in merged]
    gaps = [(windows[i][1], windows[i + 1][0]) for i in range(len(windows) - 1)]

    return windows, gaps



def computeStationCoverage(len_grid, len_list, gap_factor=DRAG_TRAJ_GAP_FACTOR, min_gap_m=DRAG_TRAJ_MIN_GAP):
    """ Count how many stations observe every point on len_grid, and partition the track into overlapping
        (>= 2 stations), single-station (1 station) and unobserved gap (0 stations) spans.

    Arguments:
        len_grid: [ndarray] Sorted grid of lengths along the trajectory (m).
        len_list: [list] List of 1D ndarrays of observed lengths per active station (m).

    Keyword arguments:
        gap_factor: [float] Internal gap splitting factor. DRAG_TRAJ_GAP_FACTOR by default.
        min_gap_m: [float] Minimum gap length (m). DRAG_TRAJ_MIN_GAP by default.

    Return:
        (n_stations_grid, overlap_spans, single_spans, gap_spans):
            - n_stations_grid: [ndarray] Integer count of observing stations at each node of len_grid.
            - overlap_spans: [list] (len_beg, len_end) spans with >= 2 stations (m).
            - single_spans: [list] (len_beg, len_end) spans with exactly 1 station (m).
            - gap_spans: [list] (len_beg, len_end) spans with 0 stations (m).
    """

    def _extractSpans(mask, min_span_m=0.0):
        """ Extract contiguous (len_beg, len_end) spans from a boolean mask on len_grid. """

        if not np.any(mask):
            return []

        padded = np.r_[False, mask, False]
        starts = np.where(padded[1:] & (~padded[:-1]))[0]
        ends = np.where((~padded[1:]) & padded[:-1])[0] - 1

        spans = []
        for s_ind, e_ind in zip(starts, ends):
            beg = float(len_grid[s_ind])
            end = float(len_grid[e_ind])
            if (end - beg) >= min_span_m:
                spans.append((beg, end))

        return spans


    # Count active stations covering each length grid node
    n_stations_grid = np.zeros(len(len_grid), dtype=np.int64)
    for len_arr in len_list:

        sub_intervals = _stationSubIntervals(len_arr, gap_factor=gap_factor, min_gap_m=min_gap_m)
        covered = np.zeros(len(len_grid), dtype=bool)
        for beg, end in sub_intervals:
            covered |= (len_grid >= beg) & (len_grid <= end)

        n_stations_grid += covered.astype(np.int64)

    # Partition the grid into overlapping, single-station and unobserved gap spans
    min_single = max(0.5*min_gap_m, float(len_grid[1] - len_grid[0]) if len(len_grid) > 1 else 0.0)
    overlap_spans = _extractSpans(n_stations_grid >= 2)
    single_spans = _extractSpans(n_stations_grid == 1, min_span_m=min_single)
    gap_spans = _extractSpans(n_stations_grid == 0)

    return n_stations_grid, overlap_spans, single_spans, gap_spans



def buildRampsWithGaps(len_grid, windows, gaps, n_points_total, n_knots=None):
    """ Place monotonic ramps of ln K inside observed windows and one ramp across each unobserved gap.

    Arguments:
        len_grid: [ndarray] Grid of lengths along the trajectory (m).
        windows: [list] Observed length windows as (len_beg, len_end) tuples (m).
        gaps: [list] Unobserved length gaps as (gap_beg, gap_end) tuples (m).
        n_points_total: [int] Total number of used data points across all stations.

    Keyword arguments:
        n_knots: [int] Target number of observed segments of ln K. None by default, which uses one segment
            per 20 points, clipped to [1, 15].

    Return:
        (ramp_beg, ramp_len, is_gap_ramp):
            - ramp_beg: [ndarray] Start lengths of all ramps (m), sorted.
            - ramp_len: [ndarray] Lengths of all ramps (m).
            - is_gap_ramp: [ndarray] Boolean mask, True for ramps spanning an unobserved gap.
    """

    len_first = float(len_grid[0])
    len_last = float(len_grid[-1])

    # Choose the default segment count from the total number of measurements
    if n_knots is None:
        n_knots = int(np.clip(n_points_total/20.0, 1, 15))

    # Without gaps, space ramps uniformly along the whole observed span
    if not gaps:
        ramp_beg = np.linspace(len_first, len_last, n_knots + 1)[:-1]
        ramp_len = np.full(n_knots, max((len_last - len_first)/n_knots, 1.0))

        return ramp_beg, ramp_len, np.zeros(n_knots, dtype=bool)

    # Allocate observed ramps proportionally across observed windows, with at least one per window
    total_obs_len = sum(max(end - beg, 1.0) for beg, end in windows)
    obs_knots = max(n_knots, len(windows))

    ramp_beg = []
    ramp_len = []
    is_gap_ramp = []

    for beg, end in windows:

        if end <= beg:
            continue

        cnt = max(1, int(round(obs_knots*max(end - beg, 1.0)/total_obs_len)))
        rb = np.linspace(beg, end, cnt + 1)[:-1]
        rl = np.full(cnt, (end - beg)/cnt)

        ramp_beg.extend(rb.tolist())
        ramp_len.extend(rl.tolist())
        is_gap_ramp.extend([False]*cnt)

    # Add a single monotonic ramp across each unobserved gap
    for gap_beg, gap_end in gaps:
        ramp_beg.append(gap_beg)
        ramp_len.append(max(gap_end - gap_beg, 1.0))
        is_gap_ramp.append(True)

    # Sort all ramps by starting length along the trajectory
    ramp_beg = np.array(ramp_beg, dtype=np.float64)
    ramp_len = np.array(ramp_len, dtype=np.float64)
    is_gap_ramp = np.array(is_gap_ramp, dtype=bool)
    order = np.argsort(ramp_beg)

    return ramp_beg[order], ramp_len[order], is_gap_ramp[order]



class DragTimingFit(object):
    """ Fast joint fit of the physical drag propagation model and free station clock offsets.

    The model parameters are:
        [t_first, v_first, ln_K0, delta_1, ..., delta_M, dt_free_1, ..., dt_free_S]
    where delta_m >= 0 are the monotonic ramp increments of ln K(L) and dt_free_s are the timing offsets
    added to the free stations' times.
    """

    def __init__(self, station_times, station_lens, station_weights, free_mask, state_vect, radiant_eci, \
        jd, gravity_factor=1.0, max_toffset=5.0, n_knots=None, penalty=1.0, gap_penalty_factor=1.0, \
        drop_grid_func=None, air_rotation=True, params_init=None, res_scale_init=None, \
        max_k0=DRAG_TRAJ_MAX_K0, zero_drag_frac=0.0, knot_lens=None):
        """ Fit the drag model and free station time offsets to projected lengths and times.

        Arguments:
            station_times: [list] List of 1D ndarrays of used point times per station (s).
            station_lens: [list] List of 1D ndarrays of used point lengths along the line per station (m).
            station_weights: [list] Statistical weight for each station.
            free_mask: [list or ndarray] Boolean mask, True for stations whose clock offset is estimated.
            state_vect: [ndarray] ECI coordinates of the state vector on the trajectory line (m).
            radiant_eci: [ndarray] Unit radiant vector in ECI, opposite to the motion.
            jd: [float] Reference Julian date.

        Keyword arguments:
            gravity_factor: [float] Factor multiplying gravity. 1.0 by default.
            max_toffset: [float] Bound on the magnitude of estimated station time offsets (s). 5.0 by
                default.
            n_knots: [int] Target number of observed ln K segments. None by default (auto).
            penalty: [float] Regularization weight on the growth of ln K. 1.0 by default.
            gap_penalty_factor: [float] Relative penalty multiplier on gap ramps. 1.0 by default.
            drop_grid_func: [callable] Optional function taking len_grid (m) and returning ECI drop vectors
                of shape (N, 3) (m) for evaluating air density on the dropped path. None by default.
            air_rotation: [bool] Account for Earth's rotating atmosphere in the drag speed v_air = v - v_rot.
                True by default.
            params_init: [ndarray] Optional warm-start parameter vector. Skips the global scan when its
                length matches. None by default.
            res_scale_init: [float] Optional robust residual scale (m) to use with params_init. None by
                default.
            max_k0: [float] Upper bound on the initial ballistic coefficient K_0 (m^2/kg), or None to use
                DRAG_VEL_LOG_K_BOUNDS[1]. DRAG_TRAJ_MAX_K0 by default.
            zero_drag_frac: [float] Fraction of track length from the beginning over which atmospheric drag
                is set to zero (K = 0) to decouple initial velocity from high-altitude noise. 0.0 by default.
            knot_lens: [ndarray] Lengths along the line where ln K can jump, e.g. at the flares (m, as
                station_lens). Each one inside the descending part of the fit, past zero_drag_frac, gets a
                ramp of one grid step, with the penalty of the other ramps. None by default.
        """

        ### Configure geometry and parameter bounds ###

        self.n_stations = len(station_times)
        self.free_mask = np.asarray(free_mask, dtype=bool)
        self.free_indices = np.where(self.free_mask)[0]
        self.n_free = len(self.free_indices)

        self.state_vect = np.asarray(state_vect, dtype=np.float64)
        self.radiant_eci = vectNorm(np.asarray(radiant_eci, dtype=np.float64))
        self.jd = float(jd)
        self.max_toffset = float(max_toffset)
        self.gravity_factor = float(gravity_factor)
        self.penalty = float(penalty)

        # Compute the component of Earth's atmospheric rotation along the direction of motion
        self.air_rotation = bool(air_rotation)
        if self.air_rotation:
            self.v_rotation = float(np.dot(earthRotationVelocity(self.state_vect), -self.radiant_eci))
        else:
            self.v_rotation = 0.0

        # Cap the initial ballistic coefficient K_0 to avoid high-altitude noise overfitting
        self.max_k0 = float(max_k0) if max_k0 is not None else None
        if (self.max_k0 is not None) and (self.max_k0 > 0.0):
            self.max_log_k0 = min(float(np.log(self.max_k0)), DRAG_VEL_LOG_K_BOUNDS[1])
        else:
            self.max_log_k0 = DRAG_VEL_LOG_K_BOUNDS[1]


        ### Stack measurements across active stations ###

        t_all, l_all, w_all, s_all, used_lens = [], [], [], [], []
        for s_idx, (t_arr, l_arr, wt) in enumerate(zip(station_times, station_lens, station_weights)):

            if (len(t_arr) == 0) or (wt <= 0):
                continue

            t_arr = np.asarray(t_arr, dtype=np.float64)
            l_arr = np.asarray(l_arr, dtype=np.float64)
            t_all.append(t_arr)
            l_all.append(l_arr)
            w_all.append(np.full(len(t_arr), np.sqrt(wt), dtype=np.float64))
            s_all.append(np.full(len(t_arr), s_idx, dtype=np.int64))
            used_lens.append(l_arr)

        if not t_all:
            raise ValueError("DragTimingFit requires at least one station with used points")

        self.time_data = np.concatenate(t_all)
        self.len_data = np.concatenate(l_all)
        self.sqrt_w = np.concatenate(w_all)
        self.stat_idx = np.concatenate(s_all)
        self.n_data = len(self.len_data)

        # Map each point to its free timing offset slot (-1 if fixed)
        self.stat_to_free = np.full(self.n_stations, -1, dtype=np.int64)
        for slot, s_idx in enumerate(self.free_indices):
            self.stat_to_free[s_idx] = slot
        self.pt_free_slot = self.stat_to_free[self.stat_idx]


        ### Build length grid, atmosphere profile and gap-aware ramps ###

        self.len_first = float(np.min(self.len_data))
        self.len_last = float(np.max(self.len_data))
        span = max(self.len_last - self.len_first, 1.0)
        n_grid = int(np.clip(np.ceil(span/DRAG_TRAJ_GRID_STEP), DRAG_VEL_GRID_POINTS, \
            DRAG_TRAJ_MAX_GRID_POINTS))
        self.len_grid = np.linspace(self.len_first, self.len_last, n_grid)
        self.dlen = np.diff(self.len_grid)

        # Sample air density, heights and central gravity along the straight or dropped path
        drop_grid = drop_grid_func(self.len_grid) if drop_grid_func is not None else None
        self.rho, self.g_along, self.ht_grid = self._sampleAtmAndGravity(drop_grid=drop_grid)

        # Optionally zero atmospheric drag over the initial track prefix to stabilize faint-meteor v_init
        self.zero_drag_frac = float(np.clip(zero_drag_frac, 0.0, 0.8))
        if self.zero_drag_frac > 0.0:
            frac = (self.len_grid - self.len_first)/span
            mask = np.where(frac <= self.zero_drag_frac, 0.0, 1.0)
            if np.count_nonzero(mask > 0.0) < 3:
                mask[-3:] = 1.0
            self.rho_fit = self.rho*mask
        else:
            self.rho_fit = self.rho

        # Detect observed windows, station coverage and unobserved gaps
        self.windows, self.gaps = findObservedWindows(used_lens)
        self.n_stations_grid, self.overlap_spans, self.single_station_spans, _ = computeStationCoverage( \
            self.len_grid, used_lens)

        # Construct monotonic ln K ramps across observed windows and unobserved gaps
        self.ramp_beg, self.ramp_len, self.is_gap_ramp = buildRampsWithGaps(self.len_grid, self.windows, \
            self.gaps, self.n_data, n_knots=n_knots)

        # Add a ramp of one grid step at every knot inside the descending part, after the part of the track
        #   fitted without drag, where ln K can jump
        self.knot_lens = np.array([] if knot_lens is None else knot_lens, dtype=np.float64)
        len_low = self.len_grid[int(np.argmin(self.ht_grid))]
        len_drag = self.len_first + self.zero_drag_frac*span
        self.knot_lens = self.knot_lens[(self.knot_lens > len_drag) & (self.knot_lens < len_low)]
        self.is_knot_ramp = np.zeros(len(self.ramp_beg), dtype=bool)
        if len(self.knot_lens):

            self.ramp_beg = np.r_[self.ramp_beg, self.knot_lens]
            self.ramp_len = np.r_[self.ramp_len, np.full(len(self.knot_lens), self.dlen[0])]
            self.is_gap_ramp = np.r_[self.is_gap_ramp, np.zeros(len(self.knot_lens), dtype=bool)]
            self.is_knot_ramp = np.r_[self.is_knot_ramp, np.ones(len(self.knot_lens), dtype=bool)]

            # Keep the ramps sorted along the line
            order = np.argsort(self.ramp_beg, kind='stable')
            self.ramp_beg, self.ramp_len = self.ramp_beg[order], self.ramp_len[order]
            self.is_gap_ramp, self.is_knot_ramp = self.is_gap_ramp[order], self.is_knot_ramp[order]

        self.n_knots = len(self.ramp_beg)
        self.ramps = np.clip((self.len_grid[:, None] - self.ramp_beg[None, :])/self.ramp_len[None, :], \
            0.0, 1.0)
        self.pen_weights = np.where(self.is_gap_ramp, gap_penalty_factor, 1.0)

        # Limit the growth of ln K where the air thins along the path
        self.ramp_max = self._thinAirRampLimits()


        ### Fit the drag model and evaluate final diagnostics ###

        sol = self._fit(penalty, params_init=params_init, res_scale_init=res_scale_init)
        self.opt_result = sol
        self.params = sol.x
        self.drag_params = self.params[:3 + self.n_knots]

        # Extract fitted station timing offsets
        self.time_offsets = np.zeros(self.n_stations, dtype=np.float64)
        if self.n_free > 0:
            self.time_offsets[self.free_indices] = self.params[3 + self.n_knots:]

        # Evaluate final speed, time and ballistic coefficient profiles on the grid
        self.vel_grid, self.time_grid = self._solve(self.drag_params)[:2]
        self.log_k_grid = self.drag_params[2] + self.ramps.dot(self.drag_params[3:])

        # Compute along-track length residuals and their robust unweighted and weighted scales
        t_corr = self._correctedTimes(self.params)
        len_model = self._lenAtTime(t_corr, self.vel_grid, self.time_grid)
        self.residuals_m = len_model - self.len_data
        self.res_rms_m = float(np.sqrt(np.mean(self.residuals_m**2)))
        self.res_scale_m = float(max(1.4826*np.median(np.abs(self.residuals_m \
            - np.median(self.residuals_m))), 1.0))

        # Match the weighted Jacobian scale and account for temporal correlation of residuals
        res_w = self.sqrt_w*self.residuals_m
        scale_w_floor = float(np.sqrt(np.mean(self.sqrt_w**2)))
        self.res_scale_w = float(max(1.4826*np.median(np.abs(res_w - np.median(res_w))), scale_w_floor))
        self.res_tau_int = self._residualAutocorrTime()

        # Compute corresponding timing residuals
        t_model = np.interp(self.len_data, self.len_grid, self.time_grid)
        self.residuals_s = t_model - t_corr
        self.res_rms_s = float(np.sqrt(np.mean(self.residuals_s**2)))
        self.res_mean_abs_s = float(np.mean(np.abs(self.residuals_s)))

        # Estimate parameter covariance and 1-sigma uncertainties from the final Jacobian
        self.params_cov, self.params_null = self._estimateCovariance(sol)
        self.v_init_stddev = float(np.sqrt(max(self.params_cov[1, 1], 0.0))) \
            if self.params_cov is not None else 0.0
        self.log_k_std_grid = self._logKStdOnGrid()

        # Optional Monte Carlo ensemble uncertainty arrays populated after MC runs
        self.mc_vel_std = None
        self.mc_vel_lo = None
        self.mc_vel_hi = None
        self.mc_k_lo = None
        self.mc_k_hi = None
        self.mc_k_lo95 = None
        self.mc_k_hi95 = None
        self.mc_dlog_k_std = None

        # K of the nominal fit without noise on the length grid, set on the best Monte Carlo run
        self.nominal_k_grid = None
        self.mc_time_diffs_std = None

        # Compute systematic timing and velocity bounds across unobserved gaps
        self.gap_uncertainties = self.computeGapUncertainties()



    def _sampleAtmAndGravity(self, drop_grid=None):
        """ Sample atmospheric density, heights and along-track gravity along the trajectory grid,
            optionally offset by gravity drop vectors.

        Keyword arguments:
            drop_grid: [ndarray] ECI gravity drop vectors at each node of len_grid (m), shape (N, 3). None
                by default, in which case the straight line is used.

        Return:
            (rho, g_along, ht_grid):
                - rho: [ndarray] Air density on len_grid (kg/m^3).
                - g_along: [ndarray] Component of central gravity along the motion (m/s^2).
                - ht_grid: [ndarray] Heights above mean sea level on len_grid (m).
        """

        # Build ECI coordinates along the straight or gravity-dropped path
        eci_grid = self.state_vect[None, :] - self.len_grid[:, None]*self.radiant_eci[None, :]
        if drop_grid is not None:
            eci_grid = eci_grid + np.asarray(drop_grid, dtype=np.float64)

        # Save terminal ECI position and local radiant tangent for dark-flight initialization
        self.eci_end = eci_grid[-1].copy()
        if (len(eci_grid) >= 2) and (vectMag(eci_grid[-2] - eci_grid[-1]) > 0.0):
            self.radiant_eci_end = vectNorm(eci_grid[-2] - eci_grid[-1])
        else:
            self.radiant_eci_end = self.radiant_eci.copy()

        # Scale MSIS sample count with path length for long shallow trajectories
        span = float(self.len_grid[-1] - self.len_grid[0])
        n_atm = int(np.clip(np.ceil(span/10000.0) + 10, DRAG_VEL_ATM_POINTS, 60))

        # Convert sampled ECI positions to geodetic coordinates and evaluate NRLMSISE-00 density
        atm_ind = np.unique(np.round(np.linspace(0, len(self.len_grid) - 1, n_atm)).astype(int))
        lla = np.array([cartesian2Geo(self.jd, *eci_grid[i]) for i in atm_ind])
        len_atm = self.len_grid[atm_ind]

        rho_atm = getAtmDensity_vect(lla[:, 0], lla[:, 1], np.maximum(lla[:, 2], 0.0), self.jd)
        rho = np.exp(np.interp(self.len_grid, len_atm, np.log(rho_atm)))
        ht_grid = np.interp(self.len_grid, len_atm, lla[:, 2])

        # Project central gravitational acceleration onto the direction of motion
        g_along = self.gravity_factor*G*EARTH.MASS*eci_grid.dot(self.radiant_eci) \
            /np.linalg.norm(eci_grid, axis=1)**3

        return rho, g_along, ht_grid



    def _thinAirRampLimits(self):
        """ Compute the upper bounds of the ramps of ln K. Past the densest air on the path, as on the
            ascending part of an Earth-grazer, the air thins along the path. The drag deceleration K*rho*v^2
            of an ablating body does not grow there, as ablation grows ln K by only sigma*v*dv/3 and the
            falling dynamic pressure starts no new fragmentation. The growth of ln K across such a ramp is
            limited to the fall of ln rho across it, which keeps faint picks at the end from blowing K up.

        Return:
            [ndarray] Upper bound of the increment of ln K of each ramp.
        """

        ramp_max = np.full(self.n_knots, DRAG_VEL_RAMP_MAX)

        # Find the densest air on the path
        log_rho = np.log(np.maximum(self.rho, 1e-300))
        len_densest = float(self.len_grid[np.argmax(log_rho)])

        # Take the fall of ln rho across the ramps which begin after the densest air
        log_rho_beg = np.interp(self.ramp_beg, self.len_grid, log_rho)
        log_rho_end = np.interp(self.ramp_beg + self.ramp_len, self.len_grid, log_rho)
        thin_air = (self.ramp_beg >= len_densest) & (log_rho_end < log_rho_beg)

        ramp_max[thin_air] = np.maximum(log_rho_beg[thin_air] - log_rho_end[thin_air], \
            DRAG_TRAJ_THIN_AIR_RAMP_MIN)

        return ramp_max



    def thinAirLimitedRamps(self):
        """ Find the ramps of ln K whose growth is held at the limit of the thinning air, where the
            measurements ask for at least as strong a deceleration as the thinning air allows.

        Return:
            [ndarray] Boolean mask, True for the ramps at the limit.
        """

        # Fits pickled before the limit was added have no limits
        ramp_max = getattr(self, 'ramp_max', None)
        if ramp_max is None:
            return np.zeros(self.n_knots, dtype=bool)

        # Take the ramps within 1% of their limit, where the fit stops on the bound
        return (ramp_max < DRAG_VEL_RAMP_MAX) & (self.drag_params[3:] >= 0.99*ramp_max - 1e-4)



    def _airDragScale(self, vel):
        """ Compute the factor by which drag against the rotating air differs from inertial drag.

        Arguments:
            vel: [ndarray] Inertial speeds on the grid (m/s).

        Return:
            [ndarray] Dimensionless drag scaling factor.
        """

        vel_safe = np.maximum(vel, max(50.0, abs(self.v_rotation) + 1.0))
        ratio = 1.0 - self.v_rotation/vel_safe

        return ratio*np.abs(ratio)



    def _correctedTimes(self, params):
        """ Apply the free station timing offsets from params to the stacked point times.

        Arguments:
            params: [ndarray] Full parameter vector.

        Return:
            [ndarray] Time-shifted observation times (s).
        """

        if self.n_free == 0:
            return self.time_data

        dt_free = params[3 + self.n_knots:]
        t_corr = self.time_data.copy()
        free_pts = self.pt_free_slot >= 0
        t_corr[free_pts] += dt_free[self.pt_free_slot[free_pts]]

        return t_corr



    def _solve(self, drag_params, derivatives=False):
        """ Solve the linear energy equation along the length grid, with optional analytical derivatives.

        Arguments:
            drag_params: [ndarray] Drag parameters (t_first, v_first, ln K_0, ramp heights).

        Keyword arguments:
            derivatives: [bool] Compute derivatives of velocity and time with respect to drag_params.
                False by default.

        Return:
            (vel, time_arr, dvel, dtime):
                - vel: [ndarray] Speeds on len_grid (m/s).
                - time_arr: [ndarray] Times on len_grid (s).
                - dvel: [ndarray] Derivatives of vel w.r.t. (v_first, ln K_0, ramps), or None.
                - dtime: [ndarray] Derivatives of time_arr w.r.t. drag_params, or None.
        """

        # Compute base drag coefficient 2*K(L)*rho(L) on the grid
        rho_eff = getattr(self, 'rho_fit', self.rho)
        drag_base = 2.0*np.exp(drag_params[2] + self.ramps.dot(drag_params[3:]))*rho_eff
        drag_scale = np.ones_like(drag_base)
        vel_prev = None

        # Iterate the linear energy ODE until the rotating-air drag scaling converges
        n_iter = DRAG_TRAJ_AIR_MAX_ITER if self.v_rotation != 0.0 else 1
        for i in range(n_iter):

            # Integrate drag exponent phi and gravitational work along the grid
            drag = drag_base*drag_scale
            phi = cumulativeTrapz(drag, self.dlen)
            exp_phi = np.exp(np.clip(phi, -DRAG_VEL_PHI_MAX, DRAG_VEL_PHI_MAX))

            grav = cumulativeTrapz(self.g_along*exp_phi, self.dlen)
            energy = (0.5*drag_params[1]**2 + grav)/exp_phi
            vel = np.sqrt(np.maximum(2.0*energy, 1.0))

            # Stop once the speeds have converged
            if (vel_prev is not None) and (np.max(np.abs(vel - vel_prev)) < DRAG_TRAJ_AIR_TOL):
                break

            vel_prev = vel

            # Update rotating-air drag scaling with damping on later iterations
            if n_iter > 1:
                new_scale = self._airDragScale(vel)
                drag_scale = new_scale if i < 2 else 0.5*(drag_scale + new_scale)

        # Integrate time along the trajectory from the solved speeds
        time_arr = drag_params[0] + cumulativeTrapz(1.0/vel, self.dlen)

        if not derivatives:
            return vel, time_arr, None, None

        # Differentiate the converged energy ODE with respect to v_first, ln K_0 and ramp heights
        dlog_k = np.c_[np.ones(len(drag)), self.ramps]
        if self.v_rotation == 0.0:

            dphi = cumulativeTrapz(drag[:, None]*dlog_k, self.dlen)
            dgrav = cumulativeTrapz((self.g_along*exp_phi)[:, None]*dphi, self.dlen)
            denergy = dgrav/exp_phi[:, None] - energy[:, None]*dphi
            dvel = np.c_[drag_params[1]/exp_phi, denergy]/vel[:, None]

        else:

            # Linearize dE/dL = -2*K*rho*s(v)*E + g_along with d(s(v)*E)/dE = 1 - v_rot/v above the floor
            vel_floor = max(50.0, abs(self.v_rotation) + 1.0)
            vel_safe = np.maximum(vel, vel_floor)
            ratio = 1.0 - self.v_rotation/vel_safe
            d_scale_energy = np.where((vel > vel_floor) & (2.0*energy > 1.0), ratio, drag_scale)

            psi = cumulativeTrapz(drag_base*d_scale_energy, self.dlen)
            exp_psi = np.exp(np.clip(psi, -250.0, 250.0))
            q_rhs = -(drag*energy)[:, None]*dlog_k

            denergy_v = drag_params[1]/exp_psi
            denergy_k = cumulativeTrapz(exp_psi[:, None]*q_rhs, self.dlen)/exp_psi[:, None]
            dvel = np.c_[denergy_v, denergy_k]/vel[:, None]
            dvel = np.where((2.0*energy > 1.0)[:, None], dvel, 0.0)

        # Propagate velocity derivatives into grid times
        dtime = np.c_[np.ones(len(vel)), cumulativeTrapz(-dvel/vel[:, None]**2, self.dlen)]

        return vel, time_arr, dvel, dtime



    def _lenAtTime(self, t_corr, vel, time_grid):
        """ Interpolate model lengths at the given times, continuing linearly outside the grid.

        Arguments:
            t_corr: [ndarray] Times (s).
            vel: [ndarray] Model speeds on len_grid (m/s).
            time_grid: [ndarray] Model times on len_grid (s).

        Return:
            [ndarray] Model lengths along the trajectory (m).
        """

        len_model = np.interp(t_corr, time_grid, self.len_grid)
        len_model = np.where(t_corr < time_grid[0], self.len_grid[0] + vel[0]*(t_corr - time_grid[0]), \
            len_model)
        len_model = np.where(t_corr > time_grid[-1], self.len_grid[-1] + vel[-1]*(t_corr - time_grid[-1]), \
            len_model)

        return len_model



    def _residuals(self, params, w_pen):
        """ Compute weighted along-track residuals (m) and ramp growth penalties.

        Arguments:
            params: [ndarray] Full parameter vector.
            w_pen: [float] Penalty weight (m).

        Return:
            [ndarray] Residual vector.
        """

        # Solve forward drag trajectory and evaluate predicted lengths at time-corrected points
        drag_params = params[:3 + self.n_knots]
        vel, time_grid, _, _ = self._solve(drag_params)
        t_corr = self._correctedTimes(params)
        len_model = self._lenAtTime(t_corr, vel, time_grid)

        # Combine weighted data residuals with L2 penalties on ln K ramp increments
        data_res = self.sqrt_w*(len_model - self.len_data)
        pen_res = w_pen*self.pen_weights*drag_params[3:]

        return np.concatenate([data_res, pen_res])



    def _jacobian(self, params, w_pen):
        """ Compute the analytical Jacobian of the residuals with respect to all parameters.

        Arguments:
            params: [ndarray] Full parameter vector.
            w_pen: [float] Penalty weight (m).

        Return:
            [ndarray] Jacobian matrix, one row per residual.
        """

        n_drag = 3 + self.n_knots
        drag_params = params[:n_drag]
        vel, time_grid, dvel, dtime = self._solve(drag_params, derivatives=True)
        t_corr = self._correctedTimes(params)

        # Locate the grid segment containing each observation time
        ind = np.clip(np.searchsorted(time_grid, t_corr) - 1, 0, len(self.dlen) - 1)
        dtime_seg = time_grid[ind + 1] - time_grid[ind]
        frac = np.clip((t_corr - time_grid[ind])/dtime_seg, 0.0, 1.0)

        # Interpolate length derivatives inside the grid using dL/dp = -(dt/dp)/(dt/dL)
        slope_at = self.dlen[ind]/dtime_seg
        dtime_at = dtime[ind]*(1.0 - frac)[:, None] + dtime[ind + 1]*frac[:, None]
        jac_drag = -dtime_at*slope_at[:, None]
        dlen_dt = slope_at.copy()

        # Differentiate linear continuation before the first grid time
        before = t_corr < time_grid[0]
        if np.any(before):
            jac_drag[before] = -vel[0]*dtime[0] \
                + (t_corr[before] - time_grid[0])[:, None]*np.r_[0.0, dvel[0]]
            dlen_dt[before] = vel[0]

        # Differentiate linear continuation after the last grid time
        after = t_corr > time_grid[-1]
        if np.any(after):
            jac_drag[after] = -vel[-1]*dtime[-1] \
                + (t_corr[after] - time_grid[-1])[:, None]*np.r_[0.0, dvel[-1]]
            dlen_dt[after] = vel[-1]

        jac_drag *= self.sqrt_w[:, None]

        # Populate derivatives with respect to free station timing offsets
        jac_dt = np.zeros((self.n_data, self.n_free), dtype=np.float64)
        if self.n_free > 0:
            free_pts = self.pt_free_slot >= 0
            jac_dt[free_pts, self.pt_free_slot[free_pts]] = self.sqrt_w[free_pts]*dlen_dt[free_pts]

        # Append diagonal penalty rows for the ramp parameters
        jac_data = np.hstack([jac_drag, jac_dt])
        jac_pen = np.zeros((self.n_knots, n_drag + self.n_free), dtype=np.float64)
        jac_pen[:, 3:n_drag] = np.diag(w_pen*self.pen_weights)

        return np.vstack([jac_data, jac_pen])



    def _scanConstant(self, limit_offsets=True):
        """ Global vectorized scan over constant K using Schur-complement elimination of free station time
            offsets. For fixed K (without gravity), t_model(L) = t_first + F(L)/v_first, so every free
            station's optimal offset is closed-form given (t_first, 1/v_first).

        Keyword arguments:
            limit_offsets: [bool] Keep the offsets within max_toffset. True by default.

        Return:
            (t_first, v_first, log_k, dt_free, res):
                - t_first: [float] Initial time at len_first (s).
                - v_first: [float] Initial velocity at len_first (m/s).
                - log_k: [float] Logarithm of best constant ballistic coefficient.
                - dt_free: [ndarray] Initial timing offsets of free stations (s).
                - res: [ndarray] Weighted length residuals of the best constant-K fit (m).
        """

        ### Precompute drag time-shape curves F(L) across trial K values ###

        log_k_scan = DRAG_VEL_LOG_K_SCAN[DRAG_VEL_LOG_K_SCAN <= self.max_log_k0 + 1e-9]
        if (len(log_k_scan) == 0) or (log_k_scan[-1] < self.max_log_k0 - 1e-6):
            log_k_scan = np.append(log_k_scan, self.max_log_k0)

        rho_eff = getattr(self, 'rho_fit', self.rho)
        drag = 2.0*np.exp(log_k_scan)[None, :]*rho_eff[:, None]
        phi = cumulativeTrapz(drag, self.dlen)
        f_grid = cumulativeTrapz(np.exp(np.clip(0.5*phi, None, DRAG_VEL_PHI_MAX)), self.dlen)

        # Estimate a rough mean speed from internal station slopes (independent of clock offsets)
        v_est_list = []
        for s_idx in range(self.n_stations):
            mask_s = self.stat_idx == s_idx
            if np.count_nonzero(mask_s) >= 2:
                dt_s = float(np.max(self.time_data[mask_s]) - np.min(self.time_data[mask_s]))
                dl_s = float(np.max(self.len_data[mask_s]) - np.min(self.len_data[mask_s]))
                if (dt_s > 1e-4) and (dl_s > 0.0):
                    v_est_list.append(dl_s/dt_s)
        vel_mean = float(np.median(v_est_list)) if v_est_list else 20000.0


        ### Precompute station weights, centered times and grid interpolation weights ###

        w2 = self.sqrt_w**2
        fixed_mask = self.pt_free_slot < 0
        w_fixed = np.sum(w2[fixed_mask])
        t_fixed_mean = np.sum(w2[fixed_mask]*self.time_data[fixed_mask])/w_fixed if w_fixed > 0 else 0.0

        free_masks = [self.pt_free_slot == slot for slot in range(self.n_free)]
        free_w_sums = [np.sum(w2[m]) for m in free_masks]
        free_t_means = [np.sum(w2[m]*self.time_data[m])/ws if ws > 0 else 0.0 \
            for m, ws in zip(free_masks, free_w_sums)]

        # Center observation times per station for closed-form Schur elimination
        t_centered = self.time_data.copy()
        if w_fixed > 0:
            t_centered[fixed_mask] -= t_fixed_mean
        for m, tm in zip(free_masks, free_t_means):
            t_centered[m] -= tm

        # Compute linear interpolation indices on len_grid once for all trial K values
        grid_ind = np.clip(np.searchsorted(self.len_grid, self.len_data) - 1, 0, len(self.dlen) - 1)
        grid_frac = np.clip((self.len_data - self.len_grid[grid_ind])/self.dlen[grid_ind], 0.0, 1.0)


        ### Evaluate every trial K and keep the minimum-cost seed ###

        best = None
        for i, log_k in enumerate(log_k_scan):

            f_col = f_grid[:, i]
            f_data = f_col[grid_ind]*(1.0 - grid_frac) + f_col[grid_ind + 1]*grid_frac

            # Center F(L) per station to eliminate t_first and all free station offsets
            f_centered = f_data.copy()
            f_fixed_mean = np.sum(w2[fixed_mask]*f_data[fixed_mask])/w_fixed if w_fixed > 0 else 0.0
            if w_fixed > 0:
                f_centered[fixed_mask] -= f_fixed_mean

            free_f_means = []
            for m, ws in zip(free_masks, free_w_sums):
                fm = np.sum(w2[m]*f_data[m])/ws if ws > 0 else 0.0
                free_f_means.append(fm)
                f_centered[m] -= fm

            # Solve for slowness 1/v_first in closed form and validate physical speed bounds
            denom = float(np.sum(w2*f_centered**2))
            if denom <= 0.0:
                continue

            slowness = float(np.sum(w2*f_centered*t_centered))/denom
            if slowness <= 0.0:
                continue

            v_first = 1.0/slowness
            if (v_first < DRAG_VEL_V_BOUNDS[0]) or (v_first > DRAG_VEL_V_BOUNDS[1]):
                continue

            # Back-substitute t_first and each free station's timing offset
            t_first = t_fixed_mean - slowness*f_fixed_mean
            dt_free = np.array([t_first + slowness*fm - tm for fm, tm in zip(free_f_means, free_t_means)], \
                dtype=np.float64)

            # Clip free offsets to max_toffset while preserving Schur-eliminated (v_first, t_first)
            if limit_offsets and (self.n_free > 0) and np.any(np.abs(dt_free) > self.max_toffset):
                dt_free = np.clip(dt_free, -self.max_toffset, self.max_toffset)

            # Score the candidate seed by weighted length-equivalent residuals
            t_pred = t_first + slowness*f_data
            t_corr = self.time_data.copy()
            if self.n_free > 0:
                free_pts = self.pt_free_slot >= 0
                t_corr[free_pts] += dt_free[self.pt_free_slot[free_pts]]

            res = self.sqrt_w*(t_pred - t_corr)*vel_mean
            cost = float(np.sum(res**2))

            if (best is None) or (cost < best[0]):
                best = (cost, t_first, v_first, float(log_k), dt_free, res)

        if best is None:
            raise ValueError("The drag-timing model could not be fitted, lengths do not grow with time")

        return best[1:]



    def largestOffsetWithoutLimit(self):
        """ Compute the largest time offset which the free stations need if max_toffset is not applied. It is
            closed-form, so unlike the offsets of the fit it cannot get stuck on the way to the limit.

        Return:
            [float] Absolute value of the largest time offset (s), 0 if no station is free or if the lengths
                do not grow with time.
        """

        if self.n_free == 0:
            return 0.0

        try:
            dt_free = self._scanConstant(limit_offsets=False)[3]

        except ValueError:
            return 0.0

        return float(np.max(np.abs(dt_free)))



    def _fit(self, penalty, params_init=None, res_scale_init=None):
        """ Fit all drag and timing parameters, warm-starting when params_init matches the parameter size.

        Arguments:
            penalty: [float] Weight of the penalty on the growth of ln K.

        Keyword arguments:
            params_init: [ndarray] Optional warm-start parameter vector. None by default.
            res_scale_init: [float] Optional residual scale (m) used when warm-starting. None by default.

        Return:
            [OptimizeResult] Final solution from scipy.optimize.least_squares.
        """

        # Build lower and upper bounds for [t_first, v_first, ln_K0, ramps, dt_free]
        n_knots = self.n_knots
        n_total = 3 + n_knots + self.n_free
        lower = np.r_[-np.inf, DRAG_VEL_V_BOUNDS[0], DRAG_VEL_LOG_K_BOUNDS[0], np.zeros(n_knots), \
            np.full(self.n_free, -self.max_toffset)]
        upper = np.r_[np.inf, DRAG_VEL_V_BOUNDS[1], self.max_log_k0, self.ramp_max, \
            np.full(self.n_free, self.max_toffset)]

        # Use the fast warm-start path on Pass 2+ and Monte Carlo runs
        if (params_init is not None) and (len(params_init) == n_total):
            p0 = np.clip(np.asarray(params_init, dtype=np.float64), lower + 1e-9, upper - 1e-9)
            if res_scale_init is not None:
                return self._leastSquares(p0, None, penalty, lower, upper, max_nfev=DRAG_TRAJ_WARM_MAX_NFEV, \
                    res_scale=res_scale_init)

            res0 = self._residuals(p0, 0.0)[:self.n_data]

            return self._leastSquares(p0, res0, penalty, lower, upper, max_nfev=DRAG_TRAJ_WARM_MAX_NFEV)

        # Find the global constant-K seed via Schur-complement scan
        t_first, v_first, log_k, dt_free, res = self._scanConstant()

        # Explore both a nearly constant K basin and a 10x growing K basin
        best = None
        for d_init in (1e-3, np.log(10.0)/max(n_knots, 1)):

            p0 = np.r_[t_first, v_first, log_k - n_knots*d_init/2.0, np.full(n_knots, d_init), dt_free]
            p0 = np.clip(p0, lower + 1e-9, upper - 1e-9)

            sol = self._leastSquares(p0, res, penalty, lower, upper, max_nfev=DRAG_TRAJ_EXPLORE_MAX_NFEV)
            if (best is None) or (sol.cost < best.cost):
                best = sol

        # Re-estimate the robust residual scale and refine the winning basin
        res_final = self._residuals(best.x, 0.0)[:self.n_data]

        return self._leastSquares(best.x, res_final, penalty, lower, upper, \
            max_nfev=DRAG_TRAJ_REFINE_MAX_NFEV)



    def _leastSquares(self, params_init, res, penalty, lower, upper, max_nfev=DRAG_TRAJ_REFINE_MAX_NFEV, \
        res_scale=None):
        """ Solve the bounded robust nonlinear least-squares problem with the analytical Jacobian.

        Arguments:
            params_init: [ndarray] Initial parameter vector.
            res: [ndarray] Residuals used to set the robust loss scale (m), ignored if res_scale is given.
            penalty: [float] Weight of the penalty on the growth of ln K.
            lower: [ndarray] Lower parameter bounds.
            upper: [ndarray] Upper parameter bounds.

        Keyword arguments:
            max_nfev: [int] Maximum number of function evaluations. DRAG_TRAJ_REFINE_MAX_NFEV by default.
            res_scale: [float] Explicit residual scale (m). None by default (estimated from res).

        Return:
            [OptimizeResult] Solution from scipy.optimize.least_squares.
        """

        # Compute robust MAD residual scale for the soft-L1 loss and ramp penalty
        if res_scale is None:
            res_scale = max(1.4826*np.median(np.abs(res - np.median(res))), 1.0)
        else:
            res_scale = max(float(res_scale), 1.0)

        f_scale = 2.0*res_scale
        w_pen = np.sqrt(penalty)*f_scale

        # Keep the scales of the loss, for cost()
        self.loss_scales = (f_scale, w_pen)

        # Run bounded trust-region least squares using the analytical Jacobian
        return scipy.optimize.least_squares(self._residuals, params_init, jac=self._jacobian, \
            args=(w_pen,), bounds=(lower, upper), loss='soft_l1', f_scale=f_scale, x_scale='jac', \
            ftol=1e-6, xtol=1e-9, max_nfev=max_nfev)



    def cost(self, params):
        """ Compute the cost the fit minimizes for the given parameters, with the scales of the loss of its
            last refinement (see _leastSquares()).

        Arguments:
            params: [ndarray] Full parameter vector.

        Return:
            [float] Cost, as scipy.optimize.least_squares gives it for the soft-L1 loss.
        """

        f_scale, w_pen = self.loss_scales
        z = (self._residuals(params, w_pen)/f_scale)**2

        return float(0.5*f_scale**2*np.sum(2.0*(np.sqrt(1.0 + z) - 1.0)))



    def _residualAutocorrTime(self, min_points=6):
        """ Compute the weight-averaged integrated autocorrelation time of the along-track residuals across
            stations so the parameter covariance reflects the effective number of independent points.

        Keyword arguments:
            min_points: [int] Minimum number of points required for a station to contribute. 6 by default.

        Return:
            [float] Integrated autocorrelation time (>= 1.0).
        """

        tau_sum = 0.0
        w_sum = 0.0

        # Accumulate the per-station autocorrelation time weighted by each station's total weight
        for s_idx in np.unique(self.stat_idx):

            mask = self.stat_idx == s_idx
            if np.count_nonzero(mask) < min_points:
                continue

            # Evaluate the integrated autocorrelation time of this station's residuals in time order
            order = np.argsort(self.time_data[mask])
            tau = integratedAutocorrTime(self.residuals_m[mask][order])
            if not np.isfinite(tau):
                continue

            w_stat = float(np.sum(self.sqrt_w[mask]**2))
            tau_sum += w_stat*tau
            w_sum += w_stat

        if w_sum <= 0.0:
            return 1.0

        return float(max(tau_sum/w_sum, 1.0))



    def _estimateCovariance(self, sol):
        """ Estimate the parameter covariance matrix and null-space directions from the final Jacobian,
            scaled by the weighted residual variance and the integrated autocorrelation time.

        Arguments:
            sol: [OptimizeResult] Solution from scipy.optimize.least_squares.

        Return:
            (cov, params_null):
                - cov: [ndarray] Parameter covariance matrix, or None if SVD fails.
                - params_null: [ndarray] Null-space basis vectors (unconstrained directions).
        """

        # Normalize Jacobian columns before SVD to improve conditioning
        jac = sol.jac
        col_norm = np.linalg.norm(jac, axis=0)
        col_norm[col_norm == 0.0] = 1.0

        try:
            _, sing, vt = np.linalg.svd(jac/col_norm, full_matrices=False)
        except np.linalg.LinAlgError:
            return None, np.zeros((jac.shape[1], 0))

        # Invert well-conditioned singular values and scale by weighted residual variance and tau_int
        null = sing <= 1e-8*sing[0]
        vt_good = vt[~null]/col_norm
        cov = self.res_tau_int*(self.res_scale_w**2)*(vt_good.T/sing[~null]**2).dot(vt_good)

        params_null = (vt[null]/col_norm).T
        if params_null.size:
            params_null /= np.linalg.norm(params_null, axis=0)

        return cov, params_null



    def _logKStdOnGrid(self):
        """ Propagate parameter covariance to the 1-sigma uncertainty of ln K along len_grid.

        Return:
            [ndarray] 1-sigma uncertainty of ln K on len_grid (np.inf where unconstrained).
        """

        if self.params_cov is None:
            return np.full(len(self.len_grid), np.nan)

        # Form gradient of ln K(L) with respect to all model parameters
        n_drag = 3 + self.n_knots
        grad = np.zeros((len(self.len_grid), n_drag + self.n_free), dtype=np.float64)
        grad[:, 2] = 1.0
        grad[:, 3:n_drag] = self.ramps

        std = np.sqrt(np.maximum(np.sum(grad.dot(self.params_cov)*grad, axis=1), 0.0))

        # Mark grid nodes with non-zero projection onto the null space as unconstrained
        if self.params_null.size:
            grad_norm = np.linalg.norm(grad, axis=1)[:, None]
            unconstrained = np.any(np.abs(grad.dot(self.params_null)) > 1e-6*grad_norm, axis=1)
            std[unconstrained] = np.inf

        return std



    def computeGapUncertainties(self):
        """ Compute physical bounds on transit time and velocity across every unobserved gap by bracketing
            the unknown location of any K growth inside the gap between an early jump (at gap_beg, maximum
            deceleration and longest transit time) and a late jump (at gap_end, minimum deceleration and
            shortest transit time).

        Return:
            [list] List of dictionaries, one per unobserved gap, containing its length, height and time
                bounds, fitted growth of ln K across the gap, early/late transit time offsets relative to the
                nominal model (s), total timing uncertainty span (s), and gap velocity envelopes (m/s).
        """

        gap_info_list = []
        if not self.gaps:
            return gap_info_list

        gap_ramp_indices = np.where(self.is_gap_ramp)[0]

        for gap_idx, (gap_beg, gap_end) in enumerate(self.gaps):

            r_idx = gap_ramp_indices[gap_idx] if gap_idx < len(gap_ramp_indices) else None
            dlog_k = float(self.drag_params[3 + r_idx]) if r_idx is not None else 0.0

            # Evaluate nominal transit time and heights at the gap boundaries
            t_beg_nom = float(self.timeAtLength(gap_beg)[0])
            t_end_nom = float(self.timeAtLength(gap_end)[0])
            dt_nom = t_end_nom - t_beg_nom
            ht_beg = float(self.heightAtLength(gap_beg)[0])
            ht_end = float(self.heightAtLength(gap_end)[0])

            # Bracket the unknown location of K growth inside the gap using early and late step profiles
            sel_gap = (self.len_grid >= gap_beg) & (self.len_grid <= gap_end)
            if (dlog_k > 1e-6) and (r_idx is not None):

                ramps_orig = self.ramps.copy()

                # Early jump places all gap growth at gap_beg (maximum deceleration)
                self.ramps[:, r_idx] = np.where(self.len_grid >= gap_beg, 1.0, 0.0)
                vel_early, time_early, _, _ = self._solve(self.drag_params)
                dt_early = float(np.interp(gap_end, self.len_grid, time_early) \
                    - np.interp(gap_beg, self.len_grid, time_early))

                # Late jump places all gap growth at gap_end (minimum deceleration)
                self.ramps[:, r_idx] = np.where(self.len_grid >= gap_end, 1.0, 0.0)
                vel_late, time_late, _, _ = self._solve(self.drag_params)
                dt_late = float(np.interp(gap_end, self.len_grid, time_late) \
                    - np.interp(gap_beg, self.len_grid, time_late))

                self.ramps = ramps_orig

                vel_lo = np.minimum(vel_early[sel_gap], vel_late[sel_gap])
                vel_hi = np.maximum(vel_early[sel_gap], vel_late[sel_gap])

            else:
                dt_early = dt_nom
                dt_late = dt_nom
                vel_lo = self.vel_grid[sel_gap].copy()
                vel_hi = self.vel_grid[sel_gap].copy()

            gap_info_list.append({
                'len_beg': float(gap_beg),
                'len_end': float(gap_end),
                'ht_beg': ht_beg,
                'ht_end': ht_end,
                'time_beg': t_beg_nom,
                'time_end': t_end_nom,
                'dt_nom': dt_nom,
                'dt_early': dt_early,
                'dt_late': dt_late,
                'dt_span': abs(dt_early - dt_late),
                'log_k_growth': dlog_k,
                'len_gap_grid': self.len_grid[sel_gap].copy(),
                'ht_gap_grid': self.ht_grid[sel_gap].copy(),
                'vel_lo': vel_lo,
                'vel_hi': vel_hi,
            })

        return gap_info_list



    def lengthAtTime(self, time_arr):
        """ Compute model lengths along the trajectory at the given times.

        Arguments:
            time_arr: [float or ndarray] Times (s).

        Return:
            [ndarray] Lengths along the trajectory (m).
        """

        return self._lenAtTime(np.atleast_1d(np.asarray(time_arr, dtype=np.float64)), self.vel_grid, \
            self.time_grid)



    def timeAtLength(self, len_arr):
        """ Compute model times at the given lengths along the trajectory.

        Arguments:
            len_arr: [float or ndarray] Lengths along the trajectory (m).

        Return:
            [ndarray] Model times (s).
        """

        return np.interp(np.atleast_1d(np.asarray(len_arr, dtype=np.float64)), self.len_grid, \
            self.time_grid)



    def velocityAtLength(self, len_arr):
        """ Compute model speeds at the given lengths along the trajectory.

        Arguments:
            len_arr: [float or ndarray] Lengths along the trajectory (m).

        Return:
            [ndarray] Speeds (m/s).
        """

        return np.interp(np.atleast_1d(np.asarray(len_arr, dtype=np.float64)), self.len_grid, self.vel_grid)



    def velocityAtTime(self, time_arr):
        """ Compute model speeds at the given times.

        Arguments:
            time_arr: [float or ndarray] Times (s).

        Return:
            [ndarray] Speeds (m/s).
        """

        return np.interp(np.atleast_1d(np.asarray(time_arr, dtype=np.float64)), self.time_grid, \
            self.vel_grid)



    def ballisticCoeffAtLength(self, len_arr):
        """ Compute fitted ballistic coefficients K at the given lengths.

        Arguments:
            len_arr: [float or ndarray] Lengths along the trajectory (m).

        Return:
            [ndarray] Ballistic coefficients K (m^2/kg).
        """

        return np.exp(np.interp(np.atleast_1d(np.asarray(len_arr, dtype=np.float64)), self.len_grid, \
            self.log_k_grid))



    def heightAtLength(self, len_arr):
        """ Compute heights above mean sea level at the given lengths.

        Arguments:
            len_arr: [float or ndarray] Lengths along the trajectory (m).

        Return:
            [ndarray] Heights above mean sea level (m).
        """

        return np.interp(np.atleast_1d(np.asarray(len_arr, dtype=np.float64)), self.len_grid, self.ht_grid)



    def _endpointLogKStd(self, index):
        """ Return the combined 1-sigma uncertainty of ln K at a grid endpoint (0 or -1), combining the
            Jacobian fit covariance and Monte Carlo ensemble spread in quadrature.

        Arguments:
            index: [int] Grid endpoint index (0 for beginning, -1 for end).

        Return:
            [float] Combined 1-sigma uncertainty of ln K (np.inf when unconstrained or invalid).
        """

        # Start from the analytical Jacobian fit uncertainty
        if (self.log_k_std_grid is not None) and (len(self.log_k_std_grid) > 0):
            log_k_std_fit = float(self.log_k_std_grid[index])
        else:
            log_k_std_fit = np.inf

        log_k_std_tot = log_k_std_fit

        # Combine with the Monte Carlo 1-sigma ensemble half-width in quadrature when available
        if (self.mc_k_lo is not None) and (self.mc_k_hi is not None):

            k_lo = float(self.mc_k_lo[index])
            k_hi = float(self.mc_k_hi[index])
            if (not np.isfinite(k_lo)) or (not np.isfinite(k_hi)) or (k_lo <= 0.0) or (k_hi < k_lo):
                return np.inf

            log_k_std_mc = 0.5*float(np.log(k_hi/k_lo))
            log_k_std_tot = float(np.hypot(log_k_std_fit, log_k_std_mc))

        return log_k_std_tot



    def _checkDragConstrained(self, index, min_dv, min_dv_frac, max_log_k_std, check_flat_cap=False):
        """ Check common physical constraints (measurable deceleration, K away from parameter bounds and
            well-constrained uncertainty) before reporting derived physical quantities.

        Arguments:
            index: [int] Grid endpoint index (0 for beginning K_0, -1 for terminal K_end).
            min_dv: [float] Minimum required velocity drop over the observed track (m/s).
            min_dv_frac: [float] Minimum required fractional velocity drop.
            max_log_k_std: [float] Maximum allowed combined 1-sigma uncertainty in ln K.

        Keyword arguments:
            check_flat_cap: [bool] Require zero ramp growth to trigger the max_k0 cap rejection. False by
                default.

        Return:
            (ok, reason, log_k_std):
                - ok: [bool] True if all constraints pass.
                - reason: [str or None] Human-readable explanation when ok is False.
                - log_k_std: [float] Combined 1-sigma uncertainty of ln K at index.
        """

        label = "K_0" if index == 0 else "end K"
        vel_beg = float(self.vel_grid[0])
        vel_end = float(self.vel_grid[-1])
        dv = vel_beg - vel_end
        dv_frac = dv/max(vel_beg, 1.0)
        log_k = float(self.log_k_grid[index])
        k_val = float(np.exp(log_k))
        log_k_std = self._endpointLogKStd(index)

        # Require measurable deceleration across the observed track
        if (dv < min_dv) or (dv_frac < min_dv_frac):
            reason = "insufficient deceleration (dv = {:.2f} km/s, {:.1f}%)".format(dv/1000.0, \
                100.0*dv_frac)
            return False, reason, log_k_std

        # Reject K pinned at the lower bound
        if (k_val <= 1e-6) or (log_k <= DRAG_VEL_LOG_K_BOUNDS[0] + 1.0):
            return False, "{:s} at lower bound".format(label), log_k_std

        # Reject K pinned at the upper max_k0 cap
        max_k0 = getattr(self, 'max_k0', None)
        max_log_k0 = getattr(self, 'max_log_k0', DRAG_VEL_LOG_K_BOUNDS[1])
        is_pinned = (max_k0 is not None) and (log_k >= max_log_k0 - 1e-3)
        if check_flat_cap:
            is_pinned = is_pinned and (float(np.sum(self.drag_params[3:])) < 1e-3)
        if is_pinned:
            return False, "{:s} pinned at max_k0 = {:.1f} m^2/kg".format(label, max_k0), log_k_std

        # Reject poorly constrained K when combined fit and MC uncertainty exceeds threshold
        if (not np.isfinite(log_k_std)) or (log_k_std > max_log_k_std):
            reason = "{:s} poorly constrained (sigma ln K = {:.2f})".format(label, log_k_std)
            return False, reason, log_k_std

        return True, None, log_k_std



    def preAtmosphericVelocity(self, h_top=DRAG_TRAJ_PRE_ATM_TOP_HT, n_steps=400):
        """ Estimate the pre-atmospheric velocity correction from drag above the first observed point using
            the integrated NRLMSISE-00 air mass column along the 3D incoming line and the initial ballistic
            coefficient K_0.

        Because K_0*Sigma_air is dimensionless (m^2/kg * kg/m^2), no meteoroid size, shape or bulk density
        assumption is needed. Only atmospheric drag is integrated backward (gravity is omitted because
        calcOrbit removes Earth's gravitational acceleration via 2*G*M/r_beg). Physical gating sets
        applied=True only for constrained solid-body or fireball trajectories where K_0 is well-determined
        and the extrapolated correction does not exceed DRAG_TRAJ_PRE_ATM_MAX_DV_FRAC.

        Keyword arguments:
            h_top: [float] Upper integration altitude (m). DRAG_TRAJ_PRE_ATM_TOP_HT by default.
            n_steps: [int] Number of integration steps along the pre-entry line. 400 by default.

        Return:
            [dict] Dictionary with keys 'v_beg', 'v_inf', 'dv', 'dv_frac', 'air_col' (kg/m^2), 'k0' (m^2/kg),
                'k0_col', 'log_k0_std', 'applied' (bool) and 'reason' (str or None).
        """

        len_beg = float(self.len_grid[0])
        ht_beg = float(self.ht_grid[0])
        ht_end = float(self.ht_grid[-1])
        v_beg = float(self.vel_grid[0])
        k0 = float(np.exp(self.log_k_grid[0]))
        log_k0_std = self._endpointLogKStd(0)
        v_rot = float(getattr(self, 'v_rotation', 0.0))

        result = {
            'v_beg': v_beg,
            'v_inf': v_beg,
            'dv': 0.0,
            'dv_frac': 0.0,
            'air_col': 0.0,
            'k0': k0,
            'k0_col': 0.0,
            'log_k0_std': log_k0_std,
            'applied': False,
            'reason': None,
        }

        if getattr(self, 'zero_drag_frac', 0.0) > 0.0:
            result['reason'] = "zero-early-drag prefix enabled"
            return result

        # Verify trajectory geometry is available and below the upper atmosphere boundary
        state_vect = getattr(self, 'state_vect', None)
        radiant_eci = getattr(self, 'radiant_eci', None)
        jd = getattr(self, 'jd', None)
        if (state_vect is None) or (radiant_eci is None) or (jd is None):
            result['reason'] = "missing trajectory geometry"
            return result

        if ht_beg >= h_top:
            result['reason'] = "beginning height above {:.0f} km".format(h_top/1000.0)
            return result


        ### Locate upper integration boundary and integrate air column ###

        # Scan backward along the straight entry line until the altitude reaches h_top
        l_scan = np.linspace(len_beg, len_beg - 2000e3, 200)
        pts_scan = state_vect[None, :] - l_scan[:, None]*radiant_eci[None, :]
        idx_top = len(l_scan) - 1
        for i, pt in enumerate(pts_scan):
            _, _, ht_val = cartesian2Geo(jd, *pt)
            if ht_val >= h_top:
                idx_top = i
                break

        l_top = float(l_scan[idx_top])
        if l_top >= len_beg - 1.0:
            result['reason'] = "pre-entry path does not ascend"
            return result

        # Sample NRLMSISE-00 density along the curved-Earth pre-entry line and interpolate log(rho)
        l_atm = np.linspace(l_top, len_beg, 80)
        pts_atm = state_vect[None, :] - l_atm[:, None]*radiant_eci[None, :]
        lla_atm = np.array([cartesian2Geo(jd, *pt) for pt in pts_atm])
        rho_atm = getAtmDensity_vect(lla_atm[:, 0], lla_atm[:, 1], np.maximum(lla_atm[:, 2], 0.0), jd)

        l_grid = np.linspace(l_top, len_beg, n_steps)
        rho_grid = np.exp(np.interp(l_grid, l_atm, np.log(np.maximum(rho_atm, 1e-30))))
        dl = np.diff(l_grid)

        # Integrate air mass column (kg/m^2) plus the exponential tail above h_top
        air_col = float(np.sum(0.5*(rho_grid[:-1] + rho_grid[1:])*dl))
        tail_col = 0.0
        if (rho_grid[0] > 0.0) and (rho_grid[1] > rho_grid[0]):
            scale_l = dl[0]/np.log(rho_grid[1]/rho_grid[0])
            tail_col = float(rho_grid[0]*scale_l)
            air_col += tail_col


        ### Integrate drag-only energy equation backward (g = 0) ###

        drag_scale = np.ones_like(l_grid)
        vel = np.full_like(l_grid, v_beg)
        for _ in range(DRAG_TRAJ_AIR_MAX_ITER if v_rot != 0.0 else 1):

            a_arr = 2.0*k0*rho_grid*drag_scale
            phi_seg = 0.5*(a_arr[:-1] + a_arr[1:])*dl
            phi_rev = np.concatenate([np.cumsum(phi_seg[::-1])[::-1], [0.0]])
            if tail_col > 0.0:
                phi_rev = phi_rev + 2.0*k0*tail_col*drag_scale[0]

            vel_new = v_beg*np.exp(0.5*np.clip(phi_rev, 0.0, 5.0))
            if np.max(np.abs(vel_new - vel)) < 1e-3:
                vel = vel_new
                break

            vel = vel_new
            if v_rot != 0.0:
                drag_scale = self._airDragScale(vel)

        v_inf = float(vel[0])
        dv_pre = v_inf - v_beg
        dv_frac = dv_pre/max(v_beg, 1.0)

        result['v_inf'] = v_inf
        result['dv'] = dv_pre
        result['dv_frac'] = dv_frac
        result['air_col'] = air_col
        result['k0_col'] = k0*air_col


        ### Gate orbit application to constrained solid-body trajectories ###

        # Exclude high-altitude or high-K_0 faint eroding meteors
        if (ht_end >= DRAG_TRAJ_PRE_ATM_MAX_HT_END) or (k0 >= DRAG_TRAJ_PRE_ATM_MAX_K0):
            parts = []
            if ht_end >= DRAG_TRAJ_PRE_ATM_MAX_HT_END:
                parts.append("end height {:.1f} km >= {:.0f} km".format(ht_end/1000.0, \
                    DRAG_TRAJ_PRE_ATM_MAX_HT_END/1000.0))
            if k0 >= DRAG_TRAJ_PRE_ATM_MAX_K0:
                parts.append("K_0 = {:.3g} >= {:.2g} m^2/kg".format(k0, DRAG_TRAJ_PRE_ATM_MAX_K0))
            result['reason'] = "{:s} (faint / eroding regime)".format(" and ".join(parts))
            return result

        # Verify measurable deceleration and well-constrained K_0
        ok, reason, _ = self._checkDragConstrained(0, DRAG_TRAJ_PRE_ATM_MIN_DV, \
            DRAG_TRAJ_PRE_ATM_MIN_DV_FRAC, DRAG_TRAJ_PRE_ATM_MAX_LOG_K_STD)
        if not ok:
            result['reason'] = reason
            return result

        # Reject extreme extrapolations characteristic of late-start post-fragmentation tracks
        if (dv_frac <= 0.0) or (dv_frac > DRAG_TRAJ_PRE_ATM_MAX_DV_FRAC):
            result['reason'] = ("extrapolated dv/v_beg = {:.1f}% exceeds {:.0f}% limit " \
                + "(late-start / post-fragmentation track)").format(100.0*dv_frac, \
                100.0*DRAG_TRAJ_PRE_ATM_MAX_DV_FRAC)
            return result

        result['applied'] = True

        return result



    def terminalDynamicMass(self, gamma_a=GAMMA_A, bulk_density=DRAG_TRAJ_BULK_DENSITY):
        """ Estimate the terminal dynamic mass at the last observed point using
            wmpl.Utils.Physics.ballisticCoeffMass when the trajectory is in a constrained,
            meteorite-dropping regime.

        Small or high-altitude meteors that do not decelerate deeply (or whose end ballistic coefficient K
        is unconstrained or pinned at parameter bounds) return mass=None with an explanatory reason so
        unphysical masses are never reported.

        Keyword arguments:
            gamma_a: [float] Product of drag coefficient Gamma and shape factor A. GAMMA_A by default.
            bulk_density: [float] Assumed meteoroid bulk density (kg/m^3). DRAG_TRAJ_BULK_DENSITY by default.

        Return:
            [dict] Dictionary with keys 'mass', 'mass_lo', 'mass_hi' (kg or None), 'k_end' (m^2/kg),
                'log_k_std', 'gamma_a', 'bulk_density', 'ablation_active' (bool) and 'reason' (str or None).
        """

        ht_end = float(self.ht_grid[-1])
        vel_end = float(self.vel_grid[-1])
        k_end = float(np.exp(self.log_k_grid[-1]))
        log_k_std_tot = self._endpointLogKStd(-1)

        result = {
            'mass': None,
            'mass_lo': None,
            'mass_hi': None,
            'k_end': k_end,
            'log_k_std': log_k_std_tot,
            'gamma_a': float(gamma_a),
            'bulk_density': float(bulk_density),
            'ablation_active': bool(vel_end > DRAG_TRAJ_TERM_MASS_ABLATION_VEL),
            'reason': None,
        }

        # Exclude high-altitude or fast-ending meteors outside the meteorite-dropping regime
        if (ht_end >= DRAG_TRAJ_TERM_MASS_MAX_HT) or (vel_end >= DRAG_TRAJ_TERM_MASS_MAX_VEL):
            parts = []
            if ht_end >= DRAG_TRAJ_TERM_MASS_MAX_HT:
                parts.append("end height {:.1f} km >= {:.1f} km".format(ht_end/1000.0, \
                    DRAG_TRAJ_TERM_MASS_MAX_HT/1000.0))
            if vel_end >= DRAG_TRAJ_TERM_MASS_MAX_VEL:
                parts.append("end velocity {:.2f} km/s >= {:.1f} km/s".format(vel_end/1000.0, \
                    DRAG_TRAJ_TERM_MASS_MAX_VEL/1000.0))
            result['reason'] = "{:s}; non-meteorite-dropping regime".format(" and ".join(parts))
            return result

        # Check deceleration, parameter bounds and combined fit plus MC uncertainty
        ok, reason, _ = self._checkDragConstrained(-1, DRAG_TRAJ_TERM_MASS_MIN_DV, \
            DRAG_TRAJ_TERM_MASS_MIN_DV_FRAC, DRAG_TRAJ_TERM_MASS_MAX_LOG_K_STD, check_flat_cap=True)
        if not ok:
            result['reason'] = reason
            return result

        # Compute dynamic mass via wmpl.Utils.Physics.ballisticCoeffMass and propagate 1-sigma bounds
        mass = float(ballisticCoeffMass(k_end, bulk_density, gamma_a))
        result['mass'] = mass
        result['mass_lo'] = float(mass*np.exp(-3.0*log_k_std_tot))
        result['mass_hi'] = float(mass*np.exp(3.0*log_k_std_tot))

        return result



    def terminalDarkFlightState(self, stations_fixed=False, gamma_a=GAMMA_A, \
        bulk_density=DRAG_TRAJ_BULK_DENSITY, propagate_to_vel=DRAG_TRAJ_DARKFLIGHT_END_VEL, \
        ht_min=DRAG_TRAJ_DARKFLIGHT_MIN_HT, sigma=DRAG_TRAJ_DARKFLIGHT_SIGMA, atm_table=None):
        """ Compute dark-flight initial conditions at the terminal point when the terminal height is below
            DRAG_TRAJ_DARKFLIGHT_MAX_HT (35 km) and the terminal dynamic mass exceeds
            DRAG_TRAJ_DARKFLIGHT_MIN_MASS (10 g), and optionally propagate the fragment by single-body
            ablation down to propagate_to_vel (3 km/s by default) or ht_min (10 km by default).

        The local radiant azimuth and altitude and the terminal speed relative to the ground are evaluated
        at the terminal position along the gravity-dropped tangent using
        wmpl.Utils.TrajConversions.derotatedRadiantAltAz.

        Keyword arguments:
            stations_fixed: [bool] True if the trajectory was solved with fixed stations (radiant and speed
                already ground-fixed). False by default.
            gamma_a: [float] Product of drag coefficient Gamma and shape factor A. GAMMA_A by default.
            bulk_density: [float] Assumed meteoroid bulk density (kg/m^3). DRAG_TRAJ_BULK_DENSITY by default.
            propagate_to_vel: [float or None] Target ground-relative speed (m/s) for single-body ablation
                propagation down to the end of luminous flight. Set to None to skip propagation.
                DRAG_TRAJ_DARKFLIGHT_END_VEL (3000 m/s) by default.
            ht_min: [float] Minimum stopping height MSL for single-body propagation (m).
                DRAG_TRAJ_DARKFLIGHT_MIN_HT (10000 m) by default.
            sigma: [float] Single-body ablation coefficient (s^2/m^2). DRAG_TRAJ_DARKFLIGHT_SIGMA by
                default.
            atm_table: [tuple] Optional atmosphere profile (table_ht, table_log10_rho) with heights in m
                and log10 air density in kg/m^3. None by default (MSIS model).

        Return:
            [dict or None] Dictionary with keys 'jd', 'time' (s), 'lat' (rad), 'lon' (rad, -pi..pi),
                'ht' (m MSL), 'azim' (rad, +E of N), 'elev' (rad), 'vel' (m/s inertial), 'vel_gnd' (m/s
                ground-relative), 'k_end' (m^2/kg), 'k_end_lo' (m^2/kg), 'k_end_hi' (m^2/kg), 'mass' (kg),
                'mass_lo' (kg), 'mass_hi' (kg), 'gamma_a', 'bulk_density', 'ablation_active' (bool) and
                'darkflight_end' (dict or None with the 3 km/s propagated state, ballistic coefficient and
                1-sigma endpoints), or None if the height or mass criteria are not met.
        """

        # Require a constrained terminal dynamic mass above the dark-flight threshold
        term_mass = self.terminalDynamicMass(gamma_a=gamma_a, bulk_density=bulk_density)
        if (term_mass['mass'] is None) or (term_mass['mass'] <= DRAG_TRAJ_DARKFLIGHT_MIN_MASS):
            return None

        # Evaluate terminal time, ECI position and local radiant tangent
        t_end = float(self.time_grid[-1])
        jd_end = float(self.jd + t_end/86400.0)
        vel_end = float(self.vel_grid[-1])
        eci_end = getattr(self, 'eci_end', self.state_vect - self.len_grid[-1]*self.radiant_eci)
        rad_end = getattr(self, 'radiant_eci_end', self.radiant_eci)

        # Convert terminal ECI position to geodetic coordinates and enforce the terminal height cutoff
        lat_end, lon_end, ht_end = cartesian2Geo(jd_end, *eci_end)
        if ht_end >= DRAG_TRAJ_DARKFLIGHT_MAX_HT:
            return None

        # Compute local ground-fixed radiant alt/az and terminal speed at the terminal position
        if stations_fixed:
            ra_end, dec_end = eci2RaDec(rad_end)
            azim_end, elev_end = raDec2AltAz(ra_end, dec_end, jd_end, lat_end, lon_end)
            vel_gnd = vel_end
        else:
            azim_end, elev_end, vel_gnd = derotatedRadiantAltAz(vel_end*rad_end, eci_end, jd_end, lat_end, \
                lon_end)

        lon_wrap = float((lon_end + np.pi)%(2.0*np.pi) - np.pi)

        # Extract nominal terminal ballistic coefficient and its 1-sigma interval
        k_nom = float(term_mass['k_end'])
        log_k_std = float(term_mass['log_k_std'])
        k_lo = float(k_nom*np.exp(-log_k_std))
        k_hi = float(k_nom*np.exp(log_k_std))

        # Propagate nominal and 1-sigma masses down to propagate_to_vel using single-body ablation
        darkflight_end = None
        if (propagate_to_vel is not None) and (vel_gnd > 0.0):

            prop_nom = propagateSingleBodyAblation(lat_end, lon_wrap, ht_end, jd_end, azim_end, elev_end, \
                vel_gnd, k_nom, v_end=propagate_to_vel, ht_min=ht_min, sigma=sigma, atm_table=atm_table)
            prop_lo = propagateSingleBodyAblation(lat_end, lon_wrap, ht_end, jd_end, azim_end, elev_end, \
                vel_gnd, k_hi, v_end=propagate_to_vel, ht_min=ht_min, sigma=sigma, atm_table=atm_table)
            prop_hi = propagateSingleBodyAblation(lat_end, lon_wrap, ht_end, jd_end, azim_end, elev_end, \
                vel_gnd, k_lo, v_end=propagate_to_vel, ht_min=ht_min, sigma=sigma, atm_table=atm_table)

            mass_nom_end = float(term_mass['mass']*prop_nom['mass_frac'])
            mass_lo_end = float(term_mass['mass_lo']*prop_lo['mass_frac'])
            mass_hi_end = float(term_mass['mass_hi']*prop_hi['mass_frac'])

            end_lo = {
                'jd': prop_lo['jd'],
                'time': t_end + prop_lo['dt'],
                'lat': prop_lo['lat'],
                'lon': prop_lo['lon'],
                'ht': prop_lo['ht'],
                'azim': prop_lo['azim'],
                'elev': prop_lo['elev'],
                'vel_gnd': prop_lo['vel_gnd'],
                'decel': prop_lo['decel'],
                'k_end': prop_lo['k_end'],
                'mass': mass_lo_end,
                'stop_reason': prop_lo['stop_reason'],
            }
            end_hi = {
                'jd': prop_hi['jd'],
                'time': t_end + prop_hi['dt'],
                'lat': prop_hi['lat'],
                'lon': prop_hi['lon'],
                'ht': prop_hi['ht'],
                'azim': prop_hi['azim'],
                'elev': prop_hi['elev'],
                'vel_gnd': prop_hi['vel_gnd'],
                'decel': prop_hi['decel'],
                'k_end': prop_hi['k_end'],
                'mass': mass_hi_end,
                'stop_reason': prop_hi['stop_reason'],
            }

            darkflight_end = {
                'jd': prop_nom['jd'],
                'time': t_end + prop_nom['dt'],
                'dt': prop_nom['dt'],
                'lat': prop_nom['lat'],
                'lon': prop_nom['lon'],
                'ht': prop_nom['ht'],
                'azim': prop_nom['azim'],
                'elev': prop_nom['elev'],
                'vel_gnd': prop_nom['vel_gnd'],
                'decel': prop_nom['decel'],
                'mass': mass_nom_end,
                'mass_lo': mass_lo_end,
                'mass_hi': mass_hi_end,
                'mass_frac': prop_nom['mass_frac'],
                'k_end': prop_nom['k_end'],
                'k_end_lo': float(min(prop_lo['k_end'], prop_hi['k_end'])),
                'k_end_hi': float(max(prop_lo['k_end'], prop_hi['k_end'])),
                'length': prop_nom['length'],
                'sigma': float(sigma),
                'v_target': float(propagate_to_vel),
                'ht_min': float(ht_min),
                'propagated': prop_nom['propagated'],
                'stop_reason': prop_nom['stop_reason'],
                'end_lo': end_lo,
                'end_hi': end_hi,
            }

        return {
            'jd': jd_end,
            'time': t_end,
            'lat': float(lat_end),
            'lon': lon_wrap,
            'ht': float(ht_end),
            'azim': float(azim_end),
            'elev': float(elev_end),
            'vel': vel_end,
            'vel_gnd': float(vel_gnd),
            'k_end': k_nom,
            'k_end_lo': k_lo,
            'k_end_hi': k_hi,
            'mass': float(term_mass['mass']),
            'mass_lo': float(term_mass['mass_lo']),
            'mass_hi': float(term_mass['mass_hi']),
            'gamma_a': float(term_mass['gamma_a']),
            'bulk_density': float(term_mass['bulk_density']),
            'ablation_active': bool(term_mass['ablation_active']),
            'darkflight_end': darkflight_end,
        }



    def dynamicPressureOnGrid(self):
        """ Compute dynamic pressure rho*v_air^2 along len_grid using the cached MSIS air densities.

        Return:
            [ndarray] Dynamic pressure on len_grid (Pa).
        """

        v_air = np.maximum(self.vel_grid - getattr(self, 'v_rotation', 0.0), 0.0)

        return self.rho*v_air**2



    def chiSquare(self, res_scale, tau_int=1.0):
        """ Compute the robust chi-square of the along-track residuals, with the loss used by the fit.

        Arguments:
            res_scale: [float] Standard deviation of the weighted residuals (m).

        Keyword arguments:
            tau_int: [float] Autocorrelation time of the residuals, by which the number of independent points
                is smaller. 1.0 by default.

        Return:
            [float] Robust chi-square.
        """

        f_scale = 2.0*res_scale
        res_norm = self.sqrt_w*self.residuals_m/f_scale
        cost = np.sum(2.0*(np.sqrt(1.0 + res_norm**2) - 1.0))

        return float(cost*(f_scale/res_scale)**2/tau_int)



    def ballisticCoeffAtFrac(self, frac):
        """ Evaluate the fitted ballistic coefficient K(L) at a fractional distance along the track.

        Arguments:
            frac: [float] Fractional track position in [0, 1].

        Return:
            k_val: [float] Ballistic coefficient K at frac (m^2/kg).
        """

        span = max(self.len_last - self.len_first, 1.0)
        frac_grid = (self.len_grid - self.len_first)/span
        return float(np.exp(np.interp(float(np.clip(frac, 0.0, 1.0)), frac_grid, self.log_k_grid)))



    def backCorrectEarlyDecel(self, k_early):
        """ Reconstruct the initial velocity at the start of the track after a zero-early-drag fit by
            accounting for single-body deceleration over [0, zero_drag_frac].

        Arguments:
            k_early: [float] Single-body ballistic coefficient over the initial prefix (m^2/kg).

        Return:
            (v_beg, dv_early):
                - v_beg: [float] Reconstructed velocity at the beginning of the trajectory (m/s).
                - dv_early: [float] Non-negative early deceleration correction added to vel_grid[0] (m/s).
        """

        v_zero = float(self.vel_grid[0])
        if (self.zero_drag_frac <= 0.0) or (k_early is None) or (not np.isfinite(k_early)) \
            or (k_early <= 0.0):
            return v_zero, 0.0

        span = max(self.len_last - self.len_first, 1.0)
        frac = (self.len_grid - self.len_first)/span
        idx_end = max(int(np.searchsorted(frac, self.zero_drag_frac)), 2)
        idx_end = min(idx_end, len(self.len_grid) - 1)

        len_sub = self.len_grid[:idx_end + 1] - self.len_grid[0]
        rho_sub = self.rho[:idx_end + 1]
        dlen_sub = np.diff(len_sub)
        int_rho = cumulativeTrapz(rho_sub, dlen_sub)

        # Compute the OLS linear-fit velocity bias of a single-body decelerating profile over the prefix
        v_prof = v_zero*np.exp(-np.clip(float(k_early)*int_rho, 0.0, 2.0))
        t_sub = cumulativeTrapz(1.0/np.maximum(v_prof, 100.0), dlen_sub)
        t_c = t_sub - np.mean(t_sub)
        denom = float(np.dot(t_c, t_c))
        if denom <= 1e-12:
            return v_zero, 0.0

        v_lin = float(np.dot(t_c, len_sub - np.mean(len_sub))/denom)
        dv_early = max(v_zero - v_lin, 0.0)
        return float(v_zero + dv_early), float(dv_early)



    def peakDynamicPressure(self):
        """ Find the peak dynamic pressure along the observed trajectory and its height, speed and time.

        Return:
            [dict] Dictionary with keys 'dyn_pres' (Pa), 'ht' (m), 'vel' (m/s), 'vel_air' (m/s),
                'time' (s) and 'length' (m).
        """

        p_dyn = self.dynamicPressureOnGrid()
        i_max = int(np.argmax(p_dyn))
        v_max = float(self.vel_grid[i_max])
        v_air_max = max(v_max - getattr(self, 'v_rotation', 0.0), 0.0)

        return {
            'dyn_pres': float(p_dyn[i_max]),
            'ht': float(self.ht_grid[i_max]),
            'vel': v_max,
            'vel_air': float(v_air_max),
            'time': float(self.time_grid[i_max]),
            'length': float(self.len_grid[i_max]),
        }



    def effectiveAblationCoeff(self):
        """ Estimate the effective ablation coefficient sigma_eff = 6*ln(K_end/K_beg)/(v_beg^2 - v_end^2)
            in s^2/km^2 when deceleration and K are constrained.

        This combines smooth thermal ablation and any mechanical fragmentation along the decelerating part of
        the trajectory.

        Return:
            [dict] Dictionary with keys 'sigma_eff' (s^2/km^2 or None), 'sigma_eff_std' (s^2/km^2 or None)
                and 'reason' (str or None).
        """

        result = {'sigma_eff': None, 'sigma_eff_std': None, 'reason': None}

        # Check deceleration, parameter bounds and end-K uncertainty
        ok, reason, _ = self._checkDragConstrained(-1, DRAG_TRAJ_TERM_MASS_MIN_DV, \
            DRAG_TRAJ_TERM_MASS_MIN_DV_FRAC, DRAG_TRAJ_TERM_MASS_MAX_LOG_K_STD, check_flat_cap=True)
        if not ok:
            result['reason'] = reason
            return result

        # Compute sigma_eff from the total ln K growth and squared velocity loss
        vel_beg = float(self.vel_grid[0])
        vel_end = float(self.vel_grid[-1])
        dv2_kms2 = (vel_beg/1000.0)**2 - (vel_end/1000.0)**2
        if dv2_kms2 <= 1e-6:
            result['reason'] = "insufficient deceleration"
            return result

        dlog_k = max(float(self.log_k_grid[-1] - self.log_k_grid[0]), 0.0)
        sigma_eff = 6.0*dlog_k/dv2_kms2

        # Propagate Jacobian fit covariance to ln(K_end/K_beg)
        dlog_k_std_fit = None
        if self.params_cov is not None:
            grad = np.zeros(len(self.params), dtype=np.float64)
            grad[3:3 + self.n_knots] = 1.0
            var_dlog_k = float(grad.dot(self.params_cov).dot(grad))
            if np.isfinite(var_dlog_k) and (var_dlog_k >= 0.0):
                dlog_k_std_fit = float(np.sqrt(var_dlog_k))

        # Include Monte Carlo ensemble spread on ln(K_end/K_beg) when available
        dlog_k_std_mc = getattr(self, 'mc_dlog_k_std', None)
        if (dlog_k_std_mc is not None) and ((not np.isfinite(dlog_k_std_mc)) or (dlog_k_std_mc < 0.0)):
            dlog_k_std_mc = None

        if (dlog_k_std_mc is None) and (self.mc_k_lo is not None) and (self.mc_k_hi is not None) \
            and np.isfinite(self.mc_k_lo[0]) and np.isfinite(self.mc_k_hi[0]) \
            and np.isfinite(self.mc_k_lo[-1]) and np.isfinite(self.mc_k_hi[-1]) \
            and (self.mc_k_lo[0] > 0.0) and (self.mc_k_lo[-1] > 0.0) \
            and (self.mc_k_hi[0] >= self.mc_k_lo[0]) and (self.mc_k_hi[-1] >= self.mc_k_lo[-1]):
            s_beg = 0.5*float(np.log(self.mc_k_hi[0]/self.mc_k_lo[0]))
            s_end = 0.5*float(np.log(self.mc_k_hi[-1]/self.mc_k_lo[-1]))
            dlog_k_std_mc = float(np.hypot(s_beg, s_end))

        # Combine fit and MC uncertainties in quadrature
        if (dlog_k_std_fit is not None) and (dlog_k_std_mc is not None):
            sigma_std = float(6.0*np.hypot(dlog_k_std_fit, dlog_k_std_mc)/dv2_kms2)
        elif dlog_k_std_fit is not None:
            sigma_std = float(6.0*dlog_k_std_fit/dv2_kms2)
        elif dlog_k_std_mc is not None:
            sigma_std = float(6.0*dlog_k_std_mc/dv2_kms2)
        else:
            sigma_std = None

        result['sigma_eff'] = float(sigma_eff)
        result['sigma_eff_std'] = sigma_std

        return result



    def detectDragChanges(self, min_ratio=1.10, min_signif=1.5, min_dyn_pres=DRAG_TRAJ_CHANGE_MIN_DYN_PRES):
        """ Detect sudden increases in the ballistic coefficient K across contiguous descending observed
            segments (dynamic signatures of fragmentation or major shedding events).

        Ascending Earth-grazer segments and near-vacuum high-altitude segments below min_dyn_pres are
        excluded because decreasing air density forces K to grow artificially when fitting small velocity
        residuals.

        Keyword arguments:
            min_ratio: [float] Minimum K_after / K_before ratio across an active episode. 1.10 by default.
            min_signif: [float] Minimum covariance significance (sigma) required for a standalone jump.
                1.5 by default.
            min_dyn_pres: [float] Minimum peak dynamic pressure (Pa) across the episode required to report a
                change. DRAG_TRAJ_CHANGE_MIN_DYN_PRES by default.

        Return:
            [list] List of dictionaries describing each detected change episode, sorted by descending height.
        """

        p_dyn = self.dynamicPressureOnGrid()
        l_min_ht = float(self.len_grid[int(np.argmin(self.ht_grid))])

        # Select descending observed ramps before perigee with appreciable ln K growth
        active = []
        for i in range(self.n_knots):

            if self.is_gap_ramp[i] or (float(self.drag_params[3 + i]) <= 0.03):
                continue

            l_beg_i = float(np.clip(self.ramp_beg[i], self.len_first, self.len_last))
            l_end_i = min(float(self.ramp_beg[i] + self.ramp_len[i]), self.len_last)
            ht_beg_i = float(self.heightAtLength(l_beg_i)[0])
            ht_end_i = float(self.heightAtLength(l_end_i)[0])

            # Exclude ascending Earth-grazer ramps where thinning air drives unphysical K blow-up
            if (ht_end_i >= ht_beg_i) or (l_end_i > l_min_ht + 1e-6):
                continue

            active.append(i)

        if not active:
            return []

        # Group contiguous active ramps into fragmentation episodes
        episodes = []
        for idx in active:
            if episodes and (idx == episodes[-1][-1] + 1):
                episodes[-1].append(idx)
            else:
                episodes.append([idx])

        log_k_std_end = self._endpointLogKStd(-1)
        changes = []

        for idxs in episodes:

            deltas = np.array([float(self.drag_params[3 + i]) for i in idxs], dtype=np.float64)
            tot_dlog_k = float(np.sum(deltas))
            k_ratio = float(np.exp(tot_dlog_k))
            if k_ratio < min_ratio:
                continue

            # Evaluate statistical significance of the episode from parameter covariance
            signif = 0.0
            if self.params_cov is not None:
                grad = np.zeros(len(self.params), dtype=np.float64)
                for i in idxs:
                    grad[3 + i] = 1.0
                var = float(grad.dot(self.params_cov).dot(grad))
                if np.isfinite(var) and (var > 0.0):
                    signif = tot_dlog_k/float(np.sqrt(var))

            # Accept statistically significant jumps or well-constrained >= 15% steps on multi-segment tracks
            well_constrained_step = (self.n_knots >= 3) and np.isfinite(log_k_std_end) \
                and (log_k_std_end < 0.35) and (k_ratio >= 1.15)
            if (signif < min_signif) and (not well_constrained_step):
                continue

            # Mark the episode at its onset (l_beg), where K begins rising as fragmentation starts
            l_beg = float(np.clip(self.ramp_beg[idxs[0]], self.len_first, self.len_last))
            l_end = min(float(self.ramp_beg[idxs[-1]] + self.ramp_len[idxs[-1]]), self.len_last)
            ht_beg = float(self.heightAtLength(l_beg)[0])
            ht_end = float(self.heightAtLength(l_end)[0])
            dyn_pres_beg = float(np.interp(l_beg, self.len_grid, p_dyn))
            dyn_pres_end = float(np.interp(l_end, self.len_grid, p_dyn))

            # Require physically non-negligible dynamic pressure across the episode
            ep_mask = (self.len_grid >= l_beg) & (self.len_grid <= l_end)
            ep_max_dyn_pres = max(dyn_pres_beg, dyn_pres_end)
            if np.any(ep_mask):
                ep_max_dyn_pres = max(ep_max_dyn_pres, float(np.max(p_dyn[ep_mask])))
            if ep_max_dyn_pres < min_dyn_pres:
                continue

            changes.append({
                'length': l_beg,
                'ht': ht_beg,
                'ht_beg': ht_beg,
                'ht_end': ht_end,
                'time': float(self.timeAtLength(l_beg)[0]),
                'dyn_pres': dyn_pres_beg,
                'dyn_pres_beg': dyn_pres_beg,
                'dyn_pres_end': dyn_pres_end,
                'k_at_change': float(self.ballisticCoeffAtLength(l_beg)[0]),
                'k_ratio': k_ratio,
                'dlog_k': tot_dlog_k,
                'signif': float(signif),
                'segments': [i + 1 for i in idxs],
            })

        return changes



def _updateDragMCResults(traj, traj_best, mc_traj_list):
    """ Attach Monte Carlo ensemble uncertainties to drag_timing_fit on the nominal and best trajectories,
        then re-evaluate the pre-atmospheric air-column gate with the combined fit and MC uncertainty on K_0.

    Arguments:
        traj: [Trajectory object] Nominal solved trajectory.
        traj_best: [Trajectory object] Best Monte Carlo trajectory.
        mc_traj_list: [list] Successful Monte Carlo Trajectory objects (including traj).

    Return:
        [bool] True if the pre-atmospheric velocity correction was revoked.
    """

    ### Attach Monte Carlo ensemble uncertainties on velocity, K and station timings ###

    mc_fits = [getattr(t, 'drag_timing_fit', None) for t in mc_traj_list]
    mc_fits = [f for f in mc_fits if f is not None]

    targets = [traj] if traj_best is traj else [traj, traj_best]

    if len(mc_fits) >= 2:
        for t_obj in targets:

            drag_fit = getattr(t_obj, 'drag_timing_fit', None)
            if drag_fit is None:
                continue

            vel_samples = np.array([f.velocityAtLength(drag_fit.len_grid) for f in mc_fits])
            k_samples = np.array([f.ballisticCoeffAtLength(drag_fit.len_grid) for f in mc_fits])

            drag_fit.mc_vel_std = np.std(vel_samples, axis=0)
            drag_fit.mc_vel_lo, drag_fit.mc_vel_hi = np.percentile(vel_samples, [15.865, 84.135], axis=0)
            drag_fit.mc_k_lo, drag_fit.mc_k_hi = np.percentile(k_samples, [15.865, 84.135], axis=0)
            drag_fit.mc_k_lo95, drag_fit.mc_k_hi95 = np.percentile(k_samples, [2.5, 97.5], axis=0)

            # Keep K of the nominal fit, which the report gives, as the best run is chosen by the geometry and
            #   not by K, so its K may lie at the edge of the Monte Carlo runs
            nominal_fit = getattr(traj, 'drag_timing_fit', None)
            if nominal_fit is not None:
                drag_fit.nominal_k_grid = nominal_fit.ballisticCoeffAtLength(drag_fit.len_grid)
            drag_fit.mc_dlog_k_std = float(np.std(np.log(k_samples[:, -1]/k_samples[:, 0])))

            td_list = [t.time_diffs_final for t in mc_traj_list \
                if (t.time_diffs_final is not None) and (len(t.time_diffs_final) == len(t_obj.observations))]
            if len(td_list) >= 2:
                drag_fit.mc_time_diffs_std = np.std(np.array(td_list), axis=0)


    ### Re-evaluate pre-atmospheric velocity gate with combined fit and MC uncertainty ###

    revoke = False
    for t_obj in targets:

        drag_fit = getattr(t_obj, 'drag_timing_fit', None)
        if drag_fit is None:
            continue

        info = drag_fit.preAtmosphericVelocity()
        t_obj.pre_atm_info = info
        if (not info['applied']) and (getattr(t_obj, 'dv_pre_atm', 0.0) != 0.0):
            revoke = True

    if not revoke:
        return False

    # Revoke dv_pre_atm and recompute affected orbits across the ensemble for consistent MC statistics
    seen = set()
    for t_obj in targets + list(mc_traj_list):

        if id(t_obj) in seen:
            continue
        seen.add(id(t_obj))

        if getattr(t_obj, 'dv_pre_atm', 0.0) == 0.0:
            continue

        t_obj.dv_pre_atm = 0.0
        if (getattr(t_obj, 'pre_atm_info', None) is not None) and t_obj.pre_atm_info.get('applied'):
            t_obj.pre_atm_info = dict(t_obj.pre_atm_info, applied=False, \
                reason='K_0 poorly constrained after MC')

        if getattr(t_obj, 'orbit', None) is not None:
            los_ok = bool(getattr(t_obj, 'orbit_los_success', t_obj.los_mini_status))
            t_obj.orbit = calcOrbit(t_obj.radiant_eci_mini, t_obj.v_init, t_obj.v_avg, \
                t_obj.state_vect_mini, t_obj.rbeg_jd, stations_fixed=(not los_ok), reference_init=los_ok, \
                v_init_stddev_direct=t_obj.v_init_stddev, dv_pre_atm=0.0)


    return True



def _annotateDragPlot(ax, drag_fit, axis='y', coord='height', mark_events=False):
    """ Shade unobserved gap bands on an axis and optionally mark peak dynamic pressure and detected sudden
        K-change episodes.

    Arguments:
        ax: [matplotlib Axes] Target axes.
        drag_fit: [DragTimingFit object] Fitted drag-timing model.

    Keyword arguments:
        axis: [str] 'y' for horizontal bands or 'x' for vertical bands. 'y' by default.
        coord: [str] 'height' (km) or 'time' (s) coordinate of the annotated axis. 'height' by default.
        mark_events: [bool] Draw reference lines for peak dynamic pressure and detected sudden K changes.
            False by default.
    """

    span_fn = ax.axhspan if axis == 'y' else ax.axvspan
    line_fn = ax.axhline if axis == 'y' else ax.axvline

    # Shade and hatch unobserved zero-station gap bands
    for idx, gap in enumerate(drag_fit.gap_uncertainties):
        c0 = gap['ht_beg']/1000.0 if coord == 'height' else gap['time_beg']
        c1 = gap['ht_end']/1000.0 if coord == 'height' else gap['time_end']
        lbl = 'Unobserved gap (assumed drag)' if idx == 0 else None
        span_fn(min(c0, c1), max(c0, c1), facecolor='tab:orange', edgecolor='tab:orange', hatch='xxx', \
            alpha=0.18, linewidth=0.0, label=lbl, zorder=1)

    if not mark_events:
        return

    # Mark peak dynamic pressure along the trajectory
    peak_p = drag_fit.peakDynamicPressure()
    peak_val = peak_p['ht']/1000.0 if coord == 'height' else peak_p['time']
    peak_lbl = "Peak P_dyn: {:s} ({:.1f} km)".format(_formatPressure(peak_p['dyn_pres']), \
        peak_p['ht']/1000.0)
    line_fn(peak_val, color='crimson', linestyle='--', linewidth=1.1, alpha=0.85, label=peak_lbl, zorder=2)

    # Mark detected sudden K-change (fragmentation) episodes
    for ev in drag_fit.detectDragChanges():
        ev_val = ev['ht']/1000.0 if coord == 'height' else ev['time']
        ev_lbl = "dK x{:.2f} @ {:s} ({:.1f} km)".format(ev['k_ratio'], _formatPressure(ev['dyn_pres']), \
            ev['ht']/1000.0)
        line_fn(ev_val, color='tab:blue', linestyle=':', linewidth=1.2, alpha=0.85, label=ev_lbl, zorder=2)



def plotDragTrajectory(traj, output_dir='.', file_name=None, show_plots=True, save_results=False, \
    ret_fig=False):
    """ Plot the drag-coupled trajectory diagnostic figure with unobserved zero-station gaps hatched and
        shaded, plus peak dynamic pressure and fragmentation markers.

    Panels:
        1. Height vs. Time (observations colored by station, solid/dashed drag model, hatched gaps).
        2. Velocity vs. Height (raw velocities, drag model, MC 1-sigma band, gap jump bounds).
        3. Lag vs. Time (raw lags and drag model lag with hatched gaps).
        4. Ballistic coefficient K vs. Height (log scale, 1-sigma band, P_dyn markers).

    Arguments:
        traj: [Trajectory object] Solved trajectory with traj.drag_timing_fit attached.

    Keyword arguments:
        output_dir: [str] Output directory for saving the plot. '.' by default.
        file_name: [str] Base file name for saving the plot. None by default (uses traj.file_name).
        show_plots: [bool] Display the figure interactively. True by default.
        save_results: [bool] Save the figure to disk. False by default.
        ret_fig: [bool] Keep the figure open and return it without closing. False by default.

    Return:
        fig: [matplotlib Figure] Diagnostic figure, or None if traj has no drag_timing_fit.
    """

    drag_fit = getattr(traj, 'drag_timing_fit', None)
    if drag_fit is None:
        return None

    if file_name is None:
        file_name = traj.file_name


    ### Initialize four-panel diagnostic figure and shade gaps ###

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax_ht, ax_vel = axes[0]
    ax_lag, ax_k = axes[1]

    _annotateDragPlot(ax_ht, drag_fit, axis='x', coord='time')
    _annotateDragPlot(ax_vel, drag_fit, axis='y', coord='height')
    _annotateDragPlot(ax_lag, drag_fit, axis='y', coord='time')
    _annotateDragPlot(ax_k, drag_fit, axis='y', coord='height')


    ### Plot raw per-station observations ###

    obs_sorted = sorted(traj.observations, key=lambda x: x.model_ht[0] if x.model_ht is not None else 0.0)
    colors, alpha = stationColors(len(obs_sorted))

    for i, obs in enumerate(obs_sorted):

        if obs.ignore_station:
            continue

        used = np.array(obs.ignore_list) == 0
        if not np.any(used):
            continue

        label = str(obs.station_id)
        ax_ht.scatter(obs.time_data[used], obs.model_ht[used]/1000.0, s=12, marker='x', color=colors[i], \
            alpha=alpha, label=label, zorder=3)

        used_vel = used.copy()
        used_vel[0] = False
        if np.any(used_vel):
            ax_vel.scatter(obs.velocities[used_vel]/1000.0, obs.model_ht[used_vel]/1000.0, s=12, \
                marker='x', color=colors[i], alpha=alpha, label=label, zorder=3)

        ax_lag.scatter(obs.lag[used], obs.time_data[used], s=12, marker='x', color=colors[i], alpha=alpha, \
            label=label, zorder=3)


    ### Plot fitted drag curves and uncertainty bands ###

    in_gap = drag_fit.n_stations_grid == 0
    t_grid = drag_fit.time_grid
    ht_grid_km = drag_fit.ht_grid/1000.0
    vel_grid_kms = drag_fit.vel_grid/1000.0
    k_grid = np.exp(drag_fit.log_k_grid)
    lag_grid = drag_fit.len_grid - traj.gravityLengthAlongPath(traj.observations, t_grid) \
        - lineFunc(t_grid, *traj.velocity_fit)

    # Draw solid curves inside observed windows and dashed curves across unobserved gaps
    for sel, ls, lbl in [(~in_gap, 'solid', 'Drag model (observed)'), \
        (in_gap, 'dashed', 'Drag model (gap)')]:

        if not np.any(sel):
            continue

        t_p = np.where(sel, t_grid, np.nan)
        h_p = np.where(sel, ht_grid_km, np.nan)
        v_p = np.where(sel, vel_grid_kms, np.nan)
        l_p = np.where(sel, lag_grid, np.nan)
        k_p = np.where(sel, k_grid, np.nan)

        ax_ht.plot(t_p, h_p, color='k', linestyle=ls, linewidth=1.6, label=lbl, zorder=4)
        ax_vel.plot(v_p, h_p, color='k', linestyle=ls, linewidth=1.6, label=lbl, zorder=4)
        ax_lag.plot(l_p, t_p, color='k', linestyle=ls, linewidth=1.6, label=lbl, zorder=4)
        ax_k.plot(k_p, h_p, color='k', linestyle=ls, linewidth=1.6, label=lbl, zorder=4)

    # Plot 1-sigma Monte Carlo velocity uncertainty band when available
    if (drag_fit.mc_vel_lo is not None) and (drag_fit.mc_vel_hi is not None):
        ax_vel.fill_betweenx(ht_grid_km, drag_fit.mc_vel_lo/1000.0, drag_fit.mc_vel_hi/1000.0, \
            color='k', alpha=0.18, label='1 sigma (MC)', zorder=3)

    # Determine log-axis display bounds for K and shade 1-sigma uncertainty (MC or Jacobian fit)
    k_pos = k_grid[k_grid > 0]
    k_lo_lim = float(np.min(k_pos))*0.7 if len(k_pos) else 1e-6
    k_hi_lim = float(np.max(k_pos))*1.4 if len(k_pos) else 1.0
    if k_hi_lim < 2.0*k_lo_lim:
        k_mid = np.sqrt(k_lo_lim*k_hi_lim)
        k_lo_lim = k_mid/1.5
        k_hi_lim = k_mid*1.5

    if (drag_fit.mc_k_lo is not None) and (drag_fit.mc_k_hi is not None):
        ax_k.fill_betweenx(ht_grid_km, np.clip(drag_fit.mc_k_lo, k_lo_lim, k_hi_lim), \
            np.clip(drag_fit.mc_k_hi, k_lo_lim, k_hi_lim), color='0.5', alpha=0.30, \
            label='1 sigma (MC)', zorder=2)

    elif drag_fit.log_k_std_grid is not None:
        log_k_all = drag_fit.log_k_grid
        log_std_all = drag_fit.log_k_std_grid
        with np.errstate(invalid='ignore', over='ignore'):
            k_lo = np.exp(np.clip(log_k_all - log_std_all, np.log(k_lo_lim), np.log(k_hi_lim)))
            k_hi = np.exp(np.clip(log_k_all + log_std_all, np.log(k_lo_lim), np.log(k_hi_lim)))
        ax_k.fill_betweenx(ht_grid_km, k_lo, k_hi, where=(~in_gap), color='0.6', alpha=0.25, \
            label='1 sigma (fit)', zorder=2)


    ### Annotate gap bounds, peak dynamic pressure and sudden K changes ###

    # Shade early/late jump velocity envelopes inside unobserved gaps
    for idx, gap in enumerate(drag_fit.gap_uncertainties):

        if (len(gap['ht_gap_grid']) > 1) and (gap['dt_span'] > 1e-6):
            env_lbl = 'Gap jump bound' if idx == 0 else None
            ax_vel.fill_betweenx(gap['ht_gap_grid']/1000.0, gap['vel_lo']/1000.0, gap['vel_hi']/1000.0, \
                color='tab:orange', alpha=0.35, label=env_lbl, zorder=2)

    # Mark peak dynamic pressure on the velocity and K panels
    peak_p = drag_fit.peakDynamicPressure()
    peak_ht_km = peak_p['ht']/1000.0
    peak_lbl = "Peak P_dyn: {:s} ({:.1f} km)".format(_formatPressure(peak_p['dyn_pres']), peak_ht_km)
    ax_vel.axhline(peak_ht_km, color='crimson', linestyle='--', linewidth=1.1, alpha=0.85, label=peak_lbl, \
        zorder=3)
    ax_k.axhline(peak_ht_km, color='crimson', linestyle='--', linewidth=1.1, alpha=0.85, label=peak_lbl, \
        zorder=3)

    # Mark detected sudden K changes (potential fragmentations) with their dynamic pressure
    drag_changes = drag_fit.detectDragChanges()
    k_mid_log = np.sqrt(k_lo_lim*k_hi_lim)
    for idx_ev, ev in enumerate(drag_changes):

        h_ev_km = ev['ht']/1000.0
        k_ev = float(np.clip(ev['k_at_change'], k_lo_lim, k_hi_lim))
        ev_lbl = 'K change (P_dyn)' if idx_ev == 0 else None

        ax_k.axhline(h_ev_km, color='tab:blue', linestyle=':', linewidth=1.1, alpha=0.8, zorder=3)
        ax_k.scatter([k_ev], [h_ev_km], color='tab:blue', s=24, zorder=5, label=ev_lbl)

        ev_txt = "x{:.2f} @ {:s} ({:.1f} km)".format(ev['k_ratio'], _formatPressure(ev['dyn_pres']), h_ev_km)
        if k_ev <= k_mid_log:
            xy_off, h_align, v_align = (8, 4), 'left', 'bottom'
        else:
            xy_off, h_align, v_align = (-8, -4), 'right', 'top'
        ax_k.annotate(ev_txt, xy=(k_ev, h_ev_km), xytext=xy_off, textcoords='offset points', fontsize=7, \
            ha=h_align, va=v_align, color='tab:blue', \
            bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='tab:blue', alpha=0.88))


    ### Configure panel labels and layout ###

    ax_ht.set_xlabel('Time (s)')
    ax_ht.set_ylabel('Height (km)')
    ax_ht.set_title("Trajectory height vs. time (RMS = {:.1f} m, {:.1f} ms)".format(drag_fit.res_rms_m, \
        1000.0*drag_fit.res_rms_s))
    ax_ht.grid()
    ax_ht.legend(fontsize=7)

    ax_vel.set_xlabel('Velocity (km/s)')
    ax_vel.set_ylabel('Height (km)')
    ax_vel.set_title("Velocity profile (v_init = {:.2f} km/s)".format(traj.v_init/1000.0))
    ax_vel.grid()
    ax_vel.legend(fontsize=7)

    ax_lag.set_xlabel('Lag (m)')
    ax_lag.set_ylabel('Time (s)')
    ax_lag.set_title('Lag along trajectory')
    ax_lag.invert_yaxis()
    ax_lag.grid()
    ax_lag.legend(fontsize=7)

    ax_k.set_xscale('log')
    ax_k.set_xlim(k_lo_lim, k_hi_lim)
    ax_k.set_xlabel('Ballistic coefficient K (m^2/kg)')
    ax_k.set_ylabel('Height (km)')
    ax_k.set_title('Fitted ballistic coefficient K')
    ax_k.grid(which='both', alpha=0.5)
    ax_k.legend(fontsize=7)

    plt.tight_layout()

    if save_results:
        savePlot(plt, file_name + '_drag_fit.' + traj.plot_file_type, output_dir)

    if show_plots:
        plt.show()
    elif not ret_fig:
        plt.close(fig)

    return fig



# Fraction of the points from the beginning of the meteor at which the scan of the sliding fit for the
#   initial velocity ends
V_INIT_PART_MAX = 0.8



def checkVInitPart(v_init_part):
    """ Check that the part of the meteor at which the sliding fit for the initial velocity starts is a
        fraction of the points inside the scan, and not a percentage.

    Arguments:
        v_init_part: [float] Fraction of the points from the beginning of the meteor at which the sliding
            fit starts.
    """

    # Raise an error if the fraction is not positive or the scan up to V_INIT_PART_MAX would be empty
    if not (0 < v_init_part < V_INIT_PART_MAX):
        raise ValueError("v_init_part (-p/--velpart) = {} is outside the valid range. It is a fraction " \
            "of the points between 0 and {:.1f} (exclusive), not a percentage, e.g. 0.4 and not 40.".format(\
            v_init_part, V_INIT_PART_MAX))



class Trajectory(object):
    """ Meteor trajectory solver designed at the University of Western Ontario.

    The solver makes a first estimate using the Ceplecha (1987) plane intersection approach, then refines the 
    solution by minimizing the angles between the observed lines of sight and the radiant line. The best
    solution is found by adding noise to original measurements and doing Monte Carlo runs to find the 
    trajectory whose decelerations and velocity profiles match the best, as seen from individual stations.
    The initial velocity is estimated from time vs. length by iteratively fitting a line to it and choosing
    the solution with the lowest standard deviation, which should correspond to the part of the trajectory 
    before the meteor started to decelerate.
    """


    @property
    def log(self):
        """ The logger this trajectory writes to, resolved from its name.

        A logger is not picklable, deep-copyable or JSON-serialisable, and a Trajectory is all three,
        so only the name is stored on the instance. Trajectories restored from pickles written before
        the logger existed have no name either, and fall back to this module's logger.

        Return:
            [logging.Logger] The logger to use.
        """

        return logging.getLogger(getattr(self, "logger_name", None) or log.name)



    def __init__(self, jdt_ref, output_dir='.', max_toffset=None, meastype=4, verbose=True, v_init_part=None,\
        v_init_ht=None, estimate_timing_vel=True, monte_carlo=True, mc_runs=None, mc_pick_multiplier=1, \
        mc_noise_std=1.0, geometric_uncert=False, filter_picks=True, calc_orbit=True, show_plots=True, \
        show_jacchia=False, save_results=True, gravity_correction=True, gravity_factor=1.0, \
        plot_all_spatial_residuals=False, plot_file_type='png', traj_id=None, reject_n_sigma_outliers=3, 
        mc_cores=None, fixed_times=None, mc_runs_max=None, enable_OSM_plot=False, los_restarts=0, \
        save_kml=False, kml_measured=False, air_rotation=True, drag_fit_timing=True, \
        pre_atm_correction=True, drag_max_iter=DRAG_TRAJ_MAX_ITER, drag_dt_tol=DRAG_TRAJ_DT_TOL, \
        drag_penalty=1.0, drag_gap_penalty=1.0, drag_n_knots=None, drag_max_k0=DRAG_TRAJ_MAX_K0, \
        drag_initial_velocity_method='early_decel_from_late_drag', los_fit='huber', l_bfgs_b_cutoff=5, \
        parentlogger=None, meteor_refraction=True, flare_knots=True):
        """ Init the Ceplecha trajectory solver.

        Arguments:
            jdt_ref: [float] reference Julian date for the measurements. All provided times should be given
                relative to this number. This is user selectable and can be the time of the first camera, or 
                the first measurement, or some average time for the meteor, but should be close to the time of 
                the meteor. This same reference date/time will be used on all camera measurements for the 
                purposes of computing local sidereal time and making geocentric coordinate transformations, 
                thus it is good that this time corresponds to the beginning of the meteor.

        Keyword arguments:
            output_dir: [str] Path to the output directory where the Trajectory report and 'pickled' object
                will be stored.
            max_toffset: [float] Maximum allowed time offset between cameras in seconds (default 5 seconds).
            meastype: [float] Flag indicating the type of angle measurements the user is providing for meas1 
                and meas2 below. The following are all in radians:
                        1 = Right Ascension for meas1, declination for meas2, NOTE: epoch of date, NOT J2000!
                        2 = Azimuth +east of due north for meas1, Elevation angle above the horizon for meas2
                        3 = Azimuth +west of due south for meas1, Zenith angle for meas2
                        4 = Azimuth +north of due east for meas1, Zenith angle for meas2
            verbose: [bool] Print out the results and status messages, True by default.
            v_init_part: [float] Fraction of the points from the beginning of the meteor (between 0 and 0.8,
                not a percentage) at which the sliding fit for the automated initial velocity estimation
                starts, the fit is then scanned up to 0.8 of the points. Only used by the legacy solver
                (drag_fit_timing=False). A ValueError is raised for a value outside the range. None by
                default, in which case 0.25 is used, but for noisier data this might be bumped up to 0.5.
            v_init_ht: [float] If given, the initial velocity will be estimated as the average velocity
                above the given height in kilometers using data from all stations. None by default, in which
                case the initial velocity will be estimated using the automated sliding fit.
            estimate_timing_vel: [bool/str] Try to estimate the difference in timing and velocity. True by  
                default. A string with the list of fixed time offsets can also be given, e.g. 
                "CA001A":0.42,"CA0005":-0.3.
            monte_carlo: [bool] Runs Monte Carlo estimation of uncertainties. True by default.
            mc_runs: [int] Number of Monte Carlo runs. The default value is the number of observed points.
            mc_pick_multiplier: [int] Number of MC samples that will be taken for every point. 1 by default.
            mc_noise_std: [float] Number of standard deviations of measurement noise to add during Monte
                Carlo estimation.
            geometric_uncert: [bool] If True, all MC runs will be taken to estimate the uncertainty, not just
                the ones with the better cost function value than the pure geometric solution. Use this when
                the lag is not reliable. False by default.
            filter_picks: [bool] If True (default), picks which deviate more than 3 sigma in angular residuals
                will be removed, and the trajectory will be recalculated.
            calc_orbit: [bool] If True, the orbit is calculates as well. True by default
            show_plots: [bool] Show plots of residuals, velocity, lag, meteor position. True by default.
            show_jacchia: [bool] Show the Jacchia fit on the plot with meteor dynamics. False by default.
            save_results: [bool] Save results of trajectory estimation to disk. True by default.
            gravity_correction: [bool] Apply the gravity drop when estimating trajectories. True by default.
            gravity_factor: [float] Gravity correction factor. 1.0 by default (full correction).
                Can be between 0 - 1. Lower values used for lift compensation.
            plot_all_spatial_residuals: [bool] Plot all spatial residuals on one plot (one vs. time, and
                the other vs. length). False by default.
            plot_file_type: [str] File extension of the plot image. 'png' by default, can be 'pdf', 'eps', ...
            traj_id: [str] Trajectory solution identifier. None by default.
            reject_n_sigma_outliers: [float] Reject angular outliers whose residual is above the mean plus n
                times the RMS of the residuals of the used picks. This value is 3 (sigma) by default.
            mc_cores: [int] Number of CPU cores to use for Monte Carlo parallel processing. None by default,
                which means that all cores will be used.
            fixed_times: [dict] Dictionary of fixed times for each station. None by default, meaning that
                all stations will be estimated. Only used if estimate_timing_vel is True.
            mc_runs_max: [int] Maximum number of Monte Carlo runs. None by default, which will limit the runs
                to 10x req_num.
            enable_OSM_plot: [bool] plot the ground track using OS maps as well as the default 
            los_restarts: [int] Number of times the Nelder-Mead minimization of the line-of-sight fit is
                restarted from its own solution. 0 by default. The fit mixes meters with the components of a
                unit vector, so the simplex can stall short of the minimum by up to a few arcseconds. One
                restart brings it closer, at about 40% more CPU time per solution, but it does not change the
                error against the truth, which the noise sets. Only use it when the last fraction of an
                arcsecond matters, e.g. when comparing solutions of the same event.
            save_kml: [bool] Save a 3D KML of the solution with the original picks (*_3D.kml) with the
                trajectory of the drag fit, see Utils.TrajectoryKML.trajectoryToKML(). False by default.
            kml_measured: [bool] Add the projected points, lines of sight and residuals of the measurements to
                the 3D KML. False by default.
            air_rotation: [bool] Take the drag against the air, which rotates with the Earth, into account in
                the gravity drop across the path (see gravityDropTable). True by default. If False, the air
                is at rest in ECI.
            drag_fit_timing: [bool or str] Couple the line-of-sight solver with the physical drag fit to
                estimate station timing offsets and initial velocity (handles zero-overlap stations and
                unobserved gaps). True by default. Set False to use the legacy pairwise overlap timing solver.
                Set 'auto' to use the drag fit only when the meteor has an unobserved gap, a shallow entry
                angle, or is long and deep, see dragFitNeeded().
            pre_atm_correction: [bool] Apply the gated pre-atmospheric air-column drag velocity correction to
                v_inf when computing the orbit. True by default.
            drag_max_iter: [int] Maximum coupled LoS and drag-timing iterations. DRAG_TRAJ_MAX_ITER by
                default.
            drag_dt_tol: [float] Timing convergence tolerance between coupled passes (s). DRAG_TRAJ_DT_TOL
                by default.
            drag_penalty: [float] Regularization weight on ln K growth in DragTimingFit. 1.0 by default.
            drag_gap_penalty: [float] Relative penalty multiplier on gap ramps in DragTimingFit. 1.0 by
                default.
            drag_n_knots: [int] Target number of observed ln K segments in DragTimingFit. None by default.
            drag_max_k0: [float] Upper bound on initial ballistic coefficient K_0 (m^2/kg), or None.
                DRAG_TRAJ_MAX_K0 by default.
            drag_initial_velocity_method: [str] How the drag-coupled solver handles deceleration in the early
                part of the meteor when estimating initial velocity. 'early_decel_from_late_drag' by default.
                Allowed values:
                - 'full_drag_fit': Fit full monotonic atmospheric drag K(L) from the very first observed
                  point. Best for fireballs, deeply penetrating meteors, shallow entry angles (<= 10 deg), and
                  trajectories with unobserved gaps. Automatically used whenever dragFitNeeded() triggers,
                  and when it follows the measurements significantly better than the fit with zero early drag,
                  with K at the first point of at most DRAG_LATE_K_MAX.
                - 'constant_early_velocity': Fit with zero drag (K = 0) over the first 40% of the track and
                  free monotonic drag afterward, with no early-deceleration correction. Simplest option,
                  equivalent to a constant-speed initial segment inside the coupled drag solver.
                - 'early_decel_from_late_drag': Fit with zero drag over the first 40% for stability (prevents
                  noise from inflating K_0), then reconstruct the speed at the beginning using the early
                  deceleration estimated from the meteor's own late-track drag (K at 80% length, capped).
                  Does not use photometry. Recommended default for faint meteors without trusted photometry
                  (e.g. GMN).
                - 'early_decel_from_photometric_mass': Same stable zero-early-drag fit over the first 40%,
                  then reconstruct the speed at the beginning using the single-body ballistic coefficient
                  derived from the meteoroid's photometric mass (falls back to 'early_decel_from_late_drag'
                  if magnitudes are unavailable). Recommended for faint meteors with well-calibrated
                  photometry (e.g. EMCCD, CAMO).
            los_fit: [str] Cost function of the line-of-sight fit. 'huber' (default) seeds the line with a
                smooth-L1 pass on signed across-track angles and refits with a Huber loss scaled to
                LOS_HUBER_K times the MAD residual standard deviation, returning the formal M-estimator
                sandwich covariance (see leastSquaresLine and losFormalUncertainty). 'least_squares' fits
                signed angles by linear least squares. 'angles' minimizes the weighted sum of absolute angles
                with Nelder-Mead (see nelderMeadLine).
            l_bfgs_b_cutoff: [int] Number of stations from which the legacy timing fit uses the L-BFGS-B
                method. 5 by default.
            parentlogger: [logging.Logger] Logger of the caller to log to. None by default, in which case
                this module's logger is used with a single stdout handler attached once. Only the logger name
                is stored on the instance (resolved via the self.log property) so the logger itself stays out
                of the instance dictionary for JSON serialization and deep copying, and without rebinding the
                module global.
            meteor_refraction: [bool] Raise the measurements, which had the refraction of a star removed, to
                the refraction of a meteor at its distance, which the first line of the least squares
                line-of-sight fit gives (see meteorRefraction). The astrometry of a star-calibrated camera
                removes the refraction of a star from every measurement, by a refraction model or because a
                plate fitted to the stars without one absorbs it, so every station is corrected. The scale
                of Bennett's formula is the one the ECSV file gives (ObservedPoints.refraction_scale,
                CroatianMeteorNetwork/RMS#1239), otherwise the one of the air density at the station's
                height. Not done by the 'angles' fit. True by default.
            flare_knots: [bool] Let the ballistic coefficient of the drag-coupled fit jump at the flares
                given to infillTrajectory() (flare_times), with a knot of ln K at each one. The knots are
                dropped with a warning if the fit with them fails, ends with a higher cost than the fit
                without them, or moves the initial velocity by more than its standard deviation. True by
                default.

        """

        # Store only the logger name, using the caller's logger if given or this module's logger otherwise
        if parentlogger:
            self.logger_name = parentlogger.name

        else:
            self.logger_name = log.name

            # Attach a single console handler when logging with this module's logger
            if not log.handlers:
                console_handler = logging.StreamHandler(sys.stdout)
                log_formatter = logging.Formatter()
                console_handler.setFormatter(log_formatter)
                log.addHandler(console_handler)
                log.setLevel(logging.INFO)

        # All time data must be given relative to this Julian date
        self.jdt_ref = jdt_ref

        # Measurement type
        self.meastype = meastype

        # Directory where the trajectory estimation results will be saved
        self.output_dir = output_dir

        # Maximum time offset between cameras
        if max_toffset is None:
            max_toffset = 5.0
        self.max_toffset = max_toffset

        # If verbose True, results and status messages will be printed out, otherwise they will be suppressed
        self.verbose = verbose

        # Fixed part from the beginning of the meteor on which the initial velocity estimation using the 
        #   sliding fit will start
        if v_init_part is None:
            v_init_part = 0.25

        # Make sure the part is a fraction inside the scan, not a percentage
        checkVInitPart(v_init_part)
        self.v_init_part = v_init_part

        # (Optional) Height in kilometers above which points will be taken for estimating the initial
        #   velocity (linear fit)
        self.v_init_ht = v_init_ht

        # Estimating the difference in timing between stations, and the initial velocity if this flag is True
        self.fixed_time_offsets = {}
        self.fixed_time_offsets_copy = {}
        if isinstance(estimate_timing_vel, str):

            # If a list of fixed timing offsets was given, parse it into a dictionary
            for entry in estimate_timing_vel.split(','):
                station, offset = entry.split(":")
                self.fixed_time_offsets[station] = float(offset)
                self.fixed_time_offsets_copy[station] = float(offset)

            self.log.info("Fixed timing given: {}".format(self.fixed_time_offsets))

            self.estimate_timing_vel = False

        elif isinstance(estimate_timing_vel, bool):
            self.estimate_timing_vel = estimate_timing_vel
        else:
            self.estimate_timing_vel = True

        # Threshold for switching from SLSQP/TNC/None to L-BFGS-B for timing optimisations
        self.l_bfgs_b_cutoff = l_bfgs_b_cutoff

        # Extract the fixed times from the fixed time offsets
        self.fixed_times = fixed_times
        if isinstance(estimate_timing_vel, bool) and isinstance(self.fixed_times, str):

            if estimate_timing_vel:

                self.fixed_time_offsets = {}
                self.fixed_time_offsets_copy = {}

                for entry in self.fixed_times.split(','):
                    station, offset = entry.split(":")
                    self.fixed_time_offsets[station] = float(offset)
                    self.fixed_time_offsets_copy[station] = float(offset)


        # Running Monte Carlo simulations to estimate uncertainties
        self.monte_carlo = monte_carlo

        # Number of Monte Carlo runs
        self.mc_runs = mc_runs

        # Maximum number of Monte Carlo runs, in case the MC runs have to be repeated many times
        self.mc_runs_max = mc_runs_max
    
        # Number of MC samples that will be taken for every point
        self.mc_pick_multiplier = mc_pick_multiplier

        # Standard deviatons of measurement noise to add during Monte Carlo runs
        self.mc_noise_std = mc_noise_std

        # Enable OSM plot if required
        self.enable_OSM_plot = enable_OSM_plot         

        # Number of restarts of the line-of-sight minimization
        self.los_restarts = los_restarts

        # Cost function of the line-of-sight fit
        self.los_fit = los_fit

        # Correct the measurements once for the refraction of a meteor at its distance
        self.meteor_refraction = meteor_refraction

        # Version of the solver, and the git commit of WMPL and whether it had local changes, of the code
        #   which computed the solution, set by run()
        self.solver_version = None
        self.wmpl_commit = None
        self.wmpl_modified = None

        # If True, pure geometric uncertainties will be computed and culling of solutions based on cost
        #   function value will not be done
        self.geometric_uncert = geometric_uncert

        # Filter bad picks (ones that deviate more than 3 sigma in angular residuals) if this flag is True
        self.filter_picks = filter_picks

        # Calculate orbit if True
        self.calc_orbit = calc_orbit

        # If True, plots will be shown on screen when the trajectory estimation is done
        self.show_plots = show_plots

        # Show Jacchia fit on dynamics plots
        self.show_jacchia = show_jacchia

        # Save results to disk if true
        self.save_results = save_results

        # Save a 3D KML with the results, optionally with the measurements
        self.save_kml = save_kml
        self.kml_measured = kml_measured

        # Apply the correction for gravity when estimating the trajectory
        self.gravity_correction = gravity_correction

        # Take the drag against the rotating air into account in the gravity drop
        self.air_rotation = air_rotation

        if drag_initial_velocity_method not in DRAG_INITIAL_VELOCITY_METHODS:
            raise ValueError("Unknown drag_initial_velocity_method={!r}; expected one of {}".format( \
                drag_initial_velocity_method, DRAG_INITIAL_VELOCITY_METHODS))

        # Drag-coupled timing and pre-atmospheric air-column correction settings
        self.drag_fit_auto = (drag_fit_timing == 'auto')
        self.drag_fit_timing = True if self.drag_fit_auto else bool(drag_fit_timing)
        self.drag_initial_velocity_method = drag_initial_velocity_method
        self.drag_initial_velocity_method_used = None
        self.drag_k_early = None
        self.drag_dv_early = 0.0
        self.pre_atm_correction = pre_atm_correction
        self.drag_max_iter = drag_max_iter
        self.drag_dt_tol = drag_dt_tol
        self.drag_penalty = drag_penalty
        self.drag_gap_penalty = drag_gap_penalty
        self.drag_n_knots = drag_n_knots
        self.drag_max_k0 = drag_max_k0
        self.drag_timing_fit = None
        self.pre_atm_info = None
        self.dv_pre_atm = 0.0

        # Knots of K at the flares, and their comparison with the fit without them
        self.flare_knots = flare_knots
        self.flare_knot_info = None

        # Gravity correction factor, limit to 0 - 1
        self.gravity_factor = gravity_factor

        if self.gravity_factor < 0:
            self.gravity_factor = 0
        elif self.gravity_factor > 1:
            self.gravity_factor = 1

        # Plot all spatial residuals on one plot
        self.plot_all_spatial_residuals = plot_all_spatial_residuals

        # Image file type for the plot
        self.plot_file_type = plot_file_type

        # Trajectory solution identifier
        self.traj_id = str(traj_id)

        # n sigma outlier rejection
        self.reject_n_sigma_outliers = reject_n_sigma_outliers

        # Number of CPU cores to be used for MC
        self.mc_cores = mc_cores

        ######################################################################################################


        # Construct a file name for this event
        self.generateFileName()

        # Counts from how many observations are given from the beginning (start from 1)
        # NOTE: This should not the used as the number of observations, use len(traj.observations) instead!
        self.meas_count = 1

        # List of observations
        self.observations = []

        # Minimization status - if True if LoS angle minimization is successful, False otherwise
        self.los_mini_status = False

        # Index of the station with the reference time
        self.t_ref_station = 0

        # Final estimate of timing offsets between stations
        self.time_diffs_final = None

        # List of plane intersections
        self.intersection_list = None

        # Coordinates of the first point
        self.rbeg_lat = None
        self.rbeg_lon = None
        self.rbeg_ele = None
        self.rbeg_ele_wgs84 = None
        self.rbeg_jd = None

        # Coordinates of the end point
        self.rend_lat = None
        self.rend_lon = None
        self.rend_ele = None
        self.rend_ele_wgs84 = None
        self.rend_jd = None

        # Coordinates of the lowest point (used for grazers)
        self.htmin_lat = None
        self.htmin_lon = None
        self.htmin_ele = None
        self.htmin_ele_wgs84 = None
        self.htmin_jd = None


        # Intersecting planes state vector
        self.state_vect = None

        # Angles (radians) between the trajectory and the station, looking from the state vector determined
        #   by intersecting planes
        self.incident_angles = []

        # Initial state vector (minimization)
        self.state_vect_mini = None

        # Radiant in ECI and equatorial coordinates (minimization)
        self.radiant_eci_mini = None
        self.radiant_eq_mini = None

        # Calculated initial velocity
        self.v_init = None

        # V0z (vertical component of the initial velocity)
        self.v0z = None

        # Distance of the beginning of the meteor from the centre of the Earth, fixed for the gravity pass of
        #   the line-of-sight fit (see gravityDropReference)
        self.gravity_r0 = None

        # Time from which the gravity drop is computed (s), see dropTimeOrigin
        self.gravity_t0 = None

        # Speeds of the meteor against time from the pass before the gravity pass, with which the gravity drop
        #   is computed across the path and slowed by the drag: times, as the times of the observations (s),
        #   and speeds (m/s)
        self.gravity_vel = None

        # Calculated average velocity
        self.v_avg = None

        # Status of timing minimization
        self.timing_minimization_successful = False

        # Fit to the best portion of time vs. length
        self.velocity_fit = None

        # Jacchia fit parameters for all observations combined
        self.jacchia_fit = None

        # Cost function value of the time vs. state vector distance fit
        self.timing_res = None

        # Standard deviation of all time differences between individual stations
        self.timing_stddev = -1.0

        # Average position of the meteor
        self.state_vect_avg = None

        # Average JD of the meteor
        self.jd_avg = None

        # Orbit object which contains orbital parameters
        self.orbit = None

        # Uncertainties calculated using Monte Carlo
        self.uncertainties = None
        self.uncertanties = self.uncertainties

        # Orbital covariance matrix (angles in degrees)
        self.orbit_cov = None

        # Initial state vector covariance matrix
        self.state_vect_cov = None

        # Flag to indicate whether only phase 1 solving has been run
        # default False to handle existing trajectory data
        self.phase_1_only = False


    def generateFileName(self):
        """ Generate a file name for saving results using the reference julian date. """

        self.file_name = jd2Date(self.jdt_ref, dt_obj=True).strftime('%Y%m%d_%H%M%S')


    def infillTrajectory(self, meas1, meas2, time_data, lat, lon, ele, station_id=None, excluded_time=None,
        ignore_list=None, magnitudes=None, fov_beg=None, fov_end=None, obs_id=None, comment='', ignore_station=False,
        radec_jd=None, flare_times=None):
        """ Initialize a set of measurements for a given station. 
    
        Arguments:
            meas1: [list or ndarray] First measurement array (azimuth or R.A., depending on meastype, see 
                meastype documentation for more information). Measurements should be given in radians.
            meas2: [list or ndarray] Second measurement array (altitude, zenith angle or declination, 
                depending on meastype, see meastype documentation for more information), in radians.
            time_data: [list or ndarray] Time in seconds from the reference Julian date.
            lat: [float] WGS84 latitude +N of station in radians.
            lon: [float] WGS84 longitude +E of station in radians.
            ele: [float] EGS96 geoidal elevation of station in meters (not the height above the WGS84 
                ellipsoid!).

        Keyword arguments:
            station_id: [str] Identification of the station. None by default.
            excluded_time: [list] A range of minimum and maximum observation time which should be excluded 
                from the optimization because the measurements are missing in that portion of the time.
            ignore_list: [list or ndarray] A list of 0s and 1s which should be of the equal length as 
                the input data. If a particular data point is to be ignored, number 1 should be put,
                otherwise (if the point should be used) 0 should be used. E.g. the this should could look
                like this: [0, 0, 0, 1, 1, 0, 0], which would mean that the fourth and the fifth points
                will be ignored in trajectory estimation.
            magnitudes: [list] A list of apparent magnitudes of the meteor. None by default.
            fov_beg: [bool] True if the meteor began inside the FOV, False otherwise. None by default.
            fov_end: [bool] True if the meteor ended inside the FOV, False otherwise. None by default.
            obs_id: [int] Unique ID of the observation. This is to differentiate different observations from
                the same station.
            comment: [str] A comment about the observations. May be used to store RMS FF file number on which
                the meteor was observed.
            radec_jd: [ndarray] Julian date at which each R.A./Dec. was computed, when meastype is 1. See
                ObservedPoints. None by default (all at jdt_ref, the CAMS convention).
            flare_times: [list] Times of the flares the station saw (s), in the time of time_data, e.g. the
                first point of each flare. The drag-coupled fit gets a knot of ln K at the position on the
                trajectory of each one (see flareKnotLengths()), unless flare_knots is False. Flares before
                the first used point of the station, after the last one or with too few points after them to
                measure K are ignored. None by default.
        Return:
            None
        """

        # If station ID was not given, assign it a name
        if station_id is None:
            station_id = self.meas_count

        # If the station id already exists, add a suffix _2, _3, etc.
        if str(station_id) in [str(x.station_id) for x in self.observations]:

            # Find if there are already stations with suffixes
            suffixes = []
            for obs in self.observations:
                if obs.station_id.startswith(str(station_id) + '_'):
                    suffixes.append(int(obs.station_id.split('_')[-1]))

            # If there are no suffixes, add _2
            if len(suffixes) == 0:
                station_id = str(station_id) + '_2'

            # If there are suffixes, add the next one
            else:
                station_id = str(station_id) + '_' + str(np.max(suffixes) + 1)


        # If obs_id was not given, assign it
        if obs_id is None:
            obs_id = self.meas_count


        # Convert measurement lists to numpy arrays
        meas1 = np.array(meas1)
        meas2 = np.array(meas2)
        time_data = np.array(time_data)

        # Place the flares among the points of the station, so they follow the time offsets of its points
        flare_index = None
        if flare_times is not None:
            flare_times = np.atleast_1d(np.array(flare_times, dtype=np.float64))
            flare_times = flare_times[(flare_times >= np.min(time_data)) & (flare_times <= np.max(time_data))]
            flare_index = np.interp(flare_times, time_data, np.arange(len(time_data)))

        # Add a fixed offset to time data if given
        if str(station_id) in self.fixed_time_offsets:
            time_data += self.fixed_time_offsets[str(station_id)]

            # Make a copy of the fixed offset values for output display purposes.
            self.fixed_time_offsets_copy[str(station_id)] = self.fixed_time_offsets[str(station_id)]

            # set the original value to zero as it has already been applied.
            self.fixed_time_offsets[str(station_id)] = 0

        # Skip the observation if all points were ignored
        if ignore_list is not None:
            if np.all(ignore_list):
                self.log.info('All points from station {} are ignored, not using this station in the ' \
                    'solution!'.format(station_id))


        # Init a new structure which will contain the observed data from the given site
        obs = ObservedPoints(self.jdt_ref, meas1, meas2, time_data, lat, lon, ele, station_id=station_id, 
            meastype=self.meastype, excluded_time=excluded_time, ignore_list=ignore_list, ignore_station=ignore_station, 
            magnitudes=magnitudes, fov_beg=fov_beg, fov_end=fov_end, obs_id=obs_id, comment=comment,
            radec_jd=radec_jd)
        obs.flare_index = flare_index
            
        # Add observations to the total observations list
        self.observations.append(obs)

        self.meas_count += 1


    def infillWithObs(self, obs, meastype=None):
        """ Infill the trajectory with already initialized ObservedPoints object. 
    
        Arguments:
            obs: [ObservedPoints] Instance of ObservedPoints.

        Keyword arguments:
            meastype: [int] Measurement type. If not given, it will be read from the trajectory object. Only
                then are the times at which the R.A./Dec. were computed (radec_jd) kept, as obs.ra_data is
                recomputed at jdt_ref.
        """

        # Only the original measurements carry the times their R.A./Dec. were computed at
        radec_jd = None

        if meastype is None:
            meas1 = obs.meas1
            meas2 = obs.meas2

            # Observations pickled before radec_jd existed were all computed at jdt_ref
            radec_jd = getattr(obs, 'radec_jd', None)


        # If inputs were RA and Dec
        elif meastype == 1:
            meas1 = obs.ra_data
            meas2 = obs.dec_data

        # If inputs were azimuth +east of due north, and elevation angle
        elif meastype == 2:
            meas1 = obs.azim_data
            meas2 = obs.elev_data


        # If inputs were azimuth +west of due south, and zenith angle
        elif meastype == 3:

            meas1 = (obs.azim_data + np.pi)%(2*np.pi)
            meas2 = np.pi/2.0 - obs.elev_data

        # If input were azimuth +north of due east, and zenith angle
        elif meastype == 4:

            meas1 = (np.pi/2.0 - obs.azim_data)%(2*np.pi)
            meas2 = np.pi/2.0 - obs.elev_data


        ### PRESERVE COMPATIBILITY WITH OLD obs OBJECTS ###

        # Check if the observation had any excluded points
        if hasattr(obs, 'excluded_time'):
            excluded_time = obs.excluded_time
        else:
            excluded_time = None

        # Check if it has the ignore list argument
        if hasattr(obs, 'ignore_list'):
            ignore_list = obs.ignore_list

            # If the ignore list difference in length from time data, reinit
            if len(ignore_list) != len(obs.time_data):
                ignore_list = np.zeros(len(obs.time_data), dtype=np.uint8)

        else:
            ignore_list = np.zeros(len(obs.time_data), dtype=np.uint8)

        # Check for apparent magnitudes
        if hasattr(obs, 'magnitudes'):
            magnitudes = obs.magnitudes

        else:
            magnitudes = None

        # Check if the observation object has FOV beg/end flags
        if not hasattr(obs, 'fov_beg'):
            obs.fov_beg = None
        if not hasattr(obs, 'fov_end'):
            obs.fov_end = None

        # Check if the observation object has obs_id argument
        if not hasattr(obs, 'obs_id'):
            obs.obs_id = None

        # Check if the observation object as the comment entry
        if not hasattr(obs, 'comment'):
            obs.comment = ''

        ### ###


        self.infillTrajectory(meas1, meas2, obs.time_data, obs.lat, obs.lon, obs.ele, \
            station_id=obs.station_id, excluded_time=excluded_time, ignore_list=ignore_list, \
            magnitudes=magnitudes, fov_beg=obs.fov_beg, fov_end=obs.fov_end, obs_id=obs.obs_id, \
            comment=obs.comment, ignore_station=obs.ignore_station, radec_jd=radec_jd)

        # Keep the refraction scale of the station's file, and whether the measurements were already corrected
        #   for the refraction of the meteor
        self.observations[-1].refraction_scale = getattr(obs, 'refraction_scale', None)
        self.observations[-1].meteor_refraction_applied = getattr(obs, 'meteor_refraction_applied', False)

        # Keep the error of the astrometric calibration
        self.observations[-1].calib_error = getattr(obs, 'calib_error', None)

        # Keep the flares, which are placed among the points of the observation
        self.observations[-1].flare_index = getattr(obs, 'flare_index', None)



    def calcAllResiduals(self, state_vect, radiant_eci, observations):
        """ Calculate horizontal and vertical residuals for all observed points. 
            
            The residuals are calculated from the closest point on the line of sight to the point of the 
            radiant line.

        Arguments:
            state_vect: [ndarray] (x, y, z) ECI coordinates of the initial state vector (meters).
            radiant_eci: [ndarray] (x, y, z) components of the unit radiant direction vector.
            observations: [list] A list of ObservationPoints objects which hold measurements from individual
                stations.

        """

        # The same beginning point for the gravity drop as the line-of-sight fit
        _, r0 = gravityDropReference(observations, state_vect, radiant_eci, v_init=self.v_init)

        # Go though observations from all stations
        for obs in observations:

            # Init empty lists for residuals
            obs.h_residuals = []
            obs.v_residuals = []

            # Compute the drop across the path at the times of the points, from the same origin as the
            #   line-of-sight fit, if the speeds are known
            drops = self.dropAcrossPath(observations, obs, state_vect, radiant_eci, \
                dropTimeOrigin(observations)) if self.gravity_correction else None

            # Go through all individual position measurement from each site
            for i, (t, jd, stat, meas) in enumerate(zip(obs.time_data, obs.JD_data, obs.stat_eci_los, \
                obs.meas_eci_los)):

                # Calculate horizontal and vertical residuals
                hres, vres = calcSpatialResidual(self.jdt_ref, jd, state_vect, radiant_eci, stat, meas, \
                    gravity=self.gravity_correction, gravity_factor=self.gravity_factor, v0z=self.v0z, \
                    r0=r0, drop=(drops[i] if drops is not None else None))

                # Add residuals to the residual list
                obs.h_residuals.append(hres)
                obs.v_residuals.append(vres)

            # Convert residual lists to numpy arrays
            obs.h_residuals = np.array(obs.h_residuals)
            obs.v_residuals = np.array(obs.v_residuals)

            # Calculate RMSD of both residuals
            obs.h_res_rms = RMSD(obs.h_residuals[obs.ignore_list == 0])
            obs.v_res_rms = RMSD(obs.v_residuals[obs.ignore_list == 0])


            # Calculate the angular residuals from the radiant line, with the gravity drop taken care of
            obs.ang_res = angleBetweenSphericalCoords(obs.elev_data, obs.azim_data, obs.model_elev, \
                obs.model_azim)


            # Calculate the standard deviation of angular residuals in radians, taking the ignored points into
            #   account
            if not obs.ignore_station:
                obs.ang_res_std = RMSD(obs.ang_res[obs.ignore_list == 0])

            else:
                # Compute RMSD for all points if the station is ignored
                obs.ang_res_std = RMSD(obs.ang_res)



    def calcVelocity(self, state_vect, radiant_eci, observations, weights, calc_res=False, gravity=False, \
        calc_lengths=True):
        """ Calculates point to point velocity for the given solution, as well as the average velocity 
            including all previous points up to the given point.


        Arguments:
            state_vect: [ndarray] (x, y, z) ECI coordinates of the initial state vector (meters).
            radiant_eci: [ndarray] (x, y, z) components of the unit radiant direction vector.
            observations: [list] A list of ObservationPoints objects which hold measurements from individual
                stations.
            weights: [list] A list of statistical weights for every station.

        Keyword arguments:
            calc_res: [bool] If True, the cost of lag residuals will be calculated. The timing offsets first 
                need to be calculated for this to work.
            gravity: [bool] Find the points on the gravity-dropped trajectory, as the line-of-sight fit does
                when it applies the drop. False by default.
            calc_lengths: [bool] Compute the lengths along the trail. If False, the lengths of the previous
                call are kept, e.g. the ones the velocity and the timing offsets were fitted to. True by
                default.

        """

        # Same reference time and beginning point as the line-of-sight fit
        t0 = dropTimeOrigin(observations)
        if gravity:
            r0 = self.gravity_r0
            if r0 is None:
                _, r0 = gravityDropReference(observations, state_vect, radiant_eci, v_init=self.v_init)

        # Go through observations from all stations
        for obs in observations:

            # Compute the lengths along the trail, unless the ones from the previous call are kept
            if calc_lengths:

                # List of distances from the first trajectory point on the radiant line
                first_pt_distances = []

                # List of distances from the state vector
                state_vect_dist = []

                # Compute the drop across the path at the times of the points, if the speeds are known
                drops = self.dropAcrossPath(observations, obs, state_vect, radiant_eci, t0) \
                    if gravity else None

                # Go through all individual position measurement from each site
                for i, (t, stat, meas) in enumerate(zip(obs.time_data, obs.stat_eci_los, obs.meas_eci_los)):

                    # Calculate closest points of approach (observed line of sight to radiant line)
                    obs_cpa, rad_cpa, d = findClosestPoints(stat, meas, state_vect, radiant_eci)

                    # Find the point on the gravity-dropped trajectory the same way as the line-of-sight fit,
                    #   and move the projected point along the radiant line by the same length
                    if gravity:

                        v0z = self.v0z
                        if v0z is None:
                            v0z = 0.0

                        if drops is not None:
                            rad_cpa_grav = rad_cpa + drops[i]
                        else:
                            rad_cpa_grav = applyGravityDrop(rad_cpa, t - t0, r0, self.gravity_factor, v0z)
                        _, rad_cpa_dropped, _ = findClosestPoints(stat, meas, rad_cpa_grav, radiant_eci)
                        rad_cpa = rad_cpa + rad_cpa_dropped - rad_cpa_grav

                    # Take the position of the first point as the reference point
                    if i == 0:
                        ref_point = np.copy(rad_cpa)

                    # Calculate the distance from the first observed point to the projected point on the
                    #   radiant line, negative for a point before the first point
                    dist = np.dot(ref_point - rad_cpa, radiant_eci)
                
                    first_pt_distances.append(dist)

                    # Distance from the state vector to the projected point on the radiant line, negative for
                    #   a point before the state vector
                    state_vect_dist.append(np.dot(state_vect - rad_cpa, radiant_eci))


                # Convert the distances (length along the trail) into a numpy array
                obs.length = np.array(first_pt_distances)
                obs.state_vect_dist = np.array(state_vect_dist)


            ### Calculate average velocity including all points up to the given point ###

            # Fit the line through all points up to every point, but at least through the first 4 points
            last_ind = np.minimum(np.maximum(np.arange(len(obs.time_data)), 3), len(obs.time_data) - 1)

            # Take the finite times and lengths, relative to the first finite point
            good = np.isfinite(obs.time_data) & np.isfinite(obs.length)
            time_rel = np.zeros(len(obs.time_data))
            len_rel = np.zeros(len(obs.time_data))
            if np.any(good):
                time_rel[good] = obs.time_data[good] - obs.time_data[good][0]
                len_rel[good] = obs.length[good] - obs.length[good][0]

            # Compute the least squares slopes of the lines from the cumulative sums
            n_sum = np.cumsum(good)[last_ind]
            t_sum = np.cumsum(time_rel)[last_ind]
            l_sum = np.cumsum(len_rel)[last_ind]
            tt_sum = np.cumsum(time_rel**2)[last_ind]
            tl_sum = np.cumsum(time_rel*len_rel)[last_ind]
            denom = n_sum*tt_sum - t_sum**2

            # If there are no good points to estimate the velocity on, use NaN
            with np.errstate(divide='ignore', invalid='ignore'):
                obs.velocities_prev_point = np.where((n_sum > 1) & (denom > 0), \
                    (n_sum*tl_sum - t_sum*l_sum)/denom, np.nan)


            ### ###

            ### Length vs. time

            # plt.plot(obs.state_vect_dist, obs.time_data, marker='x', label=str(obs.station_id), zorder=3)

            ##########

            ### Calculate point to point velocities ###

            # Shift the radiant distances one element down (for difference calculation)
            dists_shifted = np.r_[0, obs.length][:-1]

            # Calculate distance differences from point to point (first is always 0)
            dists_diffs = obs.length - dists_shifted

            # Shift the time one element down (for difference calculation)
            time_shifted = np.r_[0, obs.time_data][:-1]

            # Calculate the time differences from point to point
            time_diffs = obs.time_data - time_shifted

            # Calculate velocity for every point, NaN if no time passed between the points
            with np.errstate(divide='ignore', invalid='ignore'):
                obs.velocities = np.where(time_diffs == 0, np.nan, dists_diffs/time_diffs)

            # The first velocity is always 0
            obs.velocities[0] = 0.0

            ### ###


        # plt.ylabel('Time (s)')
        # plt.xlabel('Distance from state vector (m)')

        # plt.gca().invert_yaxis()

        # plt.legend()
        # plt.grid()
        # plt.savefig('mc_time_offsets.' + self.plot_file_type, dpi=300)
        # plt.show()



        if calc_res:

            # Because the timing offsets have already been applied, the timing offsets are 0
            zero_timing_res = np.zeros(len(self.observations))

            # Calculate the timing offset between the meteor time vs. length
            
            if self.timing_res is None:
                self.timing_res = timingResiduals(zero_timing_res, self.observations, self.stations_time_dict, 
                                                  weights=weights)

            self.timing_stddev = timingResiduals(zero_timing_res, self.observations, self.stations_time_dict, 
                                                 weights=weights, ret_stddev=True)


    def calcAvgVelocityAboveHt(self, observations, bottom_ht, weights):
        """ Calculate the average velocity of all points above a given height.

        Arguments:
            observations: [list] A list of ObservationPoints objects which hold measurements from individual
                stations.
            bottom_ht: [float] Height above which points will be used to compute the average velocity (m).
            weights: [list] A list of statistical weights for every station.
    
        Return:
            (v_ht_avg, intercept, v_ht_stddev):
                v_ht_avg: [float] Average velocity above the given height (m/s).
                intercept: [float] Fit intercept (m).
                v_ht_stddev: [float] Standard deviation of the average velocity (m/s).
        """

        # Make sure weight values are OK
        weights = checkWeights(observations, weights)

        # Construct arrays of times vs. distance from state vector

        all_times = []
        all_state_vect_dists = []
        all_inv_weights = []

        for obs, w in zip(observations, weights):

            # Skip ignored stations
            if obs.ignore_station:
                continue


            # Skip stations with weight 0
            if w <= 0:
                continue


            for t, sv_dist, ht, ignore in zip(obs.time_data, obs.state_vect_dist, obs.model_ht, \
                obs.ignore_list):

                # Skip ignored points
                if ignore:
                    continue

                # Skip heights below the given height
                if ht < bottom_ht:
                    continue

                all_times.append(t)
                all_state_vect_dists.append(sv_dist)

                # Weight the squared residuals by the station weight, as the other fits do
                all_inv_weights.append(1.0/np.sqrt(w))


        # If there are less than 4 points, don't estimate the initial velocity this way!
        if len(all_times) < 4:
            self.log.warning('!!! Error, there are less than 4 points for velocity estimation above the ' \
                'given height of {:.2f} km!'.format(bottom_ht/1000))
            self.log.info('Using automated velocity estimation with the sliding fit...')
            return None, None, None

        # Take off the length gained from gravity along the path, so the slope is the velocity at the beginning
        all_state_vect_dists = np.array(all_state_vect_dists) \
            - self.gravityLengthAlongPath(observations, np.array(all_times))

        # Fit a line through the time vs. state vector distance data
        line_params, line_cov = scipy.optimize.curve_fit(lineFunc, all_times, all_state_vect_dists, \
            sigma=all_inv_weights)

        return line_params[0], line_params[1], np.sqrt(line_cov[0, 0])



    def calcLag(self, observations, velocity_fit=None):
        """ Calculate lag by fitting a line to the first part of the points and subtracting the line from the 
            length along the trail.

        Arguments:
            observations: [list] A list of ObservationPoints objects which hold measurements from individual
                stations.

        Keyword arguments:
            velocity_fit: [tuple of float] Initial velocity and fit intercept (m/s and m). None by default.

        """

        # Go through observations from all stations
        for obs in observations:


            if velocity_fit is None:

                # Take the used points, or all points if fewer than 4 are used
                used = obs.ignore_list == 0
                if np.count_nonzero(used) < 4:
                    used = np.ones(len(obs.time_data), dtype=bool)

                # Fit a line to the first part of the points
                init_part_size = int(self.v_init_part*np.count_nonzero(used))

                # If the size is smaller than 4 points, take all point
                if init_part_size < 4:
                    init_part_size = np.count_nonzero(used)

                # Cut the length and time to the first quarter, without the length gained from gravity along
                #   the path, so that the slope is the velocity at the beginning
                quart_time = obs.time_data[used][:init_part_size]
                quart_length = obs.length[used][:init_part_size] \
                    - self.gravityLengthAlongPath(observations, quart_time)

                # Fit a line to the data, estimate the velocity and its standard deviation
                try:
                    obs.lag_line, lag_line_cov = scipy.optimize.curve_fit(lineFunc, quart_time, quart_length)
                    obs.v_init_stddev = np.sqrt(lag_line_cov[0, 0])

                # Handle this error:
                # RuntimeError: Optimal parameters not found: gtol=0.000000 is too small, func(x) is orthogonal to the columns of
                #   the Jacobian to machine precision.
                except RuntimeError:
                    obs.lag_line = [0, 0]
                    obs.v_init_stddev = None

                # Calculate lag
                obs.lag = obs.length - self.gravityLengthAlongPath(observations, obs.time_data) \
                    - lineFunc(obs.time_data, *obs.lag_line)

            else:
                
                obs.lag_line = list(velocity_fit)

                # Calculate lag
                obs.lag = obs.state_vect_dist - self.gravityLengthAlongPath(observations, obs.time_data) \
                    - lineFunc(obs.time_data, *obs.lag_line)


            # Initial velocity is the slope of the fitted line
            obs.v_init = obs.lag_line[0]            



    def fitJacchiaLag(self, observations):
        """ Fit an exponential model proposed by Jacchia (1955) to the lag of every station, and to the
            velocity of the drag fit, or to the lag of all stations if there is no drag fit.

        Arguments:
            observations: [list] ObservedPoints objects, whose jacchia_fit is set.

        Return:
            [ndarray] Parameters a1 (m) and a2 (1/s) of all stations together.
        """

        # Go through observations from all stations and do a per station fit
        for obs in observations:

            # Take the used points, or all points if fewer than 4 are used
            used = obs.ignore_list == 0
            if np.count_nonzero(used) < 4:
                used = np.ones(len(obs.time_data), dtype=bool)

            obs.jacchia_fit = fitJacchiaLagPoints(obs.time_data[used], obs.lag[used])

            if self.verbose:
                self.log.info('Jacchia fit params for station: {}: {}'.format(obs.station_id, \
                    obs.jacchia_fit))


        # Get the time and lag points from all sites
        time_all = np.hstack([obs.time_data[obs.ignore_list == 0] for obs in observations \
            if not obs.ignore_station])
        lag_all = np.hstack([obs.lag[obs.ignore_list == 0] for obs in observations \
            if not obs.ignore_station])

        # Describe the velocity of the drag fit during the observations, which does not follow the noise of
        #   the last points
        drag_fit = getattr(self, 'drag_timing_fit', None)
        if drag_fit is not None:
            time_drag = np.linspace(np.min(time_all), np.max(time_all), 100)
            vel_drag = np.interp(time_drag, drag_fit.time_grid, drag_fit.vel_grid)

            return fitJacchiaVelocity(time_drag, vel_drag, self.v_init)

        # Otherwise, do a Jacchia function fit on the collective lag, sorted by time
        order = np.argsort(time_all)

        return fitJacchiaLagPoints(time_all[order], lag_all[order])



    def estimateTimingAndVelocity(self, observations, weights, estimate_timing_vel=True, \
        _timing_only=False, _max_toffset=None):
        """ Estimates time offsets between the stations by matching time vs. distance from state vector. 
            The initial velocity is calculated by ineratively fitting a line from the beginning to 20% of the 
            total trajectory, and up to the 80% of the total trajectory. The fit with the lowest standard
            deviation is chosen to represent the initial velocity.

        Arguments:
            observations: [list] A list of ObservationPoints objects which hold measurements from individual
                stations.
            weights: [list] A list of statistical weights for every station.

        Keyword arguments:
            estimate_timing_vel: [bool] If True (default), the time differences and the velocity will be 
                estimated, otherwise the velocity will be estimated as the medial velocity.

        Keyword arguments (internal flags, DO NOT SPECIFY MANUALLY!):
            _timing_only: [bool] Internal flag. If True, only the time offsets are estimated, without ignoring
                the stations whose offset is at the limit and without fitting the velocity. False by default.
            _max_toffset: [float] Internal flag. Maximum time offset used instead of max_toffset (s). None by
                default.

        Return:
            (fit_success, velocity_fit, v_init_mini, time_diffs, observations): [tuple]
                fit_success: [bool] True if timing minimization was successful, False otherwise.
                velocity_fit: [tuple] (slope, intercept) tuple of a line fit on the time vs. length data.
                v_init_mini: [float] Estimated initial velocity in m/s.
                time_diffs: [ndarray] Estimated time offsets from individual stations.
                observations: [list] A list of ObservationPoints objects which hold measurements from 
                    individual stations. These objects are modified during timing estimations.

        """

        # Take the initial velocity as the median velocity of the used sites, or of all sites if none is used
        v_init_obs = [obs for obs in observations if (obs.v_init is not None) and (not obs.ignore_station)]
        if not v_init_obs:
            v_init_obs = [obs for obs in observations if obs.v_init is not None]

        v_init_list = np.array([obs.v_init for obs in v_init_obs])
        v_init = np.median(v_init_list)
        vel_stddev = 0

        # Timing differences which will be calculated
        time_diffs = np.zeros(len(observations))

        if not estimate_timing_vel:

            # Compute the timing residual with the given clocks (fixed offsets are already applied)
            fixed_time_dict = {str(obs.station_id): 0.0 for obs in observations}
            self.timing_res = timingResiduals(np.zeros(1), observations, fixed_time_dict, weights=weights)

            # Compute the standard deviation of the median velocity from the fits of individual stations
            vel_stddev = medianStddev([obs.v_init_stddev for obs in v_init_obs])

            return True, np.zeros(2), v_init, vel_stddev, time_diffs, observations

        # Run timing offset estimation if it needs to be done
        if estimate_timing_vel:


            # Make a dictionary of station IDs and the time offset estimation status
            # - if the time is fixed, a number is given
            # - if the time is to be estimated, True is set
            self.stations_time_dict = collections.OrderedDict()
            self.stations_time_dict_copy = collections.OrderedDict()
            station_list = [str(obs.station_id) for obs in observations]
            for obs in observations:
                if str(obs.station_id) in self.fixed_time_offsets:
                    self.stations_time_dict[str(obs.station_id)] = self.fixed_time_offsets[str(obs.station_id)]
                    self.stations_time_dict_copy[str(obs.station_id)] = self.fixed_time_offsets_copy[str(obs.station_id)]
                else:
                    self.stations_time_dict[str(obs.station_id)] = True
                    self.stations_time_dict_copy[str(obs.station_id)] = True

            # If no fixed times are given, set the used station with the longest track as the reference
            #   station (time difference = 0)
            if len(self.fixed_time_offsets) == 0:
                obs_points = [0 if obs.ignore_station else obs.kmeas for obs in observations]
                ref_index = obs_points.index(max(obs_points))
                self.stations_time_dict[station_list[ref_index]] = 0
                self.stations_time_dict_copy[station_list[ref_index]] = 0
                
            
            # Generate an initial guess for stations which have no fixed time
            p0 = np.zeros(len([val for val in self.stations_time_dict.values() if val is True]))

            # If all stations are supplied with a time offset value, set them all to zero
            if len([val for val in self.stations_time_dict.values() if val is True]) == 0:
                p0 = np.zeros(1)
            

            if self.verbose:
                self.log.info('Initial function evaluation: {}'.format(timingResiduals(p0, observations, \
                    self.stations_time_dict, weights=weights)))

            # Set bounds for timing to +/- given maximum time offset
            max_toffset = self.max_toffset if _max_toffset is None else _max_toffset
            bounds = []
            for i in range(len(p0)):
                bounds.append([-max_toffset, max_toffset])


            ### Try different methods of optimization until it is successful ##

            # Use L-BFGS-B directly when the station count reaches the cutoff
            if len(self.observations) >= self.l_bfgs_b_cutoff:
                methods = [None]
                opt_list = ['maxiter']
                maxiter_list = [15000]

            else:
                # If there are less than seven, try faster methods first
                methods = ['SLSQP', 'TNC', None]
                opt_list = ['maxiter','maxfun','maxiter']
                maxiter_list = [1000, None, 15000]

            # Try different methods to minimize timing residuals
            for opt_method, opt, maxiter in zip(methods, opt_list, maxiter_list):

                # Run the minimization of residuals between all stations
                timing_mini = scipy.optimize.minimize(timingResiduals, p0, args=(observations, \
                    self.stations_time_dict, weights), bounds=bounds, method=opt_method, 
                    options={opt: maxiter}, tol=1e-12)

                # Stop trying methods if this one was successful
                if timing_mini.success:

                    # Set the final value of the timing residual
                    self.timing_res = timing_mini.fun

                    if self.verbose:
                        self.log.info('Successful timing optimization with {}'.format(opt_method))
                        self.log.info('Final function evaluation: {}'.format(timing_mini.fun))

                    break

                else:
                    self.log.warning('Unsuccessful timing optimization with {}'.format(opt_method))

            ### ###


            # Ignore a station whose clock needs a larger time offset than allowed and estimate the timing
            #   again without it, so that the other stations are not pulled towards it
            if timing_mini.success and (not _timing_only) and (numStationsNotIgnored(observations) > 2):

                # Take the estimated time offset of every station
                time_offsets = np.zeros(len(observations))
                estimated_indices = [i for i, obs in enumerate(observations) \
                    if isinstance(self.stations_time_dict[str(obs.station_id)], bool)]
                time_offsets[estimated_indices] = timing_mini.x[:len(estimated_indices)]

                if numOffsetsAtLimit(observations, self.stations_time_dict, time_offsets, self.max_toffset):

                    # Keep the timing state, which the estimations below overwrite
                    stations_time_dict = self.stations_time_dict
                    stations_time_dict_copy = self.stations_time_dict_copy
                    timing_res = self.timing_res

                    # Estimate only the timing with twice the maximum time offset, on a copy of the
                    #   observations, to check if an offset at the limit really needs to be larger
                    wide_observations = copy.deepcopy(observations)
                    wide_results = self.estimateTimingAndVelocity(wide_observations, weights, \
                        estimate_timing_vel=estimate_timing_vel, _timing_only=True, \
                        _max_toffset=2*self.max_toffset)
                    wide_offsets = [t_diff for obs, t_diff in zip(wide_observations, wide_results[4]) \
                        if (not obs.ignore_station) \
                        and isinstance(self.stations_time_dict[str(obs.station_id)], bool)]

                    # Look for a station to ignore only if an offset is beyond the limit by more than 10%, as
                    #   the lines of sight of a station whose clock is off bias its offset in the first pass
                    search_indices = []
                    if wide_results[0] and np.any(np.abs(wide_offsets) > 1.1*self.max_toffset):
                        search_indices = [i for i, obs in enumerate(observations) \
                            if (not obs.ignore_station) \
                            and (str(obs.station_id) not in self.fixed_time_offsets)]

                    best_index = None
                    best_timing_res = np.inf

                    # Find the pairs of used stations whose times are compared
                    compared_pairs = comparedStationPairs(observations, weights=weights)

                    # Estimate only the timing without each used station whose offset is not fixed, on a copy
                    #   of the observations
                    for i in search_indices:

                        obs = observations[i]

                        # Skip the station if without it the other used stations are not one group linked by
                        #   compared times, as the clocks of separate groups are not tied together
                        other_indices = [j for j, other_obs in enumerate(observations) \
                            if (j != i) and (not other_obs.ignore_station)]
                        if not isGraphConnected(other_indices, compared_pairs):
                            continue

                        trial_observations = copy.deepcopy(observations)
                        trial_observations[i].ignore_station = True
                        trial_observations[i].ignore_list = np.ones(len(obs.time_data), dtype=np.uint8)

                        trial_results = self.estimateTimingAndVelocity(trial_observations, weights, \
                            estimate_timing_vel=estimate_timing_vel, _timing_only=True)

                        # Skip the station if the timing fails without it
                        if not trial_results[0]:
                            continue

                        # Skip the station if an offset is still at the limit
                        if numOffsetsAtLimit(trial_observations, self.stations_time_dict, trial_results[4], \
                            self.max_toffset):
                            continue

                        # Choose the station without which the timing residual is the lowest
                        if self.timing_res < best_timing_res:
                            best_index = i
                            best_timing_res = self.timing_res


                    # Restore the timing state
                    self.stations_time_dict = stations_time_dict
                    self.stations_time_dict_copy = stations_time_dict_copy
                    self.timing_res = timing_res

                    # Ignore the chosen station and estimate the timing again without it
                    if best_index is not None:

                        off_obs = observations[best_index]
                        off_obs.ignore_station = True
                        off_obs.ignore_list = np.ones(len(off_obs.time_data), dtype=np.uint8)

                        if self.verbose:
                            self.log.info("Station {:s} ignored, its clock is off by more than " \
                                "{:.2f} s".format(str(off_obs.station_id), self.max_toffset))

                        return self.estimateTimingAndVelocity(observations, weights, \
                            estimate_timing_vel=estimate_timing_vel)


            if not timing_mini.success:

                self.log.warning('Timing difference and initial velocity minimization failed with the ' \
                    'message:')
                self.log.warning(timing_mini.message)
                self.log.warning('Try increasing the range of time offsets!')
                v_init_mini = v_init

                velocity_fit = np.zeros(2)
                vel_stddev = 0
                v_init_mini = 0


        # Check if the velocity should be estimated
        estimate_velocity = False
        timing_minimization_successful = False
        if not estimate_timing_vel:
            estimate_velocity = True
            timing_minimization_successful = True
        else:
            if timing_mini.success:
                estimate_velocity = True
                timing_minimization_successful = True

        # If the minimization was successful, apply the time corrections
        if estimate_velocity:

            stat_count = 0
            for i, obs in enumerate(observations):

                # Check the station timing dictionary to see if the station is fixed
                stat_status = self.stations_time_dict[str(obs.station_id)]

                # Make a copy of the time offset from the original values stored before they were zeroed.
                stat_status_copy = self.stations_time_dict_copy[str(obs.station_id)]

                # If the station has a fixed time offset, read it
                if not isinstance(stat_status, bool):
                    t_diff = stat_status
                    t_diff_copy = stat_status_copy

                    # Add the final time difference of the site to the list
                    time_diffs[i] = t_diff_copy

                    if self.verbose:
                        self.log.info('STATION {} TIME OFFSET = {} s (fixed offset applied)'.format( \
                            str(obs.station_id), str(t_diff_copy)))

                # Otherwise read the estimated offset
                else:
                    t_diff = timing_mini.x[stat_count]
                    stat_count += 1

                    # Add the final time difference of the site to the list
                    time_diffs[i] = t_diff

                    if self.verbose:
                        self.log.info('STATION {} TIME OFFSET = {} s'.format(str(obs.station_id), \
                            str(t_diff)))


                # Skip NaN and inf time offsets
                if np.isnan(t_diff) or np.isinf(t_diff):
                    continue

                # Apply the time shift to original time data
                obs.time_data = obs.time_data + t_diff

                # Apply the time shift to the excluded time
                if obs.excluded_time is not None:
                    obs.excluded_time = [ex_time + t_diff for ex_time in obs.excluded_time]


            # Return only the time offsets if the velocity is not to be fitted
            if _timing_only:
                return timing_minimization_successful, np.zeros(2), v_init, vel_stddev, time_diffs, \
                    observations


            # Add in time and distance points, excluding the ignored points
            times = []
            state_vect_dist = []
            weight_list = []
            for obs, wt in zip(observations, weights):

                # Skip ignored stations
                if obs.ignore_station:
                    continue

                times.append(obs.time_data[obs.ignore_list == 0])
                state_vect_dist.append(obs.state_vect_dist[obs.ignore_list == 0])
                weight_list.append(np.zeros_like(obs.time_data[obs.ignore_list == 0]) + wt)

            times = np.concatenate(times).ravel()
            state_vect_dist = np.concatenate(state_vect_dist).ravel()
            weight_list = np.concatenate(weight_list).ravel()

            # Sort points by time
            time_sort_ind = times.argsort()
            times = times[time_sort_ind]
            state_vect_dist = state_vect_dist[time_sort_ind]
            weight_list = weight_list[time_sort_ind]

            # Fit the velocity without the length gained from gravity along the path, so that the slope is the
            #   velocity at the beginning and the lag is the deceleration by the air
            state_vect_dist = state_vect_dist - self.gravityLengthAlongPath(observations, times)


            stddev_list = []

            # Calculate the velocity on different initial portions of the trajectory

            # Find the best fit by starting from the first few beginning points
            for part_beg in range(4):

                # Find the best fit on different portions of the trajectory
                for part in np.arange(self.v_init_part, V_INIT_PART_MAX, 0.05):

                    # Get the index of the end of the first portion of points
                    part_end = int(part*len(times))

                    # Make sure there are at least 4 points per every station
                    if (part_end - part_beg) < 4*numStationsNotIgnored(observations):
                        part_end = part_beg + 4*numStationsNotIgnored(observations)


                    # Make sure the end index is not larger than the meteor
                    if part_end >= len(times):
                        part_end = len(times) - 1


                    # Select only the first part of all points
                    times_part = times[part_beg:part_end]
                    state_vect_dist_part = state_vect_dist[part_beg:part_end]
                    weights_list_path = weight_list[part_beg:part_end]

                    # Fit a line to time vs. state_vect_dist
                    fit_params = scipy.optimize.least_squares(lineFuncLS, [v_init, 1], args=(times_part, \
                        state_vect_dist_part, weights_list_path), loss='soft_l1')
                    velocity_fit = fit_params.x

                    ### Compute the standard deviation of the velocity fit
                    
                    jac = fit_params.jac
                    jac_dot = jac.T.dot(jac)

                    # Make sure the Jacobian matrix is not singular
                    if np.linalg.det(jac_dot) == 0:
                        velocity_stddev = 0
                    else:
                        vel_cov = np.linalg.inv(jac_dot)
                        velocity_stddev = np.sqrt(np.diagonal(vel_cov))[0]

                    ###

                    # Calculate the lag and fit a line to it
                    lag_temp = state_vect_dist - lineFunc(times, *velocity_fit)
                    lag_fit = scipy.optimize.least_squares(lineFuncLS, np.ones(2), args=(times, lag_temp, \
                        weight_list), loss='soft_l1')
                    lag_fit = lag_fit.x

                    # Add the point to the considered list only if the lag has a negative trend, or a trend
                    #   that is not *too* positive, about 100 m per second is the limit
                    if lag_fit[0] <= 100:

                        # Calculate the standard deviation of the line fit and add it to the list of solutions
                        line_stddev = RMSD(state_vect_dist_part - lineFunc(times_part, *velocity_fit), \
                            weights=weights_list_path)
                        stddev_list.append([line_stddev, velocity_fit, velocity_stddev])


            # stddev_arr = np.array([std[0] for std in stddev_list])

            # plt.plot(range(len(stddev_arr)), stddev_arr, label='line')

            # plt.legend()
            # plt.show()



            # If no lags were negative (meaning all fits were bad), use the initially estimated initial 
            # velocity
            if not stddev_list:

                v_init_mini = v_init

                # Redo the lag fit, but with fixed velocity
                vel_intercept, vel_cov = scipy.optimize.curve_fit(lambda x, intercept: lineFunc(x, v_init_mini, \
                    intercept), times, state_vect_dist, p0=[0])

                # Compute the fit standard deviation
                vel_stddev = np.sqrt(np.diagonal(vel_cov))[0]

                # Construct a velocity fit vector
                velocity_fit = [v_init_mini, vel_intercept[0]]


            else:

                # Take the velocity fit with the minimum line standard deviation
                stddev_min_ind = np.argmin([std[0] for std in stddev_list])
                velocity_fit = stddev_list[stddev_min_ind][1]
                vel_stddev = stddev_list[stddev_min_ind][2]

                # Make sure the velocity is positive
                v_init_mini = np.abs(velocity_fit[0])

                # Calculate the lag for every site
                for obs in observations:
                    obs.lag = obs.state_vect_dist - self.gravityLengthAlongPath(observations, obs.time_data) \
                        - lineFunc(obs.time_data, *velocity_fit)



            if self.verbose:
                self.log.info('ESTIMATED Vinit: {:.2f} +/- {:.2f} m/s'.format(v_init_mini, vel_stddev))

            


        return timing_minimization_successful, velocity_fit, v_init_mini, vel_stddev, time_diffs, observations




    def gravityAlongPath(self):
        """ Compute the acceleration of the meteor along its path by gravity, at the beginning of the line of
            the last solution.

        Return:
            [float] Acceleration along the path (m/s^2), 0 without the gravity correction or a solution.
        """

        state_vect = getattr(self, 'state_vect_mini', None)
        radiant_eci = getattr(self, 'radiant_eci_mini', None)

        if (not self.gravity_correction) or (state_vect is None) or (radiant_eci is None):
            return 0.0

        motion = -vectNorm(radiant_eci)

        return -self.gravity_factor*G*EARTH.MASS*np.dot(state_vect, motion)/vectMag(state_vect)**3



    def gravityLengthAlongPath(self, observations, times):
        """ Compute the length the meteor gained along its path from gravity since the origin of the gravity
            drop, which is taken out before the velocity is fitted to the lengths.

        Arguments:
            observations: [list] A list of ObservedPoints objects.
            times: [ndarray] Times of the points (s).

        Return:
            [ndarray] Lengths gained from gravity (m).
        """

        t0 = dropTimeOrigin(observations)

        return 0.5*self.gravityAlongPath()*(np.asarray(times, dtype=np.float64) - t0)**2



    def dropAcrossPath(self, observations, obs, state_vect, radiant_eci, t0):
        """ Compute the gravity drop across the path at the times of the points of one station, if the speeds
            of the meteor are known (see gravityDropTable).

        Arguments:
            observations: [list] A list of ObservedPoints objects.
            obs: [ObservedPoints object] Station whose points are dropped.
            state_vect: [ndarray] (x, y, z) ECI coordinates of a point on the line (m).
            radiant_eci: [ndarray] Unit vector of the radiant in ECI.
            t0: [float] Time of the origin of the drop (s).

        Return:
            [ndarray] ECI vectors of the drop (m), one row per point, or None without the speeds.
        """

        if getattr(self, 'gravity_vel', None) is None:
            return None

        return gravityDropVectors(gravityDropOrigin(observations, state_vect, radiant_eci, self.gravity_vel, \
            t0), radiant_eci, obs.time_data - t0, self.gravity_vel, t0, self.gravity_factor, \
            air_rotation=getattr(self, 'air_rotation', False))



    def calcGravityVelocity(self, observations):
        """ Fit the speeds of the meteor against time, with which the gravity drop is computed across the path
            and slowed by the drag (see gravityDropTable). The drag equation with the air density along the
            line of the last solution is fitted to the distances of the used points from the state vector,
            which all stations share (see wmpl.Utils.DragVelocity). If it cannot be fitted, the Jacchia (1955)
            model of the length decelerated by the air, plus the length gained from gravity along the path, is
            fitted instead.

        Arguments:
            observations: [list] A list of ObservedPoints objects, with the distances from the state vector.

        Return:
            (time_rel, vel): [tuple] Times, as the times of the observations (s), and speeds (m/s), from the
                first to the last time of the used points. None if there are fewer than 4 used points or the
                speeds cannot be fitted, in which case the meteor is dropped vertically (see
                applyGravityDrop).
        """

        used = [obs for obs in observations if not obs.ignore_station] or observations
        time_all = np.concatenate([obs.time_data[obs.ignore_list == 0] for obs in used])
        dist_all = np.concatenate([obs.state_vect_dist[obs.ignore_list == 0] for obs in used])

        # The Jacchia model has 4 parameters
        if len(time_all) < 4:
            return None

        time_rel = np.linspace(np.min(time_all), np.max(time_all), GRAVITY_DROP_POINTS)

        # Fit the drag equation, which needs a few points for each of its parameters
        if len(time_all) >= GRAVITY_VEL_MIN_POINTS:

            try:
                drag_vel = fitDragVelocity(time_all, dist_all, self.state_vect_mini, self.radiant_eci_mini, \
                    self.jdt_ref, gravity_factor=self.gravity_factor)
                vel = drag_vel.velocityAtTime(time_rel)

                if np.all(np.isfinite(vel)):
                    return time_rel, vel

            except (ValueError, np.linalg.LinAlgError):
                pass


        # Fit the length decelerated by the air, without the length gained from gravity along the path
        dist_drag = dist_all - self.gravityLengthAlongPath(observations, time_all)
        p0 = [1.0, 1.0, self.v_init, np.median(dist_drag - self.v_init*time_all)]

        try:
            (a1, a2, v_init, _), _ = scipy.optimize.curve_fit(jacchiaLengthFunc, time_all, dist_drag, p0=p0, \
                maxfev=10000)

        except (RuntimeError, TypeError, ValueError):
            a1, a2, v_init = 0.0, 0.0, self.v_init

        # Add the speed gained from gravity along the path to the speed decelerated by the air
        t0 = dropTimeOrigin(observations)
        vel = jacchiaVelocityFunc(time_rel, a1, a2, v_init) + self.gravityAlongPath()*(time_rel - t0)

        if not np.all(np.isfinite(vel)):
            return None


        return time_rel, vel



    def calcV0z(self, eci0, radiant_eci):
        """ Compute the vertical component of the initial velocity, which the gravity drop needs (self.v0z).

        Arguments:
            eci0: [ndarray] ECI coordinates of the beginning point (see gravityDropReference).
            radiant_eci: [ndarray] (x, y, z) components of the unit radiant direction vector.
        """

        # Radiant should be calculated from radiant_eci, not state_vect_mini, which is always a near 
        # vertical

        # Compute the apparent radiant
        ra_a, dec_a = eci2RaDec(radiant_eci)

        # Compute alt/az of the apparent radiant
        lat_0, lon_0, _ = cartesian2Geo(self.jdt_ref, *eci0)
        _, alt_a = raDec2AltAz(ra_a, dec_a, self.jdt_ref, lat_0, lon_0)

        # Compute the apparent zenith angle
        zc = np.pi/2 - alt_a

        self.v0z = -self.v_init*np.cos(zc)



    def calcLLA(self, state_vect, radiant_eci, observations):
        """ Calculate latitude, longitude and altitude of every point on the observer's line of sight, 
            which is closest to the radiant line.

        Arguments:
            state_vect: [ndarray] (x, y, z) ECI coordinates of the initial state vector (meters).
            radiant_eci: [ndarray] (x, y, z) components of the unit radiant direction vector.
            observations: [list] A list of ObservationPoints objects which hold measurements from individual
                stations.

        """

        ### Compute parameters for gravity drop ###

        # Determine the first time
        t0 = dropTimeOrigin(observations)

        # Beginning point for the gravity drop, and the vertical velocity
        eci0, r0 = gravityDropReference(observations, state_vect, radiant_eci, v_init=self.v_init)
        self.calcV0z(eci0, radiant_eci)

        ###########################################


        # Go through all observations from all stations
        for obs in observations:

            # Init LLA arrays
            obs.meas_lat = np.zeros_like(obs.time_data)
            obs.meas_lon = np.zeros_like(obs.time_data)
            obs.meas_ht = np.zeros_like(obs.time_data)
            obs.meas_range = np.zeros_like(obs.time_data)

            obs.model_lat = np.zeros_like(obs.time_data)
            obs.model_lon = np.zeros_like(obs.time_data)
            obs.model_ht = np.zeros_like(obs.time_data)
            obs.model_range = np.zeros_like(obs.time_data)


            # Compute the drop across the path at the times of the points, if the speeds are known
            drops = self.dropAcrossPath(observations, obs, state_vect, radiant_eci, t0) \
                if self.gravity_correction else None

            # Go through all individual position measurement from each site
            for i, (t, stat, meas) in enumerate(zip(obs.time_data, obs.stat_eci_los, obs.meas_eci_los)):

                # Calculate closest points of approach (observed line of sight to radiant line)
                obs_cpa, rad_cpa, d = findClosestPoints(stat, meas, state_vect, radiant_eci)


                ### Take the gravity drop into account ### 
                if self.gravity_correction:

                    # Calculate the time in seconds from the beginning of the meteor
                    t_rel = t - t0

                    # Apply the gravity drop
                    if drops is not None:
                        rad_cpa_grav = rad_cpa + drops[i]
                    else:
                        rad_cpa_grav = applyGravityDrop(rad_cpa, t_rel, r0, self.gravity_factor, self.v0z)

                    # Re-do the vector points of closest approach. This is really important!
                    obs_cpa, rad_cpa, d = findClosestPoints(stat, meas, rad_cpa_grav, radiant_eci)
                

                # Calculate the range to the observed CPA
                r_meas = vectMag(obs_cpa - stat)

                # Calculate the coordinates of the observed CPA
                lat_meas, lon_meas, ele_meas = cartesian2Geo(obs.JD_data[i], *obs_cpa)

                obs.meas_lat[i] = lat_meas
                obs.meas_lon[i] = lon_meas
                obs.meas_ht[i] = ele_meas
                obs.meas_range[i] = r_meas


                # Calculate the range to the radiant CPA
                r_model = vectMag(rad_cpa - stat)

                # Calculate the coordinates of the observed CPA
                lat_model, lon_model, ele_model = cartesian2Geo(obs.JD_data[i], *rad_cpa)

                obs.model_lat[i] = lat_model
                obs.model_lon[i] = lon_model
                obs.model_ht[i] = ele_model
                obs.model_range[i] = r_model


            # If the whole station is not ignored
            if not obs.ignore_station:

                # Set the coordinates of the first point on the trajectory, taking the ignored points into account
                obs.rbeg_lat = obs.model_lat[obs.ignore_list == 0][0]
                obs.rbeg_lon = obs.model_lon[obs.ignore_list == 0][0]
                obs.rbeg_ele = obs.model_ht[obs.ignore_list == 0][0]
                obs.rbeg_jd = obs.JD_data[obs.ignore_list == 0][0]

                # Set the coordinates of the last point on the trajectory, taking the ignored points into account
                obs.rend_lat = obs.model_lat[obs.ignore_list == 0][-1]
                obs.rend_lon = obs.model_lon[obs.ignore_list == 0][-1]
                obs.rend_ele = obs.model_ht[obs.ignore_list == 0][-1]
                obs.rend_jd = obs.JD_data[obs.ignore_list == 0][-1]

                # Determine index the lowest point on the trajectory
                htmin_index = np.argmin(obs.model_ht[obs.ignore_list == 0])

                # Set the coordinates of the lowest point on the trajectory, taking the ignored points into account
                obs.htmin_lat = obs.model_lat[obs.ignore_list == 0][htmin_index]
                obs.htmin_lon = obs.model_lon[obs.ignore_list == 0][htmin_index]
                obs.htmin_ele = obs.model_ht[obs.ignore_list == 0][htmin_index]
                obs.htmin_jd = obs.JD_data[obs.ignore_list == 0][htmin_index]
                

            # If the station is completely ignored, compute the coordinates including all points
            else:

                # Set the coordinates of the first point on the trajectory, taking the ignored points into account
                obs.rbeg_lat = obs.model_lat[0]
                obs.rbeg_lon = obs.model_lon[0]
                obs.rbeg_ele = obs.model_ht[0]
                obs.rbeg_jd = obs.JD_data[0]

                # Set the coordinates of the last point on the trajectory, taking the ignored points into account
                obs.rend_lat = obs.model_lat[-1]
                obs.rend_lon = obs.model_lon[-1]
                obs.rend_ele = obs.model_ht[-1]
                obs.rend_jd = obs.JD_data[-1]

                # Determine index the lowest point on the trajectory
                htmin_index = np.argmin(obs.model_ht)

                # Set the coordinates of the lowest point on the trajectory, taking the ignored points into account
                obs.htmin_lat = obs.model_lat[htmin_index]
                obs.htmin_lon = obs.model_lon[htmin_index]
                obs.htmin_ele = obs.model_ht[htmin_index]
                obs.htmin_jd = obs.JD_data[htmin_index]



        # Make a list of observations without any ignored stations in them
        nonignored_observations = [obs for obs in self.observations if not obs.ignore_station]

        # Find the beginning height with the lowest length, over the points each station reports its beginning
        #   from, so that an ignored point does not choose the station
        min_svd_list = [np.min(obs.state_vect_dist[obs.ignore_list == 0]) for obs in nonignored_observations]
        first_begin = min_svd_list.index(min(min_svd_list))

        # Set the coordinates of the begin point
        self.rbeg_lat = nonignored_observations[first_begin].rbeg_lat
        self.rbeg_lon = nonignored_observations[first_begin].rbeg_lon
        self.rbeg_ele = nonignored_observations[first_begin].rbeg_ele
        self.rbeg_jd = nonignored_observations[first_begin].rbeg_jd

        # Compute the begin height in WGS84
        self.rbeg_ele_wgs84 = wmpl.Utils.GeoidHeightEGM96.mslToWGS84Height(self.rbeg_lat, self.rbeg_lon, self.rbeg_ele)


        # Find the ending height with the largest length, over the used points as above
        max_svd_list = [np.max(obs.state_vect_dist[obs.ignore_list == 0]) for obs in nonignored_observations]
        last_end = max_svd_list.index(max(max_svd_list))

        # Set the coordinates of the end point
        self.rend_lat = nonignored_observations[last_end].rend_lat
        self.rend_lon = nonignored_observations[last_end].rend_lon
        self.rend_ele = nonignored_observations[last_end].rend_ele
        self.rend_jd = nonignored_observations[last_end].rend_jd

        # Compute the end height in WGS84
        self.rend_ele_wgs84 = wmpl.Utils.GeoidHeightEGM96.mslToWGS84Height(self.rend_lat, self.rend_lon, self.rend_ele)


        # Find the lowest point on the trajectory
        min_ht_list = [obs.htmin_ele for obs in nonignored_observations]
        self.htmin_lat = nonignored_observations[np.argmin(min_ht_list)].htmin_lat
        self.htmin_lon = nonignored_observations[np.argmin(min_ht_list)].htmin_lon
        self.htmin_ele = nonignored_observations[np.argmin(min_ht_list)].htmin_ele
        self.htmin_jd = nonignored_observations[np.argmin(min_ht_list)].htmin_jd

        # Compute the lowest height in WGS84
        self.htmin_ele_wgs84 = wmpl.Utils.GeoidHeightEGM96.mslToWGS84Height(self.htmin_lat, self.htmin_lon, self.htmin_ele)



    def calcECIEqAltAz(self, state_vect, radiant_eci, observations):
        """ Calculate ECI coordinates of both CPAs (observed and radiant), equatorial and alt-az coordinates 
            of CPA positions on the radiant line. 

        Arguments:
            state_vect: [ndarray] (x, y, z) ECI coordinates of the initial state vector (meters).
            radiant_eci: [ndarray] (x, y, z) components of the unit radiant direction vector.
            observations: [list] A list of ObservationPoints objects which hold measurements from individual
                stations.

        """

        ### Compute parameters for gravity drop ###

        # Determine the first time of observation
        t0 = dropTimeOrigin(observations)

        # Beginning point for the gravity drop, and the vertical velocity
        eci0, r0 = gravityDropReference(observations, state_vect, radiant_eci, v_init=self.v_init)
        self.calcV0z(eci0, radiant_eci)

        ####

        # Go through observations from all stations
        for obs in observations:

            # Init array for modelled ECI positions
            obs.model_eci = []

            # Init array for modelled RA, Dec positions
            obs.model_ra = np.zeros_like(obs.time_data)
            obs.model_dec = np.zeros_like(obs.time_data)

            # Init arrays for modelled alt, az
            obs.model_azim = np.zeros_like(obs.time_data)
            obs.model_elev = np.zeros_like(obs.time_data)


            # Compute the drop across the path at the times of the points, if the speeds are known
            drops = self.dropAcrossPath(observations, obs, state_vect, radiant_eci, t0) \
                if self.gravity_correction else None

            # Go through all individual position measurement from each site
            for i, (t, jd, stat, meas) in enumerate(zip(obs.time_data, obs.JD_data, obs.stat_eci_los, \
                obs.meas_eci_los)):

                # Calculate closest points of approach (observed line of sight to radiant line)
                _, rad_cpa, _ = findClosestPoints(stat, meas, state_vect, radiant_eci)

                ### Take the gravity drop into account ### 

                if self.gravity_correction:

                    # Calculate the time in seconds from the beginning of the meteor
                    t_rel = t - t0

                    # Apply the gravity drop
                    if drops is not None:
                        rad_cpa_grav = rad_cpa + drops[i]
                    else:
                        rad_cpa_grav = applyGravityDrop(rad_cpa, t_rel, r0, self.gravity_factor, self.v0z)

                    # Re-do find closest points after gravity drop. This is really important!
                    # The algorithm doesn't care which trajectory point is used to construct the line for the fit,
                    # but it MUST be gravity corrected.
                    _, rad_cpa, _ = findClosestPoints(stat, meas, rad_cpa_grav, radiant_eci)
                


                # Set the ECI position of the CPA on the radiant line, as seen by this observer
                obs.model_eci.append(rad_cpa)

                # Calculate the right ascension and declination of the modelled point from the observer's 
                # point of view
                stat_rad_eci = rad_cpa - stat
                model_ra, model_dec = eci2RaDec(stat_rad_eci)

                obs.model_ra[i] = model_ra
                obs.model_dec[i] = model_dec

                # Calculate the azimuth and elevation of the modelled point from the observer's point of view
                model_azim, model_elev = raDec2AltAz(model_ra, model_dec, jd, obs.lat, obs.lon)

                obs.model_azim[i] = model_azim
                obs.model_elev[i] = model_elev


            obs.model_eci = np.array(obs.model_eci)


            ### Assign model_fit1, model_fit2, so they are in the same format as the input meas1, meas2 data
            ######################################################################################################

            # If inputs were RA and Dec
            if self.meastype == 1:

                obs.model_fit1 = obs.model_ra
                obs.model_fit2 = obs.model_dec

            # If inputs were azimuth +east of due north, and elevation angle
            elif self.meastype == 2:

                obs.model_fit1 = obs.model_azim
                obs.model_fit2 = obs.model_elev

            # If inputs were azimuth +west of due south, and zenith angle
            elif self.meastype == 3:

                obs.model_fit1 = (obs.model_azim + np.pi)%(2*np.pi)
                obs.model_fit2 = np.pi/2.0 - obs.model_elev

            # If input were azimuth +north of due east, and zenith angle
            elif self.meastype == 4:

                obs.model_fit1 = (np.pi/2.0 - obs.model_azim)%(2*np.pi)
                obs.model_fit2 = np.pi/2.0 - obs.model_elev

            ######################################################################################################



    def calcAverages(self, observations):
        """ Calculate the average velocity, the average ECI position of the trajectory and the average 
            Julian date of the trajectory.

        Arguments:
            observations: [list] A list of ObservationPoints objects which hold measurements from individual
                stations.

        Return:
            (v_avg, eci_avg, jd_avg): [tuple]
                v_avg: [float] Average velocity of the meteor in m/s.
                eci_avg: [ndarray] (x, y, z) ECI coordinates of the average point on the trajectory (meters).
                jd_avg: [float] Julian date of the average time of the trajectory.

        """

        v_sum = 0
        eci_sum = np.zeros(3)
        jd_min = np.inf
        jd_max = -np.inf
        meas_sum = 0

        count = 0

        # Go through all observations
        for obs in observations:

            # Skip ignored stations
            if obs.ignore_station:
                continue

            # Calculate the average velocity, ignoring ignored points
            meteor_duration = obs.time_data[obs.ignore_list == 0][-1] - obs.time_data[obs.ignore_list == 0][0]
            meteor_length = vectMag(obs.model_eci[obs.ignore_list == 0][-1] \
                - obs.model_eci[obs.ignore_list == 0][0])

            # Calculate the average velocity
            v_avg = meteor_length/meteor_duration

            v_sum += v_avg
            eci_sum += np.sum(obs.model_eci[obs.ignore_list == 0], axis=0)
            
            jd_min = min(jd_min, np.min(obs.JD_data[obs.ignore_list == 0]))
            jd_max = max(jd_max, np.max(obs.JD_data[obs.ignore_list == 0]))

            # Add in the total number of used points
            meas_sum += len(obs.time_data[obs.ignore_list == 0])

            count += 1


        # Average velocity across all stations
        v_avg = v_sum/count

        # Average ECI across all stations
        eci_avg = eci_sum/meas_sum

        # Average Julian date
        jd_avg = (jd_min + jd_max)/2

        
        return v_avg, eci_avg, jd_avg



    def calcAbsMagnitudes(self):
        """ Compute absolute magnitudes (apparent magnitude at 100 km) after trajectory estimation. """

        # Go through observations from all stations
        for obs in self.observations:

            # Check if the apparent magnitudes were given
            if obs.magnitudes is not None:

                abs_magnitudes = []
                for i, app_mag in enumerate(obs.magnitudes):

                    if app_mag is not None:
                        
                        # Compute absolute magnitude (apparent magnitude at 100 km)
                        abs_mag = app_mag + 5*np.log10(100000/obs.model_range[i])

                    else:
                        abs_mag = None

                    abs_magnitudes.append(abs_mag)


                obs.absolute_magnitudes = np.array(abs_magnitudes)


            else:
                obs.absolute_magnitudes = None



    def dumpMeasurements(self, dir_path, file_name):
        """ Writes the initialized measurements in a MATLAB format text file."""

        with open(os.path.join(dir_path, file_name), 'w') as f:

            for i, obs in enumerate(sorted(self.observations, key=lambda x:x.rbeg_ele, reverse=True)):

                # Write site coordinates
                f.write('m->longitude[' + str(i) + '] = ' + str(obs.lon) + ';\n')
                f.write('m->latitude[' + str(i) + '] = ' + str(obs.lat) + ';\n')
                f.write('m->heightkm[' + str(i) + '] = ' + str(obs.ele/1000) + ';\n\n')

                # Construct an measurement matrix (time, elevation, azimuth) - meastype 2
                meas_matr = np.c_[obs.time_data, np.degrees(obs.elev_data), np.degrees(obs.azim_data)]

                f.write('double ' + chr(97 + i) + '[' + str(len(meas_matr)) + '][3] = {\n')
                for j, row in enumerate(meas_matr):
                    suffix = ','
                    if j == len(meas_matr) - 1:
                        suffix = '};\n'
                    
                    f.write(', '.join(row.astype(str)) + suffix + '\n')


            yyyy, MM, DD, hh, mm, ss, ms = jd2Date(self.jdt_ref)
            ss = ss + ms/1000

            date_formatted = ', '.join(map(str, [yyyy, MM, DD, hh, mm, ss]))
            f.write('m->jdt_ref = JulianDate( ' + date_formatted + ');\n')
        
        self.log.info("Measurements dumped into {}".format(os.path.join(dir_path, file_name)))



    def toJson(self):
        """ Convert the Trajectory object to a JSON string. """

        # Get a list of builtin types
        if sys.version_info.major < 3:
            import __builtin__
            builtin_types = [t for t in __builtin__.__dict__.itervalues() if isinstance(t, type)]
        else:
            # Python 3.x
            import builtins
            builtin_types = [getattr(builtins, d) for d in dir(builtins) if isinstance(getattr(builtins, d), type)]
            


        def _convertDict(d):
            """ Convert the given object dictionary to JSON-compatible format. """

            d = copy.deepcopy(d)

            d_new = {}

            for key in d:

                # Set the old value to the new dictionary
                d_new[key] = d[key]

                # Recursively convert all dictionaries
                if isinstance(d[key], dict):
                    d_new[key] = _convertDict(d[key])

                # Recursively convert items in lists and tuples
                if isinstance(d[key], (list, tuple)):

                    # Skip empty lists
                    if len(d[key]) == 0:
                        continue

                    # Remove the old list
                    del d_new[key]

                    # Convert the list to a dictionary
                    d_tmp = {i: item for (i, item) in enumerate(d[key])}

                    # Run the convert procedure
                    d_tmp = _convertDict(d_tmp)

                    # Unpack the dictionary to a list
                    index_list = []
                    value_list = []
                    for k in d_tmp:
                        index_list.append(k)
                        value_list.append(d_tmp[k])

                    # Sort value list by index
                    value_list = [x for _, x in sorted(zip(index_list, value_list))]

                    d_new[key] = value_list


                # Skip None types
                elif d[key] is None:
                    continue

                # Convert datetime objects to strings
                elif isinstance(d[key], datetime.datetime):
                    d_new[key] = str(d[key])

                # Convert numpy arrays to lists
                elif isinstance(d[key], np.ndarray):
                    d_new[key] = d[key].tolist()

                # Convert numpy types to float
                elif type(d[key]).__module__ == np.__name__:
                    d_new[key] = float(d[key])


                # Recursively convert all non-builtin types
                elif type(d[key]) not in builtin_types:

                    # Get the name of the class
                    class_name = type(d[key]).__name__
                    key_name = class_name

                    # Handle class-specific things
                    if class_name == "ObservedPoints":
                        key_name += "." + d[key].station_id

                    elif class_name == "PlaneIntersection":
                        key_name += "." + d[key].obs1.station_id + "_" + d[key].obs2.station_id
                        del d[key].obs1
                        del d[key].obs2

                    # Remove a list of trajectoryes in the uncertainties object
                    elif class_name == "MCUncertainties":
                        d[key].mc_traj_list = None


                    # Assign the converted dictionary to the given attribute name
                    del d_new[key]
                    d_new[key] = {key_name: _convertDict(d[key].__dict__)}
                    


            return d_new



        traj = copy.deepcopy(self)

        # Remove noise-added observations
        if hasattr(traj, "obs_noisy"):
            del traj.obs_noisy

        # Delete duplicate misspelt attribute
        if hasattr(traj, "uncertanties"):
            del traj.uncertanties

        # Convert the trajectory object's attributes to JSON-compatible format
        traj_dict = _convertDict(traj.__dict__)

        # Convert the trajectory object to JSON
        out_str = json.dumps(traj_dict, indent=4, sort_keys=False)


        return out_str


    def _flareKnotsReport(self):
        """ Describe the knots of K at the flares in the drag-coupled fit, and the fit without them, for the
            report.

        Return:
            [str] Lines of the report, empty if no flares were given.
        """

        info = getattr(self, 'flare_knot_info', None)
        flares_given = any((getattr(obs, 'flare_index', None) is not None) and (len(obs.flare_index) > 0) \
            for obs in self.observations)

        if info is None:

            if flares_given and (not getattr(self, 'flare_knots', True)):
                return "\nKnots of K at the flares: not used (disabled)\n"

            if flares_given:
                return ("\nKnots of K at the flares: none inside the descending part of the drag fit with " \
                    + "at least {:d} points after them\n").format(DRAG_TRAJ_FLARE_MIN_POINTS)

            return ""

        out_str = "\n"
        if info['dropped'] is None:
            out_str += "Knots of K at the flares (where K can jump):\n"
        else:
            out_str += "Knots of K at the flares, not used ({:s}):\n".format(info['dropped'])

        for idx_k, (ht, stations) in enumerate(zip(info['hts'], info['stations'])):
            out_str += "  {:d}. h = {:6.2f} km (stations {:s})\n".format(idx_k + 1, ht/1000.0, \
                ", ".join(stations))

        # Count the flares which are too close to the end
        n_left_out = len(self.flareKnotLengths(min_points=0)[0]) - len(self.flareKnotLengths()[0])
        if n_left_out > 0:
            out_str += "  Left out: {:d} with fewer than {:d} points after\n".format(n_left_out, \
                DRAG_TRAJ_FLARE_MIN_POINTS)

        # Give the fit without the knots when they are used
        if (info['dropped'] is None) and (info.get('v_init_free') is not None):

            mass = info['mass_free']
            mass_str = "not estimated" if mass is None else "{:.3g} kg".format(mass)
            out_str += ("  Without them    = v_init {:.3f} +/- {:.3f} km/s, end {:.3f} km/s, " \
                + "K end = {:.2e} m^2/kg, terminal mass {:s}\n").format(info['v_init_free']/1000.0, \
                info['v_init_std_free']/1000.0, info['v_end_free']/1000.0, info['k_end_free'], mass_str)

        return out_str



    def saveReport(self, dir_path, file_name, uncertainties=None, verbose=True, save_results=True):
        """ Save the trajectory estimation report to file. 
    
        Arguments:
            dir_path: [str] Path to the directory where the report will be saved.
            file_name: [str] Name of the report time.

        Keyword arguments:
            uncertainties: [MCUncertainties object] Object containing uncertainties of every parameter.
            verbose: [bool] Print the report to the screen. True by default.
            save_results: [bool] If True, the results will be saved to a file.
        """


        def _uncer(str_format, std_name, multi=1.0, deg=False):
            """ Internal function. Returns the formatted uncertainty, if the uncertainty is given. If not,
                it returns nothing. 

            Arguments:
                str_format: [str] String format for the uncertainty.
                std_name: [str] Name of the uncertainty attribute, e.g. if it is 'x', then the uncertainty is
                    stored in uncertainties.x.
        
            Keyword arguments:
                multi: [float] Uncertainty multiplier. 1.0 by default. Used to scale the uncertainty to
                    different units (e.g. from m/s to km/s).
                deg: [bool] Convert radians to degrees if True. False by default.
                """

            if deg:
                multi *= np.degrees(1.0)

            if uncertainties is not None:

                # Construct symmetrical 1 sigma uncertainty
                ret_str = " +/- " + str_format.format(getattr(uncertainties, std_name)*multi)

                # Add confidence interval if available
                if hasattr(uncertainties, std_name + "_ci"):
                    ci_l, ci_u = np.array(getattr(uncertainties, std_name + "_ci"))*multi
                    ret_str += ", [{:s}, {:s}]".format(str_format.format(ci_l), str_format.format(ci_u))

                return ret_str

            else:
                return ''


        # Format longitude in the -180 to 180 deg range
        _formatLongitude = lambda x: (x + np.pi)%(2*np.pi) - np.pi

        
        out_str = ''

        out_str += measurementTypeText(self.meastype)
        out_str += "\n"



        # Write the uncertainty type
        if self.geometric_uncert:
            uncert_label = "Purely geometric uncertainties"

        else:
            uncert_label = "Uncertainties computed using MC runs with lower cost function value than the purely geometric solution"

        if self.state_vect_cov is not None:
            out_str += 'Uncertainties type:\n'
            out_str += ' {:s}'.format(uncert_label)
            out_str += '\n\n'



        # Write the reference JD, which is t = 0 of all relative times in the report
        out_str += "Reference JD: {:20.12f} (t = 0 for all relative times in this report)\n".format( \
            self.jdt_ref)
        out_str += "Time: " + str(jd2Date(self.jdt_ref, dt_obj=True)) + " UTC\n"

        # Say if the measurements of any station were corrected for the refraction of the meteor
        if any(getattr(obs, 'meteor_refraction_applied', False) for obs in self.observations):
            out_str += "Measurements raised from a star's refraction to the meteor's at its distance\n"

        out_str += "\n\n"

        out_str += 'Plane intersections\n'
        out_str += '-------------------\n'

        # Write out all intersecting planes pairs
        for n, plane_intersection in enumerate(self.intersection_list):

            n = n + 1

            out_str += 'Intersection ' + str(n) + ' - Stations: ' + str(plane_intersection.obs1.station_id) +\
                ' and ' + str(plane_intersection.obs2.station_id) + '\n'

            out_str += ' Convergence angle = {:.5f} deg\n'.format(np.degrees(plane_intersection.conv_angle))
            
            ra, dec = plane_intersection.radiant_eq
            out_str += ' R.A. = {:>9.5f}  Dec = {:>+9.5f} deg\n'.format(np.degrees(ra), np.degrees(dec))


        out_str += '\nBest intersection: Stations ' + str(self.best_conv_inter.obs1.station_id) + ' and ' \
            + str(self.best_conv_inter.obs2.station_id) \
            + ' with Qconv = {:.2f} deg\n'.format(np.degrees(self.best_conv_inter.conv_angle))

        out_str += '\n\n'

        out_str += 'Least squares solution\n'
        out_str += '----------------------\n'

        # Calculate the state vector components
        x, y, z = self.state_vect_mini
        vx, vy, vz = self.v_init*self.radiant_eci_mini

        # Write out the state vector
        out_str += "State vector (ECI, epoch of date):\n"
        out_str += " X =  {:s} m\n".format(valueFormat("{:11.2f}", x, '{:7.2f}', uncertainties, 'x'))
        out_str += " Y =  {:s} m\n".format(valueFormat("{:11.2f}", y, '{:7.2f}', uncertainties, 'y'))
        out_str += " Z =  {:s} m\n".format(valueFormat("{:11.2f}", z, '{:7.2f}', uncertainties, 'z'))
        out_str += " Vx = {:s} m/s\n".format(valueFormat("{:11.2f}", vx, '{:7.2f}', uncertainties, 'vx'))
        out_str += " Vy = {:s} m/s\n".format(valueFormat("{:11.2f}", vy, '{:7.2f}', uncertainties, 'vy'))
        out_str += " Vz = {:s} m/s\n".format(valueFormat("{:11.2f}", vz, '{:7.2f}', uncertainties, 'vz'))

        out_str += "\n"

        # Write out the formal uncertainty of the least squares line-of-sight fit when available
        radiant_stddev, position_stddev = self.losFormalUncertainty()
        if radiant_stddev is not None:
            out_str += "Formal 1 sigma of the line-of-sight fit ({:s}), from the scatter of the lines of " \
                "sight:\n".format(getattr(self, 'los_fit', 'huber'))
            out_str += " Radiant  = {:.2f} arcsec\n".format(3600*np.degrees(radiant_stddev))
            out_str += " Position = {:.2f} m across the line\n".format(position_stddev)
            out_str += "\n"


        # Write out the state vector covariance matrix
        if self.state_vect_cov is not None:

            out_str += "State vector covariance matrix (X, Y, Z, Vx, Vy, Vz):\n"

            for line in self.state_vect_cov:
                line_list = []

                for entry in line:
                    line_list.append("{:+.6e}".format(entry))
                
                out_str += ", ".join(line_list) + "\n"

            out_str += "\n"


        drag_fit = getattr(self, 'drag_timing_fit', None)
        mc_td_std = getattr(drag_fit, 'mc_time_diffs_std', None) if drag_fit is not None else None

        out_str += "Timing offsets (from input data):\n"
        for idx_s, (stat_id, t_diff) in enumerate(zip([obs.station_id for obs in self.observations], \
            self.time_diffs_final)):

            # Append 1-sigma Monte Carlo timing uncertainty when available
            if (mc_td_std is not None) and (idx_s < len(mc_td_std)) and np.isfinite(mc_td_std[idx_s]) \
                and (mc_td_std[idx_s] > 0.0):
                out_str += "{:>14s}: {:.6f} +/- {:.4f} s\n".format(str(stat_id), t_diff, mc_td_std[idx_s])
            else:
                out_str += "{:>14s}: {:.6f} s\n".format(str(stat_id), t_diff)

        out_str += "\n"

        # Write out the errors of the astrometric calibration which are in the uncertainties
        calib_errors = [getattr(obs, 'calib_error', None) for obs in self.observations]
        if (uncertainties is not None) and any([error is not None for error in calib_errors]):

            out_str += "Astrometric calibration errors in the uncertainties (1 sigma along one direction):\n"
            for obs, calib_error in zip(self.observations, calib_errors):
                if calib_error is None:
                    out_str += "{:>14s}: not known\n".format(str(obs.station_id))
                else:
                    out_str += "{:>14s}: offset {:.1f} arcsec, change to the ends of the track {:.1f} " \
                        "arcsec\n".format(str(obs.station_id), *(3600*np.degrees(calib_error)))

            out_str += "\n"

        if self.orbit is not None:
            out_str += "Reference point on the trajectory (epoch of the state vector, radiant and orbit):\n"
            out_str += "  Time: " + str(jd2Date(self.orbit.jd_ref, dt_obj=True)) \
                + " UTC (JD {:20.12f}, t = {:.6f} s from the reference JD)\n".format(self.orbit.jd_ref, \
                86400*(self.orbit.jd_ref - self.jdt_ref))
            out_str += "  Lat      = {:s} deg\n".format(valueFormat("{:>11.6f}", self.orbit.lat_ref, \
                '{:6.4f}', uncertainties, 'lat_ref', deg=True))
            out_str += "  Lon      = {:s} deg\n".format(valueFormat("{:>11.6f}", self.orbit.lon_ref, \
                '{:6.4f}', uncertainties, 'lon_ref', deg=True, callable_val=_formatLongitude, \
                callable_ci=_formatLongitude))
            out_str += "  Ht MSL   = {:s} m\n".format(valueFormat("{:>11.2f}", self.orbit.ht_ref, \
                '{:6.2f}', uncertainties, 'ht_ref', deg=False))
            try:
                out_str += "  Ht WGS84 = {:s} m\n".format(valueFormat("{:>11.2f}", self.orbit.ht_ref_wgs84, \
                    '{:6.2f}', uncertainties, 'ht_ref_wgs84', deg=False))
            except:
                pass
            out_str += "  Lat geo = {:s} deg\n".format(valueFormat("{:>11.6f}", self.orbit.lat_geocentric, \
                '{:6.4f}', uncertainties, 'lat_geocentric', deg=True))
            out_str += "\n"


            # Write out orbital parameters
            out_str += self.orbit.__repr__(uncertainties=uncertainties, v_init_ht=self.v_init_ht)
            out_str += "\n"


            # Write out the orbital covariance matrix, which an object bound to the Earth does not have
            if (self.state_vect_cov is not None) and (self.orbit.ra_g is not None):

                out_str += "Orbit covariance matrix:\n"
                out_str += "             e     ,     q (AU)   ,      Tp (JD) ,   node (deg) ,   peri (deg) ,    i (deg)\n"

                elements_list = ["e   ", "q   ", "Tp  ", "node", "peri", "i   "]

                for elem_name, line in zip(elements_list, self.orbit_cov):
                    line_list = [elem_name]

                    for entry in line:
                        line_list.append("{:+.6e}".format(entry))
                    
                    out_str += ", ".join(line_list) + "\n"

                out_str += "\n"


        out_str += "Jacchia fit on lag = -|a1|*exp(|a2|*t):\n"
        jacchia_fit = self.jacchia_fit
        if jacchia_fit is None:
            jacchia_fit = [0, 0]
        out_str += " a1 = {:.6f}\n".format(jacchia_fit[0])
        out_str += " a2 = {:.6f}\n".format(jacchia_fit[1])
        out_str += "\n"

        if self.estimate_timing_vel is True:
            out_str += "Mean time residuals from time vs. length:\n"
            out_str += "  Station with reference time: {:s}\n".format(
                str(self.observations[self.t_ref_station].station_id))
            out_str += "  Avg. res. = {:.3e} s\n".format(self.timing_res)
            out_str += "  Stddev    = {:.2e} s\n".format(self.timing_stddev)
            out_str += "\n"

        out_str += "\n"
        out_str += "Begin point on the trajectory:\n"
        out_str += "  Lat (+N) = {:s} deg\n".format(valueFormat("{:>11.6f}", self.rbeg_lat, "{:6.4f}", \
            uncertainties, 'rbeg_lat', deg=True))
        if uncertainties is not None:
            if hasattr(uncertainties, "rbeg_lat_m"):
                out_str += "                         +/- {:6.2f} m\n".format(uncertainties.rbeg_lat_m)
        out_str += "  Lon (+E) = {:s} deg\n".format(valueFormat("{:>11.6f}", self.rbeg_lon, "{:6.4f}", \
            uncertainties, 'rbeg_lon', deg=True, callable_val=_formatLongitude, callable_ci=_formatLongitude))
        if uncertainties is not None:
            if hasattr(uncertainties, "rbeg_lon_m"):
                out_str += "                         +/- {:6.2f} m\n".format(uncertainties.rbeg_lon_m)
        out_str += "  Ht MSL   = {:s} m\n".format(valueFormat("{:>11.2f}", self.rbeg_ele, "{:6.2f}", \
            uncertainties, 'rbeg_ele'))
        try:
            out_str += "  Ht WGS84 = {:s} m\n".format(valueFormat("{:>11.2f}", self.rbeg_ele_wgs84, "{:6.2f}", \
                uncertainties, 'rbeg_ele_wgs84'))
        except:
            pass

        out_str += "\n"
        out_str += "End point on the trajectory:\n"
        out_str += "  Lat (+N) = {:s} deg\n".format(valueFormat("{:>11.6f}", self.rend_lat, "{:6.4f}", \
            uncertainties, 'rend_lat', deg=True))
        if uncertainties is not None:
            if hasattr(uncertainties, "rend_lat_m"):
                out_str += "                         +/- {:6.2f} m\n".format(uncertainties.rend_lat_m)
        out_str += "  Lon (+E) = {:s} deg\n".format(valueFormat("{:>11.6f}", self.rend_lon, "{:6.4f}", \
            uncertainties, 'rend_lon', deg=True, callable_val=_formatLongitude, callable_ci=_formatLongitude))
        if uncertainties is not None:
            if hasattr(uncertainties, "rend_lon_m"):
                out_str += "                         +/- {:6.2f} m\n".format(uncertainties.rend_lon_m)
        out_str += "  Ht MSL   = {:s} m\n".format(valueFormat("{:>11.2f}", self.rend_ele, "{:6.2f}", \
            uncertainties, 'rend_ele'))
        try:
            out_str += "  Ht WGS84 = {:s} m\n".format(valueFormat("{:>11.2f}", self.rend_ele_wgs84, "{:6.2f}", \
                uncertainties, 'rend_ele_wgs84'))
        except:
            pass

        out_str += "\n"
        out_str += "Lowest point on the trajectory:\n"
        out_str += "  Lat (+N) = {:s} deg\n".format(valueFormat("{:>11.6f}", self.htmin_lat, "{:6.4f}", \
            uncertainties, 'htmin_lat', deg=True))
        if uncertainties is not None:
            if hasattr(uncertainties, "htmin_lat_m"):
                out_str += "                         +/- {:6.2f} m\n".format(uncertainties.htmin_lat_m)
        out_str += "  Lon (+E) = {:s} deg\n".format(valueFormat("{:>11.6f}", self.htmin_lon, "{:6.4f}", \
            uncertainties, 'htmin_lon', deg=True, callable_val=_formatLongitude, callable_ci=_formatLongitude))
        if uncertainties is not None:
            if hasattr(uncertainties, "htmin_lon_m"):
                out_str += "                         +/- {:6.2f} m\n".format(uncertainties.htmin_lon_m)
        out_str += "  Ht MSL   = {:s} m\n".format(valueFormat("{:>11.2f}", self.htmin_ele, "{:6.2f}", \
            uncertainties, 'htmin_ele'))
        try:
            out_str += "  Ht WGS84 = {:s} m\n".format(valueFormat("{:>11.2f}", self.htmin_ele_wgs84, "{:6.2f}", \
                uncertainties, 'htmin_ele_wgs84'))
        except:
            pass
        out_str += "\n"

        ### Write drag-fit summary and derived physical quantities ###
        ######################################################################################################
        if drag_fit is not None:

            # Take K of the nominal fit without noise if the Monte Carlo runs kept it
            k_grid = getattr(drag_fit, 'nominal_k_grid', None)
            if k_grid is None:
                k_grid = np.exp(drag_fit.log_k_grid)

            k_beg = float(k_grid[0])
            k_end = float(k_grid[-1])
            k_ratio = k_end/max(k_beg, 1e-30)
            max_k0 = getattr(drag_fit, 'max_k0', None)
            max_k0_str = "{:.1f} m^2/kg".format(max_k0) if max_k0 is not None else "none"

            # Compute derived physical diagnostics from the fitted drag profile
            peak_p = drag_fit.peakDynamicPressure()
            abl = drag_fit.effectiveAblationCoeff()
            term_mass = drag_fit.terminalDynamicMass()
            drag_changes = drag_fit.detectDragChanges()

            out_str += "Drag fit\n"
            out_str += "--------\n"
            out_str += ("Model: dv/dt = -K*rho*v_air^2 + g_along (air_rotation={:s}, " \
                + "gravity_factor={:.2f}, penalty={:.2f}, max_k0={:s})\n").format( \
                str(drag_fit.air_rotation), drag_fit.gravity_factor, getattr(drag_fit, 'penalty', 1.0), \
                max_k0_str)
            out_str += "  Points          = {:d} ({:d} segments of K)\n".format(drag_fit.n_data, \
                drag_fit.n_knots)
            vinit_method = getattr(self, 'drag_initial_velocity_method_used', None) or 'full_drag_fit'
            if getattr(drag_fit, 'zero_drag_frac', 0.0) > 0.0:
                k_early = getattr(self, 'drag_k_early', None)
                dv_early = float(getattr(self, 'drag_dv_early', 0.0))
                if k_early is not None:
                    out_str += ("  Early v_init    = {:s} (zero_drag={:.0f}%, K_early={:.2f} m^2/kg, " \
                        + "dV={:+.1f} m/s)\n").format(vinit_method, 100.0*drag_fit.zero_drag_frac, \
                        k_early, dv_early)
                else:
                    out_str += "  Early v_init    = {:s} (zero_drag={:.0f}%, no back-correction)\n".format( \
                        vinit_method, 100.0*drag_fit.zero_drag_frac)
            else:
                out_str += "  Early v_init    = {:s}\n".format(vinit_method)
            out_str += "  Along-track RMS = {:.1f} m (scale = {:.1f} m, tau_int = {:.1f})\n".format( \
                drag_fit.res_rms_m, drag_fit.res_scale_m, getattr(drag_fit, 'res_tau_int', 1.0))
            out_str += "  Timing RMS      = {:.2f} ms\n".format(1000.0*drag_fit.res_rms_s)

            # Format the Monte Carlo 95% range of K at the beginning and the end, or the 1-sigma range of fits
            #   pickled without it
            if getattr(drag_fit, 'mc_k_lo95', None) is not None:
                k_beg_mc = " (MC 95% {:.2e} - {:.2e})".format(drag_fit.mc_k_lo95[0], drag_fit.mc_k_hi95[0])
                k_end_mc = " (MC 95% {:.2e} - {:.2e})".format(drag_fit.mc_k_lo95[-1], drag_fit.mc_k_hi95[-1])
            elif (drag_fit.mc_k_lo is not None) and (drag_fit.mc_k_hi is not None):
                k_beg_mc = " (MC 1 sigma {:.2e} - {:.2e})".format(drag_fit.mc_k_lo[0], drag_fit.mc_k_hi[0])
                k_end_mc = " (MC 1 sigma {:.2e} - {:.2e})".format(drag_fit.mc_k_lo[-1], drag_fit.mc_k_hi[-1])
            else:
                k_beg_mc = ""
                k_end_mc = ""

            out_str += "  Begin           = {:6.2f} km, {:6.3f} km/s, K = {:.2e} m^2/kg{:s}\n".format( \
                drag_fit.ht_grid[0]/1000.0, drag_fit.vel_grid[0]/1000.0, k_beg, k_beg_mc)
            out_str += "  End             = {:6.2f} km, {:6.3f} km/s, K = {:.2e} m^2/kg{:s}\n".format( \
                drag_fit.ht_grid[-1]/1000.0, drag_fit.vel_grid[-1]/1000.0, k_end, k_end_mc)
            out_str += "  K end/beg       = {:.2f}\n".format(k_ratio)

            # Note where the growth of K was held at the limit of the thinning air
            limited = drag_fit.thinAirLimitedRamps()
            if np.any(limited):
                out_str += ("  K growth limit  = reached on {:d} segments ({:.0f} km) where the air thins, " \
                    + "the deceleration there is held constant\n").format(int(np.sum(limited)), \
                    np.sum(drag_fit.ramp_len[limited])/1000.0)

            out_str += "  Peak dyn. pres. = {:s} at {:.2f} km (v_air = {:.2f} km/s)\n".format( \
                _formatPressure(peak_p['dyn_pres']), peak_p['ht']/1000.0, peak_p['vel_air']/1000.0)

            # Format effective ablation coefficient (sigma_eff)
            if abl['sigma_eff'] is not None:
                if abl['sigma_eff_std'] is not None:
                    out_str += "  Eff. ablation   = {:.4f} +/- {:.4f} s^2/km^2\n".format( \
                        abl['sigma_eff'], abl['sigma_eff_std'])
                else:
                    out_str += "  Eff. ablation   = {:.4f} s^2/km^2\n".format(abl['sigma_eff'])
            else:
                out_str += "  Eff. ablation   = not estimated ({:s})\n".format(abl['reason'])

            # Format gated terminal dynamic mass (computed via wmpl.Utils.Physics.ballisticCoeffMass)
            if term_mass['mass'] is not None:
                ablation_note = "; ablation still active above 4 km/s" if term_mass['ablation_active'] else ""
                if term_mass['mass'] >= 0.01:
                    mass_str = "{:.3g} kg ({:.3g} - {:.3g} kg, 1 sigma)".format(term_mass['mass'], \
                        term_mass['mass_lo'], term_mass['mass_hi'])
                else:
                    mass_str = "{:.2f} g ({:.2f} - {:.2f} g, 1 sigma)".format(1000.0*term_mass['mass'], \
                        1000.0*term_mass['mass_lo'], 1000.0*term_mass['mass_hi'])
                out_str += ("  Terminal mass   = {:s} (Gamma*A = {:.2f}, " \
                    + "rho_m = {:.0f} kg/m^3{:s})\n").format(mass_str, term_mass['gamma_a'], \
                    term_mass['bulk_density'], ablation_note)
            else:
                out_str += "  Terminal mass   = not estimated ({:s})\n".format(term_mass['reason'])

            # Write pre-atmospheric air-column drag correction details
            pre_atm = getattr(self, 'pre_atm_info', None)
            if pre_atm is None:
                pre_atm = drag_fit.preAtmosphericVelocity()

            if pre_atm['air_col'] > 0.0:
                dv_applied = float(getattr(self, 'dv_pre_atm', 0.0))
                out_str += "\n"
                out_str += "Pre-atmospheric air-column drag correction:\n"
                out_str += "  Air column      = {:.3e} kg/m^2 (K_0*Sigma = {:.3e})\n".format( \
                    pre_atm['air_col'], pre_atm['k0_col'])
                if dv_applied > 0.0:
                    out_str += ("  Velocity corr.  = {:+.1f} m/s ({:.3f}%), v_inf = {:.4f} km/s " \
                        + "(applied to orbit)\n").format(dv_applied, \
                        100.0*dv_applied/max(pre_atm['v_beg'], 1.0), (pre_atm['v_beg'] + dv_applied)/1000.0)
                else:
                    reason = pre_atm['reason']
                    if (reason is None) and (not getattr(self, 'pre_atm_correction', True)):
                        reason = "disabled by user"
                    elif (reason is None) and (self.v_init_ht is not None):
                        reason = "v_init_ht override active"
                    elif reason is None:
                        reason = "not applied"
                    out_str += ("  Velocity corr.  = {:+.1f} m/s ({:.3f}%) upper bound " \
                        + "(not applied to orbit: {:s})\n").format(pre_atm['dv'], 100.0*pre_atm['dv_frac'], \
                        reason)

            # List detected sudden K changes (potential fragmentation episodes)
            if drag_changes:
                out_str += "\n"
                out_str += "Detected sudden K changes (potential fragmentations):\n"
                for idx_ev, ev in enumerate(drag_changes):
                    signif_str = " ({:.1f} sigma)".format(ev['signif']) if ev['signif'] > 0.0 else ""
                    out_str += ("  {:d}. h = {:6.2f} km ({:.1f} - {:.1f} km), P_dyn = {:s}, " \
                        + "K x{:.2f}{:s}\n").format(idx_ev + 1, ev['ht']/1000.0, ev['ht_beg']/1000.0, \
                        ev['ht_end']/1000.0, _formatPressure(ev['dyn_pres']), ev['k_ratio'], signif_str)

            # List the knots of K at the flares, and the fit without them
            out_str += self._flareKnotsReport()

            # List unobserved zero-station gaps and their early/late jump timing bounds
            if drag_fit.gap_uncertainties:
                out_str += "\n"
                out_str += "Unobserved gaps (assumed drag, no station coverage):\n"
                for idx_g, gap in enumerate(drag_fit.gap_uncertainties):
                    gap_km = (gap['len_end'] - gap['len_beg'])/1000.0
                    dt_ms = 1000.0*gap['dt_span']
                    out_str += ("  {:d}. h = {:6.2f} -> {:6.2f} km ({:4.1f} km), " \
                        + "t = {:5.2f} -> {:5.2f} s, d(ln K) = {:+.2f}, " \
                        + "jump timing bound = +/-{:.1f} ms\n").format(idx_g + 1, gap['ht_beg']/1000.0, \
                        gap['ht_end']/1000.0, gap_km, gap['time_beg'], gap['time_end'], \
                        gap['log_k_growth'], 0.5*dt_ms)

            # Report dark-flight initial conditions for potential meteorite falls (h_end < 35 km, m > 10 g)
            stations_fixed = getattr(self, 'orbit_los_success', True) is False
            df_state = drag_fit.terminalDarkFlightState(stations_fixed=stations_fixed)
            if df_state is not None:
                out_str += "\n"
                out_str += "Dark-flight initial state (terminal height < 35 km, terminal mass > 10 g):\n"
                out_str += "  Time            = {:s} UTC (t = {:.3f} s)\n".format( \
                    str(jd2Date(df_state['jd'], dt_obj=True)), df_state['time'])
                out_str += "  Lat (+N)        = {:>11.6f} deg\n".format(np.degrees(df_state['lat']))
                out_str += "  Lon (+E)        = {:>11.6f} deg\n".format(np.degrees(df_state['lon']))
                out_str += "  Ht MSL          = {:>11.2f} m ({:.2f} km)\n".format(df_state['ht'], \
                    df_state['ht']/1000.0)
                out_str += "  Radiant azim    = {:>10.5f} deg (+E of due N, ground-fixed)\n".format( \
                    np.degrees(df_state['azim']))
                out_str += "  Radiant alt     = {:>10.5f} deg (above horizon, ground-fixed)\n".format( \
                    np.degrees(df_state['elev']))
                out_str += "  Terminal speed  = {:>8.3f} km/s (ground-relative; inertial = {:.3f} km/s)\n" \
                    .format(df_state['vel_gnd']/1000.0, df_state['vel']/1000.0)
                out_str += ("  Ballistic coeff = {:.3e} m^2/kg ({:.3e} - {:.3e} m^2/kg, 1 sigma)\n") \
                    .format(df_state['k_end'], df_state['k_end_lo'], df_state['k_end_hi'])
                out_str += ("  Terminal mass   = {:.3g} kg ({:.3g} - {:.3g} kg, 1 sigma; " \
                    + "Gamma*A = {:.2f}, rho_m = {:.0f} kg/m^3)\n").format(df_state['mass'], \
                    df_state['mass_lo'], df_state['mass_hi'], df_state['gamma_a'], df_state['bulk_density'])

                # Report single-body ablation state propagated down to 3 km/s when still above target speed
                df_end = df_state.get('darkflight_end')
                if (df_end is not None) and df_end['propagated']:
                    stop_note = ""
                    if df_end['stop_reason'] == 'height':
                        stop_note = "; stopped at {:.1f} km height limit".format(df_end['ht_min']/1000.0)
                    elif df_end['stop_reason'] != 'velocity':
                        stop_note = "; stopped ({:s})".format(df_end['stop_reason'])
                    out_str += "\n"
                    out_str += ("Dark-flight state propagated to {:.1f} km/s " \
                        + "(single-body ablation, sigma = {:.4g} s^2/km^2{:s}):\n").format( \
                        df_end['v_target']/1000.0, df_end['sigma']*1e6, stop_note)
                    out_str += "  Time            = {:s} UTC (t = {:.3f} s, dt = +{:.3f} s)\n".format( \
                        str(jd2Date(df_end['jd'], dt_obj=True)), df_end['time'], df_end['dt'])
                    out_str += "  Lat (+N)        = {:>11.6f} deg\n".format(np.degrees(df_end['lat']))
                    out_str += "  Lon (+E)        = {:>11.6f} deg\n".format(np.degrees(df_end['lon']))
                    out_str += "  Ht MSL          = {:>11.2f} m ({:.2f} km)\n".format(df_end['ht'], \
                        df_end['ht']/1000.0)
                    out_str += "  Radiant azim    = {:>10.5f} deg (+E of due N, ground-fixed)\n".format( \
                        np.degrees(df_end['azim']))
                    out_str += "  Radiant alt     = {:>10.5f} deg (above horizon, ground-fixed)\n".format( \
                        np.degrees(df_end['elev']))
                    out_str += ("  End speed       = {:>8.3f} km/s (ground-relative; " \
                        + "decel = {:.3f} km/s^2)\n").format(df_end['vel_gnd']/1000.0, \
                        df_end['decel']/1000.0)
                    out_str += ("  Ballistic coeff = {:.3e} m^2/kg ({:.3e} - {:.3e} m^2/kg, 1 sigma)\n") \
                        .format(df_end['k_end'], df_end['k_end_lo'], df_end['k_end_hi'])
                    out_str += ("  Final mass      = {:.3g} kg ({:.3g} - {:.3g} kg, 1 sigma; " \
                        + "Gamma*A = {:.2f}, rho_m = {:.0f} kg/m^3)\n").format(df_end['mass'], \
                        df_end['mass_lo'], df_end['mass_hi'], df_state['gamma_a'], df_state['bulk_density'])
                    end_lo = df_end['end_lo']
                    end_hi = df_end['end_hi']
                    out_str += ("  -1 sigma end    = Lat {:>10.6f} deg, Lon {:>11.6f} deg, " \
                        + "Ht {:>6.2f} km (v = {:.2f} km/s, m = {:.3g} kg, K = {:.3e} m^2/kg)\n").format( \
                        np.degrees(end_lo['lat']), np.degrees(end_lo['lon']), end_lo['ht']/1000.0, \
                        end_lo['vel_gnd']/1000.0, end_lo['mass'], end_lo['k_end'])
                    out_str += ("  +1 sigma end    = Lat {:>10.6f} deg, Lon {:>11.6f} deg, " \
                        + "Ht {:>6.2f} km (v = {:.2f} km/s, m = {:.3g} kg, K = {:.3e} m^2/kg)\n").format( \
                        np.degrees(end_hi['lat']), np.degrees(end_hi['lon']), end_hi['ht']/1000.0, \
                        end_hi['vel_gnd']/1000.0, end_hi['mass'], end_hi['k_end'])

            out_str += "\n"

        ######################################################################################################

        ### Write information about stations ###
        ######################################################################################################
        out_str += "Stations\n"
        out_str += "--------\n"

        out_str += "            ID, Ignored, Lon +E (deg), Lat +N (deg),  Ht (m), Jacchia a1, Jacchia a2,  Beg Ht (m),  End Ht (m), +/- Obs ang (deg), +/- V (m), +/- H (m), Persp. angle (deg), Weight, FOV Beg, FOV End, Comment\n"
        
        for obs in self.observations:

            station_info = []
            station_info.append("{:>14s}".format(str(obs.station_id)))
            station_info.append("{:>7s}".format(str(obs.ignore_station)))
            station_info.append("{:>12.6f}".format(np.degrees(obs.lon)))
            station_info.append("{:>12.6f}".format(np.degrees(obs.lat)))
            station_info.append("{:>7.2f}".format(obs.ele))
            jacchia_fit = obs.jacchia_fit
            if jacchia_fit is None:
                jacchia_fit = [0, 0]
            station_info.append("{:>10.6f}".format(jacchia_fit[0]))
            station_info.append("{:>10.6f}".format(jacchia_fit[1]))
            station_info.append("{:>11.2f}".format(obs.rbeg_ele))
            station_info.append("{:>11.2f}".format(obs.rend_ele))
            station_info.append("{:>17.6f}".format(np.degrees(obs.ang_res_std)))
            station_info.append("{:>9.2f}".format(obs.v_res_rms))
            station_info.append("{:>9.2f}".format(obs.h_res_rms))
            station_info.append("{:>18.2f}".format(np.degrees(obs.incident_angle)))

            if obs.weight is not None:
                station_info.append("{:>6.4f}".format(obs.weight))
            else:
                station_info.append("{:>6s}".format('None'))

            station_info.append("{:>7s}".format(str(obs.fov_beg)))
            station_info.append("{:>7s}".format(str(obs.fov_end)))
            station_info.append("{:s}".format(str(obs.comment)))



            out_str += ", ".join(station_info) + "\n"
        
        ######################################################################################################

        out_str += "\n"

        ### Write information about individual points ###
        ######################################################################################################
        out_str += "Points\n"
        out_str += "------\n"


        out_str += " No, "
        out_str += "    Station ID, "
        out_str += " Ignore, "
        out_str += " Time (s), "
        out_str += "                  JD, "
        out_str += "    meas1, "
        out_str += "    meas2, "
        out_str += "Azim +E of due N (deg), "
        out_str += "Alt (deg), "
        out_str += "Azim line (deg), "
        out_str += "Alt line (deg), "
        out_str += "RA obs (deg), "
        out_str += "Dec obs (deg), "
        out_str += "RA line (deg), "
        out_str += "Dec line (deg), "
        out_str += "      X (m), "
        out_str += "      Y (m), "
        out_str += "      Z (m), "
        out_str += "Latitude (deg), "
        out_str += "Longitude (deg), "
        out_str += "Height (m), "
        out_str += " Range (m), "
        out_str += "Length (m), "
        out_str += "State vect dist (m), "
        out_str += "  Lag (m), "
        out_str += "Vel (m/s), "
        out_str += "Vel prev avg (m/s), "
        out_str += "H res (m), "
        out_str += "V res (m), "
        out_str += "Ang res (asec), "
        out_str += "AppMag, "
        out_str += "AbsMag"
        out_str += "\n"

        # Go through observation from all stations
        for obs in self.observations:

            # Go through all observed points
            for i in range(obs.kmeas):

                point_info = []

                point_info.append("{:3d}".format(i))

                point_info.append("{:>14s}".format(str(obs.station_id)))

                point_info.append("{:>7d}".format(obs.ignore_list[i]))
                
                point_info.append("{:9.6f}".format(obs.time_data[i]))
                point_info.append("{:20.12f}".format(obs.JD_data[i]))

                point_info.append("{:9.5f}".format(np.degrees(obs.meas1[i])))
                point_info.append("{:9.5f}".format(np.degrees(obs.meas2[i])))

                point_info.append("{:22.5f}".format(np.degrees(obs.azim_data[i])))
                point_info.append("{:9.5f}".format(np.degrees(obs.elev_data[i])))

                point_info.append("{:15.5f}".format(np.degrees(obs.model_azim[i])))
                point_info.append("{:14.5f}".format(np.degrees(obs.model_elev[i])))

                point_info.append("{:12.5f}".format(np.degrees(obs.ra_data[i])))
                point_info.append("{:+13.5f}".format(np.degrees(obs.dec_data[i])))

                point_info.append("{:13.5f}".format(np.degrees(obs.model_ra[i])))
                point_info.append("{:+14.5f}".format(np.degrees(obs.model_dec[i])))

                point_info.append("{:11.2f}".format(obs.model_eci[i][0]))
                point_info.append("{:11.2f}".format(obs.model_eci[i][1]))
                point_info.append("{:11.2f}".format(obs.model_eci[i][2]))

                point_info.append("{:14.6f}".format(np.degrees(obs.model_lat[i])))
                point_info.append("{:+15.6f}".format(np.degrees(obs.model_lon[i])))
                point_info.append("{:10.2f}".format(obs.model_ht[i]))
                point_info.append("{:10.2f}".format(obs.model_range[i]))

                point_info.append("{:10.2f}".format(obs.length[i]))
                point_info.append("{:19.2f}".format(obs.state_vect_dist[i]))
                point_info.append("{:9.2f}".format(obs.lag[i]))

                point_info.append("{:9.2f}".format(obs.velocities[i]))
                point_info.append("{:18.2f}".format(obs.velocities_prev_point[i]))

                point_info.append("{:9.2f}".format(obs.h_residuals[i]))
                point_info.append("{:9.2f}".format(obs.v_residuals[i]))
                point_info.append("{:14.2f}".format(3600*np.degrees(obs.ang_res[i])))

                if obs.magnitudes is not None:

                    # Write the magnitude
                    if obs.magnitudes[i] is not None:
                        point_info.append("{:+6.2f}".format(obs.magnitudes[i]))
                    else:
                        point_info.append("{:>6s}".format('None'))

                    # Write the magnitude
                    if obs.absolute_magnitudes[i] is not None:
                        point_info.append("{:+6.2f}".format(obs.absolute_magnitudes[i]))
                    else:
                        point_info.append("{:>6s}".format('None'))

                else:
                    point_info.append("{:>6s}".format('None'))
                    point_info.append("{:>6s}".format('None'))





                out_str += ", ".join(point_info) + "\n"


        ######################################################################################################


        out_str += "\n"

        out_str += "Notes\n"
        out_str += "-----\n"
        out_str += "- Points that have not been taken into consideration when computing the trajectory have '1' in the 'Ignore' column.\n"
        out_str += "- The time already has time offsets applied to it.\n"
        out_str += "- 'meas1' and 'meas2' are given input points.\n"
        out_str += "- X, Y, Z are ECI (Earth-Centered Inertial) positions of projected lines of sight on the radiant line.\n"
        out_str += "- Zc is the observed zenith distance of the entry angle, while the Zg is the entry zenith distance corrected for Earth's gravity.\n"
        out_str += "- Latitude (deg) and Longitude (deg) are in WGS84 coordinates, while Height (m) is in the EGM96 datum. There values are coordinates of each point on the radiant line.\n"
        out_str += "- The Jacchia (1955) deceleration equation gives the velocity at the time t (s) as Vinit - a1*a2*exp(a2*t), and at the end if t is the largest time. It is fitted to the velocity of the drag fit if there is one, otherwise to the lag. For the stations, it is fitted to their lag.\n"
        out_str += "- Right ascension and declination in the table are given in the epoch of date for the corresponding JD, per every point.\n"
        out_str += "- 'RA and Dec obs' are the right ascension and declination calculated from the observed values, while the 'RA and Dec line' are coordinates of the lines of sight projected on the fitted radiant line. The coordinates are in the epoch of date, and NOT J2000!. 'Azim and alt line' are thus corresponding azimuthal coordinates.\n"
        out_str += "- 'Vel prev avg' is the average velocity including all previous points up to the given point. For the first 4 points this velocity is computed as the average velocity of those 4 points. \n"
        if uncertainties is not None:
            out_str += "- The number after +/- is the 1 sigma uncertainty, and the numbers in square brackets are the 95% confidence intervals. \n"
        if drag_fit is not None:
            out_str += "- The drag fit solves dv/dt = -K*rho*v_air^2 + g_along with non-decreasing K(L) " \
                + "jointly with station timing offsets.\n"
            out_str += "- K at the beginning and the end is that of the nominal fit without noise, with the " \
                + "95% range of the Monte Carlo runs.\n"
            out_str += "- Where the air thins along the path (ascending Earth-grazers), K may grow only as " \
                + "much as keeps the drag deceleration from growing. Segments at this limit are listed as " \
                + "the K growth limit, and K and the speed there are set by the limit, not by the " \
                + "measurements.\n"
            out_str += "- Terminal dynamic mass uses wmpl.Utils.Physics.ballisticCoeffMass and is reported " \
                + "only when the meteor decelerates deeply and K is well constrained.\n"

        # Add the date of the report and the commit of the WMPL which computed the solution
        out_str += "\n\n"
        out_str += reportFooter(wmpl_commit=getattr(self, 'wmpl_commit', None))
        solver_version = getattr(self, 'solver_version', None)
        if solver_version is not None:
            out_str += "Solver version: {:d} ({:s})\n".format(solver_version, \
                formatSolverVersion(solver_version))
        if verbose:
            self.log.info(out_str)

        # Save the report to a file
        if save_results:
            
            mkdirP(dir_path)

            with open(os.path.join(dir_path, file_name), 'w') as f:
                f.write(out_str)


        return out_str



    def savePlots(self, output_dir, file_name, show_plots=True, ret_figs=False):
        """ Show plots of the estimated trajectory. 
    
        Arguments:
            output_dir: [str] Path to the output directory.
            file_name: [str] File name which will be used for saving plots.

        Keyword_arguments:
            show_plots: [bools] Show the plots on the screen. True by default.
            ret_figs: [bool] If True, it will return a dictionary of figure handles for every plot. It will
                override the show_plots and set them to False, and it will not save any plots.

        Return:
            fig_pickle_dict: [dict] Dictionary of pickled figure handles for every plot. To unpickle the
                figure objects, run:
                    fig = pickle.loads(fig_pickle_dict[key])
                where key is the dictionary key, e.g. "lags_all".

        """

        if output_dir is None:
            output_dir = '.'

        if file_name is None:
            file_name = 'blank'


        # Dictionary which will hold figure handles for every plot
        fig_pickle_dict = {}

        # Override the status of saving commands if the figures should be returned
        save_results_prev_status = self.save_results
        if ret_figs:
            self.save_results = False
            show_plots = False

            

        # Get the first reference time
        t0 = min([obs.time_data[0] for obs in self.observations])

        # Plot spatial residuals per observing station
        for obs in sorted(self.observations, key=lambda x: x.rbeg_ele, reverse=True):

            ### PLOT SPATIAL RESIDUALS PER STATION ###
            ##################################################################################################

            # Plot vertical residuals
            plt.scatter(obs.time_data, obs.v_residuals, c='r', \
                label='Vertical, RMSD = {:.2f} m'.format(obs.v_res_rms), zorder=3, s=4, marker='o')

            # Plot horizontal residuals
            plt.scatter(obs.time_data, obs.h_residuals, c='b', \
                label='Horizontal, RMSD = {:.2f} m'.format(obs.h_res_rms), zorder=3, s=20, marker='+')

            # Mark ignored points
            if np.any(obs.ignore_list):

                ignored_times = obs.time_data[obs.ignore_list > 0]
                ignored_v_res = obs.v_residuals[obs.ignore_list > 0]
                ignored_h_res = obs.h_residuals[obs.ignore_list > 0]

                plt.scatter(ignored_times, ignored_v_res, facecolors='none', edgecolors='k', marker='o', \
                    zorder=3, s=20, label='Ignored points')
                plt.scatter(ignored_times, ignored_h_res, facecolors='none', edgecolors='k', marker='o', 
                    zorder=3, s=20)


            plt.title('Residuals, station ' + str(obs.station_id))
            plt.xlabel('Time (s)')
            plt.ylabel('Residuals (m)')

            plt.grid()

            plt.legend(prop={'size': LEGEND_TEXT_SIZE}, 
                       title="Looking down the trajectory:\nVert +up, Horiz +right.")
            plt.setp(plt.gca().get_legend().get_title(), fontsize=LEGEND_TEXT_SIZE)

            # Set the residual limits to +/-10m if they are smaller than that
            if (np.max(np.abs(obs.v_residuals)) < 10) and (np.max(np.abs(obs.h_residuals)) < 10):
                plt.ylim([-10, 10])


            # Pickle the figure
            if ret_figs:
                fig_pickle_dict["spatial_residuals_{:s}".format(str(obs.station_id))] \
                    = pickle.dumps(plt.gcf(), protocol=2)


            if self.save_results:
                savePlot(plt, file_name + '_' + str(obs.station_id) + '_spatial_residuals.' \
                    + self.plot_file_type, output_dir)

            if show_plots:
                plt.show()

            else:
                plt.clf()
                plt.close()

            ##################################################################################################


        # marker type, size multiplier
        markers = [
         ['x', 2 ],
         ['+', 8 ],
         ['o', 1 ],
         ['s', 1 ],
         ['d', 1 ],
         ['v', 1 ],
         ['*', 1.5 ],
         ]
         
        if self.plot_all_spatial_residuals:


            ### PLOT ALL SPATIAL RESIDUALS VS. TIME ###
            ##################################################################################################

            for obs in sorted(self.observations, key=lambda x: x.rbeg_ele, reverse=True):

                # Plot vertical residuals
                vres_plot = plt.scatter(obs.time_data, obs.v_residuals, marker='o', s=4, \
                    label='{:s}, vertical, RMSD = {:.2f} m'.format(str(obs.station_id), obs.v_res_rms), \
                    zorder=3)

                # Plot horizontal residuals
                plt.scatter(obs.time_data, obs.h_residuals, c=vres_plot.get_facecolor(), marker='+', \
                    label='{:s}, horizontal, RMSD = {:.2f} m'.format(str(obs.station_id), obs.h_res_rms), \
                    zorder=3)

                # Mark ignored points
                if np.any(obs.ignore_list):

                    ignored_times = obs.time_data[obs.ignore_list > 0]
                    ignored_v_res = obs.v_residuals[obs.ignore_list > 0]
                    ignored_h_res = obs.h_residuals[obs.ignore_list > 0]

                    plt.scatter(ignored_times, ignored_v_res, facecolors='none', edgecolors='k', marker='o', \
                        zorder=3, s=20)
                    plt.scatter(ignored_times, ignored_h_res, facecolors='none', edgecolors='k', marker='o', 
                        zorder=3, s=20)


            plt.title('All spatial residuals')
            plt.xlabel('Time (s)')
            plt.ylabel('Residuals (m)')

            plt.grid()

            plt.legend(prop={'size': LEGEND_TEXT_SIZE}, 
                       title="Looking down the trajectory:\nVert +up, Horiz +right.")
            plt.setp(plt.gca().get_legend().get_title(), fontsize=LEGEND_TEXT_SIZE)

            # Set the residual limits to +/-10m if they are smaller than that
            if np.max(np.abs(plt.gca().get_ylim())) < 10:
                plt.ylim([-10, 10])

            # Pickle the figure
            if ret_figs:
                fig_pickle_dict["all_spatial_residuals"] = pickle.dumps(plt.gcf(), protocol=2)

            if self.save_results:
                savePlot(plt, file_name + '_all_spatial_residuals.' + self.plot_file_type, output_dir)

            if show_plots:
                plt.show()

            else:
                plt.clf()
                plt.close()

            ##################################################################################################


            ### PLOT ALL SPATIAL RESIDUALS VS LENGTH ###
            ##################################################################################################

            for obs in sorted(self.observations, key=lambda x: x.rbeg_ele, reverse=True):

                # Plot vertical residuals
                vres_plot = plt.scatter(obs.state_vect_dist/1000, obs.v_residuals, marker='o', s=4, \
                    label='{:s}, vertical, RMSD = {:.2f} m'.format(str(obs.station_id), obs.v_res_rms), \
                    zorder=3)

                # Plot horizontal residuals
                plt.scatter(obs.state_vect_dist/1000, obs.h_residuals, c=vres_plot.get_facecolor(), 
                    marker='+', label='{:s}, horizontal, RMSD = {:.2f} m'.format(str(obs.station_id), \
                        obs.h_res_rms), zorder=3)

                # Mark ignored points
                if np.any(obs.ignore_list):

                    ignored_length = obs.state_vect_dist[obs.ignore_list > 0]
                    ignored_v_res = obs.v_residuals[obs.ignore_list > 0]
                    ignored_h_res = obs.h_residuals[obs.ignore_list > 0]

                    plt.scatter(ignored_length/1000, ignored_v_res, facecolors='none', edgecolors='k', \
                        marker='o', zorder=3, s=20)
                    plt.scatter(ignored_length/1000, ignored_h_res, facecolors='none', edgecolors='k', \
                        marker='o', zorder=3, s=20)


            plt.title('All spatial residuals')
            plt.xlabel('Length (km)')
            plt.ylabel('Residuals (m)')

            plt.grid()

            plt.legend(prop={'size': LEGEND_TEXT_SIZE}, 
                       title="Looking down the trajectory:\nVert +up, Horiz +right.")
            plt.setp(plt.gca().get_legend().get_title(), fontsize=LEGEND_TEXT_SIZE)

            # Set the residual limits to +/-10m if they are smaller than that
            if np.max(np.abs(plt.gca().get_ylim())) < 10:
                plt.ylim([-10, 10])

            # Pickle the figure
            if ret_figs:
                fig_pickle_dict["all_spatial_residuals_length"] = pickle.dumps(plt.gcf(), protocol=2)

            if self.save_results:
                savePlot(plt, file_name + '_all_spatial_residuals_length.' + self.plot_file_type, output_dir)

            if show_plots:
                plt.show()

            else:
                plt.clf()
                plt.close()


            ##################################################################################################



            ### PLOT TOTAL SPATIAL RESIDUALS VS LENGTH ###
            ##################################################################################################

            for i, obs in enumerate(sorted(self.observations, key=lambda x:x.rbeg_ele, reverse=True)):

                marker, size_multiplier = markers[i%len(markers)]

                # Compute total residuals, take the signs from vertical residuals
                tot_res = np.sign(obs.v_residuals)*np.hypot(obs.v_residuals, obs.h_residuals)

                # Plot total residuals
                plt.scatter(obs.state_vect_dist/1000, tot_res, marker=marker, s=10*size_multiplier, \
                    label='{:s}'.format(str(obs.station_id)), zorder=3)

                # Mark ignored points
                if np.any(obs.ignore_list):

                    ignored_length = obs.state_vect_dist[obs.ignore_list > 0]
                    ignored_tot_res = tot_res[obs.ignore_list > 0]

                    plt.scatter(ignored_length/1000, ignored_tot_res, facecolors='none', edgecolors='k', \
                        marker='o', zorder=3, s=20)


            plt.title('Total spatial residuals')
            plt.xlabel('Length (km)')
            plt.ylabel('Residuals (m), vertical sign')

            plt.grid()

            plt.legend(prop={'size': LEGEND_TEXT_SIZE})

            # Set the residual limits to +/-10m if they are smaller than that
            if np.max(np.abs(plt.gca().get_ylim())) < 10:
                plt.ylim([-10, 10])

            # Pickle the figure
            if ret_figs:
                fig_pickle_dict["total_spatial_residuals_length"] = pickle.dumps(plt.gcf(), protocol=2)

            if self.save_results:
                savePlot(plt, file_name + '_total_spatial_residuals_length.' + self.plot_file_type, \
                    output_dir)

            if show_plots:
                plt.show()

            else:
                plt.clf()
                plt.close()


            ##################################################################################################




        ### PLOT ALL TOTAL SPATIAL RESIDUALS VS HEIGHT ###
        ##################################################################################################

        for i, obs in enumerate(sorted(self.observations, key=lambda x:x.rbeg_ele, reverse=True)):

            marker, size_multiplier = markers[i%len(markers)]

            # Calculate root mean square of the total residuals
            total_res_rms = np.sqrt(obs.v_res_rms**2 + obs.h_res_rms**2)

            # Compute total residuals, take the signs from vertical residuals
            tot_res = np.sign(obs.v_residuals)*np.hypot(obs.v_residuals, obs.h_residuals)

            # Plot total residuals
            plt.scatter(tot_res, obs.meas_ht/1000, marker=marker, \
                s=10*size_multiplier, label='{:s}, RMSD = {:.2f} m'.format(str(obs.station_id), \
                total_res_rms), zorder=3)

            # Mark ignored points
            if np.any(obs.ignore_list):

                ignored_ht = obs.model_ht[obs.ignore_list > 0]
                ignored_tot_res = np.sign(obs.v_residuals[obs.ignore_list > 0])\
                    *np.hypot(obs.v_residuals[obs.ignore_list > 0], obs.h_residuals[obs.ignore_list > 0])


                plt.scatter(ignored_tot_res, ignored_ht/1000, facecolors='none', edgecolors='k', \
                    marker='o', zorder=3, s=20)


        plt.title('All spatial residuals')
        plt.xlabel('Total deviation (m)')
        plt.ylabel('Height (km)')

        plt.grid()

        plt.legend(prop={'size': LEGEND_TEXT_SIZE})

        # Set the residual limits to +/-10m if they are smaller than that
        if np.max(np.abs(plt.gca().get_xlim())) < 10:
            plt.gca().set_xlim([-10, 10])

        # Pickle the figure
        if ret_figs:
            fig_pickle_dict["all_spatial_total_residuals_height"] = pickle.dumps(plt.gcf(), protocol=2)

        if self.save_results:
            savePlot(plt, file_name + '_all_spatial_total_residuals_height.' + self.plot_file_type, \
                output_dir)

        if show_plots:
            plt.show()

        else:
            plt.clf()
            plt.close()


        ##################################################################################################




        # # Plot lag per observing station
        # for obs in sorted(self.observations, key=lambda x: x.rbeg_ele, reverse=True):
            
        #     ### PLOT LAG ###
        #     ##################################################################################################

        #     fig, ax1 = plt.subplots()

        #     # Extract lag points that were not ignored
        #     used_times = obs.time_data[obs.ignore_list == 0]
        #     used_lag = obs.lag[obs.ignore_list == 0]

        #     if not obs.ignore_station:

        #         # Plot the lag
        #         ax1.plot(used_lag, used_times, color='r', marker='x', label='Lag', zorder=3)

        #         # Plot the Jacchia fit
        #         ax1.plot(jacchiaLagFunc(obs.time_data, *obs.jacchia_fit), obs.time_data, color='b', 
        #             label='Jacchia fit', zorder=3)


        #     # Plot ignored lag points
        #     if np.any(obs.ignore_list):

        #         ignored_times = obs.time_data[obs.ignore_list > 0]
        #         ignored_lag = obs.lag[obs.ignore_list > 0]

        #         ax1.scatter(ignored_lag, ignored_times, c='k', marker='+', zorder=4, \
        #             label='Lag, ignored points')

            
        #     ax1.legend(prop={'size': LEGEND_TEXT_SIZE})

        #     plt.title('Lag, station ' + str(obs.station_id))
        #     ax1.set_xlabel('Lag (m)')
        #     ax1.set_ylabel('Time (s)')

        #     ax1.set_ylim(min(obs.time_data), max(obs.time_data))

        #     ax1.grid()

        #     ax1.invert_yaxis()

        #     # Set the height axis
        #     ax2 = ax1.twinx()
        #     ax2.set_ylim(min(obs.meas_ht)/1000, max(obs.meas_ht)/1000)
        #     ax2.set_ylabel('Height (km)')

        #     plt.tight_layout()

        #     if self.save_results:
        #         savePlot(plt, file_name + '_' + str(obs.station_id) + '_lag.' + self.plot_file_type, output_dir)

        #     if show_plots:
        #         plt.show()

        #     else:
        #         plt.clf()
        #         plt.close()


        #     ##################################################################################################


        # Generate a list of colors to use for markers
        colors, alpha = stationColors(len(self.observations))

        # Only use one type of markers if there are not a lot of stations
        plot_markers = ['x']

        # If there are more than 5 stations, change up markers
        if len(self.observations) > 5:
            plot_markers.append("+")


        # Sort observations by first height to preserve color linearity
        obs_ht_sorted = sorted(self.observations, key=lambda x: x.model_ht[0])


        ### PLOT ALL LAGS ###
        ######################################################################################################

        # Plot lags from each station on a single plot
        for i, obs in enumerate(obs_ht_sorted):

            # Extract lag points that were not ignored
            used_times = obs.time_data[obs.ignore_list == 0]
            used_lag = obs.lag[obs.ignore_list == 0]

            # Choose the marker
            marker = plot_markers[i%len(plot_markers)]

            # Plot the lag
            plt_handle = plt.plot(used_lag, used_times, marker=marker, label=str(obs.station_id), 
                zorder=3, markersize=3, color=colors[i], alpha=alpha)


            # Plot ignored lag points
            if np.any(obs.ignore_list):

                ignored_times = obs.time_data[obs.ignore_list > 0]
                ignored_lag = obs.lag[obs.ignore_list > 0]

                plt.scatter(ignored_lag, ignored_times, facecolors='k', edgecolors=plt_handle[0].get_color(), 
                    marker='o', s=8, zorder=4, label='{:s} ignored points'.format(str(obs.station_id)))



        # Plot the Jacchia fit on all observations
        if self.show_jacchia:
            
            time_all = np.sort(np.hstack([obs.time_data for obs in self.observations]))
            time_jacchia = np.linspace(np.min(time_all), np.max(time_all), 1000)

            # Take the lag from the beginning, where it is zero
            lag_jacchia = jacchiaLagFunc(time_jacchia, *self.jacchia_fit)
            plt.plot(lag_jacchia - lag_jacchia[0], time_jacchia, label='Jacchia fit', \
                zorder=3, color='k', alpha=0.5, linestyle="dashed")


        plt.title('Lags, all stations')

        plt.xlabel('Lag (m)')
        plt.ylabel('Time (s)')

        plt.legend(prop={'size': LEGEND_TEXT_SIZE})
        plt.grid()
        plt.gca().invert_yaxis()

        # Pickle the figure
        if ret_figs:
            fig_pickle_dict["lags_all"] = pickle.dumps(plt.gcf(), protocol=2)

        if self.save_results:
            savePlot(plt, file_name + '_lags_all.' + self.plot_file_type, output_dir)

        if show_plots:
            plt.show()

        else:
            plt.clf()
            plt.close()

        ######################################################################################################



        ### PLOT VELOCITY ###
        ######################################################################################################

        # Possible markers for velocity
        vel_markers = ['x', '+', '.', '2']

        fig, ax1 = plt.subplots()

        # Shade and hatch unobserved gap bands when a drag-coupled timing fit is available
        drag_fit_vel = getattr(self, 'drag_timing_fit', None)
        if drag_fit_vel is not None:
            _annotateDragPlot(ax1, drag_fit_vel, axis='y', coord='time')

        vel_max = -np.inf
        vel_min = np.inf

        ht_max = -np.inf
        ht_min = np.inf

        t_max = -np.inf
        t_min = np.inf

        # Take the axis limits from the used stations, or from all stations if all of them are ignored
        obs_lim_list = [obs for obs in obs_ht_sorted if not obs.ignore_station]
        if not obs_lim_list:
            obs_lim_list = obs_ht_sorted


        first_ignored_plot = True


        # Plot velocities from each observed site
        for i, obs in enumerate(obs_ht_sorted):

            # Mark ignored velocities
            if np.any(obs.ignore_list):

                # Extract data that is not ignored
                ignored_times = obs.time_data[1:][obs.ignore_list[1:] > 0]
                ignored_velocities = obs.velocities[1:][obs.ignore_list[1:] > 0]

                # Set the label only for the first occurrence
                if first_ignored_plot:

                    ax1.scatter(ignored_velocities/1000, ignored_times, facecolors='none', edgecolors='k', \
                        zorder=4, s=30, label='Ignored points')

                    first_ignored_plot = False

                else:
                    ax1.scatter(ignored_velocities/1000, ignored_times, facecolors='none', edgecolors='k', \
                        zorder=4, s=30)


            # Plot all point to point velocities
            ax1.scatter(obs.velocities[1:]/1000, obs.time_data[1:], marker=vel_markers[i%len(vel_markers)], 
                c=colors[i].reshape(1,-1), alpha=alpha, label='{:s}'.format(str(obs.station_id)), zorder=3)


            # Skip the ignored stations in the axis limits
            if obs not in obs_lim_list:
                continue

            # Determine the max/min velocity and height, as this is needed for plotting both height/time axes
            vel_max = max(np.nanmax(obs.velocities[1:]/1000), vel_max)
            vel_min = min(np.nanmin(obs.velocities[1:]/1000), vel_min)

            # Skip the NaN heights of an ignored station whose clock is far off
            if np.any(np.isfinite(obs.meas_ht)):
                ht_max = max(np.nanmax(obs.meas_ht), ht_max)
                ht_min = min(np.nanmin(obs.meas_ht), ht_min)

            t_max = max(np.max(obs.time_data), t_max)
            t_min = min(np.min(obs.time_data), t_min)


        # Overlay the physical drag fit velocity curve and MC 1-sigma band when available
        if drag_fit_vel is not None:
            in_gap = drag_fit_vel.n_stations_grid == 0
            for sel, ls, lbl in [(~in_gap, 'solid', 'Drag fit'), (in_gap, 'dashed', 'Drag fit (gap)')]:
                if not np.any(sel):
                    continue
                ax1.plot(np.where(sel, drag_fit_vel.vel_grid/1000.0, np.nan), \
                    np.where(sel, drag_fit_vel.time_grid, np.nan), color='k', linestyle=ls, linewidth=1.8, \
                    label=lbl, zorder=5)
            if (drag_fit_vel.mc_vel_lo is not None) and (drag_fit_vel.mc_vel_hi is not None):
                ax1.fill_betweenx(drag_fit_vel.time_grid, drag_fit_vel.mc_vel_lo/1000.0, \
                    drag_fit_vel.mc_vel_hi/1000.0, color='k', alpha=0.18, label='Drag fit 1 sigma (MC)', \
                    zorder=4)

        # Plot the velocity calculated from the Jacchia model
        if self.show_jacchia:
            t_vel = np.linspace(t_min, t_max, 1000)
            ax1.plot(jacchiaVelocityFunc(t_vel, self.jacchia_fit[0], self.jacchia_fit[1], self.v_init)/1000, \
                t_vel, label='Jacchia fit', alpha=0.5, color='k')

        plt.title('Velocity')
        ax1.set_xlabel('Velocity (km/s)')
        ax1.set_ylabel('Time (s)')

        ax1.legend(prop={'size': LEGEND_TEXT_SIZE})
        ax1.grid()

        # Set absolute limits for velocities
        vel_min = max(vel_min, -20)
        vel_max = min(vel_max, 100)

        # Set velocity limits to +/- 3 km/s
        ax1.set_xlim([vel_min - 3, vel_max + 3])

        # Set time axis limits
        ax1.set_ylim([t_min, t_max])
        ax1.invert_yaxis()

        # Set the height axis
        ax2 = ax1.twinx()
        ax2.set_ylim(ht_min/1000, ht_max/1000)
        ax2.set_ylabel('Height (km)')

        plt.tight_layout()


        # Pickle the figure
        if ret_figs:
            fig_pickle_dict["velocities"] = pickle.dumps(plt.gcf(), protocol=2)

        if self.save_results:
            savePlot(plt, file_name + '_velocities.' + self.plot_file_type, output_dir)

        if show_plots:
            plt.show()

        else:
            plt.clf()
            plt.close()

        ######################################################################################################


        ### PLOT DISTANCE FROM RADIANT STATE VECTOR POSITION ###
        ######################################################################################################

        fig, ax1 = plt.subplots()

        for i, obs in enumerate(obs_ht_sorted):

            # Extract points that were not ignored
            used_times = obs.time_data[obs.ignore_list == 0]
            used_dists = obs.state_vect_dist[obs.ignore_list == 0]

            # Choose the marker
            marker = plot_markers[i%len(plot_markers)]

            plt_handle = ax1.plot(used_dists/1000, used_times, marker=marker, label=str(obs.station_id), \
                zorder=3, markersize=3, color=colors[i], alpha=alpha)


            # Plot ignored points
            if np.any(obs.ignore_list):
 
                ignored_times = obs.time_data[obs.ignore_list > 0]
                ignored_dists = obs.state_vect_dist[obs.ignore_list > 0]

                ax1.scatter(ignored_dists/1000, ignored_times, facecolors='k', 
                    edgecolors=plt_handle[0].get_color(), marker='o', s=8, zorder=5, \
                    label='{:s} ignored points'.format(str(obs.station_id)))



        # Add the fitted velocity line
        if self.velocity_fit is not None:

            # Get time data range
            t_min = min([np.min(obs.time_data) for obs in obs_lim_list])
            t_max = max([np.max(obs.time_data) for obs in obs_lim_list])

            t_range = np.linspace(t_min, t_max, 100)

            ax1.plot(lineFunc(t_range, *self.velocity_fit)/1000, t_range, label='Velocity fit', \
                linestyle='--', alpha=0.5, zorder=3)


        title = "Distances from state vector"
        if self.estimate_timing_vel:
            if self.timing_res is None:
                title += ", Time residuals not calculated"
            else:
                title += ", Time residuals = {:.3e} s".format(self.timing_res)

        plt.title(title)

        ax1.set_ylabel('Time (s)')
        ax1.set_xlabel('Distance from state vector (km)')
        
        ax1.legend(prop={'size': LEGEND_TEXT_SIZE})
        ax1.grid()
        
        # Set time axis limits
        ax1.set_ylim([t_min, t_max])
        ax1.invert_yaxis()

        # Set the height axis
        ax2 = ax1.twinx()
        ax2.set_ylim(ht_min/1000, ht_max/1000)
        ax2.set_ylabel('Height (km)')


        # Pickle the figure
        if ret_figs:
            fig_pickle_dict["lengths"] = pickle.dumps(plt.gcf(), protocol=2)

        if self.save_results:
            savePlot(plt, file_name + '_lengths.' + self.plot_file_type, output_dir)


        if show_plots:
            plt.show()

        else:
            plt.clf()
            plt.close()

        ######################################################################################################


        ### Plot lat/lon of the meteor ###
        try:
            # Calculate mean latitude and longitude of all meteor points
            met_lon_mean = meanAngle([x for obs in self.observations for x in obs.meas_lon])
            met_lat_mean = meanAngle([x for obs in self.observations for x in obs.meas_lat])


            # Put coordinates of all sites and the meteor in the one list
            lat_list = [obs.lat for obs in self.observations]
            lat_list.append(met_lat_mean)
            lon_list = [obs.lon for obs in self.observations]
            lon_list.append(met_lon_mean)

            # Put edge points of the meteor in the list
            lat_list.append(self.rbeg_lat)
            lon_list.append(self.rbeg_lon)
            lat_list.append(self.rend_lat)
            lon_list.append(self.rend_lon)
            lat_list.append(self.orbit.lat_ref)
            lon_list.append(self.orbit.lon_ref)


            # Init the map
            m = GroundMap(lat_list, lon_list, border_size=50, color_scheme='light')


            # Create a list of unique stations names, such that if there are multiple stations with identical
            # coordinates but only differ in the suffix, they will be plotted as one station
            station_name_mapping = {}
            for i, obs in enumerate(self.observations):

                # If the station is already in the mapping, skip it
                if obs.station_id in station_name_mapping:
                    continue

                # Check if there are duplicate coordinates
                for obs2 in self.observations[i+1:]:

                    if (obs.lat == obs2.lat) and (obs.lon == obs2.lon):

                        # Only take the common part of the two station names
                        common_name = os.path.commonprefix([obs.station_id, obs2.station_id])

                        # Strip "_" from the end of the common name
                        common_name = common_name.rstrip("_")

                        # Get the difference between the two station names
                        diff1 = obs.station_id[len(common_name):]
                        diff2 = obs2.station_id[len(common_name):]

                        # If the difference is e.g. _1, _2, _3, etc., it is a suffix
                        # Strip out _
                        # This will catch duplicates such as USL00N and USL00N_2
                        if (str(diff1).startswith("_") or str(diff2).startswith("_")) \
                            and ((diff1.strip("_").isdigit()) or (diff2.strip("_").isdigit())):
                        
                            station_name_mapping[obs.station_id] = common_name
                            station_name_mapping[obs2.station_id] = common_name


                # If the station is not in the mapping, add it
                if obs.station_id not in station_name_mapping:
                    station_name_mapping[obs.station_id] = obs.station_id
                        



            # Plot locations of all stations and measured positions of the meteor
            plotted_codes = []
            for i, obs in enumerate(sorted(self.observations, key=lambda x:np.min(x.state_vect_dist), reverse=False)):

                # Plot measured points
                m.plot(obs.meas_lat[obs.ignore_list == 0], obs.meas_lon[obs.ignore_list == 0], c='r')

                # Plot ignored points
                if np.any(obs.ignore_list != 0):
                    m.scatter(obs.meas_lat[obs.ignore_list != 0], obs.meas_lon[obs.ignore_list != 0], c='k', \
                        marker='x', s=5, alpha=0.5)
                    


                station_name = station_name_mapping[obs.station_id]

                # If the station ID is already plotted, skip it
                if station_name in plotted_codes:
                    continue

                # Extract marker type and size multiplier
                marker, sm = markers[i%len(markers)]

                # Plot stations
                m.scatter(obs.lat, obs.lon, s=sm*10, label=str(station_name), marker=marker)
                    
                # Add the station to the list of plotted stations
                plotted_codes.append(station_name)



            # Plot a point marking the final point of the meteor
            m.scatter(self.htmin_lat, self.htmin_lon, c='k', marker='+', s=50, alpha=0.75, label='Lowest height')


            # If there are more than 10 observations, make the legend font smaller
            legend_font_size = LEGEND_TEXT_SIZE
            if len(self.observations) >= 10:
                legend_font_size = 5

            plt.legend(loc='upper left', prop={'size': legend_font_size})



            # Pickle the figure
            if ret_figs:
                fig_pickle_dict["ground_track"] = pickle.dumps(plt.gcf(), protocol=2)

            if self.save_results:
                savePlot(plt, file_name + '_ground_track.' + self.plot_file_type, output_dir)

            if show_plots:
                plt.show()

            else:
                plt.clf()
                plt.close()

        except:
            pass            
        ######################################################################################################

        ### Plot lat/lon of the meteor using OSM ###
        ######################################################################################################
            
        if (self.enable_OSM_plot):
            try:
                from wmpl.Utils.PlotMap_OSM import OSMMap

                # Calculate mean latitude and longitude of all meteor points
                met_lon_mean = meanAngle([x for obs in self.observations for x in obs.meas_lon])
                met_lat_mean = meanAngle([x for obs in self.observations for x in obs.meas_lat])


                # Put coordinates of all sites and the meteor in the one list
                lat_list = [obs.lat for obs in self.observations]
                lat_list.append(met_lat_mean)
                lon_list = [obs.lon for obs in self.observations]
                lon_list.append(met_lon_mean)

                # Put edge points of the meteor in the list
                lat_list.append(self.rbeg_lat)
                lon_list.append(self.rbeg_lon)
                lat_list.append(self.rend_lat)
                lon_list.append(self.rend_lon)
                lat_list.append(self.orbit.lat_ref)
                lon_list.append(self.orbit.lon_ref)

                # Init the map
                m = OSMMap(lat_list, lon_list, border_size=50, color_scheme='light')


                # Plot locations of all stations and measured positions of the meteor
                for i, obs in enumerate(sorted(self.observations, key=lambda x:x.rbeg_ele, reverse=True)):

                    # Extract marker type and size multiplier
                    marker, sm = markers[i%len(markers)]

                    # Plot stations
                    m.scatter(obs.lat, obs.lon, s=sm*10, label=str(obs.station_id), marker=marker)

                    # Plot measured points
                    m.plot(obs.meas_lat[obs.ignore_list == 0], obs.meas_lon[obs.ignore_list == 0], c='r')

                    # Plot ignored points
                    if np.any(obs.ignore_list != 0):
                        m.scatter(obs.meas_lat[obs.ignore_list != 0], obs.meas_lon[obs.ignore_list != 0], c='k', \
                            marker='x', s=5, alpha=0.5)



                # Plot a point marking the final point of the meteor
                m.scatter(self.rend_lat, self.rend_lon, c='k', marker='+', s=50, alpha=0.75, label='Lowest height')


                # If there are more than 10 observations, make the legend font smaller
                legend_font_size = LEGEND_TEXT_SIZE
                if len(self.observations) >= 10:
                    legend_font_size = 5

                plt.legend(loc='upper left', prop={'size': legend_font_size})



                # Pickle the figure
                if ret_figs:
                    fig_pickle_dict["OSM_ground_track"] = pickle.dumps(plt.gcf(), protocol=2)

                if self.save_results:
                    savePlot(plt, file_name + '_OSM_ground_track.' + self.plot_file_type, output_dir)

                if show_plots:
                    plt.show()

                else:
                    plt.clf()
                    plt.close()            
            except:
                self.log.info('OSM plots not available')
                pass
        ######################################################################################################


        # # Plot angular residuals for every station separately
        # for obs in sorted(self.observations, key=lambda x: x.rbeg_ele, reverse=True):

        #     # Calculate residuals in arcseconds
        #     res = np.degrees(obs.ang_res)*3600

        #     # Mark ignored points
        #     if np.any(obs.ignore_list):

        #         ignored_times = obs.time_data[obs.ignore_list > 0]
        #         ignored_residuals = res[obs.ignore_list > 0]

        #         plt.scatter(ignored_times, ignored_residuals, facecolors='none', edgecolors='k', s=20, \
        #             zorder=4, label='Ignored points')


        #     # Calculate the RMSD of the residuals in arcsec
        #     res_rms = np.degrees(obs.ang_res_std)*3600

        #     # Plot residuals
        #     plt.scatter(obs.time_data, res, label='Angle, RMSD = {:.2f}"'.format(res_rms), s=2, zorder=3)


        #     plt.title('Observed vs. Radiant LoS Residuals, station ' + str(obs.station_id))
        #     plt.ylabel('Angle (arcsec)')
        #     plt.xlabel('Time (s)')

        #     # The lower limit is always at 0
        #     plt.ylim(ymin=0)

        #     plt.grid()
        #     plt.legend(prop={'size': LEGEND_TEXT_SIZE})

        #     if self.save_results:
        #         savePlot(plt, file_name + '_' + str(obs.station_id) + '_angular_residuals.' \
        #             + self.plot_file_type, output_dir)

        #     if show_plots:
        #         plt.show()

        #     else:
        #         plt.clf()
        #         plt.close()


        # Plot angular residuals from all stations
        first_ignored_plot = True
        for i, obs in enumerate(sorted(self.observations, key=lambda x:x.rbeg_ele, reverse=True)):

            # Extract marker type and size multiplier
            marker, sm = markers[i%len(markers)]

            # Calculate residuals in arcseconds
            res = np.degrees(obs.ang_res)*3600

            # Mark ignored points
            if np.any(obs.ignore_list):

                ignored_times = obs.time_data[obs.ignore_list > 0]
                ignored_residuals = res[obs.ignore_list > 0]

                # Plot the label only for the first occurrence
                if first_ignored_plot:
                    
                    plt.scatter(ignored_times, ignored_residuals, facecolors='none', edgecolors='k', s=20, \
                        zorder=4, label='Ignored points')

                    first_ignored_plot = False

                else:
                    plt.scatter(ignored_times, ignored_residuals, facecolors='none', edgecolors='k', s=20, \
                        zorder=4)


            # Calculate the RMS of the residuals in arcsec
            res_rms = np.degrees(obs.ang_res_std)*3600

            # Plot residuals
            plt.scatter(obs.time_data, res, s=10*sm, zorder=3, label=str(obs.station_id) + \
                ', RMSD = {:.2f}"'.format(res_rms), marker=marker)


        plt.title('Observed vs. Radiant LoS Residuals, all stations')
        plt.ylabel('Angle (arcsec)')
        plt.xlabel('Time (s)')

        # The lower limit is always at 0
        plt.ylim(ymin=0)

        plt.grid()
        plt.legend(prop={'size': LEGEND_TEXT_SIZE})

        # Pickle the figure
        if ret_figs:
            fig_pickle_dict["all_angular_residuals"] = pickle.dumps(plt.gcf(), protocol=2)

        if self.save_results:
            savePlot(plt, file_name + '_all_angular_residuals.' + self.plot_file_type, output_dir)

        if show_plots:
            plt.show()

        else:
            plt.clf()
            plt.close()



        ######################################################################################################

        ### PLOT ABSOLUTE MAGNITUDES VS TIME, IF ANY ###

        first_ignored_plot = True
        if np.any([obs.absolute_magnitudes is not None for obs in self.observations]):

            # Go through all observations
            for obs in sorted(self.observations, key=lambda x: x.rbeg_ele, reverse=True):

                # Check if the absolute magnitude was given
                if obs.absolute_magnitudes is not None:

                    # Filter out None absolute magnitudes
                    filter_mask = np.array([abs_mag is not None for abs_mag in obs.absolute_magnitudes])

                    # Extract data that is not ignored
                    used_times = obs.time_data[filter_mask & (obs.ignore_list == 0)]
                    used_magnitudes = obs.absolute_magnitudes[filter_mask & (obs.ignore_list == 0)]

                    # Filter out magnitudes fainter than mag 8
                    mag_mask = np.array([abs_mag < 8 for abs_mag in used_magnitudes])
                    
                    # Avoid crash if no magnitudes exceed the threshold
                    if np.any(mag_mask):
                        used_times = used_times[mag_mask]
                        used_magnitudes = used_magnitudes[mag_mask]

                    else:
                        continue


                    plt_handle = plt.plot(used_times, used_magnitudes, marker='x', \
                        label=str(obs.station_id), zorder=3)

                    # Mark ignored absolute magnitudes
                    if np.any(obs.ignore_list):

                        # Extract data that is ignored
                        ignored_times = obs.time_data[filter_mask & (obs.ignore_list > 0)]
                        ignored_magnitudes = obs.absolute_magnitudes[filter_mask & (obs.ignore_list > 0)]

                        plt.scatter(ignored_times, ignored_magnitudes, facecolors='k', \
                            edgecolors=plt_handle[0].get_color(), marker='o', s=8, zorder=4)


            # Overlay unobserved gaps, peak dynamic pressure and detected sudden K changes when available
            drag_fit_lc = getattr(self, 'drag_timing_fit', None)
            if drag_fit_lc is not None:
                _annotateDragPlot(plt.gca(), drag_fit_lc, axis='x', coord='time', mark_events=True)

            plt.xlabel('Time (s)')
            plt.ylabel('Absolute magnitude')

            plt.gca().invert_yaxis()

            plt.legend(prop={'size': LEGEND_TEXT_SIZE})

            plt.grid()

            # Pickle the figure
            if ret_figs:
                fig_pickle_dict["abs_mag"] = pickle.dumps(plt.gcf(), protocol=2)

            if self.save_results:
                savePlot(plt, file_name + '_abs_mag.' + self.plot_file_type, output_dir)

            if show_plots:
                plt.show()

            else:
                plt.clf()
                plt.close()


        ######################################################################################################


        ### PLOT ABSOLUTE MAGNITUDES VS HEIGHT, IF ANY ###

        first_ignored_plot = True
        if np.any([obs.absolute_magnitudes is not None for obs in self.observations]):

            # Go through all observations
            for obs in sorted(self.observations, key=lambda x: x.rbeg_ele, reverse=True):

                # Check if the absolute magnitude was given
                if obs.absolute_magnitudes is not None:

                    # Filter out None absolute magnitudes
                    filter_mask = np.array([abs_mag is not None for abs_mag in obs.absolute_magnitudes])

                    # Extract data that is not ignored
                    used_heights = obs.model_ht[filter_mask & (obs.ignore_list == 0)]
                    used_magnitudes = obs.absolute_magnitudes[filter_mask & (obs.ignore_list == 0)]

                    # Filter out magnitudes fainter than mag 8
                    mag_mask = np.array([abs_mag < 8 for abs_mag in used_magnitudes])
                    
                    # Avoid crash if no magnitudes exceed the threshold
                    if np.any(mag_mask):
                        used_heights = used_heights[mag_mask]
                        used_magnitudes = used_magnitudes[mag_mask]

                    else:
                        continue

                    plt_handle = plt.plot(used_magnitudes, used_heights/1000, marker='x', \
                        label=str(obs.station_id), zorder=3)

                    # Mark ignored absolute magnitudes
                    if np.any(obs.ignore_list):

                        # Extract data that is ignored
                        ignored_heights = obs.model_ht[filter_mask & (obs.ignore_list > 0)]
                        ignored_magnitudes = obs.absolute_magnitudes[filter_mask & (obs.ignore_list > 0)]

                        plt.scatter(ignored_magnitudes, ignored_heights/1000, facecolors='k', \
                            edgecolors=plt_handle[0].get_color(), marker='o', s=8, zorder=4)


            # Overlay unobserved gaps, peak dynamic pressure and detected sudden K changes when available
            drag_fit_lc = getattr(self, 'drag_timing_fit', None)
            if drag_fit_lc is not None:
                _annotateDragPlot(plt.gca(), drag_fit_lc, axis='y', coord='height', mark_events=True)

            plt.xlabel('Absolute magnitude')
            plt.ylabel('Height (km)')

            plt.gca().invert_xaxis()

            plt.legend(prop={'size': LEGEND_TEXT_SIZE})

            plt.grid()

            # Pickle the figure
            if ret_figs:
                fig_pickle_dict["abs_mag_ht"] = pickle.dumps(plt.gcf(), protocol=2)

            if self.save_results:
                savePlot(plt, file_name + '_abs_mag_ht.' + self.plot_file_type, output_dir)

            if show_plots:
                plt.show()

            else:
                plt.clf()
                plt.close()


        ######################################################################################################


        ### PLOT DRAG FIT DIAGNOSTICS, IF AVAILABLE ###
        if getattr(self, 'drag_timing_fit', None) is not None:
            fig_drag = plotDragTrajectory(self, output_dir=output_dir, file_name=file_name, \
                show_plots=show_plots, save_results=self.save_results, ret_fig=ret_figs)
            if ret_figs and (fig_drag is not None):
                fig_pickle_dict["drag_fit"] = pickle.dumps(fig_drag, protocol=2)
                plt.close(fig_drag)


        # Plot the orbit in 3D
        if self.calc_orbit:

            # Check if the orbit was properly calculated
            if self.orbit.ra_g is not None:

                # Construct a list of orbital elements of the meteor
                orbit_params = np.array([
                    [self.orbit.a, self.orbit.e, np.degrees(self.orbit.i), np.degrees(self.orbit.peri), \
                        np.degrees(self.orbit.node)]
                    ])

                if (output_dir is None) or (file_name is None):
                    plot_path = None
                    save_results = False

                else:
                    plot_path = os.path.join(output_dir, file_name)
                    save_results = self.save_results


                # Run orbit plotting procedure
                plotOrbits(orbit_params, jd2Date(self.jdt_ref, dt_obj=True), save_plots=save_results, \
                    plot_path=plot_path, linewidth=1, color_scheme='light', \
                    plot_file_type=self.plot_file_type)


                plt.tight_layout()

                # Pickle the figure
                if ret_figs:
                    fig_pickle_dict["orbit"] = pickle.dumps(plt.gcf(), protocol=2)


                if show_plots:
                    plt.show()

                else:
                    plt.clf()
                    plt.close()



        # Restore the status of save results scripts and return a dictionary of pickled figure objects
        if ret_figs:
            self.save_results = save_results_prev_status

            return fig_pickle_dict



    def showLoS(self):
        """ Show the stations and the lines of sight solution. """


        # Compute ECI values if they have not been computed
        if self.observations[0].model_eci is None:
            self.calcECIEqAltAz(self.state_vect_mini, self.radiant_eci_mini, self.observations)


        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Calculate the position of the state vector (aka. first point on the trajectory)
        traj_point = self.observations[0].model_eci[0]/1000

        # Calculate the length to the last point on the trajectory
        meteor_len = np.sqrt(np.sum((self.observations[0].model_eci[0]/1000 \
            - self.observations[0].model_eci[-1]/1000)**2))

        # Calculate the plot limits
        x_list = [x_stat for obs in self.observations for x_stat in obs.stat_eci_los[:, 0]/1000]
        x_list.append(traj_point[0])
        y_list = [y_stat for obs in self.observations for y_stat in obs.stat_eci_los[:, 1]/1000]
        y_list.append(traj_point[1])
        z_list = [z_stat for obs in self.observations for z_stat in obs.stat_eci_los[:, 2]/1000]
        z_list.append(traj_point[2])

        x_min, x_max = min(x_list), max(x_list)
        y_min, y_max = min(y_list), max(y_list)
        z_min, z_max = min(z_list), max(z_list)


        # Normalize the plot limits so they are rectangular
        delta_x = x_max - x_min
        delta_y = y_max - y_min
        delta_z = z_max - z_min
        delta_max = max([delta_x, delta_y, delta_z])

        x_diff = delta_max - delta_x
        x_min -= x_diff/2
        x_max += x_diff/2

        y_diff = delta_max - delta_y
        y_min -= y_diff/2
        y_max += y_diff/2

        z_diff = delta_max - delta_z
        z_min -= z_diff/2
        z_max += z_diff/2


        # Plot stations and observations
        for obs in self.observations:

            # Station positions
            ax.scatter(obs.stat_eci_los[:, 0]/1000, obs.stat_eci_los[:, 1]/1000, obs.stat_eci_los[:, 2]/1000,\
                s=20)

            # Plot lines of sight
            for i, (stat_eci_los, meas_eci_los) in enumerate(zip(obs.stat_eci_los, obs.meas_eci_los)):

                # Take every other
                if i%2 == 1:
                    continue

                # Calculate the point on the trajectory
                traj_pt, _, _ = findClosestPoints(stat_eci_los, meas_eci_los, self.state_vect_mini, 
                    self.radiant_eci_mini)

                vect_len = np.sqrt(np.sum((stat_eci_los - traj_pt)**2))/1000

                # Lines of sight
                ax.quiver(stat_eci_los[0]/1000, stat_eci_los[1]/1000, stat_eci_los[2]/1000, 
                    meas_eci_los[0]/1000, meas_eci_los[1]/1000, meas_eci_los[2]/1000, 
                    length=vect_len, normalize=True, arrow_length_ratio=0, color='blue', alpha=0.5)



        # Plot the radiant state vector
        rad_x, rad_y, rad_z = -self.radiant_eci_mini/1000
        rst_x, rst_y, rst_z = traj_point
        ax.quiver(rst_x, rst_y, rst_z, rad_x, rad_y, rad_z, length=meteor_len, normalize=True, color='red', 
            arrow_length_ratio=0.1)

        ax.set_xlim([x_min, x_max])
        ax.set_ylim([y_min, y_max])
        ax.set_zlim([z_min, z_max])


        ax.set_xlabel('X (km)')
        ax.set_ylabel('Y (km)')
        ax.set_zlabel('Z (km)')

        # Change the size of ticks (make them smaller)
        ax.tick_params(axis='both', which='major', labelsize=8)

        plt.show()



    def calcStationIncidentAngles(self, state_vect, radiant_eci, observations):
        """ Calculate angles between the radiant vector and the vector pointing from a station to the 
            initial state vector. 

        Arguments:
            state_vect: [ndarray] (x, y, z) ECI coordinates of the initial state vector (meters).
            radiant_eci: [ndarray] (x, y, z) components of the unit radiant direction vector.
            observations: [list] A list of ObservationPoints objects which hold measurements from individual
                stations.

        Return:
            return: [list] A list of angles (radians) for every station.
        """

        angles = []

        for obs in observations:

            # Calculate the vector pointing from the station to the state vector
            w = vectNorm(state_vect - obs.stat_eci)

            # Calculate the angle between the pointing vector and the radiant vector
            q_r = np.arccos(np.dot(radiant_eci, w))

            angles.append(q_r)


        return angles



    def _refreshObservationTimes(self):
        """ Compute the Julian dates of the points from their times, and, if the dates moved by 1 ms or more,
            the lines of sight and the positions of the stations in ECI coordinates at those dates, as the
            second pass of the timing fit moves the times after the geometry was computed.

        Return:
            [bool] True if the lines of sight and the positions of the stations were computed again.
        """

        # Find the largest move of the dates (s)
        jd_shift = max(86400*np.max(np.abs(obs.JD_data - (self.jdt_ref + obs.time_data/86400.0)), \
            initial=0.0) for obs in self.observations)

        geometry = jd_shift >= 1e-3
        for obs in self.observations:
            obs.updateJulianDates(self.jdt_ref, geometry=geometry)

        return geometry



    def _normalizeTimes(self):
        """ Shift all observation times so the earliest used point starts at 0 s, updating jdt_ref,
            meastype 1 RA/Dec measurements and t_ref_station.
        """

        # Determine the earliest relative time among active stations
        t0 = min([obs.time_data[0] for obs in self.observations if (not obs.ignore_station) \
            or (not np.all(obs.ignore_list))])

        # Normalize all station times so the earliest observation starts at 0 s
        if t0 != 0.0:

            for obs in self.observations:
                obs.time_data = obs.time_data - t0

                # Shift excluded time ranges to match the updated time origin
                if getattr(obs, 'excluded_time', None) is not None:
                    obs.excluded_time = [ex_time - t0 for ex_time in obs.excluded_time]

            # Shift the gravity drop velocity table to match the updated time origin
            if getattr(self, 'gravity_vel', None) is not None:
                self.gravity_vel = (self.gravity_vel[0] - t0, self.gravity_vel[1])

            # Update the reference Julian date
            self.jdt_ref = self.jdt_ref + t0/86400.0

            # Recompute RA and Dec at the new reference JD for fixed-epoch meastype 1 inputs
            if self.meastype == 1:
                for obs in self.observations:
                    if getattr(obs, 'radec_jd', None) is not None:
                        continue
                    obs.meas1, obs.meas2 = altAz2RADec_vect(obs.azim_data, obs.elev_data, self.jdt_ref, \
                        obs.lat, obs.lon)

        # Record the station holding the t = 0 reference time (skipping stations with excluded points)
        for i, obs in enumerate(self.observations):
            if obs.excluded_indx_range:
                continue
            if obs.time_data[0] == 0.0:
                self.t_ref_station = i
                break



    def _solveIntersectingPlanes(self):
        """ Compute all pairwise plane intersections, select the best-convergence seed line and compute
            statistical station weights for line-of-sight minimization.

        Return:
            weights: [list] Statistical weights for each station.
        """

        ### Compute pairwise plane intersections ###

        self.intersection_list = []
        nonignored_observations = [obs for obs in self.observations if not obs.ignore_station]

        for i, obs1 in enumerate(nonignored_observations):
            for obs2 in nonignored_observations[i + 1:]:

                plane_intersection = PlaneIntersection(obs1, obs2)
                if self.verbose:
                    self.log.info("Convergence angle between stations {} and {}".format( \
                        obs1.station_id, obs2.station_id))
                    self.log.info(" Q = {} deg".format(np.degrees(plane_intersection.conv_angle)))

                self.intersection_list.append(plane_intersection)

        # Compute the multi-track weighted average intersecting-planes radiant
        radiant_sum = np.zeros(shape=3)
        weights_sum = 1e-10
        for plane_intersection in self.intersection_list:
            radiant_sum += plane_intersection.weight*plane_intersection.radiant_eci
            weights_sum += plane_intersection.weight

        self.avg_radiant = vectNorm(radiant_sum/weights_sum)
        self.radiant_eq = eci2RaDec(self.avg_radiant)

        if self.verbose:
            self.log.info("Multi-Track Weighted IP radiant: {}".format(np.degrees(self.radiant_eq)))


        ### Select seed line and compute station weights ###

        # Choose the pair with the largest convergence angle as the LoS seed
        self.best_conv_inter = max(self.intersection_list, key=attrgetter('conv_angle'))
        if self.verbose:
            self.log.info("Best Convergence Angle IP radiant: {}".format( \
                np.degrees(self.best_conv_inter.radiant_eq)))

        # Place the initial state vector at the beginning of the meteor along the seed line
        self.state_vect = moveStateVector(self.best_conv_inter.cpa_eci, self.best_conv_inter.radiant_eci, \
            self.observations)

        # Compute incident angles between the trajectory and every station
        self.incident_angles = self.calcStationIncidentAngles(self.state_vect, \
            self.best_conv_inter.radiant_eci, self.observations)
        for obs, inc_angl in zip(self.observations, self.incident_angles):
            obs.incident_angle = inc_angl

        # Weight stations by sin^2(incident angle) when > 2 stations are active, else use unity weights
        if numStationsNotIgnored(self.observations) > 2:
            weights = [np.sin(w)**2 for w in self.incident_angles]
        else:
            weights = [1.0]*len(self.observations)

        weights = [w if not obs.ignore_station else 0.0 for w, obs in zip(weights, self.observations)]
        for w, obs in zip(weights, self.observations):
            obs.weight = w

        if self.verbose:
            self.log.info("LoS statistical weights:")
            for obs in self.observations:
                self.log.info("{:>12s}, {:.3f}".format(obs.station_id, obs.weight))
            self.log.info("Intersecting planes solution: {}".format(self.state_vect))

        return weights



    def lineOfSightMethod(self):
        """ Choose the minimization method and options for the line-of-sight fit from los_fit.

        Return:
            (method, options): [tuple] Method callable for scipy.optimize.minimize and its options dict.
        """

        los_fit = getattr(self, 'los_fit', 'huber')

        # Correct the lines of sight for the refraction of the meteor with the first line, also for a
        #   trajectory saved before the option existed
        options = {}
        if getattr(self, 'meteor_refraction', True):
            options['refraction'] = self.correctMeteorRefraction

        if los_fit == 'least_squares':
            return leastSquaresLine, dict(options, loss='linear')

        elif los_fit == 'huber':
            return leastSquaresLine, dict(options, loss='huber')

        elif los_fit != 'angles':
            self.log.warning("Unknown line-of-sight fit '{:s}', fitting the angles".format(str(los_fit)))

        return nelderMeadLine, {}



    def correctMeteorRefraction(self, params):
        """ Correct the measurements of all stations once for the refraction of a meteor at its distance (see
            meteorRefraction), with the distances along the lines of sight to the given line. Every station
            had the refraction of a star removed, by a refraction model or absorbed by a plate fitted to the
            stars without one. The scale of Bennett's formula is the one the file of the station gives
            (ObservedPoints.refraction_scale), otherwise the one of the station's height. The input
            measurements are corrected too, and each observation remembers it
            (ObservedPoints.meteor_refraction_applied), so the observations rebuilt from them after a timing
            update, the Monte Carlo runs and a saved trajectory solved again keep the correction, while a
            station added later is corrected.

        Arguments:
            params: [ndarray] Line (ECI state vector and radiant vector joined).

        Return:
            [bool] True if any measurements were corrected now, False if they all already were.
        """

        corrected = False
        for obs in self.observations:

            # Leave the measurements already corrected, e.g. those of a saved trajectory solved again
            if getattr(obs, 'meteor_refraction_applied', False):
                continue

            los_cpa, _, _ = findClosestPoints_vect(obs.stat_eci_los, obs.meas_eci_los, params[:3], params[3:])
            obs.elev_data = obs.elev_data + meteorRefraction(obs.elev_data, \
                np.linalg.norm(los_cpa - obs.stat_eci_los, axis=1), obs.ele, \
                scale=getattr(obs, 'refraction_scale', None))

            # Keep the input measurements in their type, the R.A./Dec. at the times they were computed at, or
            #   at the reference time of the trajectory as _normalizeTimes encodes them
            if self.meastype == 1:
                radec_jd = getattr(obs, 'radec_jd', None)
                jds = radec_jd if (radec_jd is not None) else np.full(len(obs.elev_data), self.jdt_ref)
                obs.meas1, obs.meas2 = altAz2RADec_vect(obs.azim_data, obs.elev_data, jds, obs.lat, obs.lon)
            else:
                obs.meas2 = obs.elev_data if (self.meastype == 2) else np.pi/2 - obs.elev_data

            obs.calcEquatorial()
            obs.calcECI()
            obs.plane_N = obs.planeFit()

            obs.meteor_refraction_applied = True
            corrected = True

        return corrected



    def losFormalUncertainty(self):
        """ Compute the formal 1-sigma radiant and cross-track position uncertainties from the least squares
            line-of-sight covariance.

        Return:
            (radiant_stddev, position_stddev): [tuple] Formal radiant (rad) and position (m) 1-sigma, or
                (None, None) if the line was not fitted by least squares.
        """

        covariance = getattr(self, 'los_covariance', None)
        frame = getattr(self, 'los_frame', None)
        if (covariance is None) or (frame is None):
            return None, None

        half_length = frame[1]
        radiant_stddev = np.sqrt(covariance[0, 0] + covariance[1, 1])/half_length
        position_stddev = np.sqrt(covariance[2, 2] + covariance[3, 3])

        return radiant_stddev, position_stddev



    def _solveLineOfSight(self, weights, use_gravity):
        """ Minimize angular line-of-sight deviations using the configured line-of-sight solver with optional
            restarts, distant-minimum recovery and bounded SLSQP fallback.

        Arguments:
            weights: [list] Statistical weights for each station.
            use_gravity: [bool] Apply gravity drop across the path during minimization.
        """

        if self.verbose:
            self.log.info("Minimizing angle deviations...")

            # Print the initial angular cost before minimization
            angle_sum = angleSumMeasurements2Line(self.observations, self.state_vect, \
                self.best_conv_inter.radiant_eci, weights=weights, gravity=use_gravity, \
                gravity_factor=self.gravity_factor, v0z=self.v0z, r0=self.gravity_r0, \
                gravity_vel=self.gravity_vel, air_rotation=self.air_rotation)
            self.log.info("Initial angle sum: {}".format(angle_sum))

        # Seed minimization from the best-convergence intersecting planes solution
        p0 = np.r_[self.state_vect, self.best_conv_inter.radiant_eci]
        minimize_args = (self.observations, weights, use_gravity, self.gravity_factor, self.v0z, \
            self.gravity_r0, self.gravity_vel, self.air_rotation)
        line_method, line_options = self.lineOfSightMethod()
        minimize_solution = scipy.optimize.minimize(minimizeAngleCost, p0, args=minimize_args, \
            method=line_method, options=line_options)

        # Perform optional polish restarts from the converged minimum
        for _ in range(getattr(self, 'los_restarts', 0)):
            restarted_solution = scipy.optimize.minimize(minimizeAngleCost, minimize_solution.x, \
                args=minimize_args, method=line_method, options=line_options)
            if restarted_solution.success or (not minimize_solution.success):
                minimize_solution = restarted_solution

        # Continue from the moved state vector if the solver ran out of evaluations
        for _ in range(LOS_CONTINUE_RUNS):
            if minimize_solution.success:
                break
            restart = np.r_[moveStateVector(minimize_solution.x[:3], minimize_solution.x[3:], \
                self.observations), vectNorm(minimize_solution.x[3:])]
            minimize_solution = scipy.optimize.minimize(minimizeAngleCost, restart, args=minimize_args, \
                method=line_method, options=line_options)

        # Minimize again from the previous solution if its cost is lower than the current minimum
        if (self.state_vect_mini is not None) and (self.radiant_eci_mini is not None):
            previous = np.r_[self.state_vect_mini, self.radiant_eci_mini]
            if minimizeAngleCost(previous, *minimize_args) < minimize_solution.fun:
                previous_solution = scipy.optimize.minimize(minimizeAngleCost, previous, \
                    args=minimize_args, method=line_method, options=line_options)
                if previous_solution.success or (not minimize_solution.success):
                    minimize_solution = previous_solution

        # Fall back to bounded SLSQP minimization if the unbounded state vector diverged
        unbounded_solution = minimize_solution
        if stateVectorDiverged(minimize_solution.x[:3], self.state_vect):

            if self.verbose:
                self.log.warning("WARNING! Unbounded state vector optimization failed!")
                self.log.info("Trying bounded minimization to +/-10% of state vector position.")

            bounds = [sorted([0.9*val, 1.1*val]) for val in self.state_vect] \
                + [sorted([0.75*val, 1.25*val]) for val in self.best_conv_inter.radiant_eci]

            minimize_solution = scipy.optimize.minimize(minimizeAngleCost, p0, args=minimize_args, \
                bounds=bounds, method='SLSQP')

            # Keep the unbounded solution if it converged and is better than the bounded attempt
            if unbounded_solution.success and ((not minimize_solution.success) \
                or (unbounded_solution.fun < minimize_solution.fun)):
                minimize_solution = unbounded_solution

        if self.verbose:
            self.log.info("Minimization info:")
            self.log.info(" Message: {}".format(minimize_solution.message))
            self.log.info(" Iterations: {}".format(minimize_solution.nit))
            self.log.info(" Success: {}".format(minimize_solution.success))
            self.log.info(" Final function value: {}".format(minimize_solution.fun))

        # Keep the formal covariance from the least squares line-of-sight fit when available
        self.los_covariance = getattr(minimize_solution, 'covariance', None)
        self.los_frame = getattr(minimize_solution, 'frame', None)

        # Unpack the fitted line, or fall back to the intersecting planes seed on failure
        self.los_mini_status = bool(minimize_solution.success)
        if self.los_mini_status:
            self.state_vect_mini, self.radiant_eci_mini = np.hsplit(minimize_solution.x, 2)
            self.radiant_eci_mini = vectNorm(self.radiant_eci_mini)
            self.state_vect_mini = moveStateVector(self.state_vect_mini, self.radiant_eci_mini, \
                self.observations)
            self.radiant_eq_mini = eci2RaDec(self.radiant_eci_mini)

            if self.verbose:
                self.log.info("Position and radiant LMS solution:")
                self.log.info(" State vector: {}".format(self.state_vect_mini))
                self.log.info(" Ra {} Dec: {}".format( \
                    np.degrees(self.radiant_eq_mini[0]), np.degrees(self.radiant_eq_mini[1])))

        else:
            if self.verbose:
                self.log.warning("Angle minimization failed altogether!")

            self.radiant_eci_mini = vectNorm(self.best_conv_inter.radiant_eci)
            self.radiant_eq_mini = eci2RaDec(self.radiant_eci_mini)
            self.state_vect_mini = moveStateVector(self.state_vect, self.radiant_eci_mini, \
                self.observations)



    def _reinitObservations(self, weights=None, incident_angles=None):
        """ Reinitialize all ObservedPoints so JD_data, stat_eci_los and meas_eci_los reflect updated
            station times, restoring station weights and incident angles when provided.

        Keyword arguments:
            weights: [list] Optional station weights to restore. None by default.
            incident_angles: [list] Optional station incident angles to restore. None by default.
        """

        # Preserve supplied fixed offsets before re-infilling observations
        saved_fixed_copy = copy.deepcopy(getattr(self, 'fixed_time_offsets_copy', {}))
        temp_obs = copy.deepcopy(self.observations)

        self.observations = []
        for obs in temp_obs:
            self.infillWithObs(obs)

        # Zero working fixed offsets so they are not re-applied on subsequent passes
        for station in self.fixed_time_offsets:
            self.fixed_time_offsets[station] = 0.0
        self.fixed_time_offsets_copy = saved_fixed_copy

        if weights is not None:
            for w, obs in zip(weights, self.observations):
                obs.weight = w

        if incident_angles is not None:
            for inc_ang, obs in zip(incident_angles, self.observations):
                obs.incident_angle = inc_ang



    def flareKnotLengths(self, min_points=None):
        """ Compute the lengths along the line (m, as state_vect_dist) of the flares the stations saw, from
            the points of each station around the flare in its own time, so no time offset is needed. The
            flares of different stations closer than two frames along the line give one knot, at their
            median length. Flares with too few points after them to measure K there give none.

        Keyword arguments:
            min_points: [int] Smallest number of used points after a knot, from all stations. None by
                default, in which case DRAG_TRAJ_FLARE_MIN_POINTS is used.

        Return:
            (knot_lens, knot_stations):
                - knot_lens: [ndarray] Sorted lengths of the knots (m), empty if there are none, if
                    flare_knots is False or if the knots were dropped.
                - knot_stations: [list] IDs of the stations of every knot.
        """

        if min_points is None:
            min_points = DRAG_TRAJ_FLARE_MIN_POINTS

        info = getattr(self, 'flare_knot_info', None)
        if (not getattr(self, 'flare_knots', True)) or ((info is not None) and (info['dropped'] is not None)):
            return np.array([]), []

        lens, stations, steps = [], [], []
        for obs in self.observations:

            flare_index = getattr(obs, 'flare_index', None)
            if obs.ignore_station or (flare_index is None) or (len(flare_index) == 0) \
                or (obs.state_vect_dist is None):
                continue

            # Take the lengths of the flares between the used points of the station
            used = np.where(obs.ignore_list == 0)[0]
            if len(used) < 2:
                continue

            flare_index = flare_index[(flare_index >= used[0]) & (flare_index <= used[-1])]
            lens += np.interp(flare_index, used, obs.state_vect_dist[used]).tolist()
            stations += [str(obs.station_id)]*len(flare_index)
            steps.append(np.median(np.abs(np.diff(obs.state_vect_dist[used]))))

        if len(lens) == 0:
            return np.array([]), []

        # Join the flares closer than two frames
        order = np.argsort(lens, kind='stable')
        lens, stations = np.array(lens)[order], [stations[i] for i in order]
        breaks = np.where(np.diff(lens) > 2*np.max(steps))[0] + 1
        groups = np.split(np.arange(len(lens)), breaks)

        knot_lens = np.array([np.median(lens[group]) for group in groups])
        knot_stations = [sorted(set(stations[i] for i in group)) for group in groups]

        # Keep the knots with enough points after them
        used_lens = np.concatenate([obs.state_vect_dist[obs.ignore_list == 0] for obs in self.observations \
            if (not obs.ignore_station) and (obs.state_vect_dist is not None)])
        keep = [np.count_nonzero(used_lens > knot_len) >= min_points for knot_len in knot_lens]

        return knot_lens[keep], [stats for stats, kept in zip(knot_stations, keep) if kept]



    def _checkFlareKnots(self, drag_fit, drop_grid_func=None, penalty=1.0, gap_penalty_factor=1.0, \
        n_knots=None, max_k0=DRAG_TRAJ_MAX_K0):
        """ Fit the data of a drag fit with knots at the flares again without them, and drop the knots if
            the fit with them ends with a higher cost or moves the initial velocity by more than its
            standard deviation. The knots and the fit without them are kept in flare_knot_info for the
            report.

        Arguments:
            drag_fit: [DragTimingFit object] Fit with knots at the flares.

        Keyword arguments:
            drop_grid_func: [callable] Gravity drop of drag_fit (see estimateDragTiming()). None by default.
            penalty: [float] Penalty of drag_fit on the growth of ln K. 1.0 by default.
            gap_penalty_factor: [float] Relative penalty of drag_fit on gap ramps. 1.0 by default.
            n_knots: [int] Target number of observed ln K segments of drag_fit. None by default.
            max_k0: [float] Upper bound of drag_fit on K_0 (m^2/kg). DRAG_TRAJ_MAX_K0 by default.

        Return:
            [str] Why the knots were dropped, None if they are kept.
        """

        # Stations of the knots of the fit
        knot_lens, knot_stations = self.flareKnotLengths()
        stations = [next((st for lk, st in zip(knot_lens, knot_stations) if np.isclose(lk, length)), []) \
            for length in drag_fit.knot_lens]

        info = {'hts': drag_fit.heightAtLength(drag_fit.knot_lens), 'stations': stations, 'dropped': None, \
            'v_init_free': None, 'v_init_std_free': None, 'v_end_free': None, 'k_end_free': None, \
            'mass_free': None, 'cost': None, 'cost_free': None}
        self.flare_knot_info = info

        # Take the points of the fit by station
        st_idx = [drag_fit.stat_idx == i for i in range(drag_fit.n_stations)]
        st_times = [drag_fit.time_data[sel] for sel in st_idx]
        st_lens = [drag_fit.len_data[sel] for sel in st_idx]
        weights = [float(drag_fit.sqrt_w[sel][0]**2) if np.any(sel) else 0.0 for sel in st_idx]

        # Fit the same points without the knots
        try:
            free_fit = DragTimingFit(st_times, st_lens, weights, drag_fit.free_mask, drag_fit.state_vect, \
                drag_fit.radiant_eci, drag_fit.jd, gravity_factor=drag_fit.gravity_factor, \
                max_toffset=drag_fit.max_toffset, n_knots=n_knots, penalty=penalty, \
                gap_penalty_factor=gap_penalty_factor, drop_grid_func=drop_grid_func, \
                air_rotation=drag_fit.air_rotation, max_k0=max_k0, zero_drag_frac=drag_fit.zero_drag_frac)

        except ValueError:
            return None

        info.update(v_init_free=float(free_fit.vel_grid[0]), v_init_std_free=float(free_fit.v_init_stddev), \
            v_end_free=float(free_fit.vel_grid[-1]), k_end_free=float(np.exp(free_fit.log_k_grid[-1])), \
            mass_free=free_fit.terminalDynamicMass()['mass'])

        # Compare the costs in the fit with the knots, with no jump at the knots for the fit without them
        if free_fit.n_knots == drag_fit.n_knots - np.count_nonzero(drag_fit.is_knot_ramp):

            n_ramps, n_free_ramps = drag_fit.n_knots, free_fit.n_knots
            params_free = np.zeros_like(drag_fit.params)
            params_free[:3] = free_fit.params[:3]
            params_free[3:3 + n_ramps][~drag_fit.is_knot_ramp] = free_fit.params[3:3 + n_free_ramps]
            params_free[3 + n_ramps:] = free_fit.params[3 + n_free_ramps:]
            info.update(cost=drag_fit.cost(drag_fit.params), cost_free=drag_fit.cost(params_free))

            if info['cost'] > (1.0 + DRAG_TRAJ_FLARE_COST_TOL)*info['cost_free']:
                info['dropped'] = "the fit with them ends with a higher cost than the fit without them " \
                    + "({:.4g} against {:.4g})".format(info['cost'], info['cost_free'])

        # Check the shift of the initial velocity
        dv_init = float(drag_fit.vel_grid[0]) - info['v_init_free']
        if (info['dropped'] is None) and (info['v_init_std_free'] > 0.0) \
            and (abs(dv_init) > DRAG_TRAJ_FLARE_MAX_DV_SIGMA*info['v_init_std_free']):

            info['dropped'] = ("they move the initial velocity by {:+.1f} m/s, more than its standard " \
                + "deviation of {:.1f} m/s").format(dv_init, info['v_init_std_free'])

        if (info['dropped'] is not None) and self.verbose:
            self.log.warning("The knots of K at the flares are dropped, {:s}".format(info['dropped']))

        return info['dropped']



    def estimateDragTiming(self, weights, drop_grid_func=None, penalty=1.0, gap_penalty_factor=1.0, \
        n_knots=None, check_clock_outliers=True, params_init=None, res_scale_init=None, \
        max_k0=DRAG_TRAJ_MAX_K0, zero_drag_frac=0.0, check_early_drag=False):
        """ Estimate station timing offsets and initial velocity jointly using the physical drag fit.

        Unlike estimateTimingAndVelocity, this does not require pairwise overlap between stations and handles
        unobserved gaps smoothly via monotonic K(L) ramps.

        Arguments:
            weights: [list] Statistical weights for each station.

        Keyword arguments:
            drop_grid_func: [callable] Optional callable returning gravity drop vectors on len_grid (m).
                None by default.
            penalty: [float] Regularization weight on ln K growth. 1.0 by default.
            gap_penalty_factor: [float] Relative penalty weight on gap ramps. 1.0 by default.
            n_knots: [int] Target number of observed ln K segments. None by default.
            check_clock_outliers: [bool] Ignore a station whose clock offset hits max_toffset and exceeds
                1.1*max_toffset when unconstrained. True by default.
            params_init: [ndarray] Optional warm-start parameter vector for DragTimingFit. None by default.
            res_scale_init: [float] Optional residual scale (m) paired with params_init. None by default.
            max_k0: [float] Upper bound on the initial ballistic coefficient K_0 (m^2/kg), or None.
                DRAG_TRAJ_MAX_K0 by default.
            zero_drag_frac: [float] Fraction of track length over which drag is set to zero during fitting.
                0.0 by default.
            check_early_drag: [bool] Also fit the drag from the first point, and use this fit if it follows
                the measurements significantly better with a realistic drag. False by default.

        Return:
            (success, drag_fit, time_diffs, v_init, v_init_stddev, velocity_fit):
                - success: [bool] True if the fit succeeded.
                - drag_fit: [DragTimingFit object] Fitted drag-timing model, or None on failure.
                - time_diffs: [ndarray] Estimated timing offsets for all stations (s).
                - v_init: [float] Estimated initial velocity at the beginning of the trajectory (m/s).
                - v_init_stddev: [float] Estimated 1-sigma uncertainty of v_init (m/s).
                - velocity_fit: [list] [v_init, intercept] linear velocity fit for lag computation.
        """

        weights = checkWeights(self.observations, weights)


        ### Determine fixed reference stations and free timing mask ###

        stations_time_dict = collections.OrderedDict()
        stations_time_dict_copy = collections.OrderedDict()
        fixed_copy = getattr(self, 'fixed_time_offsets_copy', self.fixed_time_offsets)
        station_ids = [str(obs.station_id) for obs in self.observations]

        for obs, stat_id in zip(self.observations, station_ids):
            if stat_id in self.fixed_time_offsets:
                stations_time_dict[stat_id] = self.fixed_time_offsets[stat_id]
                stations_time_dict_copy[stat_id] = fixed_copy.get(stat_id, self.fixed_time_offsets[stat_id])
            else:
                stations_time_dict[stat_id] = True
                stations_time_dict_copy[stat_id] = True

        # Fix the active station with the most points as timing reference when no fixed times are supplied
        if len(self.fixed_time_offsets) == 0:
            counts = [0 if obs.ignore_station else int(np.count_nonzero(obs.ignore_list == 0)) \
                for obs in self.observations]
            ref_idx = int(np.argmax(counts))
            stations_time_dict[station_ids[ref_idx]] = 0.0
            stations_time_dict_copy[station_ids[ref_idx]] = 0.0

        self.stations_time_dict = stations_time_dict
        self.stations_time_dict_copy = stations_time_dict_copy

        if self.estimate_timing_vel:
            free_mask = np.array([(not obs.ignore_station) and isinstance(stations_time_dict[stat_id], bool) \
                for obs, stat_id in zip(self.observations, station_ids)], dtype=bool)
        else:
            free_mask = np.zeros(len(self.observations), dtype=bool)


        ### Fit the joint drag and timing model ###

        st_times = [obs.time_data[obs.ignore_list == 0] if not obs.ignore_station else np.array([]) \
            for obs in self.observations]
        st_lens = [obs.state_vect_dist[obs.ignore_list == 0] if not obs.ignore_station else np.array([]) \
            for obs in self.observations]

        # Lengths along the line of the flares, where ln K can jump
        knot_lens, _ = self.flareKnotLengths()

        # Always pass self.gravity_factor for along-track gravity in the drag model (matching DragFit and
        #   fitDragVelocity), since gravity_correction controls cross-track path bending only
        try:
            drag_fit = DragTimingFit(st_times, st_lens, weights, free_mask, self.state_vect_mini, \
                self.radiant_eci_mini, self.jdt_ref, gravity_factor=self.gravity_factor, \
                max_toffset=self.max_toffset, n_knots=n_knots, penalty=penalty, \
                gap_penalty_factor=gap_penalty_factor, drop_grid_func=drop_grid_func, \
                air_rotation=getattr(self, 'air_rotation', True), params_init=params_init, \
                res_scale_init=res_scale_init, max_k0=max_k0, zero_drag_frac=zero_drag_frac, \
                knot_lens=knot_lens)

        except ValueError as err:

            # Drop the knots at the flares and fit again if the fit with them failed
            if len(knot_lens):
                self.flare_knot_info = {'hts': [], 'stations': [], 'v_init_free': None, \
                    'dropped': "the fit with them failed ({:s})".format(str(err))}
                if self.verbose:
                    self.log.warning("The knots of K at the flares are dropped, {:s}".format( \
                        self.flare_knot_info['dropped']))

                return self.estimateDragTiming(weights, drop_grid_func=drop_grid_func, penalty=penalty, \
                    gap_penalty_factor=gap_penalty_factor, n_knots=n_knots, \
                    check_clock_outliers=check_clock_outliers, max_k0=max_k0, \
                    zero_drag_frac=zero_drag_frac, check_early_drag=check_early_drag)

            if self.verbose:
                self.log.info("Drag timing fit failed: {:s}".format(str(err)))
            return False, None, np.zeros(len(self.observations)), 0.0, 0.0, [0.0, 0.0]


        ### Reject stations whose clocks exceed max_toffset ###

        if check_clock_outliers and self.estimate_timing_vel \
            and (numStationsNotIgnored(self.observations) > 2):

            at_limit = np.any(np.isclose(np.abs(drag_fit.time_offsets[free_mask]), self.max_toffset, \
                atol=1e-4))

            # The fit can stop before it reaches the limit, so check the offsets without the limit too
            needed_toffset = drag_fit.largestOffsetWithoutLimit()

            if at_limit or (needed_toffset > self.max_toffset):

                # Refit with at least twice max_toffset to confirm an offset genuinely exceeds
                #   1.1*max_toffset
                try:
                    wide_fit = DragTimingFit(st_times, st_lens, weights, free_mask, self.state_vect_mini, \
                        self.radiant_eci_mini, self.jdt_ref, gravity_factor=self.gravity_factor, \
                        max_toffset=2.0*max(self.max_toffset, needed_toffset), n_knots=n_knots, \
                        penalty=penalty, \
                        gap_penalty_factor=gap_penalty_factor, drop_grid_func=drop_grid_func, \
                        air_rotation=getattr(self, 'air_rotation', True), max_k0=max_k0, \
                        zero_drag_frac=zero_drag_frac, knot_lens=knot_lens)
                    exceeds = np.any(np.abs(wide_fit.time_offsets[free_mask]) > 1.1*self.max_toffset)
                except ValueError:
                    exceeds = False

                # Identify the outlier station via leave-one-out trial fits
                if exceeds:

                    best_drop = None
                    best_rms = np.inf
                    for i, obs in enumerate(self.observations):

                        if obs.ignore_station or (str(obs.station_id) in self.fixed_time_offsets):
                            continue

                        trial_weights = np.array(weights, dtype=np.float64)
                        trial_weights[i] = 0.0
                        trial_times = [arr if j != i else np.array([]) for j, arr in enumerate(st_times)]
                        trial_lens = [arr if j != i else np.array([]) for j, arr in enumerate(st_lens)]
                        trial_free = free_mask.copy()
                        trial_free[i] = False

                        # Keep at least one remaining station fixed as the timing reference
                        if np.all(trial_free[trial_weights > 0]):
                            rem = [j for j in range(len(self.observations)) if trial_weights[j] > 0]
                            ref_j = max(rem, key=lambda j: len(trial_times[j]))
                            trial_free[ref_j] = False

                        try:
                            trial_fit = DragTimingFit(trial_times, trial_lens, trial_weights, trial_free, \
                                self.state_vect_mini, self.radiant_eci_mini, self.jdt_ref, \
                                gravity_factor=self.gravity_factor, max_toffset=self.max_toffset, \
                                n_knots=n_knots, penalty=penalty, gap_penalty_factor=gap_penalty_factor, \
                                drop_grid_func=drop_grid_func, \
                                air_rotation=getattr(self, 'air_rotation', True), max_k0=max_k0, \
                                zero_drag_frac=zero_drag_frac, knot_lens=knot_lens)
                        except ValueError:
                            continue

                        if np.any(np.isclose(np.abs(trial_fit.time_offsets[trial_free]), self.max_toffset, \
                            atol=1e-4)):
                            continue

                        if trial_fit.res_rms_m < best_rms:
                            best_rms = trial_fit.res_rms_m
                            best_drop = i

                    # Ignore the offending station and re-estimate timings cleanly
                    if best_drop is not None:
                        off_obs = self.observations[best_drop]
                        off_obs.ignore_station = True
                        off_obs.ignore_list = np.ones(len(off_obs.time_data), dtype=np.uint8)
                        if self.verbose:
                            self.log.info("Station {:s} ignored, its clock is off by more than " \
                                "{:.2f} s".format(str(off_obs.station_id), self.max_toffset))
                        return self.estimateDragTiming(weights, drop_grid_func=drop_grid_func, \
                            penalty=penalty, gap_penalty_factor=gap_penalty_factor, n_knots=n_knots, \
                            check_clock_outliers=True, max_k0=max_k0, zero_drag_frac=zero_drag_frac, \
                            check_early_drag=check_early_drag)


        ### Use the drag from the first point if the meteor already decelerates there ###

        if check_early_drag and (zero_drag_frac > 0.0):

            try:
                full_fit = DragTimingFit(st_times, st_lens, weights, free_mask, self.state_vect_mini, \
                    self.radiant_eci_mini, self.jdt_ref, gravity_factor=self.gravity_factor, \
                    max_toffset=self.max_toffset, n_knots=n_knots, penalty=penalty, \
                    gap_penalty_factor=gap_penalty_factor, drop_grid_func=drop_grid_func, \
                    air_rotation=getattr(self, 'air_rotation', True), max_k0=max_k0, knot_lens=knot_lens)
            except ValueError:
                full_fit = None

            # Skip drag at the first point which is too large to be real, as errors of the first points cause it
            if (full_fit is not None) and (full_fit.ballisticCoeffAtFrac(0.0) <= DRAG_LATE_K_MAX):

                # Compare both fits with the noise of the better one
                res_scale = min(full_fit.res_scale_w, drag_fit.res_scale_w)
                dchi2 = drag_fit.chiSquare(res_scale, tau_int=full_fit.res_tau_int) \
                    - full_fit.chiSquare(res_scale, tau_int=full_fit.res_tau_int)

                if dchi2 > DRAG_EARLY_MIN_DCHI2:
                    drag_fit = full_fit


        ### Apply estimated timing offsets and compute initial velocity and lags ###

        time_diffs = drag_fit.time_offsets.copy()
        for obs, t_diff in zip(self.observations, time_diffs):

            if self.verbose and self.estimate_timing_vel:
                self.log.info("STATION {:s} TIME OFFSET = {:.6f} s".format(str(obs.station_id), t_diff))

            if np.isnan(t_diff) or np.isinf(t_diff):
                continue

            obs.time_data = obs.time_data + t_diff
            if obs.excluded_time is not None:
                obs.excluded_time = [ex_time + t_diff for ex_time in obs.excluded_time]

        # Extract initial velocity and tangent lag line from the start of the smooth drag fit
        v_init = float(drag_fit.vel_grid[0])
        v_init_stddev = float(drag_fit.v_init_stddev)
        intercept = float(drag_fit.len_grid[0] - v_init*drag_fit.time_grid[0])
        velocity_fit = [v_init, intercept]

        # Compute lags relative to the initial-velocity tangent line for every station
        for obs in self.observations:
            obs.lag = obs.state_vect_dist - self.gravityLengthAlongPath(self.observations, obs.time_data) \
                - lineFunc(obs.time_data, *velocity_fit)
            obs.lag_line = list(velocity_fit)
            obs.v_init = v_init
            obs.v_init_stddev = v_init_stddev

        # Store timing residual metrics
        self.timing_res = drag_fit.res_mean_abs_s
        self.timing_stddev = drag_fit.res_rms_s

        return True, drag_fit, time_diffs, v_init, v_init_stddev, velocity_fit



    def _estimateEarlyPhotometricK(self, v_ref):
        """ Estimate the single-body initial ballistic coefficient K_body from the trajectory's absolute
            magnitudes using a cube-root photometric-mass scaling.

        Arguments:
            v_ref: [float] Reference meteor speed for the photometric mass integral (m/s).

        Return:
            k_body: [float] Estimated single-body ballistic coefficient (m^2/kg), or None if no valid
                magnitudes are available.
        """

        from wmpl.Utils.Physics import calcMass

        masses = []
        for obs in self.observations:
            if obs.ignore_station:
                continue

            mags = getattr(obs, 'absolute_magnitudes', None)
            if (mags is None) or (len(mags) < 3):
                continue

            t_arr = np.asarray(obs.time_data, dtype=np.float64)
            m_arr = np.asarray(mags, dtype=np.float64)
            valid = np.isfinite(t_arr) & np.isfinite(m_arr) & (m_arr > -20.0) & (m_arr < 15.0)
            if np.count_nonzero(valid) < 3:
                continue

            t_v = t_arr[valid]
            m_v = m_arr[valid]
            order = np.argsort(t_v)
            t_v = t_v[order]
            m_v = m_v[order]
            dur = float(t_v[-1] - t_v[0])
            if dur <= 0.01:
                continue

            try:
                m_phot = float(calcMass(t_v, m_v, float(v_ref), tau=0.007, P_0m=840.0))
                if np.isfinite(m_phot) and (m_phot > 0.0):
                    masses.append((dur, m_phot))
            except Exception:
                continue

        if not masses:
            return None

        # Use the median across stations covering at least half of the longest observed light-curve duration
        max_dur = max(dur for dur, _ in masses)
        good = [mp for dur, mp in masses if dur >= 0.5*max_dur]
        m_est = float(np.median(good)) if good else float(np.median([mp for _, mp in masses]))
        return float(np.clip(DRAG_PHOTOMETRIC_K_COEFF/(m_est**(1.0/3.0)), \
            DRAG_PHOTOMETRIC_K_MIN, DRAG_PHOTOMETRIC_K_MAX))



    def _applyEarlyDecelCorrection(self, drag_fit):
        """ Apply the analytical early-track deceleration back-correction after a zero-early-drag fit when
            using 'early_decel_from_late_drag' or 'early_decel_from_photometric_mass'.

        Arguments:
            drag_fit: [DragTimingFit object] Converged drag-timing fit from the coupled solver.
        """

        method = getattr(self, 'drag_initial_velocity_method_used', 'full_drag_fit')
        self.drag_k_early = None
        self.drag_dv_early = 0.0

        if method not in ('early_decel_from_late_drag', 'early_decel_from_photometric_mass'):
            return

        if getattr(drag_fit, 'zero_drag_frac', 0.0) <= 0.0:
            return

        # Determine the single-body early ballistic coefficient according to the selected method
        k_early = None
        if method == 'early_decel_from_photometric_mass':
            k_early = self._estimateEarlyPhotometricK(float(drag_fit.vel_grid[0]))

        # Use the capped late-track drag estimate as primary for early_decel_from_late_drag or as fallback
        if k_early is None:
            k_late = drag_fit.ballisticCoeffAtFrac(DRAG_LATE_K_REF_FRAC)
            k_early = float(np.clip(DRAG_LATE_K_RATIO*k_late, 0.0, DRAG_LATE_K_MAX))

        v_beg, dv_early = drag_fit.backCorrectEarlyDecel(k_early)
        self.drag_k_early = float(k_early)
        self.drag_dv_early = float(dv_early)
        drag_fit.k_early_used = float(k_early)
        drag_fit.dv_early_corr = float(dv_early)
        drag_fit.v_init_raw = float(drag_fit.vel_grid[0])

        # Update initial velocity, tangent lag line, and per-station lags consistently
        if dv_early > 0.0:
            self.v_init = v_beg
            intercept = float(drag_fit.len_grid[0] - v_beg*drag_fit.time_grid[0])
            self.velocity_fit = [v_beg, intercept]
            for obs in self.observations:
                obs.v_init = v_beg
                obs.lag_line = list(self.velocity_fit)
            self.calcLag(self.observations, velocity_fit=self.velocity_fit)
            self.jacchia_fit = self.fitJacchiaLag(self.observations)



    def _runDragCoupledCore(self, _rerun_bad_picks=False, _mc_run=False, _orig_obs=None):
        """ Run the coupled line-of-sight and physical drag-timing solver up through residual calculation
            and optional bad-pick rejection.

        Keyword arguments:
            _rerun_bad_picks: [bool] Internal flag set on the post-outlier-rejection pass. False by default.
            _mc_run: [bool] Internal flag set during Monte Carlo runs. False by default.
            _orig_obs: [list] Internal noise-free observations used for dynamics and timing in MC runs.
                None by default.

        Return:
            [bool] True if solving succeeded, False otherwise.
        """

        ### Initialize drag-coupled solver settings and baselines ###

        max_iter = getattr(self, 'drag_max_iter', DRAG_TRAJ_MAX_ITER)
        dt_tol = getattr(self, 'drag_dt_tol', DRAG_TRAJ_DT_TOL)
        penalty = getattr(self, 'drag_penalty', 1.0)
        gap_penalty_factor = getattr(self, 'drag_gap_penalty', 1.0)
        n_knots = getattr(self, 'drag_n_knots', None)
        max_k0 = getattr(self, 'drag_max_k0', DRAG_TRAJ_MAX_K0)

        # Resolve the early-deceleration method once on the nominal pass (MC runs keep the nominal choice).
        #   Meteors with gaps, shallow entry angles (<= 10 deg), or long deep tracks always use full_drag_fit,
        #   and the first pass takes it for the ones which already decelerate at their first point.
        if (not _mc_run) and (not _rerun_bad_picks):
            req_method = getattr(self, 'drag_initial_velocity_method', 'full_drag_fit')
            if (req_method == 'full_drag_fit') or self.dragFitNeeded():
                self.drag_initial_velocity_method_used = 'full_drag_fit'
            else:
                self.drag_initial_velocity_method_used = req_method

        method_used = getattr(self, 'drag_initial_velocity_method_used', 'full_drag_fit')
        zero_drag_frac = 0.0 if (method_used == 'full_drag_fit') else DRAG_EARLY_ZERO_FRAC

        # Capture warm-start drag parameters and residual scale from the nominal solution during MC runs
        warm_params = None
        warm_scale = None
        prev_drag = getattr(self, 'drag_timing_fit', None)
        if _mc_run and (prev_drag is not None):
            warm_params = np.r_[prev_drag.drag_params, np.zeros(prev_drag.n_free)]
            warm_scale = getattr(prev_drag, 'res_scale_w', prev_drag.res_scale_m)

        # Shift earliest observation to t = 0 and update reference JD
        self._normalizeTimes()

        # Keep an aligned working copy of noise-free observations during MC runs, converted to alt/az
        #   (meastype 2) to match trajNoiseGenerator() regardless of the original input meastype
        orig_obs_work = None
        if _mc_run and (_orig_obs is not None):
            orig_obs_work = copy.deepcopy(_orig_obs)
            for obs_o, obs_n in zip(orig_obs_work, self.observations):
                obs_o.time_data = np.copy(obs_n.time_data)
                obs_o.JD_data = self.jdt_ref + obs_o.time_data/86400.0
                obs_o.ignore_station = obs_n.ignore_station
                obs_o.ignore_list = np.copy(obs_n.ignore_list)
                if self.meastype == 2:
                    obs_o.meas1 = np.copy(obs_o.azim_data)
                    obs_o.meas2 = np.copy(obs_o.elev_data)
                    obs_o.radec_jd = None

        # Compute intersecting-planes seed geometry and statistical station weights
        weights = self._solveIntersectingPlanes()

        # Preserve supplied fixed offsets and cumulative input-data timing baselines across reruns and MC
        if (_rerun_bad_picks or _mc_run) and (getattr(self, 'time_diffs_final', None) is not None) \
            and (len(self.time_diffs_final) == len(self.observations)):
            cum_offsets = np.array(self.time_diffs_final, dtype=np.float64)
        else:
            fixed_copy = getattr(self, 'fixed_time_offsets_copy', {})
            cum_offsets = np.array([float(fixed_copy.get(str(obs.station_id), 0.0)) \
                for obs in self.observations], dtype=np.float64)


        ### Iterate coupled line-of-sight and drag-timing passes ###

        # Cap MC runs to 2 passes since clocks are already aligned
        n_passes = 2 if _mc_run else max_iter
        drag_fit = None
        dt_step = np.zeros(len(self.observations), dtype=np.float64)

        # Drop MC runs by gravity from their first pass with the speeds of the nominal solution, so that a run
        #   without noise reproduces the nominal fit instead of refitting the clocks on the straight line
        mc_gravity = _mc_run and (prev_drag is not None) and (self.gravity_vel is not None)

        for it in range(n_passes):

            # Recompute station ECI coordinates if the previous pass shifted clocks
            if (it > 0) and (np.max(np.abs(dt_step)) > 0.0):
                self._reinitObservations(weights=weights, incident_angles=self.incident_angles)

            use_gravity = ((it > 0) or mc_gravity) and self.gravity_correction

            # Update gravity drop reference point and vertical entry speed when the drop is applied
            if use_gravity and (self.gravity_vel is not None):
                eci0, self.gravity_r0 = gravityDropReference(self.observations, self.state_vect_mini, \
                    self.radiant_eci_mini, v_init=self.v_init)
                self.calcV0z(eci0, self.radiant_eci_mini)

            # Solve the 3D line of sight (on noisy observations during MC runs)
            self._solveLineOfSight(weights, use_gravity)

            # Switch to noise-free observations before projecting lengths and fitting drag in MC runs
            noisy_obs_backup = None
            if _mc_run and (orig_obs_work is not None):
                noisy_obs_backup = list(self.observations)
                self.observations = orig_obs_work
                if (it > 0) and (np.max(np.abs(dt_step)) > 0.0):
                    self._reinitObservations(weights=weights, incident_angles=self.incident_angles)
                    orig_obs_work = self.observations

            # Project observations onto the fitted line to obtain lengths along the trajectory
            self.calcVelocity(self.state_vect_mini, self.radiant_eci_mini, self.observations, weights, \
                gravity=use_gravity)

            # Warm-start Pass 2+ from the previous drag parameters with zero incremental dt
            if drag_fit is not None:
                warm_params = np.r_[drag_fit.drag_params, np.zeros(drag_fit.n_free)]
                warm_scale = getattr(drag_fit, 'res_scale_w', drag_fit.res_scale_m)

            # Build gravity drop evaluator along the length grid when gravity is active
            drop_func = None
            drop_fit = drag_fit if (drag_fit is not None) else (prev_drag if mc_gravity else None)
            if use_gravity and (self.gravity_vel is not None) and (drop_fit is not None):
                t0_drop = dropTimeOrigin(self.observations)
                eci0_drop = gravityDropOrigin(self.observations, self.state_vect_mini, \
                    self.radiant_eci_mini, self.gravity_vel, t0_drop)
                prev_fit = drop_fit
                drop_func = lambda lg, pf=prev_fit, e0=eci0_drop, t0=t0_drop: gravityDropVectors(e0, \
                    self.radiant_eci_mini, pf.timeAtLength(lg) - t0, self.gravity_vel, t0, \
                    self.gravity_factor, air_rotation=getattr(self, 'air_rotation', True))

            # Fit the physical drag model and free station timing offsets jointly
            prev_pass_fit = drag_fit
            success, drag_fit, dt_step, v_init, v_init_std, vel_fit = self.estimateDragTiming(weights, \
                drop_grid_func=drop_func, penalty=penalty, gap_penalty_factor=gap_penalty_factor, \
                n_knots=n_knots, check_clock_outliers=((it == 0) and (not _mc_run)), \
                params_init=warm_params, res_scale_init=warm_scale, max_k0=max_k0, \
                zero_drag_frac=zero_drag_frac, \
                check_early_drag=((it == 0) and (not _mc_run) and (not _rerun_bad_picks)))

            self.timing_minimization_successful = success
            if not success:
                if self.verbose:
                    self.log.info("Unable to minimize drag-coupled timing")
                return False

            # Keep the drag from the first point in all further passes if the measurements needed it
            if (zero_drag_frac > 0.0) and (drag_fit.zero_drag_frac == 0.0):
                zero_drag_frac = 0.0
                self.drag_initial_velocity_method_used = 'full_drag_fit'
                if self.verbose:
                    self.log.info("Full drag fit used, the meteor decelerates from its first point")

            # Accumulate station timing offsets and store updated velocity parameters
            cum_offsets = cum_offsets + dt_step
            self.time_diffs = dt_step
            self.v_init = v_init
            self.v_init_stddev = v_init_std
            self.velocity_fit = vel_fit

            # Update speeds used by the gravity drop calculation
            t_rel = np.linspace(drag_fit.time_grid[0], drag_fit.time_grid[-1], GRAVITY_DROP_POINTS)
            v_rel = np.interp(t_rel, drag_fit.time_grid, drag_fit.vel_grid)
            self.gravity_vel = (t_rel, v_rel)

            # Zero weights for any station ignored during clock-outlier rejection
            weights = [w if not obs.ignore_station else 0.0 for w, obs in zip(weights, self.observations)]
            for w, obs in zip(weights, self.observations):
                obs.weight = w

            # Carry updated timings back to noisy observations for the next MC LoS pass
            if _mc_run and (noisy_obs_backup is not None):
                for obs_o, obs_n in zip(self.observations, noisy_obs_backup):
                    obs_n.time_data = np.copy(obs_o.time_data)
                orig_obs_work = list(self.observations)
                self.observations = noisy_obs_backup

            if numStationsNotIgnored(self.observations) < 2:
                return False

            # Compute the largest change of the model speeds since the previous pass, if there was one
            dv_step = 0.0
            if prev_pass_fit is not None:
                dv_step = float(np.max(np.abs(drag_fit.vel_grid \
                    - prev_pass_fit.velocityAtLength(drag_fit.len_grid))))

            # Stop once the required passes have run and the clock shifts and the speeds have converged, as
            #   the gravity drop of a pass takes the speeds of the previous one
            min_passes = 2 if (self.gravity_correction or self.estimate_timing_vel) else 1
            if (it + 1 >= min_passes) and (np.max(np.abs(dt_step)) < dt_tol) and (dv_step < DRAG_TRAJ_DV_TOL):
                break


        # Check the knots at the flares against a fit without them, on the points of the last pass
        knots_dropped = False
        if (not _mc_run) and np.any(getattr(drag_fit, 'is_knot_ramp', [])):
            knots_dropped = self._checkFlareKnots(drag_fit, drop_grid_func=drop_func, penalty=penalty, \
                gap_penalty_factor=gap_penalty_factor, n_knots=n_knots, max_k0=max_k0) is not None


        ### Finalize derived trajectory quantities and filter outlier picks ###

        # Switch to noise-free observations for final derived quantities in MC runs
        if _mc_run and (orig_obs_work is not None):
            self.observations = orig_obs_work

        # Refresh station ECI coordinates if the last pass shifted clocks appreciably
        if np.max(np.abs(dt_step)) >= 1e-3:
            self._reinitObservations(weights=weights, incident_angles=self.incident_angles)
        else:
            for obs in self.observations:
                obs.JD_data = self.jdt_ref + obs.time_data/86400.0

        self.time_diffs_final = cum_offsets
        self.drag_timing_fit = drag_fit
        self.gravity_t0 = dropTimeOrigin(self.observations)

        if self.gravity_correction:
            eci0, self.gravity_r0 = gravityDropReference(self.observations, self.state_vect_mini, \
                self.radiant_eci_mini, v_init=self.v_init)
            self.calcV0z(eci0, self.radiant_eci_mini)

        # Recompute velocities, lags, Jacchia fit and geographic coordinates on the final trajectory
        self.calcVelocity(self.state_vect_mini, self.radiant_eci_mini, self.observations, weights, \
            gravity=self.gravity_correction)
        self.calcLag(self.observations, velocity_fit=self.velocity_fit)
        self.jacchia_fit = self.fitJacchiaLag(self.observations)
        self.calcLLA(self.state_vect_mini, self.radiant_eci_mini, self.observations)

        # Apply optional initial velocity override above a user-specified height
        if self.v_init_ht is not None:
            v_ht_avg, intercept_ht_avg, v_ht_stddev = self.calcAvgVelocityAboveHt(self.observations, \
                1000.0*self.v_init_ht, weights)
            if v_ht_avg is not None:
                self.v_init = v_ht_avg
                self.v_init_stddev = v_ht_stddev
                self.velocity_fit = [self.v_init, intercept_ht_avg]
                self.calcLag(self.observations, velocity_fit=self.velocity_fit)
                self.jacchia_fit = self.fitJacchiaLag(self.observations)

        # Compute ECI, equatorial, horizontal coordinates, residuals and absolute magnitudes
        self.calcECIEqAltAz(self.state_vect_mini, self.radiant_eci_mini, self.observations)
        self.calcAllResiduals(self.state_vect_mini, self.radiant_eci_mini, self.observations)
        self.calcAbsMagnitudes()

        # Apply analytical early-track deceleration reconstruction when using a zero-early-drag method
        if self.v_init_ht is None:
            self._applyEarlyDecelCorrection(drag_fit)

        # Reject angular outlier picks and re-solve once when pick filtering is enabled
        if self.filter_picks and (not _rerun_bad_picks) and (not _mc_run):

            picks_rejected = 0
            for obs in self.observations:

                if obs.ignore_station:
                    continue

                used = obs.ignore_list == 0
                if np.count_nonzero(used) < 4:
                    continue

                good_picks = used & (obs.ang_res < (np.mean(obs.ang_res[used]) \
                    + self.reject_n_sigma_outliers*obs.ang_res_std))
                if np.count_nonzero(good_picks) < 4:
                    continue

                rejected = used & (~good_picks)
                if np.any(rejected):
                    picks_rejected += int(np.count_nonzero(rejected))
                    obs.ignore_list[rejected] = 1

            if picks_rejected:
                if self.verbose:
                    self.log.info("")
                    self.log.info( \
                        "---------------------------------------------------------------------------------")
                    self.log.info("Updating the solution after rejecting {} bad picks...".format( \
                        picks_rejected))
                    self.log.info( \
                        "---------------------------------------------------------------------------------")
                self._reinitObservations()
                return self._runDragCoupledCore(_rerun_bad_picks=True, _mc_run=False, _orig_obs=None)

            elif self.verbose:
                self.log.info("All picks are within {:.1f} sigma...".format(self.reject_n_sigma_outliers))

        # Solve again without the knots at the flares if they were dropped
        if knots_dropped:
            if self.verbose:
                self.log.info("Updating the solution without the knots of K at the flares...")
            self._reinitObservations()
            return self._runDragCoupledCore(_rerun_bad_picks=True, _mc_run=False, _orig_obs=None)

        return True



    def _finishRun(self, _mc_run=False, mc_cancel_check=None):
        """ Compute the orbit (with optional pre-atmospheric air-column drag correction), run Monte Carlo
            uncertainties, save reports/pickles/KML/plots and return the final trajectory.

        Keyword arguments:
            _mc_run: [bool] True if running inside a Monte Carlo worker. False by default.

        Return:
            [Trajectory object or None] Final trajectory, or None when _mc_run is True.
        """

        ### CALCULATE ORBIT ###
        ######################################################################################################

        if self.calc_orbit:

            # Calculate average velocity and average ECI position of the trajectory
            self.v_avg, self.state_vect_avg, self.jd_avg = self.calcAverages(self.observations)

            # Store the orbit-solve convention so it can be reused when the orbit is recomputed later
            #   (e.g. by MetSim's saveUpdatedOrbit), taking the status of the last pass of the fit
            self.orbit_los_success = bool(self.los_mini_status)

            # Compute gated pre-atmospheric air-column drag velocity correction when drag fit is present
            self.dv_pre_atm = 0.0
            self.pre_atm_info = None
            drag_fit = getattr(self, 'drag_timing_fit', None)
            if drag_fit is not None:
                self.pre_atm_info = drag_fit.preAtmosphericVelocity()
                if getattr(self, 'pre_atm_correction', True) and self.pre_atm_info['applied'] \
                    and (self.v_init_ht is None):
                    self.dv_pre_atm = float(self.pre_atm_info['dv'])

            self.orbit = calcOrbit(self.radiant_eci_mini, self.v_init, self.v_avg, self.state_vect_mini, \
                self.rbeg_jd, stations_fixed=(not self.orbit_los_success), \
                reference_init=self.orbit_los_success, v_init_stddev_direct=self.v_init_stddev, \
                dv_pre_atm=self.dv_pre_atm)

            if self.verbose:
                self.log.info(self.orbit.__repr__(v_init_ht=self.v_init_ht))


        ######################################################################################################


        # Break if doing a Monte Carlo run
        if _mc_run:
            return None


        if self.monte_carlo:

            # Do a Monte Carlo estimate of the uncertainties in all calculated parameters
            traj_best, uncertainties = monteCarloTrajectory(self, mc_runs=self.mc_runs, \
                mc_pick_multiplier=self.mc_pick_multiplier, noise_sigma=self.mc_noise_std, \
                geometric_uncert=self.geometric_uncert, plot_results=self.save_results, \
                mc_cores=self.mc_cores, max_runs=self.mc_runs_max, cancel_check=mc_cancel_check)


            ### Save uncertainties to the trajectory object ###
            if uncertainties is not None:
                traj_uncer = copy.deepcopy(uncertainties)

                # Remove the list of all MC trajectories (it is unnecessarily big)
                traj_uncer.mc_traj_list = []

                # Set the uncertainties to the best trajectory (maintain compatibility with older version 
                #   before the typo fix)
                traj_best.uncertainties = traj_uncer
                traj_best.uncertanties = traj_uncer

            ######


            # Copy uncertainties to the geometrical trajectory
            self = copyUncertainties(traj_best, self)


        else:
            uncertainties = None


        #### SAVE RESULTS ###
        ######################################################################################################

        # Compute the trajectory ID
        if (self.traj_id is None) or (self.traj_id == "None"):
            self.traj_id = generateTrajectoryID(self)

        if self.monte_carlo:
            traj_best = addTrajectoryID(traj_best)


        if self.save_results or self.show_plots:

            # Save Monte Carlo results
            if self.monte_carlo:

                traj_best.save_results = self.save_results
                traj_best.show_plots = self.show_plots

                # Monte Carlo output directory
                mc_output_dir = os.path.join(self.output_dir, 'Monte Carlo')
                mc_file_name = self.file_name + "_mc"


                if self.save_results:

                    if self.verbose:
                        self.log.info("Saving Monte Carlo results...")

                    # Save the picked trajectory structure with Monte Carlo points
                    savePickle(traj_best, mc_output_dir, mc_file_name + '_trajectory.pickle')

                    # Save the uncertainties
                    savePickle(uncertainties, mc_output_dir, mc_file_name + '_uncertainties.pickle')

                    # Save trajectory report
                    traj_best.saveReport(mc_output_dir, mc_file_name + '_report.txt', \
                        uncertainties=uncertainties, verbose=self.verbose)

                # Save and show plots
                traj_best.savePlots(mc_output_dir, mc_file_name, show_plots=self.show_plots)


            ## Save original picks results
            if self.save_results:

                if self.verbose:
                    self.log.info("Saving results with original picks...")

                # Save the picked trajectory structure with original points
                savePickle(self, self.output_dir, self.file_name + '_trajectory.pickle')

                # Save trajectory report with original points
                self.saveReport(self.output_dir, self.file_name + '_report.txt', \
                        uncertainties=uncertainties, verbose = not self.monte_carlo)

                # Save the 3D KML, without stopping the solver if it fails
                if getattr(self, 'save_kml', False):

                    try:
                        from wmpl.Utils.TrajectoryKML import trajectoryToKML
                        trajectoryToKML(self, os.path.join(self.output_dir, self.file_name + '_3D.kml'), \
                            measured=getattr(self, 'kml_measured', False))

                    except Exception as e:
                        self.log.warning("WARNING: The 3D KML could not be saved: {:s}".format(repr(e)))


            # Save and show plots
            self.savePlots(self.output_dir, self.file_name, \
                show_plots=(self.show_plots and not self.monte_carlo))


        ######################################################################################################


        # Return the best trajectory
        if self.monte_carlo:
            return traj_best

        else:
            return self



    def dragFitNeeded(self):
        """ Decide whether the deceleration of the meteor needs the drag-coupled solver, from the
            intersecting planes solution. The drag fit is used if the stations lack enough pairwise length
            overlap for the legacy timing solver, if the observations of all stations have an unobserved gap
            longer than a part of the observed length, if the entry angle is shallow, or if the meteor is
            both long and deep.

        Return:
            [bool] True if the drag-coupled solver should be used.
        """

        nonignored_observations = [obs for obs in self.observations if not obs.ignore_station]
        if len(nonignored_observations) < 2:
            return False

        # Take the intersection of the pair of stations with the largest convergence angle
        intersection_list = []
        for i, obs1 in enumerate(nonignored_observations):
            for obs2 in nonignored_observations[i + 1:]:
                intersection_list.append(PlaneIntersection(obs1, obs2))

        best_inter = max(intersection_list, key=attrgetter('conv_angle'))
        radiant_eci = best_inter.radiant_eci

        # Project the used points of all stations on the trajectory line
        obs_list = []
        len_list = []
        point_list = []
        time_list = []
        for obs in nonignored_observations:

            used_picks = np.array(obs.ignore_list) == 0
            if not np.any(used_picks):
                continue

            _, rad_cpa, _ = findClosestPoints_vect(obs.stat_eci_los[used_picks], \
                obs.meas_eci_los[used_picks], best_inter.cpa_eci, radiant_eci)

            # Measure the lengths in the direction of flight
            obs_list.append(obs)
            len_list.append(np.dot(rad_cpa - best_inter.cpa_eci, -radiant_eci))
            point_list.append(rad_cpa)
            time_list.append(obs.time_data[used_picks])

        if len(len_list) < 2:
            return False

        # Check that stations form one connected overlap graph using the same directional overlap and
        #   exclusion checks as pairTimingPoints() and comparedStationPairs()
        n_stat = len(len_list)
        bounds = [(float(np.min(arr)), float(np.max(arr))) for arr in len_list]
        adj = [[] for _ in range(n_stat)]
        for i in range(n_stat):
            lo_i, hi_i = bounds[i]
            excl_range = obs_list[i].excluded_indx_range
            for j in range(i + 1, n_stat):
                common_len_j = len_list[j][(len_list[j] >= lo_i) & (len_list[j] <= hi_i)]
                if len(common_len_j) < 4:
                    continue

                if excl_range:
                    excl_min, excl_max = excl_range
                    if (excl_min < len(len_list[i])) and (excl_max < len(len_list[i])):
                        len_i_excl_min = len_list[i][excl_min]
                        len_i_excl_max = len_list[i][excl_max]
                        common_len_j = common_len_j[~((common_len_j >= len_i_excl_min) \
                            & (common_len_j <= len_i_excl_max))]

                if len(common_len_j) > 0:
                    adj[i].append(j)
                    adj[j].append(i)

        visited = set([0])
        stack = [0]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)

        if len(visited) < n_stat:
            if self.verbose:
                print("Drag fit used, stations lack sufficient pairwise overlap for legacy timing")
            return True

        len_all = np.concatenate(len_list)
        point_all = np.vstack(point_list)
        time_all = np.concatenate(time_list)

        # Take the largest of the median point spacings of the stations
        step_list = [np.median(np.diff(np.sort(len_arr))) for len_arr in len_list if len(len_arr) > 1]
        med_step = max(step_list) if step_list else 0.0

        # Find gaps between the points of all stations which are longer than a part of the observed length
        #   and than a few frames, with enough points on both sides not to count isolated points
        len_sorted = np.sort(len_all)
        gap_thresh = max(DRAG_TRAJ_MIN_GAP, DRAG_TRAJ_GAP_FACTOR*med_step, \
            DRAG_AUTO_MIN_GAP_FRAC*(len_sorted[-1] - len_sorted[0]))
        gap_indices = np.flatnonzero(np.diff(len_sorted) > gap_thresh)
        gap_indices = gap_indices[(gap_indices + 1 >= DRAG_AUTO_MIN_GAP_POINTS) \
            & (len(len_sorted) - gap_indices - 1 >= DRAG_AUTO_MIN_GAP_POINTS)]

        # Use the drag fit if there is an unobserved gap
        if len(gap_indices):
            if self.verbose:
                print("Drag fit used, the observations have an unobserved gap of {:.1f} km".format(\
                    np.max(np.diff(len_sorted)[gap_indices])/1000))
            return True

        # Compute the entry angle as the elevation of the radiant at the beginning of the meteor
        beg_point = point_all[np.argmin(len_all)]
        entry_angle = np.pi/2 - angleBetweenVectors(radiant_eci, vectNorm(beg_point))

        if np.degrees(entry_angle) < DRAG_AUTO_MAX_ENTRY_ANGLE:
            if self.verbose:
                print("Drag fit used, the entry angle is {:.1f} deg".format(np.degrees(entry_angle)))
            return True

        # Compute the duration and the end height
        duration = np.max(time_all) - np.min(time_all)
        end_point = point_all[np.argmax(len_all)]
        _, _, ht_end = ecef2LatLonAlt(*end_point)

        if (duration > DRAG_AUTO_MIN_DURATION) and (ht_end < DRAG_AUTO_MAX_END_HT):
            if self.verbose:
                print("Drag fit used, the duration is {:.2f} s and the end height {:.1f} km".format(\
                    duration, ht_end/1000))
            return True

        if self.verbose:
            print("Drag fit not used, entry angle {:.1f} deg, duration {:.2f} s, end height {:.1f} km"\
                .format(np.degrees(entry_angle), duration, ht_end/1000))

        return False



    def run(self, _rerun_timing=False, _rerun_bad_picks=False, _mc_run=False, _orig_obs=None, \
        _prev_toffsets=None, mc_cancel_check=None):
        """ Estimate the trajectory from the given input points. 
        
        Keyword arguments (internal flags, DO NOT SPECIFY MANUALLY!):
            _rerun_timing: [bool] Internal flag. Is it True when everything is recalculated upon estimating 
                the difference in timings, so it breaks the second trajectory run after updating the values
                of R.A., Dec, velocity, etc. The second pass also runs without the timing estimation when the
                gravity correction is on, as it is the pass which applies the gravity drop.
            _rerun_bad_picks: [bool] Internal flag. It is True when a second pass of trajectory estimation is
                run with bad picks removed, thus improving the solution.
            _mc_run: [bool] Internal flag. True if the solver is calculating a Monte Carlo run.
            _orig_obs: [list] Used for Monte Carlo. A list of original observations, with no added noise.
                Used for calculating all other parameters after the trajectory with noise has been estimated.
            _prev_toffsets: [ndarray] Internal variable. Used for keeping the initially estimated timing 
                offsets from the first run of the solver. None by default.


        Return:
            traj_best: [Trajectory object] The best trajectory from all Monte Carlo runs. If no Monte Carlo
                runs were performed, the pure LoS trajectory will be returned.

        """

        # Record the version of the code which computes this solution
        wmpl_git = wmplGitInfo()
        self.solver_version = SOLVER_VERSION
        self.wmpl_commit = wmpl_git['commit'] or "unknown"
        self.wmpl_modified = wmpl_git['dirty']

        # Make sure there are at least 2 stations
        if numStationsNotIgnored(self.observations) < 2:
            
            self.log.info('At least 2 sets of measurements from 2 stations are needed to estimate the ' \
                'trajectory!')

            return None


        # Trajectories pickled before the beginning of the gravity drop was kept do not have it
        if not hasattr(self, 'gravity_r0'):
            self.gravity_r0 = None

        # Trajectories pickled before the drop across the path was added do not have the speeds for it
        if not hasattr(self, 'gravity_vel'):
            self.gravity_vel = None

        # Trajectories pickled before the rotation of the air was added are solved with it
        if not hasattr(self, 'air_rotation'):
            self.air_rotation = True

        # Choose the solver for this meteor in the automatic mode (Monte Carlo runs keep the nominal choice)
        if getattr(self, 'drag_fit_auto', False) and (not _mc_run) and (not _rerun_timing) \
            and (not _rerun_bad_picks):

            self.drag_fit_timing = self.dragFitNeeded()

        # Dispatch to the integrated drag-coupled solver when enabled
        if getattr(self, 'drag_fit_timing', False) and (not _rerun_timing) and (not _rerun_bad_picks):
            if not self._runDragCoupledCore(_mc_run=_mc_run, _orig_obs=_orig_obs):
                return None
            return self._finishRun(_mc_run=_mc_run, mc_cancel_check=mc_cancel_check)


        # Shift earliest observation to t = 0 and update reference JD
        self._normalizeTimes()

        # Compute intersecting planes seed geometry and statistical station weights
        weights = self._solveIntersectingPlanes()

        # Minimize angular line-of-sight deviations (with gravity drop on Pass 2)
        self._solveLineOfSight(weights, (_rerun_timing and self.gravity_correction))


        # If running a Monte Carlo run, switch the observations to the original ones, so the noise does not 
        # influence anything except the radiant position
        if (_mc_run or _rerun_timing) and (_orig_obs is not None):
                
            # Store the noisy observations for later
            self.obs_noisy = list(self.observations)

            # Replace the noisy observations with original observations
            self.observations = _orig_obs


            # If this is the run of recalculating the parameters after updating the timing, preserve the
            # timing as well
            if _rerun_timing:
                for obs, obs_noise in zip(self.observations, self.obs_noisy):
                    obs.time_data = np.copy(obs_noise.time_data)


        # Calculate velocity at each point
        self.calcVelocity(self.state_vect_mini, self.radiant_eci_mini, self.observations, weights, \
            gravity=(_rerun_timing and self.gravity_correction))


        if self.verbose and self.estimate_timing_vel:
            self.log.info('Estimating initial velocity and timing differences...')



        # # Show the pre-time corrected time vs. length
        # if not _rerun_timing:

        #     ### PLOT DISTANCE FROM RADIANT STATE VECTOR POSITION ###
        #     ######################################################################################################
        #     for obs in self.observations:

        #         # Extract points that were not ignored
        #         used_times = obs.time_data[obs.ignore_list == 0]
        #         used_dists = obs.state_vect_dist[obs.ignore_list == 0]

        #         plt_handle = plt.plot(used_dists/1000, used_times, marker='x', label=str(obs.station_id), \
        #             zorder=3)


        #         # Plot ignored points
        #         if np.any(obs.ignore_list):

        #             ignored_times = obs.time_data[obs.ignore_list > 0]
        #             ignored_dists = obs.state_vect_dist[obs.ignore_list > 0]
                        
        #             plt.scatter(ignored_dists/1000, ignored_times, facecolors='k', \
        #                 edgecolors=plt_handle[0].get_color(), marker='o', s=8, zorder=4, \
        #                 label='{:s} ignored points'.format(str(obs.station_id)))


        #     plt.title("Distances from state vector, before time correction")

        #     plt.ylabel('Time (s)')
        #     plt.xlabel('Distance from state vector (km)')
            
        #     plt.legend()
        #     plt.grid()
        #     plt.gca().invert_yaxis()

        #     plt.tight_layout()

        #     plt.show()


        # Calculate the lag ONLY if it was not calculated during timing estimation
        if self.observations[0].lag is None:

            # Calculate lag
            self.calcLag(self.observations)
            
        if self.verbose:
            self.log.info('timing data entering optimisation')
            for obs in self.observations:
                self.log.info('{}: {}'.format(obs.station_id, obs.time_data))

        # Estimate the timing difference between stations and the initial velocity and update the time
        (
            self.timing_minimization_successful, 
            self.velocity_fit, 
            self.v_init, 
            self.v_init_stddev,
            self.time_diffs, 
            self.observations 
        ) = self.estimateTimingAndVelocity( \
            self.observations, 
            weights,
            estimate_timing_vel=self.estimate_timing_vel
            )


        # If estimating the timing failed, skip any further steps
        if not self.timing_minimization_successful:
            self.log.warning('unable to minimise timing')
            return None


        # Calculate velocity at each point with updated timings, and the timing residuals only if the timing
        #   was estimated
        self.calcVelocity(self.state_vect_mini, self.radiant_eci_mini, self.observations, weights, \
            calc_res=(_rerun_timing and self.estimate_timing_vel), calc_lengths=False)


        ### RERUN THE TRAJECTORY ESTIMATION WITH UPDATED TIMINGS ###
        ######################################################################################################

        # Runs only in the first pass of trajectory estimation and estimates timing offsets between stations
        if not _rerun_timing:

            # Assign the initial timing differences
            if not _rerun_bad_picks:
                self.time_diffs_final = self.time_diffs

            else:
                # Assign the timing differences after bad pick removal
                self.time_diffs_final += self.time_diffs


            # After the timing has been estimated, everything needs to be recalculated from scratch, and so
            #   with the gravity correction, as the first pass fits the line without the gravity drop, which
            #   needs the vertical velocity from that pass
            if self.estimate_timing_vel or self.gravity_correction:


                # Fit the speeds of the meteor against time in this pass, with which the gravity pass drops it.
                #   In a Monte Carlo run they are fitted to the observations the velocity was computed on, before
                #   switching back to the noisy ones, which have the same times
                if self.gravity_correction:
                    self.gravity_vel = self.calcGravityVelocity(self.observations)

                # If doing a Monte Carlo run, switch back to noisy observations
                if _mc_run and (_orig_obs is not None):

                    # Keep the updated timings
                    for obs, obs_noise in zip(self.observations, self.obs_noisy):
                        obs_noise.time_data = np.copy(obs.time_data)

                    # Switch back to noisy observations, but with updated timing
                    self.observations = self.obs_noisy

                # Make a copy of observations
                temp_observations = copy.deepcopy(self.observations)

                
                # Reset the observation points
                self.observations = []

                if self.verbose:
                    self.log.info("")
                    self.log.info("---------------------------------------------------------------------------------")
                    self.log.info("Updating the solution after the timing estimation...")
                    self.log.info("---------------------------------------------------------------------------------")

                # Reinitialize the observations with proper timing
                for obs in temp_observations:
                    self.infillWithObs(obs)

                # Reset fixed times to 0, as the timing offsets have already been applied
                for station in self.fixed_time_offsets:
                    self.fixed_time_offsets[station] = 0.0

                # Compute the beginning point and the vertical velocity of the gravity pass from this pass
                if self.gravity_correction:
                    eci0, self.gravity_r0 = gravityDropReference(self.observations, self.state_vect_mini, \
                        self.radiant_eci_mini, v_init=self.v_init)
                    self.calcV0z(eci0, self.radiant_eci_mini)

                # Re-run the trajectory estimation with updated timings. This will update all calculated
                # values up to this point
                self.run(_rerun_timing=True, _prev_toffsets=self.time_diffs, _orig_obs=_orig_obs)


        else:

            # In the second pass with updated timings, calculate the final timing offsets
            self.time_diffs_final += self.time_diffs


            return None


        ######################################################################################################


        # If running a Monte Carlo runs, switch the observations to the original ones, so noise does not 
        #   influence anything except the radiant position
        if _mc_run and (_orig_obs is not None):
                
            # Store the noisy observations for later
            self.obs_noisy = list(self.observations)

            # Replace the noisy observations with original observations
            self.observations = _orig_obs

            # Keep the updated timings
            for obs, obs_noise in zip(self.observations, self.obs_noisy):
                obs.time_data = np.copy(obs_noise.time_data)


        # Compute the geometry at the times moved by the second pass of the timing fit, and the lengths and
        #   the lag on it
        if self._refreshObservationTimes():

            self.calcVelocity(self.state_vect_mini, self.radiant_eci_mini, self.observations, weights, \
                gravity=self.gravity_correction)

            if self.velocity_fit is not None:
                for obs in self.observations:
                    obs.lag = obs.state_vect_dist - self.gravityLengthAlongPath(self.observations, \
                        obs.time_data) - lineFunc(obs.time_data, *self.velocity_fit)


        # If the stations have no time overlap at all, skip further computations
        if len([obs for obs in self.observations if not obs.ignore_station]) < 2:
            return None


        # Do a Jacchia exponential fit to the lag, per every station
        self.jacchia_fit = self.fitJacchiaLag(self.observations)

        # Store the time from which the drop is computed, for the fits which take the solution later
        self.gravity_t0 = dropTimeOrigin(self.observations)

        # Calculate latitude, longitude and altitude of each point closest to the radiant line, in WGS84
        self.calcLLA(self.state_vect_mini, self.radiant_eci_mini, self.observations)


        # Compute the initial velocity as the average velocity of all points above the given height
        #   (optional)
        if self.v_init_ht is not None:
            v_ht_avg, intercept_ht_avg, v_ht_stddev = self.calcAvgVelocityAboveHt(self.observations, \
                1000*self.v_init_ht, weights)

            # Assign this average velocity as the initial velocity if the fit was successful
            if v_ht_avg is not None:
                
                self.v_init = v_ht_avg
                self.v_init_stddev = v_ht_stddev
                self.velocity_fit = [self.v_init, intercept_ht_avg]

                # Recalculate the lag
                self.calcLag(self.observations, velocity_fit=self.velocity_fit)

                # Refit jacchia lag fit
                self.jacchia_fit = self.fitJacchiaLag(self.observations)


        # Calculate ECI positions of the CPA on the radiant line, RA and Dec of the points on the radiant
        # line as seen by the observers, the corresponding azimuth and elevation, and set arrays model_fit1 
        # and model_fit2 to be of the same type as the input parameters meas1 and meas2
        self.calcECIEqAltAz(self.state_vect_mini, self.radiant_eci_mini, self.observations)


        # Calculate horizontal, vertical and angular residuals from the lines of sight to the radiant line
        self.calcAllResiduals(self.state_vect_mini, self.radiant_eci_mini, self.observations)

        # Calculate absolute magnitudes
        self.calcAbsMagnitudes()


        ### REMOVE BAD PICKS AND RECALCULATE ###
        ######################################################################################################

        if self.filter_picks:
            if (not _rerun_bad_picks):

                picks_rejected = 0

                # Remove all picks which deviate more than N sigma in angular residuals
                for obs in self.observations:

                    # Skip ignored stations
                    if obs.ignore_station:
                        continue

                    # Skip stations with fewer than 4 used picks
                    used = obs.ignore_list == 0
                    if np.count_nonzero(used) < 4:
                        continue

                    # Find the used picks within N sigma of the used picks (the RMS of the residuals is
                    #   computed from the used picks only)
                    good_picks = used & (obs.ang_res < (np.mean(obs.ang_res[used]) \
                        + self.reject_n_sigma_outliers*obs.ang_res_std))

                    # If the number of good picks is below 4, do not remove any picks
                    if np.count_nonzero(good_picks) < 4:
                        continue

                    # Check if any used picks are rejected
                    rejected = used & (~good_picks)
                    if np.any(rejected):
                        picks_rejected += np.count_nonzero(rejected)

                        # Ignore bad picks
                        obs.ignore_list[rejected] = 1


                # Run only if some picks were rejected
                if picks_rejected:

                    # Make a copy of observations
                    temp_observations = copy.deepcopy(self.observations)
                    
                    # Reset the observation points
                    self.observations = []

                    if self.verbose:
                        self.log.info("")
                        self.log.info("---------------------------------------------------------------------------------")
                        self.log.info("Updating the solution after rejecting {} bad picks...".format( \
                            picks_rejected))
                        self.log.info("---------------------------------------------------------------------------------")

                    # Reinitialize the observations without the bad picks
                    for obs in temp_observations:
                        self.infillWithObs(obs)

                    
                    # Re-run the trajectory estimation with updated timings. This will update all calculated
                    # values up to this point
                    self.run(_rerun_bad_picks=True, _prev_toffsets=self.time_diffs_final)

                else:
                    if self.verbose:
                        self.log.info("All picks are within {:.1f} sigma...".format( \
                            self.reject_n_sigma_outliers))


            else:

                # In the second pass, return None
                return None

        ######################################################################################################

        # If the time fit failed, stop further computations
        if not self.timing_minimization_successful:
            return None

        return self._finishRun(_mc_run=_mc_run, mc_cancel_check=mc_cancel_check)





if __name__ == "__main__":

    ### TEST CASE ###
    ##########################################################################################################

    import time
    from wmpl.Utils.TrajConversions import equatorialCoordPrecession_vect, J2000_JD

    ## TEST EVENT
    ###############
    # Reference julian date
    jdt_ref = 2458601.365760937799

    # Inputs are RA/Dec
    meastype = 1

    # Measurements
    station_id1 = "RU0001"
    time1 = np.array([0.401190, 0.441190, 0.481190, 0.521190, 0.561190, 0.601190, 0.641190, 0.681190, 
                      0.721190, 0.761190, 0.801190, 0.841190, 0.881190, 0.921190, 0.961190, 1.001190, 
                      1.041190, 1.081190, 1.121190, 1.161190, 1.201190, 1.241190, 1.281190, 1.321190, 
                      1.361190, 1.401190, 1.441190, 1.561190, 1.601190, 1.641190, 1.721190, 1.761190, 
                      1.841190])
    ra1 = np.array([350.35970, 350.71676, 351.29184, 351.58998, 352.04673, 352.50644, 352.91289, 353.37336, 
                    353.80532, 354.23339, 354.69277, 355.07317, 355.49321, 355.93473, 356.32148, 356.74755, 
                    357.13866, 357.51363, 357.89944, 358.34052, 358.72626, 359.11597, 359.53391, 359.88343, 
                      0.35106,   0.71760,   1.05526,   2.17105,   2.58634,   2.86315,   3.58752,   3.90806, 
                      4.48084])
    dec1 = np.array([+74.03591, +73.94472, +73.80889, +73.73877, +73.59830, +73.46001, +73.35001, +73.22812, 
                     +73.10211, +72.98779, +72.84568, +72.72924, +72.59691, +72.46677, +72.33622, +72.18147, 
                     +72.04381, +71.91015, +71.77648, +71.63370, +71.47512, +71.32664, +71.16185, +71.03236, 
                     +70.84506, +70.67285, +70.54194, +70.01219, +69.80856, +69.69043, +69.38316, +69.23522, 
                     +68.93025])


    station_id2 = "RU0002"
    time2 = np.array([0.000000, 0.040000, 0.080000, 0.120000, 0.160000, 0.200000, 0.240000, 0.280000, 
                      0.320000, 0.360000, 0.400000, 0.440000, 0.480000, 0.520000, 0.560000, 0.600000, 
                      0.640000, 0.680000, 0.720000, 0.760000, 0.800000, 0.840000, 0.880000, 0.920000, 
                      0.960000, 1.000000, 1.040000, 1.080000, 1.120000, 1.160000, 1.200000, 1.240000, 
                      1.280000, 1.320000, 1.360000, 1.400000, 1.440000, 1.480000, 1.520000, 1.560000, 
                      1.600000, 1.640000, 1.680000, 1.720000, 1.760000, 1.800000, 1.840000, 1.880000, 
                      1.920000, 1.960000, 2.000000, 2.040000, 2.080000, 2.120000, 2.160000, 2.200000, 
                      2.240000, 2.280000, 2.320000, 2.360000, 2.400000, 2.440000, 2.480000, 2.520000,])
    ra2 = np.array([ 81.27325, 81.20801, 81.06648, 81.03509, 80.93281, 80.87338, 80.74776, 80.68456, 
                     80.60038, 80.52306, 80.45021, 80.35990, 80.32309, 80.21477, 80.14311, 80.06967, 
                     79.98169, 79.92234, 79.84210, 79.77507, 79.72752, 79.62422, 79.52738, 79.48236, 
                     79.39613, 79.30580, 79.23434, 79.20863, 79.12019, 79.03670, 78.94849, 78.89223, 
                     78.84252, 78.76605, 78.69339, 78.64799, 78.53858, 78.53906, 78.47469, 78.39496, 
                     78.33473, 78.25761, 78.23964, 78.17867, 78.16914, 78.07010, 78.04741, 77.95169, 
                     77.89130, 77.85995, 77.78812, 77.76807, 77.72458, 77.66024, 77.61543, 77.54208, 
                     77.50465, 77.45944, 77.43200, 77.38361, 77.36004, 77.28842, 77.27131, 77.23300])
    dec2 = np.array([+66.78618, +66.66040, +66.43476, +66.21971, +66.01550, +65.86401, +65.63294, +65.43265, 
                     +65.25161, +65.01655, +64.83118, +64.62955, +64.45051, +64.23361, +64.00504, +63.81778, 
                     +63.61334, +63.40714, +63.19009, +62.98101, +62.76420, +62.52019, +62.30266, +62.05585, 
                     +61.84240, +61.60207, +61.40390, +61.22904, +60.93950, +60.74076, +60.53772, +60.25602, 
                     +60.05801, +59.83635, +59.59978, +59.37846, +59.10216, +58.88266, +58.74728, +58.45432, 
                     +58.18503, +57.97737, +57.72030, +57.55891, +57.31933, +56.98481, +56.85845, +56.58652, 
                     +56.36153, +56.15409, +55.88252, +55.66986, +55.46593, +55.20145, +54.91643, +54.69826, 
                     +54.49443, +54.25651, +54.06386, +53.86395, +53.70069, +53.47312, +53.33715, +53.20272])

    # Convert measurement to radians
    ra1 = np.radians(ra1)
    dec1 = np.radians(dec1)

    ra2 = np.radians(ra2)
    dec2 = np.radians(dec2)

    ###

    ### SITES INFO

    lon1 = np.radians(37.315140)
    lat1 = np.radians(44.890740)
    ele1 = 26.00

    lon2 = np.radians(38.583580)
    lat2 = np.radians(44.791620)
    ele2 = 240.00

    ###

    console_handler = logging.StreamHandler(sys.stdout)
    log_formatter = logging.Formatter()
    console_handler.setFormatter(log_formatter)
    log.addHandler(console_handler)
    log.setLevel(logging.INFO)


    # Init new trajectory solving
    traj_solve = Trajectory(jdt_ref, meastype=meastype, save_results=False, monte_carlo=False, show_plots=False)

    # Set input points for the first site
    traj_solve.infillTrajectory(ra1, dec1, time1, lat1, lon1, ele1, station_id=station_id1)

    # Set input points for the second site
    traj_solve.infillTrajectory(ra2, dec2, time2, lat2, lon2, ele2, station_id=station_id2)

    traj_solve.run()

    ###############


    # TEST
    fig_pickle_dict = traj_solve.savePlots(None, None, show_plots=False, ret_figs=True)

    for key in fig_pickle_dict:
        log.info(str(key))
        fig = pickle.loads(fig_pickle_dict[key])
