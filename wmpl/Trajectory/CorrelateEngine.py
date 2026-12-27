""" Tools for automated trajectory pairing. """

from __future__ import print_function, division, absolute_import

import bisect
import copy
import datetime
import itertools
import json
import multiprocessing
import logging
import os
import signal
import time
import numpy as np

from wmpl.Trajectory.CorrelateDB import getTrajVersion
from wmpl.Trajectory.GeocentricCorrelate import LONG_PASS_MARGIN, LONG_PASS_MAX_GAP, boundToEarth, \
    isLongPass, loadTriedCandidates, observationSpan, queuedObjects, saveTriedCandidates, spansClose
from wmpl.Trajectory.Trajectory import ObservedPoints, PlaneIntersection, Trajectory, \
    calibrationErrorFromArcsec, moveStateVector
from wmpl.Utils.Earth import greatCircleDistance
from wmpl.Utils.Math import vectNorm, vectMag, angleBetweenVectors, vectorFromPointDirectionAndAngle, \
    findClosestPoints, generateDatetimeBins, meanAngle, angleBetweenSphericalCoords
from wmpl.Utils.PyDomainParallelizer import ComputationCancelled
from wmpl.Utils.ShowerAssociation import associateShowerTraj
from wmpl.Utils.TrajConversions import geo2Cartesian, cartesian2Geo, raDec2AltAz, altAz2RADec, \
    raDec2ECI, datetime2JD, jd2Date, equatorialCoordJ2000ToDate_vect

MCMODE_NONE = 0
MCMODE_PHASE1 = 1
MCMODE_PHASE2 = 2
MCMODE_CANDS = 4
MCMODE_SIMPLE = MCMODE_CANDS + MCMODE_PHASE1
MCMODE_BOTH = MCMODE_PHASE1 + MCMODE_PHASE2
MCMODE_ALL = MCMODE_CANDS + MCMODE_PHASE1 + MCMODE_PHASE2

# Margin in seconds beyond each time-bin edge loaded for pairing across bin boundaries
BIN_EDGE_MARGIN = 60.0


# Grab the logger from the main thread
log = logging.getLogger("wmpl_logger")



def normalizeObservationTimes(met_obs):
    """ Move the reference time of an observation to its first point, so the relative time of the first point
        is 0 s. Applying it again changes nothing.

    Arguments:
        met_obs: [MeteorObsRMS object] Observation, changed in place.
    """

    # Correct the reference time
    t_zero = met_obs.data[0].time_rel
    met_obs.reference_dt = met_obs.reference_dt + datetime.timedelta(seconds=t_zero)

    # Normalize all observation times so that the first time is t = 0 s
    for i in range(len(met_obs.data)):
        met_obs.data[i].time_rel -= t_zero



class ObservationTimeIndex(object):
    def __init__(self, observations):
        """ Index of observations by their mean time, to take those near a given time without going through
            all of them.

        Arguments:
            observations: [list] MeteorObsRMS objects, which are not added or removed while the index is used.
        """

        self.observations = observations

        # Sort the positions of the observations by their mean time
        times = [met_obs.mean_dt.timestamp() for met_obs in observations]
        self.order = sorted(range(len(observations)), key=lambda i: times[i])
        self.sorted_times = [times[i] for i in self.order]



    def near(self, center_dt, max_toffset):
        """ Take the observations whose mean time is within the given offset from a time, plus 1 s of margin,
            in the order of the indexed list.

        Arguments:
            center_dt: [datetime] Time around which the observations are taken.
            max_toffset: [float] Largest time offset (s).

        Return:
            [list] MeteorObsRMS objects near the time.
        """

        center_time = center_dt.timestamp()
        beg = bisect.bisect_left(self.sorted_times, center_time - max_toffset - 1.0)
        end = bisect.bisect_right(self.sorted_times, center_time + max_toffset + 1.0)

        return [self.observations[i] for i in sorted(self.order[beg:end])]



class LogRecordCollector(logging.Handler):
    def __init__(self):
        """ Logging handler which keeps the log records, so another process can write them. """

        logging.Handler.__init__(self)
        self.records = []



    def emit(self, record):
        """ Keep a log record as a dictionary which can be sent to another process.

        Arguments:
            record: [LogRecord] Log record.
        """

        record_dict = dict(record.__dict__)
        record_dict['msg'] = record.getMessage()
        record_dict['args'] = None

        # Keep the traceback as text, as it cannot be sent to another process
        if record.exc_info:
            record_dict['exc_text'] = logging.Formatter().formatException(record.exc_info)
        record_dict['exc_info'] = None

        self.records.append(record_dict)



def initFitWorker():
    """ Prepare a worker process of the parallel trajectory fits: the main process handles CTRL-C, and the log
        records are kept for the main process instead of being written here.
    """

    signal.signal(signal.SIGINT, signal.SIG_IGN)

    for handler in log.handlers[:]:
        log.removeHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False



def fitTrajectoryInWorker(fit_settings, traj, mc_runs):
    """ Fit the simple solution of a trajectory in a worker process.

    Arguments:
        fit_settings: [tuple] Trajectory constraints, part of the meteor used for the initial velocity, J2000
            input, OSM ground maps and R.A./Dec. per point of the correlator, see
            TrajectoryCorrelator.fitSettings().
        traj: [Trajectory object] Trajectory with the observations.
        mc_runs: [int] Number of Monte Carlo runs of the reinitialized trajectories.

    Return:
        (fit_result, log_records):
            - fit_result: [tuple] Result of TrajectoryCorrelator.fitTrajectory().
            - log_records: [list] Log records of the fit, written by the main process.
    """

    # Keep the log records of this fit
    collector = LogRecordCollector()
    log.addHandler(collector)

    try:
        traj_constraints, v_init_part, data_in_j2000, enableOSM, radec_per_point = fit_settings
        tc = TrajectoryCorrelator(None, traj_constraints, v_init_part, data_in_j2000=data_in_j2000, \
            enableOSM=enableOSM, radec_per_point=radec_per_point)
        fit_result = tc.fitTrajectory(traj, mc_runs)

    # Report any other error as a failed fit, so one trajectory does not stop the others
    except Exception:
        log.exception("Error during trajectory estimation!")
        fit_result = ('error', None)

    finally:
        log.removeHandler(collector)

    return fit_result, collector.records



def createFitPool(workers):
    """ Start the worker processes which fit trajectories in parallel, each with one thread for the numerical
        libraries.

    Arguments:
        workers: [int] Number of worker processes.

    Return:
        [Pool] Pool of worker processes.
    """

    # The workers take the number of threads from the environment when they start
    thread_vars = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']
    saved_vars = {var: os.environ.get(var) for var in thread_vars}
    for var in thread_vars:
        os.environ[var] = '1'

    try:
        pool = multiprocessing.get_context('spawn').Pool(workers, initializer=initFitWorker)

    finally:
        for var, value in saved_vars.items():
            if value is None:
                del os.environ[var]
            else:
                os.environ[var] = value

    return pool



def getMcModeStr(mcmode, strtype=0):
    """ Convert a correlator stage bitmask into a human-readable label or log-file suffix.

    Arguments:
        mcmode: [int] Correlator stage bitmask (0, 1, 2, 3, 4, 5, or 7).

    Keyword arguments:
        strtype: [int] Output format selector: 0 returns an uppercase stage label (or 'MIXED' for
            unrecognised bitmasks); any non-zero value returns the lowercase log-file suffix string
            (or False if unrecognised). 0 by default.

    Return:
        [str or bool] Stage label when strtype == 0, or log suffix / False when strtype != 0.
    """

    modestrs = {4: 'cands', 1: 'simple', 2: 'mcphase', 5: 'candsimple', 3: 'simplemc', 7: 'full', 0: 'full'}
    fullmodestrs = {4: 'CANDIDATE STAGE', 1: 'SIMPLE STAGE', 2: 'MONTE CARLO STAGE', 7: 'FULL', 0: 'FULL'}
    if strtype == 0:
        if mcmode in fullmodestrs.keys():
            return fullmodestrs[mcmode]
        else:
            return 'MIXED'
    else:
        if mcmode in modestrs.keys():
            return modestrs[mcmode]
        else:
            return False



def pickBestStations(obslist, max_stns):
    """
    Find the stations with the best statistics
    This is to reduce computation workload and failures in cases where
    many cameras detect the same event. 

    parameters 
    - obslist[]  - list of observations in a candidate
    - max_stns   - max number of stations to include in solution

    each observation in oblist is a tuple of 
        [ObservedPoints, MeteorObsRMS, PlaneIntersection]
    """
    # only filter if more than max_stns entries
    if len(obslist) <= max_stns:
        return obslist

    # mean error in the fit for each station - want the best fits
    # TODO actually not sure this is available here
    fit_errs=[1 for obs in obslist]

    # max magnitude seen by each station. Overbright events may be nearby but
    # may saturate the sensor so should be downweighted
    # TODO decide weighting to apply
    mags = [min(obs[0].magnitudes) for obs in obslist]
    mag_wgts = [1 for x in mags]

    # test if the meteor started and ended in the field of view
    # not sure this is needed
    # in_fovs = [obs[0].fov_beg & obs[0].fov_end for obs in obslist]

    # work out what fraction of the event each camera saw - more is better
    durations = [obs[0].JD_data[-1] - obs[0].JD_data[0] for obs in obslist]
    frac_missed = [1 - d/max(durations) for d in durations]

    # calculate the angle of incidence - nearer 90 degrees is better
    try:
        approx_state_vects = [moveStateVector(obs[2].cpa_eci, obs[2].radiant_eci, [obs[0]]) for obs in obslist]
        ws = [vectNorm(sv - obs[0].stat_eci) for sv, obs in zip(approx_state_vects, obslist)]
        cos_inc_angles = [abs(np.dot(obs[2].radiant_eci, w)) for w,obs in zip(ws, obslist)]
    except Exception:
        cos_inc_angles = [1 for obs in obslist]
        
    # distance from the station - prefer the nearest ones
    # dists = [np.linalg.norm(obs[0].stat_eci - sv)/1000 for sv, obs in zip(approx_state_vects, obslist)] 
    dists = [1 for obs in obslist]
    #
    # Cost function is the product of the values
    #  
    costs = [f*c*d*e*m for f,c,d,e,m in zip(frac_missed, cos_inc_angles, dists, fit_errs, mag_wgts)] 
    #
    #log.info(f'{dists}, {mag_wgts}, {cos_inc_angles}, {in_fovs}, {frac_missed}, {fit_errs}')
    #log.info(f'{costs}')

    # now select the best.
    # there's a tiny chance that two or more stations may have identical costs,
    # and we'll exclude them both but cost is a float so the chance is small
    threshold = sorted(costs)[max_stns]
    for i in range(len(obslist)):
        if costs[i] >= threshold:
            obslist[i][0].ignore_station = True
            # obslist[i][0].ignore_list = np.ones(len(obslist[i][0].time_data), dtype=np.uint8)
            # log.info(f'skipping {obslist[i][0].station_id}, cost {costs[i]:.3f}')
        #else:
        #    log.info(f'selecting {obslist[i][0].station_id}, cost {costs[i]:.3f}')
    return obslist



def finalHeightsError(traj, traj_constraints=None):
    """ Check that the begin and end heights of a final solution are in the allowed range.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Keyword arguments:
        traj_constraints: [TrajectoryConstraints object] Constraints with the allowed range. None by default,
            in which case the default constraints are used.

    Return:
        [str] Why the solution is rejected, or None if both heights are in range.
    """

    if traj_constraints is None:
        traj_constraints = TrajectoryConstraints()

    ht_beg = getattr(traj, 'rbeg_ele', None)
    ht_end = getattr(traj, 'rend_ele', None)
    if (ht_beg is None) or (ht_end is None):
        return "Missing begin or end height of the final solution"

    ht_beg /= 1000.0
    ht_end /= 1000.0

    if (traj_constraints.final_min_begin_ht <= ht_beg <= traj_constraints.final_max_begin_ht) \
        and (traj_constraints.final_min_end_ht <= ht_end <= traj_constraints.final_max_end_ht):

        return None

    return "Final solution heights outside the allowed range: begin {:.1f} km, end {:.1f} km".format(ht_beg, \
        ht_end)



def finalSpeedError(traj, traj_constraints=None):
    """ Check that the average speed of a final solution is in the allowed range.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Keyword arguments:
        traj_constraints: [TrajectoryConstraints object] Constraints with the allowed range. None by default,
            in which case the default constraints are used.

    Return:
        [str] Why the solution is rejected, or None if the speed is in range.
    """

    if traj_constraints is None:
        traj_constraints = TrajectoryConstraints()

    v_avg = getattr(traj.orbit, 'v_avg', None)
    if v_avg is None:
        return "Missing average speed of the final solution"

    if traj_constraints.v_avg_min <= v_avg/1000 <= traj_constraints.v_avg_max:
        return None

    return "Average velocity outside range: {:.1f} < {:.1f} < {:.1f} km/s, skipping...".format( \
        traj_constraints.v_avg_min, v_avg/1000, traj_constraints.v_avg_max)



def finalSolutionError(traj, traj_constraints=None):
    """ Check the heights, the average speed and the separation of the stations used in the final fit.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Keyword arguments:
        traj_constraints: [TrajectoryConstraints object] Limits, or None for the defaults.

    Return:
        [str] Reason for rejection, or None if the solution passes all checks.
    """

    if traj_constraints is None:
        traj_constraints = TrajectoryConstraints()

    error = finalHeightsError(traj, traj_constraints)
    if error is not None:
        return error

    error = finalSpeedError(traj, traj_constraints)
    if error is not None:
        return error

    # A distant station used in pairing may have been rejected during the fit
    used = [obs for obs in traj.observations if not obs.ignore_station \
        and not np.all(getattr(obs, 'ignore_list', False))]
    for first, second in itertools.combinations(used, 2):
        dist = greatCircleDistance(first.lat, first.lon, second.lat, second.lon)
        if dist >= traj_constraints.min_station_dist:
            return None

    return "No retained stations at least {:.1f} km apart".format(traj_constraints.min_station_dist)



class TrajectoryConstraints(object):
    def __init__(self):
        """ Container for trajectory constraints. """


        # Minimum number of measurement points per observation
        self.min_meas_pts = 4


        # Max time difference between meteor observations
        self.max_toffset = 10.0


        # Minimum distance between stations (km)
        self.min_station_dist = 5.0

        # Maximum distance between stations (km)
        self.max_station_dist = 600.0


        # Minimum convergence angle (deg)
        self.min_qc = 3.0


        # Maximum number of stations included in the trajectory solution (for speed)
        self.max_stations = 8


        ### Velocity filters ###

        # Max difference between velocities from difference stations (percent)
        self.max_vel_percent_diff = 25.0

        # Minimum and maximum average velocities (km/s)
        self.v_avg_min = 3.0
        self.v_avg_max = 75.0

        ### ###


        ### Height filters ###

        # Maximum begin height (km)
        self.max_begin_ht = 150

        # Minimum begin height (km)
        self.min_begin_ht = 50.0

        # Maximum end height (km)
        self.max_end_ht = 130.0

        # Minimum end height (km)
        self.min_end_ht = 20.0

        # Force begin height to the higher than the end height
        self.force_hb_gt_he = True

        # Minimum and maximum begin height of the final solution (km)
        self.final_min_begin_ht = 50.0
        self.final_max_begin_ht = 200.0

        # Minimum and maximum end height of the final solution (km)
        self.final_min_end_ht = 10.0
        self.final_max_end_ht = 200.0

        ### ###


        ### Magnitude filters ###

        # If the first and last 2 points are N magnitudes fainter than the median magnitude, ignore them
        self.mag_filter_endpoints = 3

        ### ###


        ### Trajectory candidate merging ###

        # Maximum angle between radiants of candidate trajectories estimated using intersecting planes method
        #   for them to be merged into one trajectory (deg)
        self.max_merge_radiant_angle = 15


        ### ###


        ### MC solver settings ###

        # Run Monte Carlo or not
        self.run_mc = True

        # Only compute geometric uncertainties. If False, the solver will cull all MC runs with time residuals
        #   worse than the initial LoS fit
        self.geometric_uncert = True

        # Number of CPU cores to use for parallel processing
        self.mc_cores = multiprocessing.cpu_count() - 2
        if self.mc_cores < 2:
            self.mc_cores = 2

        # MC runs to run for error estimation
        self.error_mc_runs = 10

        # Convergence angle below which more MC runs will be used (deg)
        self.low_qc_threshold = 15.0

        # Number of MC runs to run for low Qc trajectories
        self.low_qc_mc_runs = 20

        # Save plots to disk
        self.save_plots = False

        # Use the drag-coupled solver (True), the legacy solver (False), or the drag-coupled solver only for
        #   meteors with gaps, shallow entry angles, or long and deep meteors ('auto')
        self.drag_fit_timing = True

        # Early-track deceleration model for the drag-coupled solver on faint meteors (gated events with gaps,
        #   shallow entry angles <= 10 deg, or long deep tracks automatically use 'full_drag_fit')
        self.drag_initial_velocity_method = 'early_decel_from_late_drag'

        ### ###


        ### Trajectory filters ###
        ### These filter will be applied after the trajectory has been computed

        # It will remove all stations with residuals larger than this fixed amount in arc seconds
        self.max_arcsec_err = 180.0

        # It will keep all stations with residuals below this error, regardless of other filters
        self.min_arcsec_err = 30.0


        # Bad station filter. If there are 3 or more stations, it will remove those that have angular 
        #   residuals <bad_station_obs_ang_limit> times larger than the mean of all other stations
        self.bad_station_obs_ang_limit = 2.0


        ### ###



class TrajectoryCorrelator(object):
    def __init__(self, data_handle, traj_constraints, v_init_part, data_in_j2000=True, enableOSM=False, \
        radec_per_point=True):
        """ Correlates meteor trajectories using meteor data given to it through a data handle. A data handle
        is a class instance with a common interface between e.g. files on the disk in various formats or 
        meteors in a database.

        Keyword arguments:
            radec_per_point: [bool] Convert the R.A./Dec. of each point to azimuth/elevation at the time of
                that point, at which RMS computes them. True by default. False is incorrect and only for
                reproducing solutions from before this option existed: it converts them all at the reference
                time, which rotates each line of sight by the Earth's rotation since then.
        """

        self.dh = data_handle

        self.traj_constraints = traj_constraints

        # Smallest part of the meteor (fraction) used for automated velocity estimation using the sliding fit
        self.v_init_part = v_init_part


        # Indicate that the data is in J2000
        self.data_in_j2000 = data_in_j2000

        # enable OS style ground maps if true
        self.enableOSM = enableOSM

        # Indicate that the R.A./Dec. were computed at the time of each point
        self.radec_per_point = radec_per_point
        self.candidatemode = None

        # In-memory cache of observations that failed to extend an existing trajectory in step 1b
        self.rejected_rebuild_obs = {}

        # Pool of worker processes which fit the simple solutions of the candidates in parallel, if given
        self.fit_pool = None

        # Time of the last refresh of the remote heartbeat
        self.last_heartbeat = time.time()

        # Minimum seconds between SFTP cancellation checks during a remote Monte Carlo run
        self.mc_cancel_check_interval = 30.0
        self.last_solve_cancelled = False



    def _makeRemoteCancelCheck(self, datatype, file_name):
        """ Build a throttled callback that returns True once the parent removes file_name from inprogress/.

        Arguments:
            datatype: [str] Queue folder name ('candidates' or 'phase1').
            file_name: [str] Dispatched input file name in remote inprogress/.

        Return:
            [callable] Function _check(force=False) returning True if the assignment was cancelled.
        """

        state = {'last_check': time.time(), 'cancelled': False}

        def _check(force=False):
            if state['cancelled']:
                return True
            now = time.time()
            if (not force) and ((now - state['last_check']) < self.mc_cancel_check_interval):
                return False
            state['last_check'] = now
            if not self.dh.isRemoteInputActive(datatype, file_name):
                state['cancelled'] = True
                return True
            return False

        return _check



    def _getRejectedRebuildObs(self, traj_reduced):
        """ Return observations previously recorded as unable to extend the given trajectory.

        Arguments:
            traj_reduced: [TrajectoryReduced object] The trajectory.

        Return:
            [set] Rejected observation IDs.
        """

        traj_id, traj_version = getattr(traj_reduced, 'traj_id', None), getTrajVersion(traj_reduced)
        if traj_id is None:
            return set()

        rejected = set(self.rejected_rebuild_obs.get((traj_id, traj_version), set()))
        traj_db = getattr(self.dh, 'trajectory_db', None)
        if (traj_db is not None) and hasattr(traj_db, 'getRejectedObs'):
            rejected |= traj_db.getRejectedObs(traj_id, traj_version=traj_version)
        return rejected



    def _addRejectedRebuildObs(self, traj_reduced, obs_ids):
        """ Record observations that failed to extend a trajectory so step 1b skips them on future passes.

        Arguments:
            traj_reduced: [TrajectoryReduced object] The trajectory.
            obs_ids: [iterable] Observation IDs to record.
        """

        traj_id, traj_version = getattr(traj_reduced, 'traj_id', None), getTrajVersion(traj_reduced)
        if (traj_id is None) or (not obs_ids):
            return

        obs_set = set(obs_ids)
        self.rejected_rebuild_obs.setdefault((traj_id, traj_version), set()).update(obs_set)
        traj_db = getattr(self.dh, 'trajectory_db', None)
        if (traj_db is not None) and hasattr(traj_db, 'addRejectedObs'):
            traj_db.addRejectedObs(traj_id, obs_set, traj_version=traj_version)

    def trajectoryRangeCheck(self, traj_reduced, platepar):
        """ Check that the trajectory is within the range limits. 
        
        Arguments:
            traj_reduced: [TrajectoryReduced object]
            platepar: [Platepar object]

        Return:
            [bool] True if either the trajectory beg/end are within the distance limit, False otherwise.
        """

        # Compute distance between station and trajectory beginning
        beg_dist = greatCircleDistance(traj_reduced.rbeg_lat, traj_reduced.rbeg_lon, 
            np.radians(platepar.lat), np.radians(platepar.lon))


        # Compute distance between station and trajectory end
        end_dist = greatCircleDistance(traj_reduced.rend_lat, traj_reduced.rend_lon, 
            np.radians(platepar.lat), np.radians(platepar.lon))


        # Check that the trajectory beg or end is within the limits
        if (beg_dist <= self.traj_constraints.max_station_dist) \
                or (end_dist <= self.traj_constraints.max_station_dist):

            return True

        else:
            log.debug("Distance between station and trajectory too large!")
            return False



    def trajectoryInFOV(self, traj_reduced, platepar):
        """ Check that the trajectory is within the FOV of the camera. 
        
        Arguments:
            traj_reduced: [TrajectoryReduced object]
            platepar: [Platepar object]

        Return:
            [bool] True if the trajectory is within the FOV, False otherwise.
        """

        # Compute the FOV diagonal
        fov = np.radians(np.sqrt(platepar.fov_v**2 + platepar.fov_h**2))

        # Station coordinates in radians and meters
        lat, lon, elev = np.radians(platepar.lat), np.radians(platepar.lon), platepar.elev

        # Compute ECI coordinates of the station at the reference meteor time
        stat_eci = np.array(geo2Cartesian(lat, lon, elev, traj_reduced.jdt_ref))

        # Compute ECI vectors of the FOV centre
        azim, alt = raDec2AltAz(np.radians(platepar.RA_d), np.radians(platepar.dec_d), platepar.JD, lat, lon)
        ra, dec = altAz2RADec(azim, alt, traj_reduced.jdt_ref, lat, lon)
        fov_eci = vectNorm(np.array(raDec2ECI(ra, dec)))

        # Compute the closest point of approach between the middle of the FOV and the trajectory line
        obs_cpa, rad_cpa, d = findClosestPoints(stat_eci, fov_eci, np.array(traj_reduced.state_vect_mini), 
            np.array(traj_reduced.radiant_eci_mini))

        # Convert to unit vectors
        obs_cpa = vectNorm(obs_cpa)
        rad_cpa = vectNorm(rad_cpa)


        # Check that the angle between the closest points of approach is within the FOV
        if angleBetweenVectors(obs_cpa, rad_cpa) <= fov/2:
            return True

        else:
            log.debug("Trajectory not in station FOV!")
            return False

    

    def stationRangeCheck(self, rp, tp):
        """ Check if the two stations are within the set maximum distance. 

        Arguments:
            rp: [Platepar] Reference platepar.
            tp: [Platepar] Test platepar.
        """

        # Compute the distance between stations (km)
        dist = greatCircleDistance(np.radians(rp.lat), np.radians(rp.lon), np.radians(tp.lat), 
            np.radians(tp.lon))

        log.debug("Distance between {:s} and {:s} = {:.1f} km".format(rp.station_code, tp.station_code, dist))

        if (dist < self.traj_constraints.min_station_dist) \
                or (dist > self.traj_constraints.max_station_dist):

            log.debug("Rejecting station combination...")
            return False
        else:
            return True



    def checkFOVOverlap(self, rp, tp):
        """ Check if two stations have overlapping fields of view between heights of 50 to 115 km.
        
        Arguments:
            rp: [Platepar] Reference platepar.
            tp: [Platepar] Test platepar.

        Return:
            [bool] True if FOVs overlap, False otherwise.
        """

        # Compute the FOV diagonals of both stations
        reference_fov = np.radians(np.sqrt(rp.fov_v**2 + rp.fov_h**2))
        test_fov = np.radians(np.sqrt(tp.fov_v**2 + tp.fov_h**2))


        lat1, lon1, elev1 = np.radians(rp.lat), np.radians(rp.lon), rp.elev
        lat2, lon2, elev2 = np.radians(tp.lat), np.radians(tp.lon), tp.elev

        # Compute alt/az of the FOV centre
        azim1, alt1 = raDec2AltAz(np.radians(rp.RA_d), np.radians(rp.dec_d), rp.JD, lat1, lon1)
        azim2, alt2 = raDec2AltAz(np.radians(tp.RA_d), np.radians(tp.dec_d), tp.JD, lat2, lon2)


        # Use now as a reference time for FOV overlap check
        ref_jd = datetime2JD(datetime.datetime.now(datetime.timezone.utc))

        # Compute ECI coordinates of both stations
        reference_stat_eci = np.array(geo2Cartesian(lat1, lon1, elev1, ref_jd))
        test_stat_eci = np.array(geo2Cartesian(lat2, lon2, elev2, ref_jd))

        # Compute ECI vectors of the FOV centre
        ra1, dec1 = altAz2RADec(azim1, alt1, ref_jd, lat1, lon1)
        reference_fov_eci = vectNorm(np.array(raDec2ECI(ra1, dec1)))
        ra2, dec2 = altAz2RADec(azim2, alt2, ref_jd, lat2, lon2)
        test_fov_eci = vectNorm(np.array(raDec2ECI(ra2, dec2)))

        # Compute ECI coordinates at different heights along the FOV line and check for FOV overlap
        # The checked heights are 50, 70, 95, and 115 km (ordered by overlap probability for faster 
        # execution)
        for height_above_ground in [95000, 70000, 115000, 50000]:

            # Compute points in the middle of FOVs of both stations at given heights
            reference_fov_point = reference_stat_eci + reference_fov_eci*(height_above_ground 
                - elev1)/np.sin(alt1)
            test_fov_point = test_stat_eci + test_fov_eci*(height_above_ground - elev2)/np.sin(alt2)

            # Check if the middles of the FOV are in the other camera's FOV
            if (angleBetweenVectors(reference_fov_eci, test_fov_point - reference_stat_eci) <= reference_fov/2) \
                    or (angleBetweenVectors(test_fov_eci, reference_fov_point - test_stat_eci) <= test_fov/2):

                return True

            # Compute vectors pointing from one station's point on the FOV line to the other
            reference_to_test = vectNorm(test_fov_point - reference_fov_point)
            test_to_reference = -reference_to_test

            # Compute vectors from the ground to those points
            reference_fov_gnd = reference_fov_point - reference_stat_eci
            test_fov_gnd = test_fov_point - test_stat_eci

            # Compute vectors moved towards the other station by half the FOV diameter
            reference_moved = reference_stat_eci + vectorFromPointDirectionAndAngle(reference_fov_gnd, 
                reference_to_test, reference_fov/2)
            test_moved = test_stat_eci + vectorFromPointDirectionAndAngle(test_fov_gnd, test_to_reference, 
                test_fov/2)

            # Compute the vector pointing from one station to the moved point of the other station
            reference_to_test_moved = vectNorm(test_moved - reference_stat_eci)
            test_to_reference_moved = vectNorm(reference_moved - test_stat_eci)


            # Check if the FOVs overlap
            if (angleBetweenVectors(reference_fov_eci, reference_to_test_moved) <= reference_fov/2) \
                    or (angleBetweenVectors(test_fov_eci, test_to_reference_moved) <= test_fov/2):

                return True


        return False


    def initObservationsObject(self, met, pp, ref_dt=None):
        """ Init the observations object which will be fed into the trajectory solver. """

        # If the reference datetime is given, apply a time offset
        if ref_dt is not None:
            # Compute the time offset that will have to be added to the relative time
            time_offset = (met.reference_dt - ref_dt).total_seconds()
        else:
            ref_dt = met.reference_dt
            time_offset = 0

        ra_data = np.array([np.radians(entry.ra) for entry in met.data])
        dec_data = np.array([np.radians(entry.dec) for entry in met.data])
        time_data = np.array([entry.time_rel + time_offset for entry in met.data])
        mag_data = np.array([entry.mag for entry in met.data])

        # If the data is in J2000, precess and nutate it to the epoch of date
        if self.data_in_j2000:
            jdt_ref_vect = np.zeros_like(ra_data) + datetime2JD(ref_dt)
            ra_data, dec_data = equatorialCoordJ2000ToDate_vect(jdt_ref_vect, ra_data, dec_data)


        # If the two begin and end points are fainter by N magnitudes from the median, ignore them
        ignore_list = np.zeros_like(mag_data)
        if len(mag_data) > 5:

            median_mag = np.median(mag_data)
            indices = [0, 1, -1, -2]

            for ind in indices:
                if mag_data[ind] > (median_mag + self.traj_constraints.mag_filter_endpoints):
                    ignore_list[ind] = 1


        # Set the FF file name as the comment
        comment_dict = {}
        if met.ff_name is not None:
            comment_dict['ff_name'] = met.ff_name


        # Convert the comment dictionary to a JSON string
        comment = json.dumps(comment_dict, sort_keys=True).replace('\n', '').replace('\r', '')


        # Take the time at which each R.A./Dec. was computed
        radec_jd = None
        if self.radec_per_point:
            radec_jd = datetime2JD(ref_dt) + time_data/86400.0


        # Init the observation object
        obs = ObservedPoints(datetime2JD(ref_dt), ra_data, dec_data, time_data, np.radians(pp.lat), \
            np.radians(pp.lon), pp.elev, meastype=1, station_id=pp.station_code, magnitudes=mag_data, \
            ignore_list=ignore_list, fov_beg=met.fov_beg, fov_end=met.fov_end, comment=comment, \
            radec_jd=radec_jd)

        # Take the error of the astrometric calibration at the meteor from the recalibrated platepar, if it is
        #   given
        obs.calib_error = calibrationErrorFromArcsec(getattr(pp, 'calib_error_offset_arcsec', None), \
            getattr(pp, 'calib_error_tilt_arcsec', None))

        # We seem to have two variables for observation id - need to tidy up this!
        obs.id = met.id if hasattr(met, 'id') else None
        obs.obs_id = obs.id

        return obs



    def projectPointToTrajectory(self, indx, obs, plane_intersection):
        """ Compute lat, lon and height of given point on the meteor trajectory. """

        meas_vector = obs.meas_eci[indx]
        jd = obs.JD_data[indx]

        # Calculate closest points of approach (observed line of sight to radiant line)
        _, rad_cpa, _ = findClosestPoints(obs.stat_eci, meas_vector, plane_intersection.cpa_eci, 
            plane_intersection.radiant_eci)

        lat, lon, elev = cartesian2Geo(jd, *rad_cpa)

        # Compute lat, lon, elev
        return rad_cpa, lat, lon, elev



    def quickTrajectorySolution(self, obs1, obs2, long_pass=False):
        """ Perform an intersecting planes solution and check if it satisfies specified sanity checks.

        Keyword arguments:
            long_pass: [bool] The observations are of a long shallow pass, on which the straight line of the
                plane intersection rises above the curved path at its ends, so the heights along it are not
                required to decrease. False by default.
        """

        # Do the plane intersection solution
        plane_intersection = PlaneIntersection(obs1, obs2)

        ra_cand, dec_cand = plane_intersection.radiant_eq
        log.debug("Candidate radiant: RA = {:.3f}, Dec = {:+.3f}".format(np.degrees(ra_cand), \
            np.degrees(dec_cand)))
        

        ### Compute meteor begin and end points
        eci1_beg, lat1_beg, lon1_beg, ht1_beg = self.projectPointToTrajectory(0, obs1, plane_intersection)
        eci1_end, lat1_end, lon1_end, ht1_end = self.projectPointToTrajectory(-1, obs1, plane_intersection)
        eci2_beg, lat2_beg, lon2_beg, ht2_beg = self.projectPointToTrajectory(0, obs2, plane_intersection)
        eci2_end, lat2_end, lon2_end, ht2_end = self.projectPointToTrajectory(-1, obs2, plane_intersection)

        # Convert heights to kilometers
        ht1_beg /= 1000
        ht1_end /= 1000
        ht2_beg /= 1000
        ht2_end /= 1000

        ### ###


        ### Check if the meteor begin and end points are within the specified range ###

        # Check the end height is lower than begin height
        if (not long_pass) and ((ht1_end > ht1_beg) or (ht2_end > ht2_beg)):
            log.debug("Begin height lower than the end height!")
            return None

        # Check if begin height are within the specified range
        if (ht1_beg > self.traj_constraints.max_begin_ht) \
                or (ht1_beg < self.traj_constraints.min_begin_ht) \
                or (ht2_beg > self.traj_constraints.max_begin_ht) \
                or (ht2_beg < self.traj_constraints.min_begin_ht) \
                or (ht1_end > self.traj_constraints.max_end_ht) \
                or (ht1_end < self.traj_constraints.min_end_ht) \
                or (ht2_end > self.traj_constraints.max_end_ht) \
                or (ht2_end < self.traj_constraints.min_end_ht):

            log.debug("Meteor heights outside allowed range!")
            log.debug("   H1_beg: {:.2f}, H1_end: {:.2f}".format(ht1_beg, ht1_end))
            log.debug("   H2_beg: {:.2f}, H2_end: {:.2f}".format(ht2_beg, ht2_end))

            return None

        ### ###
        

        ### Check if the velocity is consistent ###

        # Compute the average velocity from both stations (km/s)
        vel1 = vectMag(eci1_end - eci1_beg)/(obs1.time_data[-1] - obs1.time_data[0])/1000
        vel2 = vectMag(eci2_end - eci2_beg)/(obs2.time_data[-1] - obs2.time_data[0])/1000

        # Check if they are within a certain percentage difference
        percent_diff = 100*abs(vel1 - vel2)/max(vel1, vel2)

        if percent_diff > self.traj_constraints.max_vel_percent_diff:

            log.info("Velocity difference too high: {:.2f} vs {:.2f} km/s".format(vel1/1000, vel2/1000))
            return None


        # Check the velocity range
        v_avg = (vel1 + vel2)/2
        if (v_avg < self.traj_constraints.v_avg_min) or (v_avg > self.traj_constraints.v_avg_max):
            
            log.info("Average veocity outside velocity bounds: {:.1f} < {:.1f} < {:.1f}".format(self.traj_constraints.v_avg_min, 
                v_avg, self.traj_constraints.v_avg_max))
            return None



        ### ###

        return plane_intersection



    def initTrajectory(self, jdt_ref, mc_runs, verbose=False):
        """ Initialize the Trajectory solver.
       
        Limits the number of maximum MC runs to 2*mc_runs.

        Arguments:
            jdt_ref: [datetime] Reference Julian date.
            mc_runs: [int] Number of Monte Carlo runs.

        Keyword Arguments:
            verbose: [bool] Enable or disable verbose logging

        Return:
            traj: [Trajectory]
        """

        traj = Trajectory(jdt_ref, \
            max_toffset=self.traj_constraints.max_toffset, meastype=1, \
            v_init_part=self.v_init_part, monte_carlo=self.traj_constraints.run_mc, \
            mc_runs=mc_runs, mc_runs_max=2*mc_runs,
            show_plots=False, verbose=verbose, save_results=False, 
            reject_n_sigma_outliers=2, mc_cores=self.traj_constraints.mc_cores, 
            geometric_uncert=self.traj_constraints.geometric_uncert, enable_OSM_plot=self.enableOSM, \
            l_bfgs_b_cutoff=7, parentlogger=log, drag_fit_timing=self.traj_constraints.drag_fit_timing, \
            drag_initial_velocity_method=self.traj_constraints.drag_initial_velocity_method)

        return traj



    def candidateTrajectory(self, matched_observations, mc_runs, verbose=False):
        """ Make the trajectory object of a candidate, with the earliest observation as the reference, and
            the times of all observations relative to its first point.

        Arguments:
            matched_observations: [list] Candidate entries [obs, met_obs, plane_intersection].
            mc_runs: [int] Number of Monte Carlo runs.

        Keyword arguments:
            verbose: [bool] Verbose solver. False by default.

        Return:
            traj: [Trajectory] The trajectory object with the observations, not solved.
        """

        # Init the solver (use the earliest date as the reference)
        jdt_ref = min([obs_temp.jdt_ref for obs_temp, _, _ in matched_observations])

        traj = self.initTrajectory(jdt_ref, mc_runs, verbose=verbose)


        # Feed the observations into the trajectory solver
        for obs_temp, met_obs, _ in matched_observations:

            # Normalize the observations to the reference Julian date
            jdt_ref_curr = obs_temp.jdt_ref
            obs_temp.time_data += (jdt_ref_curr - jdt_ref)*86400

            # Reset jdt_ref for each observation after normalizing times
            obs_temp.jdt_ref = jdt_ref
            obs_temp.obs_id = obs_temp.id
            traj.infillWithObs(obs_temp)

        traj.obs_ids = [obs.obs_id for obs, _, \
            _ in matched_observations if obs.ignore_station is False]
        traj.ign_obs_ids = [obs.obs_id for obs, _, _ in matched_observations if obs.ignore_station is True]

        ### Recompute the reference JD and all times so that the first time starts at 0 ###

        # Determine the first relative time from reference JD
        t0 = min([obs.time_data[0] for obs in traj.observations if (not obs.ignore_station)
            or (not np.all(obs.ignore_list))])

        # If the first time is not 0, normalize times so that the earliest time is 0
        if t0 != 0.0:
            # Offset all times by t0
            for i in range(len(traj.observations)):
                traj.observations[i].time_data -= t0

            # Recompute the reference JD to corresponds with t0
            traj.jdt_ref = traj.jdt_ref + t0/86400.0

        return traj



    def publishCandidate(self, cand_job, mcmode, fit_result=None, fit_log=None, verbose=False):
        """ Solve a prepared candidate, or publish its solution fitted elsewhere, and record what happened to
            the candidate and to the trajectory it rebuilds.

        Arguments:
            cand_job: [dict] Prepared candidate: traj, mc_runs, matched_observations, orig_traj,
                matched_rebuild, cand_id and cand_pickle_name.
            mcmode: [int] Correlator stages which run.

        Keyword arguments:
            fit_result: [tuple] Result of fitTrajectory() computed elsewhere, or None to fit it here. None by
                default.
            fit_log: [list] Log records of the fit computed elsewhere. None by default.
            verbose: [bool] Log more details. False by default.

        Return:
            [int] 1 if the trajectory was solved, 0 otherwise.
        """

        matched_rebuild = cand_job['matched_rebuild']
        orig_traj = cand_job['orig_traj']
        cand_id = cand_job['cand_id']
        cand_pickle_name = cand_job['cand_pickle_name']

        # Drop a candidate fitted in a worker process if the parent took it back while it was queued
        if (fit_result is not None) and getattr(self.dh, 'isRemoteChild', lambda: False)() \
            and cand_pickle_name and hasattr(self.dh, 'isRemoteInputActive') \
            and (not self.dh.isRemoteInputActive('candidates', cand_pickle_name)):
            log.info("candidate {} was taken back by the parent, dropping".format(cand_pickle_name))
            if hasattr(self.dh, 'discardCancelledInput'):
                self.dh.discardCancelledInput('candidates', cand_pickle_name, cand_id=cand_id)
            return 0

        # Pass the fit only if it was computed elsewhere
        fit_kwargs = {}
        if fit_result is not None:
            fit_kwargs = {'fit_result': fit_result, 'fit_log': fit_log}

        self.last_solve_deferred = False
        result = self.solveTrajectory(cand_job['traj'], cand_job['mc_runs'], mcmode=mcmode, \
            matched_obs=cand_job['matched_observations'], orig_traj=orig_traj, verbose=verbose, **fit_kwargs)
        if result and (matched_rebuild is not None):
            matched_rebuild['replaced'] = True
            if (orig_traj is not None) and (orig_traj.cand_id is not None) and (orig_traj.cand_id != cand_id):
                self.dh.removeCandidate(orig_traj)
        if (not result) and getattr(self, 'last_solve_deferred', False):
            if matched_rebuild is not None:
                matched_rebuild['deferred'] = True
            cand_db = getattr(self.dh, 'candidate_db', None)
            if (cand_db is not None) and (cand_id is not None):
                cand_db.unmarkBeingProcessed(cand_id)
        else:
            if cand_pickle_name is not None:
                self.dh.markCandAsProcessed(cand_id, pickle_name=cand_pickle_name)
            else:
                self.dh.markCandAsProcessed(cand_id)

        # Periodically refresh the remote heartbeat during long mode-1 child batches
        if getattr(self.dh, 'isRemoteChild', lambda: False)() \
            and ((time.time() - self.last_heartbeat) >= 300):
            if hasattr(self.dh, 'touchRemoteHeartbeat'):
                self.dh.touchRemoteHeartbeat()
            self.last_heartbeat = time.time()

        return int(result)



    def fitSettings(self):
        """ Return the settings of the correlator which a worker process needs to fit a trajectory, see
            fitTrajectoryInWorker().
        """

        return self.traj_constraints, self.v_init_part, self.data_in_j2000, self.enableOSM, \
            self.radec_per_point



    def fitTrajectory(self, traj, mc_runs, verbose=False):
        """ Fit the simple solution of a trajectory and reject bad observations until a stable set is found.
            It only computes, so it can run in a worker process.

        Arguments:
            traj: [Trajectory object] Trajectory with the observations.
            mc_runs: [int] Number of Monte Carlo runs of the reinitialized trajectories.

        Keyword arguments:
            verbose: [bool] Log more details. False by default.

        Return:
            (status, traj):
                - status: [str] 'ok' if the fit succeeded, 'failed' if it failed and should be recorded as a
                    failed trajectory, 'error' if the solver raised an error.
                - traj: [Trajectory object] The fitted trajectory, the one to record as failed, or None.
        """

        # Make a note of how many observations are already marked ignored
        initial_ignore_count = len([obs for obs in traj.observations if obs.ignore_station])

        # Disable Monte Carlo runs until an initial stable set of observations is found
        traj.monte_carlo = False

        # Run the solver
        try:
            traj_status = traj.run()
        # If solving has failed, stop solving the trajectory
        except ValueError as e:
            log.info("Error during trajectory estimation!")
            print(e)

            return 'error', None

        # Reject bad observations one station at a time until a stable set is found (when > 2 stations)
        skip_trajectory = False
        traj_best = None
        ignored_station_dict = {}
        for _ in range(len(traj.observations)):
        
            # If the trajectory estimation failed, skip this trajectory
            if traj_status is None:
                log.info("Trajectory estimation failed!")
                skip_trajectory = True
                break

            # Store the "best" trajectory if it is good
            else:

                # If there's no best trajectory, store the current one as best
                if traj_best is None:
                    traj_best = copy.deepcopy(traj_status)

                # Check if the current trajectory has smaller median residuals than the best
                #    trajectory and store it as the best trajectory
                elif np.median([obstmp.ang_res_std for obstmp in traj_status.observations \
                    if not obstmp.ignore_station]) < np.median([obstmp.ang_res_std for obstmp \
                        in traj_best.observations if not obstmp.ignore_station]):

                    traj_best = copy.deepcopy(traj_status)


            # Skip this part if there are less than 3 stations
            active_obs = [obstmp for obstmp in traj.observations if not obstmp.ignore_station]
            if len(active_obs) < 3:
                break


            # If there are less than 2 stations that are not ignored, skip this solution
            if len([obstmp for obstmp in traj_status.observations if not obstmp.ignore_station]) < 2:
                log.info("Skipping trajectory solution, not enough good observations...")
                skip_trajectory = True
                break

            log.info("")


            ### Check for bad observations and rerun the solution if necessary ###

            
            any_ignored_toggle = False
            ignore_candidates = {}

            # a) Reject all observations which have angular residuals <bad_station_obs_ang_limit>
            #   times larger than the median of all other observations
            # b) Reject all observations with higher residuals than the fixed limit
            #   c) Keep all observations with error inside the minimum error limit, even though they
            #   might have been rejected in a previous iteration
            # d) Only reject a maximum of 50% of non-ignored stations
            
            max_rejections_possible = int(np.ceil(0.5*len(traj_status.observations))) + initial_ignore_count
            log.info('max stations allowed to be rejected is {}'.format(max_rejections_possible))
            for i, obs in enumerate(traj_status.observations):
                if obs.ignore_station:
                    continue
                # Compute the median angular uncertainty of all other non-ignored stations
                ang_res_list = [obstmp.ang_res_std for j, obstmp in 
                    enumerate(traj_status.observations) if (i != j) and not obstmp.ignore_station]

                # If all other stations are ignored, skip this procedure
                if len(ang_res_list) == 0:
                    break

                ang_res_median = np.median(ang_res_list)

                # Check if the current observations is larger than the minimum limit, and
                # outside the median limit or larger than the maximum limit
                if (obs.ang_res_std > np.radians(self.traj_constraints.min_arcsec_err/3600)) \
                        and ((obs.ang_res_std > ang_res_median*self.traj_constraints.bad_station_obs_ang_limit) 
                        or (obs.ang_res_std > np.radians(self.traj_constraints.max_arcsec_err/3600))):

                    # Add an ignore candidate and store its angular error
                    if obs.obs_id not in ignored_station_dict:
                        ignore_candidates[i] = [obs.ang_res_std, ang_res_median]
                        any_ignored_toggle = True

                # If the station is inside the limit
                else:

                    # If the station was ignored, and now it is inside the limit, re-enable it
                    if obs.obs_id in ignored_station_dict:

                        log.info("Re-enabling the station: {:s}".format(obs.station_id))

                        # Re-enable station and restore the original ignore list
                        traj_status.observations[i].ignore_station = False
                        traj_status.observations[i].ignore_list \
                            = np.array(ignored_station_dict[obs.obs_id])

                        any_ignored_toggle = True

                        # Remove the station from the ignored dictionary
                        del ignored_station_dict[obs.obs_id]



            # If there are any ignored stations, rerun the solution
            if any_ignored_toggle:

                # Stop if too many observations were rejected
                remaining_stations = len(traj_status.observations) - len(ignore_candidates)
                if len(ignore_candidates) > max_rejections_possible or remaining_stations < 2:
                    log.info("Too many observations ejected! Only {} left".format(remaining_stations))
                    skip_trajectory = True
                    break


                # If there any candidate observations to ignore
                if len(ignore_candidates):

                    # Choose the observation with the largest error
                    obs_ignore_indx = max(ignore_candidates, 
                        key=lambda x: ignore_candidates.get(x)[0])
                    obs = traj_status.observations[obs_ignore_indx]

                    ### Ignore the observation with the largest error ###

                    # Add the observation to the ignored dictionary and store the ignore list
                    ignored_station_dict[obs.obs_id] = np.array(obs.ignore_list)

                    # Ignore the observation
                    traj_status.observations[obs_ignore_indx].ignore_station = True
                    traj_status.observations[obs_ignore_indx].ignore_list \
                        = np.ones(len(obs.time_data), dtype=np.uint8)

                    ###

                    ang_res_median = ignore_candidates[obs_ignore_indx][1]
                    log.info("Ignoring station {:s}".format(obs.station_id))
                    log.info("   obs std: {:.2f} arcsec".format(3600*np.degrees(obs.ang_res_std)))
                    log.info("   bad lim: {:.2f} arcsec".format(3600*np.degrees(ang_res_median 
                        *self.traj_constraints.bad_station_obs_ang_limit)))
                    log.info("   max err: {:.2f} arcsec".format(self.traj_constraints.max_arcsec_err))




                # Init a new trajectory object (make sure to use the new reference Julian date)
                traj = self.initTrajectory(traj_status.jdt_ref, mc_runs, verbose=verbose)

                # Disable Monte Carlo runs until an initial stable set of observations is found
                traj.monte_carlo = False

                # Reinitialize all observations (including ignored ones) while logging only active station IDs
                for obs in traj_status.observations:
                    traj.infillWithObs(obs)
                    if not obs.ignore_station:
                        log.info('Adding {}'.format(obs.obs_id))

                log.info("")
                active_stns = len([obs for obs in traj.observations if not obs.ignore_station])
                if active_stns < 2:
                    log.info("Only {} stations left - trajectory estimation failed!".format(active_stns))
                    skip_trajectory = True
                    break

                log.info('Rerunning the trajectory solution with {} stations...'.format(active_stns))
                # Re-run the trajectory solution
                try:
                    traj_status = traj.run()

                # If solving has failed, stop solving the trajectory
                except ValueError as e:
                    log.info("Error during trajectory estimation!")
                    print(e)
                    skip_trajectory = True
                    break


                # If the trajectory estimation failed, skip this trajectory
                if traj_status is None:
                    log.info("Trajectory estimation failed!")
                    skip_trajectory = True
                    break


            # If there are no ignored observations, stop trying to improve the trajectory
            else:
                break

            ### ###


        # Skip the trajectory if no good solution was found
        if skip_trajectory:
            # Add the trajectory to the list of failed trajectories
            ref_dt = jd2Date(min([met_obs.jdt_ref for met_obs in traj.observations]), dt_obj=True)
            log.info("Trajectory at {} skipped and added to fails!".format(ref_dt.isoformat()))
            traj.obs_ids = [obs.obs_id for obs in traj.observations if obs.ignore_station is False]
            traj.ign_obs_ids = [obs.obs_id for obs in traj.observations if obs.ignore_station is True]
            return 'failed', traj

        # Restore the obs ids
        traj_status.obs_ids = [obs.obs_id for obs in traj_status.observations \
            if obs.ignore_station is False]
        traj_status.ign_obs_ids = [obs.obs_id for obs in traj_status.observations \
            if obs.ignore_station is True]

        # If there are only two active stations, make sure to reject solutions which have stations with
        #   residuals higher than the maximum limit (the ignored observations are kept for bookkeeping)
        active_observations = [obstmp for obstmp in traj_status.observations if not obstmp.ignore_station]
        if len(active_observations) == 2:
            if np.any([(obstmp.ang_res_std > np.radians(self.traj_constraints.max_arcsec_err/3600)) \
                    for obstmp in active_observations]):

                ref_dt = jd2Date(min([met_obs.jdt_ref for met_obs in traj.observations]), dt_obj=True)
                traj_status.obs_ids = [obs.obs_id for obs in traj_status.observations \
                    if obs.ignore_station is False]
                traj_status.ign_obs_ids = [obs.obs_id for obs in traj_status.observations \
                    if obs.ignore_station is True]
                log.info("2 station only solution, one station has an error above the maximum limit, " \
                    "skipping!")

                log.info("Trajectory at {} skipped and added to fails!".format(ref_dt.isoformat()))
                return 'failed', traj_status


        # Use the best trajectory solution
        return 'ok', traj_status



    def routesGeocentric(self, traj):
        """ Check whether a solution goes to the geocentric pipeline instead of the trajectories: an object
            bound to the Earth (see boundToEarth()) whose average speed is in the accepted range, when the
            routing is on. A child node does not route, it uploads the simple solution as before and the
            Monte Carlo stage of the parent routes it.

        Arguments:
            traj: [Trajectory object] Solved trajectory.

        Return:
            [bool] True if the solution goes to the geocentric pipeline.
        """

        if getattr(self.dh, 'geocentric_dir', None) is None:
            return False

        if getattr(self.dh, 'isRemoteChild', lambda: False)():
            return False

        if not boundToEarth(traj):
            return False

        # The same range of the average speed as in the Monte Carlo stage
        v_avg = traj.orbit.v_avg/1000
        if (v_avg < self.traj_constraints.v_avg_min) or (v_avg > self.traj_constraints.v_avg_max):
            return False

        log.info("Bound to the Earth (v_inf = {:.2f} km/s), solved by the geocentric pipeline".format( \
            traj.orbit.v_inf/1000))

        return True



    def longPassesOn(self, mcmode):
        """ Check whether the pairing of long passes runs: with the routing to the geocentric pipeline, in a
            process which finds and solves the candidates, and not on a child node.

        Arguments:
            mcmode: [int] Correlator stages which run.

        Return:
            [bool] True if it runs.
        """

        if getattr(self.dh, 'geocentric_dir', None) is None:
            return False

        if getattr(self.dh, 'isRemoteChild', lambda: False)():
            return False

        return bool((mcmode & MCMODE_CANDS) and (mcmode & MCMODE_PHASE1))



    def longPassObservation(self, met_obs, obs_ref=None):
        """ Make the observation object of an RMS observation for the pairing of long passes.

        Arguments:
            met_obs: [MeteorObsRMS] The observation.

        Keyword arguments:
            obs_ref: [MeteorObsRMS] Observation to whose reference time the times are relative. None by
                default, in which case they are relative to the observation's own.

        Return:
            [ObservedPoints] The observation object.
        """

        ref_dt = obs_ref.reference_dt if obs_ref is not None else None
        obs = self.initObservationsObject(met_obs, self.dh.getPlatepar(met_obs), ref_dt=ref_dt)
        obs.station_code = met_obs.station_code

        return obs



    def extendQueuedObject(self, queued_traj, new_obs, tried, verbose=False):
        """ Add new observations to an object in the geocentric pipeline, the counterpart of step 1b: the
            observations whose quick solution with one of the object's stations passes the checks are added,
            and the object is solved again and queued under its own ID if it is still bound.

        Arguments:
            queued_traj: [Trajectory] The queued trajectory.
            new_obs: [list] Unpaired observations (MeteorObsRMS) close to it in time, from other stations.
            tried: [dict] Candidates tried before, by their key, updated here.

        Keyword arguments:
            verbose: [bool] Verbose logging. False by default.

        Return:
            [bool] True if the object was extended and queued again.
        """

        ref_dt = jd2Date(queued_traj.jdt_ref, dt_obj=True, tzinfo=datetime.timezone.utc)

        candidate_observations = []
        for met_obs in new_obs:

            platepar = self.dh.getPlatepar(met_obs)
            obs_new = self.initObservationsObject(met_obs, platepar, ref_dt=ref_dt)
            obs_new.station_code = met_obs.station_code

            # The station of the object with the largest convergence angle to the new observation
            obs_best = max(queued_traj.observations, \
                key=lambda obs: PlaneIntersection(obs_new, obs).conv_angle)
            if self.quickTrajectorySolution(obs_best, obs_new, long_pass=True) is not None:
                candidate_observations.append([obs_new, met_obs])

        if not candidate_observations:
            return False

        # The observations are tried again with the next solution of the object
        queued_name = str(queued_traj.traj_id)
        if getTrajVersion(queued_traj) > 1:
            queued_name += "v{:d}".format(getTrajVersion(queued_traj))

        key = "{:s}+{:s}".format(queued_name, ",".join(sorted([met_obs.id \
            for _, met_obs in candidate_observations])))
        if key in tried:
            return False

        log.info("Adding to the queued geocentric object {:s}:".format(str(queued_traj.traj_id)))
        for obs_new, _ in candidate_observations:
            log.info("  {:s}".format(str(obs_new.obs_id)))
            queued_traj.infillWithObs(obs_new)

        # The object is kept only if its solution uses the new observations
        routed = self.solveTrajectory(queued_traj, self.traj_constraints.error_mc_runs, \
            mcmode=MCMODE_PHASE1, matched_obs=candidate_observations, verbose=verbose, geocentric_only=True, \
            queue_id=queued_traj.traj_id, \
            required_obs_ids=[met_obs.id for _, met_obs in candidate_observations])

        # Only a rejection is noted, not a failure to queue or to pair, which is tried again
        if (not routed) and (not self.last_solve_deferred):
            tried[key] = time.time()

        return routed



    def pairLongPasses(self, unpaired_observations, own_beg, own_end, verbose=False):
        """ The pairing of long passes, for objects bound to the Earth, run after the normal pairing and
            solving of a bin on the observations which are still unpaired. Only long or slow observations
            take part (isLongPass()), and those close in time to an object in the geocentric pipeline, which
            are first added to it. Two observations are paired if their time spans are at most
            LONG_PASS_MAX_GAP apart, instead of their mean times within max_toffset, and their fields of view
            need not overlap, as stations see different parts of a long pass; the other checks of the quick
            solution stay. A candidate is kept only if its solution is bound to the Earth and goes to the
            geocentric pipeline; otherwise nothing is saved and its observations stay unpaired, so the normal
            pipeline is not changed.

        Arguments:
            unpaired_observations: [list] Unpaired observations (MeteorObsRMS) of the bin, with its margins.
            own_beg: [datetime] Beginning of the part of the bin whose candidates this run keeps.
            own_end: [datetime] End of that part.

        Keyword arguments:
            verbose: [bool] Verbose logging. False by default.

        Return:
            [int] Number of objects queued for the geocentric pipeline.
        """

        root_dir = self.dh.geocentric_dir

        # The observations still unpaired after the normal run
        unpaired = [met_obs for met_obs in unpaired_observations if (len(met_obs.data) > 1) \
            and (not getattr(met_obs, 'held_back', False)) \
            and (not self.dh.checkIfObsPaired(met_obs.id, verbose=verbose))]
        if not unpaired:
            return 0

        spans = dict((met_obs.id, observationSpan(met_obs)) for met_obs in unpaired)

        # The objects in the geocentric pipeline around this part of the bin
        margin = datetime.timedelta(seconds=BIN_EDGE_MARGIN + LONG_PASS_MAX_GAP)
        queued = queuedObjects(root_dir, own_beg - margin, own_end + margin)

        log.info("")
        log.info("-------------------------------------------------")
        log.info("    8) PAIRING LONG PASSES FOR THE GEOCENTRIC PIPELINE")
        log.info("-------------------------------------------------")

        tried = loadTriedCandidates(root_dir)
        tried_count = len(tried)
        n_queued = 0

        # Add new stations to the queued objects
        for queued_traj, queued_span in queued:

            # Long or slow observations within LONG_PASS_MAX_GAP of the object, and the others within
            #   max_toffset, as in the normal pairing
            stations = set(obs.station_id for obs in queued_traj.observations)
            new_obs = [met_obs for met_obs in unpaired if (met_obs.station_code not in stations) \
                and spansClose(spans[met_obs.id], queued_span, max_gap=(LONG_PASS_MAX_GAP \
                    if isLongPass(met_obs) else self.traj_constraints.max_toffset)) \
                and (not self.dh.checkIfObsPaired(met_obs.id, verbose=verbose))]

            # Only one observation per station, the longest
            longest = {}
            for met_obs in new_obs:
                if (met_obs.station_code not in longest) or (len(met_obs.data) \
                    > len(longest[met_obs.station_code].data)):
                    longest[met_obs.station_code] = met_obs

            if longest:
                n_queued += int(self.extendQueuedObject(queued_traj, list(longest.values()), tried, \
                    verbose=verbose))

        # The long or slow observations which are left
        long_obs = [met_obs for met_obs in unpaired if isLongPass(met_obs) \
            and (not self.dh.checkIfObsPaired(met_obs.id, verbose=verbose))]
        log.info("{:d} of {:d} unpaired observations are long or slow".format(len(long_obs), len(unpaired)))

        # Pair them by the closeness of their time spans and the quick solution
        edges = {}
        for i, met_obs_1 in enumerate(long_obs):
            for j in range(i + 1, len(long_obs)):

                met_obs_2 = long_obs[j]

                if met_obs_1.station_code == met_obs_2.station_code:
                    continue

                if not spansClose(spans[met_obs_1.id], spans[met_obs_2.id]):
                    continue

                if not self.dh.countryFilter(met_obs_1.station_code, met_obs_2.station_code):
                    continue

                if not self.stationRangeCheck(self.dh.getPlatepar(met_obs_1), \
                    self.dh.getPlatepar(met_obs_2)):
                    continue

                plane_intersection = self.quickTrajectorySolution(self.longPassObservation(met_obs_1), \
                    self.longPassObservation(met_obs_2, obs_ref=met_obs_1), long_pass=True)
                if plane_intersection is not None:
                    edges[(i, j)] = plane_intersection

        # Group the paired observations, each with its plane intersection of the largest convergence angle
        groups = {}
        best_pi = {}
        for (i, j), plane_intersection in edges.items():
            group = groups.get(i, set([i])) | groups.get(j, set([j]))
            for k in group:
                groups[k] = group
            for k in [i, j]:
                if (k not in best_pi) or (plane_intersection.conv_angle > best_pi[k].conv_angle):
                    best_pi[k] = plane_intersection

        candidates = []
        for group in set([frozenset(group) for group in groups.values()]):

            # Only one observation per station, the longest
            longest = {}
            for k in group:
                code = long_obs[k].station_code
                if (code not in longest) or (len(long_obs[k].data) > len(long_obs[longest[code]].data)):
                    longest[code] = k

            # Keep the candidates which begin in this part of the bin
            members = sorted(longest.values(), key=lambda k: long_obs[k].station_code)
            if (len(members) < 2) \
                or (not (own_beg <= min(long_obs[k].reference_dt for k in members) < own_end)):
                continue

            candidates.append([[self.longPassObservation(long_obs[k]), long_obs[k], best_pi[k]] \
                for k in members])

        log.info("{:d} candidates of long passes".format(len(candidates)))

        for matched_observations in sorted(candidates, key=lambda cand: min(entry[1].reference_dt \
            for entry in cand)):

            # A candidate which was solved before with the same observations is not solved again
            key = ",".join(sorted([entry[1].id for entry in matched_observations]))
            if key in tried:
                continue

            if len(matched_observations) > self.traj_constraints.max_stations:
                matched_observations = pickBestStations(matched_observations, \
                    self.traj_constraints.max_stations)

            qc_max = np.degrees(max([entry[2].conv_angle for entry in matched_observations]))
            if qc_max < self.traj_constraints.min_qc:
                log.info("Long pass candidate {:s}: convergence angle too small, {:.1f} deg".format(key, \
                    qc_max))
                tried[key] = time.time()
                continue

            log.info("")
            log.info(" --- LONG PASS CANDIDATE at {} ---".format(min(entry[1].reference_dt \
                for entry in matched_observations).isoformat()))
            for obs, _, _ in matched_observations:
                log.info("   {}".format(obs.obs_id))

            traj = self.candidateTrajectory(matched_observations, self.traj_constraints.error_mc_runs, \
                verbose=verbose)
            traj.cand_id = None
            routed = self.solveTrajectory(traj, self.traj_constraints.error_mc_runs, mcmode=MCMODE_PHASE1, \
                matched_obs=matched_observations, verbose=verbose, geocentric_only=True)

            # Only a rejection is noted, not a failure to queue or to pair, which is tried again
            if routed:
                n_queued += 1
            elif not self.last_solve_deferred:
                tried[key] = time.time()

        if len(tried) != tried_count:
            saveTriedCandidates(root_dir, tried)

        log.info("{:d} long passes queued for the geocentric pipeline".format(n_queued))

        return n_queued



    def solveTrajectory(self, traj, mc_runs, mcmode=MCMODE_ALL, matched_obs=None, orig_traj=None, \
            verbose=False, fit_result=None, fit_log=None, mc_cancel_check=None, geocentric_only=False, \
            queue_id=None, required_obs_ids=None):
        """ Given an initialized Trajectory object with observation, run the solver and automatically
            reject bad observations.

        Arguments:
            traj: [Trajectory object]
            mc_runs: [int] Number of Monte Carlo runs.

        Keyword Arguments:
            mcmode: [int] whether to run both intersecting-planes and monte carlo (0), just IP (1) or just MC (2)
            matched_obs [list] default none: list of new observations being used in the traj.
            orig_traj [trajectory] default none: original trajectory being updated, required to delete the old data if new soln found. 
            fit_result: [tuple] Result of fitTrajectory() of this trajectory computed elsewhere, e.g. in a
                worker process, or None to fit it here. None by default.
            fit_log: [list] Log records of the fit computed elsewhere, which are written here. None by
                default.
            mc_cancel_check: [callable] Optional cancellation check called between Monte Carlo batches on a
                remote child. None by default.
            geocentric_only: [bool] Keep the solution only if it goes to the geocentric pipeline, as for the
                candidates of long passes. Any other solution, or a failed fit, is discarded without a trace,
                so its observations stay unpaired, and only the observations the solution uses are paired.
                False by default.
            queue_id: [str] Trajectory ID under which a solution of the geocentric pipeline is queued, to
                replace a queued object. None by default, in which case the ID of the solution is used.
            required_obs_ids: [list] With geocentric_only, the solution is discarded if it does not use all of
                these observations, as when new stations are added to a queued object. None by default.

        Return:
            successful: [bool] True if successfully solved
            traj: [Trajectory]

        """

        # Reference Julian date (the one in the traj object may change later, after timing offset estimation,
        #   so we keep this one as a "hard" reference)
        self.last_solve_deferred = False
        self.last_solve_cancelled = False
        jdt_ref = traj.jdt_ref
        saved_traj_id = traj.traj_id
        saved_version = getTrajVersion(traj)
        saved_cand_id = traj.cand_id
        saved_token = getattr(traj, 'assignment_token', None)
        saved_assignment = getattr(traj, 'assignment', None)
        log.info("")
        log.info("Solving the trajectory at {}...".format(jd2Date(jdt_ref, dt_obj=True, \
            tzinfo=datetime.timezone.utc).strftime('%Y-%m-%dZ%H:%M:%S.%f')))

        # Make a note of how many observations are already marked ignored
        initial_ignore_count = len([obs for obs in traj.observations if obs.ignore_station])

        # Keep the IDs of the observations rejected before, which the Monte Carlo phase does not carry over
        initial_ign_obs_ids = [obs.obs_id for obs in traj.observations \
            if obs.ignore_station and (getattr(obs, 'obs_id', None) is not None)]
        initial_ign_obs_ids += [obs_id for obs_id in (getattr(traj, 'ign_obs_ids', None) or []) \
            if obs_id not in initial_ign_obs_ids]
        saved_obs_ids = set( \
            [obs.obs_id for obs in traj.observations if getattr(obs, 'obs_id', None) is not None] \
            + (getattr(traj, 'obs_ids', None) or []) + initial_ign_obs_ids)
        log.info('initially ignoring {} stations...'.format(initial_ignore_count))
        successful_traj_fit = False

        # Run the first phase of the solver if mcmode is MCMODE_PHASE1, unless it was fitted already
        if mcmode & MCMODE_PHASE1:
            if fit_result is None:
                fit_result = self.fitTrajectory(traj, mc_runs, verbose=verbose)

            # Write the log of a fit computed in another process
            for record_dict in (fit_log or []):
                log.handle(logging.makeLogRecord(record_dict))

            fit_status, traj_fit = fit_result

            if fit_status == 'error':
                return False

            # A candidate of the geocentric pipeline only leaves no trace
            if (fit_status == 'failed') and geocentric_only:
                return False

            # Add a failed solution to the failed trajectories, so it is not computed again
            if fit_status == 'failed':
                traj_fit.cand_id = saved_cand_id
                self.dh.addTrajectory(traj_fit, failed_jdt_ref=jdt_ref, verbose=verbose)
                return False

            # Use the best trajectory solution
            traj = traj_fit

        def rejectFinalSolution(solution):
            """ Record a failed fit only when there is no simple solution to keep. """

            error = finalSolutionError(solution, self.traj_constraints)
            if error is None:
                return False

            log.info(error)
            if (mcmode & MCMODE_PHASE1) and not geocentric_only:
                solution.obs_ids = [obs.obs_id for obs in solution.observations if not obs.ignore_station]
                solution.ign_obs_ids = [obs.obs_id for obs in solution.observations if obs.ignore_station]
                solution.cand_id = saved_cand_id
                self.dh.addTrajectory(solution, failed_jdt_ref=jdt_ref, verbose=verbose)

            return True

        # Check the simple solution before routing it or starting Monte Carlo
        if rejectFinalSolution(traj):
            return False

        # if we're only doing the simple solution, then print the results
        if mcmode == MCMODE_PHASE1:
            # Only proceed if the orbit could be computed
            if traj.orbit.ra_g is not None:
                # Update trajectory file name
                traj.generateFileName()

                log.info("")
                log.info("RA_g  = {:7.3f} deg".format(np.degrees(traj.orbit.ra_g)))
                log.info("Deg_g = {:+7.3f} deg".format(np.degrees(traj.orbit.dec_g)))
                log.info("V_g   = {:6.2f} km/s".format(traj.orbit.v_g/1000))
                shower_obj = associateShowerTraj(traj)
                if shower_obj is None:
                    shower_code = '...'
                else:
                    shower_code = shower_obj.IAU_code
                log.info("Shower: {:s}".format(shower_code))

        if mcmode & MCMODE_PHASE1:
            successful_traj_fit = True
            log.info('finished initial solution')

        # A simple solution bound to the Earth goes to the geocentric pipeline, without the Monte Carlo phase
        route_geocentric = bool(mcmode & MCMODE_PHASE1) and self.routesGeocentric(traj)

        # A candidate kept only for the geocentric pipeline is discarded if it does not go there, or if it
        #   rejected one of the observations it was made for
        if geocentric_only and (not route_geocentric):
            log.info("Not bound to the Earth, the candidate is discarded and its observations stay unpaired")
            return False

        if geocentric_only and required_obs_ids:
            used_ids = [obs.obs_id for obs in traj.observations if not obs.ignore_station]
            if not all(obs_id in used_ids for obs_id in required_obs_ids):
                log.info("The solution rejected the new observations, they stay unpaired")
                return False

        ### Run the Monte Carlo phase if mcmode includes MCMODE_PHASE2 ###
        if (mcmode & MCMODE_PHASE2) and (not route_geocentric):

            # Skip the Monte Carlo run if the trajectory was already removed or replaced since it was loaded
            if (mcmode == MCMODE_PHASE2) and (not self.dh.isRemoteChild()) \
                and self.dh.isSupersededTrajectory(saved_traj_id, \
                obs_ids=saved_obs_ids if saved_obs_ids else None, traj_version=saved_version):
                log.info("{} was removed before the Monte Carlo run, skipping".format(saved_traj_id))
                return False

            traj_status = traj

            # Only proceed if the orbit could be computed
            if traj.orbit.ra_g is not None:

                ## Compute uncertainties using Monte Carlo ##

                log.info("Stable set of observations found, computing uncertainties using Monte Carlo...")

                # Init a new trajectory object (make sure to use the new reference Julian date)
                traj = self.initTrajectory(traj_status.jdt_ref, mc_runs, verbose=verbose)

                # Enable Monte Carlo
                traj.monte_carlo = True

                # Get all non-ignored observations
                non_ignored_observations = [obs for obs in traj_status.observations if not obs.ignore_station]

                # If there are more than the maximum number of stations, choose the ones with the smallest
                # residuals
                # Don't do this in mc-only mode since phase1 has already selected the stations and we could 
                # create duplicate orbits if we now exclude some stations from the solution
                # TODO should we do this here *at all* ? 
                if len(non_ignored_observations) > self.traj_constraints.max_stations and mcmode != MCMODE_PHASE2:

                    # Sort the observations by residuals (smallest first)
                    # TODO: implement better sorting algorithm
                    log.info('Selecting best {} stations'.format(self.traj_constraints.max_stations))
                    obs_sorted = sorted(non_ignored_observations, key=lambda x: x.ang_res_std)

                    # Keep only the first <max_stations> stations with the smallest residuals
                    obs_selected = obs_sorted[:self.traj_constraints.max_stations]

                    log.info("More than {:d} stations, keeping only the best ones...".format(self.traj_constraints.max_stations))
                    log.info("    Selected stations: {:s}".format(', '.join([obs.station_id for obs in obs_selected])))

                else:
                    obs_selected = non_ignored_observations

                ### ###


                # Reinitialize the observations, rejecting ignored stations
                for obs in obs_selected:
                    if not obs.ignore_station:
                        traj.infillWithObs(obs)


                # Re-run the trajectory solution
                try:
                    if mc_cancel_check is not None:
                        traj_status = traj.run(mc_cancel_check=mc_cancel_check)
                    else:
                        traj_status = traj.run()

                except ComputationCancelled:
                    log.info("{} was taken back by the parent during Monte Carlo, dropping".format( \
                        saved_traj_id))
                    self.last_solve_cancelled = True
                    return False

                # If solving has failed, stop solving the trajectory
                except ValueError as e:
                    log.info("Error during trajectory estimation!")
                    print(e)
                    return False

                # Confirm the parent still expects this result before saving and uploading it
                if (mc_cancel_check is not None) and mc_cancel_check(force=True):
                    log.info("{} was taken back by the parent during Monte Carlo, dropping".format( \
                        saved_traj_id))
                    self.last_solve_cancelled = True
                    return False


                # If the solve failed, stop
                if traj_status is None:

                    # Add the trajectory to the list of failed trajectories
                    if mcmode != MCMODE_PHASE2:
                        traj.obs_ids = [obs.obs_id for obs in traj.observations if obs.ignore_station is False]
                        traj.ign_obs_ids = [obs.obs_id for obs in traj.observations if obs.ignore_station is True]
                        traj.cand_id = saved_cand_id
                        self.dh.addTrajectory(traj, failed_jdt_ref=jdt_ref, verbose=verbose)
                    ref_dt = jd2Date(min([met_obs.jdt_ref for met_obs in traj.observations]), dt_obj=True)
                    log.info("Trajectory at {} skipped and added to fails!".format(ref_dt.isoformat()))
                    return False


                traj = traj_status

                # Check the Monte Carlo solution before it can replace the simple one
                if rejectFinalSolution(traj):
                    return False

                # If one of the observations doesn't have an estimated height, skip this trajectory
                for obs in traj.observations:
                    if (obs.rbeg_ele is None) and (not obs.ignore_station):
                        log.info("Heights from observations failed to be estimated!")
                        return False


                # Check that the orbit could be computed, or route the Monte Carlo solution of an object
                #   bound to the Earth to the geocentric pipeline
                if traj.orbit.ra_g is None:
                    if not self.routesGeocentric(traj):
                        log.info("The orbit could not be computed!")
                        return False

                    route_geocentric = True

                # Set the trajectory fit as successful
                successful_traj_fit = True
                log.info('Monte-carlo phase complete ')

                ### end of the MC phase

                # Update trajectory file name
                traj.generateFileName()

                if not route_geocentric:
                    log.info("")
                    log.info("RA_g  = {:7.3f} deg".format(np.degrees(traj.orbit.ra_g)))
                    log.info("Deg_g = {:+7.3f} deg".format(np.degrees(traj.orbit.dec_g)))
                    log.info("V_g   = {:6.2f} km/s".format(traj.orbit.v_g/1000))
                    shower_obj = associateShowerTraj(traj)
                    if shower_obj is None:
                        shower_code = '...'
                    else:
                        shower_code = shower_obj.IAU_code
                    log.info("Shower: {:s}".format(shower_code))

            # A simple solution bound to the Earth, queued for the Monte Carlo stage before the routing or by
            #   a child node, goes to the geocentric pipeline
            elif self.routesGeocentric(traj):
                route_geocentric = True
                successful_traj_fit = True

            else:
                log.info("The orbit could not be computed!")
                return False



        # The parent writes every publication down in the journal, so it survives a stop of the process
        use_journal = hasattr(self.dh, 'beginPublication') \
            and (not getattr(self.dh, 'isRemoteChild', lambda: False)())

        # Check and publish the solution in one process at a time, so a concurrent import cannot install
        #   another solution of the same meteor between the checks and the saving
        lock_file = None
        if successful_traj_fit and hasattr(self.dh, 'lockPublication') \
            and (not getattr(self.dh, 'isRemoteChild', lambda: False)()):
            _, lock_file = self.dh.lockPublication()

        try:
            # A local Monte Carlo solution of a trajectory which was removed or replaced while it ran is
            #   discarded before any files are touched, as a rebuilt trajectory may use the same output folder
            if successful_traj_fit and (mcmode == MCMODE_PHASE2) and (not self.dh.isRemoteChild()) \
                and self.dh.isSupersededTrajectory(saved_traj_id, \
                obs_ids=saved_obs_ids if saved_obs_ids else None, traj_version=saved_version):
                log.info("{} was removed during the Monte Carlo run, discarding the solution".format( \
                    saved_traj_id))
                return False

            # Save the trajectory if successful
            if successful_traj_fit:
                # Restore the original traj_id so that the phase1 and phase 2 results use the same ID
                if mcmode == MCMODE_PHASE2:
                    traj.traj_id = saved_traj_id
                    traj.traj_version = saved_version
                    traj.assignment_token = saved_token
                    traj.phase_1_only = False
                    if (orig_traj is not None) and hasattr(orig_traj, 'phase1_input_name'):
                        traj.phase1_input_name = orig_traj.phase1_input_name

                # Solutions without the Monte Carlo phase (modes 1 and 5) are phase 1 only
                if (mcmode & MCMODE_PHASE1) and not (mcmode & MCMODE_PHASE2):
                    traj.phase_1_only = True

                # Store the observation IDs before supersession checks and saving in every mode
                traj.obs_ids = [obs.obs_id for obs in traj.observations \
                    if (obs.ignore_station is False) and (getattr(obs, 'obs_id', None) is not None)]
                traj.ign_obs_ids = [obs.obs_id for obs in traj.observations \
                    if (obs.ignore_station is True) and (getattr(obs, 'obs_id', None) is not None)]
                traj.ign_obs_ids += [obs_id for obs_id in initial_ign_obs_ids \
                    if (obs_id not in traj.ign_obs_ids) and (obs_id not in traj.obs_ids)]

                traj.cand_id = saved_cand_id

                # Return the assignment of the parent unchanged with the result
                if saved_assignment is not None:
                    traj.assignment = saved_assignment

                # A child node keeps its solution of another input of the meteor until it is uploaded
                if getattr(self.dh, 'isRemoteChild', lambda: False)() \
                    and hasattr(self.dh, 'overwritesUnsentSolution') \
                    and self.dh.overwritesUnsentSolution(traj):
                    log.info("{} would overwrite a solution which was not uploaded yet, deferring".format( \
                        getattr(traj, 'traj_id', '')))
                    self.last_solve_deferred = True
                    return False

                # Defer or reject stale local non-MC results before overwriting an existing superset or
                #   claimed solution
                if (mcmode != MCMODE_PHASE2) and (not getattr(self.dh, 'isRemoteChild', lambda: False)()):
                    traj_db = getattr(self.dh, 'trajectory_db', None)
                    orig_tid = getattr(orig_traj, 'traj_id', None) if orig_traj is not None else None
                    claim_blocked = (traj_db is not None) and hasattr(traj_db, 'isBlockedByLiveClaim') \
                        and traj_db.isBlockedByLiveClaim(traj, orig_traj_id=orig_tid)
                    if claim_blocked:
                        log.info("{} is blocked by a live processing claim, deferring".format( \
                            getattr(traj, 'traj_id', '')))
                        self.last_solve_deferred = True
                        return False

                    db_rejected = (traj_db is not None) and hasattr(traj_db, 'isTrajectoryRejected') \
                        and traj_db.isTrajectoryRejected(traj)
                    superseded = False
                    if (not db_rejected) and hasattr(self.dh, 'generateTrajOutputDirectoryPath') \
                        and hasattr(self.dh, 'isSupersededUpload'):
                        try:
                            target_pickle = os.path.join( \
                                self.dh.generateTrajOutputDirectoryPath(traj, make_dirs=False), \
                                traj.file_name + '_trajectory.pickle')
                            superseded = self.dh.isSupersededUpload(traj, target_pickle)
                        except Exception:
                            superseded = False
                    if db_rejected or superseded:
                        log.info("{} was superseded by an existing solution, discarding".format( \
                            getattr(traj, 'traj_id', '')))

                        # The observations of the existing solution are left unpaired if the process was killed
                        #   while a station was added to it, so they would be solved again in every pass
                        if matched_obs and hasattr(self.dh, 'pairUsedObservations'):
                            self.dh.pairUsedObservations(matched_obs, traj.jdt_ref)
                        return False

                # A solution bound to the Earth is queued for the geocentric pipeline before the previous
                #   solution is removed, so it is never lost if the process stops
                if route_geocentric and (queue_id is not None):
                    traj.traj_id = queue_id
                    traj.traj_version = saved_version

                if route_geocentric and (not self.dh.queueGeocentric(traj)):
                    self.last_solve_deferred = True
                    return False

                # A solution without the Monte Carlo phase is always handed to the Monte Carlo stage, whereas
                #   a solution that already ran Monte Carlo (modes 2, 3 and 7) must not write a phase1 input
                manage_phase1 = bool((mcmode & MCMODE_PHASE1) and not (mcmode & MCMODE_PHASE2))

                # A candidate of a long pass pairs only the observations its solution uses
                if geocentric_only and (matched_obs is not None):
                    matched_obs = [entry for entry in matched_obs if entry[1].id in traj.obs_ids]

                if orig_traj:
                    orig_traj.pre_mc_longname = os.path.split( \
                        self.dh.generateTrajOutputDirectoryPath(orig_traj, make_dirs=False))[-1]
                    traj.pre_mc_longname = orig_traj.pre_mc_longname

                # Write down what is replaced before the first change, so the next start finishes or undoes it
                #   if the process stops
                if use_journal and (not self.dh.beginPublication(traj, orig_traj=orig_traj, \
                    matched_obs=(matched_obs if mcmode != MCMODE_PHASE2 else None), \
                    monte_carlo=(mcmode == MCMODE_PHASE2), geocentric=route_geocentric, \
                    queue_input=manage_phase1)):

                    log.warning("unable to write {} to the journal, keeping its input for retry".format( \
                        getattr(traj, 'traj_id', "")))
                    self.last_solve_deferred = True
                    return False

                # When an existing solution is replaced, the new observations are recorded as paired before
                #   the old solution is removed, so a failed update keeps the old solution for the next pass
                paired_early = False
                if orig_traj and (mcmode != MCMODE_PHASE2) and (matched_obs is not None):
                    if self.dh.addPairedObs(matched_obs, traj.jdt_ref, verbose=verbose) is False:
                        log.warning("unable to record the paired observations of {}, keeping the previous " \
                            "solution {} for retry".format(getattr(traj, 'traj_id', ""), \
                            getattr(orig_traj, 'traj_id', "")))
                        if use_journal:
                            self.dh.endPublication()
                        self.last_solve_deferred = True
                        return False
                    paired_early = True

                try:

                    # The files of a new solution are complete before the previous solution is removed, except
                    #   on a child node, whose input the parent gives out again if the node stops
                    save_first = use_journal and (not route_geocentric)
                    if save_first:
                        log.info('Saving trajectory....')
                        self.dh.saveTrajectoryResults(traj, self.traj_constraints.save_plots, \
                            save_phase1=manage_phase1, publish_phase1=(mcmode == MCMODE_PHASE2))
                        if not self.dh.confirmPublication():
                            raise RuntimeError("the solution or the journal could not be saved")

                    if orig_traj:
                        log.info("Removing the previous solution {} ...".format( \
                            os.path.dirname(orig_traj.traj_file_path)))
                        self.dh.removeTrajectory(orig_traj, remove_phase1=(mcmode != MCMODE_PHASE2))

                    # A queued object of the geocentric pipeline is not saved with the trajectories, but its
                    #   observations stay paired to it, so they are not paired into other trajectories
                    if route_geocentric:

                        if (mcmode != MCMODE_PHASE2) and matched_obs and (not paired_early) \
                            and (self.dh.addPairedObs(matched_obs, traj.jdt_ref, verbose=verbose) is False):

                            log.warning("unable to record the paired observations of {}, keeping the " \
                                "candidate for retry".format(getattr(traj, 'traj_id', "")))
                            if use_journal:
                                self.dh.endPublication()
                            self.last_solve_deferred = True
                            return False

                        # The Monte Carlo stage retires the database row of the simple solution, whose files
                        #   were removed above, and the observations stay paired. If the row cannot be
                        #   retired, the input is kept and the routing is done again in the next pass
                        if (mcmode == MCMODE_PHASE2) \
                            and (getattr(self.dh, 'trajectory_db', None) is not None) \
                            and (not self.dh.trajectory_db.removeTrajectoryById(traj.traj_id, \
                                traj_version=getTrajVersion(traj))):

                            log.warning("unable to retire {} in the database, keeping its input for " \
                                "retry".format(traj.traj_id))
                            if use_journal:
                                self.dh.endPublication()
                            self.last_solve_deferred = True
                            return False

                        if use_journal:
                            if mcmode == MCMODE_PHASE2:
                                self.dh.retirePhase1Input(orig_traj or traj)
                            self.dh.endPublication()

                        return True

                    # A new solution is saved, then recorded in the database, and only then queued for the
                    #   Monte Carlo stage, so the clean-up never sees a row without its files and the Monte
                    #   Carlo stage (local or remote) always finds the row
                    if save_first:
                        self.dh.installPublication()
                    else:
                        log.info('Saving trajectory....')
                        self.dh.saveTrajectoryResults(traj, self.traj_constraints.save_plots, \
                            save_phase1=manage_phase1, publish_phase1=(mcmode == MCMODE_PHASE2))

                    if mcmode != MCMODE_PHASE2:
                        log.info('Updating database....')
                        self.dh.addTrajectory(traj, verbose=verbose)

                        # If the observations cannot be recorded as paired, the solution is withdrawn and the
                        #   candidate is kept, so it is solved again in the next pass instead of leaving a
                        #   trajectory whose observations can be paired again
                        paired_ok = True
                        if (matched_obs is not None) and (not paired_early):
                            paired_ok = self.dh.addPairedObs(matched_obs, traj.jdt_ref, verbose=verbose)

                        if paired_ok is False:
                            log.warning("unable to record the paired observations of {}, withdrawing the " \
                                "solution and keeping the candidate for retry".format( \
                                getattr(traj, 'traj_id', "")))
                            self.dh.withdrawTrajectory(traj)
                            if use_journal:
                                self.dh.endPublication()
                            self.last_solve_deferred = True
                            return False

                        if use_journal and orig_traj:
                            self.dh.linkReplacedID(orig_traj, traj)

                        self.dh.publishPhase1Input(traj, save_phase1=manage_phase1, verbose=verbose)

                        if use_journal:
                            self.dh.endPublication()

                except Exception as e:

                    # Finish the publication, or undo it if the new solution could not be saved
                    if use_journal:
                        if self.dh.recoverPublication():
                            log.warning("{} was published after an error: {}".format(traj.traj_id, e))
                            return successful_traj_fit

                    # Release the observations paired above if the new solution could not be saved
                    elif paired_early:
                        self.dh.observations_db.unpairObs([entry[1].id for entry in matched_obs])
                    raise

                # A Monte Carlo solution only updates the existing row (a child node leaves it to the parent,
                #   which updates it when the upload arrives)
                if (mcmode == MCMODE_PHASE2) and (not self.dh.isRemoteChild()):
                    log.info('Updating database....')
                    mc_updated = self.dh.updateTrajectoryAfterMC(traj, verbose=verbose)
                    if (not mc_updated) and getattr(self.dh, 'last_mc_update_error', False):
                        log.warning('unable to commit {} to the database, keeping input for retry'.format( \
                            getattr(traj, 'traj_id', '')))
                        self.last_solve_deferred = True
                        successful_traj_fit = False

                    # The input is done too, so it is not solved again if the process stops before the caller
                    #   retires it
                    elif use_journal:
                        self.dh.retirePhase1Input(orig_traj or traj)

                    if use_journal:
                        self.dh.endPublication()
            else:
                log.info('unable to fit trajectory')

        finally:
            if lock_file is not None:
                self.dh.unlockPublication(lock_file)

        return successful_traj_fit



    def giveBackToRebuilds(self, candidate, pending_rebuilds):
        """ Remove from a candidate the observations of the existing trajectories being rebuilt, which keep
            them, and compute again the plane intersections of the observations which are left, so none of
            them refers to an observation given back.

        Arguments:
            candidate: [list] Candidate entries [obs, met_obs, plane_intersection].
            pending_rebuilds: [list] Rebuilds of existing trajectories, with their observation IDs in
                'old_all_ids'.

        Return:
            [list] Candidate entries without the observations of the rebuilt trajectories.
        """

        cand_obs_ids = set(entry[1].id for entry in candidate)

        gave_back = False
        for rb in pending_rebuilds:
            if cand_obs_ids & rb['old_all_ids']:
                candidate = [entry for entry in candidate if entry[1].id not in rb['old_all_ids']]
                gave_back = True

        if gave_back:
            candidate = self.reintersectCandidate(candidate)

        return candidate



    def reintersectCandidate(self, candidate):
        """ Make the plane intersections of a candidate use only its own observations, after observations
            were removed from it. Intersections between two of the remaining observations are kept, and the
            others are computed again against the observation of the strongest remaining pair. An observation
            whose new pair fails the quick solution is left out.

        Arguments:
            candidate: [list] Candidate entries [obs, met_obs, plane_intersection].

        Return:
            [list] Candidate entries whose plane intersections are all between their own observations.
        """

        if len(candidate) < 2:
            return candidate

        # Find the intersections which are between two of the remaining observations, matched by their
        #   observation IDs as the same observation may be in several copies after the merging
        obs_by_id = dict((entry[1].id, entry[0]) for entry in candidate)

        def _isOwn(plane_intersection):
            id_a = getattr(getattr(plane_intersection, 'obs1', None), 'obs_id', None)
            id_b = getattr(getattr(plane_intersection, 'obs2', None), 'obs_id', None)
            return (id_a in obs_by_id) and (id_b in obs_by_id) and (id_a != id_b)

        own = [entry[2] for entry in candidate if _isOwn(entry[2])]
        if len(own) == len(candidate):
            return candidate

        # Take the reference from the strongest remaining pair, or compute all pairs if none is left
        if own:
            ref_obs = obs_by_id[max(own, key=lambda pi: pi.conv_angle).obs1.obs_id]
        else:
            best_pair = None
            for a in range(len(candidate)):
                for b in range(a + 1, len(candidate)):
                    plane_intersection = self.quickTrajectorySolution(candidate[a][0], candidate[b][0])
                    if plane_intersection is None:
                        continue
                    if (best_pair is None) or (plane_intersection.conv_angle > best_pair.conv_angle):
                        best_pair = plane_intersection

            # Without any valid pair, the candidate is dropped for having one station
            if best_pair is None:
                return candidate[-1:]

            ref_obs = obs_by_id.get(getattr(best_pair.obs1, 'obs_id', None), best_pair.obs1)

        # Compute again the intersections with removed observations, against the reference
        new_candidate = []
        for obs, met_obs, plane_intersection in candidate:

            if _isOwn(plane_intersection):
                new_candidate.append([obs, met_obs, plane_intersection])
                continue

            # The reference itself takes its strongest intersection with the others
            if obs is ref_obs:
                plane_intersection = None
                for other_obs, _, _ in candidate:
                    if other_obs is obs:
                        continue
                    pair = self.quickTrajectorySolution(ref_obs, other_obs)
                    if (pair is not None) and ((plane_intersection is None) \
                            or (pair.conv_angle > plane_intersection.conv_angle)):
                        plane_intersection = pair
            else:
                plane_intersection = self.quickTrajectorySolution(ref_obs, obs)

            if plane_intersection is None:
                log.info("Observation {:s} left out, no valid pair with the observations left".format( \
                    str(met_obs.id)))
                continue

            new_candidate.append([obs, met_obs, plane_intersection])


        return new_candidate



    def mergeBrokenCandidates(self, candidate_trajectories):
        """ Merge candidate trajectories which share observations. Candidates are merged in groups, so a
            candidate which shares observations with any member joins the whole group. Two candidates
            which share two or more observations are always merged, and those which share only one
            observation are merged only if their mean intersecting planes radiants are close.

        Arguments:
            candidate_trajectories: [list] Candidates, each a list of [obs, met_obs, plane_intersection]
                entries.

        Return:
            (merged_candidate_trajectories, total_obs_used):
                - merged_candidate_trajectories: [list] Merged candidates, each observation only once.
                - total_obs_used: [int] Number of observations in all merged candidates.
        """

        log.info("")
        log.info("---------------------------")
        log.info("3) MERGING BROKEN OBSERVATIONS")
        log.info("---------------------------")
        log.info("Initially {:d} candidates".format(len(candidate_trajectories)))

        n_cand = len(candidate_trajectories)

        # Take the time of the reference observation of each candidate, which is the last entry
        cand_dts = [traj_cand[-1][1].mean_dt for traj_cand in candidate_trajectories]
        cand_ids = [set(entry[1].id for entry in traj_cand) for traj_cand in candidate_trajectories]

        # Compute the mean intersecting planes radiant of each candidate
        cand_radiants = []
        for traj_cand in candidate_trajectories:
            plane_radiants = [entry[2].radiant_eq for entry in traj_cand]
            cand_radiants.append((meanAngle([ra for ra, _ in plane_radiants]), \
                np.mean([dec for _, dec in plane_radiants])))

        # Group the candidates with a union-find structure
        parents = list(range(n_cand))

        def findRoot(k):
            while parents[k] != k:
                parents[k] = parents[parents[k]]
                k = parents[k]
            return k

        # Visit the candidates in time order so the search can stop beyond the time window
        time_order = sorted(range(n_cand), key=lambda k: cand_dts[k])
        for pos, i in enumerate(time_order):
            for j in time_order[(pos + 1):]:

                # Stop the search beyond the time window
                if (cand_dts[j] - cand_dts[i]).total_seconds() > self.traj_constraints.max_toffset:
                    break

                # Only candidates which share observations can be merged
                n_shared = len(cand_ids[i] & cand_ids[j])
                if n_shared == 0:
                    continue

                # With only one shared observation, also require the radiants to be close
                if n_shared == 1:

                    ra_i, dec_i = cand_radiants[i]
                    ra_j, dec_j = cand_radiants[j]
                    rad_dist = np.degrees(angleBetweenSphericalCoords(dec_i, ra_i, dec_j, ra_j))
                    if rad_dist > self.traj_constraints.max_merge_radiant_angle:
                        continue

                # Join the groups of both candidates
                root_i, root_j = findRoot(i), findRoot(j)
                if root_i != root_j:
                    parents[max(root_i, root_j)] = min(root_i, root_j)

        # Collect the groups, keeping the order of the candidates
        groups = {}
        for k in range(n_cand):
            groups.setdefault(findRoot(k), []).append(k)

        group_candidates = []
        for root in sorted(groups.keys()):

            members = groups[root]

            # Add every observation only once, as the first candidate which used it saw it
            merged_candidate = []
            added_ids = set()
            for k in members:
                for entry in candidate_trajectories[k]:
                    if entry[1].id not in added_ids:
                        merged_candidate.append(entry)
                        added_ids.add(entry[1].id)

            if len(members) > 1:
                log.info("")
                log.info("------")
                log.info("Merged {:d} candidates at {:s}".format(len(members), str(cand_dts[members[0]])))
                log.info("Stations: {:s}".format(", ".join(sorted(entry[1].station_code \
                    for entry in merged_candidate))))

            group_candidates.append(merged_candidate)

        # An observation shared by groups which were not merged (one shared observation, distant radiants) is
        #   kept only in the group with the most observations, so it does not end up in two trajectories
        obs_groups = {}
        pruned_groups = set()
        for g, merged_candidate in enumerate(group_candidates):
            for entry in merged_candidate:
                obs_groups.setdefault(entry[1].id, []).append(g)

        for obs_id, group_list in obs_groups.items():
            if len(group_list) < 2:
                continue

            # Prefer the group with more observations, breaking ties by largest convergence angle
            keep_group = max(group_list, key=lambda g: (len(group_candidates[g]), \
                max(getattr(entry[2], 'conv_angle', 0.0) for entry in group_candidates[g]), -g))
            for g in group_list:
                if g != keep_group:
                    group_candidates[g] = [entry for entry in group_candidates[g] if entry[1].id != obs_id]
                    pruned_groups.add(g)
                    log.info("Observation {:s} kept only in one candidate".format(str(obs_id)))

        # The plane intersections of a group which lost an observation may be with that observation, so they
        #   are made to use only the observations which are left
        for g in sorted(pruned_groups):
            group_candidates[g] = self.reintersectCandidate(group_candidates[g])

        # Keep only the candidates which still have observations from at least two stations
        merged_candidate_trajectories = []
        total_obs_used = 0
        for merged_candidate in group_candidates:
            if len(set(entry[1].station_code for entry in merged_candidate)) < 2:
                continue

            merged_candidate_trajectories.append(merged_candidate)
            total_obs_used += len(merged_candidate)

        log.info("After merging, there are {:d} candidates".format(len(merged_candidate_trajectories)))

        return merged_candidate_trajectories, total_obs_used



    def run(self, event_time_range=None, bin_time_range=None, mcmode=MCMODE_ALL, verbose=False):
        """ Run meteor correlation using available data.

        Observations within BIN_EDGE_MARGIN seconds of each time-bin boundary are loaded with the bin so
        meteors straddling a boundary are paired, while each bin keeps only the candidates that begin inside
        its own interval.

        Keyword arguments:
            event_time_range: [list] A list of two datetime objects. These are times between which
                events should be used. None by default, which uses all available events.
            mcmode: [int] flag to indicate whether or not to run monte-carlos
        """

        # A bit of logging to let readers know what we're doing
        mcmodestr = getMcModeStr(mcmode, strtype=1)

        if mcmode != MCMODE_PHASE2:
            if mcmode & MCMODE_CANDS:
                # Get unpaired observations, filter out observations with too few points and sort them by time
                unpaired_observations_all = self.dh.getUnpairedObservations()
                unpaired_observations_all = [mettmp for mettmp in unpaired_observations_all \
                    if len(mettmp.data) >= self.traj_constraints.min_meas_pts]
                unpaired_observations_all = sorted(unpaired_observations_all, key=lambda x: x.reference_dt)

                # Remove all observations done prior to 2000, to weed out those with bad time
                unpaired_observations_all = [met_obs for met_obs in unpaired_observations_all \
                    if met_obs.reference_dt > datetime.datetime(2000, 1, 1, 0, 0, 0, \
                        tzinfo=datetime.timezone.utc)]

                # Normalize all reference times and time data so that the reference time is at t = 0 s
                for met_obs in unpaired_observations_all:
                    normalizeObservationTimes(met_obs)
            else:
                event_time_range = self.dh.dt_range

            # If the time range was given, only use the events in that time range
            if event_time_range:
                dt_beg, dt_end = event_time_range
                dt_bin_list = [event_time_range]

            # Otherwise, generate bins of datetimes for faster processing
            #   Data will be divided into time bins, so the pairing function doesn't have to go pair many
            #   observations at once and keep all pairs in memory
            else:
                if mcmode & MCMODE_CANDS:
                    dt_beg = unpaired_observations_all[0].reference_dt
                    dt_end = unpaired_observations_all[-1].reference_dt
                    bin_days = 0.25
                else:
                    dt_beg, dt_end = self.dh.dt_range
                    bin_days = 1

                dt_bin_list = generateDatetimeBins(
                    dt_beg, dt_end, 
                    bin_days=bin_days, utc_hour_break=12, tzinfo=datetime.timezone.utc, reverse=False \
                )
                
        else:
            dt_beg = self.dh.dt_range[0]
            dt_end = self.dh.dt_range[1]
            dt_bin_list = [(dt_beg, dt_end)]

        log.info("")
        log.info("---------------------------------")
        log.info("{}".format(datetime.datetime.now().strftime('%Y-%m-%dZ%H:%M:%S')))
        log.info("RUNNING TRAJECTORY CORRELATION...")
        log.info("  TIME BEG: {:s} UTC".format(str(dt_beg)))
        log.info("  TIME END: {:s} UTC".format(str(dt_end)))
        log.info("  SPLITTING OBSERVATIONS INTO {:d} BINS".format(len(dt_bin_list)))
        log.info("---------------------------------")
        log.info("")

        log.info('mcmode is {}'.format(mcmodestr))

        # Number of the candidates saved or the trajectories solved in all bins
        num_done = 0

        # Go though all time bins and split the list of observations
        for bin_beg, bin_end in dt_bin_list:
            # Counter for the total number of solved trajectories in this bin
            traj_solved_count = 0
            pending_rebuilds = []
            cand_orig_rebuilds = {}

            # if we're in MC mode 0 or 1 we have to find the candidate trajectories
            if mcmode != MCMODE_PHASE2:
                # We are in candidatemode mode 0 or 1 and want to find candidates
                if mcmode & MCMODE_CANDS:
                    log.info("")
                    log.info("-----------------------------------")
                    log.info("0)  PAIRING TRAJECTORIES IN TIME BIN:")
                    log.info("    BIN BEG: {:s} UTC".format(str(bin_beg)))
                    log.info("    BIN END: {:s} UTC".format(str(bin_end)))
                    log.info("-----------------------------------")
                    log.info("")


                    # Select observations in the given time bin, with a margin on both sides
                    bin_margin = datetime.timedelta(seconds=BIN_EDGE_MARGIN)
                    unpaired_observations = [met_obs for met_obs in unpaired_observations_all \
                        if (met_obs.reference_dt >= bin_beg - bin_margin) \
                        and (met_obs.reference_dt <= bin_end + bin_margin)]

                    # Release observations only held back for ownership in an earlier bin of this run
                    for met_obs in unpaired_observations:
                        if getattr(met_obs, 'held_back', False):
                            met_obs.held_back = False
                            met_obs.processed = False

                    # Keep only candidates beginning in this run's interval while margin obs complete them
                    own_beg, own_end = bin_beg, bin_end
                    if bin_time_range:
                        own_beg = max(own_beg, bin_time_range[0])
                        own_end = min(own_end, bin_time_range[1])

                    total_unpaired = len(unpaired_observations)
                    log.info('Analysing {} observations in this bucket...'.format(total_unpaired))
                    num_obs_paired = 0

                    # List of all candidate trajectories and pending trajectory rebuilds
                    candidate_trajectories = []
                    pending_rebuilds = []
                    cand_orig_rebuilds = {}

                    ### CHECK FOR PAIRING WITH PREVIOUSLY CREATED CANDIDATES OR ESTIMATED TRAJECTORIES ###
                    if total_unpaired > 0:

                        log.info("")
                        log.info("--------------------------------------------------------------------------")
                        log.info("    1b) CHECKING IF PREVIOUSLY ESTIMATED TRAJECTORIES HAVE NEW " \
                            "OBSERVATIONS")
                        log.info("--------------------------------------------------------------------------")
                        log.info("")

                        # Get a list of all already computed trajectories within the given time bin
                        #   Reduced trajectory objects are returned

                        if bin_time_range:
                            # Restrict checks to the bin range supplied to run() with an edge margin and a
                            #   trailing day to allow for timing shifts and data upload times
                            log.info('Getting computed trajectories for bin {} to {}'.format( \
                                str(bin_time_range[0]), str(bin_time_range[1])))
                            computed_traj_list = self.dh.getComputedTrajectories( \
                                datetime2JD(bin_time_range[0] - bin_margin), \
                                datetime2JD(bin_time_range[1]) + 1, inc_processing=True)
                        else:
                            # Use the current bin with an edge margin for timing-shifted trajectories
                            log.info('Getting computed trajectories for {} to {}'.format(str(bin_beg), \
                                str(bin_end)))
                            computed_traj_list = self.dh.getComputedTrajectories( \
                                datetime2JD(bin_beg - bin_margin), datetime2JD(bin_end + bin_margin), \
                                inc_processing=True)

                        # Find all unpaired observations that match already existing trajectories
                        for traj_reduced in computed_traj_list:
                            # Save the candidate ID
                            cand_id = None
                            if hasattr(traj_reduced, 'cand_id'):
                                cand_id = traj_reduced.cand_id

                            # If the trajectory already has more than the maximum number of stations, skip it
                            if len(traj_reduced.participating_stations) >= self.traj_constraints.max_stations:

                                log.info( \
                                    "Trajectory {:s} has already reached the maximum number of stations, " \
                                    "skipping...".format(str(jd2Date(traj_reduced.jdt_ref, dt_obj=True, \
                                        tzinfo=datetime.timezone.utc))))

                                # NOTE: skipping trajectories at max_stations may let extra observations
                                #   form a separate trajectory
                                continue

                            # Get all unprocessed observations which are close in time to the reference
                            #   trajectory
                            traj_time_pairs = self.dh.getTrajTimePairs(traj_reduced, unpaired_observations, \
                                self.traj_constraints.max_toffset)

                            # Skip trajectory if there are no new observations
                            if not traj_time_pairs:
                                continue

                            # Skip trajectory if all nearby unpaired observations already failed to extend it
                            rejected_ids = self._getRejectedRebuildObs(traj_reduced)
                            if rejected_ids \
                                and all(met_obs.id in rejected_ids for met_obs in traj_time_pairs):
                                continue


                            log.debug("")
                            log.debug("Checking trajectory at {:s} in countries: {:s}".format( \
                                str(jd2Date(traj_reduced.jdt_ref, dt_obj=True, \
                                    tzinfo=datetime.timezone.utc)), \
                                ", ".join(list(set([stat_id[:2] for stat_id in traj_reduced.participating_stations])))))
                            log.debug("--------")

                            # Filter out bad matches and only keep the good ones
                            candidate_observations = []
                            traj_full = None
                            skip_traj_check = False
                            for met_obs in traj_time_pairs:

                                log.debug("Candidate observation: {:s}".format(met_obs.station_code))

                                platepar = self.dh.getPlatepar(met_obs)

                                # Check that the trajectory beginning and end are within the distance limit
                                if not self.trajectoryRangeCheck(traj_reduced, platepar):
                                    continue


                                # Check that the trajectory is within the field of view
                                if not self.trajectoryInFOV(traj_reduced, platepar):
                                    continue


                                # Load the full trajectory object
                                if traj_full is None:
                                    traj_full = self.dh.loadFullTraj(traj_reduced)

                                    # If the full trajectory couldn't be loaded, skip checking this trajectory
                                    if traj_full is None:

                                        skip_traj_check = True
                                        break


                                ### Do a rough trajectory solution and perform a quick quality control ###

                                # Init observation object using the new meteor observation
                                obs_new = self.initObservationsObject(met_obs, platepar, \
                                    ref_dt=jd2Date(traj_reduced.jdt_ref, dt_obj=True, \
                                        tzinfo=datetime.timezone.utc))
                                obs_new.station_code = met_obs.station_code
                                obs_new.mean_dt = met_obs.mean_dt

                                # Get an observation from the trajectory object with the maximum convergence
                                #   angle to the reference observations
                                obs_traj_best = None
                                qc_max = 0.0
                                for obs_tmp in traj_full.observations:

                                    # Compute the plane intersection between the new and one of trajectory
                                    #   observations
                                    pi = PlaneIntersection(obs_new, obs_tmp)

                                    # Take the observation with the maximum convergence angle
                                    if (obs_traj_best is None) or (pi.conv_angle > qc_max):
                                        qc_max = pi.conv_angle
                                        obs_traj_best = obs_tmp


                                # Do a quick trajectory solution and perform sanity checks
                                plane_intersection = self.quickTrajectorySolution(obs_traj_best, obs_new)
                                if plane_intersection is None:
                                    continue

                                ### ###

                                candidate_observations.append([obs_new, met_obs])


                            # Skip the candidate trajectory if it couldn't be loaded from disk
                            if skip_traj_check:
                                continue

                            # Skip if every passing candidate observation was already rejected for this
                            #   trajectory and no new observation joined the set
                            if candidate_observations and rejected_ids \
                                and all(met_obs.id in rejected_ids for _, met_obs in candidate_observations):
                                continue

                            # Check whether the trajectory can be rebuilt from raw observations, whose true
                            #   first detection may sit across a bin edge from the timing-shifted jdt_ref
                            can_rebuild = False
                            unpair_ids = []
                            if candidate_observations and hasattr(traj_reduced, 'obs_ids') \
                                and hasattr(traj_reduced, 'ign_obs_ids') \
                                and hasattr(traj_reduced, 'cand_id') and traj_reduced.cand_id is not None:
                                unpair_ids = traj_reduced.obs_ids + traj_reduced.ign_obs_ids
                                unusable = [x for x in unpair_ids if isinstance(x, int) or len(x) < 4]
                                can_rebuild = (len(unusable) == 0) and (len(unpair_ids) > 0)

                            # A trajectory whose rebuilt candidate would begin outside the part of the bin
                            #   this run keeps is left to the run which keeps it, using an edge margin before
                            #   reload so timing-shifted rebuilds are judged by their raw detection times
                            approx_beg = None
                            if candidate_observations:
                                approx_beg = min([jd2Date(traj_reduced.jdt_ref, dt_obj=True, \
                                    tzinfo=datetime.timezone.utc)] + [met_obs.reference_dt \
                                    for _, met_obs in candidate_observations])
                                check_beg = (own_beg - bin_margin) if can_rebuild else own_beg
                                check_end = (own_end + bin_margin) if can_rebuild else own_end
                                if not (check_beg <= approx_beg < check_end):
                                    log.info("Trajectory {:s} begins outside this run, leaving it".format( \
                                        str(traj_reduced.traj_id)))
                                    for _, met_obs in candidate_observations:
                                        met_obs.held_back = True
                                        met_obs.processed = True
                                    continue

                            # Hold back new observations of a trajectory currently in Monte Carlo for later
                            if candidate_observations and getattr(traj_reduced, 'being_processed', False):
                                log.info("Trajectory {:s} is being processed, holding back:".format( \
                                    str(traj_reduced.traj_id)))
                                for obs_new, met_obs in candidate_observations:
                                    log.info("  {:s}".format(str(obs_new.obs_id)))
                                    met_obs.held_back = True
                                    met_obs.processed = True
                                continue

                            # Rebuild solutions that carry observation IDs from their raw inputs so all
                            #   observations are paired equally, or augment legacy solutions below
                            if can_rebuild:
                                log.info('Potential new obs:')
                                for obs_new, _ in candidate_observations:
                                    log.info('  {}'.format(obs_new.obs_id))

                                log.info('  unpairing {}'.format(unpair_ids))
                                self.dh.observations_db.unpairObs(unpair_ids)

                                # A failed reload leaves no observations, so they are paired again below
                                try:
                                    tmp_processing_list, \
                                        tmp_dt_range = self.dh.dummyProcessingList(unpair_ids)
                                    new_unpaired = self.dh.loadUnpairedObservations(tmp_processing_list, \
                                        dt_range=tmp_dt_range, verbose=False)
                                except Exception as e:
                                    log.warning('  unable to reload the observations of {}: {}'.format( \
                                        traj_reduced.traj_id, e))
                                    new_unpaired = []

                                # Rebuild only if all observations used by the solution could be reloaded,
                                #   otherwise pair them again and extend the solution below
                                reloaded_ids = set(obs.id for obs in new_unpaired)
                                if not set(traj_reduced.obs_ids) <= reloaded_ids:
                                    log.info('  the observations of {} could not be reloaded, ' \
                                        'extending it instead'.format(traj_reduced.traj_id))
                                    self.dh.observations_db.addPairedObservations(unpair_ids, \
                                        [traj_reduced.jdt_ref]*len(unpair_ids))

                                else:

                                    # Normalize the reloaded observations as the others, so the candidate is
                                    #   kept by the bin of its first detection
                                    for obs in new_unpaired:
                                        normalizeObservationTimes(obs)

                                    # Re-check bin ownership using only the original trajectory's reloaded
                                    #   observations and the proposed additions
                                    orig_id_set = set(unpair_ids)
                                    reloaded_orig = [obs for obs in new_unpaired if obs.id in orig_id_set]
                                    rebuilt_beg = min(obs.reference_dt for obs in reloaded_orig \
                                        + [met_obs for _, met_obs in candidate_observations])
                                    if not (own_beg <= rebuilt_beg < own_end):
                                        log.info("Trajectory {:s} begins outside this run after " \
                                            "reload, leaving it".format(str(traj_reduced.traj_id)))
                                        self.dh.observations_db.addPairedObservations(unpair_ids, \
                                            [traj_reduced.jdt_ref]*len(unpair_ids))
                                        for _, met_obs in candidate_observations:
                                            met_obs.held_back = True
                                            met_obs.processed = True
                                        continue

                                    unpaired_observations.extend(reloaded_orig)

                                    # Defer removing the existing trajectory and candidate until a
                                    #   replacement is formed and solved, so a failure never loses it
                                    new_obs_ids = set(met_obs.id for _, met_obs in candidate_observations)
                                    pending_rebuilds.append({ \
                                        'traj_reduced': traj_reduced, \
                                        'unpair_ids': list(unpair_ids), \
                                        'old_active_ids': set(traj_reduced.obs_ids), \
                                        'old_all_ids': set(unpair_ids), \
                                        'new_obs_ids': new_obs_ids, \
                                        'replaced': False})
                                    continue

                            # Enforce strict bin ownership before falling back to in-place augmentation
                            if candidate_observations and (approx_beg is not None) \
                                and (not (own_beg <= approx_beg < own_end)):
                                log.info("Trajectory {:s} begins outside this run, leaving it".format( \
                                    str(traj_reduced.traj_id)))
                                for _, met_obs in candidate_observations:
                                    met_obs.held_back = True
                                    met_obs.processed = True
                                continue

                            # Okay, if we get to here, we have a legacy style trajectory without usable obs
                            #   ids so we have to check if we can augment the old solution

                            # Add any good new observations to the legacy trajectory and re-run the solution
                            if candidate_observations:

                                log.info("Recomputing trajectory with new observations:")

                                # Add new observations to the trajectory object
                                for obs_new, _ in candidate_observations:
                                    log.info('  {}'.format(obs_new.obs_id))
                                    traj_full.infillWithObs(obs_new)


                                # Re-run the trajectory fit passing orig_traj and matched_obs
                                traj_full.cand_id = cand_id
                                traj_reduced.cand_id = cand_id
                                augment_mcmode = MCMODE_PHASE1 | (self.dh.mc_mode & MCMODE_PHASE2)
                                self.last_solve_deferred = False
                                successful_traj_fit = self.solveTrajectory(traj_full, traj_full.mc_runs, \
                                    mcmode=augment_mcmode, matched_obs=candidate_observations, \
                                    orig_traj=traj_reduced, verbose=verbose)

                                # If the new trajectory solution succeeded, remove the now-paired
                                #   observations from the in memory list
                                if successful_traj_fit:

                                    log.info("Remove paired observations from the processing list...")
                                    for _, met_obs_temp in candidate_observations:
                                        unpaired_observations.remove(met_obs_temp)

                                # If a Monte Carlo run claimed the trajectory meanwhile, hold back the new
                                #   observations so they do not form a second trajectory of the same meteor
                                elif self.last_solve_deferred:
                                    log.info("Trajectory {:s} is being processed, holding back the new " \
                                        "observations".format(str(traj_reduced.traj_id)))
                                    for _, met_obs in candidate_observations:
                                        met_obs.held_back = True
                                        met_obs.processed = True

                                else:
                                    log.info("New trajectory solution failed, keeping the old trajectory...")

                                    # Remember the observations which failed to extend the trajectory, so the
                                    #   later passes try it again only with other observations
                                    self._addRejectedRebuildObs(traj_reduced, \
                                        [met_obs.id for _, met_obs in candidate_observations])

                        ### ###

                        # Keep unpaired observations sorted by reference time after reloading rebuilds
                        if pending_rebuilds:
                            unpaired_observations = sorted(unpaired_observations, \
                                key=lambda x: x.reference_dt)

                        log.info("")
                        log.info("-------------------------------------------------")
                        log.info("    2) PAIRING OBSERVATIONS INTO NEW TRAJECTORIES")
                        log.info("-------------------------------------------------")
                        log.info("")


                        # Index the observations by time, to compare each one only with those close in time
                        time_index = ObservationTimeIndex(unpaired_observations)

                        # Go through all unpaired and unprocessed meteor observations
                        for met_obs in unpaired_observations:

                            # Skip observations that were processed in the meantime
                            if met_obs.processed:
                                continue

                            if self.dh.checkIfObsPaired(met_obs.id, verbose=verbose):
                                continue

                            # Get station platepar
                            reference_platepar = self.dh.getPlatepar(met_obs)
                            obs1 = self.initObservationsObject(met_obs, reference_platepar)


                            # Keep a list of observations which matched the reference observation
                            matched_observations = []

                            # Find all meteors from other stations that are close in time to this meteor
                            plane_intersection_good = None
                            time_pairs = self.dh.findTimePairs(met_obs, time_index.near(met_obs.mean_dt, \
                                self.traj_constraints.max_toffset), self.traj_constraints.max_toffset)
                            for met_pair_candidate in time_pairs:

                                log.debug("")
                                log.debug("Processing pair:")
                                log.debug("{:s} and {:s}".format(met_obs.station_code, \
                                    met_pair_candidate.station_code))
                                log.debug("{:s} and {:s}".format(str(met_obs.reference_dt), \
                                    str(met_pair_candidate.reference_dt)))
                                log.debug("-----------------------")

                                ### Check station range and overlapping fields of view ###

                                # Get candidate station platepar
                                candidate_platepar = self.dh.getPlatepar(met_pair_candidate)

                                # Check if the stations are within range
                                if not self.stationRangeCheck(reference_platepar, candidate_platepar):
                                    continue

                                # Check the FOV overlap
                                if not self.checkFOVOverlap(reference_platepar, candidate_platepar):
                                    log.debug("Station FOV does not overlap: {:s} and {:s}".format( \
                                        met_obs.station_code, met_pair_candidate.station_code))
                                    continue

                                ### ###



                                ### Do a rough trajectory solution and perform a quick quality control ###

                                # Init observations
                                obs2 = self.initObservationsObject(met_pair_candidate, candidate_platepar, \
                                    ref_dt=met_obs.reference_dt)

                                # Do a quick trajectory solution and perform sanity checks
                                plane_intersection = self.quickTrajectorySolution(obs1, obs2)
                                if plane_intersection is None:
                                    continue

                                else:
                                    plane_intersection_good = plane_intersection

                                ### ###

                                matched_observations.append([obs2, met_pair_candidate, plane_intersection])



                            # If there are no matched observations, skip it
                            if len(matched_observations) == 0:

                                if len(time_pairs) > 0:
                                    log.debug("")
                                    log.debug(" --- NO MATCH ---")

                                continue

                            # Skip if there are not good plane intersections
                            if plane_intersection_good is None:
                                continue

                            # Add the first observation to matched observations
                            matched_observations.append([obs1, met_obs, plane_intersection_good])


                            # Mark observations as processed
                            for _, met_obs_temp, _ in matched_observations:
                                met_obs_temp.processed = True

                            # Store every candidate group, keeping failed ones for potential merging
                            log.info("")
                            ref_dt = min([met_obs.reference_dt for _, met_obs, _ in matched_observations])
                            log.info(" --- ADDING CANDIDATE at {} ---".format(ref_dt.isoformat()))
                            candidate_trajectories.append(matched_observations)

                        # Check for mergeable candidate combinations
                        merged_candidate_trajectories, \
                            num_obs_paired = self.mergeBrokenCandidates(candidate_trajectories)
                        candidate_trajectories = merged_candidate_trajectories

                        # Keep only the candidates which begin in this part of the bin, freeing observations
                        #   of out-of-bin candidates for the bin that owns them
                        owned_candidates = []
                        for traj_cand in candidate_trajectories:
                            if own_beg <= min(entry[1].reference_dt for entry in traj_cand) < own_end:
                                owned_candidates.append(traj_cand)
                            else:
                                for entry in traj_cand:
                                    entry[1].processed = False
                        candidate_trajectories = owned_candidates

                        # Reconcile merged candidates against deferred step 1b rebuilds
                        if pending_rebuilds:
                            filtered_candidates = []
                            for traj_cand in candidate_trajectories:
                                cand_obs_ids = set(entry[1].id for entry in traj_cand)
                                matched_rb = None
                                drop_cand = False

                                for rb in pending_rebuilds:
                                    # Drop a candidate that adds no new observations beyond the existing
                                    #   trajectory so it is not needlessly re-solved
                                    if cand_obs_ids <= rb['old_all_ids']:
                                        drop_cand = True
                                        break

                                    # A candidate containing all old active observations plus at least one new
                                    #   observation replaces the existing trajectory once solved
                                    if (rb['old_active_ids'] <= cand_obs_ids) \
                                        and bool(cand_obs_ids - rb['old_all_ids']):
                                        matched_rb = rb
                                        break

                                if drop_cand:
                                    continue

                                # A candidate holding only part of an existing trajectory gives those
                                #   observations back to it, as the trajectory is kept
                                if matched_rb is None:
                                    traj_cand = self.giveBackToRebuilds(traj_cand, pending_rebuilds)
                                    if len(set(entry[1].station_code for entry in traj_cand)) < 2:
                                        continue

                                # In candidate-only mode keep the existing trajectory until the simple
                                #   stage actually fits the replacement, dropping only candidates that
                                #   fail min_qc
                                if (mcmode == MCMODE_CANDS) and (matched_rb is not None):
                                    qc_max = np.degrees(max(entry[2].conv_angle for entry in traj_cand))
                                    if qc_max < self.traj_constraints.min_qc:
                                        continue
                                    matched_rb['queued'] = True

                                new_idx = len(filtered_candidates)
                                filtered_candidates.append(traj_cand)
                                if matched_rb is not None:
                                    cand_orig_rebuilds[new_idx] = matched_rb

                            candidate_trajectories = filtered_candidates

                            # In candidate-only mode the existing trajectory stays active until the
                            #   simple stage replaces it, so restore paired status now and record
                            #   rejected observations for rebuilds that formed no valid candidate
                            if mcmode == MCMODE_CANDS:
                                kept_cand_obs = set(entry[1].id for traj_cand in candidate_trajectories \
                                    for entry in traj_cand)
                                for rb in pending_rebuilds:
                                    old_tr = rb['traj_reduced']
                                    self.dh.observations_db.addPairedObservations(rb['unpair_ids'], \
                                        [old_tr.jdt_ref]*len(rb['unpair_ids']))
                                    if not rb.get('queued', False):
                                        rejected_new = [obs_id for obs_id in rb['new_obs_ids'] \
                                            if obs_id not in kept_cand_obs]
                                        self._addRejectedRebuildObs(old_tr, rejected_new)

                        num_obs_paired = sum(len(traj_cand) for traj_cand in candidate_trajectories)

                    log.info("-----------------------")
                    log.info('There are {} remaining unpaired observations in this bucket.'.format( \
                        total_unpaired - num_obs_paired))
                    log.info("-----------------------")

                    # In candidate mode we want to save the candidates to disk
                    if mcmode == MCMODE_CANDS:
                        log.info("-----------------------")
                        if bin_time_range:
                            log.info('5) SAVING {} CANDIDATES for {} to {}'.format( \
                                len(candidate_trajectories), str(bin_time_range[0]), str(bin_time_range[1])))
                        else:
                            log.info('5) SAVING {} CANDIDATES for {} to {}'.format( \
                                len(candidate_trajectories), str(bin_beg), str(bin_end)))
                        log.info("-----------------------")

                        # Save candidates, carrying any deferred step 1b rebuild metadata to step 7
                        try:
                            self.dh.saveCandidates(candidate_trajectories, verbose=verbose, \
                                cand_rebuilds=cand_orig_rebuilds)
                        except TypeError:
                            self.dh.saveCandidates(candidate_trajectories, verbose=verbose)

                        num_done += len(candidate_trajectories)
                        continue

                    else:
                        log.info("-----------------------")
                        log.info('5) PROCESSING {} CANDIDATES'.format(len(candidate_trajectories)))
                        log.info("-----------------------")

                # End of 'if mcmode & MCMODE_CANDS'
                ### ###
                else:
                    # Candidatemode is LOAD so load any available candidates for processing
                    traj_solved_count = 0
                    log.info("-----------------------")
                    log.info('6) LOADING CANDIDATES')
                    log.info("-----------------------")
                    candidate_trajectories = self.dh.loadCandidates(verbose=verbose)
                    loaded_rebuilds = getattr(self.dh, 'loaded_cand_rebuilds', {})
                    for idx_rb, rb_data in loaded_rebuilds.items():
                        rb_entry = dict(rb_data)
                        rb_entry['replaced'] = False
                        cand_orig_rebuilds[idx_rb] = rb_entry
                        pending_rebuilds.append(rb_entry)

                # End of 'self.candidatemode == CANDMODE_LOAD'
            # End of 'if mcmode != MCMODE_PHASE2'
            else:
                # Mcmode == MCMODE_PHASE2 so we need to load the phase1 solutions
                log.info("-----------------------")
                log.info('6) LOADING PHASE1 SOLUTIONS')
                log.info("-----------------------")
                candidate_trajectories = self.dh.phase1Trajectories

            # End of "if mcmode == MCMODE_PHASE2"

            # Avoid reprocessing candidates that were already processed
            num_traj = len(candidate_trajectories)

            log.info("")
            log.info("-----------------------")
            log.info('7) SOLVING {} TRAJECTORIES {}'.format(num_traj, mcmodestr))
            log.info("-----------------------")
            log.info("")

            # Fit the simple solutions in worker processes if there is a pool, without the Monte Carlo phase
            fit_pool = self.fit_pool if ((mcmode & MCMODE_PHASE1) and not (mcmode & MCMODE_PHASE2)) else None
            fit_jobs = []

            # Go through all candidate trajectories and compute the complete trajectory solution
            loaded_cand_files = getattr(self.dh, 'loaded_cand_files', {})
            cand_assignments = getattr(self.dh, 'loaded_cand_assignments', {})
            self.last_heartbeat = time.time()
            for cand_idx, matched_observations in enumerate(candidate_trajectories):

                matched_rebuild = cand_orig_rebuilds.get(cand_idx)
                cand_pickle_name = loaded_cand_files.get(cand_idx) if not (mcmode & MCMODE_CANDS) else None

                log.info("")
                log.info("-----------------------")
                if hasattr(matched_observations, 'cand_id'):
                    cand_id = matched_observations.cand_id
                else:
                    cand_id = self.dh.getCandidateId(matched_observations) if mcmode & MCMODE_PHASE1 else ""
                log.info('processing {} {} {}/{}'.format("candidate" if mcmode & MCMODE_PHASE1 else \
                    "trajectory", cand_id, cand_idx + 1, num_traj))

                # if mcmode is not 2, prepare to calculate the intersecting planes solutions
                if mcmode != MCMODE_PHASE2:
                    is_remote_child = getattr(self.dh, 'isRemoteChild', lambda: False)()
                    if is_remote_child and cand_pickle_name and hasattr(self.dh, 'isRemoteInputActive') \
                        and (not self.dh.isRemoteInputActive('candidates', cand_pickle_name)):
                        log.info("candidate {} was taken back by the parent, dropping".format( \
                            cand_pickle_name))
                        if hasattr(self.dh, 'discardCancelledInput'):
                            self.dh.discardCancelledInput('candidates', cand_pickle_name, cand_id=cand_id)
                        continue

                    # Find unique station counts
                    station_counts = np.unique([entry[1].station_code for entry in matched_observations], 
                        return_counts=True)

                    # If there are duplicates, choose the longest one
                    station_duplicates = np.where(station_counts[1] > 1)[0]
                    if len(station_duplicates):

                        # Go through all duplicates
                        for duplicate_station_id in station_counts[0][station_duplicates]:

                            # Find the longest observation of all from the given duplicate station
                            longest_entry = None
                            longest_count = 0
                            for entry in matched_observations:
                                _, met_obs, _ = entry

                                # Skip non-duplicate stations
                                if met_obs.station_code != duplicate_station_id:
                                    continue

                                if len(met_obs.data) > longest_count:
                                    longest_count = len(met_obs.data)
                                    longest_entry = entry

                            # Reject all other shorter entries
                            for _ in range(station_counts[1][station_duplicates][0] - 1):
                                for entry in matched_observations:
                                    _, met_obs, _ = entry

                                    # Skip non-duplicate stations
                                    if met_obs.station_code != duplicate_station_id:
                                        continue

                                    # Remove shorter duplicate entries
                                    if entry != longest_entry:
                                        log.info("Rejecting duplicate observation from: {:s}".format( \
                                            str(met_obs.station_code)))
                                        matched_observations.remove(entry)

                    ###


                    # Sort observations by station code
                    matched_observations = sorted(matched_observations, key=lambda x: str(x[1].station_code))

                    # NOTE: select up to max_stations best observations and mark the rest ignored
                    if len(matched_observations) > self.traj_constraints.max_stations:
                        log.info('Selecting best {} stations'.format(self.traj_constraints.max_stations))

                        # Mark surplus stations ignored so they stay in the dataset without being re-paired
                        matched_observations = pickBestStations(matched_observations, \
                            self.traj_constraints.max_stations)

                    # Print info about observations which are being solved
                    log.info("")
                    log.info("Observations and ignore flag:")
                    for obs, _, _ in matched_observations:
                        log.info('   {} - {}'.format(obs.obs_id, obs.ignore_station))



                    # Check if the maximum convergence angle is large enough
                    qc_max = np.degrees(max([entry[2].conv_angle for entry in matched_observations]))
                    if qc_max < self.traj_constraints.min_qc:
                        log.info("Max convergence angle too small: {:.1f} < {:.1f} deg".format(qc_max, \
                            self.traj_constraints.min_qc))

                        # Create a traj object to add to the failed database so we don't try to recompute
                        #   this one again
                        ref_dt = min([met_obs.reference_dt for _, met_obs, _ in matched_observations])
                        jdt_ref = datetime2JD(ref_dt)

                        failed_traj = self.initTrajectory(jdt_ref, 0, verbose=verbose)
                        for obs_temp, met_obs, _ in matched_observations:
                            failed_traj.infillWithObs(obs_temp)

                        failed_traj.obs_ids = [obs_temp.obs_id for obs_temp, _, _ in matched_observations]

                        t0 = min([obs.time_data[0] for obs in failed_traj.observations \
                            if (not obs.ignore_station) or (not np.all(obs.ignore_list))])
                        if t0 != 0.0:
                            failed_traj.jdt_ref = failed_traj.jdt_ref + t0/86400.0

                        failed_traj.cand_id = cand_id
                        log.info("Trajectory at {} skipped and added to fails!".format(ref_dt.isoformat()))
                        self.dh.addTrajectory(failed_traj, failed_traj.jdt_ref, verbose=verbose)
                        if cand_pickle_name is not None:
                            self.dh.markCandAsProcessed(cand_id, pickle_name=cand_pickle_name)
                        else:
                            self.dh.markCandAsProcessed(cand_id)
                        continue


                    ### Solve the trajectory ###

                    # Decide the number of MC runs to use depending on the convergence angle
                    if np.degrees(max([entry[2].conv_angle for entry in matched_observations])) < self.traj_constraints.low_qc_threshold:

                        mc_runs = self.traj_constraints.low_qc_mc_runs
                    else:
                        mc_runs = self.traj_constraints.error_mc_runs


                    ### ADJUST THE NUMBER OF MC RUNS FOR OPTIMAL USE OF CPU CORES ###

                    # Make sure that the number of MC runs is larger or equal to the number of processor cores
                    if mc_runs < self.traj_constraints.mc_cores:
                        mc_runs = int(self.traj_constraints.mc_cores)

                    # If the number of MC runs is not a multiple of CPU cores, increase it until it is
                    #   This will increase the number of MC runs while keeping the processing time the same
                    mc_runs = int(np.ceil( \
                        mc_runs/self.traj_constraints.mc_cores)*self.traj_constraints.mc_cores)

                    ### ###


                    # Init the solver with the observations of the candidate
                    traj = self.candidateTrajectory(matched_observations, mc_runs, verbose=verbose)


                    # If this trajectory already failed to be computed, don't try to recompute it again unless
                    #   new observations are added
                    if self.dh.checkTrajIfFailed(traj):
                        log.info("The same trajectory already failed to be computed in previous runs!")
                        if cand_pickle_name is not None:
                            self.dh.markCandAsProcessed(cand_id, pickle_name=cand_pickle_name)
                        else:
                            self.dh.markCandAsProcessed(cand_id)
                        continue

                    # Pass in matched_observations so they are marked paired if used, and orig_traj for a
                    #   deferred step 1b rebuild so the old trajectory is removed only on success
                    traj.cand_id = cand_id
                    if is_remote_child and (cand_idx in cand_assignments):
                        traj.assignment = cand_assignments[cand_idx]
                    traj_db = getattr(self.dh, 'trajectory_db', None)
                    orig_traj = None
                    if (matched_rebuild is not None) and (not is_remote_child):
                        old_tr = matched_rebuild['traj_reduced']
                        if (traj_db is not None) \
                            and (traj_db.getTrajStatus(old_tr.traj_id, \
                                traj_version=getTrajVersion(old_tr)) in (None, 0)):
                            matched_rebuild['replaced'] = True
                        elif (traj_db is not None) and hasattr(traj_db, 'isBeingProcessed') \
                            and traj_db.isBeingProcessed(old_tr.traj_id):
                            log.info("Deferring rebuild of {} because it is currently claimed".format( \
                                old_tr.traj_id))
                            matched_rebuild['deferred'] = True
                            cand_db = getattr(self.dh, 'candidate_db', None)
                            if (cand_db is not None) and (cand_id is not None):
                                cand_db.unmarkBeingProcessed(cand_id)
                            continue
                        else:
                            orig_traj = old_tr

                    cand_job = {'traj': traj, 'mc_runs': mc_runs, \
                        'matched_observations': matched_observations, 'orig_traj': orig_traj, \
                        'matched_rebuild': matched_rebuild, 'cand_id': cand_id, \
                        'cand_pickle_name': cand_pickle_name}

                    # Fit in a worker process, and publish the results in the order of the candidates below
                    if fit_pool is not None:
                        cand_job['fit'] = fit_pool.apply_async(fitTrajectoryInWorker, \
                            (self.fitSettings(), traj, mc_runs))
                        fit_jobs.append(cand_job)
                        continue

                    traj_solved_count += self.publishCandidate(cand_job, mcmode, verbose=verbose)

                    # End of if mcmode != MCMODE_PHASE2
                else:
                    # Mcmode is MCMODE_PHASE2 and so we have a list of trajectories that were solved in phase 1
                    # to prepare for monte-carlo solutions

                    traj = matched_observations
                    log.info("")
                    log.info("Solving the trajectory {}...".format(traj.traj_id))

                    # Decide the number of MC runs to use depending on the convergence angle
                    if np.degrees(max([entry.conv_angle for entry in matched_observations.intersection_list])) < self.traj_constraints.low_qc_threshold:

                        mc_runs = self.traj_constraints.low_qc_mc_runs
                    else:
                        mc_runs = self.traj_constraints.error_mc_runs

                    ### ADJUST THE NUMBER OF MC RUNS FOR OPTIMAL USE OF CPU CORES ###

                    # Make sure that the number of MC runs is larger or equal to the number of processor cores
                    if mc_runs < self.traj_constraints.mc_cores:
                        mc_runs = int(self.traj_constraints.mc_cores)

                    # If the number of MC runs is not a multiple of CPU cores, increase it until it is
                    #   This will increase the number of MC runs while keeping the processing time the same
                    mc_runs = int(np.ceil(mc_runs/self.traj_constraints.mc_cores)*self.traj_constraints.mc_cores)

                    # Pass in matched_observations here so that we can mark them unpaired if the solver fails
                    traj.cand_id = cand_id
                    is_remote_child = getattr(self.dh, 'isRemoteChild', lambda: False)()
                    in_name = getattr(traj, 'phase1_input_name', None)
                    mc_cancel_check = None
                    if is_remote_child and in_name and hasattr(self.dh, 'isRemoteInputActive'):
                        if not self.dh.isRemoteInputActive('phase1', in_name):
                            log.info("phase1 input {} was taken back by the parent, dropping".format( \
                                in_name))
                            if hasattr(self.dh, 'discardCancelledInput'):
                                self.dh.discardCancelledInput('phase1', in_name)
                            continue
                        mc_cancel_check = self._makeRemoteCancelCheck('phase1', in_name)

                    self.last_solve_deferred = False
                    solve_kwargs = {'mc_cancel_check': mc_cancel_check} if mc_cancel_check is not None else {}
                    result = self.solveTrajectory(traj, mc_runs, mcmode=mcmode, \
                        matched_obs=matched_observations, orig_traj=traj, verbose=verbose, **solve_kwargs)
                    if getattr(self, 'last_solve_cancelled', False):
                        if hasattr(self.dh, 'discardCancelledInput'):
                            self.dh.discardCancelledInput('phase1', in_name)
                        continue
                    if (not result) and getattr(self, 'last_solve_deferred', False):
                        traj_db = getattr(self.dh, 'trajectory_db', None)
                        if (not is_remote_child) and (traj_db is not None):
                            try:
                                traj_db.unmarkBeingProcessed(traj.traj_id, \
                                    traj_version=getTrajVersion(traj))
                            except Exception:
                                pass
                        continue
                    traj_solved_count += int(result)
                    self.dh.markTrajAsProcessed(traj)

                    # On a Monte Carlo child, upload each finished trajectory and its receipt immediately so
                    #   completed work is confirmed per item and the heartbeat stays fresh
                    if is_remote_child and hasattr(self.dh, 'uploadChildProgress'):
                        self.dh.uploadChildProgress(mcmode=mcmode, verbose=verbose)

            # Publish the solutions fitted in the worker processes, in the order of the candidates
            for cand_job in fit_jobs:
                fit_result, fit_log = cand_job['fit'].get()
                traj_solved_count += self.publishCandidate(cand_job, mcmode, fit_result=fit_result, \
                    fit_log=fit_log, verbose=verbose)

            # Restore paired status and record rejected observations for any step 1b rebuild that did not
            #   produce a replacement trajectory (skipping blacklisting when deferred by a live claim)
            if not getattr(self.dh, 'isRemoteChild', lambda: False)():
                traj_db = getattr(self.dh, 'trajectory_db', None)
                for rb in pending_rebuilds:
                    if not rb['replaced']:
                        old_tr = rb['traj_reduced']
                        if (traj_db is not None) \
                            and (traj_db.getTrajStatus(old_tr.traj_id, \
                                traj_version=getTrajVersion(old_tr)) in (None, 0)):
                            continue
                        if rb['unpair_ids']:
                            self.dh.observations_db.addPairedObservations(rb['unpair_ids'], \
                                [old_tr.jdt_ref]*len(rb['unpair_ids']))
                        if rb.get('deferred') or ((traj_db is not None) \
                            and hasattr(traj_db, 'isBeingProcessed') \
                            and traj_db.isBeingProcessed(old_tr.traj_id)):
                            continue
                        rejected_new = [obs_id for obs_id in rb['new_obs_ids'] \
                            if not self.dh.checkIfObsPaired(obs_id, verbose=verbose)]
                        self._addRejectedRebuildObs(old_tr, rejected_new)

            # Pair the long passes of the objects bound to the Earth among the observations left unpaired
            if (mcmode != MCMODE_PHASE2) and self.longPassesOn(mcmode):
                margin = datetime.timedelta(seconds=BIN_EDGE_MARGIN + LONG_PASS_MARGIN)
                self.pairLongPasses([met_obs for met_obs in unpaired_observations_all \
                    if own_beg - margin <= met_obs.reference_dt <= own_end + margin], own_beg, own_end, \
                    verbose=verbose)

            # end of "for matched_observations in candidate_trajectories"
            outcomes = [traj_solved_count]

            log.info('SOLVED {} TRAJECTORIES'.format(sum(outcomes)))

            log.info("")
            log.info("-----------------")
            log.info("SOLVING RUN DONE!")
            log.info("-----------------")

            num_done += sum(outcomes)

        return num_done
