""" Script which automatically pairs meteor observations from different RMS stations and computes
    trajectories. 
"""

from __future__ import print_function, division, absolute_import

import os
import pathlib
import posixpath
import errno
import re
import argparse
import hashlib
import json
import sqlite3
import copy
import datetime
import shutil
import time
import signal
import multiprocessing
import threading
import logging
import logging.handlers
import glob
import uuid
import pandas as pd
from dateutil.relativedelta import relativedelta
import numpy as np
import sys
import secrets

from wmpl.Trajectory.CorrelateIngest import IngestDatabase, loadNightFolder
from wmpl.Trajectory.CorrelateDB import ObservationsDatabase, TrajectoryDatabase, CandidateDatabase, \
    TrajectoryIDDatabase, ID_DB_NAME, getTrajVersion, splitTrajFilePath
from wmpl.Trajectory.CorrelateEngine import TrajectoryCorrelator, TrajectoryConstraints, getMcModeStr, \
    createFitPool, MCMODE_CANDS, MCMODE_PHASE1, MCMODE_PHASE2, MCMODE_ALL, MCMODE_BOTH, BIN_EDGE_MARGIN
from wmpl.Trajectory.GeocentricCorrelate import LONG_PASS_MARGIN, boundToEarth, geocentricRoot, \
    queueTrajectory
from wmpl.Trajectory.Trajectory import Trajectory, checkVInitPart
from wmpl.Utils.Math import generateDatetimeBins
from wmpl.Utils.OSTools import mkdirP, safeCopyOrMove, lockFile, unlockFile, lockFileProcess, \
    unlockFileProcess, fileNameTime, ProgressPrinter, writeTextAtomic, cleanOldFiles, gzipFiles, gzipNamer, \
    gzipRotator, storedPath, localPath, isDirChecked, isFileChecked, dirChangeStamp, exitWorkerOnSignal, \
    replaceDir
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.TrajConversions import datetime2JD, jd2Date
from wmpl.Utils.remoteDataHandling import RemoteDataHandler, UPLOAD_COMPLETE_MARKER, HEARTBEAT_FILE, \
    MAX_REMOTE_CHILD_CAPACITY, makeDispatchedPhase1Name, extractPhase1TrajId, extractPhase1Token, \
    stripDispatchedPhase1Name, makeDispatchedCandName, stripDispatchToken

### CONSTANTS ###

# Name of the output trajectory directory
OUTPUT_TRAJ_DIR = "trajectories"

# Beginning of the names of the hidden folders in which the solutions are written before they are published
STAGING_DIR_PREFIX = ".publishing_"

# Age after which a hidden folder that is not in the journal is deleted (s)
STAGING_MAX_AGE = 86400

# Folder of a solution relative to the output directory
SOLUTION_DIR_PATTERN = OUTPUT_TRAJ_DIR + r'/\d{4}/\d{6}/\d{8}/[^/.][^/]*'

# Fields of the entries in the journal for every kind of change
PUBLICATION_FIELDS = ('mc_mode', 'traj_id', 'traj_version', 'jdt_ref', 'traj_file_path', 'staging_name', \
    'complete', 'monte_carlo', 'queue_input', 'replaced', 'obs_ids')
JOURNAL_FIELDS = {'solution': PUBLICATION_FIELDS, 'geocentric': PUBLICATION_FIELDS, \
    'removal': ('mc_mode', 'traj_id', 'traj_version', 'obs_ids', 'only_active', 'traj_file_path'), \
    'import': ('mc_mode', 'traj_id', 'traj_version', 'phase_1_only', 'claim_path', 'old_dir', \
    'traj_file_path')}

# How often a complete solution is moved into its place if the system refuses it, and the time between (s)
INSTALL_TRIES = 10
INSTALL_WAIT = 0.5

# Name of json file with the list of processed directories
JSON_DB_NAME = "processed_trajectories.json"

# Auto run frequency (hours)
AUTO_RUN_FREQUENCY = 6

# Shortest time between two purges of a processed data folder by one process (s)
PURGE_INTERVAL = 86400

# Shortest time between two matches of a day folder of trajectories to the database by its folder listing,
#   and by checking every trajectory file (s)
DISK_SYNC_INTERVAL = 86400
DISK_SYNC_EXACT_INTERVAL = 7*86400

# Shortest time between two searches for solutions missing from the Monte Carlo queue by one process (s)
REQUEUE_INTERVAL = 3*3600

# File in the database folder listing the retirements of quarantined imports to try again
DEFERRED_RETIRE_FILE = 'deferred_retirements.json'

# Logs are deleted at startup when they were last written longer ago than this, and rotated logs are
#   compressed after a day (days)
LOG_KEEP_DAYS = 7

# Time a new correlator waits for the previous one running the same stage on the database to exit (s)
STAGE_LOCK_WAIT = 120.0

### ###

log = logging.getLogger("wmpl_logger")

# Time of the last purge of each processed data folder by this process
last_purge_times = {}

# Night folders of each station listed by this process with the stamp of the station directory, so a
#   station is listed again only when its directory changes
station_listings = {}

# Time of the last search for solutions missing from the Monte Carlo queue by this process
last_requeue_times = {}


class TrajectoryReduced(object):
    def __init__(self, traj_file_path, json_dict=None, traj_obj=None):
        """ Reduced representation of the Trajectory object which helps to save memory. 

        Arguments:
            traj_file_path: [str] Full path to the trajectory object.

        Keyword arguments:
            json_dict: [dict] Load values from a dictionary instead of a traj pickle file. None by default,
                in which case a traj pickle file will be loaded.
            traj_obj: [Trajectory instance] Load values from a full Trajectory object, instead from the disk.
                None by default.
        """

        # Load values from a JSON pickle file
        if json_dict is None:

            if traj_obj is None:

                # Full path to the trajectory object (saved to it can be loaded later if needed)
                self.traj_file_path = traj_file_path

                # Load the trajectory object
                try:
                    traj = loadPickle(*os.path.split(traj_file_path))
                except EOFError:
                    log.info("Pickle file could not be loaded: " + traj_file_path)
                    return None

                except FileNotFoundError:
                    log.info("Pickle file not found: " + traj_file_path)
                    return None

                except Exception:
                    log.info("Pickle file could not be loaded: " + traj_file_path)
                    return None

            else:

                # Load values from a given trajectory object
                traj = traj_obj
                self.traj_file_path = os.path.join(traj.output_dir, traj.file_name + "_trajectory.pickle")

            # Reference Julian date (beginning of the meteor)
            self.jdt_ref = traj.jdt_ref

            # ECI coordinates of the state vector computed through minimization
            if traj.state_vect_mini is None:
                self.state_vect_mini = None
            else:
                self.state_vect_mini = traj.state_vect_mini.tolist()

            # Apparent radiant vector computed through minimization
            if traj.radiant_eci_mini is None:
                self.radiant_eci_mini = None
            else:
                self.radiant_eci_mini = traj.radiant_eci_mini.tolist()

            # Initial and average velocity
            self.v_init = traj.v_init
            self.v_avg = traj.v_avg

            # Coordinates of the first point (observed)
            self.rbeg_lat = traj.rbeg_lat
            self.rbeg_lon = traj.rbeg_lon
            self.rbeg_ele = traj.rbeg_ele
            self.rbeg_jd = traj.rbeg_jd

            # Coordinates of the last point (observed)
            self.rend_lat = traj.rend_lat
            self.rend_lon = traj.rend_lon
            self.rend_ele = traj.rend_ele
            self.rend_jd = traj.rend_jd

            # Save the gravity factor
            self.gravity_factor = traj.gravity_factor

            # Save the vertical velocity v0z
            self.v0z = traj.v0z

            # Stations participating in the solution
            self.participating_stations = sorted([obs.station_id for obs in traj.observations 
                if obs.ignore_station is False])

            # Ignored stations
            self.ignored_stations = sorted([obs.station_id for obs in traj.observations 
                if obs.ignore_station is True])

            if hasattr(traj, 'phase_1_only'):
                self.phase_1_only = traj.phase_1_only
            else:
                self.phase_1_only = False

            if hasattr(traj, 'traj_id'):
                self.traj_id = traj.traj_id

            # Number of the solution with this ID, which is 1 for the solutions from before the versions
            self.traj_version = getTrajVersion(traj)

            self.obs_ids = None
            if hasattr(traj, 'obs_ids'):
                self.obs_ids = traj.obs_ids
            self.ign_obs_ids = None
            if hasattr(traj, 'ign_obs_ids'):
                self.ign_obs_ids = traj.ign_obs_ids
            self.cand_id = None
            if hasattr(traj, 'cand_id'):
                self.cand_id = traj.cand_id

        # Load values from a dictionary
        else:
            if 'obs_ids' not in json_dict.keys():
                json_dict['obs_ids'] = None
            if 'ign_obs_ids' not in json_dict.keys():
                json_dict['ign_obs_ids'] = None
            if 'cand_id' not in json_dict.keys():
                json_dict['cand_id'] = None
            if json_dict.get('traj_version') is None:
                json_dict['traj_version'] = 1
            self.__dict__ = json_dict


class DatabaseJSON(object):
    def __init__(self, db_file_path, verbose=False):

        self.db_file_path = db_file_path

        # List of paired observations as a part of a trajectory (keys are station codes, values are unique 
        #   observation IDs)
        self.paired_obs = {}

        # List of processed trajectories (keys are trajectory reference julian dates, values are \
        #   TrajectoryReduced objects)
        self.trajectories = {}

        # List of failed trajectories (keys are trajectory reference julian dates, values are \
        #   TrajectoryReduced objects)
        self.failed_trajectories = {}

        # Load the database from a JSON file
        self.load_ok = self.load(verbose=verbose)



    def load(self, verbose=False):
        """ Load the database from a JSON file, or from its backup if the file is damaged.

        Keyword arguments:
            verbose: [bool] Verbose logging. False by default.

        Return:
            [bool] True if the file or its backup was loaded, False otherwise.
        """

        # location of last backup of the database, in case we need to use it
        db_bak_file_path = self.db_file_path + ".bak"

        if os.path.exists(self.db_file_path):
            db_file_path_saved = self.db_file_path

            # Load the value from the database
            # if there's a problem with the file, try using the last backup
            db_is_ok = False
            try:
                self.__dict__ = json.load(open(self.db_file_path))
                db_is_ok = True

            except Exception:
                db_is_ok = False
                log.warning('trajectory database damaged, trying backup')

                try:
                    if os.path.exists(db_bak_file_path):
                        self.__dict__ = json.load(open(db_bak_file_path))
                        db_is_ok = True

                except Exception:
                    log.warning('unable to find a usable trajectory database')
                    db_is_ok = False

            # Overwrite the database path with the saved one
            self.db_file_path = db_file_path_saved

            # If the trajectories attribute is not present, then the database has been converted to sqlite
            if db_is_ok and hasattr(self, 'trajectories'):
                # Convert trajectories from JSON to TrajectoryReduced objects
                for traj_dict_str in ["trajectories", "failed_trajectories"]:
                    traj_dict = getattr(self, traj_dict_str)
                    trajectories_obj_dict = {}
                    for traj_json in traj_dict:
                        traj_reduced_tmp = TrajectoryReduced(None, json_dict=traj_dict[traj_json])
                        trajectories_obj_dict[traj_reduced_tmp.jdt_ref] = traj_reduced_tmp

                    # Set the trajectory dictionary
                    setattr(self, traj_dict_str, trajectories_obj_dict)

        else:
            db_is_ok = False

        # do this here because the object dict is overwritten during the load operation above
        self.verbose = verbose

        return db_is_ok


class MeteorPointRMS(object):
    def __init__(self, frame, time_rel, x, y, ra, dec, azim, alt, mag):
        """ Container for individual meteor picks. """

        # Frame number since the beginning of the FF file
        self.frame = frame
        
        # Relative time
        self.time_rel = time_rel

        # Image coordinates
        self.x = x
        self.y = y
        
        # Equatorial coordinates (J2000, deg)
        self.ra = ra
        self.dec = dec

        # Horizontal coordinates (J2000, deg), azim is +E of due N
        self.azim = azim
        self.alt = alt

        self.intensity_sum = None

        self.mag = mag


class MeteorObsRMS(object):
    def __init__(self, station_code, reference_dt, platepar, data, rel_proc_path, ff_name=None):
        """ Container for meteor observations with the interface compatible with the trajectory correlator
            interface. 

            Arguments:
                station_code: [str] RMS station code.
                reference_dt: [datetime] Datetime when the relative time is t = 0.
                platepar: [Platepar object] RMS calibration plate for the given observations.
                data: [list] A list of MeteorPointRMS objects.
                rel_proc_path: [str] Path to the folder with the nighly observations for this meteor.

            Keyword arguments:
                ff_name: [str] Name of the FF file(s) which contains the meteor.
        """

        self.station_code = station_code

        self.reference_dt = reference_dt
        self.platepar = platepar
        self.data = data

        # Path to the directory with data
        self.rel_proc_path = rel_proc_path

        self.ff_name = ff_name

        # Internal flags to control the processing flow
        # NOTE: The processed flag should always be set to False for every observation when the program starts
        self.processed = False 

        # Mean datetime of the observation
        self.mean_dt = self.reference_dt + datetime.timedelta(seconds=np.mean([entry.time_rel 
            for entry in self.data]))

        
        ### Estimate if the meteor begins and ends inside the FOV ###

        self.fov_beg = False
        self.fov_end = False

        half_index = len(data)//2


        # Find angular velocity at the beginning per every axis
        dxdf_beg = (self.data[half_index].x - self.data[0].x)/(self.data[half_index].frame 
            - self.data[0].frame)
        dydf_beg = (self.data[half_index].y - self.data[0].y)/(self.data[half_index].frame 
            - self.data[0].frame)

        # Compute locations of centroids 2 frames before the beginning
        x_pre_begin = self.data[0].x - 2*dxdf_beg
        y_pre_begin = self.data[0].y - 2*dydf_beg

        # If the predicted point is inside the FOV, mark it as such
        if (x_pre_begin > 0) and (x_pre_begin <= self.platepar.X_res) and (y_pre_begin > 0) \
                and (y_pre_begin < self.platepar.Y_res):

            self.fov_beg = True

        # If the starting point is not inside the FOV, exclude the first point
        else:
            self.data = self.data[1:]

            # Recompute the halfway point
            half_index = len(self.data)//2


        # If there is no data or the length is too short, skip the observation
        if (len(self.data) == 0) or (len(self.data) < half_index):
            self.bad_data = True
            return None
            
        else:
            self.bad_data = False


        # Find angular velocity at the ending per every axis
        dxdf_end = (self.data[-1].x - self.data[half_index].x)/(self.data[-1].frame 
            - self.data[half_index].frame)
        dydf_end = (self.data[-1].y - self.data[half_index].y)/(self.data[-1].frame 
            - self.data[half_index].frame)

        # Compute locations of centroids 2 frames after the end
        x_post_end = self.data[-1].x + 2*dxdf_end
        y_post_end = self.data[-1].y + 2*dydf_end

        # If the predicted point is inside the FOV, mark it as such
        if (x_post_end > 0) and (x_post_end <= self.platepar.X_res) and (y_post_end > 0) \
                and (y_post_end <= self.platepar.Y_res):
            
            self.fov_end = True

        # If the ending point is not inside fully inside the FOV, exclude it
        else:
            self.data = self.data[:-1]

        ### ###


        # Generate a unique observation ID, the format is: STATIONID_YYYYMMDD-HHMMSS.us_CHECKSUM
        #  where CHECKSUM is the last four digits of the sum of all observation image X coordinates
        checksum = int(np.sum([entry.x for entry in self.data]) % 10000)
        self.id = "{:s}_{:s}_{:04d}".format(self.station_code, self.mean_dt.strftime("%Y%m%d-%H%M%S.%f"), 
            checksum)
        self.obs_id = self.id



class PlateparDummy:
    def __init__(self, **entries):
        """ This class takes a platepar dictionary and converts it into an object. """

        self.__dict__.update(entries)



def resolveRemoteCfgPath(dir_path, db_dir=None, remote_cfg=None):
    """ Resolve the path to wmpl_remote.cfg from an explicit path, the data source directory, or db_dir.

    Arguments:
        dir_path: [str] Root data source directory passed to the correlator.

    Keyword arguments:
        db_dir: [str] Database directory checked as a backwards-compatible fallback if wmpl_remote.cfg is
            not present in dir_path. None by default.
        remote_cfg: [str] Explicit file or directory path passed via --remotecfg, or None to use the
            default lookup order. None by default.

    Return:
        [str] Resolved path to the remote configuration file.
    """

    if remote_cfg:
        if os.path.isdir(remote_cfg):
            return os.path.join(remote_cfg, 'wmpl_remote.cfg')
        return remote_cfg

    if dir_path:
        data_cfg = os.path.join(dir_path, 'wmpl_remote.cfg')
        if os.path.isfile(data_cfg):
            return data_cfg

    if db_dir:
        db_cfg = os.path.join(db_dir, 'wmpl_remote.cfg')
        if os.path.isfile(db_cfg):
            return db_cfg

    return os.path.join(dir_path or db_dir or '.', 'wmpl_remote.cfg')



class RMSDataHandle(object):
    def __init__(self, dir_path, dt_range=None, db_dir=None, output_dir=None, mcmode=MCMODE_ALL, \
            max_trajs=1000, verbose=False, archivemonths=0, auto=False, max_toffset=10, clear_flags=False, \
            remote_cfg_path=None, ingest_cache=False, geocentric_dir=None):
        """ Handles data interfacing between the trajectory correlator and RMS data files on disk. 
    
        Arguments:
            dir_path: [str] Path to the directory with data files. 

        Keyword arguments:
            dt_range: [list of datetimes] A range of datetimes between which the existing trajectories will be
                loaded.
            db_dir: [str] Path to the directory with the database file. None by default, in which case the
                database file will be loaded from the dir_path.
            output_dir: [str] Path to the directory where the output files will be saved. None by default, in
                which case the output files will be saved in the dir_path.
            mcmode: [int] the operation mode, candidates, phase1 simple solns, mc phase or a combination
            max_trajs: [int] maximum number of phase1 trajectories to load at a time when adding uncertainties. Improves throughput.
            verbose: [bool] print out additional debug
            archivemonths: [int] how much data to keep online or to purge/archive
            auto: [bool] not used
            max_toffset: [float] Timing offset for potential matched observations (s). 10 by default.
            clear_flags: [bool] Clear the 'being processed' flags left by a crashed run, before any work is
                loaded. False by default.
            remote_cfg_path: [str] Path to the remote processing configuration. None by default.
            ingest_cache: [bool] Keep the observations of the night folders in a local cache, so each folder is
                read from the data disk again only when it changes. False by default.
            geocentric_dir: [str] Root folder of the geocentric pipeline, into whose queue the solutions bound
                to the Earth go instead of the trajectories. None by default, in which case they are not
                routed.
        """

        self.mc_mode = mcmode
        self.geocentric_dir = geocentric_dir

        self.auto_mode = auto
        self.clear_flags = clear_flags
        self.remote_cfg_path = remote_cfg_path
        self.last_dispatch_node = None

        # Child nodes warned about in this pass because their code is not accepted
        self.outdated_nodes_warned = set()

        # Names of the import claims made by the running import pass
        self.import_claims_in_flight = set()

        # Journal entry of the solution which is being published, as (entry_id, entry)
        self.publication = None

        # The recovery was skipped as the trajectories are not reachable, which is logged once
        self.recovery_skipped = False

        # Connection to the child nodes, opened once the databases are open
        self.remote_data_handler = None

        # Max diff between observations - used when loading observations to make sure we don't miss any
        #   towards the end of the time bucket
        self.max_toffset = max_toffset

        self.dir_path = dir_path

        # Ensure the data directory exists so later operations do not fail on a fresh workspace
        mkdirP(dir_path)

        self.dt_range = dt_range

        log.info("Using directory: " + self.dir_path)


        # Set the database directory
        if db_dir is None:
            db_dir = self.dir_path
        self.db_dir = db_dir

        # Create the database directory if it doesn't exist
        mkdirP(self.db_dir)


        # Set the output directory
        if output_dir is None:
            output_dir = self.dir_path
        self.output_dir = output_dir

        # Create the output directory if it doesn't exist
        mkdirP(self.output_dir)

        if dt_range is None or dt_range[0] == datetime.datetime(2000, 1, 1, 0, 0, \
            0).replace(tzinfo=datetime.timezone.utc):
            daysback = 21
        else:
            daysback = (datetime.datetime.now(datetime.timezone.utc) - dt_range[0]).days + 1

        # Candidate directory, if running in create or load cands modes
        self.candidate_dir = os.path.join(self.output_dir, 'candidates')
        mkdirP(os.path.join(self.candidate_dir, 'processed'))

        # Phase 1 trajectory pickle directory needed to reload previous results when running phase2
        self.phase1_dir = os.path.join(self.output_dir, 'phase1')
        mkdirP(os.path.join(self.phase1_dir, 'processed'))

        # Clear down candidates older than daysback days to save space
        num_removed_cands = self.purgeProcessedData(os.path.join(self.candidate_dir, 'processed'), \
            days_back=daysback, verbose=verbose)
        log.info('removed {} processed candidates'.format(num_removed_cands))

        # Clear down phase1 older than 2x daysback days to save space
        num_removed_ph1 = self.purgeProcessedData(os.path.join(self.phase1_dir, 'processed'), \
            days_back=daysback*2, verbose=verbose)
        log.info('removed {} processed phase1'.format(num_removed_ph1))

        # Recover any partial phase1 files left by an interrupted run
        self.cleanupPartialProcessing()

        self.verbose = verbose

        ############################

        # Load database of processed folders
        database_path = os.path.join(self.db_dir, JSON_DB_NAME)

        # Create an empty processing list
        self.processing_list = []

        # Maximum number of candidates or trajectories to load per pass
        self.max_trajs = max_trajs

        log.info("")

        # Open the candidate database first, as importing the uploads of remote nodes uses it
        self.candidate_db = None
        if mcmode & MCMODE_CANDS or mcmode & MCMODE_PHASE1:
            # The stages which consume candidates keep at least the requested lookback, and any queued
            #   candidate files on disk are protected from automatic retention purging
            daystokeep = daysback if mcmode == MCMODE_CANDS else max(999, daysback)
            queued_cand_ids = set()
            if os.path.isdir(self.candidate_dir):
                try:
                    for fname in os.listdir(self.candidate_dir):
                        if fname.endswith('.pickle'):
                            queued_cand_ids.add(os.path.splitext(stripDispatchToken(fname))[0])
                except OSError:
                    pass
            self.candidate_db = CandidateDatabase(db_dir, keep=daystokeep, keep_ids=queued_cand_ids)

            # Clear the flags left by a crashed run, so its candidates are picked up again
            if clear_flags and (mcmode & MCMODE_PHASE1) and not (mcmode & MCMODE_CANDS):
                self.candidate_db.clearProcessingFlag()

        # Open the local cache of the observations, used by the stage which reads the night folders, and
        #   remove the nights older than any lookback
        self.ingest_db = None
        self.ingest_pass_start = time.time()
        if ingest_cache and (mcmode & MCMODE_CANDS):
            self.ingest_db = IngestDatabase(db_dir)
            self.ingest_db.purgeOlderThan(datetime2JD(datetime.datetime.now(datetime.timezone.utc) \
                - datetime.timedelta(days=max(21, daysback + 3))))

        if mcmode != MCMODE_PHASE2:

            # Convert the legacy JSON database if the migration has not finished yet, marking it in progress
            #   first so an interrupted conversion is run again on the next start
            migrate_json = self.sqliteDatabasesEmpty(db_dir) and os.path.isfile(database_path)
            self.observations_db = ObservationsDatabase(db_dir)
            self.old_db = None
            if migrate_json:
                self.observations_db.setMigrationState('in_progress')
                log.info("Loading old JSON database: {:s}".format(database_path))
                self.old_db = DatabaseJSON(database_path, verbose=self.verbose)

                # Stop if the JSON database cannot be read, as solving without it would duplicate every
                #   trajectory in the lookback window
                if not self.old_db.load_ok:
                    log.error("The JSON database {:s} could not be loaded, fix or remove it and " \
                        "restart".format(database_path))
                    raise RuntimeError("unable to load the JSON database {:s}".format(database_path))

            if hasattr(self.old_db, 'paired_obs'):
                # Copy any legacy paired obs data into sqlite
                self.observations_db.copyObsJsonRecords(self.old_db.paired_obs, dt_range)

            self.trajectory_db = TrajectoryDatabase(db_dir)
            if hasattr(self.old_db, 'failed_trajectories'):
                # Copy any legacy failed traj data into sqlite, so we avoid recomputing them
                self.trajectory_db.copyTrajJsonRecords(self.old_db.failed_trajectories, dt_range, failed=True)

            if self.old_db:
                self.observations_db.setMigrationState('done')
                del self.old_db

            # Finish or undo what a stopped process left open
            self.recoverAtStart()


            if mcmode & MCMODE_CANDS:
                # Archive old records only in candidate mode to avoid conflicts across lookback windows
                self.archiveOldRecords(older_than=archivemonths)

                # Load the list of stations
                station_list = self.loadStations()

                # Find unprocessed meteor files
                log.info("")
                log.info("Finding unprocessed data...")
                self.processing_list = self.findUnprocessedFolders(station_list)
                log.info("   ... done!")

            # In phase 1, initialise and collect data second as we load candidates dynamically
            self.initialiseRemoteDataHandling()

            # Release the remote claims whose receipt is installed
            self.releaseClaimsOfInstalledReceipts()

        else:
            # In phase 2, initialise and collect data first as we need the phase1 traj on disk already
            self.trajectory_db = TrajectoryDatabase(db_dir)
            self.observations_db = None

            # Finish or undo what a stopped process left open, before its inputs are loaded again
            self.recoverAtStart()

            # Clear the flags left by a crashed run before loading the phase1 trajectories, so their work is
            #   picked up again
            if clear_flags and (mcmode == MCMODE_PHASE2):
                self.trajectory_db.clearProcessingFlag()

            self.initialiseRemoteDataHandling()

            # Release the remote claims whose receipt is installed
            self.releaseClaimsOfInstalledReceipts()

            dt_beg, dt_end = self.loadPhase1Trajectories()
            self.processing_list = None
            self.dt_range = [dt_beg, dt_end]


        ### Define country groups to speed up the processing ###

        north_america_group = ["CA", "US", "MX"]

        south_america_group = ["AR", "BO", "BR", "CL", "CO", "EC", "FK", "GF", "GY", "GY", "PY", "PE", "SR", 
            "UY", "VE"]

        europe_group = ["AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", 
            "IT", "LV", "LT", "LU", "MT", "NL", "PO", "PT", "RO", "SK", "SI", "ES", "SE", "AL", "AD", "AM", 
            "BY", "BA", "FO", "GE", "GI", "IM", "XK", "LI", "MK", "MD", "MC", "ME", "NO", "RU", "SM", "RS", 
            "CH", "TR", "UA", "UK", "VA"]

        new_zealand_group = ["NZ"]

        australia_group = ["AU"]


        self.country_groups = [north_america_group, south_america_group, europe_group, new_zealand_group, \
            australia_group]

        ### ###



    def checkRemoteDataMode(self):
        remote_cfg = resolveRemoteCfgPath(getattr(self, 'dir_path', None), \
            db_dir=getattr(self, 'db_dir', None), remote_cfg=getattr(self, 'remote_cfg_path', None))
        if os.path.isfile(remote_cfg):
            self.remote_data_handler = RemoteDataHandler(remote_cfg)
            if not self.remote_data_handler.initialised:
                self.remote_data_handler = None
                return 'none'
            return self.remote_data_handler.mode
        else:
            return 'none'



    def initialiseRemoteDataHandling(self):
        """ Initialise the remote data handling if a wmpl_remote.cfg file is found. A child node must run
            only the simple (1) or the Monte Carlo (2) stage, because a child uploads and then deletes its
            local results and purges its databases.
        """

        remote_cfg = resolveRemoteCfgPath(getattr(self, 'dir_path', None), \
            db_dir=getattr(self, 'db_dir', None), remote_cfg=getattr(self, 'remote_cfg_path', None))
        if os.path.isfile(remote_cfg):
            log.info("remote data management requested, initialising from {:s}".format(remote_cfg))
            self.remote_data_handler = RemoteDataHandler(remote_cfg)
            if not self.remote_data_handler.initialised:
                self.remote_data_handler = None
                return

            # Refuse to run as a child in a stage that keeps its results locally
            if (self.remote_data_handler.mode == 'child') \
                and (getattr(self, 'mc_mode', None) not in (MCMODE_PHASE1, MCMODE_PHASE2)):
                log.error("{:s} sets child mode, which needs --mcmode 1 or 2, remote data handling is " \
                    "disabled".format(remote_cfg))
                self.remote_data_handler = None
                return

            if self.remote_data_handler.mode == 'child':
                # Clear the stop flag only on startup, so an operator-created stop file holds a running child
                if getattr(self, 'clear_flags', False):
                    self.remote_data_handler.clearStopFlag()
                status = self.getRemoteData(verbose=False)
            else:
                status = self.moveUploadedData(verbose=False)
            if not status:
                log.info('no remote data yet')
        else:
            self.remote_data_handler = None



    def purgeProcessedData(self, dir_path, days_back=14, verbose=False):
        """ Purge processed candidate or phase1 data older than the given number of days. Each folder is
            purged at most once in PURGE_INTERVAL seconds by one process.

        Arguments:
            dir_path: [str] Folder with the processed data.

        Keyword arguments:
            days_back: [int] Age of the oldest data which is kept (days). 14 by default.
            verbose: [bool] Log every removed file. False by default.

        Return:
            num_removed: [int] Number of removed files.
        """

        # Skip the purge if this process purged the folder recently, as it reads the whole folder on the
        #   network disk
        now = time.time()
        if now - last_purge_times.get(dir_path, 0) < PURGE_INTERVAL:
            return 0
        last_purge_times[dir_path] = now

        refdt = now - days_back*86400
        num_removed = 0
        log.info('purging processed data from {} thats older than {} days'.format(dir_path, days_back))

        file_names = glob.glob(os.path.join(dir_path, '*.pickle*'))
        progress = ProgressPrinter("  Purging", total=len(file_names), unit="files")
        for file_name in file_names:
            progress.update()
            try:

                # A file is written after the time in its name, so a file named after the cutoff is kept
                #   without reading its file time from the disk
                name_dt = fileNameTime(os.path.basename(file_name))
                if (name_dt is not None) and (name_dt >= refdt):
                    continue

                # Remove the file if it was written before the cutoff, which keeps a recently written file
                #   of an old meteor, e.g. a receipt still waiting to be uploaded
                if os.stat(file_name).st_mtime < refdt:
                    if verbose:
                        log.info('removing {}'.format(file_name))
                    os.remove(file_name)
                    num_removed += 1
            except FileNotFoundError:
                log.warning("File disappeared: {}".format(file_name))
                continue
            except Exception as e:
                log.error("Error removing file {}: {}".format(file_name, e))
        progress.finish()

        return num_removed



    def cleanupPartialProcessing(self):
        log.info('checking for partially-processed phase1 files')
        i = 0
        for file_name in glob.glob(os.path.join(self.phase1_dir, '*.pickle_processing')):
            new_name = file_name.replace('_processing', "")
            if os.path.isfile(new_name):
                try:
                    os.remove(file_name)
                    i += 1
                except FileNotFoundError:
                    log.warning("Unable to remove partially-processed file: {}".format(file_name))
                    continue
                except Exception as e:
                    log.error("Unknown error removing partially-processed file: {}: {}".format(file_name, e))
            else:
                try:
                    os.replace(file_name, new_name)
                    i += 1
                except FileNotFoundError:
                    log.warning("Unable to rename partially-processed file: {}".format(file_name))
                    continue
                except Exception as e:
                    log.error("Unknown error renaming partially-processed file: {}: {}".format(file_name, e))
        log.info('updated {} partially-processed files'.format(i))
        return



    def archiveOldRecords(self, older_than=0):
        """ Archive or purge old records to keep the database size bounded.

        Keyword arguments:
            older_than: [int] Number of months to keep; 0 purges records older than 21 days without
                archiving. 0 by default.
        """


        if older_than != 0:
            archdate = datetime.datetime.now(datetime.timezone.utc) - relativedelta(months=older_than)
            if self.dt_range:
                archdate = min(archdate, self.dt_range[0] - datetime.timedelta(days=2))
            arch_prefix = archdate.strftime("%Y%m")
        else:
            archdate = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=21)

            # Keep the day before the window, as its folders are loaded with the window
            if self.dt_range:
                archdate = min(archdate, self.dt_range[0] - datetime.timedelta(days=2))
            arch_prefix = None
        archdate_jd = datetime2JD(archdate)

        log.info('{} database records prior to {}....'.format("Purging" if older_than == 0 else "Archiving", \
            archdate.isoformat()))

        # Purge or archive the Observations and Trajectories
        #   note: no need to do candidates as we already only keep at most 21 days of these
        self.observations_db.archiveObsDatabase(self.db_dir, arch_prefix, archdate_jd)
        self.trajectory_db.archiveTrajDatabase(self.db_dir, arch_prefix, archdate_jd)

        log.info("   ... done!")
        return



    def closeObservationsDatabase(self):
        if self.observations_db:
            self.observations_db.closeObsDatabase()
        return



    def closeCandidatesDatabase(self):
        if self.candidate_db:
            self.candidate_db.closeCandDatabase()



    def closeIngestDatabase(self):
        """ Close the local cache of the observations. """

        if getattr(self, 'ingest_db', None):
            self.ingest_db.closeIngestDatabase()
            self.ingest_db = None



    def closeTrajectoryDatabase(self):
        if self.trajectory_db:
            self.trajectory_db.closeTrajDatabase()
        return 



    def closeDatabasesOnStop(self):
        """ Close all databases when the correlator is stopped. A transaction left open by the interrupted
            operation is rolled back, so it is not committed half done. The committed transactions are kept
            in the write-ahead log, and closing the last connection writes them into the database files.
        """

        dbs = [self.observations_db, self.trajectory_db, self.candidate_db, getattr(self, 'ingest_db', None)]
        for db in dbs:

            handle = getattr(db, 'dbhandle', None)
            if handle is None:
                continue

            # Roll back the unfinished transaction and close the connection
            try:
                handle.rollback()
                handle.close()
            except Exception as e:
                log.warning("Could not close a database on stopping: {:s}".format(str(e)))

            db.dbhandle = None



    def loadStations(self):
        """ Load the station names in the processing folder. """

        avail_station_list = []

        # Take the folder types from the listing, which avoids reading each folder on a network disk
        with os.scandir(self.dir_path) as entries:
            dir_entries = sorted(entries, key=lambda entry: entry.name)

        for entry in dir_entries:

            # Check if the dir name matches the station name pattern
            if entry.is_dir():
                if re.match(r"^[A-Z]{2}[A-Z0-9]{4}$", entry.name):
                    log.info("Using station: " + entry.name)
                    avail_station_list.append(entry.name)
                else:
                    log.info("Skipping directory: " + entry.name)


        return avail_station_list



    def listStationNights(self, station_name, min_dt=None):
        """ List the night folders of a station which begin at or after the given time. The station
            directory is listed again only if it changed since this process last listed it.

        Arguments:
            station_name: [str] Station code.

        Keyword arguments:
            min_dt: [datetime] Earliest beginning of the listed nights, or None for all nights. None by
                default.

        Return:
            nights: [list] (night_name, night_dt) of each night folder whose name holds its beginning time.
        """

        station_path = os.path.join(self.dir_path, station_name)

        # Take the directory stamp before the listing, so a night added during the listing is found later
        dir_stamp = dirChangeStamp(station_path)

        # Reuse the previous listing if the directory did not change and it reaches back far enough
        listing = station_listings.get(station_path)
        if (listing is not None) and (dir_stamp is not None) and (min_dt is not None) \
            and (listing[0] == dir_stamp) and (min_dt >= listing[1]):
            return [night for night in listing[2] if night[1] >= min_dt]

        nights = []
        for night_name in os.listdir(station_path):

            # Extract the date and time of directory, if possible
            try:
                night_dt = datetime.datetime.strptime("_".join(night_name.split("_")[1:3]), \
                    "%Y%m%d_%H%M%S").replace(tzinfo=datetime.timezone.utc)
            except ValueError:
                log.info('Could not parse the date of the night dir: {}'.format(night_name))
                continue

            if (min_dt is None) or (night_dt >= min_dt):
                nights.append((night_name, night_dt))

        # Remember only listings limited in time, which keeps the memory small
        if min_dt is not None:
            station_listings[station_path] = (dir_stamp, min_dt, nights)

        return nights



    def findUnprocessedFolders(self, station_list):
        """ Go through directories and find folders with unprocessed data. """

        processing_list = []

        # Skip folders more than a day older the requested date range
        min_dt = None
        if self.dt_range is not None:
            min_dt = (self.dt_range[0] + datetime.timedelta(days=-1)).replace(tzinfo=datetime.timezone.utc)

        # Go through all station directories
        progress = ProgressPrinter("  Finding unprocessed data", total=len(station_list), unit="stations")
        for station_name in station_list:
            progress.update(detail=station_name)

            station_path = os.path.join(self.dir_path, station_name)

            for night_name, night_dt in self.listStationNights(station_name, min_dt=min_dt):

                night_path = os.path.join(station_path, night_name)
                night_path_rel = os.path.join(station_name, night_name)

                processing_list.append([station_name, night_path_rel, night_path, night_dt])
        progress.finish()

        return processing_list



    def dummyProcessingList(self, obs_id_list):
        """ Create a list of folders constrained by the supplied observations so raw observations can be
            reloaded when extending an existing trajectory.

        Arguments:
            obs_id_list: [list] Observation IDs.

        Return:
            (processing_list, dt_range):
                - processing_list: [list] Station name, relative and full night folder path and night time of
                    each folder which may hold the observations.
                - dt_range: [list] Time range of the observations, extended by one minute on each side.
        """

        processing_list = []
        station_list = [obs.split('_')[0] for obs in obs_id_list if len(obs.split('_')) > 1]
        obs_dts = [obs.split('_')[1] for obs in obs_id_list if len(obs.split('_')) > 1]
        obs_dts = [datetime.datetime.strptime(dt, \
            '%Y%m%d-%H%M%S.%f').replace(tzinfo=datetime.timezone.utc) for dt in obs_dts]
        dt_range = [min(obs_dts) + datetime.timedelta(minutes=-1), max(obs_dts) \
            + datetime.timedelta(minutes=1)]

        # Folders within a day of the observations
        min_dt = (dt_range[0] + datetime.timedelta(days=-1)).replace(tzinfo=datetime.timezone.utc)
        max_dt = (dt_range[1] + datetime.timedelta(days=1)).replace(tzinfo=datetime.timezone.utc)

        for station_name in sorted(set(station_list)):
            station_path = os.path.join(self.dir_path, station_name)

            # A station whose data were removed has no inputs to reload
            try:
                station_nights = self.listStationNights(station_name, min_dt=min_dt)
            except OSError:
                log.info("Station directory {:s} not found, its observations cannot be reloaded".format( \
                    station_path))
                continue

            for night_name, night_dt in station_nights:

                if night_dt > max_dt:
                    continue

                night_path = os.path.join(station_path, night_name)
                night_path_rel = os.path.join(station_name, night_name)

                processing_list.append([station_name, night_path_rel, night_path, night_dt])
        return processing_list, dt_range



    def buildMeteorObs(self, station_code, obs_dt, record, rel_proc_path):
        """ Make the observation used by the correlator from a meteor read from a night folder.

        Arguments:
            station_code: [str] Station code.
            obs_dt: [datetime] Beginning of the FF file of the meteor.
            record: [dict] Meteor read by readNightFolder().
            rel_proc_path: [str] Path of the night folder relative to the data folder.

        Return:
            [MeteorObsRMS] Observation, whose bad_data is True if it is too short.
        """

        # Convert the angles of the picks to degrees
        meteor_data = []
        for frame, time_rel, x, y, azim, alt, ra, dec, mag in record['points']:
            meteor_data.append(MeteorPointRMS(frame, time_rel, x, y, np.degrees(ra), np.degrees(dec), \
                np.degrees(azim), np.degrees(alt), mag))

        return MeteorObsRMS(station_code, obs_dt, PlateparDummy(**record['platepar']), meteor_data, \
            rel_proc_path, ff_name=record['ff_name'])



    def loadUnpairedObservations(self, processing_list, dt_range=None, verbose=True):
        """ Load unpaired meteor observations, i.e. observations that are not a part of any trajectory.
        Arguments:
            processing_list: [list] List of stations and folders created by findUnprocessedFolders.

        Keyword arguments:
            dt_range: [list] pair of julian dates for which to load data
            verbose: [bool] log progress, default is True so that messages are emitted during initial load

        """

        # Go through folders for processing
        unpaired_met_obs_list = []
        prev_station = None
        station_count = 1

        for station_code, rel_proc_path, proc_path, night_dt in processing_list:

            # Check that the night datetime is within the given range of times, if the range is given
            if (dt_range is not None) and (night_dt is not None):
                dt_beg, dt_end = dt_range

                # Skip all folders which are outside the limits
                #   allow a day before dt_beg to capture data overlapping from an earlier timezone
                if (night_dt < dt_beg + datetime.timedelta(days=-1)) or (night_dt > dt_end):
                    continue

            if verbose:
                log.info("")
                log.info("Processing station: {} {}".format(station_code, rel_proc_path))

            # Read the observations of the folder, from the local cache if it is used
            night_jd = datetime2JD(night_dt) if night_dt is not None else 0.0
            latest_obs, records = loadNightFolder(getattr(self, 'ingest_db', None), station_code, \
                rel_proc_path, proc_path, night_jd, getattr(self, 'ingest_pass_start', 0.0))

            # Skip these observations if no data files were found inside
            if latest_obs is None:
                if verbose:
                    log.info("  Skipping {} due to missing data files...".format(rel_proc_path))
                continue

            # More accurate check that the night datetime is within the given range of times, if the range
            #   is given
            if (dt_range is not None) and (night_dt is not None):
                dt_beg, dt_end = dt_range

                # Filter out any folders whose start-date is after the bucket end date, or whose latest
                #   observation is before the bucket start date
                latest_obs_dt = datetime.datetime.fromtimestamp(latest_obs, tz=datetime.timezone.utc)
                if (latest_obs_dt < dt_beg) or (night_dt > dt_end):
                    continue

            if station_code != prev_station:
                station_count += 1
                prev_station = station_code

            # Format the observation object to the one required by the trajectory correlator
            added_count = 0
            for record in records:

                obs_dt = jd2Date(record['jdt_ref'], dt_obj=True, tzinfo=datetime.timezone.utc)

                if dt_range and (obs_dt < dt_beg or obs_dt > dt_end):
                    continue

                # Skip meteors whose FF files have no platepar
                if not record['pp_found']:
                    if verbose:
                        log.info("    Skipping {:s}, not found in platepar dict".format(record['ff_name']))
                    continue

                # Skip observations which weren't recalibrated
                if not record['recalibrated']:
                    if verbose:
                        log.info("    Skipping {:s}, not recalibrated!".format(record['ff_name']))
                    continue

                # Init the new meteor observation object
                met_obs = self.buildMeteorObs(station_code, obs_dt, record, rel_proc_path)

                # Skip bad observations
                if met_obs.bad_data:
                    continue

                # Add only unpaired observations
                if not self.checkIfObsPaired(met_obs.id, verbose=self.verbose):
                    added_count += 1
                    unpaired_met_obs_list.append(met_obs)

            if verbose:
                log.info('  Added {} observations!'.format(added_count))


        if verbose:
            log.info("")
            log.info("  Finished loading unpaired observations!")

        # Report the use of the cache
        ingest_db = getattr(self, 'ingest_db', None)
        if verbose and (ingest_db is not None):
            log.info("  Night folders read from the disk: {:d}, taken from the cache: {:d}".format( \
                ingest_db.n_read, ingest_db.n_cached))
            ingest_db.n_read = 0
            ingest_db.n_cached = 0

        return unpaired_met_obs_list

    def yearMonthDayDirInDtRange(self, dir_name):
        """ Given a directory name which is either YYYY, YYYYMM or YYYYMMDD, check if it is in the given 
            datetime range. 

        Arguments:
            dir_name: [str] Directory name which is either YYYY, YYYYMM or YYYYMMDD.

        Return:
            [bool] True if the directory is in the datetime range, False otherwise.
        """

        # If the date range is not given, then skip the directory
        if self.dt_range is None:
            return True
        
        # Check in which format the directory name is
        if len(dir_name) == 4:
            date_fmt = "%Y"

            # Check if the directory name starts with a year
            if not re.match(r"^\d{4}", dir_name):
                return False

        elif len(dir_name) == 6:
            date_fmt = "%Y%m"

            # Check if the directory name starts with a year and month
            if not re.match(r"^\d{6}", dir_name):
                return False

        elif len(dir_name) == 8:
            date_fmt = "%Y%m%d"

            # Check if the directory name starts with a year, month and day
            if not re.match(r"^\d{8}", dir_name):
                return False

        else:
            return False
        
        
        # Make a datetime object from the directory name
        dt = datetime.datetime.strptime(dir_name, date_fmt).replace(tzinfo=datetime.timezone.utc)

        dt_beg, dt_end = self.dt_range


        # Check if the date time is in the time range
        if len(dir_name) >= 4:

            # Check if the year is in the range
            if (dt.year >= dt_beg.year) and (dt.year <= dt_end.year):

                # If the month is also given, check that it's within the range
                if len(dir_name) >= 6:
                    
                    # Construct test datetime objects with the first and last times within the given month
                    dt_beg_test = datetime.datetime(dt.year, dt.month, 1, tzinfo=datetime.timezone.utc)
                    dt_end_test = datetime.datetime(dt.year, dt.month, 1, tzinfo=datetime.timezone.utc) \
                        + datetime.timedelta(days=31)

                    # Check if the month is in the range
                    if (dt_end_test >= dt_beg) and (dt_beg_test <= dt_end):

                        # If the day is also given, check that it's within the range
                        if len(dir_name) >= 8:

                            # Construct test datetime objects with the first and last times within the given day
                            dt_beg_test = datetime.datetime(
                                dt.year, dt.month, dt.day, tzinfo=datetime.timezone.utc)
                            dt_end_test = datetime.datetime(
                                dt.year, dt.month, dt.day, tzinfo=datetime.timezone.utc) + datetime.timedelta(days=1)

                            # Check if the day is in the range
                            if (dt_end_test >= dt_beg) and (dt_beg_test <= dt_end):
                                return True

                            else:
                                return False

                        return True

                    else:
                        return False

                return True
            
            else:
                return False



    def trajectoryFileInDtRange(self, file_name, dt_range=None):
        """ Check if the trajectory file is in the given datetime range. """

        if dt_range is None:
            dt_beg, dt_end = self.dt_range
        else:
            dt_beg, dt_end = dt_range


        # If the date range is not given, then skip the trajectory
        if dt_beg is None or dt_end is None:
            return True

        # Extract the datetime from the trajectory name
        date_str, time_str = file_name.split('_')[:2]

        # Make a datetime object
        dt = datetime.datetime.strptime( \
            "_".join([date_str, time_str]), "%Y%m%d_%H%M%S").replace(tzinfo=datetime.timezone.utc)

        # Check if the date time is in the time range
        if (dt >= dt_beg) and (dt <= dt_end):
            return True

        else:
            return False



    def diskSyncModes(self, days):
        """ Decide how each day folder of trajectories is matched to the database: by checking every file
            when it was never matched or not for DISK_SYNC_EXACT_INTERVAL, by its folder listing when it was
            not matched for DISK_SYNC_INTERVAL, otherwise not at all, as every change made by the correlator
            also updates the database.

        Arguments:
            days: [list] Days as YYYYMMDD.

        Return:
            sync_modes: [dict] 'exact', 'listing' or None for each day.
        """

        sync_times = {}
        if hasattr(self.trajectory_db, 'getDiskSyncTimes'):
            sync_times = self.trajectory_db.getDiskSyncTimes(days)

        now = time.time()
        sync_modes = {}
        for day in days:
            if (day not in sync_times) or (now - sync_times[day][1] >= DISK_SYNC_EXACT_INTERVAL):
                sync_modes[day] = 'exact'
            elif now - sync_times[day][0] >= DISK_SYNC_INTERVAL:
                sync_modes[day] = 'listing'
            else:
                sync_modes[day] = None

        return sync_modes



    def listTrajectoryDays(self, traj_dir_path, day_dts, sync_modes):
        """ List the trajectory folders of each day which is matched to the database.

        Arguments:
            traj_dir_path: [str] Folder of the trajectories.
            day_dts: [list] Datetimes of the days.
            sync_modes: [dict] Matching mode of each day as YYYYMMDD, None for the days not matched.

        Return:
            day_listings: [dict] Sorted trajectory folder names of each day which is matched.
        """

        day_listings = {}

        # Do not match anything if the trajectories are not reachable, e.g. on an unmounted network disk,
        #   which would make every trajectory look deleted
        if not os.path.isdir(traj_dir_path):
            log.warning("  Trajectory folder {:s} not found, not matching it to the database".format( \
                traj_dir_path))
            return day_listings

        for curr_dt in day_dts:
            day = curr_dt.strftime('%Y%m%d')
            if sync_modes.get(day) is None:
                continue

            day_dir_path = os.path.join(traj_dir_path, curr_dt.strftime('%Y'), curr_dt.strftime('%Y%m'), day)
            try:
                day_listings[day] = sorted(os.listdir(day_dir_path))
            except FileNotFoundError:
                day_listings[day] = []
            except OSError as e:
                log.warning("  Unable to list {:s}, not matching it to the database: {}".format( \
                    day_dir_path, e))

        return day_listings



    def updateTrajectoryDatabase(self, dt_range=None, verbose=False):
        """ Update the trajectory database to match what is on disk and remove duplicate trajectories.

        Keyword arguments:
            dt_range: [list] Range of (beg, end) datetime objects to check. None by default.
            verbose: [bool] Log added trajectories. False by default.
        """

        if not os.path.isdir(self.output_dir):
            return
        if self.trajectory_db is None:
            return

        # Match the database to the disk in one process at a time with the imports and the publication of
        #   solutions, so another solution of the same meteor cannot be installed between the checks and the
        #   changes
        _, lock_file = self.lockPublication()
        try:
            self._updateTrajectoryDatabase(dt_range=dt_range, verbose=verbose)

            # Queue again for the Monte Carlo stage the solutions without it whose input is not queued, e.g.
            #   when a run stopped between recording a solution and queuing it, at most every
            #   REQUEUE_INTERVAL over the whole time range
            if self.mc_mode & MCMODE_PHASE1:
                now = time.time()
                if now - last_requeue_times.get(self.phase1_dir, 0) >= REQUEUE_INTERVAL:
                    last_requeue_times[self.phase1_dir] = now
                    requeue_beg, requeue_end = self.dt_range if self.dt_range is not None else dt_range
                    self.requeueMissingPhase1Inputs([datetime2JD(requeue_beg), datetime2JD(requeue_end)], \
                        min_age_s=600)
        finally:
            self.unlockPublication(lock_file)



    def _updateTrajectoryDatabase(self, dt_range=None, verbose=False):
        """ Match the trajectory database to the disk, see updateTrajectoryDatabase().

        The paths returned by getTrajBasics() already have output_dir joined onto them and must be used
        directly (re-joining a relative output_dir would double the prefix and delete every row). Next,
        the method removes duplicate trajectories and resolves overlapping observation sets arising from
        distributed runs (excluding legacy rows with integer observation IDs, keeping the trajectory with
        more observations, and unpairing non-shared observations so the next pass can merge or re-pair
        them). Finally, it scans YYYY/YYYYMM/YYYYMMDD folders on disk for trajectories not yet in the
        database, such as distributed or phase-2 results whose reference time shifted.

        Keyword arguments:
            dt_range: [list] Range of (beg, end) datetime objects to check. None by default.
            verbose: [bool] Log added trajectories. False by default.
        """

        if dt_range is None:
            dt_beg, dt_end = self.dt_range
        else:
            dt_beg, dt_end = dt_range

        traj_dir_path = os.path.join(self.output_dir, OUTPUT_TRAJ_DIR)

        log.info("Updating trajectory database...")
        if self.dt_range is not None:
            log.info("  Datetime range: {} - {}".format(dt_beg.strftime('%Y-%m-%d %H:%M:%S'), \
                dt_end.strftime('%Y-%m-%d %H:%M:%S')))
        log.info("  Removing deleted trajectories no longer in: {}".format(traj_dir_path))

        jdt_range = [datetime2JD(dt_beg), datetime2JD(dt_end)]

        # Days of the trajectory folders checked around the range
        dt_diff = max((dt_end - dt_beg).days, 1) + 2
        scan_dts = [dt_beg + datetime.timedelta(days=d) for d in range(dt_diff)]

        # Match to the disk only the days which were not matched recently, listing each day folder once
        sync_modes = self.diskSyncModes([curr_dt.strftime('%Y%m%d') for curr_dt in scan_dts])
        day_listings = self.listTrajectoryDays(traj_dir_path, scan_dts, sync_modes)
        log.info("  Matching {:d} of {:d} days to the disk".format(len(day_listings), len(scan_dts)))

        # A child node deletes its results once they are uploaded, so it does not remove their rows here
        if self.isRemoteChild() or (not day_listings):
            traj_list = []
        else:
            day_jds = [datetime2JD(datetime.datetime.strptime(day, '%Y%m%d')) for day in day_listings]
            traj_list = self.trajectory_db.getTrajBasics(self.output_dir, [min(day_jds), max(day_jds) + 1.0])
        i = 0

        # Days with a trajectory which could not be checked, matched to the disk again in the next pass
        deferred_days = set()

        progress = ProgressPrinter("  Matching trajectories to the disk", total=len(traj_list), \
            unit="trajectories")
        for traj in traj_list:
            progress.update()

            # Check phase1-path as well in case the traj upload from remote nodes is still pending
            try:

                # Check only the trajectories of the days being matched, and those whose folder is listed only
                #   when every file of the day is checked
                traj_day = jd2Date(traj['jdt_ref'], dt_obj=True).strftime('%Y%m%d')
                if traj_day not in day_listings:
                    continue
                traj_folder = os.path.basename(os.path.dirname(traj['traj_file_path']))
                if (sync_modes[traj_day] != 'exact') and (traj_folder in day_listings[traj_day]):
                    continue

                ph1_path = os.path.split(traj['traj_file_path'])[0]
                ph1_path = os.path.join(self.phase1_dir, '{}_trajectory.pickle'.format( \
                    os.path.split(ph1_path)[1]))

                # Use the path already joined with output_dir by getTrajBasics()
                traj_path = traj['traj_file_path']

                # Check the queued phase1 input only if the pickle is missing, and defer the trajectories
                #   which cannot be checked, e.g. after an I/O error on a network disk
                traj_found = isFileChecked(traj_path)
                ph1_found = isFileChecked(ph1_path) if (traj_found is False) else False
                if (traj_found is None) or (ph1_found is None):
                    log.warning('    unable to check {}, it will be matched to the disk again later'.format( \
                        traj_path))
                    deferred_days.add(traj_day)
                    continue

                if not traj_found and not ph1_found:

                    # Remove only the database row, and only if it is still active, as the Monte Carlo
                    #   dispatch may have claimed it and moved its input away since it was read
                    obs_ids = [obs_id for id_list in (traj['obs_ids'], traj['ign_obs_ids']) \
                        if isinstance(id_list, list) for obs_id in id_list]
                    if not self.retireTrajectory(traj['traj_id'], traj['traj_version'], obs_ids, \
                        only_active=True):
                        continue

                    log.info('    removing nonexistent traj {} {} from database'.format( \
                        jd2Date(traj["jdt_ref"], dt_obj=True).strftime("%Y%m%d_%H%M%S.%f"), \
                        traj["traj_file_path"]))
                    i += 1
            except Exception:
                pass
        progress.finish()
        log.info('  removed {} deleted trajectories'.format(i))

        # Helper to detect trajectories sharing at least one string observation ID
        def atleastOneObs(obs_ids, next_obs_ids):
            if obs_ids is None or next_obs_ids is None:
                return False
            if len(obs_ids) == 0 or len(next_obs_ids) == 0:
                return False
            if isinstance(obs_ids[0], int) or isinstance(next_obs_ids[0], int):
                return False
            return any(i in next_obs_ids for i in obs_ids)

        log.info("  Looking for duplicate trajectories...")

        # Refresh the trajectory list before checking duplicates so already-removed rows are skipped
        traj_list = self.trajectory_db.getTrajBasics(self.output_dir, jdt_range)
        traj_df = pd.DataFrame(traj_list)

        # Remove legacy trajs without obs_ids
        if 'obs_ids' in traj_df.columns:
            traj_df = traj_df[traj_df.obs_ids != "None"]
        if len(traj_df) > 0:

            # Sort by date
            traj_df.sort_values(by='jdt_ref', inplace=True, ignore_index=True)

            # Exclude legacy rows whose observation IDs are integers rather than string IDs
            traj_df['validrow'] = traj_df.apply(lambda row: len(row.obs_ids) > 0 \
                and not isinstance(row.obs_ids[0], int), axis=1)
            traj_df = traj_df[traj_df.validrow]

            # Pair each trajectory with the next one in time and with every other trajectory that shares an
            #   observation with it, as trajectories of other meteors may fall between them
            traj_df = traj_df.reset_index(drop=True)
            pair_idx = set((i, i + 1) for i in range(len(traj_df) - 1))
            obs_rows = {}
            for i, obs_ids in enumerate(traj_df.obs_ids):
                for obs_id in obs_ids:
                    obs_rows.setdefault(obs_id, []).append(i)
            for rows in obs_rows.values():
                for a in range(len(rows)):
                    for b in range(a + 1, len(rows)):
                        pair_idx.add((min(rows[a], rows[b]), max(rows[a], rows[b])))
            pair_idx = sorted(pair_idx)

            # Put the later trajectory of each pair into the columns of the next trajectory
            second_df = traj_df.loc[[p[1] for p in pair_idx]].reset_index(drop=True)
            traj_df = traj_df.loc[[p[0] for p in pair_idx]].reset_index(drop=True)
            traj_df['obs_ids_next'] = second_df.obs_ids
            traj_df['ign_obs_ids_next'] = second_df.ign_obs_ids
            traj_df['traj_id_next'] = second_df.traj_id
            traj_df['traj_version_next'] = second_df.traj_version
            traj_df['traj_path_next'] = second_df.traj_file_path
            removed_ids = set()

            # Remove duplicate trajectories that have identical observation sets
            log.info('  - looking for exact matches by observation id')
            same_obs = traj_df.query('obs_ids == obs_ids_next')
            for idx, rw in same_obs.iterrows():

                # Skip pairs with a trajectory removed earlier in this loop
                if (rw.traj_id in removed_ids) or (rw.traj_id_next in removed_ids):
                    traj_df.drop(idx, inplace=True)
                    continue

                # Remove any trajectory in the pair that no longer exists on disk
                if not os.path.isfile(rw.traj_file_path):
                    log.info('   - removing nonexistent trajectory {} from database'.format(rw.traj_id))
                    self.retireTrajectory(rw.traj_id, rw.traj_version, (rw.obs_ids or []) \
                        + (rw.ign_obs_ids or []))
                    removed_ids.add(rw.traj_id)
                    traj_df.drop(idx, inplace=True)
                    continue
                if not os.path.isfile(rw.traj_path_next):
                    log.info('   - removing nonexistent trajectory {} from database'.format(rw.traj_id_next))
                    self.retireTrajectory(rw.traj_id_next, rw.traj_version_next, (rw.obs_ids_next or []) \
                        + (rw.ign_obs_ids_next or []))
                    removed_ids.add(rw.traj_id_next)
                    traj_df.drop(idx, inplace=True)
                    continue

                # If we get here, both trajectories exist on disk

                if rw.traj_file_path == rw.traj_path_next:
                    # Keep the trajectory ID stored on disk when both rows point to the same file
                    traj1 = loadPickle(*os.path.split(rw.traj_file_path))
                    if traj1.traj_id == rw.traj_id:
                        remove_id, remove_version = rw.traj_id_next, rw.traj_version_next
                        removed_obs = (rw.obs_ids_next or []) + (rw.ign_obs_ids_next or [])
                    else:
                        remove_id, remove_version = rw.traj_id, rw.traj_version
                        removed_obs = (rw.obs_ids or []) + (rw.ign_obs_ids or [])
                    log.info('   - removing duplicate trajectory {} from database'.format(remove_id))
                    self.retireTrajectory(remove_id, remove_version, removed_obs)
                    removed_ids.add(remove_id)
                else:
                    # If the locations are different, remove the first one
                    log.info('   - removing duplicate trajectory {} from database'.format(rw.traj_id))
                    log.info('    - and removing files from {}'.format(rw.traj_file_path))
                    self.retireTrajectory(rw.traj_id, rw.traj_version, (rw.obs_ids or []) \
                        + (rw.ign_obs_ids or []), traj_file_path=rw.traj_file_path)
                    removed_ids.add(rw.traj_id)

                # Remove the row from the dataframe to avoid reprocessing it
                traj_df.drop(idx, inplace=True)

            if not traj_df.empty:
                # Resolve trajectories sharing observations by keeping the larger one and unpairing the rest
                tmpdf = traj_df.apply(lambda row: atleastOneObs(row.obs_ids, row.obs_ids_next), axis=1)
                if tmpdf.empty or len(tmpdf.shape) > 1:
                    log.info('  - no mergeable events to analyse')
                else:
                    traj_df['overlapids'] = traj_df.apply(lambda row: atleastOneObs(row.obs_ids, \
                        row.obs_ids_next), axis=1)
                    common_obs = traj_df[traj_df.overlapids]

                    for idx, rw in common_obs.iterrows():

                        # Skip pairs with a trajectory removed earlier in this loop
                        if (rw.traj_id in removed_ids) or (rw.traj_id_next in removed_ids):
                            continue

                        log.info('  - checking mergeable events {} and {}'.format(rw.traj_id, \
                            rw.traj_id_next))
                        traj_ids = rw.obs_ids + rw.ign_obs_ids
                        next_ids = rw.obs_ids_next + rw.ign_obs_ids_next
                        if len(traj_ids) >= len(next_ids):
                            remove_id, remove_version = rw.traj_id_next, rw.traj_version_next
                            remove_path = rw.traj_path_next
                            removed_obs = next_ids
                        else:
                            remove_id, remove_version = rw.traj_id, rw.traj_version
                            remove_path = rw.traj_file_path
                            removed_obs = traj_ids

                        log.info('   - removing mergeable {}'.format(remove_id))

                        # Only remove the physical on-disk files if the locations are different!
                        if (rw.traj_file_path != rw.traj_path_next) and os.path.isfile(remove_path):
                            log.info('   - removing mergeable {} from disk'.format( \
                                os.path.split(remove_path)[0]))
                        else:
                            remove_path = None

                        self.retireTrajectory(remove_id, remove_version, removed_obs, \
                            traj_file_path=remove_path)
                        removed_ids.add(remove_id)


        # Scan the disk for trajectories that are not yet recorded in the database
        log.info("  Adding found trajectories from: " + traj_dir_path)
        counter = 0

        # Preload known active/processing relative paths in the scan window to avoid unpickling them again
        known_paths = set()
        try:
            rws = self.trajectory_db.dbhandle.execute( \
                'select traj_file_path from trajectories where status>=1 and jdt_ref>=? and jdt_ref<=?', \
                (jdt_range[0] - 1.0, jdt_range[1] + 2.0)).fetchall()
            known_paths = set(rw[0] for rw in rws if rw[0])
        except Exception:
            known_paths = set()

        # Folders of the known trajectories, which are skipped without reading them on the disk, as a folder
        #   holds a single trajectory pickle
        known_dirs = set(posixpath.dirname(rel_path) for rel_path in known_paths)

        # Track visited trajectory directories within the scan range
        dir_paths = set()

        start_time = datetime.datetime.now()

        # Iterate over the days being matched
        for curr_dt in scan_dts:
            yyyymmdd = curr_dt.strftime('%Y%m%d')
            if yyyymmdd not in day_listings:
                continue

            log.info('checking {}'.format(curr_dt))
            yyyymmdd_dir_path = os.path.join(traj_dir_path, curr_dt.strftime('%Y'), \
                curr_dt.strftime('%Y%m'), yyyymmdd)

            # Add the trajectories of the whole day, as the day is not matched again until the interval passes
            day_beg = datetime.datetime(curr_dt.year, curr_dt.month, curr_dt.day, \
                tzinfo=datetime.timezone.utc)
            day_range = (day_beg, day_beg + datetime.timedelta(days=1))

            # Catch for folder not existing for some reason
            if day_listings[yyyymmdd]:

                progress = ProgressPrinter("  Adding found trajectories of {:s}".format(yyyymmdd), \
                    total=len(day_listings[yyyymmdd]), unit="folders")
                for traj_dir in day_listings[yyyymmdd]:
                    progress.update()

                    full_traj_dir = os.path.join(yyyymmdd_dir_path, traj_dir)

                    # Skip the hidden folders, and delete old ones which are not in the journal any more
                    if traj_dir.startswith(STAGING_DIR_PREFIX):
                        self.removeOldStagedDir(full_traj_dir)
                        continue

                    # Skip the folders of trajectories already in the database
                    _, rel_probe = splitTrajFilePath(os.path.join(full_traj_dir, traj_dir))
                    if (rel_probe is not None) and (posixpath.dirname(rel_probe) in known_dirs):
                        continue

                    # Add the directory to the list of directories to visit
                    if os.path.isdir(full_traj_dir) and (full_traj_dir not in dir_paths):

                        for file_name in glob.glob(os.path.join(full_traj_dir, '*_trajectory.pickle')):
                            short_name = os.path.split(file_name)[1]
                            if self.trajectoryFileInDtRange(short_name, dt_range=day_range):

                                # Skip pickles already recorded at this path in the database
                                _, rel_path = splitTrajFilePath(file_name)
                                if (rel_path is not None) and (rel_path in known_paths):
                                    continue

                                if verbose:
                                    log.info('adding {} to database'.format(short_name))
                                add_sts = self.trajectory_db.addTrajectory(TrajectoryReduced(file_name), \
                                    force_add=False, verbose=True)
                                if add_sts > 0:
                                    # Trajectory added
                                    counter += 1
                                    if rel_path is not None:
                                        known_paths.add(rel_path)
                                elif add_sts < 0:
                                    # The trajectory is already in the database at another path, so remove
                                    #   the duplicate folder
                                    log.info('   - removing {} from disk as its a duplicate'.format(traj_dir))
                                    shutil.rmtree(full_traj_dir, ignore_errors=True)
                                    if os.path.isfile(full_traj_dir):
                                        log.warning('unable to remove {}'.format(full_traj_dir))

                                # Print every 1000th trajectory
                                if counter%1000 == 0 and counter > 0:
                                    log.info("   Added {:6d} trajectories".format(counter))

                        dir_paths.add(full_traj_dir)
                progress.finish()

        dur = (datetime.datetime.now() - start_time).total_seconds()
        log.info("  Added {:6d} trajectories in {:.0f} seconds".format(counter, dur))

        # Record the days matched to the disk, except those with a trajectory which could not be checked
        if hasattr(self.trajectory_db, 'setDiskSyncTime'):
            for day in day_listings:
                if day in deferred_days:
                    continue
                self.trajectory_db.setDiskSyncTime(day, exact=(sync_modes[day] == 'exact'))



    def getComputedTrajectories(self, jd_beg, jd_end, inc_processing=False):
        """ Returns a list of computed trajectories between the Julian dates. If inc_processing is True, the
            trajectories being processed by a Monte Carlo run are included, with being_processed set.
        """

        jd_range = [jd_beg, jd_end]
        json_dicts = self.trajectory_db.getTrajectories(self.output_dir, jd_range, \
            inc_processing=inc_processing)
        trajs = [TrajectoryReduced(None, json_dict=j) for j in json_dicts]
        return trajs



    def getPlatepar(self, met_obs):
        """ Return the platepar of the meteor observation. """

        return met_obs.platepar



    def getUnpairedObservations(self):
        """ Returns a list of unpaired meteor observations. """

        return self.unpaired_observations



    def countryFilter(self, station_code1, station_code2):
        """ Only pair observations if they are in proximity to a given country. """

        # Check that both stations are in the same country group
        for group in self.country_groups:
            if station_code1[:2] in group:
                if station_code2[:2] in group:
                    return True
                else:
                    return False


        # If a given country is not in any of the groups, allow it to be paired
        return True



    def checkIfObsPaired(self, obs_id, verbose=False):
        return self.observations_db.checkObsPaired(obs_id, verbose)



    def addPairedObs(self, matched_obs, jdt_ref, verbose=False):
        """ Mark a list of observations as paired.

        Arguments:
            matched_obs: [list] Tuples which hold the observations in their second element.
            jdt_ref: [float] Reference Julian date of the trajectory they are paired with.

        Keyword arguments:
            verbose: [bool] Print details. False by default.

        Return:
            [bool] True if the observations were recorded as paired, False otherwise.
        """

        if len(matched_obs[0]) == 3:
            obs_ids = [met_obs.id for _, met_obs, _ in matched_obs]
        else:
            obs_ids = [met_obs.id for _, met_obs in matched_obs]
        jdt_refs = [jdt_ref]*len(obs_ids)

        return self.observations_db.addPairedObservations(obs_ids, jdt_refs, verbose=verbose)



    def pairUsedObservations(self, matched_obs, jdt_ref):
        """ Mark the observations of a discarded solution as paired if a valid trajectory uses them.

        Arguments:
            matched_obs: [list] Tuples which hold the observations in their second element.
            jdt_ref: [float] Reference Julian date of the discarded solution.
        """

        if (self.observations_db is None) or (self.trajectory_db is None):
            return

        used_ids = sorted(self.trajectory_db.obsUsedByActive([entry[1].id for entry in matched_obs]))
        if used_ids:
            log.info("    - pairing {} again, a valid trajectory uses them".format(used_ids))
            self.observations_db.addPairedObservations(used_ids, [jdt_ref]*len(used_ids))



    def findTimePairs(self, met_obs, unpaired_observations, max_toffset, verbose=False):
        """ Finds pairs in time between the given meteor observations and all other observations from
            different stations.

        Arguments:
            met_obs: [MeteorObsRMS] Object containing a meteor observation.
            unpaired_observations: [list] A list of MeteorObsRMS objects which will be paired in time with
                the given object.
            max_toffset: [float] Maximum offset in time (seconds) for pairing.

        Return:
            [list] A list of MeteorObsRMS instances with are often in time less than max_toffset from 
                met_obs.
        """

        found_pairs = []

        # Go through all meteors from other stations
        for met_obs2 in unpaired_observations:

            if self.checkIfObsPaired(met_obs2.id, verbose=verbose):
                continue

            # Skip observations held back for a trajectory which is being processed
            if getattr(met_obs2, 'held_back', False):
                continue

            # Take only observations from different stations
            if met_obs.station_code == met_obs2.station_code:
                continue

            # Check that the stations are in the same region / group of countres
            if not self.countryFilter(met_obs.station_code, met_obs2.station_code):
                continue

            # Take observations which are within the given time window
            if abs((met_obs.mean_dt - met_obs2.mean_dt).total_seconds()) <= max_toffset:
                found_pairs.append(met_obs2)


        return found_pairs



    def getTrajTimePairs(self, traj_reduced, unpaired_observations, max_toffset):
        """ Find unpaired observations which are close in time to the given trajectory. """

        found_traj_obs_pairs = []

        # Compute the middle time of the trajectory as reference time
        traj_mid_dt = jd2Date((traj_reduced.rbeg_jd + traj_reduced.rend_jd)/2, dt_obj=True, \
            tzinfo=datetime.timezone.utc)

        # Go through all unpaired observations
        for met_obs in unpaired_observations:

            # Check that the stations are in the same region / group of countres
            if not self.countryFilter(met_obs.station_code, (traj_reduced.participating_stations \
                + traj_reduced.ignored_stations)[0]):
                continue

            # Skip all stations that are already participating in the trajectory solution
            if (met_obs.station_code in traj_reduced.participating_stations) \
                or (met_obs.station_code in traj_reduced.ignored_stations):
                continue


            # Take observations which are within the given time window from the trajectory
            if abs((met_obs.mean_dt - traj_mid_dt).total_seconds()) <= max_toffset:
                found_traj_obs_pairs.append(met_obs)


        return found_traj_obs_pairs

    def generateTrajOutputDirectoryPath(self, traj, make_dirs=False):
        """
        Generate a path to the trajectory output directory.
        
        Keyword arguments:
            make_dirs: [bool] Make the tree of output directories. False by default.
        """

        # Generate a list of station codes
        if isinstance(traj, TrajectoryReduced):
            # If the reduced trajectory object is given
            traj_station_list = traj.participating_stations

        else:
            # If the full trajectory object is given
            traj_station_list = [obs.station_id for obs in traj.observations if obs.ignore_station is False]


        # Datetime of the reference trajectory time
        dt = jd2Date(traj.jdt_ref, dt_obj=True, tzinfo=datetime.timezone.utc)


        # Year directory
        year_dir = dt.strftime("%Y")

        # Month directory
        month_dir = dt.strftime("%Y%m")

        # Date directory
        date_dir = dt.strftime("%Y%m%d")

        # Name of the trajectory directory
        # sort the list of country codes otherwise we can end up with duplicate trajectories
        ctry_list = list(set([stat_id[:2] for stat_id in traj_station_list]))
        ctry_list.sort()
        traj_dir = dt.strftime("%Y%m%d_%H%M%S.%f")[:-3] + "_" + "_".join(ctry_list)


        # Path to the year directory
        out_path = os.path.join(self.output_dir, OUTPUT_TRAJ_DIR, year_dir, month_dir, date_dir, traj_dir)
        if make_dirs:
            mkdirP(out_path)

        return out_path



    def publishPhase1Input(self, traj, save_phase1=False, verbose=False):
        """ Queue a solution without the Monte Carlo phase for the Monte Carlo stage.

        Arguments:
            traj: [Trajectory object] Saved solution.

        Keyword arguments:
            save_phase1: [bool] Queue it also outside the simple stage. False by default.
            verbose: [bool] Verbose logging. False by default.
        """

        if (self.mc_mode & MCMODE_PHASE1 and not self.mc_mode & MCMODE_PHASE2) or save_phase1:
            self.saveCandOrTraj(traj, '{}_trajectory.pickle'.format(traj.longname), verbose=verbose)



    def loadMargin(self, mcmode):
        """ The margin around a time bin within which its observations are loaded: that of the normal pairing,
            which only uses the observations within it, and with the pairing of long passes (see
            TrajectoryCorrelator.longPassesOn()) the wider one which that needs.

        Arguments:
            mcmode: [int] Correlator stages which run.

        Return:
            [float] The margin (s).
        """

        if (getattr(self, 'geocentric_dir', None) is not None) and (not self.isRemoteChild()) \
            and (mcmode & MCMODE_CANDS) and (mcmode & MCMODE_PHASE1):

            return BIN_EDGE_MARGIN + LONG_PASS_MARGIN

        return BIN_EDGE_MARGIN



    def queueGeocentric(self, traj):
        """ Put a solution bound to the Earth into the queue of the geocentric pipeline, see
            queueTrajectory().

        Arguments:
            traj: [Trajectory object] Solved trajectory.

        Return:
            [bool] True if it was queued.
        """

        try:
            queue_path = queueTrajectory(traj, self.geocentric_dir)

        except Exception as e:
            log.warning("unable to queue {} for the geocentric pipeline: {}".format(getattr(traj, 'traj_id', \
                ""), e))
            return False

        log.info("queued {} for the geocentric pipeline: {}".format(traj.traj_id, queue_path))

        return True



    def saveTrajectoryResults(self, traj, save_plots, save_phase1=False, publish_phase1=True, verbose=False):
        """ Save trajectory results to disk.

        Arguments:
            traj: [Trajectory object] The trajectory to save.
            save_plots: [bool] Generate trajectory plots if True.

        Keyword arguments:
            save_phase1: [bool] Save a phase1 copy of the trajectory if True. False by default.
            publish_phase1: [bool] Queue the phase1 input immediately if True, or False when the caller
                queues it with publishPhase1Input() after recording the database row. True by default.
            verbose: [bool] Log save details. False by default.
        """


        # Generate the name for the output directory (add list of country codes at the end)
        traj_dir = self.generateTrajOutputDirectoryPath(traj)

        # The folder of a solution which is being published is moved into its place once it is complete
        output_dir = traj_dir
        if self.publication is not None:
            output_dir = self.getStagedDir(self.publication[1])
        mkdirP(output_dir)

        # Save the report
        traj.saveReport(output_dir, traj.file_name + '_report.txt', uncertainties=traj.uncertainties, \
            verbose=False)

        # Store the trajectory folder name so later updates can locate or replace it
        traj.longname = os.path.split(traj_dir)[-1]

        if self.mc_mode & MCMODE_PHASE1:
            # Save the pre-MC folder name in case Monte Carlo shifts the reference time
            traj.pre_mc_longname = traj.longname

            # keep track of when we originally saved a solution, so we can check how long its taking
            traj.save_date = datetime.datetime.now().replace(tzinfo=datetime.timezone.utc)

        # Save the pickled trajectory structure
        savePickle(traj, output_dir, traj.file_name + '_trajectory.pickle')
        if not os.path.isfile(os.path.join(output_dir, traj.file_name + '_trajectory.pickle')):
            log.warning('unable to save {}'.format(os.path.join(output_dir, traj.file_name \
                + "_trajectory.pickle")))
        else:
            log.info('saved {} to {}'.format(traj.traj_id, traj_dir))

        if (self.mc_mode & MCMODE_PHASE1 and not self.mc_mode & MCMODE_PHASE2) or save_phase1:
            if publish_phase1:
                self.publishPhase1Input(traj, save_phase1=save_phase1, verbose=verbose)

        elif self.mc_mode & MCMODE_PHASE2:
            # The MC phase may alter the trajectory details and if later on
            #   we're including additional observations we need to use the most recent version of the
            #   trajectory
            proc_name = getattr(traj, 'phase1_input_name', None) \
                or '{}_trajectory.pickle'.format(traj.pre_mc_longname)
            savePickle(traj, os.path.join(self.phase1_dir, 'processed'), proc_name)
            if not os.path.isfile(os.path.join(self.phase1_dir, 'processed', proc_name)):
                log.warning('unable to save {}'.format(os.path.join(self.phase1_dir, "processed", \
                    proc_name)))
            else:
                log.info('saved {} to {}'.format(traj.traj_id, os.path.join(self.phase1_dir, "processed")))

        # Save the plots
        if save_plots:
            traj.save_results = True
            try:
                traj.savePlots(output_dir, traj.file_name, show_plots=False)
            except:
                pass
            traj.save_results = False



    def addTrajectory(self, traj, failed_jdt_ref=None, verbose=False):
        """ Add the resulting trajectory to the database.

        Arguments:
            traj: [Trajectory object] Trajectory solution to record.

        Keyword arguments:
            failed_jdt_ref: [float] Reference Julian date of a failed trajectory. None by default.
            verbose: [bool] Log the database insert. False by default.
        """

        if self.trajectory_db is None:
            return

        # Set the correct output path
        traj.output_dir = self.generateTrajOutputDirectoryPath(traj)

        # Convert the full trajectory object into the reduced trajectory object
        traj_reduced = TrajectoryReduced(None, traj_obj=traj)

        # If the trajectory failed, keep track of the original reference Julian date, as it might have been
        #   changed during trajectory estimation
        if failed_jdt_ref is not None:
            traj_reduced.jdt_ref = failed_jdt_ref

        self.trajectory_db.addTrajectory(traj_reduced, failed=(failed_jdt_ref is not None), verbose=verbose)



    def removePhase1Input(self, traj_file_path):
        """ Remove the phase1 input of a removed trajectory, so it is not solved with Monte Carlo later and
            the
            trajectory does not come back.

        Arguments:
            traj_file_path: [str] Path to the trajectory pickle in the folder matching the phase1 input.
        """

        phase1_dir = getattr(self, 'phase1_dir', None)
        if phase1_dir is None:
            return

        phase1_name = os.path.basename(os.path.dirname(traj_file_path)) + '_trajectory.pickle'
        for name in [phase1_name, phase1_name + '_processing']:
            phase1_file = os.path.join(phase1_dir, name)
            if os.path.isfile(phase1_file):
                try:
                    os.remove(phase1_file)
                    log.info("    - and removing the phase1 input {:s}".format(phase1_file))
                except Exception:
                    log.warning("unable to remove {:s}".format(phase1_file))



    def isSupersededUpload(self, uploaded_traj, installed_file):
        """ Check whether an uploaded solution is older than the installed solution of the same meteor: one of
            an older candidate whose observations the installed one has, or a phase1 solution of a trajectory
            whose Monte Carlo solution is installed.

        Arguments:
            uploaded_traj: [Trajectory object] Uploaded solution.
            installed_file: [str] Path to the installed pickle of the same meteor, which may not exist.

        Return:
            [bool] True if the upload is superseded and must not be installed.
        """

        if (installed_file is None) or (not os.path.isfile(installed_file)):
            return False

        try:
            installed_traj = loadPickle(*os.path.split(installed_file))
        except Exception:
            return False

        # The versions of the same trajectory decide before its observations
        if installed_traj.traj_id == uploaded_traj.traj_id:
            installed_version = getTrajVersion(installed_traj)
            uploaded_version = getTrajVersion(uploaded_traj)
            if installed_version != uploaded_version:
                return installed_version > uploaded_version

        # The observations considered by each solution include the ones it rejected
        uploaded_obs = set((getattr(uploaded_traj, 'obs_ids', None) or []) \
            + (getattr(uploaded_traj, 'ign_obs_ids', None) or []))
        installed_obs = set((getattr(installed_traj, 'obs_ids', None) or []) \
            + (getattr(installed_traj, 'ign_obs_ids', None) or []))

        # A result of an older candidate of the same meteor
        if (installed_traj.traj_id != uploaded_traj.traj_id) and (uploaded_obs <= installed_obs):
            return True

        # An obsolete solution with strictly fewer observations than the installed one, even when traj_id
        #   matches (e.g. a delayed MC result arriving after legacy augmentation added a station)
        if (installed_traj.traj_id == uploaded_traj.traj_id) and (uploaded_obs < installed_obs):
            return True

        # A phase1 replay of a trajectory which already has its Monte Carlo solution, unless the new
        #   solution is a strict observation superset (e.g. legacy augmentation keeping traj_id)
        if (installed_traj.traj_id == uploaded_traj.traj_id) and getattr(uploaded_traj, 'phase_1_only', \
            False) and (not getattr(installed_traj, 'phase_1_only', False)) \
            and (not (uploaded_obs > installed_obs)):
            return True

        return False



    def releaseUnusedObservations(self, obs_ids):
        """ Unpair the observations of a removed trajectory which no active trajectory uses, so they are
            paired again, e.g. when the trajectory was recorded but its files were never published.

        Arguments:
            obs_ids: [list] Observation IDs of the removed trajectory.
        """

        if (not obs_ids) or (self.observations_db is None) or (self.trajectory_db is None):
            return

        used = self.trajectory_db.obsUsedByActive(obs_ids)
        unpair_ids = [obs_id for obs_id in obs_ids if obs_id not in used]
        if unpair_ids:
            log.info("    - unpairing {} of the removed trajectory".format(unpair_ids))
            self.observations_db.unpairObs(unpair_ids)



    def sqliteDatabasesEmpty(self, db_dir):
        """ Check whether the legacy JSON database still needs to be converted. Only the observations
            database is checked, as the Monte Carlo stage never opens it but may add trajectory rows first.

        Arguments:
            db_dir: [str] Folder of the databases.

        Return:
            [bool] True if migration should run, False otherwise.
        """

        obs_db_path = os.path.join(db_dir, 'observations.db')
        if not os.path.isfile(obs_db_path):
            return True

        try:
            con = sqlite3.connect(obs_db_path)

            # A recorded migration state decides
            rws = con.execute("select count(name) from sqlite_master where type='table' and name=?", \
                ('migration_meta',)).fetchall()
            if rws[0][0]:
                row = con.execute("select value from migration_meta where key='json_migrated'").fetchone()
                if row is not None:
                    con.close()
                    return row[0] != 'done'

            # Otherwise migrate only into an empty observations database
            rws = con.execute("select count(name) from sqlite_master where type='table' and name=?", \
                ('paired_obs',)).fetchall()
            num_obs = 0
            if rws[0][0]:
                num_obs = con.execute('select count(*) from paired_obs').fetchone()[0]
            con.close()

        except Exception:
            return False

        return num_obs == 0



    def releaseClaimsOfInstalledReceipts(self):
        """ Release the remote claims whose Monte Carlo receipt from the claiming node is already installed,
            which happens when an import stops between installing the receipt and releasing the claim.
        """

        if (self.trajectory_db is None) or self.isRemoteChild():
            return

        # Hold the publication lock, so no other process changes the claims during the check
        _, lock_file = self.lockPublication()
        try:

            # Only trajectories claimed by remote nodes can have a receipt, so the folder is not read
            #   without them
            remote_rows = self.trajectory_db.dbhandle.execute( \
                "select traj_id, claim_owner, claim_token, ifnull(traj_version, 1) from trajectories where " \
                "status=2 and claim_owner is not NULL and claim_owner not in ('', 'local', " \
                "'importing')").fetchall()
            if not remote_rows:
                return

            # Index the receipts of the remote nodes, whose names end with the node name, by trajectory ID
            processed_dir = os.path.join(self.phase1_dir, 'processed')
            receipts_by_id = {}
            try:
                for fname in os.listdir(processed_dir):
                    tid = extractPhase1TrajId(fname)
                    if (tid is not None) and ('.pickle-' in fname):
                        receipts_by_id.setdefault(tid, []).append(fname)
            except OSError:
                return

            for traj_id, owner, claim_token, traj_version in remote_rows:
                for fname in receipts_by_id.get(traj_id, []):
                    if not fname.endswith('.pickle-{}'.format(owner)):
                        continue

                    try:
                        receipt_traj = loadPickle(processed_dir, fname)
                    except Exception:
                        continue

                    # A receipt of another version is from an earlier assignment
                    if getTrajVersion(receipt_traj) != traj_version:
                        continue

                    # A receipt from an earlier assignment on the same node must not clear a newer token
                    if claim_token is not None:
                        rec_tok = getattr(receipt_traj, 'assignment_token', None) \
                            or extractPhase1Token(fname)
                        if rec_tok != claim_token:
                            continue

                    # A receipt for an obsolete subset of an augmented trajectory with the same ID keeps the
                    #   claim
                    receipt_obs = set((getattr(receipt_traj, 'obs_ids', None) or []) \
                        + (getattr(receipt_traj, 'ign_obs_ids', None) or [])) or None
                    if not self.isSupersededTrajectory(traj_id, obs_ids=receipt_obs):
                        log.info("  releasing the claim on {} (owner {}), whose receipt is " \
                            "installed".format(traj_id, owner))
                        self.trajectory_db.unmarkBeingProcessed(traj_id, traj_version=traj_version)
                        break

        finally:
            self.unlockPublication(lock_file)



    def requeueMissingPhase1Inputs(self, jdt_range, min_age_s=600):
        """ Queue again for the Monte Carlo stage the active solutions without the Monte Carlo phase whose
            phase1 input is neither queued, being processed nor claimed.

        Arguments:
            jdt_range: [list] Range of Julian dates to check.

        Keyword arguments:
            min_age_s: [float] Only solutions whose pickle was saved at least this long ago are queued (s).
                600 by default.
        """

        if (self.trajectory_db is None) or self.isRemoteChild():
            return

        # List phase1 and phase1/processed once, indexing receipts by trajectory ID so an older trajectory's
        #   receipt with the same folder name never blocks a rebuilt trajectory
        try:
            queued_files = set(os.listdir(self.phase1_dir))
        except FileNotFoundError:
            queued_files = set()
        except OSError as e:
            if getattr(e, 'errno', None) == errno.ENOENT:
                queued_files = set()
            else:
                log.warning('unable to list {}, deferring Monte Carlo queue check: {}'.format( \
                    self.phase1_dir, e))
                return

        queued_traj_ids = set()
        for fname in queued_files:
            tid = extractPhase1TrajId(fname)
            if tid is not None:
                queued_traj_ids.add(tid)

        processed_dir = os.path.join(self.phase1_dir, 'processed')
        processed_by_tid = {}
        legacy_processed_by_base = {}
        try:
            proc_entries = os.listdir(processed_dir)
        except FileNotFoundError:
            proc_entries = []
        except OSError as e:
            if getattr(e, 'errno', None) == errno.ENOENT:
                proc_entries = []
            else:
                log.warning('unable to list {}, deferring Monte Carlo queue check: {}'.format( \
                    processed_dir, e))
                return
        for fname in proc_entries:
            tid = extractPhase1TrajId(fname)
            if tid is not None:
                processed_by_tid.setdefault(tid, []).append(fname)
            else:
                base_name = fname.split('.pickle-', 1)[0] + '.pickle' if '.pickle-' in fname \
                    else fname
                legacy_processed_by_base.setdefault(base_name, []).append(fname)

        receipt_cache = {}

        def _hasCoveringReceipt(traj_id, phase1_name, obs_json, ign_json, traj_version):
            """ Check whether an installed receipt covers this trajectory row's version and current
                observation set.
            """

            row_obs = set(json.loads(obs_json or '[]') + json.loads(ign_json or '[]'))
            cand_files = list(processed_by_tid.get(traj_id, ())) \
                + list(legacy_processed_by_base.get(phase1_name, ()))
            for proc_fname in cand_files:
                if proc_fname not in receipt_cache:
                    try:
                        proc_obj = loadPickle(processed_dir, proc_fname)
                        p_tid = getattr(proc_obj, 'traj_id', None)
                        p_obs = set((getattr(proc_obj, 'obs_ids', None) or []) \
                            + (getattr(proc_obj, 'ign_obs_ids', None) or []))
                        receipt_cache[proc_fname] = (p_tid, p_obs, getTrajVersion(proc_obj))
                    except Exception:
                        receipt_cache[proc_fname] = (None, set(), None)
                p_tid, p_obs, p_version = receipt_cache[proc_fname]
                if (p_tid != traj_id) or (p_version != traj_version):
                    continue
                if (not row_obs) or (not p_obs) or (row_obs <= p_obs):
                    return True
            return False

        # Recover orphaned remote claims (status=2, remote claim_owner) whose input is missing from all
        #   remote phase1, inprogress, and processed directories (e.g. an interrupted publication, or a
        #   dispatch interrupted before its input was sent, which leaves the input in the local queue)
        remote_rows = self.trajectory_db.dbhandle.execute( \
            "select traj_id, traj_file_path, claim_owner, obs_ids, ign_obs_ids, ifnull(traj_version, 1) " \
            "from trajectories where status=2 and phase_1_only=1 and claim_owner is not NULL " \
            "and claim_owner not in ('', 'local', 'importing') and jdt_ref>=? and jdt_ref<=?", \
            (jdt_range[0], jdt_range[1])).fetchall()
        if remote_rows:
            remote_node_map = {}
            unavailable_nodes = set()
            if self.remote_data_handler and self.remote_data_handler.initialised:
                for rnode in list(getattr(self.remote_data_handler, 'nodes', [])) \
                    + list(getattr(self.remote_data_handler, 'drain_nodes', [])):
                    if rnode.nodename != 'localhost':
                        remote_node_map[rnode.nodename] = rnode.dirpath
                unavailable_nodes = set(getattr(self.remote_data_handler, 'unavailable_nodes', {}).keys())

            node_cache = {}
            for traj_id, rel_path, owner, obs_json, ign_json, traj_version in remote_rows:
                traj_file = localPath(self.output_dir, rel_path)
                phase1_name = os.path.basename(os.path.dirname(traj_file)) + '_trajectory.pickle'
                if ((phase1_name + '_processing') in queued_files) \
                    or _hasCoveringReceipt(traj_id, phase1_name, obs_json, ign_json, traj_version):
                    continue

                if (not os.path.isfile(traj_file)) or (time.time() - os.path.getmtime(traj_file) < min_age_s):
                    continue

                # Scan the claiming node's phase1, inprogress, and processed directories once per node
                if owner not in node_cache:
                    seen_ids = set()
                    seen_names = set()
                    scan_ok = True
                    if owner in unavailable_nodes:
                        log.warning('node {} files directory is inaccessible, keeping its claims'.format( \
                            owner))
                        scan_ok = False
                    else:
                        node_dir = remote_node_map.get(owner)
                        if node_dir is not None:
                            files_root = os.path.join(node_dir, 'files')
                            if not os.path.isdir(files_root):
                                log.warning('node {} files directory {} is inaccessible, keeping its ' \
                                    'claims'.format(owner, files_root))
                                scan_ok = False
                            else:
                                for sub in ['phase1', os.path.join('phase1', 'inprogress'), \
                                    os.path.join('phase1', 'processed')]:
                                    sdir = os.path.join(files_root, sub)
                                    try:
                                        for fname in os.listdir(sdir):
                                            seen_names.add(fname)
                                            tid = extractPhase1TrajId(fname)
                                            if tid is not None:
                                                seen_ids.add(tid)
                                    except FileNotFoundError:
                                        continue
                                    except OSError as e:
                                        if getattr(e, 'errno', None) == errno.ENOENT:
                                            continue
                                        log.warning('unable to inspect {} for orphan check, keeping claims ' \
                                            'on {}: {}'.format(sdir, owner, e))
                                        scan_ok = False
                                        break
                    node_cache[owner] = (scan_ok, seen_ids, seen_names)

                scan_ok, seen_ids, seen_names = node_cache[owner]
                if not scan_ok:
                    continue
                if (traj_id not in seen_ids) and (phase1_name not in seen_names):
                    log.warning("  releasing orphaned remote claim on {} (owner {}) with no queued input". \
                        format(traj_id, owner))
                    self.trajectory_db.unmarkBeingProcessed(traj_id, traj_version=traj_version)

        rows = self.trajectory_db.dbhandle.execute( \
            'select traj_id, traj_file_path, obs_ids, ign_obs_ids, ifnull(traj_version, 1) from ' \
            'trajectories where status=1 and phase_1_only=1 and jdt_ref>=? and jdt_ref<=?', \
            (jdt_range[0], jdt_range[1])).fetchall()
        if not rows:
            return

        n_requeued = 0
        progress = ProgressPrinter("  Checking the Monte Carlo queue", total=len(rows), unit="solutions")
        for traj_id, rel_path, obs_json, ign_json, traj_version in rows:
            progress.update()

            # Skip inputs that are already queued or covered by an installed receipt for this trajectory
            traj_file = localPath(self.output_dir, rel_path)
            phase1_name = os.path.basename(os.path.dirname(traj_file)) + '_trajectory.pickle'
            if (traj_id in queued_traj_ids) or (phase1_name in queued_files) \
                or ((phase1_name + '_processing') in queued_files):
                continue

            if (not os.path.isfile(traj_file)) or (time.time() - os.path.getmtime(traj_file) < min_age_s):
                continue

            if _hasCoveringReceipt(traj_id, phase1_name, obs_json, ign_json, traj_version):
                continue

            try:
                traj = loadPickle(*os.path.split(traj_file))
            except Exception:
                continue

            # The folder still holds an older solution
            if getTrajVersion(traj) < traj_version:
                continue

            if not hasattr(traj, 'longname'):
                traj.longname = os.path.basename(os.path.dirname(traj_file))

            log.info("  queuing {} again for the Monte Carlo stage".format(traj_id))
            self.publishPhase1Input(traj, save_phase1=True)
            queued_files.add(phase1_name)
            queued_traj_ids.add(traj_id)
            n_requeued += 1
        progress.finish()

        if n_requeued:
            log.info("  queued {:d} solutions again for the Monte Carlo stage".format(n_requeued))



    def isRemoteChild(self):
        """ Return True if this process is a child node of distributed processing. """

        remote_handler = getattr(self, 'remote_data_handler', None)

        return (remote_handler is not None) and (remote_handler.mode == 'child')



    def isSupersededTrajectory(self, traj_id, obs_ids=None, traj_version=None):
        """ Check whether a trajectory claimed for a Monte Carlo run was removed, replaced, or augmented
            with more observations since it was loaded.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            obs_ids: [iterable] Observation IDs of the trajectory being checked, or None to check only
                whether the database row is removed or missing. None by default.
            traj_version: [int] Version of the trajectory being checked, which was replaced if the database
                has another one. None by default, which does not check it.

        Return:
            [bool] True if the trajectory was removed, replaced, or augmented with more observations.
        """

        if self.trajectory_db is None:
            return False

        if self.trajectory_db.getTrajStatus(traj_id, traj_version=traj_version) in (None, 0):
            return True

        if obs_ids is not None:
            cur_obs = set(obs_ids)
            rws = self.trajectory_db.dbhandle.execute( \
                'select obs_ids, ign_obs_ids from trajectories where traj_id=? and status in (1, 2)', \
                (traj_id,)).fetchall()
            for row_obs_json, row_ign_json in rws:
                parent_obs = set(json.loads(row_obs_json or '[]') + json.loads(row_ign_json or '[]'))
                if cur_obs < parent_obs:
                    return True

        return False



    def updateTrajectoryAfterMC(self, traj, verbose=False):
        """ Point the database row of a trajectory at its Monte Carlo solution, whose folder may have a new
            name if the run shifted the reference time. The update is atomic on status in (1, 2) so a
            trajectory removed concurrently is never resurrected; a genuinely superseded solution is
            discarded while a transient database error leaves the files on disk and sets
            self.last_mc_update_error to True for retry.

        Arguments:
            traj: [Trajectory object] Monte Carlo solution, already saved.

        Return:
            [bool] True if the solution was kept.
        """

        self.last_mc_update_error = False
        if self.trajectory_db is None:
            return True

        # Atomically update only an active or claimed row, never resurrecting a removed trajectory
        traj.output_dir = self.generateTrajOutputDirectoryPath(traj)
        traj_reduced = TrajectoryReduced(None, traj_obj=traj)
        if self.trajectory_db.updateTrajectoryAfterMC(traj_reduced, verbose=verbose):
            return True

        # Preserve installed files when the update failed due to a database error rather than supersession
        if getattr(self.trajectory_db, 'last_mc_update_error', False):
            self.last_mc_update_error = True
            log.warning("{:s} could not be updated in the database after MC, keeping files for " \
                "retry".format(str(traj.traj_id)))
            return False

        # Remove a superseded solution folder only if it still holds this version of the trajectory
        traj_dir = self.generateTrajOutputDirectoryPath(traj, make_dirs=False)
        log.info("{:s} was removed during the Monte Carlo run, discarding it".format(str(traj.traj_id)))
        traj_file = os.path.join(traj_dir, traj.file_name + '_trajectory.pickle')
        try:
            if os.path.isfile(traj_file):
                saved_traj = loadPickle(traj_dir, os.path.basename(traj_file))
                if (saved_traj.traj_id == traj.traj_id) and (getTrajVersion(saved_traj) \
                    == getTrajVersion(traj)):
                    shutil.rmtree(traj_dir, ignore_errors=True)
        except Exception:
            pass
        return False



    def withdrawTrajectory(self, traj):
        """ Remove a solution which was just saved and recorded, but could not be completed, from the disk,
            the phase1 folder and the database, so that it can be published again later.

        Arguments:
            traj: [Trajectory] The trajectory to withdraw.
        """

        traj_file_path = os.path.join(traj.output_dir, traj.file_name + '_trajectory.pickle')
        traj_reduced = TrajectoryReduced(None, json_dict={'traj_id': traj.traj_id, 'jdt_ref': traj.jdt_ref, \
            'traj_file_path': traj_file_path, 'traj_version': getTrajVersion(traj)})
        self.removeTrajectory(traj_reduced, remove_phase1=True)

        # Delete the row instead of leaving it marked removed, so the next attempt is not rejected as stale
        self.trajectory_db.deleteTrajectoryById(traj.traj_id, traj_version=getTrajVersion(traj))



    def _holdsNewerVersion(self, traj_file_path, traj):
        """ Check if a trajectory file holds a newer solution of the same trajectory.

        Arguments:
            traj_file_path: [str] Path to the trajectory pickle.
            traj: [Trajectory object] Full or reduced trajectory.

        Return:
            [bool] True if the file has the same trajectory ID and a newer version.
        """

        traj_id = getattr(traj, 'traj_id', None)
        if (traj_id is None) or (not os.path.isfile(traj_file_path)):
            return False

        try:
            saved_traj = loadPickle(*os.path.split(traj_file_path))
        except Exception:
            return False

        return (getattr(saved_traj, 'traj_id', None) == traj_id) \
            and (getTrajVersion(saved_traj) > getTrajVersion(traj))



    def removeTrajectory(self, traj_reduced, remove_phase1=False):
        """ Remove the trajectory from the database and disk. A newer solution of the same trajectory is kept.

        Arguments:
            traj_reduced: [TrajectoryReduced object] The trajectory.

        Keyword arguments:
            remove_phase1: [bool] Also remove its queued input of the Monte Carlo phase. False by default.
        """

        # The newer solution can be in the same folder
        keep_folder = self._holdsNewerVersion(traj_reduced.traj_file_path, traj_reduced)

        # Delete on-disk folders in mcmode 2 (without a DB) while combined modes also remove the DB row below
        if self.mc_mode == MCMODE_PHASE2:
            if keep_folder:
                log.info('{} has a newer solution, keeping its folder'.format(traj_reduced.traj_id))
            elif os.path.isfile(traj_reduced.traj_file_path):
                traj_dir = os.path.dirname(traj_reduced.traj_file_path)
                shutil.rmtree(traj_dir, ignore_errors=True)
            elif hasattr(traj_reduced, 'pre_mc_longname'):
                traj_dir = os.path.dirname(traj_reduced.traj_file_path)
                base_dir = os.path.split(traj_dir)[0]
                traj_dir = os.path.join(base_dir, traj_reduced.pre_mc_longname)
                file_list = glob.glob(os.path.join(traj_dir, '*_trajectory.pickle'))
                if os.path.isdir(traj_dir) and (not any(self._holdsNewerVersion(file_path, traj_reduced) \
                    for file_path in file_list)):
                    self.deleteSolutionDir(traj_dir)
            return

        if (self.mc_mode & MCMODE_PHASE1 or self.mc_mode & MCMODE_CANDS) and remove_phase1:
            # Remove any matching solution from the phase1 folder, verifying traj_id so a rebuilt
            #   trajectory sharing the same folder name is not deleted
            if hasattr(traj_reduced, 'pre_mc_longname'):
                phase1_name = '{}_trajectory.pickle'.format(traj_reduced.pre_mc_longname)
            else:
                output_dir = os.path.split(traj_reduced.traj_file_path)[0]
                phase1_name = '{}_trajectory.pickle'.format(os.path.split(output_dir)[-1])
            phase1_traj = os.path.join(self.phase1_dir, phase1_name)
            if os.path.isfile(phase1_traj):
                same_traj = True
                if getattr(traj_reduced, 'traj_id', None) is not None:
                    try:
                        ph1_obj = loadPickle(self.phase1_dir, phase1_name)
                        if (getattr(ph1_obj, 'traj_id', None) != traj_reduced.traj_id) \
                            or (getTrajVersion(ph1_obj) > getTrajVersion(traj_reduced)):
                            same_traj = False
                    except Exception:
                        same_traj = False
                if same_traj:
                    try:
                        os.remove(phase1_traj)
                        log.info('removed phase1 file {}'.format(phase1_traj))
                    except Exception:
                        pass
            else:
                log.info('phase1 file {} not found'.format(phase1_traj))

        # Remove the trajectory folder from the disk
        if os.path.isfile(traj_reduced.traj_file_path) and (not keep_folder):
            traj_dir = os.path.dirname(traj_reduced.traj_file_path)
            shutil.rmtree(traj_dir, ignore_errors=True)
            if os.path.isfile(traj_reduced.traj_file_path):
                log.warning('unable to remove {}'.format(traj_dir))
            else:
                log.info('removed {} from disk'.format(traj_dir))

        # Also remove the folder the database points to, if a Monte Carlo run moved the trajectory since
        #   the given object was read, so the disk scan does not restore the removed trajectory
        traj_id = getattr(traj_reduced, 'traj_id', None)
        if (traj_id is not None) and (self.trajectory_db is not None):
            for traj_row in self.trajectory_db.getTrajById(self.output_dir, traj_id):
                cur_path = traj_row['traj_file_path']
                if (cur_path == traj_reduced.traj_file_path) or (not os.path.isfile(cur_path)):
                    continue

                # Remove the folder only if its pickle belongs to this trajectory
                try:
                    cur_traj = loadPickle(*os.path.split(cur_path))
                except Exception:
                    continue
                if (getattr(cur_traj, 'traj_id', None) == traj_id) \
                    and (getTrajVersion(cur_traj) <= getTrajVersion(traj_reduced)):
                    shutil.rmtree(os.path.dirname(cur_path), ignore_errors=True)
                    log.info('removed {} from disk'.format(os.path.dirname(cur_path)))

        self.trajectory_db.removeTrajectoryById(traj_reduced.traj_id, \
            traj_version=getTrajVersion(traj_reduced))



    def checkTrajIfFailed(self, traj):
        """ Check if the given trajectory has been computed with the same observations and failed before.

        Arguments:
            traj: [Trajectory object] Full trajectory object.

        Return:
            [bool] True if a matching failed trajectory exists.
        """

        if self.trajectory_db is None:
            return
        traj_reduced = TrajectoryReduced(None, traj_obj=traj)
        return self.trajectory_db.checkTrajIfFailed(traj_reduced)



    def loadFullTraj(self, traj_reduced):
        """ Load the full trajectory object corresponding to a reduced trajectory object.

        Arguments:
            traj_reduced: [TrajectoryReduced object] Reduced trajectory descriptor.

        Return:
            traj: [Trajectory object] Loaded trajectory, or None if not found.
        """

        # Generate the path to the output directory
        output_dir = self.generateTrajOutputDirectoryPath(traj_reduced)
        phase1_name = os.path.split(output_dir)[-1] + '_trajectory.pickle'

        # Get the file name
        file_name = os.path.basename(traj_reduced.traj_file_path)

        # Try loading a full trajectory, first from the standard output area, then from the phase-1 folders
        full_traj_loc = os.path.join(output_dir, file_name)
        if not os.path.isfile(full_traj_loc):
            full_traj_loc = os.path.join(self.phase1_dir, phase1_name)
        if not os.path.isfile(full_traj_loc):
            full_traj_loc = os.path.join(self.phase1_dir, 'processed', phase1_name)
        if not os.path.isfile(full_traj_loc):
            log.info('File {} not found!'.format(full_traj_loc))
            return None

        try:
            traj = loadPickle(*os.path.split(full_traj_loc))

            # Check if the traj object as fixed time offsets
            if not hasattr(traj, 'fixed_time_offsets'):
                traj.fixed_time_offsets = {}

            # Check if it has the cutff for timing models
            if not hasattr(traj, 'l_bfgs_b_cutoff'):
                traj.l_bfgs_b_cutoff = 7

            return traj

        except FileNotFoundError:
            log.info('File {} not found!'.format(full_traj_loc))

            return None



    def _retirePhase1Input(self, pick, traj):
        """ Move a queued phase 1 input to processed/, unless a newer solution was published under its name.
            The caller holds the publication lock.

        Arguments:
            pick: [str] File name of the input in the phase 1 folder.
            traj: [Trajectory object] The trajectory whose input is retired.

        Return:
            [bool] True if the input was retired, False if it now holds another trajectory or version.
        """

        # Keep the input if it was replaced after it was loaded
        try:
            current_traj = loadPickle(self.phase1_dir, pick)
        except Exception:
            current_traj = None

        current_traj_id = getattr(current_traj, 'traj_id', None)
        if (current_traj_id != traj.traj_id) or (getTrajVersion(current_traj) != getTrajVersion(traj)):
            log.info('{} was replaced by {}, keeping it queued'.format(traj.traj_id, current_traj_id))
            return False

        # Keep the input of a newer solution which was already processed
        processed_dir = os.path.join(self.phase1_dir, 'processed')
        if self._holdsNewerVersion(os.path.join(processed_dir, pick), traj):
            os.remove(os.path.join(self.phase1_dir, pick))
        else:
            safeCopyOrMove(pick, self.phase1_dir, processed_dir, move=True)

        return True



    def _recoverUnclaimedPhase1Input(self, pick, traj, locked=False):
        """ Handle a queued phase 1 input whose trajectory could not be claimed: retire the input of a removed
            or replaced trajectory, re-insert and claim a trajectory whose row is missing, or skip it.

        Arguments:
            pick: [str] File name of the input in the phase 1 folder.
            traj: [Trajectory object] Trajectory loaded from the input.

        Keyword arguments:
            locked: [bool] True if the caller already holds lockPublication(). False by default.

        Return:
            [bool] True if the trajectory was re-inserted and claimed, False otherwise.
        """

        # Hold the publication lock, so a solution published at the same time is neither replaced by the
        #   re-inserted row nor retired with the old input
        lock_file = None
        if not locked:
            _, lock_file = self.lockPublication()
        try:

            row_status = self.trajectory_db.getTrajStatus(traj.traj_id, traj_version=getTrajVersion(traj))

            # The input of a removed or replaced trajectory is retired, so it does not block newer work
            if (row_status == 0) or self.trajectory_db.hasNewerVersion(traj):
                log.info('{} was removed or replaced, retiring its input'.format(traj.traj_id))
                self._retirePhase1Input(pick, traj)
                return False

            # The row, or the one of the older solution which this one replaces, is claimed by another worker
            if (row_status is not None) or self.trajectory_db.isBeingProcessed(traj.traj_id):
                log.info('{} could not be claimed, skipped for now'.format(traj.traj_id))
                return False

            # If the database row is missing, check whether another active row took its jdt_ref
            #   (superseded) or the row was purged/missing (re-insert from the pickle and claim it)
            other_rows = self.trajectory_db.dbhandle.execute( \
                'select traj_id from trajectories where jdt_ref=? and traj_id<>? and status>=1', \
                (traj.jdt_ref, traj.traj_id)).fetchall()
            if other_rows:
                log.info('{} was replaced at the same jdt_ref, retiring its input'.format(traj.traj_id))
                self._retirePhase1Input(pick, traj)
                return False

            log.info('{} missing from trajectories database, re-inserting from input'.format(traj.traj_id))
            self.addTrajectory(traj)
            if not self.trajectory_db.markBeingProcessed(traj.traj_id, traj_version=getTrajVersion(traj)):
                log.info('{} could not be claimed after re-insert, skipped for now'.format(traj.traj_id))
                return False

        finally:
            if lock_file is not None:
                self.unlockPublication(lock_file)

        return True



    def loadPhase1Trajectories(self):
        """ Load phase 1 intersecting-planes trajectories waiting for Monte Carlo uncertainty estimation.

        Return:
            (dt_beg, dt_end): [tuple] Earliest and latest UTC datetime of the loaded trajectories, or
                (None, None) when none are queued.
        """

        pickles = glob.glob1(self.phase1_dir, "*_trajectory.pickle")
        pickles.sort()
        self.phase1Trajectories = []
        if len(pickles) == 0:
            return None, None
        dt_beg = datetime.datetime.strptime(pickles[0][:15], \
            '%Y%m%d_%H%M%S').replace(tzinfo=datetime.timezone.utc)
        dt_end = datetime.datetime.strptime(pickles[-1][:15], \
            '%Y%m%d_%H%M%S').replace(tzinfo=datetime.timezone.utc)
        use_pub_lock = (not self.isRemoteChild()) and (self.trajectory_db is not None)
        for pick in pickles:

            # Stop at max_trajs accepted inputs in auto mode, the rest are picked up on the next pass
            if self.auto_mode and (len(self.phase1Trajectories) >= self.max_trajs):
                break

            # Hold the publication lock across loading, observation validation, and claiming on the parent
            lock_file = None
            try:
                if use_pub_lock:
                    _, lock_file = self.lockPublication()

                traj = loadPickle(self.phase1_dir, pick)
                if not isinstance(traj, Trajectory):
                    continue

                if (self.trajectory_db is not None) and self.trajectory_db.isBeingProcessed(traj.traj_id, \
                    traj_version=getTrajVersion(traj)):
                    continue

                traj_dir = self.generateTrajOutputDirectoryPath(traj, make_dirs=False)

                # Add the filepath if not present so we can remove updated trajectories
                if not hasattr(traj, 'traj_file_path'):
                    # Stored filename includes the millisecs and countries, to help make it unique
                    #   so we need to chop that off again to set up the true pickle name
                    real_pick_name = pick[:15] + '_trajectory.pickle'
                    traj.traj_file_path = os.path.join(traj_dir, real_pick_name)

                if not hasattr(traj, 'longname'):
                    traj.longname = os.path.split(traj_dir)[-1]

                if not hasattr(traj, 'pre_mc_longname'):
                    traj.pre_mc_longname = os.path.split(traj_dir)[-1]

                # Check if the traj object has fixed time offsets
                if not hasattr(traj, 'fixed_time_offsets'):
                    traj.fixed_time_offsets = {}

                # Verify observation identity before claiming so an obsolete same-ID input never claims an
                #   augmented row, while missing or removed rows still flow through recovery
                if use_pub_lock:
                    row_status = self.trajectory_db.getTrajStatus(traj.traj_id, \
                        traj_version=getTrajVersion(traj))
                    if row_status in (1, 2):
                        traj_obs = set((getattr(traj, 'obs_ids', None) or []) \
                            + (getattr(traj, 'ign_obs_ids', None) or [])) or None
                        if (traj_obs is not None) and self.isSupersededTrajectory(traj.traj_id, \
                            obs_ids=traj_obs, traj_version=getTrajVersion(traj)):
                            log.info('{} input is superseded by a newer solution, retiring'.format( \
                                traj.traj_id))
                            self._retirePhase1Input(pick, traj)
                            continue

                # Take only the work which this process could claim, e.g. not an input which another worker
                #   has claimed (a child node has no rows to claim)
                if use_pub_lock and (not self.trajectory_db.markBeingProcessed(traj.traj_id, \
                    traj_version=getTrajVersion(traj))):
                    if not self._recoverUnclaimedPhase1Input(pick, traj, locked=True):
                        continue

                # Remember the exact queued input name so remote receipts match the dispatched file name
                traj.phase1_input_name = pick

                self.phase1Trajectories.append(traj)
                log.info('loaded {}'.format(traj.traj_id))
            except Exception as e:
                # If the file couldn't be read, then skip it for now - we'll get it in the next pass
                log.info('File {} skipped for now'.format(pick))
                log.info(e)
            finally:
                if lock_file is not None:
                    self.unlockPublication(lock_file)
        return dt_beg, dt_end



    def loadCandidates(self, verbose=False):
        """ Load queued candidate groups from the candidates folder for phase 1 solving. """

        candidate_trajectories = []
        self.loaded_cand_rebuilds = {}
        self.loaded_cand_assignments = {}
        self.loaded_cand_files = {}

        # Get a list of candidates, sort them to ensure we process
        #   the oldest data first
        candidates = glob.glob1(self.candidate_dir, '*.pickle')
        candidates.sort()

        for fil in candidates:

            # Stop at max_trajs accepted candidates in auto mode, the rest are picked up on the next pass
            if self.auto_mode and (len(candidate_trajectories) >= self.max_trajs):
                break

            if '.pickle' not in fil:
                continue
            cand_key = stripDispatchToken(fil)
            if self.candidate_db and self.candidate_db.isBeingProcessed(cand_key):
                continue
            try:
                loadedpickle = loadPickle(self.candidate_dir, fil)
                rebuild_info, assignment = None, None
                if isinstance(loadedpickle, dict) and isinstance(loadedpickle.get('observations'), list):
                    obs_list = loadedpickle['observations']
                    rebuild_info = loadedpickle.get('rebuild')
                    assignment = loadedpickle.get('assignment')
                elif isinstance(loadedpickle, list):
                    obs_list = loadedpickle
                else:
                    log.info('malformed candidate {}'.format(fil))
                    continue

                if len(obs_list) == 0:
                    log.info('empty candidate {}'.format(fil))
                    continue

                # Take the time of the earliest retained detection, as the candidate ID does, as the shared
                #   reference time may belong to an observation removed from the candidate
                pickle_dt = jd2Date(obs_list[0][0].jdt_ref, \
                    dt_obj=True).replace(tzinfo=datetime.timezone.utc)
                met_dts = [entry[1].reference_dt for entry in obs_list \
                    if getattr(entry[1], 'reference_dt', None) is not None]
                first_dt = pickle_dt
                if met_dts:
                    first_dt = min(met_dts)
                    if first_dt.tzinfo is None:
                        first_dt = first_dt.replace(tzinfo=datetime.timezone.utc)

                # Check the date of the event here to make sure its inside the window, using the beginning of
                #   the window only outside the auto mode, which also solves the older queued candidates
                if self.dt_range and ((first_dt > self.dt_range[1]) \
                    or ((not self.auto_mode) and (first_dt < self.dt_range[0]))):
                    log.info('skipping {} as outside date range'.format(fil))
                    continue

                # Claim the candidate, adding its row first if the database has none, e.g. when the
                #   candidate was found by another process or node, or the row was purged
                if self.candidate_db and (not self.isRemoteChild()):
                    if not self.candidate_db.markBeingProcessed(cand_key):
                        claimed = False
                        cand_id_base = os.path.splitext(cand_key)[0]
                        if not self.candidate_db.hasCandidate(cand_id_base):

                            # A row added at the same time by the candidate finder is claimed all the same,
                            #   and the claim stays the only lock between the solvers
                            cand_obs_ids = [getattr(entry[0], 'id', None) for entry in obs_list \
                                if getattr(entry[0], 'id', None) is not None]
                            self.candidate_db.checkAndAddCand(cand_id_base, pickle_dt.timestamp(), \
                                cand_obs_ids)
                            claimed = self.candidate_db.markBeingProcessed(cand_key)
                        if not claimed:
                            log.info('{} could not be claimed, skipped for now'.format(fil))
                            continue
                cand_idx = len(candidate_trajectories)
                candidate_trajectories.append(obs_list)
                self.loaded_cand_files[cand_idx] = fil
                if rebuild_info is not None:
                    self.loaded_cand_rebuilds[cand_idx] = rebuild_info
                if assignment is not None:
                    self.loaded_cand_assignments[cand_idx] = assignment

            except Exception as e:
                log.info('Candidate {} unable to be loaded, possibly not a candidate file'.format(fil))
                log.info(e)
        log.info("-----------------------")
        log.info('LOADED {} CANDIDATES'.format(len(candidate_trajectories)))
        log.info("-----------------------")

        return candidate_trajectories



    def markCandAsProcessed(self, cand_id, verbose=False, pickle_name=None):
        """ Clear the being-processed flag and move the candidate pickle to the processed folder. """

        if pickle_name is None:
            pickle_name = '{}.pickle'.format(cand_id)
        targ_dir = os.path.join(self.candidate_dir, 'processed')
        if verbose:
            log.info('moving {} from {} to {}'.format(pickle_name, self.candidate_dir, targ_dir))
        safeCopyOrMove(pickle_name, self.candidate_dir, targ_dir, move=True)
        if self.candidate_db:
            self.candidate_db.unmarkBeingProcessed(cand_id)



    def markTrajAsProcessed(self, traj):
        """ Clear the being-processed flag and retire the trajectory input only if the queued pickle still
            belongs to this trajectory.

        Arguments:
            traj: [Trajectory object] Trajectory that finished Monte Carlo processing.
        """

        # Hold the publication lock, so a newer solution cannot replace the input between the check and the
        #   move
        _, lock_file = self.lockPublication()
        try:
            self.retirePhase1Input(traj)
        finally:
            self.unlockPublication(lock_file)

        traj_obs = set((getattr(traj, 'obs_ids', None) or []) + (getattr(traj, 'ign_obs_ids', None) or []))
        if self.trajectory_db and (not self.isSupersededTrajectory(traj.traj_id, \
            obs_ids=traj_obs if traj_obs else None, traj_version=getTrajVersion(traj))):
            self.trajectory_db.unmarkBeingProcessed(traj.traj_id, traj_version=getTrajVersion(traj))



    def retirePhase1Input(self, traj):
        """ Move the input of a finished Monte Carlo run out of the queue, unless the queued file belongs to a
            newer solution. The publication lock has to be held.

        Arguments:
            traj: [Trajectory object] Trajectory that finished Monte Carlo processing.
        """

        pickle_name = getattr(traj, 'phase1_input_name', None) \
            or '{}_trajectory.pickle'.format(traj.longname)
        targ_dir = os.path.join(self.phase1_dir, 'processed')
        src_file = os.path.join(self.phase1_dir, pickle_name)
        targ_file = os.path.join(targ_dir, pickle_name)

        # Only retire the queued phase1 input if it still holds this trajectory (and has not been augmented
        #   with more observations), so a discarded MC run never retires a newer input
        if not os.path.isfile(src_file):
            return

        traj_obs = set((getattr(traj, 'obs_ids', None) or []) + (getattr(traj, 'ign_obs_ids', None) or []))
        expected_id = getattr(traj, 'traj_id', None)
        if expected_id is not None:
            try:
                src_obj = loadPickle(self.phase1_dir, pickle_name)
                src_id = getattr(src_obj, 'traj_id', None)
                src_obs = set((getattr(src_obj, 'obs_ids', None) or []) \
                    + (getattr(src_obj, 'ign_obs_ids', None) or []))
                if (src_id not in (None, expected_id)) or (traj_obs and (traj_obs < src_obs)) \
                    or (getTrajVersion(src_obj) > getTrajVersion(traj)):
                    log.info('phase1 input {} belongs to a newer solution, not retiring it for {}'.format( \
                        pickle_name, expected_id))
                    return
            except Exception:
                pass

        # A successful Monte Carlo run has already saved the completed trajectory under this name, which must
        #   not be overwritten by the input, so only remove the input then
        if os.path.isfile(targ_file) and (os.path.getmtime(targ_file) >= os.path.getmtime(src_file)):
            try:
                os.remove(src_file)
            except Exception:
                log.warning("unable to remove {:s}".format(src_file))
        else:
            safeCopyOrMove(pickle_name, self.phase1_dir, targ_dir, move=True)



    def removeCandidate(self, traj_reduced, verbose=False):
        """ Remove a candidate from the candidates folder and mark it logically deleted in the database.

        Arguments:
            traj_reduced: [TrajectoryReduced object] Reduced trajectory identifying the candidate.

        Keyword arguments:
            verbose: [bool] Log candidate removal. False by default.

        Return:
            [bool] True if the candidate was removed, False otherwise.
        """

        if not self.candidate_db:
            log.warning('candidate db not open')
            return False

        self.candidate_db.removeCandidate(traj_reduced.cand_id)

        for cand_file in ['{}.pickle'.format(traj_reduced.cand_id), \
                '{}_trajectory.pickle'.format(traj_reduced.cand_id)]:
            if os.path.isfile(os.path.join(self.candidate_dir, cand_file)):
                safeCopyOrMove(cand_file, self.candidate_dir, os.path.join(self.candidate_dir, 'processed'), \
                    move=True)
        return True



    def _removeDbWithSidecars(self, db_path):
        """ Remove a merged SQLite database file and any optional WAL/SHM sidecar files.

        Arguments:
            db_path: [str] Path to the SQLite database file.
        """

        try:
            if os.path.isfile(db_path):
                os.remove(db_path)
        except FileNotFoundError:
            pass
        except Exception:
            log.warning('unable to remove merged remote database {}, will try again later'.format(db_path))

        for suffix in ('-wal', '-shm'):
            sidecar = '{}{}'.format(db_path, suffix)
            if os.path.isfile(sidecar):
                try:
                    os.remove(sidecar)
                except FileNotFoundError:
                    pass
                except Exception:
                    log.warning('unable to remove sidecar file {}'.format(sidecar))



    def _quarantineBadUpload(self, src_path, quarantine_dir, name=None):
        """ Move an unloadable or corrupt upload file or folder into a rejected quarantine folder so it does
            not crash or block subsequent passes.

        Arguments:
            src_path: [str] File or directory to quarantine.
            quarantine_dir: [str] Destination quarantine directory.

        Keyword arguments:
            name: [str] Preferred destination name. Basename of src_path by default.
        """

        if not os.path.exists(src_path):
            return
        os.makedirs(quarantine_dir, exist_ok=True)
        base_name = name if name else os.path.basename(src_path)
        targ = os.path.join(quarantine_dir, base_name)
        if os.path.exists(targ):
            targ = os.path.join(quarantine_dir, '{}_{}'.format(base_name, uuid.uuid4().hex[:8]))
        try:
            shutil.move(src_path, targ)
            log.warning('quarantined unloadable upload to {}'.format(targ))
        except Exception:
            if os.path.isdir(src_path):
                shutil.rmtree(src_path, ignore_errors=True)
            else:
                try:
                    os.remove(src_path)
                except Exception:
                    pass



    def _retireQuarantinedImport(self, files_dir, folder_name):
        """ Retire the pending imported rows of a trajectory whose last uploaded payload was quarantined, and
            free their observations.

        Arguments:
            files_dir: [str] Upload folder of the node.
            folder_name: [str] Name of the trajectory folder.
        """

        if self.trajectory_db is None:
            return

        if not self._scanAndRetireImport(files_dir, folder_name):

            # Try again on the next import pass, also after a restart
            self._setDeferredRetirement(files_dir, folder_name, True)
            return

        self._setDeferredRetirement(files_dir, folder_name, False)



    def _setDeferredRetirement(self, files_dir, folder_name, deferred):
        """ Add or remove a trajectory folder in the list of retirements to try again, kept in a file in the
            database folder.

        Arguments:
            files_dir: [str] Upload folder of the node.
            folder_name: [str] Name of the trajectory folder.
            deferred: [bool] Add the folder if True, remove it if False.
        """

        list_path = os.path.join(self.db_dir, DEFERRED_RETIRE_FILE)
        entries = self._loadDeferredRetirements()
        entry = [files_dir, folder_name]
        if deferred and (entry not in entries):
            entries.append(entry)
        elif (not deferred) and (entry in entries):
            entries.remove(entry)
        else:
            return

        try:
            writeTextAtomic(list_path, json.dumps(entries))
        except OSError as e:
            log.warning('unable to write {}: {}'.format(list_path, e))



    def _loadDeferredRetirements(self):
        """ Load the list of retirements of quarantined imports to try again.

        Return:
            [list] A list of [files_dir, folder_name] entries.
        """

        try:
            with open(os.path.join(self.db_dir, DEFERRED_RETIRE_FILE)) as f:
                return [list(entry) for entry in json.load(f)]
        except (OSError, ValueError, TypeError):
            return []



    def _retryDeferredRetirements(self):
        """ Try again the retirements of quarantined imports which were put off because a node folder could
            not be read.
        """

        for files_dir, folder_name in self._loadDeferredRetirements():
            self._retireQuarantinedImport(files_dir, folder_name)



    def _scanAndRetireImport(self, files_dir, folder_name):
        """ Retire the pending imported rows of a trajectory if no payload of it is left on any node.

        Arguments:
            files_dir: [str] Upload folder of the node.
            folder_name: [str] Name of the trajectory folder.

        Return:
            [bool] False if a node folder could not be read and the rows were kept, True otherwise.
        """

        # Keep the rows while another payload of the same trajectory waits to be imported, from this node or
        #   from any other one
        pending_names = [folder_name, folder_name + '_trajectory.pickle']
        node_dirs = [files_dir]
        if self.remote_data_handler is not None:

            # The folders of a node which was unavailable when the configuration was read are not known
            if getattr(self.remote_data_handler, 'unavailable_nodes', None):
                return False

            node_dirs += [os.path.join(node.dirpath, 'files') for node in \
                self.remote_data_handler.getAllRemoteNodes()]
        pending_dirs = []
        for node_dir in node_dirs:
            pending_dirs += [os.path.join(node_dir, 'trajectories'), os.path.join(node_dir, 'phase1')]
        for pending_dir in pending_dirs:

            # Keep the rows if a folder which may hold a payload cannot be read now
            try:
                entries = os.listdir(pending_dir)
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                return False

            # A payload being installed, or still being uploaded under its temporary transfer name, is pending
            for entry in entries:
                if any((entry == name) or entry.startswith(name + '.importing_') \
                    or entry.startswith(name + '.filepart') for name in pending_names):
                    return True

        # Drop the trajectory from the snapshots kept for a later merge, as nothing of it is left to install
        self._dropFromSnapshots(files_dir, folder_name)

        for traj_id, traj_file_path, obs_ids, traj_version in \
            self.trajectory_db.getImportingTrajectories(folder_name):

            # Keep a row whose solution is already installed or queued
            if self._installedPayloadMatches(traj_id, traj_file_path, obs_ids, traj_version=traj_version):
                continue

            if self.trajectory_db.retireImportedTrajectory(traj_id, traj_version=traj_version):
                log.info("{:s} has no usable upload left, retiring it".format(str(traj_id)))
                self.releaseUnusedObservations(obs_ids)

        return True



    def _installedPayloadMatches(self, traj_id, traj_file_path, obs_ids, traj_version=1):
        """ Check if the installed trajectory file or the queued phase1 input in the folder of a trajectory
            is that trajectory, and not an older solution of the same meteor saved in the same folder.

        Arguments:
            traj_id: [str] Trajectory ID.
            traj_file_path: [str] Path to the trajectory pickle relative to the output directory.
            obs_ids: [list] IDs of the used and ignored observations of the trajectory.

        Keyword arguments:
            traj_version: [int] Version of the solution. 1 by default.

        Return:
            [bool] True if an installed file holds this version of the trajectory with the same observations.
        """

        traj_file = localPath(self.output_dir, traj_file_path)
        phase1_name = os.path.basename(os.path.dirname(traj_file)) + '_trajectory.pickle'
        file_list = [traj_file] + [os.path.join(self.phase1_dir, name) for name in [phase1_name, \
            phase1_name + '_processing']]

        for file_path in file_list:
            if not os.path.isfile(file_path):
                continue

            try:
                traj = loadPickle(*os.path.split(file_path))
            except Exception:
                continue

            if (getattr(traj, 'traj_id', None) != traj_id) or (getTrajVersion(traj) != traj_version):
                continue

            # Compare the observations if the file lists them
            file_obs = getattr(traj, 'obs_ids', None)
            if (file_obs is not None) and obs_ids \
                and (set(list(file_obs) + list(getattr(traj, 'ign_obs_ids', None) or [])) != set(obs_ids)):
                continue

            return True

        return False



    def _activateInstalledImports(self):
        """ Activate the pending imported rows whose trajectory file or phase1 input is already installed,
            e.g. by another importer which stopped before it activated them.
        """

        if self.trajectory_db is None:
            return

        for traj_id, traj_file_path, obs_ids, traj_version in self.trajectory_db.getImportingTrajectories():
            if self._installedPayloadMatches(traj_id, traj_file_path, obs_ids, traj_version=traj_version):
                if self.trajectory_db.activateImportedTrajectory(traj_id, traj_version=traj_version):
                    log.info("{:s} is installed, activating it".format(str(traj_id)))



    def _makeImportClaimName(self, base_name):
        """ Build an atomic import-claim filename embedding the owner PID and claim timestamp.

        Arguments:
            base_name: [str] Original file or folder name (or full path) being claimed.

        Return:
            [str] Claimed name with .importing_<pid>_<epoch>_<rand> suffix.
        """

        claim_name = '{}.importing_{}_{}_{}'.format(base_name, os.getpid(), int(time.time()), \
            uuid.uuid4().hex[:8])

        # Keep the claim protected from the recovery until the end of the import pass
        if getattr(self, 'import_claims_in_flight', None) is None:
            self.import_claims_in_flight = set()
        self.import_claims_in_flight.add(os.path.basename(claim_name))

        return claim_name



    def _recoverStaleImports(self, parent_dir, max_age_s=3600):
        """ Restore any stale .importing_* entries left behind by a crashed importer, or by an import pass of
            this process which could not give them back.

        Arguments:
            parent_dir: [str] Directory to scan for stale import claims.

        Keyword arguments:
            max_age_s: [float] Age threshold in seconds measured from claim time. 3600 by default.
        """

        if not os.path.isdir(parent_dir):
            return
        cutoff = time.time() - max_age_s
        claims_in_flight = getattr(self, 'import_claims_in_flight', None) or set()
        try:
            entries = os.listdir(parent_dir)
        except OSError:
            return
        for entry in entries:
            if '.importing_' not in entry:
                continue
            orig_name, claim_suffix = entry.split('.importing_', 1)
            parts = claim_suffix.split('_')
            claim_ts = None
            if len(parts) >= 3:
                try:
                    claim_ts = float(parts[1])
                except ValueError:
                    claim_ts = None

            # Never reclaim the entries of the import pass of this process which is still running
            if entry in claims_in_flight:
                continue

            full_path = os.path.join(parent_dir, entry)
            try:
                if claim_ts is None:
                    claim_ts = os.stat(full_path).st_mtime
                if claim_ts < cutoff:
                    orig_path = os.path.join(parent_dir, orig_name)
                    if not os.path.exists(orig_path):
                        os.rename(full_path, orig_path)
            except OSError:
                pass



    def _recoverUndispatchedCands(self):
        """ Release the remote claims of the candidates in the local queue which are on no child node. """

        if self.candidate_db is None:
            return

        for full_name in glob.glob(os.path.join(self.candidate_dir, '*.pickle')):
            base_cand = stripDispatchToken(os.path.basename(full_name))
            owner = self.candidate_db.getClaimOwner(base_cand)
            if (owner is None) or (owner == 'local'):
                continue

            if not self._isCandDispatchedAnywhere(base_cand):
                log.warning("releasing the claim of {} on {} which never received it".format(base_cand, \
                    owner))
                self.candidate_db.unmarkBeingProcessed(base_cand)



    def _dropFromSnapshots(self, files_dir, folder_name):
        """ Remove the rows of the trajectories in the given folder from the database snapshots waiting in the
            upload folder of a node, and remove a snapshot left without rows.

        Arguments:
            files_dir: [str] Upload folder of the node.
            folder_name: [str] Name of the trajectory folder.
        """

        for snapshot_path in glob.glob(os.path.join(files_dir, 'trajectories*.db')):
            if '.importing_' in os.path.basename(snapshot_path):
                continue

            try:
                con = sqlite3.connect(snapshot_path, timeout=30.0)
                rows = con.execute('select traj_id, traj_file_path from trajectories').fetchall()
                drop_ids = [traj_id for traj_id, traj_file_path in rows if traj_file_path \
                    and (pathlib.PurePosixPath(storedPath(traj_file_path)).parent.name == folder_name)]
                if drop_ids:
                    con.execute('delete from trajectories where traj_id in ({})'.format( \
                        ','.join(['?']*len(drop_ids))), drop_ids)
                    con.commit()
                    log.info("{:s} has no usable upload left, dropping it from {:s}".format(folder_name, \
                        os.path.basename(snapshot_path)))
                empty = drop_ids and (len(drop_ids) == len(rows)) and (con.execute( \
                    'select count(*) from failed_trajectories').fetchone()[0] == 0)
                con.close()
            except Exception as e:
                log.warning('unable to update the snapshot {}: {}'.format(snapshot_path, e))
                continue

            if empty:
                self._removeDbWithSidecars(snapshot_path)



    def _keepSnapshotRows(self, snapshot_path, traj_ids):
        """ Remove all rows but the given trajectories from an uploaded database snapshot.

        Arguments:
            snapshot_path: [str] Path to the snapshot.
            traj_ids: [set] IDs of the trajectories to keep.
        """

        try:
            con = sqlite3.connect(snapshot_path, timeout=30.0)
            id_list = list(traj_ids)
            con.execute('delete from trajectories where traj_id not in ({})'.format( \
                ','.join(['?']*len(id_list))), id_list)
            con.execute('delete from failed_trajectories')
            con.commit()
            con.close()
        except Exception as e:
            log.warning('unable to reduce the snapshot {}: {}'.format(snapshot_path, e))



    def _isCandDispatchedAnywhere(self, base_cand_name):
        """ Check whether any dispatch of the given candidate is still queued or in progress on any remote
            child node.

        Arguments:
            base_cand_name: [str] Base candidate pickle file name (without dispatch token).

        Return:
            [bool] True if a matching dispatched candidate exists on any remote node.
        """

        if (not self.remote_data_handler) or (not self.remote_data_handler.initialised):
            return False
        base_clean = stripDispatchToken(base_cand_name)
        for node in self.remote_data_handler.getAllRemoteNodes():
            for sub in (os.path.join('files', 'candidates'), \
                    os.path.join('files', 'candidates', 'inprogress')):
                qdir = os.path.join(node.dirpath, sub)
                if not os.path.isdir(qdir):
                    continue
                try:
                    for fname in os.listdir(qdir):
                        if fname.endswith('.pickle') and (stripDispatchToken(fname) == base_clean):
                            return True
                except OSError:
                    pass
        return False



    def moveUploadedData(self, verbose=False):
        """ Move uploaded child results into the parent output tree and merge uploaded SQLite databases. """

        if (not self.remote_data_handler) or (not self.remote_data_handler.initialised) \
            or (self.remote_data_handler.mode != 'parent'):
            return False

        if self.observations_db is None or self.trajectory_db is None:
            return False

        # Import in one process at a time, as concurrent importers could install different solutions of the
        #   same meteor into the same folder
        locked, lock_file = self.lockPublication(wait=False)
        if not locked:
            log.info('another process is importing the uploaded data, skipping')
            return True

        try:
            return self._importUploadedData(verbose=verbose)
        finally:
            # The claims this pass did not give back are abandoned, so they are recovered once they are stale
            self.import_claims_in_flight = set()

            self.unlockPublication(lock_file)



    def lockPublication(self, wait=True):
        """ Take the lock which lets one process at a time import uploaded solutions or publish local ones.

        Keyword arguments:
            wait: [bool] Wait until the lock is free if True, otherwise return at once. True by default.

        Return:
            (locked, lock_file):
                - locked: [bool] False if another process holds the lock, True otherwise.
                - lock_file: [file] Open lock file to pass to unlockPublication(), or None.
        """

        locked, lock_file = lockFile(os.path.join(self.db_dir, '.import.lock'), wait=wait)

        # A change which is still open once the lock is free belongs to a process which stopped
        if locked:
            self.recoverPublications()

        return locked, lock_file



    def unlockPublication(self, lock_file):
        """ Release the lock taken with lockPublication().

        Arguments:
            lock_file: [file] Open lock file returned by lockPublication(), or None.
        """

        unlockFile(lock_file)



    def recoverAtStart(self):
        """ Finish or undo at the start the changes which a stopped process left open. """

        if self.trajectory_db.getJournalEntries():
            _, lock_file = self.lockPublication()
            self.unlockPublication(lock_file)



    def getStagedDir(self, entry):
        """ Folder in which a solution is written before it is moved into its place. It is in a hidden folder
            of the same day, so both are on the same disk and moving it is one operation. The reports and the
            disk checks skip the hidden folders.

        Arguments:
            entry: [dict] Journal entry of the solution.

        Return:
            [str] Path to the folder.
        """

        day_dir = os.path.dirname(os.path.dirname(localPath(self.output_dir, entry['traj_file_path'])))

        return os.path.join(day_dir, STAGING_DIR_PREFIX + entry['staging_name'], 'solution')



    def removeOldStagedDir(self, hidden_dir):
        """ Delete a hidden folder in which a solution was written if it is old and the journal has no open
            changes, e.g. when the databases were deleted after a crash. The publication lock has to be held.

        Arguments:
            hidden_dir: [str] Path to the hidden folder.
        """

        try:
            if (time.time() - os.path.getmtime(hidden_dir) > STAGING_MAX_AGE) \
                and (not self.trajectory_db.getJournalEntries()):
                log.info("   - removing {}, which was never published".format(hidden_dir))
                shutil.rmtree(hidden_dir, ignore_errors=True)
        except OSError as e:
            log.warning("unable to check {}: {}".format(hidden_dir, e))



    def isSolutionDir(self, traj_dir):
        """ Check if a path is a folder of a solution, i.e. trajectories/YYYY/YYYYMM/YYYYMMDD/<name>.

        Arguments:
            traj_dir: [str] Path to the folder.

        Return:
            [bool] True if it is.
        """

        return re.fullmatch(SOLUTION_DIR_PATTERN, self.relativeTrajPath(traj_dir)) is not None



    def deleteSolutionDir(self, traj_dir):
        """ Delete the folder of a solution and nothing else, as a damaged path can point to a folder with
            many of them.

        Arguments:
            traj_dir: [str] Path to the folder.
        """

        if self.isSolutionDir(traj_dir):
            shutil.rmtree(traj_dir, ignore_errors=True)
        else:
            log.warning("not deleting {}, which is not the folder of a solution".format(traj_dir))



    def beginPublication(self, traj, orig_traj=None, matched_obs=None, monte_carlo=False, geocentric=False, \
        queue_input=False):
        """ Write down in the journal that a solution is about to be published, before anything is changed, so
            the publication can be finished or undone if the process stops, see recoverPublications(). The
            publication lock has to be held.

        Arguments:
            traj: [Trajectory object] The new solution.

        Keyword arguments:
            orig_traj: [Trajectory object] Full or reduced trajectory which is replaced. None by default.
            matched_obs: [list] Tuples which hold the observations to pair in their second element. None by
                default.
            monte_carlo: [bool] The solution is from the Monte Carlo stage, so it keeps its database row.
                False by default.
            geocentric: [bool] The solution is in the queue of the geocentric pipeline already, so only the
                replaced one has to be removed. False by default.
            queue_input: [bool] The solution is queued for the Monte Carlo stage. False by default.

        Return:
            [bool] True if the journal was written, False otherwise.
        """

        traj_path = os.path.join(self.generateTrajOutputDirectoryPath(traj), \
            traj.file_name + '_trajectory.pickle')

        # Describe the replaced solution, which is also the input of the Monte Carlo stage
        replaced = None
        if orig_traj is not None:
            replaced = {'traj_id': orig_traj.traj_id, 'traj_version': getTrajVersion(orig_traj), \
                'traj_file_path': self.relativeTrajPath(orig_traj.traj_file_path), \
                'pre_mc_longname': orig_traj.pre_mc_longname, \
                'longname': getattr(orig_traj, 'longname', None), \
                'phase1_input_name': getattr(orig_traj, 'phase1_input_name', None), \
                'obs_ids': getattr(orig_traj, 'obs_ids', None) or [], \
                'ign_obs_ids': getattr(orig_traj, 'ign_obs_ids', None) or []}

        entry = {'kind': 'geocentric' if geocentric else 'solution', 'mc_mode': self.mc_mode, \
            'traj_id': traj.traj_id, 'traj_version': getTrajVersion(traj), 'jdt_ref': float(traj.jdt_ref), \
            'traj_file_path': self.relativeTrajPath(traj_path), 'staging_name': uuid.uuid4().hex[:8], \
            'complete': geocentric, 'monte_carlo': monte_carlo, 'queue_input': queue_input, \
            'replaced': replaced, \
            'obs_ids': [obs_entry[1].id for obs_entry in matched_obs or []]}

        entry_id = self.trajectory_db.addJournalEntry(entry)
        if entry_id is None:
            return False

        self.publication = (entry_id, entry)

        return True



    def confirmPublication(self):
        """ Write down in the journal that the folder of the solution is complete. A publication which stops
            before this is undone, and one which stops after it is finished.

        Return:
            [bool] True if the journal was written, False if it was not or if the solution is not there.
        """

        entry_id, entry = self.publication
        if not os.path.isfile(os.path.join(self.getStagedDir(entry), \
            posixpath.basename(entry['traj_file_path']))):
            return False

        entry['complete'] = True

        return self.trajectory_db.updateJournalEntry(entry_id, entry)



    def installPublication(self):
        """ Move the complete folder of the solution into its place. It is tried again for a few seconds if
            the system refuses it, e.g. on Windows while another program reads a file in the folder.
        """

        for retry in range(INSTALL_TRIES):
            try:
                self._installStagedDir(self.publication[1])
                break
            except PermissionError:
                if retry == INSTALL_TRIES - 1:
                    raise
                time.sleep(INSTALL_WAIT)



    def endPublication(self):
        """ Remove the solution from the journal once everything about its publication is done. """

        if self.publication is not None:
            self.trajectory_db.removeJournalEntry(self.publication[0])
            self.publication = None



    def _installStagedDir(self, entry):
        """ Move the complete folder of a solution into its place.

        Arguments:
            entry: [dict] Journal entry of the solution.
        """

        staged_dir = self.getStagedDir(entry)
        replaceDir(staged_dir, os.path.dirname(localPath(self.output_dir, entry['traj_file_path'])))
        shutil.rmtree(os.path.dirname(staged_dir), ignore_errors=True)



    def relativeTrajPath(self, traj_file_path):
        """ Path relative to the output folder, in the form kept in the databases.

        Arguments:
            traj_file_path: [str] Path to a file or a folder.

        Return:
            [str] The relative path.
        """

        return storedPath(os.path.relpath(traj_file_path, self.output_dir))



    def recoverPublication(self):
        """ Finish or undo the publication of this process after an error, see recoverPublications().

        Return:
            [bool] True if it was finished, so the solution is published in spite of the error.
        """

        if self.publication is None:
            return False

        entry_id, _ = self.publication

        return entry_id in self.recoverPublications()



    def recoverPublications(self):
        """ Finish or undo the changes in the journal, which a process left open when it stopped. The
            publication lock has to be held, so none of them belongs to a process which still runs.

        Return:
            finished_ids: [list] IDs of the journal entries which were finished.
        """

        finished_ids = []
        self.publication = None
        if getattr(self, 'trajectory_db', None) is None:
            return finished_ids

        entries = self.trajectory_db.getJournalEntries()

        # Wait if the trajectories are not reachable, e.g. on a network disk which is not mounted, as every
        #   solution would look deleted
        if entries and (not os.path.isdir(os.path.join(self.output_dir, OUTPUT_TRAJ_DIR))) \
            and self.trajectory_db.hasTrajectories():

            if not self.recovery_skipped:
                log.warning("the trajectory folder in {} was not found, the interrupted changes are " \
                    "finished or undone when it is back".format(self.output_dir))
            self.recovery_skipped = True
            return finished_ids

        self.recovery_skipped = False

        for entry_id, started, entry in entries:

            # Leave a kind which is not known to the newer version of the correlator which wrote it
            kind = entry.get('kind') if isinstance(entry, dict) else None
            if isinstance(kind, str) and (kind not in JOURNAL_FIELDS):
                continue

            if not self._isUsableEntry(entry):
                log.warning("the journal entry {} of {} UTC is damaged and is set aside".format(entry_id, \
                    started))
                self.trajectory_db.setJournalEntryAside(entry_id)
                continue

            change = "the {} of {} begun at {} UTC, which was interrupted".format( \
                {'removal': "removal", 'import': "import"}.get(kind, "publication"), entry['traj_id'], \
                started)

            try:
                finished = self._finishEntry(entry)
            except Exception as e:
                log.warning("unable to finish or undo {}, trying again later: {}".format(change, e))
                continue

            self.trajectory_db.removeJournalEntry(entry_id)
            log.warning("{} {}".format("finished" if finished else "undid", change))
            if finished:
                finished_ids.append(entry_id)

        return finished_ids



    def _isUsableEntry(self, entry):
        """ Check if a journal entry has everything which is needed to finish or undo it.

        Arguments:
            entry: [dict] The journal entry, or anything else if it is damaged.

        Return:
            [bool] True if it can be used.
        """

        if (not isinstance(entry, dict)) or (not isinstance(entry.get('kind'), str)) \
            or any(field not in entry for field in JOURNAL_FIELDS[entry['kind']]):
            return False

        # The claimed upload is deleted at the end of its import
        if (entry['kind'] == 'import') and ((not isinstance(entry['claim_path'], str)) \
            or ('.importing_' not in os.path.basename(entry['claim_path']))):
            return False

        # Only the removal of a missing trajectory has no files
        if entry['traj_file_path'] is None:
            return entry['kind'] == 'removal'

        return isinstance(entry['traj_file_path'], str) and ((entry['kind'] == 'removal') \
            or (re.fullmatch(SOLUTION_DIR_PATTERN, posixpath.dirname(entry['traj_file_path'])) is not None))



    def _finishEntry(self, entry):
        """ Finish or undo a change in the mode of the process which stopped, which may use more databases
            than this one.

        Arguments:
            entry: [dict] The journal entry.

        Return:
            [bool] True if it was finished, False if it was undone.
        """

        mc_mode, observations_db = self.mc_mode, self.observations_db
        try:
            self.mc_mode = entry['mc_mode']
            if observations_db is None:
                self.observations_db = ObservationsDatabase(self.db_dir)

            if entry['kind'] == 'removal':
                return self._finishRemoval(entry)
            if entry['kind'] == 'import':
                return self._finishImport(entry)
            return self._finishPublication(entry)

        finally:
            opened_db = self.observations_db
            self.mc_mode, self.observations_db = mc_mode, observations_db
            if (observations_db is None) and (opened_db is not None):
                opened_db.closeObsDatabase()



    def _finishPublication(self, entry):
        """ Finish the publication of a solution whose folder is complete, or undo it otherwise. Every step
            can be repeated, so it does not matter which ones were done.

        Arguments:
            entry: [dict] The journal entry, see beginPublication().

        Return:
            [bool] True if it was finished, False if it was undone.
        """

        staged_dir = self.getStagedDir(entry)
        traj_path = localPath(self.output_dir, entry['traj_file_path'])
        is_staged = os.path.isdir(staged_dir)

        # Load the solution, except one of the geocentric pipeline which has its own files
        traj = None
        if entry['complete'] and (entry['kind'] == 'solution'):
            traj = self._loadSolution(os.path.join(staged_dir, os.path.basename(traj_path)) if is_staged \
                else traj_path, entry['traj_id'], entry['traj_version'])

        if (traj is None) and (entry['kind'] == 'solution'):

            shutil.rmtree(os.path.dirname(staged_dir), ignore_errors=True)

            # Take also the observations of the replaced solution if it is removed already
            obs_ids, replaced = list(entry['obs_ids']), entry['replaced']
            if (replaced is not None) and (not self.trajectory_db.getTrajStatus(replaced['traj_id'])) \
                and (not os.path.isfile(localPath(self.output_dir, replaced['traj_file_path']))):
                obs_ids += [obs_id for obs_id in replaced['obs_ids'] + replaced['ign_obs_ids'] \
                    if obs_id not in obs_ids]

            # Leave only the observations of the valid solutions paired
            used_ids = sorted(self.trajectory_db.obsUsedByActive(obs_ids))
            if used_ids:
                self.observations_db.addPairedObservations(used_ids, [entry['jdt_ref']]*len(used_ids))
            self.releaseUnusedObservations(obs_ids)

            return False

        if entry['obs_ids']:
            self.observations_db.addPairedObservations(entry['obs_ids'], \
                [entry['jdt_ref']]*len(entry['obs_ids']))

        # Remove the replaced solution, unless the new one took its place already
        old_traj = None
        if entry['replaced'] is not None:
            old_traj = TrajectoryReduced(None, json_dict=dict(entry['replaced'], \
                traj_file_path=localPath(self.output_dir, entry['replaced']['traj_file_path'])))
            if is_staged or (entry['kind'] == 'geocentric'):

                # Take also the folder it was moved to, and folders which were removed only in part
                old_paths = [old_traj.traj_file_path] + [row['traj_file_path'] for row in \
                    self.trajectory_db.getTrajById(self.output_dir, old_traj.traj_id)]
                self.removeTrajectory(old_traj, remove_phase1=(not entry['monte_carlo']))
                for old_path in old_paths:
                    self._removeSolutionDir(os.path.dirname(old_path), old_traj)

        if entry['kind'] == 'geocentric':
            if entry['monte_carlo']:
                self.trajectory_db.removeTrajectoryById(entry['traj_id'], traj_version=entry['traj_version'])
                self.retirePhase1Input(old_traj)
            return True

        # Move the folder into its place, or only remove the empty hidden one if it was moved already
        if is_staged:
            self._installStagedDir(entry)
        else:
            shutil.rmtree(os.path.dirname(staged_dir), ignore_errors=True)

        # A Monte Carlo solution updates its row and its input is done, but if the row cannot be updated the
        #   input stays in the queue and is solved again
        if entry['monte_carlo']:
            if (not self.updateTrajectoryAfterMC(traj)) and self.last_mc_update_error:
                return False
            self.retirePhase1Input(old_traj)
            return True

        # Add the row and the input of the Monte Carlo stage, unless a child node has the input already
        if self.trajectory_db.getTrajStatus(traj.traj_id, traj_version=entry['traj_version']) \
            not in (1, 2):
            self.addTrajectory(traj)
        if old_traj is not None:
            self.linkReplacedID(old_traj, traj)
        if self.trajectory_db.getTrajStatus(traj.traj_id, traj_version=entry['traj_version']) == 1:
            self.publishPhase1Input(traj, save_phase1=entry['queue_input'])

        return True



    def _loadSolution(self, traj_file_path, traj_id, traj_version):
        """ Load a trajectory file if it holds the given solution.

        Arguments:
            traj_file_path: [str] Path to the trajectory pickle.
            traj_id: [str] Trajectory ID.
            traj_version: [int] Version of the trajectory.

        Return:
            [Trajectory object] The solution, or None if the file is missing, damaged or holds another one.
        """

        try:
            traj = loadPickle(*os.path.split(traj_file_path))
        except FileNotFoundError:
            return None

        # The file is there but the disk does not answer
        except OSError:
            raise

        except Exception as e:
            log.warning("unable to load {:s}: {}".format(traj_file_path, e))
            return None

        if (getattr(traj, 'traj_id', None) != traj_id) or (getTrajVersion(traj) != traj_version):
            return None

        return traj



    def _removeSolutionDir(self, traj_dir, traj):
        """ Remove the folder of a solution, also if a part of it is removed already. It is kept if it holds
            another or a newer solution.

        Arguments:
            traj_dir: [str] Path to the folder.
            traj: [Trajectory object] Full or reduced trajectory which was in the folder.
        """

        for traj_path in glob.glob(os.path.join(glob.escape(traj_dir), '*_trajectory.pickle')):
            try:
                saved_traj = loadPickle(*os.path.split(traj_path))
            except Exception:
                return

            if (getattr(saved_traj, 'traj_id', None) != traj.traj_id) \
                or (getTrajVersion(saved_traj) > getTrajVersion(traj)):
                return

        self.deleteSolutionDir(traj_dir)



    def linkReplacedID(self, old_traj, traj):
        """ Record which ID replaced another one in the database of trajectory IDs, if there is one. If this
            fails, the next run which fills that database records it.

        Arguments:
            old_traj: [Trajectory object] Full or reduced trajectory which was replaced.
            traj: [Trajectory object] The solution which replaced it.
        """

        if (old_traj.traj_id == traj.traj_id) or (not os.path.isfile(os.path.join(self.db_dir, ID_DB_NAME))):
            return

        try:
            # Do not hold up the publication for long while the database is being filled
            id_db = TrajectoryIDDatabase(self.db_dir, timeout=5.0)
            try:
                id_db.addReplacedID(*[(solution.traj_id, solution.obs_ids, solution.ign_obs_ids) \
                    for solution in (old_traj, traj)])
            finally:
                id_db.closeIDDatabase()

        except Exception as e:
            log.warning("unable to record that {} replaced {}: {}".format(traj.traj_id, old_traj.traj_id, e))



    def retireTrajectory(self, traj_id, traj_version, obs_ids, traj_file_path=None, only_active=False):
        """ Remove a duplicate or missing trajectory from the database, release its observations, and remove
            its files. The removal is written down in the journal first, so it is finished if the process
            stops. The publication lock has to be held.

        Arguments:
            traj_id: [str] Trajectory ID.
            traj_version: [int] Version of the trajectory.
            obs_ids: [list] IDs of all its observations.

        Keyword arguments:
            traj_file_path: [str] Path to the trajectory pickle whose folder and input of the Monte Carlo
                stage are removed. None by default, in which case no files are removed.
            only_active: [bool] Remove it only if it was not claimed for processing. False by default.

        Return:
            [bool] True if it was removed.
        """

        entry = {'kind': 'removal', 'mc_mode': self.mc_mode, 'traj_id': traj_id, \
            'traj_version': int(traj_version), 'obs_ids': list(obs_ids), 'only_active': only_active, \
            'traj_file_path': None if traj_file_path is None else self.relativeTrajPath(traj_file_path)}

        entry_id = self.trajectory_db.addJournalEntry(entry)
        removed = self._finishRemoval(entry)
        if entry_id is not None:
            self.trajectory_db.removeJournalEntry(entry_id)

        return removed



    def _finishRemoval(self, entry):
        """ Do all steps of a removal, which can be repeated.

        Arguments:
            entry: [dict] Journal entry, see retireTrajectory().

        Return:
            [bool] True if the trajectory was removed, False if it was claimed for processing meanwhile.
        """

        removed = self.trajectory_db.removeTrajectoryById(entry['traj_id'], \
            only_active=entry['only_active'], traj_version=entry['traj_version'])
        if (not removed) and entry['only_active'] and self.trajectory_db.getTrajStatus(entry['traj_id'], \
            traj_version=entry['traj_version']):
            return False

        self.releaseUnusedObservations(entry['obs_ids'])

        if entry['traj_file_path'] is not None:
            traj_path = localPath(self.output_dir, entry['traj_file_path'])
            self.deleteSolutionDir(os.path.dirname(traj_path))
            if os.path.isfile(traj_path):
                log.warning("unable to remove {}".format(traj_path))
            self.removePhase1Input(traj_path)

        return True



    def _isTakenBackAssignment(self, node, result, check_owner=True):
        """ Check if a result or receipt of a node is from an assignment which was taken back, i.e. its token
            is not the token of the current claim of the trajectory.

        Arguments:
            node: [RemoteNode] The child node.
            result: [Trajectory object] Uploaded Monte Carlo solution or receipt.

        Keyword arguments:
            check_owner: [bool] Also require the claim to be held by the node, which the import of the Monte
                Carlo solution releases before its receipt is checked. True by default.

        Return:
            [bool] True if the result is from an assignment which was taken back.
        """

        if self.trajectory_db is None:
            return False

        claim_owner, claim_token = self.trajectory_db.getClaimToken(getattr(result, 'traj_id', None), \
            traj_version=getTrajVersion(result))
        if check_owner and (claim_owner != node.nodename):
            return True

        return (claim_token is None) or (getattr(result, 'assignment_token', None) != claim_token)



    def _hasPendingTrajUpload(self, remote_trajdir, traj_id, receipt_traj=None):
        """ Check whether a child's trajectory upload folder for traj_id is still waiting in remote_trajdir
            to be installed (e.g. restored after a copy failure or still being uploaded/imported).

        Arguments:
            remote_trajdir: [str] Path to the node's uploaded trajectories directory.
            traj_id: [str] Trajectory ID of the phase1 receipt being checked.

        Keyword arguments:
            receipt_traj: [Trajectory object] Loaded receipt trajectory, if available. None by default.

        Return:
            [bool] True if a matching trajectory upload folder still awaits installation (or cannot be
                inspected due to an I/O error), False otherwise.
        """

        if traj_id is None:
            return False

        # A folder which cannot be checked may still hold the upload
        trajdir_ok = isDirChecked(remote_trajdir)
        if trajdir_ok is None:
            return True
        if not trajdir_ok:
            return False

        # Once the database already holds the installed MC solution, the folder no longer awaits install
        if self.trajectory_db is not None:
            row = self.trajectory_db.dbhandle.execute( \
                'select phase_1_only, ifnull(traj_version, 1) from trajectories where traj_id=?', \
                (traj_id,)).fetchone()
            if (row is not None) and (row[0] == 0) and ((receipt_traj is None) \
                or (row[1] >= getTrajVersion(receipt_traj))):
                return False

        expected_names = set()
        if receipt_traj is not None:
            for attr in ('longname', 'pre_mc_longname'):
                val = getattr(receipt_traj, attr, None)
                if val:
                    expected_names.add(val)

        try:
            entries = os.listdir(remote_trajdir)
        except OSError:
            return True

        for entry in entries:
            full_dir = os.path.join(remote_trajdir, entry)
            full_dir_ok = isDirChecked(full_dir)
            if full_dir_ok is None:
                return True
            if not full_dir_ok:
                continue
            base_entry = entry.split('.importing_', 1)[0]
            try:
                pnames = [x for x in os.listdir(full_dir) if x.endswith('_trajectory.pickle')]
            except OSError:
                return True
            if not pnames:
                if base_entry in expected_names:
                    return True
                continue
            for pname in pnames:
                try:
                    up_obj = loadPickle(full_dir, pname)
                    if (getattr(up_obj, 'traj_id', None) == traj_id) \
                        and (not bool(getattr(up_obj, 'phase_1_only', False))) \
                        and ((receipt_traj is None) \
                        or (getTrajVersion(up_obj) == getTrajVersion(receipt_traj))):
                        rec_tok = getattr(receipt_traj, 'assignment_token', None) \
                            if receipt_traj is not None else None
                        up_tok = getattr(up_obj, 'assignment_token', None)
                        if (rec_tok is None) or (up_tok == rec_tok):
                            return True
                except Exception:
                    if base_entry in expected_names:
                        return True

        return False



    def _warnNewerNode(self, node):
        """ Warn once for each node that it runs a newer version of WMPL than this parent.

        Arguments:
            node: [RemoteNode] The child node.
        """

        if node.nodename not in self.outdated_nodes_warned:
            self.outdated_nodes_warned.add(node.nodename)
            log.warning("node {:s} runs a newer version of WMPL than this computer, so it is skipped. Its " \
                "results stay in its folder and it gets no new work until WMPL is updated " \
                "here".format(node.nodename))



    def _rejectOutdatedNode(self, node, files_dir, reason, report):
        """ Keep the results of a node whose code the parent does not accept out of the archive, see
            RemoteDataHandler.nodeRejection(). Everything it uploaded is quarantined in
            files/rejected/version/, except the candidates it finished, which are its unchanged inputs and go
            back into the queue. The claims of its Monte Carlo inputs are recovered by
            requeueMissingPhase1Inputs(), and its pending inputs are taken back by checkAndRedistribCands().

        Arguments:
            node: [RemoteNode] The child node.
            files_dir: [str] The 'files' folder of the node on the parent.
            reason: [str] Why the results of the node are not accepted.
            report: [dict] Report of the node the reason is about, or None.
        """

        # Warn once per pass for each node
        if node.nodename not in self.outdated_nodes_warned:
            self.outdated_nodes_warned.add(node.nodename)
            report = report or {}
            log.warning("results of node {:s} are not accepted: {:s} (branch {:s}, origin {:s}); its " \
                "results are not used and it gets no work".format(node.nodename, reason, \
                str(report.get('branch')), str(report.get('origin'))))

        version_dir = os.path.join(files_dir, 'rejected', 'version')

        # Quarantine the uploaded trajectory folders, database snapshots and receipts of Monte Carlo runs
        upload_paths = glob.glob(os.path.join(files_dir, 'trajectories', '*')) \
            + glob.glob(os.path.join(files_dir, 'trajectories*.db*')) \
            + glob.glob(os.path.join(files_dir, 'observations*.db*')) \
            + glob.glob(os.path.join(files_dir, 'phase1', 'processed', '*.pickle'))

        # The phase1 folder holds the results of a node in the simple stage
        if node.mode == MCMODE_PHASE1:
            upload_paths += glob.glob(os.path.join(files_dir, 'phase1', '*.pickle'))

        quarantined_folders = set()
        for path in upload_paths:
            sub_dir = os.path.relpath(os.path.dirname(path), files_dir)
            self._quarantineBadUpload(path, os.path.join(version_dir, sub_dir))
            if not os.path.exists(path):

                # Use the name of the upload without the claim of an import which was interrupted
                name = os.path.basename(path).split('.importing_')[0]
                if sub_dir == 'trajectories':
                    quarantined_folders.add(name)
                elif name.endswith('_trajectory.pickle'):
                    quarantined_folders.add(stripDispatchedPhase1Name(name)[:-len('_trajectory.pickle')])

        # Retire the pending imported rows whose last payload was quarantined, freeing their observations
        for folder_name in sorted(quarantined_folders):
            self._retireQuarantinedImport(files_dir, folder_name)

        # Take back the candidates the node finished, which are its unchanged inputs, so they are solved again
        if node.mode in (MCMODE_PHASE1, 0):
            for full_name in glob.glob(os.path.join(files_dir, 'candidates', 'processed', '*.pickle')):
                src_path, src_name = os.path.split(full_name)
                self._returnCandInput(src_path, src_name)



    def _importUploadedData(self, verbose=False):
        """ Merge the uploaded databases and install the uploaded files of all nodes.

        Keyword arguments:
            verbose: [bool] Log more details. False by default.

        Return:
            [bool] True when the import pass is done.
        """

        log.info('merging in any remotely processed data')
        self._retryDeferredRetirements()
        for node in self.remote_data_handler.getAllRemoteNodes():
            files_dir = os.path.join(node.dirpath, 'files')

            # If the remote node upload path doesn't exist skip it
            if not os.path.isdir(files_dir):
                log.info('skipping node {} as no files folder'.format(node.nodename))
                continue

            rejected_root = os.path.join(files_dir, 'rejected')

            # Leave everything in the folder of a newer node until this computer is updated
            if self.remote_data_handler.isNodeNewer(files_dir):
                self._warnNewerNode(node)
                continue

            # Use nothing from a node whose code the parent does not accept, and tell its operator why
            reason, report = self.remote_data_handler.updateNodeNotices(files_dir)
            if reason is not None:
                self._rejectOutdatedNode(node, files_dir, reason, report)
                continue

            self._recoverStaleImports(files_dir)

            # Merge trajectory databases first and pair only observations belonging to accepted trajectories,
            #   removing each companion observations database once its trajectory database has merged
            merged_rejected = {}
            if verbose:
                log.info("checking for uploaded traj databases in {}".format(files_dir))
            # Merge the snapshots in the order they were uploaded, as their names are random
            def _uploadTime(path):
                try:
                    return os.path.getmtime(path)
                except OSError:
                    return float('inf')

            trajdb_paths = sorted(glob.glob(os.path.join(files_dir, 'trajectories*.db')), key=_uploadTime)
            for trajdb_path in trajdb_paths:
                if '.importing_' in os.path.basename(trajdb_path):
                    continue
                claim_db = self._makeImportClaimName(trajdb_path)
                try:
                    os.rename(trajdb_path, claim_db)
                except OSError:
                    continue

                if self.trajectory_db.mergeTrajDatabase(claim_db, pending_import=True):
                    for rej_tid, rej_version in self.trajectory_db.rejected_versions.items():
                        merged_rejected[rej_tid] = max(rej_version, merged_rejected.get(rej_tid, 0))

                    # Activate any merged rows whose files are already present on disk
                    for acc_tid, acc_rel, acc_obs, acc_version in getattr(self.trajectory_db, \
                        'merged_traj_paths', ()):
                        if acc_rel and self._installedPayloadMatches(acc_tid, acc_rel, acc_obs, \
                            traj_version=acc_version):
                            self.trajectory_db.activateImportedTrajectory(acc_tid, traj_version=acc_version)

                    # Mark only the observations of accepted child trajectories as paired, and release any
                    #   observations dropped from parent rows overwritten during the merge
                    merged_obs = getattr(self.trajectory_db, 'merged_obs', [])
                    paired_ok = True
                    if merged_obs and (self.observations_db is not None):
                        paired_ok = self.observations_db.addPairedObservations( \
                            [obs_id for obs_id, _ in merged_obs], [jdt_ref for _, jdt_ref in merged_obs])
                    replaced_obs = getattr(self.trajectory_db, 'replaced_obs_ids', None)
                    if replaced_obs:
                        self.releaseUnusedObservations(list(replaced_obs))

                    # Keep the whole snapshot if its observations could not be marked paired, so the next
                    #   pass merges it again and marks them
                    if not paired_ok:
                        log.warning("unable to mark the observations of {:s} as paired, keeping it for the " \
                            "next pass".format(os.path.basename(trajdb_path)))
                        try:
                            os.rename(claim_db, trajdb_path)
                        except OSError:
                            pass
                        continue

                    # Keep only the rows held back by a live claim in the snapshot, to merge them once the
                    #   claim ends
                    deferred_ids = getattr(self.trajectory_db, 'deferred_traj_ids', set())
                    if deferred_ids:
                        log.info("keeping {:d} trajectories of {:s} until the claims on older solutions " \
                            "end".format(len(deferred_ids), os.path.basename(trajdb_path)))
                        self._keepSnapshotRows(claim_db, deferred_ids)
                        try:
                            os.rename(claim_db, trajdb_path)
                        except OSError:
                            pass
                    else:
                        self._removeDbWithSidecars(claim_db)

                    # Remove the companion observations database uploaded alongside this trajectory database
                    traj_base = os.path.basename(trajdb_path)
                    if traj_base.startswith('trajectories'):
                        obs_companion = os.path.join(files_dir, \
                            'observations' + traj_base[len('trajectories'):])
                        self._removeDbWithSidecars(obs_companion)
                else:
                    try:
                        os.rename(claim_db, trajdb_path)
                    except OSError:
                        pass

            # Import completed trajectory folders, atomically claiming each folder before reading it
            moved_trajs = 0
            deferred_mc_tids = set()
            remote_trajdir = os.path.join(files_dir, 'trajectories')
            if os.path.isdir(remote_trajdir):
                self._recoverStaleImports(remote_trajdir)
                if verbose:
                    log.info('checking for uploaded trajectories in {}'.format(remote_trajdir))
                try:
                    traj_entries = os.listdir(remote_trajdir)
                except OSError:
                    traj_entries = []
                for traj in traj_entries:
                    if '.importing_' in traj:
                        continue
                    src_path = os.path.join(remote_trajdir, traj)
                    if not os.path.isdir(src_path):
                        continue

                    # Skip trajectories which the child is still uploading
                    if not os.path.isfile(os.path.join(src_path, UPLOAD_COMPLETE_MARKER)):
                        continue

                    # Atomically claim the completed upload folder so concurrent parent processes never race
                    claim_path = self._makeImportClaimName(src_path)
                    try:
                        os.rename(src_path, claim_path)
                    except OSError:
                        continue

                    targ_path = os.path.join(self.output_dir, 'trajectories', traj[:4], traj[:6], \
                        traj[:8], traj)

                    # Load the trajectory pickle, restoring the folder name on transient listing errors
                    try:
                        pickle_names = [x for x in os.listdir(claim_path) if x.endswith('_trajectory.pickle')]
                    except OSError:
                        log.warning('unable to list claimed trajectory folder {}, retrying later'.format( \
                            traj))
                        try:
                            os.rename(claim_path, src_path)
                        except OSError:
                            pass
                        continue

                    if not pickle_names:
                        log.warning('uploaded trajectory folder {} has no trajectory pickle, ' \
                            'quarantining'.format(traj))
                        self._quarantineBadUpload(claim_path, os.path.join(rejected_root, 'trajectories'), \
                            name=traj)
                        self._retireQuarantinedImport(files_dir, traj)
                        continue

                    try:
                        uploaded_traj = loadPickle(claim_path, pickle_names[0])
                        if not hasattr(uploaded_traj, 'traj_id'):
                            raise ValueError('uploaded object lacks traj_id')
                    except Exception as e:
                        log.warning('unable to load uploaded trajectory pickle in {}: {}'.format(traj, e))
                        self._quarantineBadUpload(claim_path, os.path.join(rejected_root, 'trajectories'), \
                            name=traj)
                        self._retireQuarantinedImport(files_dir, traj)
                        continue

                    uploaded_version = getTrajVersion(uploaded_traj)
                    uploaded_status = self.trajectory_db.getTrajStatus(uploaded_traj.traj_id, \
                        traj_version=uploaded_version)

                    # Keep an upload held back only by a live claim on an older solution of the same meteor,
                    #   to import it once the claim ends
                    if (uploaded_status != 0) and self.trajectory_db.isBlockedByLiveClaim(uploaded_traj):
                        log.info("{:s} waits for the claim on an older solution to end".format( \
                            str(uploaded_traj.traj_id)))
                        if not bool(getattr(uploaded_traj, 'phase_1_only', False)):
                            deferred_mc_tids.add(uploaded_traj.traj_id)
                        try:
                            os.rename(claim_path, src_path)
                        except OSError:
                            pass
                        continue

                    db_rejected = self.trajectory_db.isTrajectoryRejected(uploaded_traj)
                    is_ph1 = bool(getattr(uploaded_traj, 'phase_1_only', False))

                    # Use a Monte Carlo solution only from the current assignment of the trajectory
                    if (not is_ph1) and self._isTakenBackAssignment(node, uploaded_traj):
                        log.info("result of an assignment that was taken back: {:s}".format(traj))
                        self._quarantineBadUpload(claim_path, os.path.join(rejected_root, 'stale'), name=traj)
                        continue

                    # A late result of an older candidate does not replace the installed solution of the
                    #   same meteor, which has all of its observations
                    superseded = self.isSupersededUpload(uploaded_traj, \
                        os.path.join(targ_path, pickle_names[0]))

                    # The folder of the solution before the Monte Carlo run, if the run renamed it
                    pre_path = None
                    pre_owned = False
                    if hasattr(uploaded_traj, 'pre_mc_longname') \
                        and (uploaded_traj.pre_mc_longname != getattr(uploaded_traj, 'longname', None)):
                        pretraj = uploaded_traj.pre_mc_longname
                        pre_path = os.path.join(self.output_dir, 'trajectories', pretraj[:4], \
                            pretraj[:6], pretraj[:8], pretraj)
                        pre_files = []
                        if os.path.isdir(pre_path):
                            pre_files = [x for x in os.listdir(pre_path) if x.endswith('_trajectory.pickle')]
                        for pre_file in pre_files:
                            try:
                                pre_traj = loadPickle(pre_path, pre_file)
                            except Exception:
                                continue
                            if (pre_traj.traj_id == uploaded_traj.traj_id) \
                                and (getTrajVersion(pre_traj) <= uploaded_version):
                                pre_owned = True
                            elif self.isSupersededUpload(uploaded_traj, os.path.join(pre_path, pre_file)):
                                superseded = True

                    # Discard any superseded, rejected, removed, or rowless mode-2 upload
                    if superseded or db_rejected or (uploaded_status == 0) \
                        or ((uploaded_status is None) \
                        and ((not is_ph1) \
                        or (uploaded_version <= merged_rejected.get(uploaded_traj.traj_id, 0)))):
                        log.info("{:s} was rejected or superseded, discarding the upload".format( \
                            str(uploaded_traj.traj_id)))
                        shutil.rmtree(claim_path, ignore_errors=True)

                        # Retire a pending imported row of the discarded upload and free its observations
                        upload_obs = list(getattr(uploaded_traj, 'obs_ids', None) or []) \
                            + list(getattr(uploaded_traj, 'ign_obs_ids', None) or [])
                        if self.trajectory_db.retireImportedTrajectory(uploaded_traj.traj_id, \
                            obs_ids=upload_obs, traj_version=uploaded_version):
                            self.releaseUnusedObservations(upload_obs)
                        continue

                    # Keep unknown non-rejected mode-1 folders pending until their database snapshot arrives
                    if (uploaded_status is None) and is_ph1:
                        try:
                            os.rename(claim_path, src_path)
                        except OSError:
                            pass
                        continue

                    # Remove the folder of the solution before the Monte Carlo run once it is replaced
                    old_dir = None
                    if pre_owned and (os.path.normpath(pre_path) != os.path.normpath(targ_path)):
                        old_dir = self.relativeTrajPath(pre_path)

                    # Write down the import before the first file is copied, so it is finished from the
                    #   claimed folder if the process stops
                    entry_id = self.trajectory_db.addJournalEntry({'kind': 'import', \
                        'mc_mode': self.mc_mode, 'traj_id': uploaded_traj.traj_id, \
                        'traj_version': uploaded_version, 'phase_1_only': is_ph1, \
                        'claim_path': os.path.abspath(claim_path), 'old_dir': old_dir, \
                        'traj_file_path': self.relativeTrajPath(os.path.join(targ_path, pickle_names[0]))})

                    # Keep the upload to retry on the next pass if any file could not be copied
                    if (entry_id is None) or (not self._copyUploadedFiles(claim_path, targ_path)):
                        log.warning("unable to copy all files of {:s}, will try later".format(traj))
                        if entry_id is not None:
                            self.trajectory_db.removeJournalEntry(entry_id)
                        if not is_ph1:
                            deferred_mc_tids.add(uploaded_traj.traj_id)
                        try:
                            os.rename(claim_path, src_path)
                        except OSError:
                            pass
                        continue

                    # Point the database at the new folder of a Monte Carlo solution, or activate a pending
                    #   remotely imported phase1 row now that its files are installed on disk
                    if not is_ph1:
                        uploaded_traj.traj_file_path = os.path.join(targ_path, pickle_names[0])
                        mc_updated = self.updateTrajectoryAfterMC(uploaded_traj, verbose=verbose)
                        if (not mc_updated) and getattr(self, 'last_mc_update_error', False):
                            log.warning("unable to commit {:s} to the database, will retry later".format( \
                                traj))
                            self.trajectory_db.removeJournalEntry(entry_id)
                            deferred_mc_tids.add(uploaded_traj.traj_id)
                            try:
                                os.rename(claim_path, src_path)
                            except OSError:
                                pass
                            continue
                    else:
                        self.trajectory_db.activateImportedTrajectory(uploaded_traj.traj_id, \
                            traj_version=uploaded_version)

                    if (old_dir is not None) and os.path.isdir(pre_path):
                        log.info("removing {:s}".format(pre_path))
                        shutil.rmtree(pre_path, ignore_errors=True)

                    shutil.rmtree(claim_path, ignore_errors=True)
                    self.trajectory_db.removeJournalEntry(entry_id)
                    moved_trajs += 1
            if moved_trajs > 0:
                log.info('moved {} trajectories'.format(moved_trajs))

            # Move uploaded phase1 solutions from mode-1 nodes (and drain-mode nodes, skipping dispatched
            #   mode-2 inputs that carry a dispatch tag or belong to a claim on this node)
            remote_ph1dir = os.path.join(files_dir, 'phase1')
            if os.path.isdir(remote_ph1dir) and node.mode in (MCMODE_PHASE1, 0):
                self._recoverStaleImports(remote_ph1dir)
                log.info('checking for uploaded phase1 in {}'.format(remote_ph1dir))
                os.makedirs(self.phase1_dir, exist_ok=True)
                moved_ph1 = 0
                try:
                    ph1_entries = [x for x in os.listdir(remote_ph1dir) \
                        if x.endswith('.pickle') and ('.importing_' not in x) and ('filepart' not in x)]
                except OSError:
                    ph1_entries = []
                for fil in ph1_entries:
                    if (node.mode == 0) and (extractPhase1TrajId(fil) is not None):
                        continue
                    src_file = os.path.join(remote_ph1dir, fil)
                    claim_fil = self._makeImportClaimName(fil)
                    claim_file = os.path.join(remote_ph1dir, claim_fil)
                    try:
                        os.rename(src_file, claim_file)
                    except OSError:
                        continue

                    # Load and validate before queueing, quarantining any corrupt file
                    try:
                        ph1_traj = loadPickle(remote_ph1dir, claim_fil)
                        if not hasattr(ph1_traj, 'traj_id'):
                            raise ValueError('phase1 object lacks traj_id')
                    except Exception as e:
                        log.warning('unable to load uploaded phase1 {}: {}, quarantining'.format(fil, e))
                        self._quarantineBadUpload(claim_file, os.path.join(rejected_root, 'phase1'), name=fil)
                        if fil.endswith('_trajectory.pickle'):
                            self._retireQuarantinedImport(files_dir, fil[:-len('_trajectory.pickle')])
                        continue

                    # On a drain node, leave any input currently claimed by this node for returnPhase1Input()
                    if (node.mode == 0) and (self.trajectory_db is not None):
                        cur_owner, _ = self.trajectory_db.getClaimToken(ph1_traj.traj_id)
                        if cur_owner == node.nodename:
                            try:
                                os.rename(claim_file, src_file)
                            except OSError:
                                pass
                            continue

                    installed_file = None
                    try:
                        installed_file = os.path.join( \
                            self.generateTrajOutputDirectoryPath(ph1_traj, make_dirs=False), \
                            ph1_traj.file_name + '_trajectory.pickle')
                    except Exception:
                        installed_file = None

                    ph1_version = getTrajVersion(ph1_traj)
                    ph1_status = self.trajectory_db.getTrajStatus(ph1_traj.traj_id, traj_version=ph1_version)

                    # Keep an input held back only by a live claim on an older solution of the same meteor
                    if (ph1_status != 0) and self.trajectory_db.isBlockedByLiveClaim(ph1_traj):
                        try:
                            os.rename(claim_file, src_file)
                        except OSError:
                            pass
                        continue

                    db_rejected = self.trajectory_db.isTrajectoryRejected(ph1_traj)
                    if db_rejected or (ph1_status == 0) \
                        or ((ph1_status is None) \
                        and (ph1_version <= merged_rejected.get(ph1_traj.traj_id, 0))) \
                        or self.isSupersededUpload(ph1_traj, installed_file):
                        log.info("{:s} is rejected, superseded, or removed, " \
                            "discarding the upload".format(fil))
                        try:
                            os.remove(claim_file)
                        except OSError:
                            pass

                        # Retire a pending imported row of the discarded upload and free its observations
                        upload_obs = list(getattr(ph1_traj, 'obs_ids', None) or []) \
                            + list(getattr(ph1_traj, 'ign_obs_ids', None) or [])
                        if self.trajectory_db.retireImportedTrajectory(ph1_traj.traj_id, \
                            obs_ids=upload_obs, traj_version=ph1_version):
                            self.releaseUnusedObservations(upload_obs)
                        continue

                    # Keep unknown non-rejected phase1 inputs pending until their database snapshot arrives
                    if ph1_status is None:
                        try:
                            os.rename(claim_file, src_file)
                        except OSError:
                            pass
                        continue

                    if safeCopyOrMove(claim_fil, remote_ph1dir, self.phase1_dir, targ_name=fil, move=True):
                        self.trajectory_db.activateImportedTrajectory(ph1_traj.traj_id, \
                            traj_version=ph1_version)
                        moved_ph1 += 1

                    # Keep the upload to retry on the next pass if it could not be copied
                    else:
                        log.warning("unable to copy {:s}, will try later".format(fil))
                        try:
                            os.rename(claim_file, src_file)
                        except OSError:
                            pass

                if moved_ph1 > 0:
                    log.info('moved {} new phase 1 solutions from {}'.format(moved_ph1, node.nodename))

            # If the node was in mode 1 (or unknown drain mode) move any uploaded processed candidate receipts
            remote_canddir = os.path.join(files_dir, 'candidates', 'processed')
            if os.path.isdir(remote_canddir) and node.mode in (MCMODE_PHASE1, 0):
                self._recoverStaleImports(remote_canddir)
                log.info('checking for processed candidates in {}'.format(remote_canddir))
                moved_cands = 0
                targ_dir = os.path.join(self.candidate_dir, 'processed')
                os.makedirs(targ_dir, exist_ok=True)
                try:
                    cand_entries = [x for x in os.listdir(remote_canddir) \
                        if x.endswith('.pickle') and ('.importing_' not in x) and ('filepart' not in x)]
                except OSError:
                    cand_entries = []
                for fil in cand_entries:
                    src_file = os.path.join(remote_canddir, fil)
                    claim_fil = self._makeImportClaimName(fil)
                    claim_file = os.path.join(remote_canddir, claim_fil)
                    try:
                        os.rename(src_file, claim_file)
                    except OSError:
                        continue

                    # Release the candidate claim only if no newer dispatch of the same candidate is active
                    base_cand = stripDispatchToken(fil)
                    if self.candidate_db and (not self._isCandDispatchedAnywhere(base_cand)):
                        self.candidate_db.unmarkBeingProcessed(base_cand)

                    safeCopyOrMove(claim_fil, remote_canddir, targ_dir, targ_name='{}-{}'.format(fil, \
                        node.nodename), move=True)
                    moved_cands += 1

                if moved_cands > 0:
                    log.info('moved {} processed candidates from {}'.format(moved_cands, node.nodename))

            # If the node was in mode 2 (or unknown drain mode) move any processed phase1 receipts
            remote_ph1dir = os.path.join(files_dir, 'phase1', 'processed')
            if os.path.isdir(remote_ph1dir) and node.mode in (MCMODE_PHASE2, 0):
                self._recoverStaleImports(remote_ph1dir)
                log.info('checking for processed phase1 in {}'.format(remote_ph1dir))
                targ_dir = os.path.join(self.phase1_dir, 'processed')
                os.makedirs(targ_dir, exist_ok=True)
                moved_ph1_proc = 0
                try:
                    proc_entries = [x for x in os.listdir(remote_ph1dir) \
                        if x.endswith('.pickle') and ('.importing_' not in x) and ('filepart' not in x)]
                except OSError:
                    proc_entries = []
                for fil in proc_entries:
                    src_file = os.path.join(remote_ph1dir, fil)
                    claim_fil = self._makeImportClaimName(fil)
                    claim_file = os.path.join(remote_ph1dir, claim_fil)
                    try:
                        os.rename(src_file, claim_file)
                    except OSError:
                        continue

                    # Release only the exact trajectory ID of this receipt, falling back to the filename tag
                    #   if the receipt pickle cannot be loaded
                    receipt_tid = None
                    receipt_traj = None
                    receipt_ok = True
                    try:
                        receipt_traj = loadPickle(remote_ph1dir, claim_fil)
                        receipt_tid = getattr(receipt_traj, 'traj_id', None)
                    except Exception as e:
                        receipt_ok = False
                        receipt_tid = extractPhase1TrajId(fil)
                        log.warning('unable to load phase1 receipt {}: {}'.format(fil, e))

                    # Use a receipt only from the current assignment of the trajectory, keeping the claim
                    if (receipt_traj is not None) and self._isTakenBackAssignment(node, receipt_traj, \
                        check_owner=False):
                        log.info("result of an assignment that was taken back: {:s}".format(fil))
                        self._quarantineBadUpload(claim_file, os.path.join(rejected_root, 'stale'), name=fil)
                        continue

                    # Authenticate an unreadable receipt by owner and filename token before releasing a claim
                    if (not receipt_ok) and self.trajectory_db and (receipt_tid is not None):
                        fil_tok = extractPhase1Token(fil)
                        cur_owner, cur_tok = self.trajectory_db.getClaimToken(receipt_tid)
                        if (cur_owner != node.nodename) \
                            or ((cur_tok is not None) and (fil_tok != cur_tok)):
                            log.info("unreadable receipt from an assignment that was taken back: " \
                                "{:s}".format(fil))
                            self._quarantineBadUpload(claim_file, os.path.join(rejected_root, \
                                'phase1_processed'), name=fil)
                            continue

                    # Keep the receipt and its claim/token while its MC folder still awaits installation
                    if (receipt_tid is not None) and ((receipt_tid in deferred_mc_tids) \
                        or self._hasPendingTrajUpload(remote_trajdir, receipt_tid, \
                        receipt_traj=receipt_traj)):
                        log.info('deferring phase1 receipt {} while its trajectory upload awaits ' \
                            'installation'.format(fil))
                        try:
                            os.rename(claim_file, src_file)
                        except OSError:
                            pass
                        continue

                    # Do not release a live claim if this receipt is for an obsolete subset of an augmented
                    #   trajectory sharing the same traj_id
                    receipt_obs = None
                    receipt_version = None
                    if receipt_traj is not None:
                        receipt_version = getTrajVersion(receipt_traj)
                        obs_list = (getattr(receipt_traj, 'obs_ids', None) or []) \
                            + (getattr(receipt_traj, 'ign_obs_ids', None) or [])
                        if obs_list:
                            receipt_obs = set(obs_list)

                    # Install the receipt before the claim is released, and give it back its upload name if
                    #   the copy fails, so a later pass installs it
                    if receipt_ok:
                        if not safeCopyOrMove(claim_fil, remote_ph1dir, targ_dir, \
                            targ_name='{}-{}'.format(fil, node.nodename), move=True):
                            log.warning('unable to install phase1 receipt {}, retrying later'.format(fil))
                            try:
                                os.rename(claim_file, src_file)
                            except OSError:
                                pass
                            continue
                        moved_ph1_proc += 1
                    else:
                        self._quarantineBadUpload(claim_file, os.path.join(rejected_root, \
                            'phase1_processed'), name=fil)

                    if self.trajectory_db and (receipt_tid is not None) \
                        and (not self.isSupersededTrajectory(receipt_tid, obs_ids=receipt_obs, \
                        traj_version=receipt_version)):
                        self.trajectory_db.unmarkBeingProcessed(receipt_tid, traj_version=receipt_version)

                        # The assignment is finished, so its token is no longer valid
                        if receipt_traj is not None:
                            self.trajectory_db.clearClaimToken(receipt_tid, getattr(receipt_traj, \
                                'assignment_token', None))

                if moved_ph1_proc > 0:
                    log.info('moved {} processed phase 1 solutions from {}'.format(moved_ph1_proc, \
                        node.nodename))

        # Activate the pending imported rows whose payload was installed by an importer which then stopped
        self._activateInstalledImports()

        return True



    def _copyUploadedFiles(self, claim_path, targ_path):
        """ Copy the files of a claimed upload into the folder of the trajectory.

        Arguments:
            claim_path: [str] Path to the claimed folder.
            targ_path: [str] Path to the folder of the trajectory.

        Return:
            [bool] True if all files were copied.
        """

        copy_ok = True
        for src_name in os.listdir(claim_path):
            if ('filepart' in src_name) or (src_name == UPLOAD_COMPLETE_MARKER):
                continue

            if not os.path.isfile(os.path.join(claim_path, src_name)):
                log.warning('{} missing'.format(src_name))
                copy_ok = False
                continue

            if src_name.endswith('.pickle'):
                log.info('moving {} to {}'.format(src_name, targ_path))
            if not safeCopyOrMove(src_name, claim_path, targ_path):
                copy_ok = False

        return copy_ok



    def _finishImport(self, entry):
        """ Finish the import of an uploaded trajectory folder which was interrupted. Every step can be
            repeated, so it does not matter which ones were done.

        Arguments:
            entry: [dict] Journal entry, see _importUploadedData().

        Return:
            [bool] True if it was finished, False if the solution is not there or the database cannot be
                updated, in which case it is imported again with the later uploads.
        """

        traj_path = localPath(self.output_dir, entry['traj_file_path'])
        targ_path = os.path.dirname(traj_path)

        # Copy what is left of the upload, whose files are removed only after all of them were copied
        if os.path.isdir(entry['claim_path']):
            for tmp_path in glob.glob(os.path.join(glob.escape(targ_path), '.*.tmp')):
                os.remove(tmp_path)
            if not self._copyUploadedFiles(entry['claim_path'], targ_path):
                raise RuntimeError("the upload could not be copied")

        traj = self._loadSolution(traj_path, entry['traj_id'], entry['traj_version'])
        if (traj is None) or (bool(getattr(traj, 'phase_1_only', False)) != entry['phase_1_only']):
            return False

        if entry['phase_1_only']:
            self.trajectory_db.activateImportedTrajectory(traj.traj_id, traj_version=entry['traj_version'])
        elif (not self.updateTrajectoryAfterMC(traj)) and self.last_mc_update_error:
            return False

        if entry['old_dir'] is not None:
            self._removeSolutionDir(localPath(self.output_dir, entry['old_dir']), traj)
        shutil.rmtree(entry['claim_path'], ignore_errors=True)

        return True



    def returnPhase1Input(self, src_path, src_name, only_if_claimed=False, node_name=None):
        """ Take a phase1 input back from a child node to the local phase1 folder, and release the claim taken
            when it was given to the child. Unloadable files are quarantined, and stale leftover inputs whose
            assignment token, owner, or observation set no longer match the current row are discarded without
            disturbing the current claim or overwriting newer same-ID inputs.

        Arguments:
            src_path: [str] Folder of the input in the node's folder.
            src_name: [str] File name of the input.

        Keyword arguments:
            only_if_claimed: [bool] Return the file only if its trajectory is currently claimed (status=2),
                used when draining a node of unknown mode so mode-1 outputs are not touched. False by default.
            node_name: [str] Name of the child node holding the file, used to verify claim ownership before
                releasing a claim. None by default.
        """

        full_src = os.path.join(src_path, src_name)
        if not os.path.isfile(full_src):
            return

        traj_id = None
        tmp_traj = None
        load_ok = True
        try:
            tmp_traj = loadPickle(src_path, src_name)
            traj_id = getattr(tmp_traj, 'traj_id', None)
        except Exception as e:
            load_ok = False
            traj_id = extractPhase1TrajId(src_name)
            log.warning('unloadable phase1 input {}: {}'.format(full_src, e))

        file_token = getattr(tmp_traj, 'assignment_token', None) if load_ok else None
        if file_token is None:
            file_token = extractPhase1Token(src_name)

        traj_version = getTrajVersion(tmp_traj) if load_ok else None

        db_row = None
        if self.trajectory_db and (traj_id is not None):
            db_row = self.trajectory_db.dbhandle.execute( \
                'select status, phase_1_only, claim_owner, claim_token, obs_ids, ign_obs_ids, ' \
                'ifnull(traj_version, 1) from trajectories where traj_id=?', (traj_id,)).fetchone()

            # The row of an older version says nothing about this input
            if (db_row is not None) and load_ok and (db_row[6] < traj_version):
                db_row = None

        if only_if_claimed and self.trajectory_db:
            if (traj_id is None) or (db_row is None) or (db_row[0] != 2):
                return

        # Discard a stale input whose assignment, owner, status, or observation set is already obsolete
        is_stale = False
        holds_claim = False
        if db_row is not None:
            status, ph1_only, claim_owner, claim_token, obs_json, ign_json, row_version = db_row

            # The claim on a trajectory which already has its Monte Carlo solution ends with its input
            holds_claim = (status == 2) and (ph1_only == 0) and (claim_token is not None) \
                and (file_token == claim_token) and ((node_name is None) or (claim_owner == node_name)) \
                and ((not load_ok) or (row_version == traj_version))
            if (status == 0) or (ph1_only == 0) or (load_ok and (row_version != traj_version)):
                is_stale = True
            elif (claim_token is not None) and (file_token != claim_token):
                is_stale = True
            elif (status == 2) and (node_name is not None) and (claim_owner is not None) \
                and (claim_owner != node_name):
                is_stale = True
            elif load_ok:
                tmp_obs = set((getattr(tmp_traj, 'obs_ids', None) or []) \
                    + (getattr(tmp_traj, 'ign_obs_ids', None) or []))
                db_obs = set(json.loads(obs_json or '[]') + json.loads(ign_json or '[]'))
                if tmp_obs and db_obs and (tmp_obs < db_obs):
                    is_stale = True

        if is_stale:
            if not load_ok:
                self._quarantineBadUpload(full_src, os.path.join(self.phase1_dir, 'rejected'), name=src_name)
            else:
                log.info("discarding stale phase1 input {:s} {:s} its claim".format(src_name, \
                    "and releasing" if holds_claim else "without releasing"))
                try:
                    os.remove(full_src)
                except OSError:
                    pass

            if holds_claim:
                self.trajectory_db.unmarkBeingProcessed(traj_id, traj_version=row_version)

            return

        if not load_ok:
            self._quarantineBadUpload(full_src, os.path.join(self.phase1_dir, 'rejected'), name=src_name)
            if self.trajectory_db and (traj_id is not None):
                self.trajectory_db.unmarkBeingProcessed(traj_id)
            return

        # Restore the local base name unless another trajectory already occupies that name, and never
        #   overwrite a newer same-ID payload in the local queue
        targ_name = stripDispatchedPhase1Name(src_name)
        existing_targ = os.path.join(self.phase1_dir, targ_name)
        if os.path.isfile(existing_targ) and (targ_name != src_name):
            try:
                ex_obj = loadPickle(self.phase1_dir, targ_name)
                ex_tid = getattr(ex_obj, 'traj_id', None)
                if ex_tid not in (None, traj_id):
                    targ_name = src_name
                elif ex_tid == traj_id:
                    ex_obs = set((getattr(ex_obj, 'obs_ids', None) or []) \
                        + (getattr(ex_obj, 'ign_obs_ids', None) or []))
                    tmp_obs = set((getattr(tmp_traj, 'obs_ids', None) or []) \
                        + (getattr(tmp_traj, 'ign_obs_ids', None) or []))
                    ex_version = getTrajVersion(ex_obj)
                    if (ex_version > traj_version) or ((ex_version == traj_version) and ((not tmp_obs) \
                        or (ex_obs and (not (ex_obs < tmp_obs))))):
                        try:
                            os.remove(full_src)
                        except OSError:
                            pass
                        if self.trajectory_db and (traj_id is not None) and (db_row is not None) \
                            and (db_row[0] == 2):
                            self.trajectory_db.unmarkBeingProcessed(traj_id, traj_version=traj_version)
                        return
            except Exception:
                targ_name = src_name

        # Release the claim only once the input is back in the local queue, so the trajectory never looks
        #   active without its input
        if safeCopyOrMove(src_name, src_path, self.phase1_dir, targ_name=targ_name, move=True) \
            and self.trajectory_db and (traj_id is not None):
            self.trajectory_db.unmarkBeingProcessed(traj_id, traj_version=traj_version)



    def _returnCandInput(self, src_path, src_name):
        """ Return a candidate input from a child node back to the local candidates directory and release its
            claim if no other dispatch of the same candidate remains active.

        Arguments:
            src_path: [str] Folder of the candidate in the node's folder.
            src_name: [str] File name of the candidate.
        """

        base_name = stripDispatchToken(src_name)
        safeCopyOrMove(src_name, src_path, self.candidate_dir, targ_name=base_name, move=True)
        if self.candidate_db and (not self._isCandDispatchedAnywhere(base_name)):
            self.candidate_db.unmarkBeingProcessed(base_name)



    def checkAndRedistribCands(self, wait_time=6, verbose=False):
        """ Reclaim stale, disabled, or stopped child work and top up idle child nodes.

        Keyword arguments:
            wait_time: [float] Hours to wait before pending child work is considered stale. 6 by default.
            verbose: [bool] Log redistribution actions. False by default.
        """

        if (not self.remote_data_handler) or (not self.remote_data_handler.initialised) \
            or (self.remote_data_handler.mode != 'parent'):
            return

        if self.observations_db is None or self.trajectory_db is None:
            return

        # Claim, send and take back work in one process at a time with the imports, the publication of
        #   solutions and the disk scan, so none of them sees a claim without its input in place
        _, lock_file = self.lockPublication()
        try:
            self._redistribCands(wait_time=wait_time, verbose=verbose)
        finally:
            self.unlockPublication(lock_file)



    def _redistribCands(self, wait_time=6, verbose=False):
        """ Reclaim and top up the work of the child nodes, see checkAndRedistribCands().

        Keyword arguments:
            wait_time: [float] Hours to wait before pending child work is considered stale. 6 by default.
            verbose: [bool] Log redistribution actions. False by default.
        """

        # Release the remote claims of candidates which are still in the local queue and on no node, as left
        #   by a dispatch which stopped before it moved the candidate
        self._recoverUndispatchedCands()

        for node in self.remote_data_handler.getAllRemoteNodes():
            files_dir = os.path.join(node.dirpath, 'files')

            # If the remote node upload path doesn't exist skip it
            if not os.path.isdir(files_dir):
                continue

            # Take back all work of a node with a stop file, or whose code the parent does not accept
            is_newer = self.remote_data_handler.isNodeNewer(files_dir)
            version_ok = is_newer or self.remote_data_handler.nodeAccepted(files_dir)
            stop_present = os.path.isfile(os.path.join(files_dir, 'stop')) or (not version_ok)
            drain_only = (node.capacity == 0)

            # Reclaim pending inputs when stop is set or the node is disabled (drain-only), respecting the
            #   node's stage so a mode-1 node's uploaded phase1 outputs are never treated as phase1 inputs
            if stop_present or drain_only:
                if not version_ok:
                    reason = 'results not accepted'
                else:
                    reason = 'stopfile has appeared' if stop_present else 'node is disabled'
                if node.mode in (MCMODE_PHASE1, 0):
                    cand_dirs = [os.path.join(files_dir, 'candidates')]
                    if stop_present:
                        cand_dirs.append(os.path.join(files_dir, 'candidates', 'inprogress'))
                    for cdir in cand_dirs:
                        files_to_move = glob.glob(os.path.join(cdir, '*.pickle'))
                        if files_to_move:
                            log.info('{} {}, moving candidates'.format(node.nodename, reason))
                            for full_name in files_to_move:
                                src_path, src_name = os.path.split(full_name)
                                self._returnCandInput(src_path, src_name)

                if node.mode in (MCMODE_PHASE2, 0):
                    ph1_dirs = [os.path.join(files_dir, 'phase1')]
                    if stop_present:
                        ph1_dirs.append(os.path.join(files_dir, 'phase1', 'inprogress'))
                    for pdir in ph1_dirs:
                        files_to_move = glob.glob(os.path.join(pdir, '*.pickle'))
                        if files_to_move:
                            log.info('{} {}, moving phase1 files'.format(node.nodename, reason))
                            for full_name in files_to_move:
                                src_path, src_name = os.path.split(full_name)
                                self.returnPhase1Input(src_path, src_name, only_if_claimed=(node.mode == 0), \
                                    node_name=node.nodename)
            elif is_newer:
                self._warnNewerNode(node)
            else:
                # If the stop file isn't present and the node is idle (both queue and inprogress empty),
                #   top it up from the local pool
                targ_dir = os.path.join(files_dir, 'candidates')
                inprog_dir = os.path.join(targ_dir, 'inprogress')
                cand_busy = len(glob.glob(os.path.join(targ_dir, '*.pickle'))) \
                    + len(glob.glob(os.path.join(inprog_dir, '*.pickle')))
                if cand_busy == 0 and node.mode == MCMODE_PHASE1 and node.capacity != 0:
                    log.info('{} idle, giving it extra candidates'.format(node.nodename))

                    # Limit child capacity to MAX_REMOTE_CHILD_CAPACITY if unlimited, and move at most half,
                    #   rounded up so the last queued item also reaches an idle node
                    max_capacity = node.capacity if node.capacity >= 0 else MAX_REMOTE_CHILD_CAPACITY
                    max_to_move = (len(glob.glob(os.path.join(self.candidate_dir, '*.pickle'))) + 1)//2
                    max_capacity = min(max_capacity, max_to_move)
                    os.makedirs(targ_dir, exist_ok=True)
                    i = 0
                    for full_name in sorted(glob.glob(os.path.join(self.candidate_dir, '*.pickle'))):
                        if i >= max_capacity:
                            break
                        src_path, src_name = os.path.split(full_name)
                        base_cand = stripDispatchToken(src_name)
                        if self.candidate_db and (not self.candidate_db.markBeingProcessed(base_cand, \
                            owner=node.nodename)):
                            continue
                        disp_name = makeDispatchedCandName(base_cand)
                        log.info('moving {} to {} as {}'.format(full_name, node.nodename, disp_name))
                        if not safeCopyOrMove(src_name, src_path, targ_dir, targ_name=disp_name, move=True):
                            if self.candidate_db:
                                self.candidate_db.unmarkBeingProcessed(base_cand)
                            continue
                        i += 1

                targ_dir = os.path.join(files_dir, 'phase1')
                inprog_dir = os.path.join(targ_dir, 'inprogress')
                ph1_busy = len(glob.glob(os.path.join(targ_dir, '*.pickle'))) \
                    + len(glob.glob(os.path.join(inprog_dir, '*.pickle')))
                if ph1_busy == 0 and node.mode == MCMODE_PHASE2 and node.capacity != 0:
                    log.info('{} idle, giving it extra phase1 data'.format(node.nodename))

                    # Limit child capacity to MAX_REMOTE_CHILD_CAPACITY if unlimited, and move at most half,
                    #   rounded up so the last queued item also reaches an idle node
                    max_capacity = node.capacity if node.capacity >= 0 else MAX_REMOTE_CHILD_CAPACITY
                    max_to_move = (len(glob.glob(os.path.join(self.phase1_dir, '*.pickle'))) + 1)//2
                    max_capacity = min(max_capacity, max_to_move)
                    os.makedirs(targ_dir, exist_ok=True)
                    i = 0
                    for full_name in sorted(glob.glob(os.path.join(self.phase1_dir, '*.pickle'))):
                        if i >= max_capacity:
                            break
                        src_path, src_name = os.path.split(full_name)
                        if not os.path.isfile(full_name):
                            continue
                        try:
                            tmp_traj = loadPickle(src_path, src_name)
                            if not hasattr(tmp_traj, 'traj_id'):
                                raise ValueError('phase1 object lacks traj_id')
                        except Exception as e:
                            log.warning('unloadable local phase1 {}: {}, quarantining'.format( \
                                src_name, e))
                            tid = extractPhase1TrajId(src_name)
                            if self.trajectory_db and (tid is not None):
                                self.trajectory_db.unmarkBeingProcessed(tid)
                            self._quarantineBadUpload(full_name, os.path.join(self.phase1_dir, \
                                'rejected'), name=src_name)
                            continue

                        # A solution bound to the Earth stays for the Monte Carlo stage of this node, which
                        #   routes it to the geocentric pipeline
                        if (getattr(self, 'geocentric_dir', None) is not None) and boundToEarth(tmp_traj):
                            continue

                        # Retire removed or obsolete same-ID inputs before claiming a newer row
                        if self.trajectory_db is not None:
                            row_status = self.trajectory_db.getTrajStatus(tmp_traj.traj_id, \
                                traj_version=getTrajVersion(tmp_traj))
                            if (row_status == 0) or self.trajectory_db.hasNewerVersion(tmp_traj):
                                log.info('{} was removed or replaced, retiring its input'.format( \
                                    tmp_traj.traj_id))
                                self._retirePhase1Input(src_name, tmp_traj)
                                continue
                            if row_status in (1, 2):
                                traj_obs = set((getattr(tmp_traj, 'obs_ids', None) or []) \
                                    + (getattr(tmp_traj, 'ign_obs_ids', None) or [])) or None
                                if (traj_obs is not None) and self.isSupersededTrajectory( \
                                    tmp_traj.traj_id, obs_ids=traj_obs, \
                                    traj_version=getTrajVersion(tmp_traj)):
                                    log.info('{} input is superseded by a newer solution, ' \
                                        'retiring'.format(tmp_traj.traj_id))
                                    self._retirePhase1Input(src_name, tmp_traj)
                                    continue

                        # Give the assignment a token, which its result has to carry back
                        token = uuid.uuid4().hex
                        if self.trajectory_db and (not self.trajectory_db.markBeingProcessed( \
                            tmp_traj.traj_id, owner=node.nodename, token=token, \
                            traj_version=getTrajVersion(tmp_traj))):
                            continue
                        tmp_traj.assignment_token = token
                        disp_name = makeDispatchedPhase1Name(src_name, tmp_traj.traj_id, token=token)
                        log.info('moving {} to {} as {}'.format(full_name, node.nodename, disp_name))
                        try:
                            savePickle(tmp_traj, targ_dir, disp_name)
                            os.remove(full_name)
                        except Exception as e:
                            log.warning('unable to move {} to {}: {}'.format(full_name, node.nodename, e))
                            if self.trajectory_db:
                                self.trajectory_db.unmarkBeingProcessed(tmp_traj.traj_id, \
                                    traj_version=getTrajVersion(tmp_traj))
                            continue
                        i += 1

            # Reclaim stale work, honoring the child heartbeat for files actively in inprogress/
            refdt = time.time() - wait_time*3600
            hb_path = os.path.join(files_dir, HEARTBEAT_FILE)
            hb_fresh = False
            try:
                if os.path.isfile(hb_path):
                    hb_fresh = os.stat(hb_path).st_mtime >= refdt
            except OSError:
                hb_fresh = False

            log.info('moving any stale data assigned to {}'.format(node.nodename))
            if node.mode in (MCMODE_PHASE1, 0):
                for full_name in glob.glob(os.path.join(files_dir, 'candidates', '*.pickle')):
                    try:
                        if os.stat(full_name).st_mtime < refdt:
                            src_path, src_name = os.path.split(full_name)
                            self._returnCandInput(src_path, src_name)
                    except OSError:
                        pass
                if not hb_fresh:
                    for full_name in glob.glob(os.path.join(files_dir, 'candidates', 'inprogress', \
                            '*.pickle')):
                        try:
                            if os.stat(full_name).st_mtime < refdt:
                                src_path, src_name = os.path.split(full_name)
                                self._returnCandInput(src_path, src_name)
                        except OSError:
                            pass

            if node.mode in (MCMODE_PHASE2, 0):
                for full_name in glob.glob(os.path.join(files_dir, 'phase1', '*.pickle')):
                    try:
                        if os.stat(full_name).st_mtime < refdt:
                            src_path, src_name = os.path.split(full_name)
                            self.returnPhase1Input(src_path, src_name, only_if_claimed=(node.mode == 0), \
                                node_name=node.nodename)
                    except OSError:
                        pass
                if not hb_fresh:
                    for full_name in glob.glob(os.path.join(files_dir, 'phase1', 'inprogress', '*.pickle')):
                        try:
                            if os.stat(full_name).st_mtime < refdt:
                                src_path, src_name = os.path.split(full_name)
                                self.returnPhase1Input(src_path, src_name, only_if_claimed=(node.mode == 0), \
                                    node_name=node.nodename)
                        except OSError:
                            pass

        return



    def touchRemoteHeartbeat(self):
        """ Refresh the remote heartbeat file on the parent node when running as a child. """

        if self.isRemoteChild():
            self.remote_data_handler.touchHeartbeat()



    def isRemoteInputActive(self, datatype, file_name):
        """ Check whether an assigned input file is still in inprogress/ on the parent node.

        Arguments:
            datatype: [str] Queue folder name ('candidates' or 'phase1').
            file_name: [str] Dispatched input file name.

        Return:
            [bool] True if running locally, file_name is empty, or the input is still in inprogress/ on
                the parent; False if the parent has taken it back.
        """

        if (not self.isRemoteChild()) or (not file_name):
            return True
        return self.remote_data_handler.isInputStillInProgress(datatype, file_name, promote_if_queued=True)



    def discardCancelledInput(self, datatype, file_name, cand_id=None):
        """ Drop a local input file that the parent has taken back, without moving it to processed/ or
            producing any receipt or output.

        Arguments:
            datatype: [str] Queue folder name ('candidates' or 'phase1').
            file_name: [str] Local input file name to remove.

        Keyword arguments:
            cand_id: [str] Candidate ID to release in the local candidate database, if applicable. None by
                default.
        """

        if file_name:
            base_dir = self.candidate_dir if datatype == 'candidates' else self.phase1_dir
            local_path = os.path.join(base_dir, file_name)
            if os.path.isfile(local_path):
                try:
                    os.remove(local_path)
                except OSError:
                    pass
            receipt_file = os.path.join(self.output_dir, 'processed_{:s}.txt'.format(datatype))
            if os.path.isfile(receipt_file):
                try:
                    with open(receipt_file, 'r') as f:
                        kept = [ln.strip() for ln in f if ln.strip() and (ln.strip() != file_name)]
                    if kept:
                        writeTextAtomic(receipt_file, '\n'.join(kept) + '\n')
                    else:
                        os.remove(receipt_file)
                except OSError:
                    pass
        if (datatype == 'candidates') and (self.candidate_db is not None) and (cand_id is not None):
            self.candidate_db.unmarkBeingProcessed(cand_id)



    def uploadChildProgress(self, mcmode=MCMODE_PHASE2, verbose=False):
        """ Upload completed child results and receipts immediately after a Monte Carlo item finishes.

        Keyword arguments:
            mcmode: [int] Current processing mode. MCMODE_PHASE2 by default.
            verbose: [bool] Verbose logging. False by default.
        """

        if not self.isRemoteChild():
            return
        if mcmode == MCMODE_PHASE2:
            self.remote_data_handler.uploadToRemote(self.output_dir, db_dir=self.db_dir, db_names=(), \
                verbose=verbose, upload_phase1=False)



    def discardRejectedWork(self):
        """ Set aside the local work of a child whose code the parent does not accept, and clear its
            databases, so it is never uploaded. The parent takes back the inputs of this work.

        Return:
            [str] Folder the local work was moved to.
        """

        reject_dir = os.path.join(self.output_dir, 'rejected_version', \
            datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S'))
        os.makedirs(reject_dir, exist_ok=True)

        # Move the downloaded inputs, the solutions, and the lists of finished inputs
        for name in ['candidates', 'phase1', 'trajectories', 'processed_candidates.txt', \
                'processed_phase1.txt']:
            src = os.path.join(self.output_dir, name)
            if os.path.exists(src):
                shutil.move(src, os.path.join(reject_dir, name))

        # Clear the records of the rejected code from the databases of the child
        if self.trajectory_db is not None:
            self.closeTrajectoryDatabase()
            self.trajectory_db = TrajectoryDatabase(self.db_dir, purge_records=True)
        if self.observations_db is not None:
            self.closeObservationsDatabase()
            self.observations_db = ObservationsDatabase(self.db_dir, purge_records=True)

        return reject_dir



    def getRemoteData(self, verbose=False):
        """
        Used in 'child' mode: Wrapper around the remote data handling function to
        download data from the master for local processing.
        """

        if not self.remote_data_handler or not self.remote_data_handler.initialised:
            log.info('remote data handler not initialised')
            return False

        # Collect candidates or phase1 solutions from the master node
        if self.mc_mode == MCMODE_PHASE1 or self.mc_mode == MCMODE_BOTH:
            status = self.remote_data_handler.collectRemoteData('candidates', self.output_dir, \
                verbose=verbose)
        elif self.mc_mode == MCMODE_PHASE2:
            status = self.remote_data_handler.collectRemoteData('phase1', self.output_dir, verbose=verbose)
        else:
            status = False
        return status



    def getCandidateId(self, matched_observations, verbose=False):
        """ Create a deterministic candidate ID from the earliest detection time, country codes, and
            observation IDs.

        Arguments:
            matched_observations: [list] Matched observation tuples for the candidate.

        Keyword arguments:
            verbose: [bool] Not used. False by default.

        Return:
            cand_id: [str] Candidate identifier.
        """

        # Prefer the earliest observation reference_dt so the candidate ID does not depend on pairing order
        met_dts = [met_obs.reference_dt for _, met_obs, _ in matched_observations \
            if getattr(met_obs, 'reference_dt', None) is not None]
        if met_dts:
            ref_dt = min(met_dts)
            if ref_dt.tzinfo is None:
                ref_dt = ref_dt.replace(tzinfo=datetime.timezone.utc)
        else:
            ref_dt = jd2Date(min([obs.jdt_ref for obs, _, _ in matched_observations]), dt_obj=True, \
                tzinfo=datetime.timezone.utc)
        ctry_list = list(set([met_obs.station_code[:2] for _, met_obs, _ in matched_observations]))
        ctry_list.sort()
        ctries = '_'.join(ctry_list)
        obs_ids = sorted(str(met_obs.id) for _, met_obs, _ in matched_observations)
        obs_hash = hashlib.md5(','.join(obs_ids).encode('utf-8')).hexdigest()[:8]
        cand_id = "{}_{}_{}_c".format(ref_dt.strftime('%Y%m%d_%H%M%S_%f'), ctries, obs_hash)
        return cand_id



    def saveCandidates(self, candidate_trajectories, verbose=False, cand_rebuilds=None):
        """ Save candidates to disk, skipping combinations already recorded in the candidate database.

        Arguments:
            candidate_trajectories: [list] List of candidate observation groups.

        Keyword arguments:
            verbose: [bool] Log candidate details. False by default.
            cand_rebuilds: [dict] Optional mapping from candidate index to deferred step 1b rebuild
                metadata. None by default.
        """

        num_saved = 0
        for cand_idx, matched_observations in enumerate(candidate_trajectories):
            cand_id = self.getCandidateId(matched_observations)
            ref_dt = jd2Date(min([obs.jdt_ref for obs, _, _ in matched_observations]), dt_obj=True, \
                tzinfo=datetime.timezone.utc)
            obs_ids = [met_obs.id for _, met_obs, _ in matched_observations]

            # Write the candidate pickle before recording it in the DB so an interrupted save is retried
            if self.candidate_db.candidateNeedsSaving(cand_id, obs_ids):
                picklename = '{}.pickle'.format(cand_id)

                if verbose:
                    log.info('Candidate {} contains {} observations'.format(picklename, \
                        len(matched_observations)))

                payload = matched_observations
                if cand_rebuilds and (cand_idx in cand_rebuilds):
                    rb = cand_rebuilds[cand_idx]
                    payload = {'observations': matched_observations, 'rebuild': { \
                        'traj_reduced': rb['traj_reduced'], \
                        'unpair_ids': list(rb['unpair_ids']), \
                        'new_obs_ids': list(rb['new_obs_ids'])}}

                if self.saveCandOrTraj(payload, picklename, 'candidates', verbose=True):
                    self.candidate_db.checkAndAddCand(cand_id, ref_dt.timestamp(), obs_ids, verbose=False)
                    if getattr(self, 'last_dispatch_node', None):
                        self.candidate_db.markBeingProcessed(cand_id, owner=self.last_dispatch_node)
                    num_saved += 1
        log.info('skipped {} as marked already-processed'.format(len(candidate_trajectories) - num_saved))

        log.info("-----------------------")
        log.info('Saved {} candidates'.format(num_saved))
        log.info("-----------------------")



    def saveCandOrTraj(self, traj, file_name, savetype='phase1', verbose=True):
        """ Save candidates or phase 1 trajectories and distribute them to remote nodes when configured.

        Arguments:
            traj: [object] The trajectory or candidate to save.
            file_name: [str] File name to write.

        Keyword arguments:
            savetype: [str] Object kind being saved, 'phase1' or 'candidates'. 'phase1' by default.
            verbose: [bool] Log save details. True by default.
        """

        if savetype == 'phase1':
            save_dir = self.phase1_dir
            required_mode = MCMODE_PHASE2
        else:
            save_dir = self.candidate_dir
            required_mode = MCMODE_PHASE1

        chosen_node = None
        self.last_dispatch_node = None
        if self.remote_data_handler and self.remote_data_handler.initialised \
            and self.remote_data_handler.mode == 'parent':

            # Try nodes in a random order and save into the first non-full one, falling back to local dir
            bucket_list = self.remote_data_handler.nodes
            bucket_list[-1].dirpath = save_dir

            bucket_order = list(range(len(bucket_list)))
            secrets.SystemRandom().shuffle(bucket_order)

            for bucket_num in bucket_order:
                bucket = bucket_list[bucket_num]

                if bucket.capacity == 0 or bucket.mode != required_mode:
                    continue

                # If the child isn't the right mode, or the stop-flag exists, skip it
                if bucket.nodename != 'localhost':
                    try:
                        stop_sts = os.path.isfile(os.path.join(bucket.dirpath, 'files', 'stop'))
                    except Exception:
                        continue
                    files_dir = os.path.join(bucket.dirpath, 'files')
                    if stop_sts or self.remote_data_handler.isNodeNewer(files_dir) \
                        or (not self.remote_data_handler.nodeAccepted(files_dir)):
                        continue

                    tmp_save_dir = os.path.join(bucket.dirpath, 'files', savetype)
                    bucket_capacity = bucket.capacity if bucket.capacity >= 0 else MAX_REMOTE_CHILD_CAPACITY
                else:
                    # Saving to localhost
                    tmp_save_dir = save_dir
                    bucket_capacity = bucket.capacity

                os.makedirs(tmp_save_dir, exist_ok=True)

                # Count both queued and in-progress files against the node capacity
                current_workload = len(glob.glob(os.path.join(tmp_save_dir, '*.pickle')))
                if bucket.nodename != 'localhost':
                    inprog_dir = os.path.join(tmp_save_dir, 'inprogress')
                    if os.path.isdir(inprog_dir):
                        current_workload += len(glob.glob(os.path.join(inprog_dir, '*.pickle')))

                if bucket_capacity < 0 or current_workload < bucket_capacity:
                    if bucket.nodename != 'localhost':
                        chosen_node = bucket
                    save_dir = tmp_save_dir
                    break

        # Assign a unique dispatched file name and record ownership when sending to a remote child
        out_file_name = file_name
        claimed = False
        if chosen_node is not None:
            if savetype == 'phase1':
                if self.trajectory_db and hasattr(traj, 'traj_id'):
                    traj_version = getTrajVersion(traj)
                    row_status = self.trajectory_db.getTrajStatus(traj.traj_id, traj_version=traj_version)
                    traj_obs = set((getattr(traj, 'obs_ids', None) or []) \
                        + (getattr(traj, 'ign_obs_ids', None) or [])) or None
                    if (row_status == 0) or self.trajectory_db.hasNewerVersion(traj) \
                        or ((row_status in (1, 2)) and (traj_obs is not None) \
                        and self.isSupersededTrajectory(traj.traj_id, obs_ids=traj_obs, \
                        traj_version=traj_version)):
                        log.info('{} is superseded, skipping remote dispatch'.format(traj.traj_id))
                        return False

                    # Give the assignment a token, which its result has to carry back
                    token = uuid.uuid4().hex
                    if self.trajectory_db.markBeingProcessed(traj.traj_id, owner=chosen_node.nodename, \
                        token=token, traj_version=traj_version):
                        claimed = True
                        traj.assignment_token = token
                        out_file_name = makeDispatchedPhase1Name(file_name, traj.traj_id, token=token)
                        self.last_dispatch_node = chosen_node.nodename
                    else:
                        save_dir = self.phase1_dir
                        chosen_node = None
                else:
                    disp_token = getattr(traj, 'assignment_token', None) or uuid.uuid4().hex
                    out_file_name = makeDispatchedPhase1Name(file_name, getattr(traj, 'traj_id', None), \
                        token=disp_token)
                    self.last_dispatch_node = chosen_node.nodename
            else:
                out_file_name = makeDispatchedCandName(file_name)
                self.last_dispatch_node = chosen_node.nodename

        if chosen_node is not None:
            log.info('saving {} to {}'.format(out_file_name, save_dir))

        try:
            savePickle(traj, save_dir, out_file_name)
        except Exception as e:
            log.warning('unable to save {}: {}'.format(os.path.join(save_dir, out_file_name), e))
            if claimed:
                self.trajectory_db.unmarkBeingProcessed(traj.traj_id, traj_version=getTrajVersion(traj))
            self.last_dispatch_node = None
            return False

        if not os.path.isfile(os.path.join(save_dir, out_file_name)):
            log.warning('unable to save {}'.format(os.path.join(save_dir, out_file_name)))
            if claimed:
                self.trajectory_db.unmarkBeingProcessed(traj.traj_id, traj_version=getTrajVersion(traj))
            self.last_dispatch_node = None
            return False
        return True



def lockStages(db_dir, mcmode, wait=STAGE_LOCK_WAIT):
    """ Lock the stages of the correlator which this process runs on the database, so that a second correlator
        does not run the same stage on it, as both would take the same work and each clears the claims of the
        other at startup. Wait a while for a stage held by another process, so that a restart does not fail
        while the previous process is still exiting.

    Arguments:
        db_dir: [str] Path to the database directory.
        mcmode: [int] Stages to run, as given by --mcmode.

    Keyword arguments:
        wait: [float] Time to wait for a stage held by another process (s). STAGE_LOCK_WAIT by default.

    Return:
        stage_locks: [list] Open lock files to keep until the process ends, or None if another correlator
            still runs one of the stages.
    """

    stage_locks = []
    for stage_bit, stage_name in [(MCMODE_CANDS, 'cands'), (MCMODE_PHASE1, 'simple'), \
            (MCMODE_PHASE2, 'mcphase')]:

        if not (mcmode & stage_bit):
            continue

        # Wait for the previous process if the stage is held
        lock_path = os.path.join(db_dir, '.stage_{:s}.lock'.format(stage_name))
        locked, lock_file = lockFileProcess(lock_path)
        if not locked:
            print("Another correlator is running the {:s} stage on the database in {:s}, waiting up to " \
                "{:.0f} s for it to exit...".format(stage_name, db_dir, wait))
            locked, lock_file = lockFileProcess(lock_path, timeout=wait)

        if not locked:
            print("Another correlator is already running the {:s} stage on the database in {:s}, " \
                "exiting".format(stage_name, db_dir))

            for held_file in stage_locks:
                unlockFileProcess(held_file)

            return None

        stage_locks.append(lock_file)


    return stage_locks



if __name__ == "__main__":

    # Set matplotlib for headless running
    import matplotlib
    matplotlib.use('Agg')


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="""Automatically compute trajectories from RMS data in the given directory. 
The directory structure needs to be the following, for example:
    ./ # root directory
        /HR0001/
            /HR0001_20190707_192835_241084_detected
                ./FTPdetectinfo_HR0001_20190707_192835_241084.txt
                ./platepars_all_recalibrated.json
        /HR0004/
            ./FTPdetectinfo_HR0004_20190707_193044_498581.txt
            ./platepars_all_recalibrated.json
        /...

In essence, the root directory should contain directories of stations (station codes need to be exact), and these directories should
contain data folders. Data folders should have FTPdetectinfo files together with platepar files.""", \
        formatter_class=argparse.RawTextHelpFormatter)

    arg_parser.add_argument('dir_path', type=str, help='Path to the root data directory. Trajectory helper files will be stored here as well.')

    arg_parser.add_argument('-t', '--maxtoffset', metavar='MAX_TOFFSET', \
        help='Maximum time offset between the stations. Default is 10 seconds.', type=float, default=10.0)

    arg_parser.add_argument('-s', '--maxstationdist', metavar='MAX_STATION_DIST', \
        help='Maximum distance (km) between stations of paired meteors. Default is 600 km.', type=float, \
        default=600.0)

    arg_parser.add_argument('-m', '--minerr', metavar='MIN_ARCSEC_ERR', \
        help="Minimum error in arc seconds below which the station won't be rejected. 30 arcsec by default.", \
        type=float)

    arg_parser.add_argument('-M', '--maxerr', metavar='MAX_ARCSEC_ERR', \
        help="Maximum error in arc seconds, above which the station will be rejected. 180 arcsec by default.", \
        type=float)

    arg_parser.add_argument('-v', '--maxveldiff', metavar='MAX_VEL_DIFF', \
        help='Maximum difference in percent between velocities between two stations. Default is 25 percent.', \
        type=float, default=25.0)

    arg_parser.add_argument('-p', '--velpart', metavar='VELOCITY_PART', \
        help='Fraction of the points (0-0.8, not a percentage) from the beginning of the meteor at which the sliding fit for the initial velocity starts, the fit is then scanned up to 0.8 of the points. It has no effect on meteors solved with the drag-coupled solver (see --dragfit). Default is 0.25.', \
        type=float, default=0.25)

    arg_parser.add_argument('-d', '--disablemc', \
        help='Disable Monte Carlo.', action="store_true")

    arg_parser.add_argument('--dragfit', choices=['on', 'auto', 'off'], default='on', \
        help="Use the drag-coupled trajectory solver. 'on' (default) uses it for all meteors (applying --drag-initial-velocity-method on faint meteors and full_drag_fit on meteors with gaps, entry angle <= 10 deg, or long deep tracks). 'auto' uses the drag solver only on those gated meteors and the legacy solver for all others. 'off' uses the legacy solver for all meteors.")

    arg_parser.add_argument('--drag-initial-velocity-method', \
        choices=['full_drag_fit', 'constant_early_velocity', 'early_decel_from_late_drag', \
            'early_decel_from_photometric_mass'], \
        default='early_decel_from_late_drag', \
        help="Early-track deceleration method for the drag-coupled solver on faint meteors. 'early_decel_from_late_drag' (default, no photometry) fits with zero drag over the first 40 percent and reconstructs v_beg from the late-track drag (recommended for GMN). 'early_decel_from_photometric_mass' estimates early deceleration from photometric mass (recommended for calibrated photometry such as EMCCD/CAMO; falls back to late drag if magnitudes are missing). 'constant_early_velocity' fits zero drag over the first 40 percent with no back-correction. 'full_drag_fit' fits monotonic drag from the first point.")

    arg_parser.add_argument('-u', '--uncerttime', \
        help="Compute uncertainties by culling solutions with worse value of the time fit than the LoS solution. This may increase the computation time considerably.", \
        action="store_true")

    arg_parser.add_argument('-l', '--saveplots', \
        help='Save plots to disk.', action="store_true")

    arg_parser.add_argument('-r', '--timerange', metavar='TIME_RANGE', \
        help="""Only compute the trajectories in the given range of time. The time range should be given in the format: "(YYYYMMDD-HHMMSS,YYYYMMDD-HHMMSS)". The Monte Carlo stage alone (--mcmode 2) ignores it and solves everything waiting in phase1.""", \
        type=str)

    arg_parser.add_argument('-a', '--auto', metavar='PREV_DAYS', type=float, default=None, const=5.0, \
        nargs='?', \
        help="""Run continuously taking the data in the last PREV_DAYS to compute the new trajectories and update the old ones. The default time range is 5 days.""")

    arg_parser.add_argument("--cpucores", type=int, default=-1, \
        help="Number of CPU cores used by the Monte Carlo procedure. -1 to use all cores (default).")

    arg_parser.add_argument("--solvecores", type=int, default=1, \
        help="Number of worker processes which fit the simple solutions of the candidates in parallel, in the candidate and simple stages without the Monte Carlo stage. 1 to fit them one after another in the main process (default).")

    arg_parser.add_argument('-o', '--enableOSM', \
        help="Enable OSM based ground plots. Internet connection required.", action="store_true")

    arg_parser.add_argument("--dbdir", type=str, default=None, \
        help="Path to the directory where the trajectory database file will be stored. If not given, the database will be stored in the data directory.")

    arg_parser.add_argument("--outdir", type=str, default=None, \
        help="Path to the directory where the trajectory output files will be stored. If not given, the output will be stored in the data directory.")

    arg_parser.add_argument("--logdir", type=str, default=None, \
        help="Path to the directory where the log files will be stored. If not given, the logs will be stored in the output directory.")

    arg_parser.add_argument("--remotecfg", type=str, default=None, \
        help="Path to wmpl_remote.cfg (or a directory containing it) for distributed processing. " \
            "If not given, looks in the data directory first and then in --dbdir.")

    arg_parser.add_argument('-x', '--maxstations', type=int, default=15, \
        help="Use the best N stations in the solution, -1 for all stations. 15 by default.")

    arg_parser.add_argument('--mcmode', type=int, default=0, \
        help="Stages to run, as a sum of 4 (find candidates), 1 (simple solutions) and 2 (Monte Carlo solutions), see wmpl/Docs/Correlator.md. 0 (default) runs all stages.")

    arg_parser.add_argument('--archivemonths', type=int, default=0, \
        help="Months of records kept in the databases before they are archived. 0 (default) deletes old records instead of archiving them.")

    arg_parser.add_argument('--maxtrajs', type=int, default=None, \
        help="Maximum number of candidates or simple solutions loaded in one pass by the simple (1) or Monte Carlo (2) stage in auto mode. 1000 by default.")

    arg_parser.add_argument('--autofreq', type=int, default=360, \
        help="Minutes from the start of one pass to the start of the next in auto mode. 360 by default.")

    arg_parser.add_argument('--verbose', help='Verbose logging.', default=False, action="store_true")

    arg_parser.add_argument('--addlogsuffix', help='Append the stage to the name of the log file.', default=False, action="store_true")

    arg_parser.add_argument('--ingestcache', help='Keep the observations of the night folders in a local cache in the database folder (ingest.db), so each night folder is read from the data disk again only when its FTPdetectinfo or recalibrated platepars change.', default=False, action="store_true")

    arg_parser.add_argument('--geocentric', default=False, action="store_true", \
        help="Route the solutions bound to the Earth to the queue of the geocentric pipeline instead of the trajectories, and pair the long passes of such objects among the observations left unpaired. Without it, they are handled as before: the simple solution is saved and the Monte Carlo stage rejects it.")

    arg_parser.add_argument('--geocentricdir', type=str, default=None, \
        help="Root folder of the geocentric pipeline, with --geocentric. If not given, geocentric/ in the output directory.")

    arg_parser.add_argument('--radec_at_ref', \
        help="Legacy and incorrect, only to reproduce older solutions. Convert every point's R.A./Dec. to azimuth/altitude at the reference time, as before this option existed, instead of at the time each was computed, which rotates each line of sight by the Earth's rotation since the reference time.", \
        action="store_true")

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    if (cml_args.geocentricdir is not None) and (not cml_args.geocentric):
        arg_parser.error("--geocentricdir needs --geocentric")

    # Make sure the initial velocity part is a fraction, before any data is loaded
    checkVInitPart(cml_args.velpart)

    ############################

    db_dir = cml_args.dbdir
    if db_dir is None:
        db_dir = cml_args.dir_path
    os.makedirs(db_dir, exist_ok=True)

    # Mcmode values
    #   mcmode = 1 -> load candidates and do simple solutions
    #   mcmode = 2 -> load simple solns and do MC solutions
    #   mcmode = 4 -> find candidates only
    #   mcmode = 7 -> do everything
    #   mcmode = 0 -> same as mode 7
    #   bitwise combinations are permissioble so:
    #   4+1 will find candidates and then run simple solutions to populate "phase1"
    #   1+2 will load candidates from "candidates" and solve them completely

    mcmode = MCMODE_ALL if cml_args.mcmode == 0 else cml_args.mcmode


    # Refuse to start a stage which another correlator already runs on this database
    stage_locks = lockStages(db_dir, mcmode)
    if stage_locks is None:
        sys.exit(1)

    mcmodestr = getMcModeStr(mcmode, 1)
    pid_file = None
    if mcmodestr:
        pid_file = os.path.join(db_dir, '.{}.pid'.format(mcmodestr))
        open(pid_file, 'w').write('{}'.format(os.getpid()))

    # Pool of worker processes which fit the simple solutions, stopped by the signal handler
    fit_pools = []

    # Data handle of the current pass, whose databases are closed by the signal handler
    data_handles = []

    # Process ID of the correlator, as its worker processes inherit the signal handler
    main_pid = os.getpid()

    # Signal handler created inline here as it needs access to db_dir
    def signalHandler(sig, frame):
        """ Stop the correlator cleanly on CTRL-C.

        Arguments:
            sig: [int] Signal number.
            frame: [frame] Current stack frame.
        """

        # A worker process stopped by its pool exits at once, the main process does the stopping
        exitWorkerOnSignal(sig, main_pid)

        # Ignore additional signals
        signal.signal(sig, signal.SIG_IGN)
        log.info('======================================')
        log.info('CTRL-C pressed, exiting gracefully....')
        log.info('======================================')
        remote_cfg = resolveRemoteCfgPath(cml_args.dir_path, db_dir=db_dir, \
            remote_cfg=cml_args.remotecfg)
        if os.path.isfile(remote_cfg):
            rdh = RemoteDataHandler(remote_cfg)
            if rdh and rdh.mode == 'child':
                rdh.setStopFlag()
        if os.path.isfile(pid_file):
            os.remove(pid_file)
        for fit_pool in fit_pools:
            fit_pool.terminate()
        for data_handle in data_handles:
            data_handle.closeDatabasesOnStop()
        log.info('DONE')
        log.info('======================================')
        sys.exit(0)

    # Catch only CTRL-C, as the worker processes inherit the handlers and a pool stops them with SIGTERM,
    #   which must end a worker at once even when it is blocked on a lock inherited from the fork
    signal.signal(signal.SIGINT, signalHandler)

    ### Init logging - roll over every day ###

    # Find the log directory
    log_dir = cml_args.logdir
    if log_dir is None:
        log_dir = cml_args.outdir
    if log_dir is None:
        log_dir = cml_args.dir_path

    # Create a log dir if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    # Log the details of every pair and check only in verbose mode
    log.setLevel(logging.DEBUG if cml_args.verbose else logging.INFO)

    # Init the log formatter
    log_formatter = logging.Formatter( \
        fmt='%(asctime)s-%(levelname)-5s-%(module)-15s:%(lineno)-5d- %(message)s', \
        datefmt='%Y/%m/%d %H:%M:%S')

    # Remove any existing handlers - in particular the default one set up in Trajectory.py -
    #   This logger is needed for other users of Trajectory but not by correlateRMS
    for handler in log.handlers[:]:
        log.removeHandler(handler)

    # Init the file handler
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, "correlate_rms_{}.log".format(timestamp))
    if cml_args.addlogsuffix:
        modestr = getMcModeStr(cml_args.mcmode, 1)
        if modestr:
            log_file = os.path.join(log_dir, "correlate_rms_{}_{}.log".format(timestamp, modestr))

    # Delete the logs of all correlator processes older than a week, and list the rotated ones to compress
    n_logs_deleted, log_bytes_freed, logs_to_compress = cleanOldFiles(log_dir, "correlate_rms_*.log*", \
        LOG_KEEP_DAYS, compress_pattern="correlate_rms_*.log.????-??-??")

    # Remove the partial files of a compression which was interrupted more than a day ago
    cleanOldFiles(log_dir, ".correlate_rms_*.gz.part*", 1)

    def rotateLog(source, dest):
        """ Compress the rotated log and delete the logs older than a week, by the time they were last
            written, as the logging handler counts a rotated log only once it is compressed.

        Arguments:
            source: [str] Path to the log file which is rotated.
            dest: [str] Path to the compressed rotated log.
        """

        gzipRotator(source, dest)
        cleanOldFiles(log_dir, "correlate_rms_*.log*", LOG_KEEP_DAYS)

    # Rotate the log at midnight and compress the rotated file
    file_handler = logging.handlers.TimedRotatingFileHandler(log_file, when="midnight")
    file_handler.namer = gzipNamer
    file_handler.rotator = rotateLog
    file_handler.setFormatter(log_formatter)
    log.addHandler(file_handler)

    # Init the console handler (i.e. print to console)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_formatter)
    log.addHandler(console_handler)

    # Compress the older rotated logs in the background, so the correlator does not wait for it
    log.info("Logs: deleted {:d} older than {:d} days ({:.1f} GB), compressing {:d}".format(n_logs_deleted, \
        LOG_KEEP_DAYS, log_bytes_freed/1e9, len(logs_to_compress)))
    if logs_to_compress:
        threading.Thread(target=gzipFiles, args=(logs_to_compress,), daemon=True).start()

    def logUncaughtException(exc_type, exc_value, exc_traceback):
        """ Write an exception which stops the correlator to the log file.

        Arguments:
            exc_type: [type] Exception class.
            exc_value: [Exception] Exception instance.
            exc_traceback: [traceback] Traceback of the exception.
        """

        log.critical("Uncaught exception, the correlator stops", \
            exc_info=(exc_type, exc_value, exc_traceback))

    # Log the uncaught exceptions, which otherwise only go to the console
    sys.excepthook = logUncaughtException

    ###
    if cml_args.autofreq is not None:
        AUTO_RUN_FREQUENCY = cml_args.autofreq/60

    if cml_args.auto is None:
        log.info("Running trajectory estimation once!")
    else:
        log.info("Auto running trajectory estimation every {:.1f} hours using the last {:.1f} days of " \
            "data...".format(AUTO_RUN_FREQUENCY, cml_args.auto))

    # The root folder of the geocentric pipeline, next to the trajectories unless given
    geocentric_dir = None
    if cml_args.geocentric:
        output_dir = cml_args.outdir if cml_args.outdir is not None else cml_args.dir_path
        geocentric_dir = geocentricRoot(output_dir, geocentric_dir=cml_args.geocentricdir)
        log.info("Objects bound to the Earth are queued for the geocentric pipeline in {:s}".format( \
            geocentric_dir))
    else:
        log.info("Objects bound to the Earth are not routed to the geocentric pipeline")

    # Set maximum stations per solution (minimum 2, or -1 for all)
    if cml_args.maxstations is not None:
        if cml_args.maxstations == -1:
            # Set to large number, so we can easily test later
            max_stations = 9999
            log.info('Solutions will use all available stations.')
        else:
            max_stations = max(2, cml_args.maxstations)
            log.info('Solutions will use the best {} stations.'.format(max_stations))
    else:
        max_stations = 15
        log.info('Solutions will use the best {} stations.'.format(max_stations))

    # Init trajectory constraints
    trajectory_constraints = TrajectoryConstraints()
    trajectory_constraints.max_toffset = cml_args.maxtoffset
    trajectory_constraints.max_station_dist = cml_args.maxstationdist
    trajectory_constraints.max_vel_percent_diff = cml_args.maxveldiff
    trajectory_constraints.run_mc = not cml_args.disablemc
    trajectory_constraints.save_plots = cml_args.saveplots
    trajectory_constraints.geometric_uncert = not cml_args.uncerttime
    trajectory_constraints.max_stations = max_stations
    trajectory_constraints.drag_fit_timing = {'auto': 'auto', 'on': True, 'off': False}[cml_args.dragfit]
    trajectory_constraints.drag_initial_velocity_method = cml_args.drag_initial_velocity_method

    if cml_args.minerr is not None:
        trajectory_constraints.min_arcsec_err = cml_args.minerr

    if cml_args.maxerr is not None:
        trajectory_constraints.max_arcsec_err = cml_args.maxerr


    # set the maximum number of trajectories to reprocess when doing the MC uncertainties
    #   set a default of 10 for remote processing and 1000 for local processing
    max_trajs = 1000
    if cml_args.maxtrajs is not None:
        max_trajs = int(cml_args.maxtrajs)

    if mcmode == MCMODE_PHASE2:
        log.info('Reloading at most {} phase1 trajectories.'.format(max_trajs))

    # Set the number of CPU cores
    cpu_cores = cml_args.cpucores
    if (cpu_cores < 1) or (cpu_cores > multiprocessing.cpu_count()):
        cpu_cores = multiprocessing.cpu_count()
    trajectory_constraints.mc_cores = cpu_cores
    log.info("Running using {:d} CPU cores.".format(cpu_cores))

    if mcmode == MCMODE_CANDS:
        log.info('Saving Candidates only')
    elif mcmode == MCMODE_PHASE1:
        log.info('Loading Candidates if needed')
    elif mcmode == MCMODE_ALL:
        log.info('Full processing mode')

    if cml_args.verbose:
        log.info('verbose flag set')
        verbose = True
    else:
        verbose = False

    # The amount of data we'll keep active
    archivemonths = cml_args.archivemonths

    # Start the worker processes which fit the simple solutions in parallel
    fit_pool = None
    if (cml_args.solvecores > 1) and (mcmode & MCMODE_PHASE1) and not (mcmode & MCMODE_PHASE2):
        log.info("Fitting the simple solutions with {:d} worker processes".format(cml_args.solvecores))
        fit_pool = createFitPool(cml_args.solvecores)
        fit_pools.append(fit_pool)

    # Run processing. If the auto run more is not on, the loop will break after one run
    previous_start_time = None

    while True:

        # Clock for measuring script time
        t1 = datetime.datetime.now(datetime.timezone.utc)

        # If auto run is enabled, compute the time range to use
        event_time_range = None
        if cml_args.auto is not None:

            # Compute first date and time to use for auto run
            dt_beg = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=cml_args.auto)

            # If the beginning time is later than the beginning of the previous run, use the beginning of the
            # previous run minus two days as the beginning time
            if previous_start_time is not None:
                if dt_beg > previous_start_time:
                    dt_beg = previous_start_time - datetime.timedelta(days=2)


            # Use now as the upper time limit
            dt_end = datetime.datetime.now(datetime.timezone.utc)

            event_time_range = [dt_beg, dt_end]

            # Make sure that we're not archiving data that we're still processing via the --auto flag
            #   Note that the case where a specific timerange is given is already handled in the
            #   archiveOldRecords function
            if archivemonths:
                # Keep at least the days processed in auto mode, rounded up to whole months
                archivemonths = max(archivemonths, int(np.ceil(cml_args.auto/30)) + 1)

        # Otherwise check if the time range is given
        else:

            # If the time range to use is given, use it
            if cml_args.timerange is not None:

                # Extract time range
                time_beg, time_end = cml_args.timerange.strip("(").strip(")").split(",")
                dt_beg = datetime.datetime.strptime( \
                    time_beg, "%Y%m%d-%H%M%S").replace(tzinfo=datetime.timezone.utc)

                dt_end = datetime.datetime.strptime( \
                    time_end, "%Y%m%d-%H%M%S").replace(tzinfo=datetime.timezone.utc)

                log.info("Custom time range:")
                log.info("    BEG: {:s}".format(str(dt_beg)))
                log.info("    END: {:s}".format(str(dt_end)))

                event_time_range = [dt_beg, dt_end]
            else:
                # Set the timerange to cover all possible dates
                dt_beg = datetime.datetime(2000, 1, 1, 0, 0, 0).replace(tzinfo=datetime.timezone.utc)
                dt_end = datetime.datetime.now().replace(tzinfo=datetime.timezone.utc)
                event_time_range = [dt_beg, dt_end]

        # Init the data handle
        dh = RMSDataHandle( \
            cml_args.dir_path, dt_range=event_time_range, db_dir=cml_args.dbdir, output_dir=cml_args.outdir, \
            mcmode=mcmode, max_trajs=max_trajs, verbose=verbose, archivemonths=archivemonths, \
            auto=cml_args.auto, max_toffset=cml_args.maxtoffset, clear_flags=(not previous_start_time), \
            remote_cfg_path=cml_args.remotecfg, ingest_cache=cml_args.ingestcache, \
            geocentric_dir=geocentric_dir)
        data_handles[:] = [dh]

        # Stop a child whose code the parent does not accept, telling its operator why
        if dh.remote_data_handler and (dh.remote_data_handler.mode == 'child') \
            and (dh.remote_data_handler.version_rejected is not None):

            message = dh.remote_data_handler.version_rejected
            reject_dir = dh.discardRejectedWork()
            print("")
            print("!"*100)
            print(message)
            print("The local work of this node was moved to {:s}.".format(reject_dir))
            print("!"*100)
            print("")
            log.error(message)
            log.error("The local work of this node was moved to {:s}".format(reject_dir))
            if pid_file and os.path.isfile(pid_file):
                os.remove(pid_file)
            sys.exit(1)

        # Stale local status flags are cleared during data-handle initialization before any work is loaded

        # If there is nothing to process and we're in Candidate mode, stop
        if not dh.processing_list and (mcmode & MCMODE_CANDS):
            log.info("")
            log.info("Nothing to process!")
            log.info("Probably everything is already processed.")
            if cml_args.auto is None:
                break
        else:

            ### GENERATE DAILY TIME BINS ###

            if mcmode != MCMODE_PHASE2:
                # Find the range of datetimes of all folders (take only those after the year 2000)
                proc_dir_dts = [entry[3] for entry in dh.processing_list if entry[3] is not None]
                proc_dir_dts = [dt for dt in proc_dir_dts if dt > datetime.datetime(2000, 1, 1, 0, 0, 0, \
                    tzinfo=datetime.timezone.utc)]

                # Reject all folders not within the time range of interest +/- 1 day, to reduce the amount
                #   of data to be loaded
                if event_time_range is not None:

                    dt_beg, dt_end = event_time_range

                    proc_dir_dts = [dt for dt in proc_dir_dts \
                        if (dt >= dt_beg - datetime.timedelta(days=1)) and (dt <= dt_end + datetime.timedelta(days=1))]

                    # To avoid excluding all possible dates
                    if proc_dir_dts == []:
                        proc_dir_dts = [dt_beg - datetime.timedelta(days=1), dt_end + datetime.timedelta(days=1)]

                # Determine the limits of data - add one day to proc_dir_dt_end because each proc dir holds
                #   up to one day's worth of detections
                proc_dir_dt_beg = min(proc_dir_dts)
                proc_dir_dt_end = max(proc_dir_dts) + datetime.timedelta(days=1)

                # Use 6-hour bins in candidate-only mode so solvers receive work more frequently
                bin_length = 0.25 if mcmode == MCMODE_CANDS else 1.0

                # Split the processing into daily chunks
                dt_bins = generateDatetimeBins(
                    proc_dir_dt_beg, proc_dir_dt_end, 
                    bin_days=bin_length, tzinfo=datetime.timezone.utc, reverse=False)

                # check if we've created an extra bucket (might happen if requested timeperiod is less than
                #   24h)
                if event_time_range is not None:
                    if dt_bins[-1][0] > event_time_range[1]:
                        dt_bins.pop(-1)

                    # Drop the bins which end before the time range of interest, as none of their meteors
                    #   are paired
                    dt_bins = [(bin_beg, bin_end) for bin_beg, bin_end in dt_bins \
                        if bin_end > event_time_range[0]]
            else:
                # In mcmode 2 we want to process all loaded trajectories so set the bin start/end accordingly
                dt_bins = [(dh.dt_range[0], dh.dt_range[1])]

            if dh.dt_range is not None:
                # There's some data to process and we're in candidate mode
                if mcmode & MCMODE_CANDS:
                    log.info("")
                    log.info("ALL TIME BINS:")
                    log.info("----------")
                    for bin_beg, bin_end in dt_bins:
                        log.info("{:s}, {:s}".format(str(bin_beg), str(bin_end)))


                ### ###


                # Go through all chunks in time
                for bin_beg, bin_end in dt_bins:

                    if mcmode != MCMODE_PHASE2:

                        # Update the trajectory database, removing any that no longer exist on disk,
                        #   adding any that exist on disk but are missing in the database, and
                        #   removing any duplicates from both disk and database
                        if mcmode == MCMODE_PHASE1:
                            dh.updateTrajectoryDatabase(dt_range=(dh.dt_range[0], dh.dt_range[1]), verbose=verbose)
                        else:
                            dh.updateTrajectoryDatabase(dt_range=(bin_beg, bin_end), verbose=verbose)

                    if mcmode & MCMODE_CANDS:
                        log.info("")
                        log.info("PROCESSING TIME BIN:")
                        log.info("{:s}, {:s}".format(str(bin_beg), str(bin_end)))
                        log.info("-----------------------------")
                        log.info("")

                        # Load the observations with a margin, so meteors at the edges of the bin are paired
                        bin_margin = datetime.timedelta(seconds=dh.loadMargin(mcmode))
                        dh.unpaired_observations = dh.loadUnpairedObservations(dh.processing_list, \
                            dt_range=(bin_beg - bin_margin, bin_end + bin_margin))
                        log.info('loaded {} observations'.format(len(dh.unpaired_observations)))

                    # Run the trajectory correlator
                    tc = TrajectoryCorrelator(dh, trajectory_constraints, cml_args.velpart, data_in_j2000=True, \
                        enableOSM=cml_args.enableOSM, radec_per_point=(not cml_args.radec_at_ref))
                    tc.fit_pool = fit_pool
                    bin_time_range = [bin_beg, bin_end]
                    num_done = tc.run(event_time_range=event_time_range, mcmode=mcmode, bin_time_range=bin_time_range, verbose=verbose)

                    # Upload when work was solved, consumed (also when all fits failed), or left from a failed
                    #   upload before
                    upload_phase1 = bool(mcmode & MCMODE_PHASE1)
                    if dh.remote_data_handler and dh.remote_data_handler.initialised \
                        and dh.remote_data_handler.mode == 'child' \
                        and ((num_done > 0) or dh.remote_data_handler.pendingUpload(dh.output_dir, \
                            db_dir=dh.db_dir, check_phase1=upload_phase1)):
                        log.info('uploading to remote node')

                        # Close the databases and upload the data to the parent node
                        if mcmode != MCMODE_PHASE2:
                            dh.closeTrajectoryDatabase()
                            dh.closeObservationsDatabase()

                        purge_records = False

                        # The Monte Carlo stage does not write the databases (the parent updates them when the
                        #   solutions arrive), so a Monte Carlo child uploads none
                        db_names = () if mcmode == MCMODE_PHASE2 else ('trajectories', 'observations')
                        if dh.remote_data_handler.uploadToRemote(dh.output_dir, db_dir=dh.db_dir, \
                                db_names=db_names, verbose=verbose, upload_phase1=upload_phase1):
                            purge_records = True

                        # If we successfully uploaded data, truncate the tables here so they are clean for the next run
                        #   otherwise do not truncate it, so we push the data next time instead
                        if mcmode != MCMODE_PHASE2:
                            dh.trajectory_db = TrajectoryDatabase(dh.db_dir, purge_records=purge_records)
                            dh.observations_db = ObservationsDatabase(dh.db_dir, purge_records=purge_records)

                    if dh.remote_data_handler and dh.remote_data_handler.initialised \
                        and dh.remote_data_handler.mode == 'parent':
                        # Move any uploaded data and then check and rebalance any pending cands or phase1s
                        dh.moveUploadedData(verbose=verbose)
                        dh.checkAndRedistribCands(wait_time=6, verbose=verbose)

                    # If we're in either of these modes, the correlator will have scooped up available data
                    #   from candidates or phase1 folders so no need to keep looping
                    if mcmode == MCMODE_PHASE1 or mcmode == MCMODE_PHASE2 or mcmode == MCMODE_BOTH:
                        break

                if mcmode & MCMODE_CANDS:
                    dh.closeObservationsDatabase()
                    dh.closeCandidatesDatabase()
                    dh.closeIngestDatabase()
                    dh.closeTrajectoryDatabase()

            else:
                # there were no datasets to process
                log.info('no data to process yet')
            
            log.info("Total run time: {:s}".format(str(datetime.datetime.now(datetime.timezone.utc) - t1)))

            # Store the previous start time
            previous_start_time = copy.deepcopy(t1)



        # Break after one loop if auto mode is not on
        if cml_args.auto is None:
            # Clear the remote data ready flag to indicate we're shutting down
            if dh.remote_data_handler and dh.remote_data_handler.mode == 'child':
                dh.remote_data_handler.setStopFlag()
            if pid_file and os.path.isfile(pid_file):
                os.remove(pid_file)
            if fit_pool is not None:
                fit_pool.close()
                fit_pool.join()
            break

        else:
            if dh.observations_db:
                dh.closeObservationsDatabase()
            if dh.trajectory_db:
                dh.closeTrajectoryDatabase()
            # Otherwise wait to run AUTO_RUN_FREQUENCY hours after the beginning
            wait_time = (datetime.timedelta(hours=AUTO_RUN_FREQUENCY) \
                - (datetime.datetime.now(datetime.timezone.utc) - t1)).total_seconds()

            # Run immediately if the wait time has elapsed
            if wait_time < 0:
                continue

            # Otherwise wait to run
            else:

                # Compute next run time
                next_run_time = datetime.datetime.now(datetime.timezone.utc) \
                    + datetime.timedelta(seconds=wait_time)
                
                log.info("Next run time: {:s}, waiting {:d} seconds...".format(str(next_run_time), 
                                                                               int(wait_time)))

                # Wait to run
                while next_run_time > datetime.datetime.now(datetime.timezone.utc):
                    print("Waiting {:s} to run the trajectory solver...          ".format(str(next_run_time 
                        - datetime.datetime.now(datetime.timezone.utc))))
                    time.sleep(10)
