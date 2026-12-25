# The MIT License

# Copyright (c) 2024 Mark McIntyre

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

""" Python scripts to manage the WMPL SQLite databases. """

from __future__ import print_function, division, absolute_import

import argparse
import copy
import datetime
import hashlib
import json
import logging
import logging.handlers
import os
import pathlib
import posixpath
import sqlite3
import sys
import time
from time import sleep

import numpy as np

from wmpl.Utils.OSTools import storedPath, localPath
from wmpl.Utils.TrajConversions import datetime2JD, jd2Date


log = logging.getLogger("wmpl_logger")

# Number of trajectories recorded in one transaction of the database of trajectory IDs
ID_BATCH_SIZE = 1000

# Name of the database with the history of the trajectory IDs
ID_DB_NAME = 'trajectory_ids.db'

# Version of the tables of trajectories.db, which is saved in the file. Raise it if the older code must not
#   write to the database any more
TRAJ_DB_VERSION = 1



def splitTrajFilePath(traj_file_path):
    """ Split the path of a trajectory file into the output root and the path relative to it, which starts
        with the 'trajectories' folder made by the correlator. The last folder named exactly 'trajectories' is
        used, so an output root whose name contains or is 'trajectories' is not cut.

    Arguments:
        traj_file_path: [str] Path to the trajectory pickle.

    Return:
        (root_path, rel_path):
            - root_path: [str] Output root, ending with a separator, or None if the path has no 'trajectories'
                folder.
            - rel_path: [str] Path relative to the root, with forward slashes, or None.
    """

    parts = pathlib.PurePosixPath(storedPath(traj_file_path)).parts
    if 'trajectories' not in parts[:-1]:
        return None, None

    # Take the last folder named 'trajectories'
    ind = len(parts) - 2 - parts[:-1][::-1].index('trajectories')

    root_path = ""
    if ind > 0:
        root_path = posixpath.join(str(pathlib.PurePosixPath(*parts[:ind])), "")

    return root_path, posixpath.join(*parts[ind:])



def trajPayloadExists(root_path, traj_file_path):
    """ Check if the trajectory file exists, or its phase1 input waits in the queue of the output root.

    Arguments:
        root_path: [str] Output root of the correlator.
        traj_file_path: [str] Path to the trajectory pickle relative to the output root.

    Return:
        [bool] True if the trajectory file or its queued phase1 input exists.
    """

    if os.path.isfile(localPath(root_path, traj_file_path)):
        return True

    # The phase1 input is named after the trajectory folder
    phase1_name = pathlib.PurePosixPath(storedPath(traj_file_path)).parent.name + '_trajectory.pickle'
    for name in [phase1_name, phase1_name + '_processing']:
        if os.path.isfile(os.path.join(root_path, 'phase1', name)):
            return True

    return False



def splitObservationID(obs_id):
    """ Get the station and the time from an observation ID of the form STATIONID_YYYYMMDD-HHMMSS.us_CHECKSUM.

    Arguments:
        obs_id: [str] Observation ID.

    Return:
        (station_id, obs_jd):
            - station_id: [str] Station ID, or None if the ID has another form.
            - obs_jd: [float] Julian date of the mean time of the observation, or None.
    """

    try:
        station_id, obs_time, _ = obs_id.split('_')
        obs_jd = datetime2JD(datetime.datetime.strptime(obs_time, '%Y%m%d-%H%M%S.%f'))
    except ValueError:
        return None, None

    return station_id, obs_jd



def checkTrajDBVersion(db_handle, db_file_path, schema='main'):
    """ Check that a trajectory database was not written by a newer version of WMPL, as this one would not
        know the rules by which its rows are changed.

    Arguments:
        db_handle: [Connection] Open connection to the database.
        db_file_path: [str] Path to the database file, for the message.

    Keyword arguments:
        schema: [str] Name under which the database is attached. 'main' by default.

    Return:
        db_version: [int] Version of the tables. 0 if the database is empty or older than the versions. An
            error is raised if the database is newer than this code.
    """

    db_version = db_handle.execute('pragma {:s}.user_version'.format(schema)).fetchone()[0]
    if db_version > TRAJ_DB_VERSION:
        raise RuntimeError("The database {:s} was written by a newer version of WMPL (tables of version " \
            "{:d}, this version knows up to {:d}). Update WMPL on this computer, nothing was " \
            "changed.".format(db_file_path, db_version, TRAJ_DB_VERSION))

    return db_version



def readTrajObservations(db_file_path):
    """ Read the IDs of all trajectories and their observations from a trajectory database or its archive. The
        database is opened read-only and only for one query, so a running correlator is not held up.

    Arguments:
        db_file_path: [str] Path to the database file.

    Return:
        [list] A (traj_id, status, obs_ids, ign_obs_ids) tuple of every trajectory, as they are stored and in
            the order in which they were added to the file.
    """

    db_uri = "{:s}?mode=ro".format(pathlib.Path(db_file_path).resolve().as_uri())
    con = sqlite3.connect(db_uri, uri=True, timeout=30.0)
    try:
        checkTrajDBVersion(con, db_file_path)
        return con.execute('select traj_id, status, obs_ids, ign_obs_ids from trajectories ' \
            'where traj_id is not NULL order by rowid').fetchall()
    finally:
        con.close()


############################################################
# Classes to handle the Observation and Trajectory databases
############################################################



class ObservationsDatabase(object):
    """ A class to handle the sqlite observations database transparently. """

    def __init__(self, db_path, db_name='observations.db', purge_records=False, verbose=False):
        """ Create an observations database instance.

        Arguments:
            db_path: [str] Path to the location of the database.

        Keyword arguments:
            db_name: [str] Name of the database file. observations.db by default.
            purge_records: [bool] Delete any existing records if True. False by default.
            verbose: [bool] Log the database operations. False by default.
        """

        self.db_path = db_path
        self.db_name = db_name
        db_full_name = os.path.join(db_path, '{}'.format(db_name))
        if verbose:
            log.info('opening database {}'.format(db_full_name))
        con = sqlite3.connect(db_full_name, timeout=30.0)
        self.dbhandle = con
        for retry in range(10):
            try:
                con.execute('pragma journal_mode=wal')
                if purge_records:
                    con.execute('drop table if exists paired_obs')
                    con.execute('drop table if exists migration_meta')
                con.execute('CREATE TABLE IF NOT EXISTS paired_obs(' \
                    'obs_id VARCHAR(36) UNIQUE, obs_dt REAL, status INTEGER)')
                con.execute('CREATE TABLE IF NOT EXISTS migration_meta(key VARCHAR UNIQUE, value VARCHAR)')
                self._commitObsDatabase()
                break
            except sqlite3.OperationalError as e:
                if (('locked' in str(e).lower()) or ('busy' in str(e).lower())) and (retry < 9):
                    sleep(0.2*(retry + 1))
                else:
                    raise



    def setMigrationState(self, state):
        """ Record the JSON migration state in the observations database.

        Arguments:
            state: [str] Migration state string, e.g. 'in_progress' or 'done'.
        """

        for retry in range(10):
            try:
                self.dbhandle.execute( \
                    "insert or replace into migration_meta values ('json_migrated', ?)", (state,))
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to update migration state, try {}/10'.format(retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('failed to update migration state')
                log.warning('reason: {}'.format(e))
                return False
        return False



    def _commitObsDatabase(self):
        """ Commit the observations database. This function exists so we can do lazy writes. """

        self.dbhandle.commit()
        try:
            self.dbhandle.execute('pragma wal_checkpoint(TRUNCATE)')
        except Exception:
            self.dbhandle.execute('pragma wal_checkpoint(PASSIVE)')
        return



    def closeObsDatabase(self):
        """ Close the database, making sure we commit any pending updates. """

        if self.dbhandle:
            self._commitObsDatabase()
            self.dbhandle.close()
            self.dbhandle = None
        return



    def checkObsPaired(self, obs_id, verbose=False):
        """ Check if an observation is already marked paired, i.e. if there is an observation with the
            given obs_id and with status = 1.

        Arguments:
            obs_id: [str] Observation ID to check.

        Keyword arguments:
            verbose: [bool] Log the result. False by default.

        Return:
            [bool] True if paired, False otherwise.
        """

        paired = True
        cur = self.dbhandle.execute('SELECT obs_id FROM paired_obs WHERE obs_id=? and status=1', (obs_id,))
        if cur.fetchone() is None:
            paired = False
        if verbose:
            log.info('{} is {}'.format(obs_id, "Paired" if paired else "Unpaired"))
        return paired



    def addPairedObservations(self, obs_ids, jdt_refs, verbose=False):
        """ Add or update a list of paired observations, setting status = 1.

        Arguments:
            obs_ids: [list] Observation IDs.
            jdt_refs: [list] Julian reference dates of the observations.

        Keyword arguments:
            verbose: [bool] Log the added observations. False by default.

        Return:
            [bool] True if the observations were added, False otherwise.
        """

        if obs_ids is None or jdt_refs is None or len(jdt_refs) != len(obs_ids):
            log.warning('malformed observations data')
            return False

        vals = []
        for obs_id, jdt_ref in zip(obs_ids, jdt_refs):
            vals.append({"obs_id": obs_id, "obs_dt": jdt_ref, "status": 1})

        if verbose:
            log.info('adding {} to paired_obs table'.format(obs_ids))
        for retry in range(10):
            try:
                self.dbhandle.executemany('insert or replace into paired_obs values(:obs_id, :obs_dt, ' \
                    ':status)', vals)
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed add paired_obs  {}, try {}/10'.format(vals, retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('unable to insert paired ops')
                log.warning(e)
                return False

        # If we get this far, the retries failed but no other error occurred
        return  False



    def unpairObs(self, obs_ids, verbose=False):
        """ Mark observations unpaired. If an entry exists in the database, its status is updated to 0.

        Arguments:
            obs_ids: [list] Observation IDs.

        Keyword arguments:
            verbose: [bool] Log the unpaired observations. False by default.

        Return:
            [bool] True if the observations were updated, False otherwise.
        """

        if len(obs_ids) < 1:
            log.warning('no obs_ids supplied to unpairObs')
            return False

        qmarks = '?,'*len(obs_ids)

        if verbose:
            log.info('unpairing {}'.format(obs_ids))
        for retry in range(10):
            try:
                self.dbhandle.execute('update paired_obs set status = 0 where obs_id in ({})'.format( \
                    qmarks[:-1]), obs_ids)
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to update {} in database, try {}/10'.format(obs_ids, retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('failed to unpair {}'.format(obs_ids))
                log.warning('reason: {}'.format(e))
                return False

        # If we get to here, the retries failed
        return False



    def getLinkedObservations(self, jdt_ref):
        """ Return a list of observation IDs linked with a trajectory, based on the jdt_ref of the
            trajectory.

        Arguments:
            jdt_ref: [float] Julian reference date of the trajectory.

        Return:
            [list] Observation IDs linked with the trajectory.
        """

        cur = self.dbhandle.execute("SELECT obs_id FROM paired_obs WHERE obs_dt=? and status=1", \
            (round(jdt_ref, 10),))
        return [x[0] for x in cur.fetchall()]



    def safeDetachDatabase(self, dbname):
        """ Detach an attached database, ignoring any errors.

        Arguments:
            dbname: [str] Name under which the database is attached.
        """

        try:
            self.dbhandle.execute("detach database '{}'".format(dbname))
        except Exception:
            pass



    def archiveObsDatabase(self, db_path, arch_prefix, archdate_jd):
        """ Archive the records older than archdate_jd to a database {arch_prefix}_observations.db.

        Arguments:
            db_path: [str] Path to the location of the archive database.
            arch_prefix: [str] Prefix to apply, typically of the form yyyymm. Set this to None to purge
                without archiving.
            archdate_jd: [float] Julian date before which to archive the data. Set this to None to archive
                or purge anything older than 21 days.

        Return:
            [bool] True if the records were archived and purged, False otherwise.
        """

        if archdate_jd is None:
            archdate = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=21)
            archdate_jd = datetime2JD(archdate)

        purge_ok = True
        log.info('{} observations database'.format("Archiving" if arch_prefix else "Purging"))

        # Create the archive database if it does not exist

        for retry in range(10):
            try:
                if arch_prefix:
                    # Open and close to create it if needed, then attach, copy the records and delete them
                    #   from the original db
                    archdb_name = '{}_observations.db'.format(arch_prefix)
                    archdb = ObservationsDatabase(db_path, archdb_name)
                    archdb.closeObsDatabase()
                    archdb_fullname = os.path.join(db_path, '{}'.format(archdb_name))
                    self.dbhandle.execute("attach database ? as archdb", (archdb_fullname,))

                    # Check the table exists before trying to copy from it
                    res = self.dbhandle.execute("SELECT count(name) FROM archdb.sqlite_master WHERE " \
                        "name='paired_obs'").fetchall()

                    # Hold the write lock from the copy to the deletion, so no record is added in between
                    self.dbhandle.commit()
                    self.dbhandle.execute('begin immediate')
                    if res[0][0] > 0:
                        self.dbhandle.execute('insert or replace into archdb.paired_obs '\
                            'select obs_id, obs_dt, status from paired_obs where obs_dt < ?', \
                            (archdate_jd,))

                    # Delete the copied records in the same transaction
                    self.deleteOldObs(archdate_jd)
                    self.dbhandle.commit()
                    self.dbhandle.execute("detach database 'archdb'")
                    return True

                return self.purgeObsDatabase(archdate_jd=archdate_jd)
            except sqlite3.OperationalError as e:
                log.warning('failed to archive observations, try {}/10'.format(retry + 1))
                log.warning('reason: {}'.format(e))
                self.dbhandle.rollback()
                self.safeDetachDatabase('archdb')
                sleep(1)
            except Exception as e:
                log.warning('unable to archive observations database')
                log.warning('reason: {}'.format(e))
                self.dbhandle.rollback()
                self.safeDetachDatabase('archdb')
                return False

        # If we got this far, the retries failed
        self.dbhandle.commit()
        self.safeDetachDatabase('archdb')
        return  False



    def deleteOldObs(self, archdate_jd):
        """ Delete the paired observations from before a Julian date, without committing, so the caller can
            do it in one transaction with copying them to the archive.

        Arguments:
            archdate_jd: [float] Julian date before which to delete.
        """

        res = self.dbhandle.execute('select count(*) from paired_obs where obs_dt < ?', \
            (archdate_jd,)).fetchall()
        log.info('  purging {} records from paired_obs'.format(res[0][0]))
        self.dbhandle.execute('delete from paired_obs where obs_dt < ?', (archdate_jd,))



    def purgeObsDatabase(self, archdate_jd=None):
        """ Purge the records from before a specified julian date.

        Keyword arguments:
            archdate_jd: [float] Julian date before which to purge. Records more than 21 days old are
                purged if None. None by default.

        Return:
            [bool] True if the records were purged, False otherwise.
        """

        if archdate_jd is None:
            archdate = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=21)
            archdate_jd = datetime2JD(archdate)

        for retry in range(10):
            try:
                self.deleteOldObs(archdate_jd)
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to purge observations database, try {}/10'.format(retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('failed to purge observations database')
                log.warning('reason: {}'.format(e))
                return False

        # If we got this far, the retries failed
        return  False



    def copyObsJsonRecords(self, paired_obs, dt_range=None):
        """ Copy the data from the legacy JSON database to the new database between the dates specified
            in dt_range, shifted back by 2 days so observations in the first bin overlap are included.
            When dt_range is None, all records are copied.

        Arguments:
            paired_obs: [dict] JSON dictionary of the paired observations from the old database, keyed by
                station ID.

        Keyword arguments:
            dt_range: [list] Date range to operate on, as (beg, end) datetime objects, or None to copy all
                records. None by default.
        """

        # Shift dt_beg back by 2 days so observations in the dt_beg - 1 day first-bin overlap are migrated
        if (dt_range is None) or ((dt_range[0] is None) and (dt_range[1] is None)):
            dt_beg = None
            dt_end = None
            range_desc = 'all records'
        else:
            dt_beg = None if dt_range[0] is None else (dt_range[0] - datetime.timedelta(days=2))
            dt_end = dt_range[1]
            range_desc = '{} to {}'.format(dt_beg.isoformat() if dt_beg is not None else 'start', \
                dt_end.isoformat() if dt_end is not None else 'end')

        log.info('-----------------------------')
        log.info('moving recent observations to sqlite - this may take some time....')
        log.info('observation date range {}'.format(range_desc))

        batch = []
        batch_size = 10000
        i = 0

        def _flushBatch(rows):
            for retry in range(10):
                try:
                    self.dbhandle.executemany( \
                        'insert or ignore into paired_obs values (?, ?, ?)', rows)
                    self.dbhandle.commit()
                    return True
                except sqlite3.OperationalError as e:
                    log.warning('failed to insert observation batch, try {}/10'.format(retry + 1))
                    log.warning('reason: {}'.format(e))
                    sleep(1)
                except Exception as e:
                    log.warning('unable to insert observation batch')
                    log.warning('reason: {}'.format(e))
                    return False
            return False

        for stat_id in paired_obs.keys():
            for obs_id in paired_obs[stat_id]:
                try:
                    obs_date = datetime.datetime.strptime(obs_id.split('_')[1], '%Y%m%d-%H%M%S.%f')
                except Exception:
                    obs_date = datetime.datetime(2000, 1, 1, 0, 0, 0)
                obs_date = obs_date.replace(tzinfo=datetime.timezone.utc)

                if ((dt_beg is None) or (obs_date >= dt_beg)) and ((dt_end is None) or (obs_date < dt_end)):
                    batch.append((obs_id, datetime2JD(obs_date), 1))
                    i += 1
                    if len(batch) >= batch_size:
                        if not _flushBatch(batch):
                            raise sqlite3.OperationalError("unable to copy the legacy observations")
                        batch = []
                    if (i%100000) == 0:
                        log.info('moved {} observations'.format(i))

        if batch:
            if not _flushBatch(batch):
                raise sqlite3.OperationalError("unable to copy the legacy observations")
        self._commitObsDatabase()
        log.info('done - moved {} observations'.format(i))
        log.info('-----------------------------')
        return



    def mergeObsDatabase(self, source_db_path):
        """ Merge in the records from another database, for example from a remote node.

        Arguments:
            source_db_path: [str] Full name and path of the source database to merge from.

        Return:
            [bool] True if the records were merged, False otherwise.
        """

        if not os.path.isfile(source_db_path):
            log.warning('source database missing: {}'.format(source_db_path))
            return False

        for retry in range(10):
            try:
                self.dbhandle.execute("attach database ? as sourcedb", (source_db_path,))
                rws = self.dbhandle.execute("SELECT count(name) FROM sourcedb.sqlite_master WHERE " \
                    "name='paired_obs'").fetchall()
                if rws[0][0] == 0:
                    # The table is missing so there is nothing to do
                    log.info('  no records in {} to merge'.format(source_db_path))
                else:
                    # Observations which the parent unpaired (to rebuild their trajectory) stay unpaired, so a
                    #   replayed child snapshot cannot pair them again
                    self.dbhandle.execute('insert or replace into paired_obs ' \
                        'select obs_id, obs_dt, status from sourcedb.paired_obs where obs_id not in ' \
                        '(select obs_id from paired_obs where status=0)')
                self.dbhandle.commit()
                self.dbhandle.execute("detach database 'sourcedb'")
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to merge paired_obs from {}, try {}/10'.format(source_db_path, retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
                self.dbhandle.commit()
                self.safeDetachDatabase('sourcedb')
            except Exception as e:
                log.warning('unable to archive observations database')
                log.warning(e)
                self.dbhandle.commit()
                self.safeDetachDatabase('sourcedb')
                return False

        # If we got this far, the retries failed
        self.dbhandle.commit()
        self.safeDetachDatabase('sourcedb')
        return  False


############################################################



def getTrajVersion(traj):
    """ Get the version of a trajectory solution. Solutions from before the versions are the first ones.

    Arguments:
        traj: [Trajectory object] Full or reduced trajectory.

    Return:
        [int] Version.
    """

    return getattr(traj, 'traj_version', None) or 1



def versionCondition(traj_version):
    """ Write the SQL condition for the version of a trajectory. An empty version means 1.

    Arguments:
        traj_version: [int] Version, or None for any version.

    Return:
        condition, values: [tuple] Text which is added to the condition for the trajectory ID, and a tuple
            with its values.
    """

    if traj_version is None:
        return "", ()

    return " and ifnull(traj_version, 1)=?", (int(traj_version),)



class TrajectoryDatabase(object):
    """ A class to handle the sqlite trajectory database transparently. """

    def __init__(self, db_path, db_name='trajectories.db', purge_records=False, verbose=False):
        """ Init the trajectory database.

        Arguments:
            db_path: [str] Path to the location to store the database.

        Keyword arguments:
            db_name: [str] Database name. trajectories.db by default.
            purge_records: [bool] Delete any existing records if True. False by default.
            verbose: [bool] Log the database operations. False by default.
        """

        self.db_path = db_path
        self.db_name = db_name
        db_full_name = os.path.join(db_path, '{}'.format(db_name))
        log.info('opening database {}'.format(db_full_name))
        con = sqlite3.connect(db_full_name, timeout=30.0)
        self.dbhandle = con

        # Use write-ahead logging and idempotent DDL so concurrent stages can initialize the DB safely
        for retry in range(10):
            try:
                # Do not touch the database if it is newer than this code
                try:
                    checkTrajDBVersion(con, db_full_name)
                except RuntimeError:
                    con.close()
                    raise

                con.execute('pragma journal_mode=wal')
                if purge_records:
                    con.execute('drop table if exists trajectories')
                    con.execute('drop table if exists failed_trajectories')
                    con.execute('drop table if exists rejected_obs')
                    con.execute('drop table if exists rejected_obs_versions')
                    con.execute('drop table if exists disk_sync')
                    con.execute('drop table if exists publish_journal')
                    con.commit()
                con.execute("""CREATE TABLE IF NOT EXISTS trajectories(
                            jdt_ref REAL UNIQUE,
                            traj_id VARCHAR UNIQUE,
                            traj_file_path VARCHAR,
                            participating_stations VARCHAR,
                            ignored_stations VARCHAR,
                            radiant_eci_mini VARCHAR,
                            state_vect_mini VARCHAR,
                            phase_1_only INTEGER,
                            v_init REAL,
                            gravity_factor REAL,
                            v0z REAL,
                            v_avg REAL,
                            rbeg_jd REAL,
                            rend_jd REAL,
                            rbeg_lat REAL,
                            rbeg_lon REAL,
                            rbeg_ele REAL,
                            rend_lat REAL,
                            rend_lon REAL,
                            rend_ele REAL,
                            obs_ids VARCHAR,
                            ign_obs_ids VARCHAR,
                            status INTEGER,
                            cand_id VARCHAR,
                            claim_owner VARCHAR) """)
                # NOTE: traj_id is not set as unique as some fails will have traj_id None
                con.execute("""CREATE TABLE IF NOT EXISTS failed_trajectories(
                            jdt_ref REAL UNIQUE,
                            traj_id VARCHAR,
                            traj_file_path VARCHAR,
                            participating_stations VARCHAR,
                            ignored_stations VARCHAR,
                            radiant_eci_mini VARCHAR,
                            state_vect_mini VARCHAR,
                            phase_1_only INTEGER,
                            v_init REAL,
                            gravity_factor REAL,
                            obs_ids VARCHAR,
                            ign_obs_ids VARCHAR,
                            status INTEGER,
                            cand_id VARCHAR) """)
                con.execute('CREATE TABLE IF NOT EXISTS rejected_obs(' \
                    'traj_id VARCHAR, obs_id VARCHAR, UNIQUE(traj_id, obs_id))')

                # Rejected observations of the later versions of the trajectories
                con.execute('CREATE TABLE IF NOT EXISTS rejected_obs_versions(' \
                    'traj_id VARCHAR, traj_version INTEGER, obs_id VARCHAR, ' \
                    'UNIQUE(traj_id, traj_version, obs_id))')

                # Time when each day folder of trajectories was last matched to the database
                con.execute('CREATE TABLE IF NOT EXISTS disk_sync(' \
                    'day VARCHAR UNIQUE, listed_at REAL, exact_at REAL)')

                # Changes of the files and databases which are not finished, see addJournalEntry()
                con.execute('CREATE TABLE IF NOT EXISTS publish_journal(' \
                    'entry_id INTEGER PRIMARY KEY, started VARCHAR, entry VARCHAR, status INTEGER DEFAULT 1)')
                con.commit()
                break
            except sqlite3.OperationalError as e:
                if (('locked' in str(e).lower()) or ('busy' in str(e).lower())) and (retry < 9):
                    sleep(0.2*(retry + 1))
                else:
                    raise

        # Update the table structure as needed, as it may change between versions
        self.checkAndAddNewCols()
        return



    def checkAndAddNewCols(self):
        """ Add any new columns missing from the trajectories and failed_trajectories tables, and save the
            version of the tables.
        """

        # The version of a solution is empty in rows from before the versions, which means 1
        table_cols = { \
            'trajectories': [('cand_id', 'VARCHAR'), ('claim_owner', 'VARCHAR'), \
                ('claim_token', 'VARCHAR'), ('traj_version', 'INTEGER')], \
            'failed_trajectories': [('cand_id', 'VARCHAR'), ('traj_version', 'INTEGER')]}

        for retry in range(10):
            try:
                for table_name, cols_to_add in table_cols.items():
                    existing_cols = set(rw[1] for rw in self.dbhandle.execute( \
                        'pragma table_info({})'.format(table_name)).fetchall())
                    for col_name, col_type in cols_to_add:
                        if col_name not in existing_cols:
                            try:
                                self.dbhandle.execute('alter table {} add {} {}'.format( \
                                    table_name, col_name, col_type))
                            except sqlite3.OperationalError as e:
                                if 'duplicate column name' not in str(e).lower():
                                    raise

                if checkTrajDBVersion(self.dbhandle, self.db_name) < TRAJ_DB_VERSION:
                    self.dbhandle.execute('pragma user_version={:d}'.format(TRAJ_DB_VERSION))
                self.dbhandle.commit()
                return
            except sqlite3.OperationalError as e:
                if (('locked' in str(e).lower()) or ('busy' in str(e).lower())) and (retry < 9):
                    sleep(0.2*(retry + 1))
                else:
                    raise



    def _commitTrajDatabase(self, verbose=False):
        """ Commit the trajectory database. This function exists so we can do lazy writes.

        Keyword arguments:
            verbose: [bool] Log the commit. False by default.
        """

        if verbose:
            log.info('commit trajdb')
        self.dbhandle.commit()
        try:
            self.dbhandle.execute('pragma wal_checkpoint(TRUNCATE)')
        except Exception:
            try:
                self.dbhandle.execute('pragma wal_checkpoint(PASSIVE)')
            except Exception:
                pass
        return



    def closeTrajDatabase(self, verbose=False):
        """ Close the database, making sure we commit any pending updates.

        Keyword arguments:
            verbose: [bool] Log the closing. False by default.
        """

        if verbose:
            log.info('close trajdb')
        if self.dbhandle:
            for retry in range(10):
                try:
                    self._commitTrajDatabase(verbose=verbose)
                    self.dbhandle.close()
                    self.dbhandle = None
                    return
                except sqlite3.OperationalError as e:
                    log.warning('failed to commit and close {}, try {}/10'.format(self.db_name, retry + 1))
                    log.warning('reason: {}'.format(e))
                    sleep(1)
                except Exception as e:
                    log.warning('unable to close traj database')
                    log.warning('reason: {}'.format(e))
                    sleep(2)

        # If we got this far, the retries failed
        return



    def addJournalEntry(self, entry):
        """ Write down a change of several files and databases before it begins, so it can be finished or
            undone if the process stops in the middle of it.

        Arguments:
            entry: [dict] Description of the change, which can be saved as JSON.

        Return:
            [int] ID of the entry, or None if it could not be saved.
        """

        started = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')

        return self._writeJournal('insert into publish_journal (started, entry) values (?, ?)', \
            (started, json.dumps(entry)))



    def updateJournalEntry(self, entry_id, entry):
        """ Replace the description of a change in the journal.

        Arguments:
            entry_id: [int] ID of the entry.
            entry: [dict] New description.

        Return:
            [bool] True if it was saved, False otherwise.
        """

        return self._writeJournal('update publish_journal set entry=? where entry_id=?', \
            (json.dumps(entry), entry_id)) is not None



    def removeJournalEntry(self, entry_id):
        """ Remove a change from the journal once it is finished or undone.

        Arguments:
            entry_id: [int] ID of the entry.

        Return:
            [bool] True if it was removed, False otherwise.
        """

        return self._writeJournal('delete from publish_journal where entry_id=?', (entry_id,)) is not None



    def setJournalEntryAside(self, entry_id):
        """ Keep a damaged entry in the journal without returning it again.

        Arguments:
            entry_id: [int] ID of the entry.

        Return:
            [bool] True if it was set aside, False otherwise.
        """

        return self._writeJournal('update publish_journal set status=0 where entry_id=?', \
            (entry_id,)) is not None



    def _writeJournal(self, query, values):
        """ Change the journal, trying again while the database is locked.

        Arguments:
            query: [str] SQL query.
            values: [tuple] Values of the query.

        Return:
            [int] ID of the last added entry, or None if the change could not be saved.
        """

        for retry in range(10):
            try:
                cur = self.dbhandle.execute(query, values)
                self.dbhandle.commit()
                return cur.lastrowid
            except sqlite3.OperationalError as e:
                log.warning("failed to write to the journal, try {}/10".format(retry + 1))
                log.warning("reason: {}".format(e))
                sleep(1)

        return None



    def getJournalEntries(self):
        """ Get the changes which were begun and not finished.

        Return:
            [list] An (entry_id, started, entry) tuple of every change, from the oldest to the newest. The
                entry is None if it cannot be read.
        """

        try:
            rows = self.dbhandle.execute('select entry_id, started, entry from publish_journal ' \
                'where status=1 order by entry_id').fetchall()
        except sqlite3.Error as e:
            log.warning("unable to read the journal: {}".format(e))
            return []

        entries = []
        for entry_id, started, entry_str in rows:
            try:
                entry = json.loads(entry_str)
            except (TypeError, ValueError):
                entry = None
            entries.append((entry_id, started, entry))

        return entries



    def hasTrajectories(self):
        """ Check if the database has any trajectories. The removed ones count too, but not the ones whose
            files are still being imported.

        Return:
            [bool] True if it has at least one.
        """

        return self.dbhandle.execute("select 1 from trajectories where claim_owner is not 'importing' " \
            "limit 1").fetchone() is not None



    def checkTrajIfFailed(self, traj_reduced, verbose=False):
        """ Check if a trajectory was marked failed.

        Arguments:
            traj_reduced: [TrajectoryReduced object] Trajectory to check.

        Keyword arguments:
            verbose: [bool] Not used. False by default.

        Return:
            [bool] True if there is a failed trajectory with the same traj_id or jdt_ref and a matching
                list of stations, False otherwise.
        """

        if not hasattr(traj_reduced, 'jdt_ref') or not hasattr(traj_reduced, 'participating_stations') \
            or not hasattr(traj_reduced, 'ignored_stations'):
            return False

        station_set = set(traj_reduced.participating_stations + traj_reduced.ignored_stations)
        if hasattr(traj_reduced, 'traj_id') and traj_reduced.traj_id is not None \
            and traj_reduced.traj_id != 'None':
            traj_id = traj_reduced.traj_id
            res = self.dbhandle.execute('SELECT traj_id, participating_stations, ignored_stations ' \
                'FROM failed_trajectories WHERE traj_id=? and status=1', (traj_id,))
        else:
            test_jdt = traj_reduced.jdt_ref
            res = self.dbhandle.execute('SELECT traj_id, participating_stations, ignored_stations ' \
                'FROM failed_trajectories WHERE jdt_ref=? and status=1', (test_jdt,))

        for row in res.fetchall():
            traj_stations = set(json.loads(row[1]) + json.loads(row[2]))
            if traj_stations == station_set:
                return True
        return False



    def _prepareTrajValues(self, traj_reduced, failed=False, stsflag=1):
        """ Convert a reduced trajectory into a dictionary of SQLite-compatible column values.

        Arguments:
            traj_reduced: [TrajectoryReduced object] Trajectory to serialize.

        Keyword arguments:
            failed: [bool] True for failed_trajectories, False for trajectories. False by default.
            stsflag: [int] Status code to store. 1 by default.

        Return:
            vals: [dict] Column values ready for SQLite binding.
        """

        vals = copy.deepcopy(traj_reduced.__dict__)

        # Remove the output_dir part from the path so that the data are location-independent
        rel_path = None
        if hasattr(traj_reduced, 'traj_file_path') and traj_reduced.traj_file_path:
            _, rel_path = splitTrajFilePath(traj_reduced.traj_file_path)
        vals['traj_file_path'] = rel_path if rel_path is not None else ""

        # Generate a deterministic unique ID for legacy non-failed trajectories missing traj_id
        raw_traj_id = getattr(traj_reduced, 'traj_id', None)
        if raw_traj_id is None:
            if failed:
                vals['traj_id'] = 'None'
            else:
                path_key = vals['traj_file_path'] or str(getattr(traj_reduced, 'traj_file_path', ""))
                path_hash = hashlib.md5(path_key.encode('utf-8')).hexdigest()[:8]
                jdt_val = getattr(traj_reduced, 'jdt_ref', None)
                if jdt_val is not None:
                    vals['traj_id'] = 'legacy_{:.6f}_{}'.format(float(jdt_val), path_hash)
                else:
                    vals['traj_id'] = 'legacy_{}'.format(path_hash)
        else:
            vals['traj_id'] = raw_traj_id

        vals['participating_stations'] = json.dumps([]) if not hasattr(traj_reduced, \
            'participating_stations') or traj_reduced.participating_stations is None else \
            json.dumps(traj_reduced.participating_stations)
        vals['ignored_stations'] = json.dumps([]) if not hasattr(traj_reduced, 'ignored_stations') \
            or traj_reduced.ignored_stations is None else json.dumps(traj_reduced.ignored_stations)
        vals['obs_ids'] = json.dumps([]) if not hasattr(traj_reduced, 'obs_ids') \
            or traj_reduced.obs_ids is None else json.dumps(traj_reduced.obs_ids)
        vals['ign_obs_ids'] = json.dumps([]) if not hasattr(traj_reduced, 'ign_obs_ids') \
            or traj_reduced.ign_obs_ids is None else json.dumps(traj_reduced.ign_obs_ids)

        vals['v_init'] = 0 if not hasattr(traj_reduced, 'v_init') or traj_reduced.v_init is None else \
            traj_reduced.v_init

        vals['radiant_eci_mini'] = json.dumps([0, 0, 0]) if traj_reduced.radiant_eci_mini is None else \
            json.dumps(traj_reduced.radiant_eci_mini)
        vals['state_vect_mini'] = json.dumps([0, 0, 0]) if traj_reduced.state_vect_mini is None else \
            json.dumps(traj_reduced.state_vect_mini)
        vals['status'] = stsflag

        # Records from the legacy JSON database do not have the newer fields
        vals['cand_id'] = getattr(traj_reduced, 'cand_id', None)
        vals['traj_version'] = getTrajVersion(traj_reduced)
        vals['claim_owner'] = None
        for key in ['jdt_ref', 'phase_1_only', 'gravity_factor', 'v0z', 'v_avg', 'rbeg_jd', 'rend_jd', \
                'rbeg_lat', 'rbeg_lon', 'rbeg_ele', 'rend_lat', 'rend_lon', 'rend_ele']:
            vals.setdefault(key, None)

        return vals



    def addTrajectory(self, traj_reduced, failed=False, force_add=True, verbose=False):
        """ Add or update an entry in the database, setting status = 1.

        Arguments:
            traj_reduced: [TrajectoryReduced object] Trajectory to add.

        Keyword arguments:
            failed: [bool] Add the trajectory to the fails list if True. False by default.
            force_add: [bool] Replace any existing entry if True. True by default.
            verbose: [bool] Log the added trajectory. False by default.

        Return:
            [int] 1 if the trajectory was added (or its stale path corrected), 0 if it or a newer solution of
                it exists in the database already, -1 if it is an on-disk duplicate or an older solution of a
                copy the database points at and which exists.
        """

        tblname = 'failed_trajectories' if failed else 'trajectories'

        try:
            vals = self._prepareTrajValues(traj_reduced, failed=failed, stsflag=1)
        except Exception as e:
            log.warning('malformed trajectory')
            log.warning(e)
            return 0

        # Do not replace a newer solution of the same trajectory
        check_traj_id = vals['traj_id']
        if (not failed) and (check_traj_id != 'None'):
            row = self.dbhandle.execute('select status, traj_file_path from trajectories where traj_id=? ' \
                'and ifnull(traj_version, 1)>?', (check_traj_id, vals['traj_version'])).fetchone()
            if row is not None:
                log.info("{} is not added, as there is a newer solution of it".format(check_traj_id))

                # A folder found on the disk is only a leftover if the newer solution is in another folder
                if (not force_add) and (row[0] == 1):
                    root_path, new_tr_path = splitTrajFilePath(traj_reduced.traj_file_path)
                    if (root_path is not None) and (new_tr_path != row[1]) \
                        and os.path.isfile(localPath(root_path, row[1])):
                        return -1

                return 0

        # If force_add is False, do not replace any existing entry (in distributed mode, an on-disk
        #   duplicate may get created with the same traj_id but a different path)
        if (not force_add) and (check_traj_id is not None) and (check_traj_id != 'None'):
            # Active rows, and rows marked as being processed (status=2) whose claim must not be cleared
            rws = self.dbhandle.execute( \
                'select traj_id, traj_file_path, status, ifnull(traj_version, 1) from {} where ' \
                'status>=1 and traj_id=?'.format(tblname), (check_traj_id,)).fetchall()
            if len(rws) > 0:
                # Never overwrite or clear an active Monte Carlo claim (status=2) during a disk scan
                for rw in rws:
                    if rw[2] == 2:
                        return 0

                # Check if the traj_file_path is the same, using the root of the output tree to turn the
                #   stored relative path back into a file path
                root_path, new_tr_path = splitTrajFilePath(traj_reduced.traj_file_path)
                if root_path is None:
                    root_path, new_tr_path = "", storedPath(traj_reduced.traj_file_path)

                for rw in rws:

                    # The row of an older solution is replaced
                    if rw[3] < vals['traj_version']:
                        continue

                    db_tr_path = rw[1]
                    if new_tr_path == db_tr_path:
                        # The database already contains this trajectory, so skip it
                        return 0

                    # A copy at another path is only a duplicate if the copy the database points at still
                    #   exists, otherwise the row is stale (the folder was renamed or moved, e.g. by a Monte
                    #   Carlo run that shifted jdt_ref, without the database being updated) and this is the
                    #   only copy left, so fall through and point the row at it instead (returning -1 here
                    #   would make the caller delete the only copy)
                    if os.path.isfile(localPath(root_path, db_tr_path)):
                        return -1

        # A disk scan does not replace another trajectory at the same reference time which is being
        #   processed, or which holds all observations of the one on disk and whose files or queued phase1
        #   input exist, as the folder on disk is then an older solution of the same meteor
        if (not force_add) and (vals['jdt_ref'] is not None):
            rws = self.dbhandle.execute( \
                'select traj_id, traj_file_path, status, obs_ids, ign_obs_ids from {} where status>=1 ' \
                'and jdt_ref=? and traj_id<>?'.format(tblname), \
                (vals['jdt_ref'], str(check_traj_id))).fetchall()
            if rws:
                root_path, new_tr_path = splitTrajFilePath(traj_reduced.traj_file_path)
                if root_path is None:
                    root_path, new_tr_path = "", storedPath(traj_reduced.traj_file_path)
                disk_obs = set((getattr(traj_reduced, 'obs_ids', None) or []) \
                    + (getattr(traj_reduced, 'ign_obs_ids', None) or []))
                for other_id, other_path, other_status, other_obs_json, other_ign_json in rws:
                    if other_status == 2:
                        return 0
                    other_obs = set(json.loads(other_obs_json or '[]') + json.loads(other_ign_json or '[]'))
                    if disk_obs and (disk_obs <= other_obs) and (other_path != new_tr_path) \
                        and trajPayloadExists(root_path, other_path):
                        return -1

        if verbose:
            log.info("    adding {} to {}".format(vals['traj_id'], tblname))

        for retry in range(10):
            try:
                if failed:
                    self.dbhandle.execute('insert or replace into failed_trajectories (' \
                        'jdt_ref,traj_id,traj_file_path,participating_stations,ignored_stations,' \
                        'radiant_eci_mini,state_vect_mini,phase_1_only,v_init,gravity_factor,' \
                        'obs_ids,ign_obs_ids,status,cand_id,traj_version) values(' \
                        ':jdt_ref,:traj_id,:traj_file_path,:participating_stations,:ignored_stations,' \
                        ':radiant_eci_mini,:state_vect_mini,:phase_1_only,:v_init,:gravity_factor,' \
                        ':obs_ids,:ign_obs_ids,:status,:cand_id,:traj_version)', \
                        vals)
                else:
                    self.dbhandle.execute('insert or replace into trajectories (' \
                        'jdt_ref,traj_id,traj_file_path,participating_stations,ignored_stations,' \
                        'radiant_eci_mini,state_vect_mini,phase_1_only,v_init,gravity_factor,' \
                        'v0z,v_avg,rbeg_jd,rend_jd,rbeg_lat,rbeg_lon,rbeg_ele,' \
                        'rend_lat,rend_lon,rend_ele,obs_ids,ign_obs_ids,status,cand_id,claim_owner,' \
                        'traj_version) values(' \
                        ':jdt_ref,:traj_id,:traj_file_path,:participating_stations,:ignored_stations,' \
                        ':radiant_eci_mini,:state_vect_mini,:phase_1_only,:v_init,:gravity_factor,' \
                        ':v0z,:v_avg,:rbeg_jd,:rend_jd,:rbeg_lat,:rbeg_lon,:rbeg_ele,' \
                        ':rend_lat,:rend_lon,:rend_ele,' \
                        ':obs_ids,:ign_obs_ids,:status,:cand_id,:claim_owner,:traj_version)', \
                        vals)
                self.dbhandle.commit()
                return 1
            except sqlite3.OperationalError as e:
                log.warning('failed to insert {}, try {}/10'.format(vals["traj_id"], retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('unable to insert {} into traj database'.format(vals["traj_id"]))
                log.warning('reason: {}'.format(e))
                return 0

        # If we got this far, the retries failed
        return 0



    def updateTrajectoryAfterMC(self, traj_reduced, verbose=False):
        """ Atomically update an active or claimed trajectory row with its Monte Carlo solution so a
            trajectory removed concurrently is never resurrected. Sets self.last_mc_update_error to True if
            the update failed because of a database error rather than a missing, removed, or superseded row.

        Arguments:
            traj_reduced: [TrajectoryReduced object] Monte Carlo trajectory to store.

        Keyword arguments:
            verbose: [bool] Log the update. False by default.

        Return:
            [bool] True if an active or claimed row was updated, False otherwise.
        """

        self.last_mc_update_error = False

        try:
            vals = self._prepareTrajValues(traj_reduced, failed=False, stsflag=1)
        except Exception as e:
            log.warning('malformed trajectory')
            log.warning(e)
            return False

        if verbose:
            log.info('    updating {} after MC'.format(vals['traj_id']))

        sql = 'update trajectories set jdt_ref=:jdt_ref, traj_file_path=:traj_file_path, ' \
            'participating_stations=:participating_stations, ignored_stations=:ignored_stations, ' \
            'radiant_eci_mini=:radiant_eci_mini, state_vect_mini=:state_vect_mini, ' \
            'phase_1_only=:phase_1_only, v_init=:v_init, gravity_factor=:gravity_factor, ' \
            'v0z=:v0z, v_avg=:v_avg, rbeg_jd=:rbeg_jd, rend_jd=:rend_jd, ' \
            'rbeg_lat=:rbeg_lat, rbeg_lon=:rbeg_lon, rbeg_ele=:rbeg_ele, ' \
            'rend_lat=:rend_lat, rend_lon=:rend_lon, rend_ele=:rend_ele, ' \
            'obs_ids=:obs_ids, ign_obs_ids=:ign_obs_ids, status=:status, cand_id=:cand_id, ' \
            'claim_owner=NULL ' \
            'where traj_id=:traj_id and status in (1, 2) and ifnull(traj_version, 1)=:traj_version'

        new_obs = set(json.loads(vals['obs_ids'] or '[]') + json.loads(vals['ign_obs_ids'] or '[]'))

        for retry in range(10):
            try:
                # Reject the MC result of another version, or an obsolete one if the same traj_id was already
                #   augmented with more obs
                cur_row = self.dbhandle.execute( \
                    'select obs_ids, ign_obs_ids from trajectories where traj_id=? and status in (1, 2) ' \
                    'and ifnull(traj_version, 1)=?', (vals['traj_id'], vals['traj_version'])).fetchone()
                if cur_row is None:
                    self.dbhandle.rollback()
                    return False
                existing_obs = set(json.loads(cur_row[0] or '[]') + json.loads(cur_row[1] or '[]'))
                if new_obs < existing_obs:
                    self.dbhandle.rollback()
                    return False

                # Clear any logically removed (status=0) row holding the new jdt_ref before updating,
                #   and roll back if this trajectory itself was removed concurrently
                self.dbhandle.execute( \
                    'delete from trajectories where jdt_ref=? and traj_id<>? and status=0', \
                    (vals['jdt_ref'], vals['traj_id']))
                cur = self.dbhandle.execute(sql, vals)
                if cur.rowcount > 0:
                    self.dbhandle.commit()
                    return True
                self.dbhandle.rollback()
                return False
            except sqlite3.OperationalError as e:
                try:
                    self.dbhandle.rollback()
                except Exception:
                    pass
                log.warning('failed to update {} after MC, try {}/10'.format(vals['traj_id'], retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                try:
                    self.dbhandle.rollback()
                except Exception:
                    pass
                self.last_mc_update_error = True
                log.warning('unable to update {} after MC'.format(vals['traj_id']))
                log.warning('reason: {}'.format(e))
                return False
        self.last_mc_update_error = True
        return False



    def addRejectedObs(self, traj_id, obs_ids, traj_version=1):
        """ Record observations that failed to extend a trajectory so step 1b skips them on future passes.

        Arguments:
            traj_id: [str] Trajectory ID.
            obs_ids: [iterable] Observation IDs to record as rejected for this trajectory.

        Keyword arguments:
            traj_version: [int] Version of the solution which they did not extend. 1 by default.

        Return:
            [bool] True if recorded, False otherwise.
        """

        if (traj_id is None) or (not obs_ids):
            return False

        # The table of the first versions cannot get another column, as older code fills it by position
        sql = 'insert or ignore into rejected_obs values (?, ?)'
        rows = [(traj_id, obs_id) for obs_id in obs_ids]
        if traj_version > 1:
            sql = 'insert or ignore into rejected_obs_versions values (?, ?, ?)'
            rows = [(traj_id, traj_version, obs_id) for obs_id in obs_ids]

        for retry in range(10):
            try:
                self.dbhandle.executemany(sql, rows)
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to record rejected obs for {}, try {}/10'.format(traj_id, retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('unable to record rejected obs for {}'.format(traj_id))
                log.warning('reason: {}'.format(e))
                return False
        return False



    def getRejectedObs(self, traj_id, traj_version=1):
        """ Retrieve observations previously recorded as unable to extend the given trajectory.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            traj_version: [int] Version of the solution. 1 by default.

        Return:
            [set] Rejected observation IDs for this trajectory.
        """

        if traj_id is None:
            return set()

        try:
            if traj_version > 1:
                rws = self.dbhandle.execute('select obs_id from rejected_obs_versions where traj_id=? and ' \
                    'traj_version=?', (traj_id, traj_version)).fetchall()
            else:
                rws = self.dbhandle.execute( \
                    'select obs_id from rejected_obs where traj_id=?', (traj_id,)).fetchall()
            return set(rw[0] for rw in rws)
        except Exception as e:
            log.warning('unable to read rejected obs for {}'.format(traj_id))
            log.warning('reason: {}'.format(e))
            return set()



    def _deleteRejectedObs(self, traj_id, traj_version=None):
        """ Delete the observations which were rejected for a trajectory, without committing it.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            traj_version: [int] Only the solution with this version, or any one if None. None by default.
        """

        if (traj_version is None) or (traj_version == 1):
            self.dbhandle.execute('delete from rejected_obs where traj_id=?', (traj_id,))

        condition, values = versionCondition(traj_version)
        self.dbhandle.execute('delete from rejected_obs_versions where traj_id=?' + condition, \
            (traj_id,) + values)



    def deleteUnusedRejectedObs(self):
        """ Delete the rejected observations of the trajectories which are no longer in the database, without
            committing it.
        """

        for table_name in ('rejected_obs', 'rejected_obs_versions'):
            self.dbhandle.execute('delete from {} where traj_id not in (select traj_id from ' \
                'trajectories)'.format(table_name))



    def removeTrajectoryById(self, traj_id, failed=False, only_active=False, traj_version=None, \
        verbose=False):
        """ Mark a trajectory removed, matching on the traj_id. If an entry exists, its status is updated
            to 0.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            failed: [bool] Remove the trajectory from the fails list if True. False by default.
            only_active: [bool] Remove the trajectory only if it is active (status=1), and not if it was
                claimed for processing, returning False then. False by default.
            traj_version: [int] Only the solution with this version, or any one if None. None by default.
            verbose: [bool] Log the removal. False by default.

        Return:
            [bool] True if the trajectory was marked removed, False otherwise.
        """

        if traj_id is None:
            log.info('not possible to remove if traj_id is None')
            return False

        if verbose:
            log.info('removing {}'.format(traj_id))

        table_name = 'failed_trajectories' if failed else 'trajectories'
        condition, values = versionCondition(traj_version)
        for retry in range(10):
            try:
                cur = self.dbhandle.execute("update {} set status=0 where traj_id=?{}{}".format(table_name, \
                    condition, " and status=1" if only_active else ""), (traj_id,) + values)

                # The trajectory was claimed, or the row holds another version
                if (cur.rowcount == 0) and (only_active or (condition and (self.dbhandle.execute( \
                    'select 1 from {} where traj_id=?'.format(table_name), (traj_id,)).fetchone() \
                    is not None))):
                    self.dbhandle.commit()
                    return False

                if not failed:
                    self._deleteRejectedObs(traj_id, traj_version=traj_version)
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to mark {} deleted, try {}/10'.format(traj_id, retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('failed to mark {} deleted'.format(traj_id))
                log.warning(e)
                return False

        # If we got this far, the retries failed
        return  False



    def deleteTrajectoryById(self, traj_id, traj_version=None):
        """ Delete the row of a trajectory, so that the same solution is not taken for a removed one when it
            is published again, e.g. after its publication was rolled back.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            traj_version: [int] Only the solution with this version, or any one if None. None by default.

        Return:
            [bool] True if the row was deleted or did not exist, False otherwise.
        """

        if traj_id is None:
            return False

        condition, values = versionCondition(traj_version)
        for retry in range(10):
            try:
                self.dbhandle.execute("delete from trajectories where traj_id=?" + condition, \
                    (traj_id,) + values)
                self._deleteRejectedObs(traj_id, traj_version=traj_version)
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning("failed to delete {}, try {}/10".format(traj_id, retry + 1))
                log.warning("reason: {}".format(e))
                sleep(1)
            except Exception as e:
                log.warning("failed to delete {}".format(traj_id))
                log.warning(e)
                return False

        # If we got this far, the retries failed
        return False



    def getTrajectories(self, output_dir, jdt_range, failed=False, inc_deleted=False, inc_processing=False, \
            verbose=False):
        """ Get a list of trajectories between two julian dates.

        Arguments:
            output_dir: [str] output_dir specified when invoking CorrelateRMS, which is prepended to the
                trajectory path.
            jdt_range: [tuple] Julian dates to retrieve the data between. If the second date is None, all
                data up to today are retrieved.

        Keyword arguments:
            failed: [bool] Retrieve the failed trajectories rather than the successful ones if True. False
                by default.
            inc_deleted: [bool] Include logically deleted trajectories. False by default.
            inc_processing: [bool] Include trajectories being processed (status=2), flagged with
                being_processed=True. False by default.
            verbose: [bool] Log the date range. False by default.

        Return:
            trajs: [list] JSON dictionaries of the reduced trajectories.
        """

        # Explicitly specify the columns here to avoid column-order issues
        traj_fields = ','.join(['jdt_ref', 'traj_id', 'traj_file_path', \
            'participating_stations', 'ignored_stations', \
            'radiant_eci_mini', 'state_vect_mini', \
            'phase_1_only', 'v_init', 'gravity_factor', \
            'v0z', 'v_avg', 'rbeg_jd', 'rend_jd', \
            'rbeg_lat', 'rbeg_lon', 'rbeg_ele', \
            'rend_lat', 'rend_lon', 'rend_ele', \
            'obs_ids', 'ign_obs_ids', 'cand_id', 'status', 'ifnull(traj_version, 1)'])

        failed_traj_fields = ','.join(['jdt_ref', 'traj_id', 'traj_file_path', \
            'participating_stations', 'ignored_stations', \
            'radiant_eci_mini', 'state_vect_mini', \
            'phase_1_only', 'v_init', 'gravity_factor', \
            'obs_ids', 'ign_obs_ids', 'cand_id', 'ifnull(traj_version, 1)'])

        jdt_start, jdt_end = jdt_range
        if inc_deleted:
            sts_test = ""
        elif inc_processing:
            sts_test = 'and status>=1'
        else:
            sts_test = 'and status=1'

        table_name = 'failed_trajectories' if failed else 'trajectories'
        req_fields = failed_traj_fields if failed else traj_fields

        if verbose:
            log.info('getting trajectories between {} and {}'.format( \
                jd2Date(jdt_start, dt_obj=True).strftime("%Y%m%d_%H%M%S.%f"), \
                jd2Date(jdt_end, dt_obj=True).strftime("%Y%m%d_%H%M%S.%f")))

        if not jdt_end:
            rows = self.dbhandle.execute("SELECT {} FROM {} WHERE jdt_ref>=? {}".format( \
                req_fields, table_name, sts_test), (jdt_start,)).fetchall()
        else:
            rows = self.dbhandle.execute("SELECT {} FROM {} WHERE jdt_ref>=? and jdt_ref<=? {}".format( \
                req_fields, table_name, sts_test), (jdt_start, jdt_end,)).fetchall()

        # SQLite stores NaN as NULL, so restore it in the floating point columns
        float_cols = set(range(8, 10)) if failed else set(range(8, 20))

        trajs = []
        for rw in rows:
            rw = [np.nan if (x == 'NaN') or ((i in float_cols) and (x is None)) else x \
                for i, x in enumerate(rw)]
            if failed:
                json_dict = {'jdt_ref': rw[0], 'traj_id': rw[1], \
                    'traj_file_path': localPath(output_dir, rw[2]), \
                    'participating_stations': json.loads(rw[3]), \
                    'ignored_stations': json.loads(rw[4]), \
                    'radiant_eci_mini': json.loads(rw[5]), \
                    'state_vect_mini': json.loads(rw[6]), \
                    'phase_1_only': rw[7], 'v_init': rw[8], 'gravity_factor': rw[9], \
                    'obs_ids': json.loads(rw[10]), 'ign_obs_ids': json.loads(rw[11]), \
                    'cand_id': rw[12], 'traj_version': rw[13], \
                    }
            else:
                json_dict = {'jdt_ref': rw[0], 'traj_id': rw[1], \
                    'traj_file_path': localPath(output_dir, rw[2]), \
                    'participating_stations': json.loads(rw[3]), \
                    'ignored_stations': json.loads(rw[4]), \
                    'radiant_eci_mini': json.loads(rw[5]), \
                    'state_vect_mini': json.loads(rw[6]), \
                    'phase_1_only': rw[7], 'v_init': rw[8], 'gravity_factor': rw[9], \
                    'v0z': rw[10], 'v_avg': rw[11], \
                    'rbeg_jd': rw[12], 'rend_jd': rw[13], \
                    'rbeg_lat': rw[14], 'rbeg_lon': rw[15], 'rbeg_ele': rw[16], \
                    'rend_lat': rw[17], 'rend_lon': rw[18], 'rend_ele': rw[19], \
                    'obs_ids': json.loads(rw[20]), 'ign_obs_ids': json.loads(rw[21]), \
                    'cand_id': rw[22], 'being_processed': (rw[23] == 2), 'traj_version': rw[24], \
                    }

            trajs.append(json_dict)
        return trajs



    def getTrajBasics(self, output_dir, jdt_range, failed=False, verbose=False):
        """ Get a list of minimal trajectory details between two dates.

        Arguments:
            output_dir: [str] output_dir specified when invoking CorrelateRMS, which is prepended to the
                trajectory path.
            jdt_range: [tuple] Julian dates to retrieve the data between. All trajectories are retrieved if
                the first date is None, and only those at exactly the first date if the second is None.

        Keyword arguments:
            failed: [bool] Retrieve the fails if True, otherwise the successful trajectories. False by
                default.
            verbose: [bool] Not used. False by default.

        Return:
            trajs: [list] JSON dictionaries of trajectory data, suitable for feeding into
                TrajectoryReduced.
        """

        jdt_start, jdt_end = jdt_range
        table_name = 'failed_trajectories' if failed else 'trajectories'
        col_list = ','.join(['jdt_ref', 'traj_id', 'traj_file_path', 'obs_ids', 'ign_obs_ids', 'cand_id', \
            'ifnull(traj_version, 1)'])
        if not jdt_start:
            rows = self.dbhandle.execute("SELECT {} FROM {} where status=1 order by jdt_ref".format( \
                col_list, table_name)).fetchall()
        elif not jdt_end:
            rows = self.dbhandle.execute("SELECT {} FROM {} WHERE jdt_ref=? and status=1 " \
                "order by jdt_ref".format(col_list, table_name), (jdt_start,)).fetchall()
        else:
            rows = self.dbhandle.execute("SELECT {} FROM {} WHERE jdt_ref>=? and jdt_ref<=? and status=1 " \
                "order by jdt_ref".format(col_list, table_name), (jdt_start, jdt_end,)).fetchall()
        trajs = []
        for rw in rows:
            trajs.append({'jdt_ref': rw[0], 'traj_id': rw[1], \
                'traj_file_path': localPath(output_dir, rw[2]), \
                'obs_ids': json.loads(rw[3]), 'ign_obs_ids': json.loads(rw[4]), 'cand_id': rw[5], \
                'traj_version': rw[6]})
        return trajs



    def getTrajById(self, output_dir, traj_id, failed=False, verbose=False):
        """ Get the basic trajectory details based on a traj_id.

        Arguments:
            output_dir: [str] output_dir specified when invoking CorrelateRMS, which is prepended to the
                trajectory path.
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            failed: [bool] Retrieve the fails if True, otherwise the successful trajectories. False by
                default.
            verbose: [bool] Not used. False by default.

        Return:
            trajs: [list] JSON dictionaries of trajectory data, suitable for feeding into
                TrajectoryReduced.
        """

        table_name = 'failed_trajectories' if failed else 'trajectories'
        rows = self.dbhandle.execute("select jdt_ref, traj_id, traj_file_path, obs_ids, ign_obs_ids, " \
            "ifnull(traj_version, 1) from {} where traj_id=?".format(table_name), (traj_id,)).fetchall()
        trajs = []
        for rw in rows:
            trajs.append({'jdt_ref': rw[0], 'traj_id': rw[1], \
                'traj_file_path': localPath(output_dir, rw[2]), \
                'obs_ids': json.loads(rw[3] or '[]'), 'ign_obs_ids': json.loads(rw[4] or '[]'), \
                'traj_version': rw[5]})
        return trajs



    def obsUsedByActive(self, obs_ids):
        """ Find which of the given observations are used by an active trajectory, or one being processed.

        Arguments:
            obs_ids: [list] Observation IDs.

        Return:
            used: [set] The given observation IDs which an active trajectory uses.
        """

        target_ids = set(obs_ids)
        if not target_ids:
            return set()

        # Restrict the scan to a narrow jdt_ref window when all observation IDs carry valid timestamps
        obs_jds = []
        all_parsed = True
        for obs_id in target_ids:
            try:
                obs_dt = datetime.datetime.strptime(obs_id.split('_')[1], '%Y%m%d-%H%M%S.%f')
                obs_dt = obs_dt.replace(tzinfo=datetime.timezone.utc)
                obs_jds.append(datetime2JD(obs_dt))
            except Exception:
                all_parsed = False
                break

        if all_parsed and obs_jds:
            jd_min = min(obs_jds) - 0.1
            jd_max = max(obs_jds) + 0.1
            rws = self.dbhandle.execute('select obs_ids, ign_obs_ids from trajectories where status>=1 ' \
                'and jdt_ref>=? and jdt_ref<=?', (jd_min, jd_max)).fetchall()
        else:
            rws = self.dbhandle.execute( \
                'select obs_ids, ign_obs_ids from trajectories where status>=1').fetchall()

        used = set()
        for obs_json, ign_json in rws:
            traj_obs = set(json.loads(obs_json or '[]') + json.loads(ign_json or '[]'))
            used |= (target_ids & traj_obs)
            if len(used) == len(target_ids):
                break
        return used



    def getTrajStatus(self, traj_id, traj_version=None):
        """ Get the status of a trajectory, 1 if active, 2 if being processed and 0 if removed.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            traj_version: [int] Only the solution with this version, or any one if None. None by default.

        Return:
            [int] The status, or None if the trajectory is not in the database.
        """

        condition, values = versionCondition(traj_version)
        try:
            rws = self.dbhandle.execute('select status from trajectories WHERE traj_id=?' + condition, \
                (traj_id,) + values).fetchall()
        except Exception as e:
            log.warning('problem reading the status of {}'.format(traj_id))
            log.warning('reason: {}'.format(e))
            return None
        if len(rws) == 0:
            return None
        return max(rw[0] for rw in rws)



    def hasNewerVersion(self, traj):
        """ Check if the database has a newer solution of a trajectory, which can also be a removed one.

        Arguments:
            traj: [Trajectory object] Full or reduced trajectory.

        Return:
            [bool] True if there is a newer solution with the same trajectory ID.
        """

        row = self.dbhandle.execute('select 1 from trajectories where traj_id=? and ' \
            'ifnull(traj_version, 1)>?', (getattr(traj, 'traj_id', None), getTrajVersion(traj))).fetchone()

        return row is not None



    def isBeingProcessed(self, traj_id, clear=False, traj_version=None):
        """ Check if a trajectory is already being processed.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            clear: [bool] Check instead that the trajectory is not being processed if True. False by
                default.
            traj_version: [int] Only the solution with this version, or any one if None. None by default.

        Return:
            [bool] True if the trajectory is found and has the expected status, False otherwise.
        """

        condition, values = versionCondition(traj_version)
        try:
            chk = self.dbhandle.execute('select traj_id from trajectories WHERE traj_id=? and ' \
                'status=?' + condition, (traj_id, 1 if clear else 2) + values).fetchall()
            if len(chk) == 0:
                return False
            return True
        except Exception as e:
            log.warning('problem checking if {} is already being processed'.format(traj_id))
            log.warning('reason: {}'.format(e))
            return False



    def markBeingProcessed(self, traj_id, clear=False, owner='local', token=None, traj_version=None):
        """ Mark or unmark a trajectory as being processed.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            clear: [bool] Clear the 'being processed' marker instead of setting it. False by default.
            owner: [str] Claim owner ('local' or remote node name) when setting the claim. 'local' by
                default.
            token: [str] Token of the assignment of the trajectory to a remote node, which its result has
                to carry (see getClaimToken). None by default.
            traj_version: [int] Only the solution with this version, or any one if None. None by default.

        Return:
            [bool] True if the trajectory is found and was then marked being processed, False if there
                was an error.
        """

        condition, values = versionCondition(traj_version)
        for retry in range(10):
            try:
                # Claim only an active row, and release only a claimed one, so a removed trajectory is not
                #   brought back and two workers cannot both claim the same row
                statuscode = 1 if clear else 2
                prev_status = 2 if clear else 1
                claim_val = None if clear else owner
                token_val = None if clear else token
                cur = self.dbhandle.execute( \
                    'update trajectories set status=?, claim_owner=?, claim_token=? WHERE traj_id=? ' \
                    'and status=?' + condition, (statuscode, claim_val, token_val, traj_id, prev_status) \
                    + values)
                self.dbhandle.commit()
                if clear:
                    return self.isBeingProcessed(traj_id, clear, traj_version=traj_version)
                return cur.rowcount > 0
            except sqlite3.OperationalError as e:
                log.warning('failed to update {} to {}, retry {}/10'.format(traj_id, statuscode, retry + 1))
                sleep(1)
            except Exception as e:
                log.warning('problem marking {} as being processed'.format(traj_id))
                log.warning(str(e))
                return False

        # If we get to here, the retries failed
        return False



    def getClaimToken(self, traj_id, traj_version=None):
        """ Get the token of the current assignment of a trajectory to a remote node. It is set when the
            trajectory is given to a node and cleared when the claim is released or the work taken back,
            except by the import of its Monte Carlo solution, as its receipt still has to be checked.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            traj_version: [int] Only the solution with this version, or any one if None. None by default.

        Return:
            (claim_owner, claim_token):
                - claim_owner: [str] Owner of the claim, or None.
                - claim_token: [str] Token of the assignment, or None.
        """

        condition, values = versionCondition(traj_version)
        try:
            row = self.dbhandle.execute('select claim_owner, claim_token from trajectories where ' \
                'traj_id=?' + condition, (traj_id,) + values).fetchone()
        except Exception as e:
            log.warning('unable to read the claim of {}: {}'.format(traj_id, e))
            return None, None

        if row is None:
            return None, None

        return row[0], row[1]



    def clearClaimToken(self, traj_id, token):
        """ Clear the token of an assignment once its receipt is installed.

        Arguments:
            traj_id: [str] Trajectory ID.
            token: [str] Token of the assignment.
        """

        try:
            self.dbhandle.execute('update trajectories set claim_token=NULL where traj_id=? ' \
                'and claim_token=?', (traj_id, token))
            self.dbhandle.commit()
        except Exception as e:
            log.warning('unable to clear the claim token of {}: {}'.format(traj_id, e))



    def unmarkBeingProcessed(self, traj_id, traj_version=None):
        """ Clear the 'being processed' marker of a trajectory.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            traj_version: [int] Only the solution with this version, or any one if None. None by default.

        Return:
            [bool] True if the trajectory is found with the marker cleared, False otherwise.
        """

        return self.markBeingProcessed(traj_id, clear=True, traj_version=traj_version)



    def retireImportedTrajectory(self, traj_id, obs_ids=None, traj_version=None):
        """ Mark a pending remotely imported trajectory row (status=2, claim_owner='importing') removed when
            its uploaded files are discarded.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            obs_ids: [list] Used and ignored observation IDs of the discarded upload. If given, the row is
                retired only if it has the same observations, so a newer solution of the same meteor waiting
                to be imported is kept. None by default.
            traj_version: [int] Only the solution with this version, or any one if None. None by default.

        Return:
            [bool] True if a pending row was retired, False otherwise.
        """

        if not traj_id:
            return False

        condition, values = versionCondition(traj_version)
        for retry in range(10):
            try:

                # Keep a pending row of a different solution than the discarded one
                if obs_ids is not None:
                    row = self.dbhandle.execute("select obs_ids, ign_obs_ids from trajectories where " \
                        "traj_id=? and status=2 and claim_owner='importing'" + condition, \
                        (traj_id,) + values).fetchone()
                    if row is None:
                        return False
                    row_obs = set()
                    for obs_str in row:
                        try:
                            row_obs.update(json.loads(obs_str) if obs_str else [])
                        except ValueError:
                            pass
                    if row_obs != set(obs_ids):
                        return False

                cur = self.dbhandle.execute( \
                    "update trajectories set status=0, claim_owner=NULL, claim_token=NULL where traj_id=? " \
                    "and status=2 and claim_owner='importing'" + condition, (traj_id,) + values)
                self.dbhandle.commit()
                return cur.rowcount > 0
            except sqlite3.OperationalError:
                sleep(1)
            except Exception as e:
                log.warning('failed to retire imported trajectory {}: {}'.format(traj_id, e))
                return False

        return False



    def getImportingTrajectories(self, folder_name=None):
        """ Get the pending remotely imported trajectory rows (status=2, claim_owner='importing') whose
            files go into the given trajectory folder.

        Keyword arguments:
            folder_name: [str] Name of the trajectory folder. All pending imported rows are returned if None.
                None by default.

        Return:
            [list] A list of (traj_id, traj_file_path, obs_ids, traj_version) tuples, where obs_ids holds both
                the used and the ignored observation IDs.
        """

        try:
            rws = self.dbhandle.execute("select traj_id, traj_file_path, obs_ids, ign_obs_ids, " \
                "ifnull(traj_version, 1) from trajectories where status=2 and " \
                "claim_owner='importing'").fetchall()
        except Exception as e:
            log.warning('failed to read the imported trajectories: {}'.format(e))
            return []

        imp_list = []
        for traj_id, traj_file_path, obs_json, ign_json, traj_version in rws:
            if (not traj_file_path) or ((folder_name is not None) \
                and (pathlib.PurePosixPath(storedPath(traj_file_path)).parent.name != folder_name)):
                continue

            obs_ids = []
            for obs_str in [obs_json, ign_json]:
                try:
                    obs_ids += json.loads(obs_str) if obs_str else []
                except ValueError:
                    pass

            imp_list.append((traj_id, traj_file_path, obs_ids, traj_version))

        return imp_list



    def activateImportedTrajectory(self, traj_id, traj_version=None):
        """ Activate a pending remotely imported trajectory row (status=2, claim_owner='importing') once its
            uploaded files have been installed on disk.

        Arguments:
            traj_id: [str] Trajectory ID.

        Keyword arguments:
            traj_version: [int] Only the solution with this version, or any one if None. None by default.

        Return:
            [bool] True if a pending row was activated, False otherwise.
        """

        if not traj_id:
            return False

        condition, values = versionCondition(traj_version)
        for retry in range(10):
            try:
                cur = self.dbhandle.execute( \
                    "update trajectories set status=1, claim_owner=NULL, claim_token=NULL where traj_id=? " \
                    "and status=2 and claim_owner='importing'" + condition, (traj_id,) + values)
                self.dbhandle.commit()
                return cur.rowcount > 0
            except sqlite3.OperationalError:
                sleep(1)
            except Exception as e:
                log.warning('failed to activate imported trajectory {}: {}'.format(traj_id, e))
                return False

        return False



    def clearProcessingFlag(self, owner='local'):
        """ Clear the processing flag from claimed trajectories by setting status=1. By default only claims
            owned by the local process (or legacy claims with NULL owner) are cleared, leaving remote child
            claims intact.

        Keyword arguments:
            owner: [str] Claim owner to clear, or None to clear all claims. 'local' by default.

        Return:
            [bool] True if the flag was cleared, False otherwise.
        """

        for retry in range(10):
            try:
                if owner is None:
                    self.dbhandle.execute('update trajectories set status=1, claim_owner=NULL, ' \
                        'claim_token=NULL WHERE status=2')
                else:
                    self.dbhandle.execute( \
                        'update trajectories set status=1, claim_owner=NULL, claim_token=NULL ' \
                        'WHERE status=2 and (claim_owner is NULL or claim_owner=?)', (owner,))
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to reset processing flag on trajectory database, retry {}/10'.format( \
                    retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('failed to reset processing flag on trajectory database')
                log.warning('reason: {}'.format(e))
                return False

        # If we get to here, the retries failed
        return False



    def safeDetachDatabase(self, dbname):
        """ Detach an attached database, ignoring any errors.

        Arguments:
            dbname: [str] Name under which the database is attached.
        """

        try:
            self.dbhandle.execute("detach database '{}'".format(dbname))
        except Exception:
            pass
        return



    def archiveTrajDatabase(self, db_path, arch_prefix, archdate_jd):
        """ Archive the records older than archdate_jd to a database {arch_prefix}_trajectories.db.

        Arguments:
            db_path: [str] Path to the location of the archive database.
            arch_prefix: [str] Prefix to apply, typically of the form yyyymm. Set to None to purge the
                data without archiving.
            archdate_jd: [float] Julian date before which to archive the data. Today minus 21 days if
                None.

        Return:
            [bool] True if the records were archived and purged, False otherwise.
        """

        # If no archdate is set, then set it to 21 days ago
        if archdate_jd is None:
            archdate = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=21)
            archdate_jd = datetime2JD(archdate)

        log.info('{} trajectories database'.format("Archiving" if arch_prefix else "Purging"))

        for retry in range(10):
            try:
                archdb_name = '{}_trajectories.db'.format(arch_prefix)
                if arch_prefix:
                    # Attach the arch db, copy the records, then delete them
                    archdb = TrajectoryDatabase(db_path, archdb_name)
                    archdb.closeTrajDatabase()
                    archdb_fullname = os.path.join(db_path, '{}'.format(archdb_name))
                    cur = self.dbhandle.execute("attach database ? as archdb", (archdb_fullname,))

                    # Hold the write lock from the copy to the deletion, so no record is added in between
                    self.dbhandle.commit()
                    cur.execute('begin immediate')
                    traj_where = 'jdt_ref<? and status<>2 and not (status=1 and phase_1_only=1)'
                    for table_name, where_clause in [ \
                            ('trajectories', traj_where), \
                            ('failed_trajectories', 'jdt_ref<?')]:
                        main_cols = [rw[1] for rw in self.dbhandle.execute( \
                            'pragma table_info({})'.format(table_name)).fetchall()]
                        arch_cols = set(rw[1] for rw in self.dbhandle.execute( \
                            'pragma archdb.table_info({})'.format(table_name)).fetchall())
                        common_cols = ','.join([c for c in main_cols if c in arch_cols])
                        cur.execute( \
                            'insert or replace into archdb.{} ({}) select {} from {} where {} ' \
                            'order by rowid'.format( \
                            table_name, common_cols, common_cols, table_name, where_clause), (archdate_jd,))

                    # Delete the copied records in the same transaction
                    self.deleteOldTrajectories(archdate_jd)
                    self.dbhandle.commit()
                    self.dbhandle.execute("detach database 'archdb'")
                    return True

                return self.purgeTrajDatabase(archdate_jd=archdate_jd)
            except sqlite3.OperationalError as e:
                log.warning('failed to {} trajectories, try {}/10'.format( \
                    "archive" if arch_prefix else "purge", retry + 1))
                log.warning('reason: {}'.format(e))
                self.dbhandle.rollback()
                self.safeDetachDatabase('archdb')
                sleep(1)
            except Exception as e:
                log.warning('failed to {} trajectories'.format("archive" if arch_prefix else "purge"))
                log.warning('reason: {}'.format(e))
                self.dbhandle.rollback()
                self.safeDetachDatabase('archdb')
                return False

        # If we got this far, the retries failed
        self.dbhandle.commit()
        self.safeDetachDatabase('archdb')
        return  False



    def deleteOldTrajectories(self, archdate_jd):
        """ Delete the trajectories and failed trajectories from before a Julian date, without committing, so
            the caller can do it in one transaction with copying them to the archive. Claimed trajectories
            (status=2) and active phase-1-only rows awaiting Monte Carlo are kept.

        Arguments:
            archdate_jd: [float] Julian date before which to delete.
        """

        # Both tables must be purged, otherwise archiving copies the failed trajectories and then never
        #   deletes them, so they accumulate and are duplicated into the archive on every run
        for table_name, where_clause in [ \
                ('trajectories', 'jdt_ref<? and status<>2 and not (status=1 and phase_1_only=1)'), \
                ('failed_trajectories', 'jdt_ref<?')]:
            res = self.dbhandle.execute('select count(*) from {} where {}'.format( \
                table_name, where_clause), (archdate_jd,)).fetchall()
            log.info('  purging {} records from {}'.format(res[0][0], table_name))
            self.dbhandle.execute('delete from {} where {}'.format( \
                table_name, where_clause), (archdate_jd,))
        self.deleteUnusedRejectedObs()

        # Match the purged days to the disk again if they are processed later
        self.dbhandle.execute('delete from disk_sync where day<?', \
            (jd2Date(archdate_jd, dt_obj=True).strftime('%Y%m%d'),))



    def purgeTrajDatabase(self, archdate_jd=None):
        """ Purge the records from before a specified julian date. Claimed trajectories (status=2) and
            active phase-1-only rows awaiting Monte Carlo (status=1 and phase_1_only=1) are never purged.

        Keyword arguments:
            archdate_jd: [float] Julian date before which to purge. Records more than 21 days old are
                purged if None. None by default.

        Return:
            [bool] True if the records were purged, False otherwise.
        """

        if archdate_jd is None:
            archdate = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=21)
            archdate_jd = datetime2JD(archdate)

        for retry in range(10):
            try:
                self.deleteOldTrajectories(archdate_jd)
                self.dbhandle.commit()

                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to purge trajectory database, try {}/10'.format(retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('unable to purge trajectory database')
                log.warning('reason: {}'.format(e))
                return False

        # If we got this far, the retries failed
        return  False





    def getDiskSyncTimes(self, days):
        """ Get the times when the given day folders of trajectories were last matched to the database.

        Arguments:
            days: [list] Days as YYYYMMDD.

        Return:
            sync_times: [dict] (listed_at, exact_at) Unix times of each day which was matched before.
        """

        sync_times = {}
        for day in days:
            row = self.dbhandle.execute('select listed_at, exact_at from disk_sync where day=?', \
                (day,)).fetchone()
            if row is not None:
                sync_times[day] = (row[0], row[1])

        return sync_times



    def setDiskSyncTime(self, day, exact=False):
        """ Record that a day folder of trajectories was matched to the database now.

        Arguments:
            day: [str] Day as YYYYMMDD.

        Keyword arguments:
            exact: [bool] Every trajectory file of the day was checked, not only the folder listing. False by
                default.
        """

        now = time.time()
        self.dbhandle.execute('insert or ignore into disk_sync (day, listed_at, exact_at) values (?,?,?)', \
            (day, now, 0.0))
        self.dbhandle.execute('update disk_sync set listed_at=? where day=?', (now, day))
        if exact:
            self.dbhandle.execute('update disk_sync set exact_at=? where day=?', (now, day))
        self.dbhandle.commit()

    def copyTrajJsonRecords(self, trajectories, dt_range=None, failed=True, max_days=14, force_add=False):
        """ Copy the trajectories from the old JSON database. Generally only recent records are copied,
            since a run for a historic date will likely reanalyse all available data. When dt_range is None,
            all records are copied.

        Arguments:
            trajectories: [dict] JSON dictionary of the trajectories extracted from the old JSON database,
                keyed by jdt_ref.

        Keyword arguments:
            dt_range: [list] Date range to use, as (beg, end) datetime objects, or None to copy all records.
                None by default.
            failed: [bool] Move the failed trajectories if True. True by default.
            max_days: [float] Copy at most this many days before the end of the range, or the whole range
                if None. 14 by default.
            force_add: [bool] Overwrite existing database rows if True. False by default.
        """

        if (dt_range is None) or ((dt_range[0] is None) and (dt_range[1] is None)):
            jd_beg = None
            jd_end = None
            range_desc = 'all records'
        else:
            jd_end = datetime2JD(dt_range[1]) if dt_range[1] is not None else None
            jd_beg = datetime2JD(dt_range[0]) if dt_range[0] is not None else None
            if (max_days is not None) and (jd_end is not None):
                jd_beg = max(jd_beg, jd_end - max_days) if jd_beg is not None else (jd_end - max_days)
            beg_str = jd2Date(jd_beg, dt_obj=True).isoformat() if jd_beg is not None else 'start'
            end_str = dt_range[1].isoformat() if dt_range[1] is not None else 'end'
            range_desc = '{} to {}'.format(beg_str, end_str)

        log.info('moving recent {} trajectories to sqlite - this may take some time....'.format( \
            "" if failed is False else "failed"))
        log.info('trajectory date range {}'.format(range_desc))

        keylist = [k for k in trajectories.keys() \
            if ((jd_beg is None) or (float(k) >= jd_beg)) and ((jd_end is None) or (float(k) <= jd_end))]

        # Init the counter in case there are no trajectories to move
        i = 0
        for i, jdt_ref in enumerate(keylist):
            self.addTrajectory(trajectories[jdt_ref], failed=failed, force_add=force_add)
            i += 1
            if not i%10000:
                self._commitTrajDatabase()
                log.info('moved {} {} trajectories'.format(i, "" if failed is False else "failed"))
        self._commitTrajDatabase()
        log.info('done - moved {} {} trajectories'.format(i, "" if failed is False else "failed"))

        return



    def isTrajectoryRejected(self, traj):
        """ Check whether an uploaded trajectory would be rejected by mergeTrajDatabase() due to a removed
            tombstone, a claimed parent row at the same reference time, or an active superset solution.

        Arguments:
            traj: [Trajectory object] Uploaded trajectory to check.

        Return:
            [bool] True if the trajectory must be rejected and discarded, False otherwise.
        """

        traj_id = getattr(traj, 'traj_id', None)
        jdt_ref = getattr(traj, 'jdt_ref', None)
        phase_1_only = bool(getattr(traj, 'phase_1_only', False))
        child_obs = set((getattr(traj, 'obs_ids', None) or []) \
            + (getattr(traj, 'ign_obs_ids', None) or []))

        # Check matching traj_id in the parent database
        if traj_id is not None:
            traj_version = getTrajVersion(traj)
            rws = self.dbhandle.execute( \
                'select status, phase_1_only, obs_ids, ign_obs_ids, ifnull(traj_version, 1) from ' \
                'trajectories where traj_id=?', (traj_id,)).fetchall()
            for row_status, row_ph1, row_obs_json, row_ign_json, row_version in rws:

                # A newer solution replaces the older ones, also a removed one
                if row_version != traj_version:
                    if row_version > traj_version:
                        return True
                    continue

                if row_status == 0:
                    return True
                if row_status >= 1:
                    parent_obs = set(json.loads(row_obs_json or '[]') + json.loads(row_ign_json or '[]'))
                    if child_obs < parent_obs:
                        return True
                    if (row_ph1 == 0) and phase_1_only and (not (child_obs > parent_obs)):
                        return True

        # Check other rows at the same or nearby reference time using the same superset and tombstone rules
        #   as merge
        if jdt_ref is not None:
            jdt_tol = 10.0/86400.0
            if traj_id is not None:
                rws = self.dbhandle.execute( \
                    'select jdt_ref, traj_id, status, claim_owner, obs_ids, ign_obs_ids from trajectories ' \
                    'where jdt_ref between ? and ? and traj_id<>?', \
                    (jdt_ref - jdt_tol, jdt_ref + jdt_tol, traj_id)).fetchall()
            else:
                rws = self.dbhandle.execute( \
                    'select jdt_ref, traj_id, status, claim_owner, obs_ids, ign_obs_ids from trajectories ' \
                    'where jdt_ref between ? and ?', \
                    (jdt_ref - jdt_tol, jdt_ref + jdt_tol)).fetchall()
            for other_jdt, _, other_status, other_owner, other_obs_json, other_ign_json in rws:
                parent_obs = set(json.loads(other_obs_json or '[]') + json.loads(other_ign_json or '[]'))
                is_pending_import = (other_status == 2) and (other_owner == 'importing')
                if other_jdt == jdt_ref:
                    if (other_status == 2) and (not is_pending_import):
                        return True
                    if ((other_status == 1) or is_pending_import) and (child_obs <= parent_obs):
                        return True
                    if (other_status == 0) and (not (child_obs > parent_obs)):
                        return True
                elif child_obs and (other_status >= 1) and (child_obs <= parent_obs):
                    return True

        return False



    def isBlockedByLiveClaim(self, traj, orig_traj_id=None):
        """ Check whether saving a trajectory is temporarily blocked by a live processing claim on an older
            solution (e.g. Monte Carlo running on A/B while A/B/C is ready), rather than permanently
            superseded.

        Arguments:
            traj: [Trajectory object] Candidate replacement trajectory to check.

        Keyword arguments:
            orig_traj_id: [str] Trajectory ID of the trajectory being rebuilt, if known. None by default.

        Return:
            [bool] True if a live non-importing status=2 claim with strictly fewer/different observations
                blocks saving right now and the rebuild should be deferred.
        """

        traj_id = getattr(traj, 'traj_id', None)
        traj_version = getTrajVersion(traj)
        jdt_ref = getattr(traj, 'jdt_ref', None)
        child_obs = set((getattr(traj, 'obs_ids', None) or []) \
            + (getattr(traj, 'ign_obs_ids', None) or []))

        if orig_traj_id is not None:
            rws = self.dbhandle.execute( \
                'select status, claim_owner, obs_ids, ign_obs_ids, ifnull(traj_version, 1) from ' \
                'trajectories where traj_id=?', (orig_traj_id,)).fetchall()
            for row_status, row_owner, row_obs_json, row_ign_json, row_version in rws:
                if (row_status == 2) and (row_owner != 'importing'):

                    # The run of the claim belongs to the older solution, also with the same observations
                    if (traj_id == orig_traj_id) and (row_version < traj_version):
                        return True

                    parent_obs = set(json.loads(row_obs_json or '[]') + json.loads(row_ign_json or '[]'))
                    if not (child_obs and (child_obs <= parent_obs)):
                        return True

        if (traj_id is not None) and (traj_id != orig_traj_id):
            rws = self.dbhandle.execute( \
                "select obs_ids, ign_obs_ids, ifnull(traj_version, 1) from trajectories " \
                "where traj_id=? and status=2 and (claim_owner is NULL or claim_owner<>'importing')", \
                (traj_id,)).fetchall()
            for row_obs_json, row_ign_json, row_version in rws:

                # An older solution does not wait for the run of a newer one, while a newer one always waits
                if row_version > traj_version:
                    continue
                if row_version < traj_version:
                    return True

                parent_obs = set(json.loads(row_obs_json or '[]') + json.loads(row_ign_json or '[]'))
                if child_obs and (not (child_obs <= parent_obs)):
                    return True

        if jdt_ref is not None:
            if traj_id is not None:
                rws = self.dbhandle.execute( \
                    "select status, claim_owner, obs_ids, ign_obs_ids from trajectories " \
                    "where jdt_ref=? and traj_id<>? and status=2 and " \
                    "(claim_owner is NULL or claim_owner<>'importing')", \
                    (jdt_ref, traj_id)).fetchall()
            else:
                rws = self.dbhandle.execute( \
                    "select status, claim_owner, obs_ids, ign_obs_ids from trajectories " \
                    "where jdt_ref=? and status=2 and " \
                    "(claim_owner is NULL or claim_owner<>'importing')", \
                    (jdt_ref,)).fetchall()
            for _, _, other_obs_json, other_ign_json in rws:
                parent_obs = set(json.loads(other_obs_json or '[]') + json.loads(other_ign_json or '[]'))
                if not (child_obs and (child_obs <= parent_obs)):
                    return True

        return False



    def mergeTrajDatabase(self, source_db_path, pending_import=False):
        """ Merge in the records from another database, for example from a remote node. The observations
            of the accepted child trajectories are kept in self.merged_obs.

        Arguments:
            source_db_path: [str] Full name of the source database from which to merge in the records.

        Keyword arguments:
            pending_import: [bool] If True, insert accepted active child rows as status=2 with
                claim_owner='importing' so concurrent missing-file cleanup cannot tombstone them before their
                uploaded files are installed. False by default.

        Return:
            [bool] True if the records were merged, False otherwise.
        """

        self.merged_obs = []
        self.merged_traj_paths = []
        self.rejected_traj_ids = set()
        self.rejected_versions = {}
        self.deferred_traj_ids = set()

        if not os.path.isfile(source_db_path):
            log.warning('source database missing: {}'.format(source_db_path))
            return False

        for retry in range(10):
            try:
                self.dbhandle.execute("attach database ? as sourcedb", (source_db_path,))

                # The records of a newer child are kept in its file until this computer is updated, too
                checkTrajDBVersion(self.dbhandle, source_db_path, schema='sourcedb')

                # Check and insert in one write transaction, so a concurrent merge cannot commit a newer
                #   solution between the checks and the insertion
                self.dbhandle.execute('begin immediate')

                # A child trajectory which would replace an active parent trajectory of the same meteor (same
                #   reference time, another ID) whose observations include all of its own is a late result of
                #   an older candidate, and is skipped
                superseded_ids = []

                # The first versions of older children are saved without a version
                src_version = '1'
                if 'traj_version' in [rw[1] for rw in self.dbhandle.execute( \
                    'pragma sourcedb.table_info(trajectories)').fetchall()]:
                    src_version = 'ifnull(s.traj_version, 1)'

                # The observations considered by each solution include the ones it rejected
                rws = self.dbhandle.execute( \
                    "select s.traj_id, s.obs_ids, s.ign_obs_ids, t.obs_ids, t.ign_obs_ids " \
                    "from sourcedb.trajectories s join trajectories t on s.jdt_ref = t.jdt_ref " \
                    "where s.traj_id <> t.traj_id and " \
                    "(t.status = 1 or (t.status = 2 and t.claim_owner = 'importing'))").fetchall()
                for traj_id, child_obs_ids, child_ign_ids, parent_obs_ids, parent_ign_ids in rws:
                    child_obs = set(json.loads(child_obs_ids or '[]') + json.loads(child_ign_ids or '[]'))
                    parent_obs = set(json.loads(parent_obs_ids or '[]') + json.loads(parent_ign_ids or '[]'))
                    if child_obs <= parent_obs:
                        superseded_ids.append(traj_id)

                # Skip an older version of a trajectory, also if the newer one was removed
                rws = self.dbhandle.execute('select s.traj_id from sourcedb.trajectories s join ' \
                    'trajectories t on s.traj_id = t.traj_id where {} < ' \
                    'ifnull(t.traj_version, 1)'.format(src_version)).fetchall()
                superseded_ids += [rw[0] for rw in rws if rw[0] not in superseded_ids]

                # Also skip a child row of the same version with strictly fewer observations than the parent
                #   (e.g. a delayed result after legacy augmentation), or a phase1 replay of an MC solution
                rws = self.dbhandle.execute( \
                    'select s.traj_id, s.phase_1_only, t.phase_1_only, s.obs_ids, s.ign_obs_ids, ' \
                    't.obs_ids, t.ign_obs_ids ' \
                    'from sourcedb.trajectories s join trajectories t on s.traj_id = t.traj_id ' \
                    'where t.status >= 1 and {} = ifnull(t.traj_version, 1)'.format(src_version)).fetchall()
                for traj_id, s_ph1, t_ph1, child_obs_ids, child_ign_ids, parent_obs_ids, \
                    parent_ign_ids in rws:
                    child_obs = set(json.loads(child_obs_ids or '[]') + json.loads(child_ign_ids or '[]'))
                    parent_obs = set(json.loads(parent_obs_ids or '[]') + json.loads(parent_ign_ids or '[]'))
                    if ((child_obs < parent_obs) \
                        or ((t_ph1 == 0) and (s_ph1 == 1) and (not (child_obs > parent_obs)))) \
                        and (traj_id not in superseded_ids):
                        superseded_ids.append(traj_id)

                # A child trajectory with the reference time of a trajectory the parent removed replaces it
                #   only if it is a newer solution with more observations (e.g. rebuilt with a new station),
                #   not a replay
                rws = self.dbhandle.execute( \
                    'select s.traj_id, s.obs_ids, s.ign_obs_ids, t.obs_ids, t.ign_obs_ids ' \
                    'from sourcedb.trajectories s join trajectories t on s.jdt_ref = t.jdt_ref ' \
                    'where s.traj_id <> t.traj_id and t.status = 0').fetchall()
                for traj_id, child_obs_ids, child_ign_ids, parent_obs_ids, parent_ign_ids in rws:
                    child_obs = set(json.loads(child_obs_ids or '[]') + json.loads(child_ign_ids or '[]'))
                    parent_obs = set(json.loads(parent_obs_ids or '[]') + json.loads(parent_ign_ids or '[]'))
                    if (not child_obs > parent_obs) and (traj_id not in superseded_ids):
                        superseded_ids.append(traj_id)

                superseded_test = ""
                if superseded_ids:
                    superseded_test = ' and traj_id not in ({})'.format(','.join(['?']*len(superseded_ids)))

                # A newer version replaces the row of a removed older one
                rws = self.dbhandle.execute('select t.traj_id from trajectories t join ' \
                    'sourcedb.trajectories s on s.traj_id = t.traj_id where t.status = 0 and ' \
                    'ifnull(s.status, 1) <> 0 and {} > ifnull(t.traj_version, 1)'.format( \
                    src_version)).fetchall()
                self.dbhandle.executemany('delete from trajectories where traj_id=? and status=0', \
                    [rw for rw in rws if rw[0] not in superseded_ids])

                # Use the columns common to both databases so schema additions remain backwards compatible
                traj_main_cols = [rw[1] for rw in self.dbhandle.execute( \
                    'pragma table_info(trajectories)').fetchall()]
                traj_src_cols = set(rw[1] for rw in self.dbhandle.execute( \
                    'pragma sourcedb.table_info(trajectories)').fetchall())
                traj_common = ','.join([c for c in traj_main_cols if c in traj_src_cols])

                fail_main_cols = [rw[1] for rw in self.dbhandle.execute( \
                    'pragma table_info(failed_trajectories)').fetchall()]
                fail_src_cols = set(rw[1] for rw in self.dbhandle.execute( \
                    'pragma sourcedb.table_info(failed_trajectories)').fetchall())
                fail_common = ','.join([c for c in fail_main_cols if c in fail_src_cols])

                # Skip the rows a child marked removed, which describe its local files and not the parent's
                source_where = "ifnull(status, 1)<>0 and "

                # The rows of the parent which are being processed by a live worker or were removed are kept,
                #   while pending remote imports (claim_owner='importing') can still be superseded by newer
                #   snapshots
                live_claim_where = source_where + ( \
                    "traj_id not in (select traj_id from trajectories where status<>1 and not " \
                    "(status=2 and claim_owner='importing')) and jdt_ref not in (select jdt_ref from " \
                    "trajectories where status=2 and (claim_owner is NULL or claim_owner<>'importing'))")
                # Record observations of parent rows that this replace will overwrite so dropped IDs can be
                #   unpaired by the caller once the merge finishes
                self.replaced_obs_ids = set()
                overwritten_rws = self.dbhandle.execute( \
                    'select t.obs_ids, t.ign_obs_ids from trajectories t where t.status in (1, 2) and (' \
                    't.traj_id in (select traj_id from sourcedb.trajectories where {0}{1}) or ' \
                    't.jdt_ref in (select jdt_ref from sourcedb.trajectories where {0}{1}))'.format( \
                    live_claim_where, superseded_test), superseded_ids + superseded_ids).fetchall()
                for old_obs_json, old_ign_json in overwritten_rws:
                    self.replaced_obs_ids.update(json.loads(old_obs_json or '[]'))
                    self.replaced_obs_ids.update(json.loads(old_ign_json or '[]'))

                if pending_import and ('claim_owner' in traj_main_cols):
                    common_list = [c for c in traj_main_cols if c in traj_src_cols]
                    insert_cols = list(common_list)
                    if 'claim_owner' not in insert_cols:
                        insert_cols.append('claim_owner')
                    select_exprs = []
                    for col in insert_cols:
                        if col == 'status':
                            select_exprs.append('case when status=1 then 2 else status end')
                        elif col == 'claim_owner':
                            if 'claim_owner' in traj_src_cols:
                                select_exprs.append( \
                                    "case when status=1 then 'importing' else claim_owner end")
                            else:
                                select_exprs.append("case when status=1 then 'importing' else NULL end")
                        else:
                            select_exprs.append(col)
                    self.dbhandle.execute( \
                        'insert or replace into trajectories ({}) select {} from sourcedb.trajectories ' \
                        'where {}{}'.format( \
                        ','.join(insert_cols), ','.join(select_exprs), live_claim_where, superseded_test), \
                        superseded_ids)
                else:
                    self.dbhandle.execute( \
                        'insert or replace into trajectories ({}) select {} from sourcedb.trajectories ' \
                        'where {}{}'.format( \
                        traj_common, traj_common, live_claim_where, superseded_test), superseded_ids)
                self.dbhandle.execute('insert or replace into failed_trajectories ({}) select {} from ' \
                    'sourcedb.failed_trajectories where traj_id not in (select traj_id from ' \
                    'failed_trajectories where status<>1) and jdt_ref not in ' \
                    '(select jdt_ref from failed_trajectories where status<>1)'.format( \
                    fail_common, fail_common))

                # Keep the observations of the child trajectories which were accepted, so the caller can
                #   mark them paired, and record child trajectory IDs rejected from this snapshot
                self.merged_obs = []
                self.merged_traj_paths = []
                accept_cond = "(t.status = 1 or (t.status = 2 and t.claim_owner = 'importing'))" \
                    if pending_import else 't.status = 1'
                rws = self.dbhandle.execute( \
                    'select t.traj_id, t.traj_file_path, t.obs_ids, t.ign_obs_ids, t.jdt_ref, ' \
                    'ifnull(t.traj_version, 1) from ' \
                    'trajectories t join sourcedb.trajectories s on t.traj_id = s.traj_id ' \
                    'and ifnull(t.traj_version, 1) = {} where {}'.format(src_version, \
                    accept_cond)).fetchall()
                accepted_ids = set()
                for acc_traj_id, acc_rel_path, obs_ids, ign_obs_ids, jdt_ref, acc_version in rws:
                    acc_obs = json.loads(obs_ids or '[]') + json.loads(ign_obs_ids or '[]')
                    if acc_traj_id is not None:
                        accepted_ids.add(acc_traj_id)
                        self.merged_traj_paths.append((acc_traj_id, acc_rel_path, acc_obs, acc_version))
                    for obs_id in acc_obs:
                        self.merged_obs.append((obs_id, jdt_ref))
                src_versions = dict(rw for rw in self.dbhandle.execute( \
                    'select s.traj_id, {} from sourcedb.trajectories s'.format(src_version)).fetchall() \
                    if rw[0] is not None)

                # A child trajectory held back only by a live processing claim on an older solution (same ID
                #   or same reference time) which has an older version or lacks some of its observations (e.g.
                #   Monte Carlo running on A/B when A/B/C arrives) is deferred, not rejected, so it merges
                #   once the claim ends
                self.deferred_traj_ids = set()
                rws = self.dbhandle.execute( \
                    "select s.traj_id, s.obs_ids, s.ign_obs_ids, t.obs_ids, t.ign_obs_ids, " \
                    "s.traj_id = t.traj_id and {} > ifnull(t.traj_version, 1) " \
                    "from sourcedb.trajectories s join trajectories t " \
                    "on (s.traj_id = t.traj_id or s.jdt_ref = t.jdt_ref) " \
                    "where ifnull(s.status, 1) <> 0 and t.status = 2 and " \
                    "(t.claim_owner is NULL or t.claim_owner <> 'importing')".format(src_version)).fetchall()
                for traj_id, child_obs_ids, child_ign_ids, parent_obs_ids, parent_ign_ids, is_newer in rws:
                    if (traj_id in accepted_ids) or (traj_id in superseded_ids):
                        continue
                    if is_newer:
                        self.deferred_traj_ids.add(traj_id)
                        continue
                    child_obs = set(json.loads(child_obs_ids or '[]') + json.loads(child_ign_ids or '[]'))
                    parent_obs = set(json.loads(parent_obs_ids or '[]') + json.loads(parent_ign_ids or '[]'))
                    if child_obs and (not (child_obs <= parent_obs)):
                        self.deferred_traj_ids.add(traj_id)

                self.rejected_traj_ids = set(src_versions) - accepted_ids - self.deferred_traj_ids
                self.rejected_versions = dict((traj_id, src_versions[traj_id]) for traj_id in \
                    self.rejected_traj_ids)
                self.dbhandle.commit()
                self.dbhandle.execute("detach database 'sourcedb'")
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to merge {}, try {}/10'.format(source_db_path, retry + 1))
                log.warning('reason: {}'.format(e))
                self.dbhandle.rollback()
                self.safeDetachDatabase('sourcedb')
                sleep(1)
            except Exception as e:
                log.warning('failed to merge {}'.format(source_db_path))
                log.warning(e)
                self.dbhandle.rollback()
                self.safeDetachDatabase('sourcedb')
                return False

        # If we got this far, the retries failed
        self.dbhandle.commit()
        self.safeDetachDatabase('sourcedb')
        return  False


############################################################



class CandidateDatabase(object):
    """ A class to handle the sqlite candidates database transparently. """

    def __init__(self, db_path, db_name='candidates.db', keep=21, verbose=False, keep_ids=None):
        """ Create a candidates database instance.

        Arguments:
            db_path: [str] Path to the location of the database.

        Keyword arguments:
            db_name: [str] Name of the database file. candidates.db by default.
            keep: [int] Number of days of data to keep, older candidates are purged when the database is
                opened and 0 disables the purge. 21 by default.
            verbose: [bool] Log the database operations. False by default.
            keep_ids: [iterable] Candidate IDs whose queued inputs are still pending and must be kept during
                automatic retention purging. None by default.
        """

        self.db_path = db_path
        self.db_name = db_name
        db_full_name = os.path.join(db_path, '{}'.format(db_name))
        if verbose:
            log.info('opening database {}'.format(db_full_name))
        con = sqlite3.connect(db_full_name, timeout=30.0)
        self.dbhandle = con
        for retry in range(10):
            try:
                con.execute('pragma journal_mode=wal')
                con.execute('CREATE TABLE IF NOT EXISTS candidates(' \
                    'cand_id VARCHAR UNIQUE, ref_dt REAL, obs_ids VARCHAR, ' \
                    'status INTEGER, claim_owner VARCHAR)')
                con.commit()
                break
            except sqlite3.OperationalError as e:
                if (('locked' in str(e).lower()) or ('busy' in str(e).lower())) and (retry < 9):
                    sleep(0.2*(retry + 1))
                else:
                    raise
        self.checkAndAddNewCols()
        if keep > 0:
            keep_dt = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=keep)
            keep_jd = datetime2JD(keep_dt)
            self.purgeCandDatabase(archdate_jd=keep_jd, keep_ids=keep_ids)



    def checkAndAddNewCols(self):
        """ Add any new columns missing from the candidates table. """

        for retry in range(10):
            try:
                existing_cols = set(rw[1] for rw in self.dbhandle.execute( \
                    'pragma table_info(candidates)').fetchall())
                if 'claim_owner' not in existing_cols:
                    try:
                        self.dbhandle.execute('alter table candidates add claim_owner VARCHAR')
                    except sqlite3.OperationalError as e:
                        if 'duplicate column name' not in str(e).lower():
                            raise
                    self.dbhandle.commit()
                return
            except sqlite3.OperationalError as e:
                if (('locked' in str(e).lower()) or ('busy' in str(e).lower())) and (retry < 9):
                    sleep(0.2*(retry + 1))
                else:
                    raise



    def _commitCandDatabase(self):
        """ Commit the database. This function exists so we can do lazy writes. """

        self.dbhandle.commit()
        try:
            self.dbhandle.execute('pragma wal_checkpoint(TRUNCATE)')
        except Exception:
            self.dbhandle.execute('pragma wal_checkpoint(PASSIVE)')
        return



    def closeCandDatabase(self):
        """ Close the database, making sure we commit any pending updates. """

        if self.dbhandle:
            self._commitCandDatabase()
            self.dbhandle.close()
            self.dbhandle = None
        return



    def candidateNeedsSaving(self, cand_id, obs_ids):
        """ Check, without changing the database, whether a candidate is new, was removed, or has a
            changed group of observations, so its pickle must be written before checkAndAddCand records it.

        Arguments:
            cand_id: [str] Candidate ID.
            obs_ids: [list] Observation IDs.

        Return:
            [bool] True if the candidate must be saved, False otherwise.
        """

        rws = self.dbhandle.execute('SELECT status FROM candidates WHERE cand_id=?', (cand_id,)).fetchall()
        if len(rws) == 0:
            return True
        if rws[0][0] == 0:
            return True
        if (rws[0][0] == 1) and (set(self.getCandidateObs(cand_id)) != set(obs_ids)):
            return True
        return False



    def checkAndAddCand(self, cand_id, ref_dt, obs_ids, verbose=False):
        """ Check and add a candidate if it is not already there.

        Arguments:
            cand_id: [str] Candidate ID.
            ref_dt: [float] Reference date as a timestamp.
            obs_ids: [list] Observation IDs.

        Keyword arguments:
            verbose: [bool] Log the result. False by default.

        Return:
            [bool] True if added, False if it is already present or the insert failed.
        """

        obs_ids_str = json.dumps(list(set(obs_ids)))
        for retry in range(10):
            try:
                rws = self.dbhandle.execute('SELECT status FROM candidates WHERE cand_id=?', (cand_id, \
                    )).fetchall()
                if len(rws) == 0:
                    self.dbhandle.execute( \
                        'insert into candidates (cand_id, ref_dt, obs_ids, status, claim_owner) ' \
                        'values (?,?,?,1,NULL)', (cand_id, ref_dt, obs_ids_str,))
                    self.dbhandle.commit()
                    if verbose:
                        log.info('{} was added to the database'.format(cand_id))
                    return True

                # A candidate removed when its trajectory was rebuilt, or a candidate (e.g. a failed one)
                #   whose group of observations has changed since, is replaced by the new one
                elif (rws[0][0] == 0) or ((rws[0][0] == 1) and (set(self.getCandidateObs(cand_id)) \
                    != set(obs_ids))):
                    self.dbhandle.execute( \
                        'update candidates set ref_dt=?, obs_ids=?, status=1, claim_owner=NULL ' \
                        'WHERE cand_id=?', (ref_dt, obs_ids_str, cand_id,))
                    self.dbhandle.commit()
                    if verbose:
                        log.info('{} was requeued in the database'.format(cand_id))
                    return True

                else:
                    if verbose:
                        log.info('{} was already in the database'.format(cand_id))
                    return False
            except sqlite3.OperationalError as e:
                log.warning('failed to insert {} , try {}/10'.format(cand_id, retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('failed to insert {}'.format(cand_id))
                log.warning('reason: {}'.format(e))
                return False

        # If we got this far, the retries failed
        return  False



    def getCandidateObs(self, cand_id, verbose=False):
        """ Retrieve a list of observations linked to a candidate.

        Arguments:
            cand_id: [str] Candidate ID.

        Keyword arguments:
            verbose: [bool] Log the observations. False by default.

        Return:
            obs_ids: [list] Observations linked to the candidate.
        """

        obs_ids = []
        cur = self.dbhandle.execute('SELECT obs_ids FROM candidates WHERE cand_id=? and status=1', (cand_id,))
        rw = cur.fetchone()
        if rw is not None:
            obs_ids = json.loads(rw[0])
        if verbose:
            log.info('{} contains {}'.format(cand_id, obs_ids))
        return obs_ids



    def isBeingProcessed(self, cand_id, clear=False):
        """ Check if a candidate is already being processed.

        Arguments:
            cand_id: [str] Either a pickle name or the candidate ID.

        Keyword arguments:
            clear: [bool] Check instead that the candidate is not being processed if True. False by
                default.

        Return:
            [bool] True if the candidate is found and has a status other than 1 (or 1 if clear is True),
                False otherwise. True is deliberately returned for logically deleted candidates.
        """

        if cand_id.endswith('.pickle'):
            cand_id = os.path.split(cand_id)[1]
            cand_id = os.path.splitext(cand_id)[0]
        try:
            if not clear:
                chk = self.dbhandle.execute('select count(cand_id) from candidates WHERE cand_id=? and ' \
                    'status<>1', (cand_id,)).fetchall()
            else:
                chk = self.dbhandle.execute('select count(cand_id) from candidates WHERE cand_id=? and ' \
                    'status=1', (cand_id,)).fetchall()
            if chk[0][0] == 0:
                return False
            return True
        except Exception as e:
            log.warning('problem checking if {} is already being processed'.format(cand_id))
            return False



    def markBeingProcessed(self, cand_id, clear=False, owner='local'):
        """ Mark or unmark a candidate as being processed.

        Arguments:
            cand_id: [str] Either a pickle name or the candidate ID.

        Keyword arguments:
            clear: [bool] Clear the 'being processed' marker instead of setting it. False by default.
            owner: [str] Claim owner ('local' or remote node name) when setting the claim. 'local' by
                default.

        Return:
            [bool] True if the candidate is found and was then marked being processed, False if there
                was an error.
        """

        if cand_id.endswith('.pickle'):
            cand_id = os.path.split(cand_id)[1]
            cand_id = os.path.splitext(cand_id)[0]
        statuscode = 1 if clear else 2
        prev_status = 2 if clear else 1
        claim_val = None if clear else owner
        for retry in range(10):
            try:
                # Claim only an active row, and release only a claimed one, so two workers cannot both
                #   claim it
                cur = self.dbhandle.execute( \
                    'update candidates set status=?, claim_owner=? WHERE cand_id=? and status=?', \
                    (statuscode, claim_val, cand_id, prev_status,))
                self.dbhandle.commit()
                if clear:
                    return self.isBeingProcessed(cand_id, clear)
                return cur.rowcount > 0
            except sqlite3.OperationalError as e:
                log.warning('failed to set {} status, try {}/10'.format(cand_id, retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('problem marking {} as being processed'.format(cand_id))
                log.warning(e)
                return False

        # If we get to here, the retries failed
        return False



    def getClaimOwner(self, cand_id):
        """ Get the owner of the processing claim on a candidate.

        Arguments:
            cand_id: [str] Either a pickle name or the candidate ID.

        Return:
            [str] Owner of the claim ('local' or the name of a remote node), or None if the candidate is not
                claimed.
        """

        if cand_id.endswith('.pickle'):
            cand_id = os.path.splitext(os.path.split(cand_id)[1])[0]

        try:
            rws = self.dbhandle.execute('select claim_owner from candidates where cand_id=? and status=2', \
                (cand_id,)).fetchall()
        except Exception as e:
            log.warning('problem reading the claim on {}: {}'.format(cand_id, e))
            return None

        if not rws:
            return None

        return rws[0][0] or 'local'



    def unmarkBeingProcessed(self, cand_id):
        """ Clear the 'being processed' marker of a candidate.

        Arguments:
            cand_id: [str] Either a pickle name or the candidate ID.

        Return:
            [bool] True if the candidate is found with the marker cleared, False otherwise.
        """

        return self.markBeingProcessed(cand_id, clear=True)



    def clearProcessingFlag(self, owner='local'):
        """ Clear the processing flag from claimed candidates by setting status=1. By default only claims
            owned by the local process (or legacy claims with NULL owner) are cleared, leaving remote child
            claims intact.

        Keyword arguments:
            owner: [str] Claim owner to clear, or None to clear all claims. 'local' by default.

        Return:
            [bool] True if the flag was cleared, False otherwise.
        """

        for retry in range(10):
            try:
                if owner is None:
                    self.dbhandle.execute('update candidates set status=1, claim_owner=NULL WHERE status=2')
                else:
                    self.dbhandle.execute( \
                        'update candidates set status=1, claim_owner=NULL ' \
                        'WHERE status=2 and (claim_owner is NULL or claim_owner=?)', (owner,))
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to reset processing flag on candidate database, retry {}/10'.format( \
                    retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('failed to reset processing flag on candidate database')
                log.warning('reason: {}'.format(e))
                return False

        # If we get to here, the retries failed
        return False



    def removeCandidate(self, cand_id):
        """ Remove a candidate by marking it logically deleted, which allows it to be reprocessed.

        Arguments:
            cand_id: [str] Candidate ID.

        Return:
            [bool] True if the candidate was marked removed, False otherwise.
        """

        for retry in range(10):
            try:
                self.dbhandle.execute('update candidates set status=? WHERE cand_id=?', (0, cand_id,))
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to set {} status, try {}/10'.format(cand_id, retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('problem marking {} as being processed'.format(cand_id))
                log.warning(e)
                return False

        # If we get to here, the retries failed
        return False



    def safeDetachDatabase(self, dbname):
        """ Detach an attached database, ignoring any errors.

        Arguments:
            dbname: [str] Name under which the database is attached.
        """

        try:
            self.dbhandle.execute("detach database '{}'".format(dbname))
        except Exception:
            pass
        return



    def archiveCandDatabase(self, db_path, arch_prefix, archdate_jd):
        """ Archive the records older than archdate_jd to a database {arch_prefix}_candidates.db.

        Arguments:
            db_path: [str] Path to the location of the archive database.
            arch_prefix: [str] Prefix to apply, typically of the form yyyymm. The data are only purged if
                None.
            archdate_jd: [float] Julian date before which to archive the data. Today minus 21 days if
                None.

        Return:
            [bool] True if the records were archived and purged, False otherwise.
        """

        if archdate_jd is None:
            keep_dt = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=21)
        else:
            keep_dt = jd2Date(archdate_jd, dt_obj=True, tzinfo=datetime.timezone.utc)

        for retry in range(10):
            try:
                if arch_prefix:
                    archdb_name = '{}_candidates.db'.format(arch_prefix)
                    archdb = CandidateDatabase(db_path, archdb_name, keep=0)
                    archdb.closeCandDatabase()
                    archdb_fullname = os.path.join(db_path, '{}'.format(archdb_name))
                    self.dbhandle.execute("attach database ? as archdb", (archdb_fullname,))
                    main_cols = [rw[1] for rw in self.dbhandle.execute( \
                        'pragma table_info(candidates)').fetchall()]
                    arch_cols = set(rw[1] for rw in self.dbhandle.execute( \
                        'pragma archdb.table_info(candidates)').fetchall())
                    common_cols = ','.join([c for c in main_cols if c in arch_cols])
                    self.dbhandle.execute( \
                        'insert or replace into archdb.candidates ({}) select {} from ' \
                        'candidates where ref_dt < ?'.format(common_cols, common_cols), \
                        (keep_dt.timestamp(),))
                    self.dbhandle.commit()
                    self.dbhandle.execute("detach database 'archdb'")
                return self.purgeCandDatabase(archdate_jd=archdate_jd)
            except sqlite3.OperationalError as e:
                log.warning('failed to {}, try {}/10'.format("archive" if arch_prefix else "purge", retry \
                    + 1))
                log.warning('reason: {}'.format(e))
                self.dbhandle.commit()
                self.safeDetachDatabase('archdb')
                sleep(1)
            except Exception as e:
                log.warning('failed to {}'.format("archive" if arch_prefix else "purge"))
                log.warning(e)
                self.dbhandle.commit()
                self.safeDetachDatabase('archdb')
                return False
        self.dbhandle.commit()
        self.safeDetachDatabase('archdb')
        return  False



    def hasCandidate(self, cand_id):
        """ Check whether any row (active, claimed, or removed) exists for cand_id.

        Arguments:
            cand_id: [str] Either a pickle name or the candidate ID.

        Return:
            [bool] True if a row exists for cand_id, False otherwise.
        """

        if cand_id.endswith('.pickle'):
            cand_id = os.path.splitext(os.path.split(cand_id)[1])[0]
        try:
            row = self.dbhandle.execute('select 1 from candidates where cand_id=?', (cand_id,)).fetchone()
            return row is not None
        except Exception:
            return True



    def purgeCandDatabase(self, archdate_jd=None, keep_ids=None):
        """ Purge the old candidates while preserving claimed rows and any pending queued candidate IDs.

        Keyword arguments:
            archdate_jd: [float] Julian date before which to purge. Candidates more than 21 days old are
                purged if None. None by default.
            keep_ids: [iterable] Candidate IDs whose rows must be kept even if older than archdate_jd. None
                by default.

        Return:
            [bool] True if the candidates were purged, False otherwise.
        """

        if archdate_jd is None:
            keep_dt = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=21)
        else:
            keep_dt = jd2Date(archdate_jd, dt_obj=True, tzinfo=datetime.timezone.utc)

        protected = set()
        if keep_ids:
            for cid in keep_ids:
                if cid:
                    base = os.path.split(str(cid))[1]
                    if base.endswith('.pickle'):
                        base = os.path.splitext(base)[0]
                    protected.add(base)

        log.info('purging candidates older than {}'.format(keep_dt.isoformat()))
        for retry in range(10):
            try:
                if protected:
                    old_rows = self.dbhandle.execute( \
                        'select cand_id from candidates where ref_dt < ? and status <> 2', \
                        (keep_dt.timestamp(),)).fetchall()
                    del_ids = [(rw[0],) for rw in old_rows if rw[0] not in protected]
                    if del_ids:
                        self.dbhandle.executemany('delete from candidates where cand_id = ?', del_ids)
                else:
                    self.dbhandle.execute( \
                        'delete from candidates where ref_dt < ? and status <> 2', (keep_dt.timestamp(),))
                self.dbhandle.commit()
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to purge cand db, try {}/10'.format(retry + 1))
                log.warning('reason: {}'.format(e))
                sleep(1)
            except Exception as e:
                log.warning('failed to purge cand db')
                log.warning(e)
                return False
        return  False



    def mergeCandDatabase(self, source_db_path):
        """ Merge in the records from another candidates database, for example from a remote node.

        Arguments:
            source_db_path: [str] Full name of the source database from which to merge in the records.

        Return:
            [bool] True if the records were merged, False otherwise, and None if the source database is
                missing.
        """

        if not os.path.isfile(source_db_path):
            log.warning('source database missing: {}'.format(source_db_path))
            return

        for retry in range(10):
            try:
                self.dbhandle.execute("attach database ? as sourcedb", (source_db_path,))
                try:
                    main_cols = [rw[1] for rw in self.dbhandle.execute( \
                        'pragma table_info(candidates)').fetchall()]
                    src_cols = set(rw[1] for rw in self.dbhandle.execute( \
                        'pragma sourcedb.table_info(candidates)').fetchall())
                    common_cols = ','.join([c for c in main_cols if c in src_cols])
                    self.dbhandle.execute( \
                        'insert or replace into candidates ({}) select {} from ' \
                        'sourcedb.candidates'.format(common_cols, common_cols))
                except Exception as e:
                    log.warning('skipping  {}'.format(source_db_path))
                    log.warning('reason: {}'.format(e))
                self.dbhandle.commit()
                self.dbhandle.execute("detach database 'sourcedb'")
                return True
            except sqlite3.OperationalError as e:
                log.warning('failed to merge records from {}, try {}/10'.format(source_db_path, retry + 1))
                log.warning('reason: {}'.format(e))
                self.dbhandle.commit()
                self.safeDetachDatabase('sourcedb')
                sleep(1)
            except Exception as e:
                log.warning('unable to merge candidate records')
                log.warning(e)
                self.dbhandle.commit()
                self.safeDetachDatabase('sourcedb')
                return False

        # If we get this far, the retries failed
        self.dbhandle.commit()
        self.safeDetachDatabase('sourcedb')
        return  False



class TrajectoryIDDatabase(object):
    """ A class to handle the database with the history of the trajectory IDs. It keeps the observations of
        every ID and the links from the old IDs to the ones which replaced them, and it is never purged.
    """

    def __init__(self, db_path, db_name=ID_DB_NAME, timeout=30.0):
        """ Open the database of trajectory IDs, and create it if it does not exist.

        Arguments:
            db_path: [str] Path to the location of the database.

        Keyword arguments:
            db_name: [str] Name of the database file. trajectory_ids.db by default.
            timeout: [float] Longest wait while another process writes to the database (s). 30 by default.
        """

        self.dbhandle = sqlite3.connect(os.path.join(db_path, db_name), timeout=timeout)

        with self.dbhandle:

            # The seq column is the order in which the solutions were saved, and checked is 0 until the links
            #   of a new or changed ID are made
            self.dbhandle.execute('CREATE TABLE IF NOT EXISTS ids(' \
                'seq INTEGER PRIMARY KEY, traj_id VARCHAR UNIQUE, status INTEGER, checked INTEGER)')
            self.dbhandle.execute('CREATE TABLE IF NOT EXISTS observations(' \
                'traj_id VARCHAR, obs_id VARCHAR, station_id VARCHAR, obs_jd REAL, ignored INTEGER, ' \
                'PRIMARY KEY(traj_id, obs_id)) WITHOUT ROWID')
            self.dbhandle.execute('CREATE INDEX IF NOT EXISTS observations_obs_id ON observations(obs_id)')
            self.dbhandle.execute('CREATE TABLE IF NOT EXISTS links(' \
                'old_id VARCHAR, new_id VARCHAR, kind VARCHAR, date VARCHAR, ' \
                'PRIMARY KEY(old_id, new_id)) WITHOUT ROWID')
            self.dbhandle.execute('CREATE INDEX IF NOT EXISTS links_new_id ON links(new_id)')



    def closeIDDatabase(self):
        """ Close the database. """

        self.dbhandle.close()



    def fillFromTrajDatabase(self, traj_db_path, archive_paths=None):
        """ Record the IDs in a trajectory database and the links between them. Nothing recorded before is
            removed, and a run which was interrupted is completed by the next one.

        Arguments:
            traj_db_path: [str] Path to the trajectory database, which is only read.

        Keyword arguments:
            archive_paths: [list] Paths to the archives of the database, which are read before it, from the
                oldest to the newest. None by default.
        """

        for archive_path in (archive_paths or []):
            self._addTrajectories(archive_path, archive=True)

        self._updateLinks(self._addTrajectories(traj_db_path))



    def _addTrajectories(self, db_file_path, archive=False):
        """ Record the IDs in a trajectory database with their status and observations.

        Arguments:
            db_file_path: [str] Path to the trajectory database.

        Keyword arguments:
            archive: [bool] The database is an archive, which may be older than what is recorded, so it only
                adds what is missing and marks IDs removed. False by default.

        Return:
            [set] IDs in the trajectory database.
        """

        log.info("reading {:s}".format(db_file_path))
        rws = readTrajObservations(db_file_path)

        for i in range(0, len(rws), ID_BATCH_SIZE):
            with self.dbhandle:
                for traj_id, status, obs_json, ign_json in rws[i:i + ID_BATCH_SIZE]:
                    self._addTrajectory(traj_id, status, json.loads(obs_json or '[]'), \
                        json.loads(ign_json or '[]'), archive=archive)

        return set(rw[0] for rw in rws)



    def _addTrajectory(self, traj_id, status, obs_ids, ign_obs_ids, archive=False):
        """ Record an ID with its status and observations, without committing it.

        Arguments:
            traj_id: [str] Trajectory ID.
            status: [int] Status in the trajectory database, 0 if the solution was removed.
            obs_ids: [list] IDs of the used observations.
            ign_obs_ids: [list] IDs of the rejected observations.

        Keyword arguments:
            archive: [bool] Only add what is missing and mark an ID removed, see _addTrajectories(). False by
                default.
        """

        status = 0 if status == 0 else 1

        # Add the ID or update its status
        row = self.dbhandle.execute('select status from ids where traj_id=?', (traj_id,)).fetchone()
        if row is None:
            self.dbhandle.execute('insert into ids (traj_id, status, checked) values (?, ?, 0)', \
                (traj_id, status))
        elif (row[0] != status) and not (archive and status):
            self.dbhandle.execute('update ids set status=?, checked=0 where traj_id=?', (status, traj_id))

        # Take the used and the rejected observations, without the numbers which some old solutions have
        #   instead of the IDs
        observations = {}
        for id_list, ignored in [(ign_obs_ids, 1), (obs_ids, 0)]:
            for obs_id in id_list:
                if isinstance(obs_id, str):
                    observations[obs_id] = ignored

        # Add the new observations and update the ones which were used or rejected since
        known_obs = dict(self.dbhandle.execute('select obs_id, ignored from observations where traj_id=?', \
            (traj_id,)).fetchall())
        new_obs = [(traj_id, obs_id) + splitObservationID(obs_id) + (ignored,) \
            for obs_id, ignored in observations.items() if (obs_id not in known_obs) \
            or ((known_obs[obs_id] != ignored) and not archive)]
        if new_obs:
            self.dbhandle.executemany('insert or replace into observations values (?,?,?,?,?)', new_obs)
            self.dbhandle.execute('update ids set checked=0 where traj_id=?', (traj_id,))



    def addReplacedID(self, old_solution, new_solution):
        """ Record that a solution was replaced by another one and link their IDs. Nothing changes if it was
            recorded before.

        Arguments:
            old_solution: [tuple] Trajectory ID, used observations and rejected observations of the old
                solution.
            new_solution: [tuple] The same of the new solution.
        """

        date = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        with self.dbhandle:
            for (traj_id, obs_ids, ign_obs_ids), status in [(old_solution, 0), (new_solution, 1)]:
                self._addTrajectory(traj_id, status, obs_ids or [], ign_obs_ids or [])

            seq = self.dbhandle.execute('select seq from ids where traj_id=?', \
                (old_solution[0],)).fetchone()[0]
            self._linkRemovedID(old_solution[0], seq, date)



    def _updateLinks(self, current_ids):
        """ Link the replaced IDs to the ones which replaced them.

        Arguments:
            current_ids: [set] IDs which are in the trajectory database now.
        """

        date = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')

        # Take only the IDs recorded so far, as another run can add more of them before this one ends
        new_ids = self.dbhandle.execute('select traj_id from ids where checked=0').fetchall()

        # Find the IDs which share an observation with a new or changed ID, the latest ones first, so the
        #   solutions which replaced an ID are linked before it
        rws = self.dbhandle.execute('select seq, traj_id, status from ids where traj_id in ' \
            '(select o.traj_id from ids i join observations n on n.traj_id=i.traj_id ' \
            'join observations o on o.obs_id=n.obs_id where i.checked=0) order by seq desc').fetchall()

        # Take the removed IDs, and the ones whose row is gone as it was overwritten or purged
        rws = [rw for rw in rws if (rw[2] == 0) or (rw[1] not in current_ids)]

        for i in range(0, len(rws), ID_BATCH_SIZE):
            with self.dbhandle:
                for seq, traj_id, status in rws[i:i + ID_BATCH_SIZE]:

                    # An ID whose row is gone was replaced only if a valid solution has its observations
                    if status == 1:
                        if not any(rel_status and ((rel_id in current_ids) or (rel_seq > seq)) \
                            for rel_id, rel_seq, rel_status in self._getRelatedIDs(traj_id)):
                            continue
                        self.dbhandle.execute('update ids set status=0 where traj_id=?', (traj_id,))

                    self._linkRemovedID(traj_id, seq, date)

        with self.dbhandle:
            self.dbhandle.executemany('update ids set checked=1 where traj_id=?', new_ids)



    def _getRelatedIDs(self, traj_id):
        """ Get the IDs of the other solutions of the same meteor. These solutions either used an observation
            which the given one used, or they considered all of its observations and rejected them. A solution
            which only rejected some of them can be of another meteor and is not included.

        Arguments:
            traj_id: [str] Trajectory ID.

        Return:
            [list] A (traj_id, seq, status) tuple of every ID, in the order in which they were saved.
        """

        n_obs = self.dbhandle.execute('select count(*) from observations where traj_id=? and ignored=0', \
            (traj_id,)).fetchone()[0]
        rws = self.dbhandle.execute('select i.traj_id, i.seq, i.status, min(n.ignored), count(*) ' \
            'from observations o join observations n on n.obs_id=o.obs_id and n.traj_id<>o.traj_id ' \
            'join ids i on i.traj_id=n.traj_id where o.traj_id=? and o.ignored=0 ' \
            'group by i.traj_id order by i.seq', (traj_id,)).fetchall()

        return [(rel_id, seq, status) for rel_id, seq, status, ignored, n_shared in rws \
            if (ignored == 0) or (n_shared == n_obs)]



    def _linkRemovedID(self, traj_id, seq, date):
        """ Link a removed ID to the next solution of the same meteor. It is linked to several IDs only if
            these do not share observations or lead to the same ID, i.e. if the removed solution was split.

        Arguments:
            traj_id: [str] Removed trajectory ID.
            seq: [int] Position of the ID in the order in which the solutions were saved.
            date: [str] Date to record.
        """

        # Take the later solutions first, and then the earlier ones which are still valid
        next_ids = [(rel_seq < seq, rel_seq, rel_id) for rel_id, rel_seq, status in \
            self._getRelatedIDs(traj_id) if (rel_seq > seq) or status]

        new_ids = self._getNewIDs(traj_id)
        added = False
        for _, _, next_id in sorted(next_ids):

            # Find all IDs of the meteors which are linked already
            linked_ids = set()
            for new_id in new_ids:
                found_ids = self._followLinks(new_id)
                if traj_id not in found_ids:
                    linked_ids.update(found_ids + [rel[0] for rel in self._getRelatedIDs(new_id)])

            # Skip the solutions of these meteors, and the ones which the given ID replaced
            found_ids = self._followLinks(next_id)
            if (traj_id in found_ids) or linked_ids.intersection(found_ids):
                continue

            self.dbhandle.execute('insert into links values (?, ?, ?, ?)', \
                (traj_id, next_id, 'replaced', date))
            new_ids.append(next_id)
            added = True

        # Set the kinds of all links to the same IDs, as they depend on each other
        if added:
            for new_id in new_ids:
                self._setLinkKinds(new_id)



    def _setLinkKinds(self, new_id):
        """ Set the kinds of all links to the given ID. The kind is 'split' if the old ID was replaced by
            several IDs, 'merged' if the new ID existed before or if it also replaced an ID with other
            observations, and 'replaced' otherwise.

        Arguments:
            new_id: [str] Trajectory ID.
        """

        rws = self.dbhandle.execute('select l.old_id, i.seq > n.seq from links l ' \
            'join ids i on i.traj_id=l.old_id join ids n on n.traj_id=l.new_id where l.new_id=?', \
            (new_id,)).fetchall()

        for old_id, new_existed in rws:
            related_ids = [rel[0] for rel in self._getRelatedIDs(old_id)]
            if len(self._getNewIDs(old_id)) > 1:
                kind = 'split'
            elif new_existed or any((rw[0] != old_id) and (rw[0] not in related_ids) for rw in rws):
                kind = 'merged'
            else:
                kind = 'replaced'

            self.dbhandle.execute('update links set kind=? where old_id=? and new_id=?', \
                (kind, old_id, new_id))



    def _getNewIDs(self, traj_id):
        """ Get the IDs which directly replaced the given ID.

        Arguments:
            traj_id: [str] Trajectory ID.

        Return:
            [list] Trajectory IDs.
        """

        return [rw[0] for rw in self.dbhandle.execute('select new_id from links where old_id=?', \
            (traj_id,)).fetchall()]



    def _isValid(self, traj_id):
        """ Check if an ID is recorded and its solution was not removed.

        Arguments:
            traj_id: [str] Trajectory ID.

        Return:
            [bool] True if the ID is valid, False otherwise.
        """

        return self.dbhandle.execute('select status from ids where traj_id=?', \
            (traj_id,)).fetchone() == (1,)



    def _followLinks(self, traj_id):
        """ Follow the links from an ID up to the valid IDs.

        Arguments:
            traj_id: [str] Trajectory ID.

        Return:
            [list] The given ID and all the IDs which replaced it.
        """

        found_ids = [traj_id]
        for cur_id in found_ids:
            if not self._isValid(cur_id):
                found_ids += [new_id for new_id in self._getNewIDs(cur_id) if new_id not in found_ids]

        return found_ids



    def lookupID(self, traj_id):
        """ Get the current ID of a trajectory and the history of its IDs.

        Arguments:
            traj_id: [str] Old or current trajectory ID.

        Return:
            (current_ids, links):
                - current_ids: [list] Valid IDs. There are several if the solution was split, and none if it
                    was removed and not replaced. None if the ID is not recorded.
                - links: [list] A (old_id, new_id, kind, date) tuple of every link which leads to these IDs,
                    in the order in which the old solutions were saved.
        """

        if self.dbhandle.execute('select seq from ids where traj_id=?', (traj_id,)).fetchone() is None:
            return None, []

        found_ids = self._followLinks(traj_id)
        current_ids = [found_id for found_id in found_ids if self._isValid(found_id)]

        # Go back from all found IDs to the first ones
        links = []
        for found_id in found_ids:
            for link in self.dbhandle.execute('select i.seq, l.old_id, l.new_id, l.kind, l.date ' \
                'from links l join ids i on i.traj_id=l.old_id where l.new_id=?', (found_id,)).fetchall():
                links.append(link)
                if link[1] not in found_ids:
                    found_ids.append(link[1])

        return current_ids, [link[1:] for link in sorted(links)]



    def getCounts(self):
        """ Count the recorded IDs and links.

        Return:
            counts: [list] A (name, count) tuple of every quantity.
        """

        counts = []
        for name, query in [ \
                ('IDs', 'ids'), \
                ('valid IDs', 'ids where status=1'), \
                ('removed IDs which were not replaced', \
                    'ids where status=0 and traj_id not in (select old_id from links)'), \
                ('observations', 'observations')]:
            counts.append((name, self.dbhandle.execute('select count(*) from {}'.format( \
                query)).fetchone()[0]))

        # An ID which was split has several links
        for kind in ['replaced', 'merged', 'split']:
            counts.append(('{} IDs'.format(kind), self.dbhandle.execute( \
                'select count(distinct old_id) from links where kind=?', (kind,)).fetchone()[0]))

        return counts


##################################################################################
# Dummy classes for use in the above, which cannot be imported from CorrelateRMS as this would create a
#   circular reference



class DummyTrajReduced(object):
    """ A dummy class for handling TrajectoryReduced objects, as importing CorrelateRMS would create a
        circular dependency.
    """

    def __init__(self, jdt_ref=None, traj_id=None, traj_file_path=None, json_dict=None):
        """ Init the reduced trajectory from the given values, or from a JSON dictionary.

        Keyword arguments:
            jdt_ref: [float] Julian reference date. None by default.
            traj_id: [str] Trajectory ID. None by default.
            traj_file_path: [str] Path to the trajectory pickle. None by default.
            json_dict: [dict] JSON dictionary of all attributes, which is used instead of the other
                arguments if given. None by default.
        """

        if json_dict is None:
            self.jdt_ref = jdt_ref
            self.traj_id = traj_id
            self.traj_file_path = traj_file_path
        else:
            self.__dict__ = json_dict



class DummyDatabaseJSON(object):
    """ Dummy class to handle the old JSON data format, as importing CorrelateRMS would create a circular
        dependency.
    """

    def __init__(self, db_dir, dt_range=None):
        """ Load the old JSON database.

        Arguments:
            db_dir: [str] Folder containing processed_trajectories.json.

        Keyword arguments:
            dt_range: [list] Not used. None by default.
        """

        self.db_file_path = os.path.join(db_dir, 'processed_trajectories.json')
        self.paired_obs = {}
        self.failed_trajectories = {}
        if os.path.exists(self.db_file_path):
            self.__dict__ = json.load(open(self.db_file_path))

            if hasattr(self, 'failed_trajectories'):
                # Convert trajectories from JSON to TrajectoryReduced objects
                traj_dict = getattr(self, "failed_trajectories")
                trajectories_obj_dict = {}
                for traj_json in traj_dict:
                    traj_reduced_tmp = DummyTrajReduced(json_dict=traj_dict[traj_json])
                    trajectories_obj_dict[traj_reduced_tmp.jdt_ref] = traj_reduced_tmp
                setattr(self, "failed_trajectories", trajectories_obj_dict)

            if hasattr(self, 'trajectories'):
                # Convert trajectories from JSON to TrajectoryReduced objects
                traj_dict = getattr(self, "trajectories")
                trajectories_obj_dict = {}
                for traj_json in traj_dict:
                    traj_reduced_tmp = DummyTrajReduced(json_dict=traj_dict[traj_json])
                    trajectories_obj_dict[traj_reduced_tmp.jdt_ref] = traj_reduced_tmp
                setattr(self, "trajectories", trajectories_obj_dict)


##################################################################################


if __name__ == '__main__':
    arg_parser = argparse.ArgumentParser(description="""Automatically compute trajectories from RMS data in the given directory.""", \
        formatter_class=argparse.RawTextHelpFormatter)

    arg_parser.add_argument('--dir_path', type=str, default=None, help='Path to the directory containing the databases.')

    arg_parser.add_argument('--database', type=str, default=None, help='Database to process: observations, trajectories, candidates or trajectory_ids.')

    arg_parser.add_argument('--action', type=str, default=None, help='Action to take on the database: status, describe, purge, execute or copy. For trajectory_ids: status, fill or lookup.')

    arg_parser.add_argument('--stmt', type=str, default=None, help='SQL statement for the execute action, e.g. "select * from paired_obs".')

    arg_parser.add_argument('--traj_id', type=str, default=None, help='Old or current trajectory ID for the lookup action.')

    arg_parser.add_argument('--archives', metavar='ARCHIVE_PATH', nargs='+', type=str, default=None, \
        help='Archives or backups of trajectories.db which the fill action reads too, from the oldest to the newest.')

    arg_parser.add_argument('--logdir', type=str, default=None, \
        help="Path to the directory where the log files will be stored. If not given, a logs folder will be created in the database folder")

    arg_parser.add_argument('-r', '--timerange', metavar='TIME_RANGE', \
        help="""Apply action to this date range in the format: "(YYYYMMDD-HHMMSS,YYYYMMDD-HHMMSS)".""", type=str)

    cml_args = arg_parser.parse_args()

    if ((cml_args.action or "").lower() == 'lookup') and (cml_args.traj_id is None):
        arg_parser.error("The lookup action needs --traj_id.")

    # Find the log directory
    log_dir = cml_args.logdir
    if log_dir is None:
        log_dir = os.path.join(cml_args.dir_path, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log.setLevel(logging.DEBUG)

    # Init the log formatter
    log_formatter = logging.Formatter( \
        fmt='%(asctime)s-%(levelname)-5s-%(module)-15s:%(lineno)-5d- %(message)s', \
        datefmt='%Y/%m/%d %H:%M:%S')

    # Use one log for all runs on the database of IDs, as it is filled every hour
    log_suffix = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    if (cml_args.database or "").lower().startswith('trajectory_ids'):
        log_suffix = 'trajectory_ids'

    # Init the file handler
    log_file = os.path.join(log_dir, 'correlate_db_{}.log'.format(log_suffix))
    file_handler = logging.handlers.TimedRotatingFileHandler(log_file, when='midnight', backupCount=7)
    file_handler.setFormatter(log_formatter)
    log.addHandler(file_handler)

    # Init the console handler (i.e. print to console)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_formatter)
    log.addHandler(console_handler)

    dbname = ""
    if cml_args.database:
        dbname = cml_args.database.lower()

        # The documented selectors name the databases without the extension
        if dbname in ['observations', 'trajectories', 'candidates', 'trajectory_ids']:
            dbname = dbname + '.db'

    if cml_args.action is None:
        log.error('An action must be specified via --action')
        sys.exit(1)
    action = cml_args.action.lower()

    stmt = cml_args.stmt

    dt_range = None
    if cml_args.timerange is not None:
        time_beg, time_end = cml_args.timerange.strip('(').strip(')').split(',')
        dt_beg = datetime.datetime.strptime(time_beg, "%Y%m%d-%H%M%S").replace(tzinfo=datetime.timezone.utc)
        dt_end = datetime.datetime.strptime(time_end, "%Y%m%d-%H%M%S").replace(tzinfo=datetime.timezone.utc)
        log.info('Custom time range:')
        log.info('    BEG: {:s}'.format(str(dt_beg)))
        log.info('    END: {:s}'.format(str(dt_end)))
        dt_range = [dt_beg, dt_end]


    if action == 'copy':
        if dt_range is None:
            log.info('Date range must be provided for copy operation')
        else:
            dt_range_jd = [datetime2JD(dt_range[0]), datetime2JD(dt_range[1])]
            jsondb = DummyDatabaseJSON(db_dir=cml_args.dir_path)
            obsdb = ObservationsDatabase(cml_args.dir_path)
            obsdb.copyObsJsonRecords(jsondb.paired_obs, dt_range)
            obsdb.closeObsDatabase()
            trajdb = TrajectoryDatabase(cml_args.dir_path)
            trajdb.copyTrajJsonRecords(jsondb.failed_trajectories, dt_range, failed=True, max_days=None)
            trajdb.copyTrajJsonRecords(jsondb.trajectories, dt_range, failed=False, max_days=None)
            trajdb.closeTrajDatabase()
    else:
        if dbname.startswith('candidates'):
            # Open without the retention purge, which only an explicit purge action may do
            canddb = CandidateDatabase(cml_args.dir_path, dbname, keep=0)
            if action == 'describe':
                res = canddb.dbhandle.execute('pragma table_info(candidates)').fetchall()
                print('candidates\n==========')
                for rw in res:
                    print(rw)
            if action == 'status':
                res = canddb.dbhandle.execute('select count(*) from candidates where status=1').fetchall()
                print('there are {} candidates'.format(res[0][0] if res else 0))
                res = canddb.dbhandle.execute('select count(*) from candidates where status=0').fetchall()
                print('and       {} deleted candidates'.format(res[0][0] if res else 0))
            if action == 'execute':
                print(stmt)
                cur = canddb.dbhandle.execute(stmt)
                for rw in cur.fetchall():
                    print(rw)
            if action == 'purge':
                if dt_range is None:
                    log.info('Date range must be provided for purge operation')
                else:
                    ts_beg = dt_range[0].timestamp()
                    ts_end = dt_range[1].timestamp()
                    res = canddb.dbhandle.execute('select count(*) from candidates').fetchone()
                    orig_count = res[0]
                    res = canddb.dbhandle.execute('delete from candidates where ref_dt >= ? and ref_dt <= ?', (ts_beg, ts_end))
                    res = canddb.dbhandle.execute('select count(*) from candidates').fetchone()
                    final_count = res[0]
                    print('removed {} candidates'.format(orig_count - final_count))
                    canddb._commitCandDatabase()

            canddb.closeCandDatabase()

        elif dbname.startswith('observations'):
            obsdb = ObservationsDatabase(cml_args.dir_path, dbname)
            if action == 'describe':
                res = obsdb.dbhandle.execute('pragma table_info(paired_obs)').fetchall()
                print('paired_obs\n==========')
                for rw in res:
                    print(rw)
            if action == 'status':
                res = obsdb.dbhandle.execute('select count(*) from paired_obs where status=1').fetchall()
                print('there are {} paired obs'.format(res[0][0] if res else 0))
                res = obsdb.dbhandle.execute('select count(*) from paired_obs where status=0').fetchall()
                print('and       {} unpaired obs'.format(res[0][0] if res else 0))
            if action == 'execute':
                print(stmt)
                cur = obsdb.dbhandle.execute(stmt)
                for rw in cur.fetchall():
                    print(rw)
            if action == 'purge':
                if dt_range is None:
                    log.info('Date range must be provided for purge operation')
                else:
                    jdt_beg = datetime2JD(dt_range[0])
                    jdt_end = datetime2JD(dt_range[1])
                    res = obsdb.dbhandle.execute('select count(*) from paired_obs').fetchone()
                    orig_count = res[0]
                    res = obsdb.dbhandle.execute('delete from paired_obs where obs_dt >= ? and obs_dt <= ?', \
                                                  (jdt_beg, jdt_end))
                    res = obsdb.dbhandle.execute('select count(*) from paired_obs').fetchone()
                    final_count = res[0]
                    print('removed {} observations'.format(orig_count - final_count))
                    obsdb._commitObsDatabase()

            obsdb.closeObsDatabase()

        elif dbname.startswith('trajectories'):
            trajdb = TrajectoryDatabase(cml_args.dir_path, dbname)
            if action == 'describe':
                res = trajdb.dbhandle.execute('pragma table_info(trajectories)').fetchall()
                print('trajectories\n============')
                for rw in res:
                    print(rw)
                print('\n')
                res = trajdb.dbhandle.execute('pragma table_info(failed_trajectories)').fetchall()
                print('failed_trajectories\n===================')
                for rw in res:
                    print(rw)
            if action == 'status':
                res = trajdb.dbhandle.execute('select count(*) from trajectories where status=1').fetchall()
                print('there are {} successful trajectories'.format(res[0][0] if res else 0))
                res = trajdb.dbhandle.execute('select count(*) from failed_trajectories').fetchall()
                print('and       {} failed trajectories'.format(res[0][0] if res else 0))
            if action == 'execute':
                print(stmt)
                cur = trajdb.dbhandle.execute(stmt)
                for rw in cur.fetchall():
                    print(rw)
            if action == 'purge':
                if dt_range is None:
                    log.info('Date range must be provided for purge operation')
                else:
                    jdt_beg = datetime2JD(dt_range[0])
                    jdt_end = datetime2JD(dt_range[1])
                    res = trajdb.dbhandle.execute('select count(*) from trajectories').fetchone()
                    orig_count = res[0]
                    trajdb.dbhandle.execute( \
                        'delete from trajectories where jdt_ref >= ? and jdt_ref <= ?', \
                        (jdt_beg, jdt_end))
                    trajdb.dbhandle.execute( \
                        'delete from failed_trajectories where jdt_ref >= ? and jdt_ref <= ?', \
                        (jdt_beg, jdt_end))
                    trajdb.deleteUnusedRejectedObs()
                    res = trajdb.dbhandle.execute('select count(*) from trajectories').fetchone()
                    final_count = res[0]
                    print('removed {} trajectories'.format(orig_count - final_count))
                    trajdb._commitTrajDatabase()
            trajdb.closeTrajDatabase()

        elif dbname.startswith('trajectory_ids'):

            # Do not create an empty database in a wrong folder
            traj_db_path = os.path.join(cml_args.dir_path, 'trajectories.db')
            needed_path = traj_db_path if action == 'fill' else os.path.join(cml_args.dir_path, dbname)
            if not os.path.isfile(needed_path):
                log.error('{} does not exist'.format(needed_path))
                sys.exit(1)

            iddb = TrajectoryIDDatabase(cml_args.dir_path, dbname)
            if action == 'fill':
                iddb.fillFromTrajDatabase(traj_db_path, archive_paths=cml_args.archives)
            if action in ['fill', 'status']:
                for name, count in iddb.getCounts():
                    print("{:>10d} {}".format(count, name))
            if action == 'lookup':
                current_ids, links = iddb.lookupID(cml_args.traj_id)
                if current_ids is None:
                    print("{} is not recorded".format(cml_args.traj_id))
                else:
                    print("Current ID: {}".format(', '.join(current_ids) if current_ids \
                        else "none, the solution was removed and not replaced"))
                    for old_id, new_id, kind, date in links:
                        print("{} -> {}  {:8s}  {}".format(old_id, new_id, kind, date))
            iddb.closeIDDatabase()

        else:
            log.info('valid database not specified')
