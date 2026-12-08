""" Local cache of the observations in the night folders of the GMN stations, so the correlator reads the
    files of a night folder on the data disk once instead of in every pass.
"""

from __future__ import print_function, division, absolute_import

import datetime
import json
import logging
import os
import pickle
import sqlite3
import time

import numpy as np

from wmpl.Formats.CAMS import loadFTPDetectInfo


# Name of the cache database in the database folder
INGEST_DB_NAME = "ingest.db"

# Version of the cache tables, the tables of another version are made again
SCHEMA_VERSION = 1

# Version of the parsing of a night folder, the folders parsed by another version are parsed again
PARSER_VERSION = 1

# Name of the recalibrated platepars of a night folder
PLATEPARS_NAME = "platepars_all_recalibrated.json"

# Status of a parsed night folder
NIGHT_OK = 1
NIGHT_MISSING_FILES = 0


log = logging.getLogger("wmpl_logger")



def chooseFTPdetectinfo(file_names):
    """ Choose the FTPdetectinfo file of a night folder.

    Arguments:
        file_names: [list] Names of the files in the night folder.

    Return:
        [str] Name of the FTPdetectinfo file, or None if there is none.
    """

    candidates = [name for name in file_names if name.startswith("FTPdetectinfo") and name.endswith('.txt') \
        and ("backup" not in name) and ("uncalibrated" not in name) and ("unfiltered" not in name)]

    if not candidates:
        return None

    return sorted(candidates)[-1]



def plateparScalars(platepar_dict):
    """ Take the single values of a platepar dictionary, without the star list and the fit coefficients.

    Arguments:
        platepar_dict: [dict] Platepar of one FF file.

    Return:
        [dict] Entries of the platepar which are not lists or dictionaries.
    """

    return {key: value for key, value in platepar_dict.items() if not isinstance(value, (list, dict))}



def latestObsTime(platepars_dict):
    """ Return the time of the latest FF file in the recalibrated platepars, plus 10 s for the duration of an
        FF file.

    Arguments:
        platepars_dict: [dict] Recalibrated platepars keyed by the FF file name.

    Return:
        [int] Unix time of the end of the latest FF file.
    """

    latest_obs = datetime.datetime.strptime(list(platepars_dict.keys())[-1][10:25], '%Y%m%d_%H%M%S')
    latest_obs = latest_obs.replace(tzinfo=datetime.timezone.utc) + datetime.timedelta(seconds=10)

    return int(latest_obs.timestamp())



def readNightFolder(station_code, proc_path, file_names):
    """ Read the observations of a night folder from its FTPdetectinfo file and recalibrated platepars.

    Arguments:
        station_code: [str] Station code.
        proc_path: [str] Path to the night folder.
        file_names: [list] Names of the files in the night folder.

    Return:
        (ftpdetectinfo_name, latest_obs, records):
            - ftpdetectinfo_name: [str] Name of the FTPdetectinfo file, or None.
            - latest_obs: [int] Unix time of the end of the latest FF file, or None if the folder has no
                usable data.
            - records: [list] For each meteor a dictionary with ff_name, jdt_ref, points (ndarray of frame,
                time, x, y, azimuth, elevation, RA, Dec in radians and magnitude per row), pp_found (all FF
                files have a platepar), recalibrated (all of them were recalibrated) and platepar (single
                values of the platepar of the first FF file, or None).
    """

    ftpdetectinfo_name = chooseFTPdetectinfo(file_names)
    if (ftpdetectinfo_name is None) or (PLATEPARS_NAME not in file_names):
        return ftpdetectinfo_name, None, []

    # Load the recalibrated platepars
    try:
        with open(os.path.join(proc_path, PLATEPARS_NAME)) as f:
            platepars_dict = json.load(f)
    except Exception:
        return ftpdetectinfo_name, None, []

    if not platepars_dict:
        return ftpdetectinfo_name, None, []

    latest_obs = latestObsTime(platepars_dict)

    # Load the meteors with the station coordinates of the first platepar
    pp_first = platepars_dict[list(platepars_dict.keys())[0]]
    stations_dict = {station_code: [np.radians(pp_first['lat']), np.radians(pp_first['lon']), \
        pp_first['elev']]}
    meteor_list = loadFTPDetectInfo(os.path.join(proc_path, ftpdetectinfo_name), stations_dict, \
        join_broken_meteors=True)

    records = []
    for met in meteor_list:

        # A meteor joined across FF files has their names separated by commas
        ff_names = met.ff_name.split(',')
        pp_found = all(ff_name in platepars_dict for ff_name in ff_names)
        recalibrated = pp_found and all(platepars_dict[ff_name].get('auto_recalibrated', True) \
            for ff_name in ff_names)
        platepar = plateparScalars(platepars_dict[ff_names[0]]) if pp_found else None

        points = np.c_[met.frames, met.time_data, met.x_data, met.y_data, met.azim_data, met.elev_data, \
            met.ra_data, met.dec_data, met.mag_data].astype(np.float64)

        records.append({'ff_name': met.ff_name, 'jdt_ref': float(met.jdt_ref), 'points': points, \
            'pp_found': pp_found, 'recalibrated': recalibrated, 'platepar': platepar})

    return ftpdetectinfo_name, latest_obs, records



def nightFolderKey(proc_path):
    """ List a night folder and take the names, times and sizes of its input files, which change when the
        folder is extracted again or recalibrated.

    Arguments:
        proc_path: [str] Path to the night folder.

    Return:
        (file_names, key):
            - file_names: [list] Names of the files in the folder.
            - key: [tuple] FTPdetectinfo name, its time (ns) and size, and the time and size of the
                recalibrated platepars, None for a missing file.
    """

    file_stats = {}
    with os.scandir(proc_path) as entries:
        for entry in entries:
            file_stats[entry.name] = entry

    file_names = list(file_stats.keys())
    ftpdetectinfo_name = chooseFTPdetectinfo(file_names)

    # Take the times and sizes of the two input files
    key = [ftpdetectinfo_name]
    for name in [ftpdetectinfo_name, PLATEPARS_NAME]:
        if (name is not None) and (name in file_stats):
            stat = file_stats[name].stat()
            key += [stat.st_mtime_ns, stat.st_size]
        else:
            key += [None, None]

    return file_names, tuple(key)



class IngestDatabase(object):
    def __init__(self, db_path, db_name=INGEST_DB_NAME):
        """ Open the cache of the observations in the night folders.

        Arguments:
            db_path: [str] Folder of the database, which must be on a local disk.

        Keyword arguments:
            db_name: [str] Name of the database. ingest.db by default.
        """

        self.db_full_name = os.path.join(db_path, db_name)
        log.info('opening database {}'.format(self.db_full_name))

        # Number of night folders read from the disk and taken from the cache
        self.n_read = 0
        self.n_cached = 0

        self.dbhandle = sqlite3.connect(self.db_full_name, timeout=30.0)
        self.dbhandle.execute('pragma journal_mode=wal')

        # Make the tables again if they are of another version, as this is only a cache
        self.dbhandle.execute('CREATE TABLE IF NOT EXISTS meta(key VARCHAR UNIQUE, value VARCHAR)')
        row = self.dbhandle.execute("select value from meta where key='schema_version'").fetchone()
        if (row is None) or (row[0] != str(SCHEMA_VERSION)):
            self.dbhandle.execute('drop table if exists nights')
            self.dbhandle.execute('drop table if exists observations')
            self.dbhandle.execute("insert or replace into meta (key, value) values ('schema_version', ?)", \
                (str(SCHEMA_VERSION),))

        self.dbhandle.execute("""CREATE TABLE IF NOT EXISTS nights(
                    folder VARCHAR UNIQUE,
                    station VARCHAR,
                    night_jd REAL,
                    ftp_name VARCHAR,
                    ftp_mtime_ns INTEGER,
                    ftp_size INTEGER,
                    pp_mtime_ns INTEGER,
                    pp_size INTEGER,
                    latest_obs INTEGER,
                    status INTEGER,
                    parser_version INTEGER,
                    checked_at REAL) """)
        self.dbhandle.execute("""CREATE TABLE IF NOT EXISTS observations(
                    folder VARCHAR,
                    seq INTEGER,
                    ff_name VARCHAR,
                    jdt_ref REAL,
                    points BLOB,
                    pp_found INTEGER,
                    recalibrated INTEGER,
                    platepar VARCHAR,
                    UNIQUE(folder, seq)) """)
        self.dbhandle.execute('CREATE INDEX IF NOT EXISTS nights_jd ON nights(night_jd)')
        self.dbhandle.commit()



    def getNight(self, folder):
        """ Get the cached state of a night folder.

        Arguments:
            folder: [str] Path of the night folder relative to the data folder.

        Return:
            [dict] Key, latest observation time, status, parser version and check time of the folder, or
                None if it is not cached.
        """

        row = self.dbhandle.execute('select ftp_name, ftp_mtime_ns, ftp_size, pp_mtime_ns, pp_size, ' \
            'latest_obs, status, parser_version, checked_at from nights where folder=?', (folder,)).fetchone()
        if row is None:
            return None

        return {'key': tuple(row[0:5]), 'latest_obs': row[5], 'status': row[6], 'parser_version': row[7], \
            'checked_at': row[8]}



    def saveNight(self, folder, station, night_jd, key, latest_obs, records, checked_at):
        """ Replace the cached observations of a night folder.

        Arguments:
            folder: [str] Path of the night folder relative to the data folder.
            station: [str] Station code.
            night_jd: [float] Julian date of the beginning of the night.
            key: [tuple] Key of the input files, see nightFolderKey().
            latest_obs: [int] Unix time of the end of the latest FF file, or None if the folder has no
                usable data.
            records: [list] Observations, see readNightFolder().
            checked_at: [float] Unix time when the folder was read.
        """

        status = NIGHT_OK if latest_obs is not None else NIGHT_MISSING_FILES

        self.dbhandle.execute('delete from observations where folder=?', (folder,))
        self.dbhandle.executemany('insert into observations (folder, seq, ff_name, jdt_ref, points, pp_found, ' \
            'recalibrated, platepar) values (?,?,?,?,?,?,?,?)', \
            [(folder, seq, rec['ff_name'], rec['jdt_ref'], pickle.dumps(rec['points'], protocol=2), \
            int(rec['pp_found']), int(rec['recalibrated']), json.dumps(rec['platepar'])) \
            for seq, rec in enumerate(records)])
        self.dbhandle.execute('insert or replace into nights (folder, station, night_jd, ftp_name, ' \
            'ftp_mtime_ns, ftp_size, pp_mtime_ns, pp_size, latest_obs, status, parser_version, checked_at) ' \
            'values (?,?,?,?,?,?,?,?,?,?,?,?)', (folder, station, night_jd) + tuple(key) \
            + (latest_obs, status, PARSER_VERSION, checked_at))
        self.dbhandle.commit()



    def setChecked(self, folder, checked_at):
        """ Record that the input files of a night folder were found unchanged.

        Arguments:
            folder: [str] Path of the night folder relative to the data folder.
            checked_at: [float] Unix time of the check.
        """

        self.dbhandle.execute('update nights set checked_at=? where folder=?', (checked_at, folder))
        self.dbhandle.commit()



    def getObservations(self, folder):
        """ Get the cached observations of a night folder, in the order of its FTPdetectinfo file.

        Arguments:
            folder: [str] Path of the night folder relative to the data folder.

        Return:
            records: [list] Observations, see readNightFolder().
        """

        records = []
        for ff_name, jdt_ref, points, pp_found, recalibrated, platepar in self.dbhandle.execute( \
                'select ff_name, jdt_ref, points, pp_found, recalibrated, platepar from observations ' \
                'where folder=? order by seq', (folder,)).fetchall():
            records.append({'ff_name': ff_name, 'jdt_ref': jdt_ref, 'points': pickle.loads(points), \
                'pp_found': bool(pp_found), 'recalibrated': bool(recalibrated), \
                'platepar': json.loads(platepar)})

        return records



    def purgeOlderThan(self, night_jd):
        """ Remove the night folders which begin before the given time.

        Arguments:
            night_jd: [float] Julian date of the oldest night which is kept.
        """

        self.dbhandle.execute('delete from observations where folder in (select folder from nights ' \
            'where night_jd<?)', (night_jd,))
        self.dbhandle.execute('delete from nights where night_jd<?', (night_jd,))
        self.dbhandle.commit()



    def closeIngestDatabase(self):
        """ Close the cache. """

        self.dbhandle.close()



def loadNightFolder(ingest_db, station_code, rel_proc_path, proc_path, night_jd, pass_start):
    """ Load the observations of a night folder, from the cache if its input files did not change. A folder
        is checked on the disk once per pass.

    Arguments:
        ingest_db: [IngestDatabase] Cache, or None to read the folder directly.
        station_code: [str] Station code.
        rel_proc_path: [str] Path of the night folder relative to the data folder.
        proc_path: [str] Path to the night folder.
        night_jd: [float] Julian date of the beginning of the night.
        pass_start: [float] Unix time when the current pass began.

    Return:
        (latest_obs, records):
            - latest_obs: [int] Unix time of the end of the latest FF file, or None if the folder has no
                usable data.
            - records: [list] Observations, see readNightFolder().
    """

    # Use the folder as it is if it was already checked in this pass
    night = None
    if ingest_db is not None:
        night = ingest_db.getNight(rel_proc_path)
        if (night is not None) and (night['parser_version'] == PARSER_VERSION) \
            and (night['checked_at'] >= pass_start):
            ingest_db.n_cached += 1
            return night['latest_obs'], ingest_db.getObservations(rel_proc_path)

    # List the folder, skipping files and removed folders
    try:
        file_names, key = nightFolderKey(proc_path)
    except (NotADirectoryError, FileNotFoundError):
        return None, []

    if ingest_db is None:
        _, latest_obs, records = readNightFolder(station_code, proc_path, file_names)
        return latest_obs, records

    # Use the cached observations if the input files did not change, reading again a folder whose files
    #   were missing or could not be read
    now = time.time()
    if (night is not None) and (night['parser_version'] == PARSER_VERSION) and (night['key'] == key) \
        and (night['status'] == NIGHT_OK):
        ingest_db.setChecked(rel_proc_path, now)
        ingest_db.n_cached += 1
        return night['latest_obs'], ingest_db.getObservations(rel_proc_path)

    # Read the folder and cache it
    _, latest_obs, records = readNightFolder(station_code, proc_path, file_names)
    ingest_db.saveNight(rel_proc_path, station_code, night_jd, key, latest_obs, records, now)
    ingest_db.n_read += 1

    return latest_obs, records
