""" Tests of the local cache of the observations in the night folders of the GMN stations. """

from __future__ import print_function, division, absolute_import

import datetime
import json
import os
import re
import shutil
import time

import numpy as np

import wmpl.Trajectory.CorrelateIngest as ingest
from wmpl.Trajectory.CorrelateDB import ObservationsDatabase
from wmpl.Trajectory.CorrelateIngest import IngestDatabase, chooseFTPdetectinfo
from wmpl.Trajectory.CorrelateRMS import RMSDataHandle
from wmpl.Utils.TrajConversions import datetime2JD


# Night folders of the test data
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'correlator')

# Range of the loaded observations, which covers all test nights
DT_RANGE = (datetime.datetime(2026, 7, 12, 12, tzinfo=datetime.timezone.utc), \
    datetime.datetime(2026, 7, 13, 12, tzinfo=datetime.timezone.utc))



def _copyData(tmp_path):
    """ Copy the test night folders, so they can be changed. """

    data_dir = os.path.join(str(tmp_path), 'data')
    shutil.copytree(DATA_DIR, data_dir)

    return data_dir



def _makeHandle(data_dir, db_dir, cache):
    """ Build a data handle which loads the observations of the test night folders.

    Arguments:
        data_dir: [str] Folder with the station folders.
        db_dir: [str] Folder of the databases.
        cache: [bool] Use the local cache.
    """

    dh = RMSDataHandle.__new__(RMSDataHandle)
    dh.dir_path = data_dir
    dh.verbose = False
    dh.observations_db = ObservationsDatabase(db_dir)
    dh.ingest_db = IngestDatabase(db_dir) if cache else None
    dh.ingest_pass_start = time.time()

    return dh



def _processingList(data_dir):
    """ List the test night folders as findUnprocessedFolders does. """

    processing_list = []
    for station_name in sorted(os.listdir(data_dir)):
        station_path = os.path.join(data_dir, station_name)
        if not os.path.isdir(station_path):
            continue

        for night_name in sorted(os.listdir(station_path)):

            # Skip what is not a night folder of the station (STATION_YYYYMMDD_HHMMSS_micro, optionally with
            #   a suffix such as _detected), such as the output of run_correlator.sh in the test data folder
            if re.match(r"{:s}_\d{{8}}_\d{{6}}_\d{{6}}(_\w+)?$".format(re.escape(station_name)), \
                night_name) is None:
                continue

            night_dt = datetime.datetime.strptime("_".join(night_name.split("_")[1:3]), \
                "%Y%m%d_%H%M%S").replace(tzinfo=datetime.timezone.utc)
            processing_list.append([station_name, os.path.join(station_name, night_name), \
                os.path.join(station_path, night_name), night_dt])

    return processing_list



def _summary(observations):
    """ Take everything the correlator uses from the loaded observations, to compare two loads. """

    summary = []
    for obs in observations:
        points = np.array([[p.frame, p.time_rel, p.x, p.y, p.ra, p.dec, p.azim, p.alt, p.mag] \
            for p in obs.data])
        summary.append((obs.id, obs.station_code, obs.reference_dt, obs.mean_dt, obs.ff_name, \
            obs.rel_proc_path, obs.fov_beg, obs.fov_end, points.tobytes(), \
            json.dumps(obs.platepar.__dict__, sort_keys=True)))

    return summary



def _close(dh):
    """ Close the databases of a data handle. """

    dh.observations_db.closeObsDatabase()
    if dh.ingest_db is not None:
        dh.ingest_db.closeIngestDatabase()



def testFTPdetectinfoChoiceIgnoresOtherVersions():
    """ The FTPdetectinfo of a night folder is chosen without the backup, uncalibrated and unfiltered
        versions, and does not depend on the order of the listing.
    """

    names = ['FTPdetectinfo_CA0001_20261211_010000_000000_backup.txt', \
        'FTPdetectinfo_CA0001_20261211_010000_000000.txt', \
        'FTPdetectinfo_CA0001_20261211_010000_000000_uncalibrated.txt', 'platepars_all_recalibrated.json']

    assert chooseFTPdetectinfo(names) == 'FTPdetectinfo_CA0001_20261211_010000_000000.txt'
    assert chooseFTPdetectinfo(names[::-1]) == 'FTPdetectinfo_CA0001_20261211_010000_000000.txt'
    assert chooseFTPdetectinfo(['platepars_all_recalibrated.json']) is None



def testCachedObservationsMatchTheFolders(tmp_path):
    """ The observations loaded through the cache, when it is filled and when it is used, are identical to
        those read from the night folders directly.
    """

    data_dir = _copyData(tmp_path)
    processing_list = _processingList(data_dir)

    direct_dir = os.path.join(str(tmp_path), 'direct')
    cache_dir = os.path.join(str(tmp_path), 'cache')
    for dir_path in [direct_dir, cache_dir]:
        os.makedirs(dir_path)

    dh = _makeHandle(data_dir, direct_dir, False)
    direct = _summary(dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False))
    _close(dh)
    assert len(direct) > 0

    # Fill the cache, then use it in a later pass
    for _ in range(2):
        dh = _makeHandle(data_dir, cache_dir, True)
        assert _summary(dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False)) \
            == direct
        _close(dh)



def testFolderIsCheckedOncePerPassAndReadOnlyWhenChanged(tmp_path, monkeypatch):
    """ A night folder is listed once per pass and read again only when its FTPdetectinfo or recalibrated
        platepars change.
    """

    data_dir = _copyData(tmp_path)
    processing_list = _processingList(data_dir)[:1]

    key_orig = ingest.nightFolderKey
    read_orig = ingest.readNightFolder
    calls = {'key': 0, 'read': 0}

    def countKey(*args, **kwargs):
        calls['key'] += 1
        return key_orig(*args, **kwargs)

    def countRead(*args, **kwargs):
        calls['read'] += 1
        return read_orig(*args, **kwargs)

    monkeypatch.setattr(ingest, 'nightFolderKey', countKey)
    monkeypatch.setattr(ingest, 'readNightFolder', countRead)

    # Read once, and not checked again in the same pass
    dh = _makeHandle(data_dir, str(tmp_path), True)
    first = _summary(dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False))
    dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False)
    assert calls == {'key': 1, 'read': 1}

    # Checked but not read in the next pass
    dh.ingest_pass_start = time.time() + 1
    assert _summary(dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False)) == first
    assert calls == {'key': 2, 'read': 1}

    # Read again in the next pass once the recalibrated platepars changed
    pp_path = os.path.join(processing_list[0][2], 'platepars_all_recalibrated.json')
    with open(pp_path) as f:
        platepars = json.load(f)
    for ff_name in platepars:
        platepars[ff_name]['auto_recalibrated'] = False
    with open(pp_path, 'w') as f:
        json.dump(platepars, f)

    dh.ingest_pass_start = time.time() + 2
    assert dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False) == []
    assert calls == {'key': 3, 'read': 2}

    # Read again after a change of the parsing
    monkeypatch.setattr(ingest, 'PARSER_VERSION', ingest.PARSER_VERSION + 1)
    dh.ingest_pass_start = time.time() + 3
    dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False)
    assert calls == {'key': 4, 'read': 3}

    _close(dh)



def testPairedObservationsAreSkippedWhenLoaded(tmp_path):
    """ Whether an observation is paired is checked on every load, not cached. """

    data_dir = _copyData(tmp_path)
    processing_list = _processingList(data_dir)[:1]

    dh = _makeHandle(data_dir, str(tmp_path), True)
    observations = dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False)
    paired_id = observations[0].id

    dh.observations_db.addPairedObservations([paired_id], [datetime2JD(DT_RANGE[0])])
    assert paired_id not in [obs.id for obs in dh.loadUnpairedObservations(processing_list, \
        dt_range=DT_RANGE, verbose=False)]

    dh.observations_db.unpairObs([paired_id])
    assert paired_id in [obs.id for obs in dh.loadUnpairedObservations(processing_list, \
        dt_range=DT_RANGE, verbose=False)]

    _close(dh)



def testMissingFolderIsSkipped(tmp_path):
    """ A night folder removed from the disk, or a file in place of a folder, gives no observations. """

    data_dir = _copyData(tmp_path)
    night_dt = DT_RANGE[0]
    processing_list = [['CA0001', os.path.join('CA0001', 'CA0001_20260712_120000_000000_detected'), \
        os.path.join(data_dir, 'CA0001', 'CA0001_20260712_120000_000000_detected'), night_dt], \
        ['CA0001', os.path.join('CA0001', 'notes.txt'), os.path.join(data_dir, 'CA0001', 'notes.txt'), \
        night_dt]]
    os.makedirs(os.path.join(data_dir, 'CA0001'))
    open(os.path.join(data_dir, 'CA0001', 'notes.txt'), 'w').close()

    for cache in [False, True]:
        dh = _makeHandle(data_dir, str(tmp_path), cache)
        assert dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False) == []
        _close(dh)



def testCacheOfAnotherVersionIsMadeAgainAndOldNightsArePurged(tmp_path):
    """ A cache of another table version is emptied, and the nights older than the given time are removed.
    """

    data_dir = _copyData(tmp_path)
    processing_list = _processingList(data_dir)

    dh = _makeHandle(data_dir, str(tmp_path), True)
    dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False)
    n_nights = dh.ingest_db.dbhandle.execute('select count(*) from nights').fetchone()[0]
    assert n_nights == len(processing_list)

    # Remove the nights which begin before the latest one
    latest_jd = max(datetime2JD(entry[3]) for entry in processing_list)
    dh.ingest_db.purgeOlderThan(latest_jd)
    rows = dh.ingest_db.dbhandle.execute('select night_jd from nights').fetchall()
    assert all(row[0] >= latest_jd for row in rows)
    n_obs = dh.ingest_db.dbhandle.execute('select count(*) from observations where folder not in ' \
        '(select folder from nights)').fetchone()[0]
    assert n_obs == 0

    # Another version empties the cache
    dh.ingest_db.dbhandle.execute("update meta set value='0' where key='schema_version'")
    dh.ingest_db.dbhandle.commit()
    _close(dh)

    ingest_db = IngestDatabase(str(tmp_path))
    assert ingest_db.dbhandle.execute('select count(*) from nights').fetchone()[0] == 0
    ingest_db.closeIngestDatabase()



def testFailedReadIsRetriedInTheNextPass(tmp_path, monkeypatch):
    """ A night folder whose recalibrated platepars could not be read is read again in the next pass, even
        if its files did not change.
    """

    data_dir = _copyData(tmp_path)
    processing_list = _processingList(data_dir)[:1]

    # The platepars cannot be read in the first pass
    load_orig = ingest.json.load

    def failLoad(*args, **kwargs):
        raise OSError("read error")

    monkeypatch.setattr(ingest.json, 'load', failLoad)
    dh = _makeHandle(data_dir, str(tmp_path), True)
    assert dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False) == []

    # They are read in the next pass
    monkeypatch.setattr(ingest.json, 'load', load_orig)
    dh.ingest_pass_start = time.time() + 1
    assert len(dh.loadUnpairedObservations(processing_list, dt_range=DT_RANGE, verbose=False)) > 0

    _close(dh)
