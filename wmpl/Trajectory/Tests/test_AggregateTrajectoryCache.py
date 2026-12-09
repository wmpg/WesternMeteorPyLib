""" Tests of the local cache of the trajectories loaded by AggregateAndPlot.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_AggregateTrajectoryCache.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import datetime
import os
import shutil
import sqlite3

import pytest

import wmpl.Trajectory.AggregateAndPlot as aggregate
from wmpl.Trajectory.AggregateAndPlot import TrajectoryCache, finishTrajectoryCache, \
    loadTrajectoryPickles, openTrajectoryCache
from wmpl.Trajectory.Tests.AggregateTestArchive import N_TRAJS, TRAJ_STEP_MIN, QualityParams, \
    solvedTrajectory, summaryLines, writeArchive
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.TrajConversions import jd2Date



def testCacheReadsOnlyNewAndChangedPickles(tmp_path, solvedTrajectory):
    """ Check that the first load reads every pickle, the second takes all from the cache, and a changed
        pickle is read again with its new values.
    """

    archive_dir = str(tmp_path/"trajectories")
    pickle_paths = writeArchive(archive_dir, solvedTrajectory)
    traj_cache = TrajectoryCache(str(tmp_path/"cache.db"))

    # The first load reads all pickles
    traj_list = loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)
    assert len(traj_list) == N_TRAJS
    assert (traj_cache.n_read, traj_cache.n_cached) == (N_TRAJS, 0)

    # The second load takes all of them from the cache
    traj_list = loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)
    assert len(traj_list) == N_TRAJS
    assert (traj_cache.n_read, traj_cache.n_cached) == (N_TRAJS, N_TRAJS)

    # A rewritten pickle is read again and its new end height is used
    changed = copy.deepcopy(solvedTrajectory)
    changed.jdt_ref = solvedTrajectory.jdt_ref + TRAJ_STEP_MIN/1440.0
    changed.traj_id = "test_traj_1"
    changed.rend_ele += 1234.0
    savePickle(changed, *os.path.split(pickle_paths[1]))

    stat = os.stat(pickle_paths[1])
    os.utime(pickle_paths[1], ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))

    traj_list = loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)
    assert (traj_cache.n_read, traj_cache.n_cached) == (N_TRAJS + 1, 2*N_TRAJS - 1)
    end_heights = sorted(traj.rend_ele for traj in traj_list)
    assert end_heights[-1] == pytest.approx(solvedTrajectory.rend_ele + 1234.0)

    traj_cache.close()



def testSummaryIsTheSameWithAndWithoutTheCache(tmp_path, solvedTrajectory):
    """ Check that the summary written from the cached trajectories is identical to the one written from the
        pickle files.
    """

    archive_dir = str(tmp_path/"trajectories")
    writeArchive(archive_dir, solvedTrajectory)
    traj_cache = TrajectoryCache(str(tmp_path/"cache.db"))

    # Fill the cache, then load from it
    loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)
    cached_list = loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)
    assert traj_cache.n_cached == N_TRAJS

    disk_list = loadTrajectoryPickles(archive_dir, QualityParams())

    assert summaryLines(str(tmp_path), cached_list, "cached.txt") \
        == summaryLines(str(tmp_path), disk_list, "disk.txt")

    traj_cache.close()



def testUnreadableCacheFallsBackToThePickles(tmp_path, solvedTrajectory):
    """ Check that the trajectories are read from the pickle files when the cache cannot be queried. """

    archive_dir = str(tmp_path/"trajectories")
    writeArchive(archive_dir, solvedTrajectory)
    traj_cache = TrajectoryCache(str(tmp_path/"cache.db"))
    loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)

    # Make every query of the cache fail
    traj_cache.dbhandle.execute("drop table trajectories")

    traj_list = loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)
    assert len(traj_list) == N_TRAJS
    assert traj_cache.n_read == 2*N_TRAJS

    traj_cache.dbhandle.close()



def testFailingCacheDoesNotStopTheAutoMode(tmp_path, solvedTrajectory):
    """ Check that a cache which cannot be opened, pruned or closed only reports the failure. """

    # A cache file in a folder which is a file cannot be opened
    blocker = tmp_path/"blocker"
    blocker.write_text("")
    assert openTrajectoryCache(str(blocker/"cache.db")) is None

    # A cache whose table is gone cannot be pruned, and the failure is reported
    traj_cache = openTrajectoryCache(str(tmp_path/"cache.db"))
    traj_cache.dbhandle.execute("drop table trajectories")
    finishTrajectoryCache(traj_cache)



def testNewCacheVersionDropsTheCachedTrajectories(tmp_path, solvedTrajectory, monkeypatch):
    """ Check that a cache written with another version of the stripping is emptied when it is opened. """

    archive_dir = str(tmp_path/"trajectories")
    writeArchive(archive_dir, solvedTrajectory)
    cache_path = str(tmp_path/"cache.db")

    traj_cache = TrajectoryCache(cache_path)
    loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)
    traj_cache.close()

    # The same version keeps the trajectories
    traj_cache = TrajectoryCache(cache_path)
    loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)
    assert (traj_cache.n_read, traj_cache.n_cached) == (0, N_TRAJS)
    traj_cache.close()

    # Another version drops them
    monkeypatch.setattr(aggregate, "TRAJ_CACHE_VERSION", aggregate.TRAJ_CACHE_VERSION + 1)
    traj_cache = TrajectoryCache(cache_path)
    with sqlite3.connect(cache_path) as conn:
        assert conn.execute("select count(*) from trajectories").fetchone()[0] == 0

    loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)
    assert (traj_cache.n_read, traj_cache.n_cached) == (N_TRAJS, 0)
    traj_cache.close()



def testPruneKeepsOnlyTheTrajectoriesOfTheCycle(tmp_path, solvedTrajectory):
    """ Check that pruning removes the trajectories outside the time range loaded in the cycle and those whose
        pickle file was removed.
    """

    archive_dir = str(tmp_path/"trajectories")
    pickle_paths = writeArchive(archive_dir, solvedTrajectory)
    cache_path = str(tmp_path/"cache.db")

    # Fill the cache with all trajectories
    traj_cache = TrajectoryCache(cache_path)
    loadTrajectoryPickles(archive_dir, QualityParams(), traj_cache=traj_cache)
    assert traj_cache.pruneUnused() == 0
    traj_cache.close()

    # A cycle which loads only the last two trajectories removes the first one
    first_dt = jd2Date(solvedTrajectory.jdt_ref, dt_obj=True)
    time_beg = first_dt + datetime.timedelta(minutes=TRAJ_STEP_MIN/2)
    time_end = first_dt + datetime.timedelta(days=1)

    traj_cache = TrajectoryCache(cache_path)
    traj_list = loadTrajectoryPickles(archive_dir, QualityParams(), time_beg=time_beg, time_end=time_end, \
        traj_cache=traj_cache)
    assert len(traj_list) == N_TRAJS - 1
    assert traj_cache.pruneUnused() == 1
    traj_cache.close()

    # A removed pickle file is removed from the cache in the next cycle
    shutil.rmtree(os.path.dirname(pickle_paths[-1]))

    traj_cache = TrajectoryCache(cache_path)
    loadTrajectoryPickles(archive_dir, QualityParams(), time_beg=time_beg, time_end=time_end, \
        traj_cache=traj_cache)
    assert traj_cache.pruneUnused() == 1
    traj_cache.close()

    with sqlite3.connect(cache_path) as conn:
        cached_paths = [row[0] for row in conn.execute("select path from trajectories")]

    assert cached_paths == [os.path.abspath(pickle_paths[1])]




if __name__ == "__main__":

    import pytest as pytest_main

    pytest_main.main([__file__, "-v"])
