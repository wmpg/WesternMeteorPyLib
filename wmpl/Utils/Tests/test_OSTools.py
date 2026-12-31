""" Tests of the OS and file system functions. """

from __future__ import print_function, division, absolute_import

import ctypes
import datetime
import gzip
import json
import logging
import logging.handlers
import multiprocessing
import ntpath
import os
import posixpath
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from wmpl.Utils.OSTools import dirChangeStamp, lockFile, unlockFile, lockFileProcess, unlockFileProcess, \
    storedPath, localPath, safeCopyOrMove, writeTextAtomic, fileNameTime, ProgressPrinter, cleanOldFiles, \
    gzipFile, gzipNamer, gzipRotator, isDirChecked, isFileChecked, jsonValues, keepSigintHandler, \
    exitWorkerOnSignal, exitProcess, reportVersion, temporaryPath, urlPath, writeFileAtomic, replaceDir, \
    LogStream, initRotatingLog, stopProcess, restoreReplacedDirs, renameNoReplace, startIndependentProcess, \
    oneThreadPerProcess, threadpoolctl



def testLockFileIsExclusive(tmp_path):
    """ A lock taken with lockFile cannot be taken again until it is released. """

    lock_path = os.path.join(str(tmp_path), '.test.lock')

    locked, lock_file = lockFile(lock_path)
    assert locked

    # A second open of the lock file does not get the lock
    locked_again, other_file = lockFile(lock_path)
    assert not locked_again
    assert other_file is None

    # The lock can be taken again once released
    unlockFile(lock_file)
    locked_again, other_file = lockFile(lock_path)
    assert locked_again
    unlockFile(other_file)



def testLockFileWaitsForTheLock(tmp_path):
    """ A lock taken with waiting is given as soon as the other holder releases it. """

    lock_path = os.path.join(str(tmp_path), '.test.lock')
    locked, lock_file = lockFile(lock_path)
    assert locked

    # Release the lock after a short time from another thread
    timer = threading.Timer(0.3, unlockFile, args=[lock_file])
    timer.start()

    t_start = time.time()
    locked_again, other_file = lockFile(lock_path, wait=True)
    timer.join()

    assert locked_again
    assert time.time() - t_start >= 0.2
    unlockFile(other_file)



def testLockFileProcessWaitsForTheLock(tmp_path):
    """ A process lock held by another process is refused without waiting, and given as soon as the other
        process ends when waiting.
    """

    from wmpl.Utils.Tests.LockTestHelpers import holdLock

    lock_path = os.path.join(str(tmp_path), '.test.lock')
    holder = holdLock(lock_path, 2.0)

    # Without waiting, or waiting too briefly, the lock is not given
    locked, lock_file = lockFileProcess(lock_path)
    assert not locked
    assert lock_file is None
    locked, lock_file = lockFileProcess(lock_path, timeout=0.5)
    assert not locked

    # Waiting long enough gives the lock once the holder exits
    t_start = time.time()
    locked, lock_file = lockFileProcess(lock_path, timeout=30.0)
    assert locked
    assert time.time() - t_start < 25.0
    unlockFileProcess(lock_file)
    holder.wait()



@pytest.mark.skipif(not hasattr(os, 'fork'), reason="needs fork")
def testLockFileProcessIsReleasedWhenTheOwnerExitsBeforeItsWorkers(tmp_path):
    """ A process lock is released when its owner ends, even if a worker forked by the owner still runs. """

    from wmpl.Utils.Tests.LockTestHelpers import holdLock

    lock_path = os.path.join(str(tmp_path), '.test.lock')

    # The owner forks a worker which runs 10 s longer than the owner holds the lock
    holder = holdLock(lock_path, 0.5, fork_worker=True)
    holder.wait()

    locked, lock_file = lockFileProcess(lock_path, timeout=5.0)
    assert locked
    unlockFileProcess(lock_file)



def testStoredPathsHaveForwardSlashesAndGiveTheLocalPath(tmp_path):
    """ A stored path has forward slashes whichever system the path comes from, and turns back into the
        local path of the file under a root.
    """

    parts = ['trajectories', '2026', '202612', '20261211', '20261211_005740_trajectory.pickle']
    stored = posixpath.join(*parts)

    assert storedPath(os.path.join(*parts)) == stored
    assert storedPath(ntpath.join(*parts)) == stored
    assert storedPath(stored) == stored
    assert storedPath("") == ""
    assert storedPath(None) is None

    # The stored path gives the local path under the root
    root = str(tmp_path)
    assert localPath(root, stored) == os.path.join(root, *parts)
    assert localPath(root, "") == os.path.join(root, "")



def testIsDirCheckedTellsAMissingPathFromOneWhichCannotBeChecked(tmp_path, monkeypatch):
    """ A directory gives True, a missing path or a file gives False, and a path which cannot be checked gives
        None, where os.path.isdir would give False.
    """

    dir_path = os.path.join(str(tmp_path), 'dir')
    os.makedirs(dir_path)
    file_path = os.path.join(str(tmp_path), 'file.txt')
    open(file_path, 'w').close()

    assert isDirChecked(dir_path) is True
    assert isDirChecked(file_path) is False
    assert isDirChecked(os.path.join(str(tmp_path), 'missing')) is False
    assert isDirChecked(os.path.join(file_path, 'below_a_file')) is False

    real_stat = os.stat

    def stat(path, *args, **kwargs):
        if str(path) == dir_path:
            raise PermissionError(13, 'Permission denied', path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', stat)
    assert isDirChecked(dir_path) is None
    assert os.path.isdir(dir_path) is False



def testIsFileCheckedTellsAMissingPathFromOneWhichCannotBeChecked(tmp_path, monkeypatch):
    """ A file gives True, a missing path or a directory gives False, and a path which cannot be checked gives
        None, where os.path.isfile would give False.
    """

    file_path = os.path.join(str(tmp_path), 'file.txt')
    open(file_path, 'w').close()

    assert isFileChecked(file_path) is True
    assert isFileChecked(str(tmp_path)) is False
    assert isFileChecked(os.path.join(str(tmp_path), 'missing')) is False
    assert isFileChecked(os.path.join(file_path, 'below_a_file')) is False

    stat_orig = os.stat

    def stat(path, *args, **kwargs):
        if str(path) == file_path:
            raise OSError(5, 'Input/output error', path)
        return stat_orig(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', stat)
    assert isFileChecked(file_path) is None
    assert os.path.isfile(file_path) is False



@pytest.mark.skipif(os.name == 'nt', reason="No directory stamp on Windows")
def testDirChangeStampChangesWhenTheTimeIsSetBack(tmp_path):
    """ The stamp of a directory changes when a directory is added, even if its time is set back. """

    dir_path = str(tmp_path)
    os.utime(dir_path, ns=(1000000000, 1000000000))
    stamp = dirChangeStamp(dir_path)
    assert dirChangeStamp(dir_path) == stamp

    # Add a directory and set the time back
    os.makedirs(os.path.join(dir_path, 'night'))
    os.utime(dir_path, ns=(1000000000, 1000000000))
    assert dirChangeStamp(dir_path) != stamp



def testDirChangeStampIsNotGivenOnWindows(tmp_path, monkeypatch):
    """ No stamp is given on Windows, where the status change time is the creation time. """

    monkeypatch.setattr(os, 'name', 'nt')
    assert dirChangeStamp(str(tmp_path)) is None



def testSafeCopyLeavesNoPartialFile(tmp_path, monkeypatch):
    """ A failed copy leaves neither the target nor a temporary file in the target folder. """

    src_dir = os.path.join(str(tmp_path), 'src')
    targ_dir = os.path.join(str(tmp_path), 'targ')
    os.makedirs(src_dir)
    with open(os.path.join(src_dir, 'a.pickle'), 'wb') as f:
        f.write(b'data')

    # Fail after the temporary copy is written
    def _failReplace(src, dst):
        raise OSError('no space left on device')

    monkeypatch.setattr(os, 'replace', _failReplace)

    assert not safeCopyOrMove('a.pickle', src_dir, targ_dir, move=True)
    assert os.listdir(targ_dir) == []
    assert os.path.isfile(os.path.join(src_dir, 'a.pickle'))



def testSafeCopyKeepsTheTemporaryNameShort(tmp_path, monkeypatch):
    """ The temporary copy has a short name whatever the length of the source name, so a long name does not
        go over the path limit of Windows systems without long paths.
    """

    import shutil

    src_dir = os.path.join(str(tmp_path), 'src')
    targ_dir = os.path.join(str(tmp_path), 'targ')
    os.makedirs(src_dir)
    long_name = 'x'*150 + '.pickle'
    with open(os.path.join(src_dir, long_name), 'wb') as f:
        f.write(b'data')

    copied_to = []
    real_copy = shutil.copyfile

    def recordCopy(src, dst):
        copied_to.append(dst)
        return real_copy(src, dst)

    monkeypatch.setattr(shutil, 'copyfile', recordCopy)

    assert safeCopyOrMove(long_name, src_dir, targ_dir)
    assert len(os.path.basename(copied_to[0])) <= 30
    assert os.listdir(targ_dir) == [long_name]



def testWriteTextAtomicKeepsTheOldFileOnFailure(tmp_path, monkeypatch):
    """ An interrupted atomic write leaves the old content of the file in place. """

    file_path = os.path.join(str(tmp_path), 'receipts.txt')
    writeTextAtomic(file_path, 'a\nb\n')
    assert open(file_path).read() == 'a\nb\n'

    # Fail at the replacement of the file
    def _failReplace(src, dst):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, 'replace', _failReplace)
    try:
        writeTextAtomic(file_path, 'c\n')
    except KeyboardInterrupt:
        pass

    assert open(file_path).read() == 'a\nb\n'



def testFileNameTime():
    """ The time at the start of a file name is read as UTC, and a name without a time gives None. """

    assert fileNameTime('20261202_085738.710_US_trajectory.pickle') == 1796201858.0
    assert fileNameTime('20261202_085738_123456_CA_HR_abc_c.pickle') == 1796201858.0
    assert fileNameTime('other_trajectory.pickle') is None
    assert fileNameTime('2026') is None



class FakeStream(object):
    def __init__(self, is_terminal):
        """ Text stream which records what is written to it.

        Arguments:
            is_terminal: [bool] Whether the stream reports itself as a terminal.
        """

        self.is_terminal = is_terminal
        self.text = ""



    def isatty(self):
        """ Report whether the stream is a terminal. """

        return self.is_terminal



    def write(self, text):
        """ Record the written text. """

        self.text += text



    def flush(self):
        """ Do nothing, as nothing is buffered. """

        pass



def testProgressPrinterRewritesOneLineInATerminal():
    """ In a terminal the progress rewrites one line, which is ended when the loop finishes. """

    stream = FakeStream(True)
    progress = ProgressPrinter("Scanning", total=4, unit="stations", stream=stream)

    # Pretend the interval passed before each update
    for i in range(4):
        progress.last_print -= progress.interval
        progress.update(detail="ST{:d}".format(i))
    progress.finish()

    lines = stream.text.split("\r")
    assert stream.text.endswith("\n")
    assert stream.text.count("\n") == 1
    assert lines[1].startswith("Scanning: 1/4 stations (25%)")
    assert "ST0" in lines[1]
    assert lines[-1].startswith("Scanning: 4/4 stations (100%)")



def testProgressPrinterPrintsLinesWhenNotATerminal():
    """ Outside a terminal the progress is printed as separate lines, at most once per interval. """

    stream = FakeStream(False)
    progress = ProgressPrinter("Purging", total=None, unit="files", stream=stream)
    assert progress.interval == 60.0

    # Only the update after the interval passed prints
    progress.update()
    progress.last_print -= progress.interval
    progress.update()
    progress.update()
    progress.finish()

    assert stream.text.count("\n") == 1
    assert "\r" not in stream.text
    assert stream.text.startswith("Purging: 2 files, ")



def writeFileWithAge(file_path, text, age_days, time_now):
    """ Write a text file and set its modification time to the given age.

    Arguments:
        file_path: [str] Path to the file.
        text: [str] Content of the file.
        age_days: [float] Age of the file (days).
        time_now: [float] Unix time the age is counted from.
    """

    with open(file_path, 'w') as f:
        f.write(text)

    file_time = time_now - age_days*86400
    os.utime(file_path, (file_time, file_time))



def waitForFile(file_path, timeout=10.0):
    """ Wait until a file exists.

    Arguments:
        file_path: [str] Path to the file.

    Keyword arguments:
        timeout: [float] Longest time to wait (s). 10 by default.

    Return:
        [bool] True if the file exists.
    """

    time_end = time.time() + timeout
    while (not os.path.exists(file_path)) and (time.time() < time_end):
        time.sleep(0.05)

    return os.path.exists(file_path)



def testGzipFileCompressesAndKeepsTheModificationTime(tmp_path):
    """ The compressed file has the same content and modification time, and the original is removed. """

    time_now = time.time()
    file_path = os.path.join(str(tmp_path), "correlate_rms_x.log.2026-12-10")
    writeFileWithAge(file_path, "line\n"*1000, 3, time_now)

    assert gzipFile(file_path)

    assert not os.path.exists(file_path)
    with gzip.open(file_path + ".gz", 'rt') as f:
        assert f.read() == "line\n"*1000
    assert abs(os.stat(file_path + ".gz").st_mtime - (time_now - 3*86400)) < 1
    assert os.listdir(str(tmp_path)) == ["correlate_rms_x.log.2026-12-10.gz"]

    # A file which does not exist is not compressed
    assert not gzipFile(os.path.join(str(tmp_path), "missing.log"))



def testCleanOldFilesDeletesOldAndListsRotatedLogs(tmp_path):
    """ Logs older than the limit are deleted, recent rotated logs older than a day are listed for
        compression, and files written in the last day are not touched.
    """

    dir_path = str(tmp_path)
    time_now = time.time()
    ages = {
        "correlate_rms_a.log": 10,
        "correlate_rms_a.log.2026-12-01.gz": 9,
        "correlate_rms_b.log.2026-12-02": 8,
        "correlate_rms_b.log.2026-12-10": 3,
        "correlate_rms_b.log.2026-12-11.gz": 2,
        "correlate_rms_c.log.2026-12-13": 0.5,
        "correlate_rms_c.log": 0.1,
        "other.log": 30,
        }
    for name, age in ages.items():
        writeFileWithAge(os.path.join(dir_path, name), "x"*100, age, time_now)

    n_deleted, bytes_freed, compress_list = cleanOldFiles(dir_path, "correlate_rms_*.log*", 7, \
        compress_pattern="correlate_rms_*.log.????-??-??", time_now=time_now)

    assert n_deleted == 3
    assert bytes_freed == 300
    assert compress_list == [os.path.join(dir_path, "correlate_rms_b.log.2026-12-10")]
    assert sorted(os.listdir(dir_path)) == ["correlate_rms_b.log.2026-12-10", \
        "correlate_rms_b.log.2026-12-11.gz", "correlate_rms_c.log", "correlate_rms_c.log.2026-12-13", \
        "other.log"]



def testRotatedLogIsCompressed(tmp_path):
    """ A log handler with gzipNamer and gzipRotator writes every rotated log compressed, named after its
        day.
    """

    log_path = os.path.join(str(tmp_path), "correlate_rms_x.log")
    handler = logging.handlers.TimedRotatingFileHandler(log_path, when="midnight")
    handler.namer = gzipNamer
    handler.rotator = gzipRotator

    logger = logging.getLogger("test_gzip_rotator")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)

    try:
        for day in range(1, 4):
            logger.info("day {:d}".format(day))

            # Roll over as at the midnight after the given day, whose date names the rotated file
            handler.rolloverAt = datetime.datetime(2026, 12, day + 1).timestamp()
            handler.doRollover()
            assert waitForFile("{:s}.2026-12-0{:d}.gz".format(log_path, day))

    finally:
        logger.removeHandler(handler)
        handler.close()

    # Wait until the last compression removed its plain file
    time_end = time.time() + 10
    while (len(os.listdir(str(tmp_path))) > 4) and (time.time() < time_end):
        time.sleep(0.05)

    assert sorted(os.listdir(str(tmp_path))) == ["correlate_rms_x.log", "correlate_rms_x.log.2026-12-01.gz", \
        "correlate_rms_x.log.2026-12-02.gz", "correlate_rms_x.log.2026-12-03.gz"]
    with gzip.open(os.path.join(str(tmp_path), "correlate_rms_x.log.2026-12-03.gz"), 'rt') as f:
        assert f.read() == "day 3\n"




def testWriteFileAtomicReplacesTheFile(tmp_path):
    """ The file is written, replaced on a second write, and no temporary file is left behind. """

    file_path = str(tmp_path/"summary.txt")

    writeFileAtomic(file_path, "first\n")
    writeFileAtomic(file_path, "second\n")

    with open(file_path) as f:
        assert f.read() == "second\n"

    assert not os.path.exists(temporaryPath(file_path))
    assert os.listdir(str(tmp_path)) == ["summary.txt"]



def testJsonValuesOfNumpyScalars():
    """ The numpy scalars of a nested structure become Python values, which JSON can write. """

    values = jsonValues({'a': np.float64(1.5), 'b': [np.int32(2), (np.bool_(True), None)], 'c': "text"})

    assert values == {'a': 1.5, 'b': [2, [True, None]], 'c': "text"}
    assert type(values['a']) is float and type(values['b'][0]) is int and type(values['b'][1][0]) is bool
    assert json.loads(json.dumps(values)) == values



def testReportVersionFromTheFooter(tmp_path):
    """ The commit of WMPL is read from the footer of a report, and is unknown without one or without the
        report.
    """

    report_path = str(tmp_path/"report.txt")
    writeFileAtomic(report_path, "Report\nWMPL version commit: 0123456789abcdef\nWMPL version date: x\n")
    assert reportVersion(report_path) == "01234567"

    writeFileAtomic(report_path, "Report\n")
    assert reportVersion(report_path) == "unknown"
    assert reportVersion(str(tmp_path/"none.txt")) == "unknown"



def testUrlPathEncodesTheLink():
    """ A path is encoded as a URL, keeping its separators, so a folder with '#' or a space is linked
        right.
    """

    assert urlPath("a dir#2/report.txt") == "a%20dir%232/report.txt"
    assert urlPath(os.path.join("2024", "report.txt")) == "2024/report.txt"



def testReplaceDirReplacesTheFolder(tmp_path):
    """ A folder moved into place replaces the old one with all its files, and nothing is left of the old
        one.
    """

    work_dir = str(tmp_path/"work"/"obj")
    dst_dir = str(tmp_path/"tree"/"2026"/"obj")

    os.makedirs(work_dir)
    writeFileAtomic(os.path.join(work_dir, "old.txt"), "old\n")
    replaceDir(work_dir, dst_dir)
    assert os.listdir(dst_dir) == ["old.txt"]
    assert not os.path.exists(work_dir)

    os.makedirs(work_dir)
    writeFileAtomic(os.path.join(work_dir, "new.txt"), "new\n")
    replaceDir(work_dir, dst_dir)
    assert os.listdir(dst_dir) == ["new.txt"]
    assert os.listdir(str(tmp_path/"work")) == []



def testLogStreamLogsCompleteLines():
    """ The printed text goes to the logger line by line, and the last incomplete line when flushed. """

    records = []

    class _ListHandler(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("test_log_stream")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = _ListHandler()
    logger.addHandler(handler)

    try:
        stream = LogStream(logger)
        stream.write("Fitting the drag")
        stream.write(" models...\n\nDone in 1.0 s\nlast")
        assert records == ["Fitting the drag models...", "Done in 1.0 s"]

        stream.flush()
        assert records[-1] == "last"

    finally:
        logger.removeHandler(handler)



def testInitRotatingLogDeletesOldLogsOfItsPrefix(tmp_path):
    """ The rotating log is written to a new file, and the logs of the same prefix older than the given age
        are deleted, while those of other prefixes are kept.
    """

    log_dir = str(tmp_path)
    old_time = time.time() - 10*86400
    for file_name in ["geo_20261201_000000.log", "correlate_rms_20261201_000000.log"]:
        writeFileAtomic(os.path.join(log_dir, file_name), "old\n")
        os.utime(os.path.join(log_dir, file_name), (old_time, old_time))

    logger = logging.getLogger("test_init_rotating_log")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    try:
        log_file = initRotatingLog(logger, log_dir, "geo", 7)
        logger.info("started")

    finally:
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)

    with open(log_file) as f:
        assert "started" in f.read()

    assert sorted(os.listdir(log_dir)) == sorted(["correlate_rms_20261201_000000.log", \
        os.path.basename(log_file)])



def testStopProcessStopsTheProcess():
    """ A running process is stopped. """

    proc = multiprocessing.get_context('spawn').Process(target=time.sleep, args=(60.0, ))
    proc.start()

    stopProcess(proc, timeout=10.0)
    assert not proc.is_alive()



def testIndependentProcessGoesOnAfterItsParent(tmp_path):
    """ A process goes on when the program which started it has ended, and its output is added to a file. """

    output_path = str(tmp_path/"output.txt")
    writeTextAtomic(output_path, "earlier\n")

    # Write the last line after the program has ended
    child_code = "import os, time; print(os.environ['TEXT'], flush=True); time.sleep(2.0); print('end')"
    code = "import sys; from wmpl.Utils.OSTools import startIndependentProcess; " \
        "startIndependentProcess([sys.executable, '-c', {!r}], {!r}, env={{'TEXT': 'beginning'}})".format( \
        child_code, output_path)
    subprocess.run([sys.executable, '-W', 'ignore', '-c', code], check=True, timeout=60.0)

    with open(output_path) as f:
        assert "end" not in f.read()

    # Wait for the last line
    time_start = time.time()
    while time.time() - time_start < 20.0:
        with open(output_path) as f:
            lines = f.read().split()
        if lines[-1] == "end":
            break
        time.sleep(0.1)

    assert lines == ["earlier", "beginning", "end"]



@pytest.mark.skipif(sys.platform == 'win32', reason="Windows has no process groups with sessions")
def testIndependentProcessHasItsOwnSession(tmp_path):
    """ A process is not in the group of the program which started it, so it does not receive its CTRL-C. """

    proc = startIndependentProcess([sys.executable, '-c', "import time; time.sleep(60)"], \
        str(tmp_path/"output.txt"))

    assert os.getsid(proc.pid) == proc.pid != os.getsid(0)

    proc.kill()
    proc.wait(timeout=10.0)



@pytest.mark.skipif(sys.platform == 'win32', reason="SIGINT cannot be sent to the own process on Windows")
def testKeepSigintHandlerRestoresTheHandlerReplacedByACLibrary():
    """ A C library which ignores SIGINT inside the block does not stop CTRL-C from raising
        KeyboardInterrupt after it.
    """

    # Ignore SIGINT at the level of the C library, as REBOUND replaces the handler, bypassing Python
    libc = ctypes.CDLL(None)
    libc.signal.restype = ctypes.c_void_p
    libc.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
    with keepSigintHandler():
        libc.signal(signal.SIGINT, 1)

    with pytest.raises(KeyboardInterrupt):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(2.0)



def testReplaceDirPutsTheOldFolderBack(tmp_path, monkeypatch):
    """ If the new folder cannot take the place of the old one, the old one is put back, and an old folder
        left out of place by an interruption is put back by restoreReplacedDirs().
    """

    work_dir = str(tmp_path/"work")
    src_dir = os.path.join(work_dir, "obj")
    dst_dir = str(tmp_path/"tree"/"obj")
    os.makedirs(dst_dir)
    writeFileAtomic(os.path.join(dst_dir, "old.txt"), "old\n")
    os.makedirs(src_dir)
    writeFileAtomic(os.path.join(src_dir, "new.txt"), "new\n")

    # The rename of the new folder fails
    rename = os.rename

    def _rename(src, dst):
        if src == src_dir:
            raise OSError("the disk is full")
        rename(src, dst)

    monkeypatch.setattr(os, 'rename', _rename)
    with pytest.raises(OSError):
        replaceDir(src_dir, dst_dir)
    monkeypatch.setattr(os, 'rename', rename)

    assert os.listdir(dst_dir) == ["old.txt"]
    assert sorted(os.listdir(work_dir)) == ["obj"]

    # An interruption between the two renames, as replaceDir() leaves it
    old_dir = src_dir + ".old"
    writeFileAtomic(old_dir + ".target", dst_dir)
    os.rename(dst_dir, old_dir)

    restoreReplacedDirs(work_dir)
    assert os.listdir(dst_dir) == ["old.txt"]
    assert sorted(os.listdir(work_dir)) == ["obj"]



def testRenameNoReplaceKeepsAnExistingFile(tmp_path):
    """ A file is renamed if nothing is at the new path, and otherwise both files stay as they are. """

    src_path, dst_path = str(tmp_path/"a.pickle.solving"), str(tmp_path/"a.pickle")
    writeFileAtomic(src_path, "old\n")
    assert renameNoReplace(src_path, dst_path)
    assert os.listdir(str(tmp_path)) == ["a.pickle"]

    writeFileAtomic(src_path, "older\n")
    assert not renameNoReplace(src_path, dst_path)
    with open(dst_path) as f:
        assert f.read() == "old\n"
    assert os.path.isfile(src_path)



def _workerWithInheritedHandler(main_pid, marker_path, ready_path):
    """ Install a signal handler as the main process does, which writes a marker file if it runs past the
        check for a worker process, then wait for the signal.

    Arguments:
        main_pid: [int] Process ID of the main process.
        marker_path: [str] Path of the marker file written by the rest of the handler.
        ready_path: [str] Path of the file which tells that the handler is installed.
    """

    def handler(sig, frame):
        exitWorkerOnSignal(sig, main_pid)
        with open(marker_path, 'w') as f:
            f.write("handler ran in the worker")

    signal.signal(signal.SIGTERM, handler)
    open(ready_path, 'w').close()
    time.sleep(60)



@pytest.mark.skipif(sys.platform == 'win32', reason="Worker processes are not forked on Windows")
def testExitWorkerOnSignalEndsTheWorkerOnly(tmp_path):
    """ A worker process stopped with a termination signal exits as without a handler, without running the
        rest of the handler inherited from the main process, while the main process returns False.
    """

    import multiprocessing

    marker_path = str(tmp_path/"marker.txt")
    ready_path = str(tmp_path/"ready.txt")

    # The main process is not stopped by the check
    assert exitWorkerOnSignal(signal.SIGTERM, os.getpid()) is False

    # Start a forked worker with the handler and stop it as a pool does
    proc = multiprocessing.get_context('fork').Process(target=_workerWithInheritedHandler, \
        args=(os.getpid(), marker_path, ready_path))
    proc.start()
    time_end = time.time() + 30
    while (not os.path.isfile(ready_path)) and (time.time() < time_end):
        time.sleep(0.05)
    proc.terminate()
    proc.join(timeout=30)

    assert proc.exitcode == -signal.SIGTERM
    assert not os.path.isfile(marker_path)



def _runUntilStopped(state):
    """ Run until CTRL-C, which is handled as in the correlator.

    Arguments:
        state: [str] What the process does when it is stopped: 'pool' if some workers of a pool are waiting,
            'replace' if the pool also has the time to replace its stopped workers, or 'fork' if the workers
            are started.
    """

    main_pid = os.getpid()

    def handler(sig, frame):
        exitWorkerOnSignal(sig, main_pid)
        signal.signal(sig, signal.SIG_IGN)
        exitProcess()

    signal.signal(signal.SIGINT, handler)

    # Send the signal as soon as the first worker is started
    if state == 'fork':
        print('started', flush=True)
        os.register_at_fork(after_in_parent=lambda: os.kill(main_pid, signal.SIGINT))

    # Make the exit slow
    if state == 'replace':
        logging.shutdown = lambda: time.sleep(1.0)

    # Keep only one of the workers busy, which ignore CTRL-C as in domainParallelizer()
    with multiprocessing.get_context('fork').Pool(4, initializer=signal.signal, \
        initargs=(signal.SIGINT, signal.SIG_IGN)) as pool:

        pool.map(abs, range(4))
        print('started', flush=True)
        pool.map(time.sleep, [60])



@pytest.mark.skipif(sys.platform == 'win32', reason="Worker processes are not forked on Windows")
@pytest.mark.parametrize('state', ['pool', 'replace', 'fork'])
def testExitProcess(state):
    """ A process and all its workers exit after CTRL-C, which a terminal sends to all of them. """

    command = "from wmpl.Utils.Tests.test_OSTools import _runUntilStopped; _runUntilStopped('{:s}')"
    proc = subprocess.Popen([sys.executable, '-c', command.format(state)], stdout=subprocess.PIPE, \
        start_new_session=True, universal_newlines=True)

    try:
        while proc.stdout.readline().strip() != 'started':
            assert proc.poll() is None

        # Stop the process while the pool computes
        if state != 'fork':
            time.sleep(0.5)
            os.killpg(proc.pid, signal.SIGINT)

        # The output is closed when the last worker exits
        output, _ = proc.communicate(timeout=20)
        assert output == ""
        assert proc.returncode == 0

    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        proc.stdout.close()



def _numberOfThreads(_):
    """ Largest number of threads of the numerical libraries in this process. """

    np.ones((2, 2)).dot(np.ones((2, 2)))
    return max([library['num_threads'] for library in threadpoolctl.threadpool_info()])



@pytest.mark.skipif(threadpoolctl is None, reason="The threads are counted with threadpoolctl")
@pytest.mark.parametrize('method', multiprocessing.get_all_start_methods())
def testOneThreadPerProcess(method):
    """ The processes started in the block use one thread each, and the number of threads of this process is
        the same as before when the block ends.
    """

    n_threads, environment = _numberOfThreads(None), dict(os.environ)

    with oneThreadPerProcess():
        assert _numberOfThreads(None) == 1
        pool = multiprocessing.get_context(method).Pool(2)

    try:
        assert pool.map(_numberOfThreads, range(2)) == [1, 1]
    finally:
        pool.terminate()

    assert _numberOfThreads(None) == n_threads
    assert dict(os.environ) == environment



def testOneThreadPerProcessWithoutThreadpoolctl(monkeypatch):
    """ Without threadpoolctl the number of threads is set for the new processes, also if the block fails. """

    monkeypatch.setattr('wmpl.Utils.OSTools.threadpoolctl', None)
    monkeypatch.setenv('OMP_NUM_THREADS', '3')
    monkeypatch.delenv('OPENBLAS_NUM_THREADS', raising=False)

    @oneThreadPerProcess()
    def _fail():
        assert os.environ['OMP_NUM_THREADS'] == os.environ['OPENBLAS_NUM_THREADS'] == '1'
        raise ValueError("failed")

    with pytest.raises(ValueError):
        _fail()

    assert os.environ['OMP_NUM_THREADS'] == '3'
    assert 'OPENBLAS_NUM_THREADS' not in os.environ
