""" OS and file system functions. """

from __future__ import print_function, absolute_import, division

import contextlib
import datetime
import gc
import glob
import gzip
import html
import logging
import logging.handlers
import multiprocessing
import os
import pathlib
import signal
import sys
import errno
import threading
import time
import uuid
import shutil
import stat
import subprocess
import urllib.parse

import numpy as np

# Changes the number of threads of a running process, installed together with nautilus
try:
    import threadpoolctl
except ImportError:
    threadpoolctl = None


# not used here but required to force-load Cartopy before basemap. Otherwise
# loadBaseMap() crashes on Windows 10
try:
    import cartopy.io.img_tiles as cimgt 
except:
    pass



def safeCopyOrMove(src_name, src_path, targ_path, targ_name=None, move=False):
    """ Safely copy or move a file between locations using a temporary name so another solver instance
        does not read a partially copied file.
    """

    os.makedirs(targ_path, exist_ok=True)
    full_src_name = os.path.join(src_path, src_name)
    if not os.path.isfile(full_src_name):
        return False
    full_targ_name = os.path.join(targ_path, targ_name) if targ_name else os.path.join(targ_path, src_name)
    # Keep the temporary name short, as a long source name with a long suffix can go over the 260 character
    #   path limit of Windows systems without long paths
    tmp_name = os.path.join(targ_path, '.{}.tmp'.format(uuid.uuid4().hex[:16]))
    try:
        shutil.copyfile(full_src_name, tmp_name)

        # Replace the destination atomically, so readers never see it missing
        os.replace(tmp_name, full_targ_name)
        if move:
            os.remove(full_src_name)
        return True
    except Exception:

        # Remove a partial copy
        if os.path.isfile(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass

        return False



def writeTextAtomic(file_path, text):
    """ Write a text file through a temporary file which then replaces it, so an interruption never leaves
        the file truncated.

    Arguments:
        file_path: [str] Path to the file.
        text: [str] Text to write.
    """

    tmp_path = file_path + '.tmp'
    with open(tmp_path, 'w') as f:
        f.write(text)
    os.replace(tmp_path, file_path)



def storedPath(path):
    """ Path in the form kept in the correlator databases and exchanged between nodes, with forward slashes on
        every system. The path may come from a node on another system, so both separators are accepted.

    Arguments:
        path: [str] Path with either separator.

    Return:
        [str] The path with forward slashes, or the path itself if it is empty or None.
    """

    if not path:
        return path

    return pathlib.PureWindowsPath(path).as_posix()



def localPath(root_path, stored_path):
    """ Local path of a file whose path relative to a root is kept in the stored form, see storedPath().

    Arguments:
        root_path: [str] Local root folder.
        stored_path: [str] Path relative to the root, with forward slashes.

    Return:
        [str] The local path.
    """

    if not stored_path:
        return os.path.join(root_path, stored_path)

    return os.path.join(root_path, str(pathlib.PurePath(stored_path)))



def fileLockModules():
    """ Return the modules used for file locks on this system.

    Return:
        (fcntl, msvcrt): [module or None] The fcntl module on Linux and macOS and the msvcrt module on
            Windows, None for the one which is not available.
    """

    try:
        import fcntl
    except ImportError:
        fcntl = None

    try:
        import msvcrt
    except ImportError:
        msvcrt = None

    return fcntl, msvcrt



def tryFileLock(lock_file, process_only=False, wait=False):
    """ Try to take an exclusive lock on an open file. On Linux and macOS this is a flock(), or a POSIX record
        lock if process_only is True. On Windows the first byte of the file is locked with msvcrt, which is
        released when the file is closed or the process ends, and is not held by worker processes.

    Arguments:
        lock_file: [file] Open file to lock.

    Keyword arguments:
        process_only: [bool] Take a lock which is not inherited by forked worker processes. False by default.
        wait: [bool] Wait until the lock is free if True, otherwise return at once. False by default.

    Return:
        [bool] True if the lock was taken.
    """

    fcntl, msvcrt = fileLockModules()

    if fcntl is not None:

        flags = fcntl.LOCK_EX if wait else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_function = fcntl.lockf if process_only else fcntl.flock

        try:
            lock_function(lock_file.fileno(), flags)
            return True
        except OSError:
            return False

    # Lock the first byte on Windows, trying again until it is free when waiting
    while True:

        try:
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            return True

        except OSError:
            if not wait:
                return False

            time.sleep(0.1)



def releaseFileLock(lock_file, process_only=False):
    """ Release a lock taken with tryFileLock() and close the file.

    Arguments:
        lock_file: [file] Locked file.

    Keyword arguments:
        process_only: [bool] The lock is a process lock. False by default.
    """

    fcntl, msvcrt = fileLockModules()

    try:
        if fcntl is not None:
            if process_only:
                fcntl.lockf(lock_file.fileno(), fcntl.LOCK_UN)
            else:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

        else:
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)

    finally:
        lock_file.close()



def lockFile(lock_path, wait=False):
    """ Take an exclusive lock on a file, so that only one process at a time runs a section of code. The lock
        is released when the returned file is closed or the process ends.

    Arguments:
        lock_path: [str] Path to the lock file, which is created if it does not exist.

    Keyword arguments:
        wait: [bool] Wait until the lock is free if True, otherwise return at once. False by default.

    Return:
        (locked, lock_file):
            - locked: [bool] False if another process holds the lock, True otherwise (also if file locking is
                not available on the system).
            - lock_file: [file] Open lock file to pass to unlockFile(), or None.
    """

    if fileLockModules() == (None, None):
        return True, None

    lock_file = open(lock_path, 'a')
    if not tryFileLock(lock_file, wait=wait):
        lock_file.close()
        return False, None

    return True, lock_file



def unlockFile(lock_file):
    """ Release a lock taken with lockFile().

    Arguments:
        lock_file: [file] Open lock file returned by lockFile(), or None.
    """

    if lock_file is None:
        return

    releaseFileLock(lock_file)



def lockFileProcess(lock_path, timeout=0.0):
    """ Take an exclusive lock on a file which belongs only to this process. Unlike lockFile(), the lock is
        not inherited by forked worker processes, so it is released as soon as this process ends, even if
        its workers still run.

    Arguments:
        lock_path: [str] Path to the lock file, which is created if it does not exist.

    Keyword arguments:
        timeout: [float] Time to wait for the lock (s). 0 by default, which returns at once.

    Return:
        (locked, lock_file):
            - locked: [bool] False if another process held the lock for the whole timeout, True otherwise
                (also if file locking is not available on the system).
            - lock_file: [file] Open lock file to pass to unlockFileProcess(), or None.
    """

    if fileLockModules() == (None, None):
        return True, None

    lock_file = open(lock_path, 'a')
    time_end = time.time() + timeout
    while True:

        if tryFileLock(lock_file, process_only=True):
            return True, lock_file

        # Give up once the timeout has passed
        if time.time() >= time_end:
            lock_file.close()
            return False, None

        time.sleep(0.5)



def unlockFileProcess(lock_file):
    """ Release a lock taken with lockFileProcess().

    Arguments:
        lock_file: [file] Open lock file returned by lockFileProcess(), or None.
    """

    if lock_file is None:
        return

    releaseFileLock(lock_file, process_only=True)



class ProgressPrinter(object):
    def __init__(self, label, total=None, unit="", stream=None):
        """ Print the progress of a long loop to the terminal, so it can be seen that the program is working.
            In a terminal one line is rewritten at most every 2 s, otherwise a line is printed at most every
            60 s. Nothing is written to the log.

        Arguments:
            label: [str] What the loop does, e.g. "Finding unprocessed data".

        Keyword arguments:
            total: [int] Number of items in the loop, or None if not known. None by default.
            unit: [str] Name of the items, e.g. "stations". Empty by default.
            stream: [file] Where to print, sys.stdout if None. None by default.
        """

        self.label = label
        self.total = total
        self.unit = unit
        self.stream = sys.stdout if stream is None else stream

        # Rewrite one line in a terminal, otherwise print a line now and then
        isatty = getattr(self.stream, 'isatty', None)
        self.is_terminal = bool(isatty()) if isatty is not None else False
        self.interval = 2.0 if self.is_terminal else 60.0

        self.count = 0
        self.start_time = time.time()
        self.last_print = self.start_time
        self.printed = False



    def update(self, count=None, detail=""):
        """ Count one more item, or set the count, and print the progress if enough time passed.

        Keyword arguments:
            count: [int] Number of items done, or None to count one more. None by default.
            detail: [str] What is being done now, e.g. the station code. Empty by default.
        """

        self.count = self.count + 1 if count is None else count

        now = time.time()
        if now - self.last_print >= self.interval:
            self.last_print = now
            self.write(detail)



    def write(self, detail=""):
        """ Print the progress now.

        Keyword arguments:
            detail: [str] What is being done now. Empty by default.
        """

        text = "{:s}: {:d}".format(self.label, self.count)
        if self.total:
            text += "/{:d}".format(self.total)
        if self.unit:
            text += " {:s}".format(self.unit)
        if self.total:
            text += " ({:.0f}%)".format(100.0*self.count/self.total)
        text += ", {:.0f} s".format(time.time() - self.start_time)
        if detail:
            text += ", {:s}".format(detail)

        if self.is_terminal:
            self.stream.write("\r" + text[:100].ljust(100))
        else:
            self.stream.write(text + "\n")
        self.stream.flush()
        self.printed = True



    def finish(self):
        """ End the progress line in a terminal, so the next output starts on a new line. """

        if self.printed and self.is_terminal:
            self.write()
            self.stream.write("\n")
            self.stream.flush()



# Git information of the installed WMPL, read once per process by wmplGitInfo()
_WMPL_GIT_INFO = None



def runGit(repo_dir, args, timeout=120):
    """ Run a git command in a repository.

    Arguments:
        repo_dir: [str] Folder in the repository.
        args: [list] Arguments of the git command, e.g. ['rev-parse', 'HEAD'].

    Keyword arguments:
        timeout: [float] Time limit of the command (s). 120 by default.

    Return:
        (returncode, output):
            - returncode: [int] Exit code of git, or None if git could not be run.
            - output: [str] Standard output with the surrounding white space removed.
    """

    try:
        result = subprocess.run(['git', '-C', repo_dir] + list(args), stdout=subprocess.PIPE, \
            stderr=subprocess.PIPE, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None, ""

    return result.returncode, result.stdout.decode('utf-8', 'replace').strip()



def wmplGitInfo():
    """ Return the git information of the installed WMPL, found from the location of the package and not
        from the current working directory.

    Return:
        [dict] With the keys 'commit' (hash, or None), 'branch' (name, or None), 'origin' (URL of the origin
            remote, or None) and 'dirty' (True if tracked files under wmpl/ have uncommitted changes, or None
            if this is not known).
    """

    global _WMPL_GIT_INFO

    if _WMPL_GIT_INFO is None:

        import wmpl

        pkg_dir = os.path.dirname(os.path.abspath(wmpl.__file__))
        info = {'commit': None, 'branch': None, 'origin': None, 'dirty': None}

        code, out = runGit(pkg_dir, ['rev-parse', 'HEAD'])
        if (code == 0) and out:
            info['commit'] = out

            code, out = runGit(pkg_dir, ['rev-parse', '--abbrev-ref', 'HEAD'])
            if code == 0:
                info['branch'] = out

            code, out = runGit(pkg_dir, ['config', '--get', 'remote.origin.url'])
            if code == 0:
                info['origin'] = out

            # Uncommitted changes to the tracked files of the package
            code, out = runGit(pkg_dir, ['status', '--porcelain', '--untracked-files=no', '--', pkg_dir])
            if code == 0:
                info['dirty'] = bool(out)

        _WMPL_GIT_INFO = info

    return dict(_WMPL_GIT_INFO)



def wmplGitCommit():
    """ Return the git commit of the installed WMPL, see wmplGitInfo().

    Return:
        [str] Hash of the commit, or "unknown" if git is not available or WMPL is not in a git repository.
    """

    return wmplGitInfo()['commit'] or "unknown"



def fileNameTime(file_name):
    """ Return the UTC time at the start of a file name.

    Arguments:
        file_name: [str] File name which starts with the time as YYYYMMDD_HHMMSS.

    Return:
        [float] Unix time of the name, or None if the name does not start with a time.
    """

    try:
        dt = datetime.datetime.strptime(file_name[:15], '%Y%m%d_%H%M%S')
    except ValueError:
        return None

    return dt.replace(tzinfo=datetime.timezone.utc).timestamp()



def gzipFile(file_path):
    """ Compress a file with gzip into the same folder and remove the original. The compressed file keeps
        the modification time of the original, and is written under a hidden temporary name first,
        .<name>.gz.part<pid>, so it is never read half written.

    Arguments:
        file_path: [str] Path to the file.

    Return:
        [bool] True if the file was compressed, False if it could not be read or written.
    """

    # Write a hidden temporary file, which a logging handler does not count as a rotated log
    gz_path = file_path + ".gz"
    dir_path, file_name = os.path.split(gz_path)
    tmp_path = os.path.join(dir_path, ".{:s}.part{:d}".format(file_name, os.getpid()))

    try:
        file_stat = os.stat(file_path)
        with open(file_path, 'rb') as f_in, gzip.open(tmp_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out, 1024*1024)

        os.utime(tmp_path, (file_stat.st_atime, file_stat.st_mtime))
        os.replace(tmp_path, gz_path)
        os.remove(file_path)

    except OSError:

        # Leave no partial file behind, e.g. when another process compressed the same file first
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

        return False

    return True



def gzipFiles(file_list):
    """ Compress the given files with gzip one after another, see gzipFile().

    Arguments:
        file_list: [list] Paths to the files.

    Return:
        [int] Number of files which were compressed.
    """

    return sum(1 for file_path in file_list if gzipFile(file_path))



def gzipNamer(file_path):
    """ Name of a rotated log file, for the namer of a logging rotating file handler, used together with
        gzipRotator().

    Arguments:
        file_path: [str] Default name of the rotated file.

    Return:
        [str] The name with the .gz extension added.
    """

    return file_path + ".gz"



def gzipRotator(source, dest):
    """ Rotator of a logging rotating file handler which compresses the rotated file. The file is renamed
        at once and compressed in a background thread, so logging does not wait for the compression.

    Arguments:
        source: [str] Path to the log file which is rotated.
        dest: [str] Path to the rotated file, as given by gzipNamer().
    """

    plain_path = dest[:-len(".gz")] if dest.endswith(".gz") else dest
    os.rename(source, plain_path)

    if plain_path != dest:
        threading.Thread(target=gzipFile, args=(plain_path,), daemon=True).start()



def cleanOldFiles(dir_path, pattern, max_age_days, compress_pattern=None, compress_age_days=1.0, \
    time_now=None):
    """ Delete the files in a folder which are older than the given age, and list the files which should be
        compressed. Only the modification time is used, so a file which is still written to is never
        touched.

    Arguments:
        dir_path: [str] Path to the folder.
        pattern: [str] Glob pattern of the file names to delete when they are too old.
        max_age_days: [float] Files modified longer ago than this are deleted (days).

    Keyword arguments:
        compress_pattern: [str] Glob pattern of the file names to compress, None to compress nothing. None
            by default.
        compress_age_days: [float] Only files modified longer ago than this are listed for compression
            (days). 1 by default.
        time_now: [float] Unix time to compare to, the current time if None. None by default.

    Return:
        (n_deleted, bytes_freed, compress_list):
            - n_deleted: [int] Number of deleted files.
            - bytes_freed: [int] Size of the deleted files (bytes).
            - compress_list: [list] Paths to the files which should be compressed, oldest first.
    """

    if time_now is None:
        time_now = time.time()

    n_deleted = 0
    bytes_freed = 0
    for file_path in glob.glob(os.path.join(dir_path, pattern)):

        try:
            file_stat = os.stat(file_path)
            if time_now - file_stat.st_mtime > max_age_days*86400:
                os.remove(file_path)
                n_deleted += 1
                bytes_freed += file_stat.st_size

        except OSError:
            continue

    compress_list = []
    if compress_pattern is not None:
        for file_path in glob.glob(os.path.join(dir_path, compress_pattern)):

            if file_path.endswith(".gz"):
                continue

            try:
                file_mtime = os.stat(file_path).st_mtime
            except OSError:
                continue

            if time_now - file_mtime > compress_age_days*86400:
                compress_list.append((file_mtime, file_path))

    return n_deleted, bytes_freed, [file_path for _, file_path in sorted(compress_list)]



def isDirChecked(path):
    """ Check whether a path is a directory, telling a path which does not exist from one which cannot be
        checked, e.g. because a parent directory cannot be searched. os.path.isdir() gives False for both.

    Arguments:
        path: [str] Path to check.

    Return:
        [bool or None] True if the path is a directory, False if it does not exist or is not a directory,
            None if it cannot be checked.
    """

    try:
        path_stat = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return None

    return stat.S_ISDIR(path_stat.st_mode)



def isFileChecked(path):
    """ Check whether a path is a regular file, telling a path which does not exist from one which cannot be
        checked, e.g. because of an I/O error on a network disk. os.path.isfile() gives False for both.

    Arguments:
        path: [str] Path to check.

    Return:
        [bool or None] True if the path is a regular file, False if it does not exist or is not a regular
            file, None if it cannot be checked.
    """

    try:
        path_stat = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return None

    return stat.S_ISREG(path_stat.st_mode)



def exitWorkerOnSignal(sig, main_pid):
    """ Make a worker process which received a signal exit as it would without a signal handler. Worker
        processes started with fork inherit the signal handler of the main process, and a pool stops its
        workers with a termination signal, so the handler must do its work only in the main process.

    Arguments:
        sig: [int] Signal number.
        main_pid: [int] Process ID of the main process.

    Return:
        [bool] False in the main process. A worker process does not return.
    """

    if os.getpid() == main_pid:
        return False

    # Restore the default action and send the signal again, which ends the worker
    signal.signal(sig, signal.SIG_DFL)
    os.kill(os.getpid(), sig)

    # Exit in case the signal was blocked
    os._exit(1)



def exitProcess():
    """ Exit at once from a signal handler, together with all worker processes. sys.exit() only raises an
        exception there, which is lost if the signal comes while a process is started, and a pool whose
        workers were stopped by the same signal can wait for them forever.
    """

    # A pool replaces its stopped workers, and the new ones could wait forever for a lock which a stopped
    #   worker had, so let all new processes exit at once
    if hasattr(os, 'register_at_fork'):
        os.register_at_fork(after_in_child=lambda: os._exit(0))

    for worker in multiprocessing.active_children():
        worker.terminate()

    # Write what is still in the buffers, as the normal clean-up at the exit does not run
    logging.shutdown()
    sys.stdout.flush()

    os._exit(0)



def dirChangeStamp(dir_path):
    """ Get a stamp of a directory which changes whenever an entry is added to or removed from it. Copying
        tools such as rsync and cp set the modification time of a directory back to the time of the source,
        so the stamp also holds the status change time and the number of links, which they cannot set back.
        On Windows the status change time is the creation time, so no stamp is given there.

    Arguments:
        dir_path: [str] Path to the directory.

    Return:
        [tuple or None] (modification time, status change time, number of links), the times in ns, or None
            on Windows, where the directory has to be listed to know whether it changed.
    """

    if os.name == 'nt':
        return None

    dir_stat = os.stat(dir_path)

    return dir_stat.st_mtime_ns, dir_stat.st_ctime_ns, dir_stat.st_nlink



def mkdirP(path):
    """ Makes a directory and handles all errors.
    """

    # Try to make a directory
    try:
        os.makedirs(path)

    # If it already exist, do nothing
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            pass

        # Raise all other errors
        else: 
            raise


def temporaryPath(file_path):
    """ Path of a temporary file to write before it replaces the given file. It is a hidden file in the same
        folder with the same extension, named after the process, so two processes never write the same
        temporary file and a pattern matching the file's name does not match it.

    Arguments:
        file_path: [str] Path to the file.

    Return:
        [str] Path to the temporary file.
    """

    dir_path, file_name = os.path.split(file_path)

    return os.path.join(dir_path, ".{:d}.{:s}".format(os.getpid(), file_name))



@contextlib.contextmanager
def keepSigintHandler():
    """ Restore the Python handler of SIGINT (CTRL-C) when the block ends. Some C libraries install their
        own handler and leave it there, e.g. REBOUND during an integration, after which CTRL-C no longer
        raises KeyboardInterrupt. The handler can only be set in the main thread, so the block runs
        without it in other threads.
    """

    # Without a Python handler or outside the main thread the handler cannot be restored
    handler = None
    if threading.current_thread() is threading.main_thread():
        handler = signal.getsignal(signal.SIGINT)

    try:
        yield

    finally:

        # Install the Python handler again, which replaces the one of the C library
        if handler is not None:
            signal.signal(signal.SIGINT, handler)



@contextlib.contextmanager
def oneThreadPerProcess():
    """ Let the numerical libraries use one thread in this process and in the processes started inside of the
        block. By default they use as many threads as there are cores, so many processes which work with small
        matrices at the same time are much slower than with one thread each. It can also be used as a
        decorator of a function.
    """

    # New interpreters take the number of threads from the environment
    thread_vars = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']
    saved_vars = {var: os.environ.get(var) for var in thread_vars}
    for var in thread_vars:
        os.environ[var] = '1'

    # Limit the loaded libraries of this process and of its copies
    thread_limits = contextlib.nullcontext()
    if threadpoolctl is not None:
        thread_limits = threadpoolctl.threadpool_limits(1)

    try:
        with thread_limits:
            yield

    finally:
        for var, value in saved_vars.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value



@contextlib.contextmanager
def pauseGarbageCollector():
    """ Pause the search of Python for unused objects which refer to each other. It takes a large part of the
        time of a function which makes a lot of objects and keeps them. It can be used as a context manager or
        as a decorator.
    """

    was_enabled = gc.isenabled()
    gc.disable()

    try:
        yield

    finally:
        if was_enabled:
            gc.enable()



def writeFileAtomic(file_path, text):
    """ Write a text file through a temporary file in the same folder (see temporaryPath()), which then
        replaces it, so a reader never sees the file half written.

    Arguments:
        file_path: [str] Path to the file.
        text: [str] Contents of the file.
    """

    tmp_path = temporaryPath(file_path)
    with open(tmp_path, 'w') as f:
        f.write(text)

    os.replace(tmp_path, file_path)



def reportVersion(report_path):
    """ The commit of WMPL which wrote a report, from its footer (see Trajectory.reportFooter()).

    Arguments:
        report_path: [str] Path of the report.

    Return:
        [str] The first 8 characters of the commit, or "unknown".
    """

    # A report which is missing or cannot be read has no known version
    try:
        with open(report_path) as f:
            for line in f:
                if line.startswith("WMPL version commit:"):
                    return line.split(":")[1].strip()[:8]

    except (OSError, UnicodeDecodeError):
        return "unknown"

    return "unknown"



def urlPath(path):
    """ A relative path as the link of a page: encoded as a URL, keeping the separators, and escaped for HTML.

    Arguments:
        path: [str] The path.

    Return:
        [str] The link.
    """

    return html.escape(urllib.parse.quote(path.replace(os.sep, "/")))



def jsonValues(obj):
    """ Turn the numpy values of a nested structure of dictionaries, lists and tuples into Python ones, so it
        can be written as JSON.

    Arguments:
        obj: [object] The structure.

    Return:
        [object] The same structure, with tuples as lists.
    """

    if isinstance(obj, dict):
        return {key: jsonValues(value) for key, value in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [jsonValues(value) for value in obj]

    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()

    return obj



def replaceDir(src_dir, dst_dir):
    """ Move a complete folder into place, replacing the folder there, so a reader never sees it half written.
        The old folder is first renamed next to the new one, as <src_dir>.old, and deleted after the new one
        took its place. If the new one cannot be moved into place, the old one is put back. While the old
        one is out of place, the file <src_dir>.old.target holds the path it came from, so
        restoreReplacedDirs() can put it back after an interruption. Both folders must be on the same file
        system.

    Arguments:
        src_dir: [str] Path to the new folder.
        dst_dir: [str] Path the folder is moved to.
    """

    mkdirP(os.path.dirname(dst_dir))

    # Move the old folder out of the way, next to the new one, noting where it came from
    old_dir = None
    if os.path.isdir(dst_dir):
        old_dir = src_dir + ".old"
        if os.path.isdir(old_dir):
            shutil.rmtree(old_dir)

        writeFileAtomic(old_dir + ".target", dst_dir)
        os.rename(dst_dir, old_dir)

    try:
        os.rename(src_dir, dst_dir)

    # Put the old folder back if the new one cannot take its place
    except OSError:
        if old_dir is not None:
            os.rename(old_dir, dst_dir)
            os.remove(old_dir + ".target")

        raise

    if old_dir is not None:
        shutil.rmtree(old_dir, ignore_errors=True)
        os.remove(old_dir + ".target")



def restoreReplacedDirs(dir_path):
    """ Put back the old folders which replaceDir() moved into the given folder and an interruption left
        there, if no new folder took their place.

    Arguments:
        dir_path: [str] The folder of the new folders given to replaceDir().
    """

    if not os.path.isdir(dir_path):
        return

    for file_name in os.listdir(dir_path):
        if not file_name.endswith(".old.target"):
            continue

        marker_path = os.path.join(dir_path, file_name)
        old_dir = marker_path[:-len(".target")]
        with open(marker_path) as f:
            dst_dir = f.read()

        if os.path.isdir(old_dir) and (not os.path.exists(dst_dir)):
            os.rename(old_dir, dst_dir)

        os.remove(marker_path)



def renameNoReplace(src_path, dst_path):
    """ Rename a file, unless a file is already at the new path, in which case nothing changes. The check and
        the rename are one operation (a hard link), so a file written to the new path meanwhile by another
        process is never replaced.

    Arguments:
        src_path: [str] Path to the file.
        dst_path: [str] New path.

    Return:
        [bool] True if the file was renamed, False if a file was already at the new path.
    """

    try:
        os.link(src_path, dst_path)

    except FileExistsError:
        return False

    # Without hard links, check and rename
    except (AttributeError, NotImplementedError, PermissionError):
        if os.path.exists(dst_path):
            return False

        os.replace(src_path, dst_path)
        return True

    os.remove(src_path)

    return True



def stopProcess(proc, timeout=30.0):
    """ Stop a process started with multiprocessing, killing it if it does not stop in time.

    Arguments:
        proc: [Process] The process.

    Keyword arguments:
        timeout: [float] Time to wait for the process to stop (s). 30 by default.
    """

    proc.terminate()
    proc.join(timeout)
    if proc.is_alive():
        proc.kill()
        proc.join()



def startIndependentProcess(args, output_path, env=None):
    """ Start a process which goes on when this program or its terminal is closed, and which does not receive
        CTRL-C from them.

    Arguments:
        args: [list of str] Program and its arguments.
        output_path: [str] Path to the file to which everything printed by the process is added.

    Keyword arguments:
        env: [dict] Environment variables which are different in the process. None by default.

    Return:
        [Popen object] The process.
    """

    # Start a new group of processes, on Windows with a hidden console which is shared with the workers
    options = {'start_new_session': True}
    if sys.platform == 'win32':
        options = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}

    with open(output_path, 'a') as f:
        return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, \
            env=dict(os.environ, **(env or {})), **options)



class LogStream(object):
    def __init__(self, logger, level=logging.INFO):
        """ A file-like object which writes each line given to it to a logger, so the printed progress of a
            function can be redirected into the log with contextlib.redirect_stdout().

        Arguments:
            logger: [Logger] The logger.

        Keyword arguments:
            level: [int] Logging level of the lines. logging.INFO by default.
        """

        self.logger = logger
        self.level = level
        self.buffer = ""



    def write(self, text):
        """ Log every complete line of the text, and keep the rest until it is completed. """

        self.buffer += text
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if line.strip():
                self.logger.log(self.level, line.rstrip())

        return len(text)



    def flush(self):
        """ Log the incomplete line which is left. """

        if self.buffer.strip():
            self.logger.log(self.level, self.buffer.rstrip())

        self.buffer = ""



def logFormatter():
    """ The format of the log lines of the correlator and of the jobs next to it.

    Return:
        [Formatter] The formatter.
    """

    return logging.Formatter(fmt='%(asctime)s-%(levelname)-5s-%(module)-15s:%(lineno)-5d- %(message)s', \
        datefmt='%Y/%m/%d %H:%M:%S')



def initRotatingLog(logger, log_dir, prefix, keep_days):
    """ Log to a file which is rotated at midnight and compressed, and to the terminal, as the correlator
        does. The log files of the prefix older than the given number of days are deleted.

    Arguments:
        logger: [Logger] The logger.
        log_dir: [str] Folder of the log files.
        prefix: [str] Beginning of the names of the log files, which are <prefix>_YYYYMMDD_hhmmss.log.
        keep_days: [float] Age of the log files which are deleted (days).

    Return:
        [str] Path to the log file.
    """

    mkdirP(log_dir)

    log_formatter = logFormatter()

    # Delete the old logs, and compress the rotated ones in the background
    _, _, logs_to_compress = cleanOldFiles(log_dir, "{:s}_*.log*".format(prefix), keep_days, \
        compress_pattern="{:s}_*.log.????-??-??".format(prefix))
    cleanOldFiles(log_dir, ".{:s}_*.gz.part*".format(prefix), 1)
    if logs_to_compress:
        threading.Thread(target=gzipFiles, args=(logs_to_compress,), daemon=True).start()

    def _rotate(source, dest):
        gzipRotator(source, dest)
        cleanOldFiles(log_dir, "{:s}_*.log*".format(prefix), keep_days)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, "{:s}_{:s}.log".format(prefix, timestamp))

    # Rotate the log at midnight and compress the rotated file
    file_handler = logging.handlers.TimedRotatingFileHandler(log_file, when="midnight")
    file_handler.namer = gzipNamer
    file_handler.rotator = _rotate
    file_handler.setFormatter(log_formatter)
    logger.addHandler(file_handler)

    # Print to the terminal, on stderr, so the printed output can be redirected to the log
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(log_formatter)
    logger.addHandler(console_handler)

    return log_file



def walkDirsToDepth(dir_path, depth=-1):
    """ Mimic os.walk, but define the maximum depth. 
    
    Arguments:
        dir_path: [str] Path to the directory.

    Keyword arguments:
        depth: [int] Maximum depth. Use -1 for no limit, in which case the function behaves the same as
            os.walk.

    Return:
        file_list: [list] List where the elements are:
            - dir_path - path to the directory
            - dir_list - list of directories in the path
            - file_list - list of files in the path
    """
    
    final_list = []
    dir_list = []
    file_list = []

    # Find all files and directories in the given path and sort them accordingly
    for entry in sorted(os.listdir(dir_path)):

        entry_path = os.path.join(dir_path, entry)

        if os.path.isdir(entry_path):
            dir_list.append(entry)

        else:
            file_list.append(entry)


    # Mimic the output of os.walk
    final_list.append([dir_path, dir_list, file_list])


    # Decrement depth for the next recursion
    depth -= 1

    # Stop the recursion if the final depth has been reached
    if depth != 0:

        # Do this recursively for all directories up to a certain depth
        for dir_name in dir_list:

            final_list_rec = walkDirsToDepth(os.path.join(dir_path, dir_name), depth=depth)

            # Add the list to the total list
            final_list += final_list_rec


    return final_list


def listDirRecursive(dir_path):
    """ Return a list of all files in the given directory tree.

    Arguments:
        dir_path: [str] Path to the directory.

    Return:
        [list] A list of full paths of all files.
    """


    return [os.path.join(os.path.abspath(dp), f) for dp, dn, fn in os.walk(dir_path) for f in fn]



def importBasemap():
    """ Fix basemap import when PROJ_LIB is not defined. """

    try:
        # Try importing Basemap as is
        from mpl_toolkits.basemap import Basemap
    
    except KeyError:

        # Choose which error will be checked for if no "conda" module is found
        if sys.version_info.major < 3:
            import_error = ImportError
        else:
            import_error = ModuleNotFoundError

        try:
            # If PROJ_LIB could not be found, add it to the environment
            import os

            try:
                import conda

                conda_file_dir = conda.__file__
                conda_dir = conda_file_dir.split('lib')[0]

            except:

                # If no "conda" module is found, try making a path from matplotlib
                import matplotlib

                mpl_path = matplotlib.__file__
                mpl_path_split = mpl_path.split(os.sep)
                conda_dir = os.sep.join(mpl_path_split[:mpl_path_split.index("anaconda3") + 1])


            if sys.platform == "linux":
                proj_lib = os.path.join(conda_dir, "envs", "wmpl", "share", "basemap")
            else:
                proj_lib = os.path.join(conda_dir, "envs", "wmpl", "Library", "share")

            os.environ["PROJ_LIB"] = proj_lib


            try:
                from mpl_toolkits.basemap import Basemap

            except FileNotFoundError:

                # The epsg file is probably missing
                print("The epsg file is probably missing, download it from the following link and put it in the path given above: https://raw.githubusercontent.com/matplotlib/basemap/master/lib/mpl_toolkits/basemap/data/epsg")
                sys.exit()


        except import_error:

            # Throw an error if everything failed
            from mpl_toolkits.basemap import Basemap

        except FileNotFoundError:

            # The epsg file is probably missing
            print("The epsg file is probably missing, download it from the following link and put it in the path given above: https://raw.githubusercontent.com/matplotlib/basemap/master/lib/mpl_toolkits/basemap/data/epsg")
            sys.exit()



    return Basemap
