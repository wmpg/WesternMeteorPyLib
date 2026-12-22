""" Helpers for the tests of file locks held by other processes. """

from __future__ import print_function, division, absolute_import

import os
import queue
import subprocess
import sys
import threading


# Script run in a separate process which takes the same process lock as lockFileProcess(), optionally forks a
#   worker which outlives it, and holds the lock for the given time. It does not import wmpl, as importing
#   all its modules is slow and may print to the output before the lock is reported
HOLDER_SCRIPT = """
import os, sys, time
lock_file = open(sys.argv[1], 'a')
try:
    import fcntl
    try:
        fcntl.lockf(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
    except OSError:
        locked = False
except ImportError:
    import msvcrt
    lock_file.seek(0)
    try:
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        locked = True
    except OSError:
        locked = False
if (sys.argv[3] == 'fork') and (os.fork() == 0):
    time.sleep(float(sys.argv[2]) + 10.0)
    os._exit(0)
print('locked' if locked else 'busy', flush=True)
time.sleep(float(sys.argv[2]))
"""

# Time to wait for the holder to report the lock (s)
HOLDER_START_TIMEOUT = 60.0



def wmplEnv():
    """ Environment for a subprocess which imports this WMPL checkout. """

    wmpl_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    return dict(os.environ, PYTHONPATH=wmpl_root)



def queueLines(stream, lines):
    """ Put each line read from a stream into a queue, without the line end.

    Arguments:
        stream: [file] Text stream to read.
        lines: [Queue] Queue receiving the lines.
    """

    for line in stream:
        lines.put(line.strip())



def holdLock(lock_path, hold_time, fork_worker=False):
    """ Take a lock like lockFileProcess() in a separate process and hold it for the given time.

    Arguments:
        lock_path: [str] Path to the lock file.
        hold_time: [float] Time to hold the lock (s).

    Keyword arguments:
        fork_worker: [bool] Fork a worker process which keeps running after the holder exits. False by
            default.

    Return:
        proc: [Popen] The holder process, which holds the lock once this function returns.
    """

    proc = subprocess.Popen([sys.executable, '-c', HOLDER_SCRIPT, lock_path, str(hold_time), \
        'fork' if fork_worker else 'nofork'], stdout=subprocess.PIPE, text=True)

    # Read the output of the holder in a thread, so that waiting for it can time out
    lines = queue.Queue()
    reader = threading.Thread(target=queueLines, args=(proc.stdout, lines), daemon=True)
    reader.start()

    # Wait until the holder reports the lock, skipping any other output
    while True:

        try:
            line = lines.get(timeout=HOLDER_START_TIMEOUT)
        except queue.Empty:
            proc.kill()
            raise AssertionError("The lock holder did not report the lock")

        if line == 'busy':
            proc.kill()
            raise AssertionError("The lock holder did not get the lock")

        if line == 'locked':
            return proc
