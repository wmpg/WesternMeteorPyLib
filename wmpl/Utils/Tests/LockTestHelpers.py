""" Helpers for the tests of file locks held by other processes. """

from __future__ import print_function, division, absolute_import

import os
import subprocess
import sys


# Script run in a separate process which takes a lock with lockFileProcess(), optionally forks a worker which
#   outlives it, and holds the lock for the given time
HOLDER_SCRIPT = """
import os, sys, time
from wmpl.Utils.OSTools import lockFileProcess
locked, lock_file = lockFileProcess(sys.argv[1])
if (sys.argv[3] == 'fork') and (os.fork() == 0):
    time.sleep(float(sys.argv[2]) + 10.0)
    os._exit(0)
print('locked' if locked else 'busy', flush=True)
time.sleep(float(sys.argv[2]))
"""



def wmplEnv():
    """ Environment for a subprocess which imports this WMPL checkout. """

    wmpl_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

    return dict(os.environ, PYTHONPATH=wmpl_root)



def holdLock(lock_path, hold_time, fork_worker=False):
    """ Take a lock with lockFileProcess() in a separate process and hold it for the given time.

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
        'fork' if fork_worker else 'nofork'], env=wmplEnv(), stdout=subprocess.PIPE, text=True)

    # Wait until the holder has the lock
    assert proc.stdout.readline().strip() == 'locked'

    return proc
