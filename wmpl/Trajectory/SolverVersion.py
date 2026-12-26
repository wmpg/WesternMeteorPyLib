""" Version of the trajectory solutions, used to keep the results of distributed processing consistent. """

from __future__ import print_function, division, absolute_import

import datetime


# Version of the solutions, set to the UTC time (YYYYMMDDHHMM) of every commit which changes the results of
#   the trajectory solver or the correlator
SOLVER_VERSION = 202612101600

# Oldest version whose solutions a parent accepts from its children, raised only by a deliberate decision
#   that older solutions are no longer good enough
MIN_REMOTE_SOLVER_VERSION = 202612101600

# Version of the tables of trajectories.db, which is saved in the file. Raise it if the older code must not
#   write to the database any more
TRAJ_DB_VERSION = 1



def formatSolverVersion(version):
    """ Format a solver version for messages.

    Arguments:
        version: [int] Solver version as YYYYMMDDHHMM, or None.

    Return:
        [str] Readable version, e.g. "2026-12-09 14:00 UTC", or "unknown".
    """

    try:
        dt = datetime.datetime.strptime("{:d}".format(int(version)), "%Y%m%d%H%M")
    except (TypeError, ValueError):
        return "unknown"

    return dt.strftime("%Y-%m-%d %H:%M UTC")
