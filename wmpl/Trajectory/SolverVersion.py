""" Version of the trajectory solutions, used to keep the results of distributed processing consistent. """

from __future__ import print_function, division, absolute_import

import datetime


# Version of the solutions this code produces, the UTC time (YYYYMMDDHHMM) of the last commit which changed
#   the results of the trajectory solver or the correlator. Bump it to the UTC time of every such commit
SOLVER_VERSION = 202612091400

# Oldest version whose solutions a parent node accepts from its child nodes. Raising it is a deliberate
#   decision, taken when older solutions are no longer good enough, and every child on an older version
#   then has to be updated
MIN_REMOTE_SOLVER_VERSION = 202612091400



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
