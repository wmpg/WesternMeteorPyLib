""" Tests of the merging of correlator candidates which share observations: candidates are merged in groups,
    so the merging does not depend on the order of the candidates, two shared observations are enough to merge
    them, and one shared observation needs close radiants.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_MergeBrokenCandidates.py -v
"""

from __future__ import print_function, division, absolute_import

import datetime

import numpy as np

from wmpl.Trajectory.CorrelateEngine import TrajectoryConstraints, TrajectoryCorrelator


# Reference time of the candidates
REF_DT = datetime.datetime(2026, 11, 28, 12, 0, 0, tzinfo=datetime.timezone.utc)



class FakeObs(object):
    def __init__(self, obs_id, station_code, dt_offset=0.0):
        """ Observation with only the attributes used by the merging.

        Arguments:
            obs_id: [str] Observation ID.
            station_code: [str] Station code.

        Keyword arguments:
            dt_offset: [float] Seconds from REF_DT to the mean time of the observation. 0 by default.
        """

        self.id = obs_id
        self.station_code = station_code
        self.mean_dt = REF_DT + datetime.timedelta(seconds=dt_offset)



class FakeIntersection(object):
    def __init__(self, ra, dec):
        """ Plane intersection with only the radiant.

        Arguments:
            ra: [float] Right ascension of the radiant (deg).
            dec: [float] Declination of the radiant (deg).
        """

        self.radiant_eq = (np.radians(ra), np.radians(dec))



def makeCandidate(obs_list, ra=100.0, dec=20.0):
    """ Make a candidate from observations, the last one being the reference.

    Arguments:
        obs_list: [list] FakeObs objects.

    Keyword arguments:
        ra: [float] Right ascension of all plane intersections (deg). 100 by default.
        dec: [float] Declination of all plane intersections (deg). 20 by default.

    Return:
        [list] Candidate entries.
    """

    return [[None, obs, FakeIntersection(ra, dec)] for obs in obs_list]



def mergeCandidates(candidate_trajectories):
    """ Run the merging of the correlator on the given candidates.

    Arguments:
        candidate_trajectories: [list] Candidates.

    Return:
        [list] Merged candidates as sorted lists of observation IDs.
    """

    correlator = TrajectoryCorrelator.__new__(TrajectoryCorrelator)
    correlator.traj_constraints = TrajectoryConstraints()

    merged, total_obs_used = correlator.mergeBrokenCandidates(candidate_trajectories)
    assert total_obs_used == sum(len(cand) for cand in merged)

    return sorted(sorted(entry[1].id for entry in cand) for cand in merged)



def testChainIsMergedIntoOneGroup():
    """ A candidate which shares observations only with an absorbed candidate joins the same group. """

    a, b, c, d = FakeObs('a', 'A'), FakeObs('b', 'B', 1.0), FakeObs('c', 'C', 2.0), FakeObs('d', 'D', 3.0)

    merged = mergeCandidates([makeCandidate([b, a]), makeCandidate([c, b]), makeCandidate([d, c])])
    assert merged == [['a', 'b', 'c', 'd']]



def testEveryObservationIsUsedOnce():
    """ An observation shared by several candidates appears only once in the merged candidate. """

    a, b, c = FakeObs('a', 'A'), FakeObs('b', 'B', 1.0), FakeObs('c', 'C', 2.0)

    merged = mergeCandidates([makeCandidate([b, a]), makeCandidate([a, c, b]), makeCandidate([b, c])])
    assert merged == [['a', 'b', 'c']]



def testTwoSharedObservationsIgnoreRadiants():
    """ Candidates sharing two observations are merged even if one has a poor radiant. """

    a, b, c = FakeObs('a', 'A'), FakeObs('b', 'B', 1.0), FakeObs('c', 'C', 2.0)

    merged = mergeCandidates([makeCandidate([b, a], ra=100.0), makeCandidate([a, b, c], ra=130.0)])
    assert merged == [['a', 'b', 'c']]



def testOneSharedObservationNeedsCloseRadiants():
    """ Candidates sharing one observation are merged only if their radiants are close. """

    a, b, c = FakeObs('a', 'A'), FakeObs('b', 'B', 1.0), FakeObs('c', 'C', 2.0)

    merged = mergeCandidates([makeCandidate([b, a], ra=100.0), makeCandidate([c, b], ra=105.0)])
    assert merged == [['a', 'b', 'c']]

    # Not merged, and the shared observation stays only in one candidate, which leaves the other with one
    #   station
    merged = mergeCandidates([makeCandidate([b, a], ra=100.0), makeCandidate([c, b], ra=130.0)])
    assert merged == [['a', 'b']]

    # The shared observation goes to the larger candidate, and the smaller one is dropped when it is left with
    #   one station, but kept when it still has two
    d, e, f = FakeObs('d', 'D', 3.0), FakeObs('e', 'E', 1.5), FakeObs('f', 'F', 3.5)
    merged = mergeCandidates([makeCandidate([b, a], ra=100.0), makeCandidate([c, d, b], ra=130.0)])
    assert merged == [['b', 'c', 'd']]

    merged = mergeCandidates([makeCandidate([e, b, a], ra=100.0), makeCandidate([c, d, f, b], ra=130.0)])
    assert merged == [['a', 'e'], ['b', 'c', 'd', 'f']]



def testDistantCandidatesAreNotMerged():
    """ Candidates without shared observations, or too far apart in time, are not merged. """

    a, b, c, d = FakeObs('a', 'A'), FakeObs('b', 'B', 1.0), FakeObs('c', 'C', 2.0), FakeObs('d', 'D', 3.0)
    merged = mergeCandidates([makeCandidate([b, a]), makeCandidate([d, c])])
    assert merged == [['a', 'b'], ['c', 'd']]

    # A shared observation, but reference observations more than the maximum time offset apart. The shared
    #   observation stays in one candidate
    f, g = FakeObs('f', 'F', 31.0), FakeObs('g', 'G', 31.5)
    merged = mergeCandidates([makeCandidate([b, a]), makeCandidate([a, g, f])])
    assert merged == [['a', 'f', 'g']]
