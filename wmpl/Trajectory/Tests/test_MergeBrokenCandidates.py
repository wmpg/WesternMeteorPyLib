""" Tests of the merging of correlator candidates which share observations: candidates are merged in groups,
    so the merging does not depend on the order of the candidates, two shared observations are enough to merge
    them, and one shared observation needs close radiants.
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
        self.obs_id = obs_id
        self.station_code = station_code
        self.mean_dt = REF_DT + datetime.timedelta(seconds=dt_offset)



class FakeIntersection(object):
    def __init__(self, ra, dec, conv_angle=10.0, obs1=None, obs2=None):
        """ Plane intersection with only the radiant, the convergence angle and the pair of observations.

        Arguments:
            ra: [float] Right ascension of the radiant (deg).
            dec: [float] Declination of the radiant (deg).

        Keyword arguments:
            conv_angle: [float] Convergence angle (deg). 10 by default.
            obs1: [FakeObs] First observation of the pair. None by default.
            obs2: [FakeObs] Second observation of the pair. None by default.
        """

        self.radiant_eq = (np.radians(ra), np.radians(dec))
        self.conv_angle = np.radians(conv_angle)
        self.obs1 = obs1
        self.obs2 = obs2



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

    return [[obs, obs, FakeIntersection(ra, dec)] for obs in obs_list]



def makeCorrelator(pair_conv_angles=None):
    """ Make a correlator whose quick solution of a pair only gives the convergence angle of the stations.

    Keyword arguments:
        pair_conv_angles: [dict] Convergence angle (deg) of the quick solution of a pair of stations, keyed by
            the sorted pair of station codes. Pairs not given get 10 deg. None by default.

    Return:
        [TrajectoryCorrelator] The correlator.
    """

    if pair_conv_angles is None:
        pair_conv_angles = {}

    correlator = TrajectoryCorrelator.__new__(TrajectoryCorrelator)
    correlator.traj_constraints = TrajectoryConstraints()

    # Quick solution of a pair which only gives the convergence angle of the two stations
    def quickTrajectorySolution(obs1, obs2):
        conv_angle = pair_conv_angles.get(tuple(sorted([obs1.station_code, obs2.station_code])), 10.0)
        return FakeIntersection(100.0, 20.0, conv_angle=conv_angle, obs1=obs1, obs2=obs2)

    correlator.quickTrajectorySolution = quickTrajectorySolution

    return correlator



def mergeCandidates(candidate_trajectories, pair_conv_angles=None, return_candidates=False):
    """ Run the merging of the correlator on the given candidates.

    Arguments:
        candidate_trajectories: [list] Candidates.

    Keyword arguments:
        pair_conv_angles: [dict] Convergence angle (deg) of the quick solution of a pair of stations, keyed by
            the sorted pair of station codes. Pairs not given get 10 deg. None by default.
        return_candidates: [bool] Return the merged candidates themselves. False by default.

    Return:
        [list] Merged candidates as sorted lists of observation IDs, or the merged candidates.
    """

    correlator = makeCorrelator(pair_conv_angles)

    merged, total_obs_used = correlator.mergeBrokenCandidates(candidate_trajectories)
    assert total_obs_used == sum(len(cand) for cand in merged)

    if return_candidates:
        return merged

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

    # A shared observation with reference observations beyond max_toffset stays in one candidate
    f, g = FakeObs('f', 'F', 31.0), FakeObs('g', 'G', 31.5)
    merged = mergeCandidates([makeCandidate([b, a]), makeCandidate([a, g, f])])
    assert merged == [['a', 'f', 'g']]



def testPrunedCandidateUsesOnlyItsOwnIntersections():
    """ A candidate which loses a shared observation gets its plane intersections from the observations which
        are left, so the convergence angle check does not use a pair with the removed observation.
    """

    a, b, s = FakeObs('a', 'A', 1.0), FakeObs('b', 'B', 1.5), FakeObs('s', 'S')
    c, d, e = FakeObs('c', 'C', 0.5), FakeObs('d', 'D', 2.0), FakeObs('e', 'E', 2.5)

    # The second candidate has S as its reference with large angles to A and B, which converge at only 1 deg,
    #   and S goes to the larger first candidate as the radiants are too far apart to merge them
    cand_big = [[obs, obs, FakeIntersection(100.0, 20.0, conv_angle=25.0)] for obs in [c, d, e, s]]
    cand_small = [[obs, obs, FakeIntersection(130.0, 20.0, conv_angle=20.0)] for obs in [a, b, s]]

    merged = mergeCandidates([cand_big, cand_small], pair_conv_angles={('A', 'B'): 1.0}, \
        return_candidates=True)

    small = [cand for cand in merged if 's' not in [entry[1].id for entry in cand]]
    assert len(small) == 1
    assert sorted(entry[1].id for entry in small[0]) == ['a', 'b']

    # The largest convergence angle of what is left is the one between A and B
    assert np.degrees(max(entry[2].conv_angle for entry in small[0])) == 1.0



def testPrunedCandidateKeepsItsStrongestRemainingPair():
    """ A candidate which loses a shared observation keeps the intersections between the observations which
        are left, so its strongest remaining pair still passes the convergence angle check.
    """

    a, b, c, s = FakeObs('a', 'A', 1.0), FakeObs('b', 'B', 1.5), FakeObs('c', 'C', 2.0), FakeObs('s', 'S')
    d, e, f = FakeObs('d', 'D', 0.5), FakeObs('e', 'E', 2.5), FakeObs('f', 'F', 3.0)

    # A and B converge at 4 deg, C converges at 2 deg with both, and S is the reference of the other entries
    cand_big = [[obs, obs, FakeIntersection(100.0, 20.0, conv_angle=25.0)] for obs in [d, e, f, s]]
    cand_small = [[a, a, FakeIntersection(130.0, 20.0, conv_angle=20.0, obs1=s, obs2=a)], \
        [b, b, FakeIntersection(130.0, 20.0, conv_angle=4.0, obs1=a, obs2=b)], \
        [c, c, FakeIntersection(130.0, 20.0, conv_angle=20.0, obs1=s, obs2=c)], \
        [s, s, FakeIntersection(130.0, 20.0, conv_angle=20.0, obs1=s, obs2=a)]]

    merged = mergeCandidates([cand_big, cand_small], pair_conv_angles={('A', 'B'): 4.0, ('A', 'C'): 2.0, \
        ('B', 'C'): 2.0}, return_candidates=True)

    small = [cand for cand in merged if 's' not in [entry[1].id for entry in cand]]
    assert len(small) == 1
    assert sorted(entry[1].id for entry in small[0]) == ['a', 'b', 'c']

    # Every intersection is between the observations left, and the strongest is the 4 deg pair of A and B
    for entry in small[0]:
        assert set([entry[2].obs1.id, entry[2].obs2.id]) <= set(['a', 'b', 'c'])
    assert np.degrees(max(entry[2].conv_angle for entry in small[0])) == 4.0



def testPrunedCandidateMatchesIntersectionsByObservationId():
    """ The intersections of a pruned candidate are matched to its observations by their IDs, so a pair made
        with another copy of an observation which is still in the candidate is kept.
    """

    a, b, c, s = FakeObs('a', 'A', 1.0), FakeObs('b', 'B', 1.5), FakeObs('c', 'C', 2.0), FakeObs('s', 'S')
    d, e, f = FakeObs('d', 'D', 0.5), FakeObs('e', 'E', 2.5), FakeObs('f', 'F', 3.0)

    # The 4 deg pair of A and B was made with another copy of A than the one in the candidate, and the 2 deg
    #   pair of C and B with the same copies
    a_copy = FakeObs('a', 'A', 1.0)
    cand_big = [[obs, obs, FakeIntersection(100.0, 20.0, conv_angle=25.0)] for obs in [d, e, f, s]]
    cand_small = [[a, a, FakeIntersection(130.0, 20.0, conv_angle=20.0, obs1=s, obs2=a)], \
        [b, b, FakeIntersection(130.0, 20.0, conv_angle=4.0, obs1=a_copy, obs2=b)], \
        [c, c, FakeIntersection(130.0, 20.0, conv_angle=2.0, obs1=c, obs2=b)], \
        [s, s, FakeIntersection(130.0, 20.0, conv_angle=20.0, obs1=s, obs2=a)]]

    merged = mergeCandidates([cand_big, cand_small], pair_conv_angles={('A', 'B'): 4.0, ('A', 'C'): 2.0, \
        ('B', 'C'): 2.0}, return_candidates=True)

    small = [cand for cand in merged if 's' not in [entry[1].id for entry in cand]]
    assert len(small) == 1
    assert np.degrees(max(entry[2].conv_angle for entry in small[0])) == 4.0



def testCandidateGivingObservationsBackToARebuildUsesOnlyItsOwnIntersections():
    """ A candidate which holds part of an existing trajectory being rebuilt gives those observations back,
        and gets its plane intersections from the observations which are left, so the convergence angle check
        does not use a pair with an observation given back.
    """

    a, b, s = FakeObs('a', 'A', 1.0), FakeObs('b', 'B', 1.5), FakeObs('s', 'S')

    # S of the existing trajectory is the reference with 10 deg to A and B, which converge at only 1 deg
    candidate = [[obs, obs, FakeIntersection(100.0, 20.0, conv_angle=10.0, obs1=s, obs2=obs)] \
        for obs in [a, b, s]]
    rebuilds = [{'old_all_ids': set(['s', 't'])}]

    left = makeCorrelator({('A', 'B'): 1.0}).giveBackToRebuilds(candidate, rebuilds)

    assert sorted(entry[1].id for entry in left) == ['a', 'b']
    for entry in left:
        assert set([entry[2].obs1.id, entry[2].obs2.id]) <= set(['a', 'b'])
    assert np.degrees(max(entry[2].conv_angle for entry in left)) == 1.0
