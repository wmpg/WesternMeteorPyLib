""" Tests of the functions in wmpl.Utils.Math.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_Math.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import scipy.stats

from wmpl.Utils.Math import medianStddev, circPercentile, findClosestPoints, findClosestPoints_vect, \
    isGraphConnected, weightedMedian, weightedQuantiles, integratedAutocorrTime, hermiteInterpolate, \
    percentileSigma, boundaryDistance, circularInterval, jackknifeInterval, boundedLeastSquaresStep, \
    valuesAtEnds, correlatedNoise, whitenSeries



def testMedianStddev():
    """ Check the standard deviation of the median against the known values for equal deviations. """

    # The median of one value has the same deviation, and of three about 0.670 of it
    assert np.isclose(medianStddev([10.0]), 10.0, rtol=0.02)
    assert np.isclose(medianStddev([10.0, 10.0, 10.0]), 6.70, rtol=0.02)

    # Values without a valid deviation are taken as exact
    assert medianStddev([None, np.inf]) == 0.0
    assert medianStddev([]) == 0.0



def testWeightedMedian():
    """ Check the weighted median against the median and a brute force minimum of the absolute deviations. """

    # With equal weights it is the median, also of an even number of values
    assert weightedMedian([3.0, 1.0, 2.0], [1.0, 1.0, 1.0]) == 2.0
    assert weightedMedian([4.0, 1.0, 2.0, 3.0], [1.0, 1.0, 1.0, 1.0]) == 2.5

    # A heavy value pulls the median to it
    assert weightedMedian([1.0, 2.0, 10.0], [1.0, 1.0, 5.0]) == 10.0

    # The weighted sum of absolute deviations is the smallest at the weighted median
    rng = np.random.RandomState(1)
    x = rng.normal(0, 1, 51)
    weights = rng.uniform(0.1, 2.0, 51)
    x_grid = np.linspace(-3, 3, 6001)
    cost = [np.sum(weights*np.abs(x - x_val)) for x_val in x_grid]
    assert abs(weightedMedian(x, weights) - x_grid[np.argmin(cost)]) < 1e-3



def testWeightedQuantiles():
    """ Check the weighted quantiles against the ones of repeated values and of a known distribution. """

    rng = np.random.RandomState(1)
    x = rng.normal(0, 1, 101)
    quantiles = [0.025, 0.16, 0.5, 0.84, 0.975]

    # Equal weights, of which only the ratios matter, and values without a weight
    expected = np.quantile(x, quantiles, method='hazen')
    assert np.allclose(weightedQuantiles(x, np.full(101, 0.3), quantiles), expected, rtol=1e-12)
    assert np.allclose(weightedQuantiles(np.append(x, [50.0, -50.0]), np.append(np.ones(101), [0, 0]), \
        quantiles), expected, rtol=1e-12)
    assert weightedQuantiles([1.0, 7.0], [0.0, 2.0], 0.1) == 7.0

    # Uniform values with the weights of a normal distribution
    x = rng.uniform(-6, 6, 200000)
    values = weightedQuantiles(x, np.exp(-0.5*x**2), quantiles)
    assert np.allclose(values, scipy.stats.norm.ppf(quantiles), atol=0.02)



def testCircPercentileOfAnglesFrom0To360():
    """ Check the median of angles from 0 to 360 deg, also across the 0/360 break and with a given 0th
        percentile.
    """

    # Angles away from the break
    assert np.isclose(circPercentile(np.radians([10.0, 20.0, 30.0, 40.0, 50.0]), 50), np.radians(30.0))

    # Angles beyond 360 deg, with the median the middle value
    assert np.isclose(circPercentile([70.0, 70.1, 70.2], 50), 70.1%(2*np.pi))

    # Angles across the 0/360 break, with the median at 0
    median = circPercentile(np.radians([350.0, 355.0, 0.0, 5.0, 10.0]), 50)
    assert np.isclose(np.cos(median), 1.0)

    # A given 0th percentile outside 0-360 is taken as the same angle, so the median is the middle value
    for dtype in (np.float64, np.float32):
        data = np.array([82.0, 82.1, 82.2], dtype=dtype)
        assert np.isclose(circPercentile(data, 50, q0=82.0), 82.1%(2*np.pi), atol=1e-5)

    # A tiny negative angle with a given 0th percentile of 0 stays at the end of the ordering
    assert np.isclose(circPercentile([-1e-16, 0.1, 0.2], 50, q0=0), 0.2)

    # Tiny negative angles which wrap to the same value keep their order along the circle
    for data in ([-1e-16, -2e-16, 0.1], [-2e-16, -1e-16, 0.1]):
        assert np.isclose(np.cos(circPercentile(data, 50)), 1.0)

    # A sample without a value (e.g. the anomaly of a hyperbolic orbit) gives NaN
    assert np.isnan(circPercentile([0.1, np.nan, 0.2], 50))

    # The same angle given in different revolutions is the same sample
    a = 11*2*np.pi + 0.1
    assert np.isclose(circPercentile([a%(2*np.pi), a, a + 0.1], 50), 0.1)

    # The angles can be given in an array of any shape
    assert np.isclose(circPercentile([[0.4, 0.3], [0.2, 0.1]], 50), 0.25)



def testCircPercentileOfAnglesFromMinus180To180():
    """ Check that angles from -180 to 180 deg give the same percentiles as from 0 to 360, also when they
        are more than 180 deg apart and none is above 180 deg, which raised a ValueError (e.g. longitudes
        on both sides of the date line).
    """

    # Angles around 0
    data = np.radians([-20.0, -10.0, 0.0, 10.0, 20.0])
    assert np.isclose(circPercentile(data, 50), circPercentile(data%(2*np.pi), 50))

    # Longitudes on both sides of the date line
    data = np.radians([179.8, 179.9, -179.9, -179.8])
    for percentile in [2.5, 50, 97.5]:
        assert np.isclose(circPercentile(data, percentile), circPercentile(data%(2*np.pi), percentile))

    assert 179.8 <= np.degrees(circPercentile(data, 2.5)) <= 180.2




def testClosestPointsOfManyLinesAreThoseOfEachLine():
    """ Check that the closest points of many pairs of lines at once are those of each pair, with one or many
        second lines, and infinite for parallel lines.
    """

    rng = np.random.default_rng(1)
    P = rng.normal(0, 1e5, (20, 3))
    u = rng.normal(0, 1, (20, 3))
    Q = rng.normal(0, 1e5, (20, 3))
    v = rng.normal(0, 1, 3)

    # One second line, and one second line per pair
    for Q_test in (Q[0], Q):

        S, T, d = findClosestPoints_vect(P, u, Q_test, v)
        Q_rows = np.reshape(Q_test, (-1, 3))

        for i in range(len(P)):
            S_i, T_i, d_i = findClosestPoints(P[i], u[i], Q_rows[i%len(Q_rows)], v)

            assert np.allclose(S[i], S_i, rtol=1e-12, atol=1e-6)
            assert np.allclose(T[i], T_i, rtol=1e-12, atol=1e-6)
            assert np.isclose(d[i], d_i, rtol=1e-9, atol=1e-6)

    # Parallel lines have no closest points
    u[3] = 2*v
    S, T, d = findClosestPoints_vect(P, u, Q, v)

    assert np.all(np.isinf(S[3])) and np.all(np.isinf(T[3])) and np.isinf(d[3])
    assert np.all(np.isfinite(d[np.arange(len(P)) != 3]))



def testGraphConnectivity():
    """ A chain of nodes is connected, two groups of nodes are not, and edges to other nodes are not used. """

    assert isGraphConnected([0, 1, 2, 3], [(0, 1), (1, 2), (2, 3)])
    assert isGraphConnected(['A', 'B', 'C'], [('C', 'A'), ('B', 'C')])

    # Two groups joined only through a node which is not in the graph
    assert not isGraphConnected([0, 2, 3, 4], [(0, 2), (3, 4), (0, 1), (1, 3)])

    # A node without edges
    assert not isGraphConnected([0, 1, 2], [(0, 1)])

    # One node or none
    assert isGraphConnected([5], [])
    assert isGraphConnected([], [])



def testIntegratedAutocorrTime():
    """ The autocorrelation time is about 1 for independent values and large for correlated ones. """

    rng = np.random.RandomState(0)

    # Independent values
    white_noise = rng.normal(0, 1, 2000)
    assert 1.0 <= integratedAutocorrTime(white_noise) < 1.2

    # An autoregressive series with the coefficient 0.8, whose autocorrelation time is (1 + 0.8)/(1 - 0.8) = 9
    correlated = np.zeros(20000)
    for i in range(1, len(correlated)):
        correlated[i] = 0.8*correlated[i - 1] + rng.normal()
    assert 6.0 < integratedAutocorrTime(correlated) < 10.0

    # A constant series has no autocorrelation
    assert np.isnan(integratedAutocorrTime(np.ones(10)))



def testCorrelatedNoiseOfThreeSeries():
    """ Check the scatter of three series of points, the fraction of their variance which is correlated and
        its correlation time against those of simulated noise, and that the noise is whitened.
    """

    rng = np.random.RandomState(4)
    t = np.tile(np.arange(100)*0.04, 3)
    series = np.repeat(['A', 'B', 'C'], 100)
    std_list = np.array([10.0, 20.0, 40.0])
    std = np.repeat(std_list, 100)

    # Independent points
    std_white, fraction, _, _ = correlatedNoise(t, std*rng.normal(size=300), series, 1.0)
    assert fraction == 0
    assert np.allclose(std_white, std_list, rtol=0.25)

    # Points with 85 % of the variance in a drift over 0.4 s, which is different in every series
    corr = 0.15*np.eye(300) + 0.85*np.exp(-np.abs(t[:, None] - t[None, :])/0.4) \
        *(series[:, None] == series[None, :])
    residuals = std*np.linalg.cholesky(corr).dot(rng.normal(size=300))
    std_drift, fraction, corr_time, whitening = correlatedNoise(t, residuals, series, 1.0)
    assert 0.7 <= fraction <= 0.95
    assert 0.2 <= corr_time <= 0.8
    assert np.allclose(std_drift, std_list, rtol=0.5)

    # The neighbouring points are independent after they are whitened
    white = whitenSeries(residuals, whitening)
    assert np.isclose(np.std(white), 1.0, atol=0.15)
    assert np.corrcoef(residuals[:-1]/std[:-1], residuals[1:]/std[1:])[0, 1] > 0.6
    assert abs(np.corrcoef(white[:-1], white[1:])[0, 1]) < 0.15

    # The smallest scatter is used if the points have none, also with more parameters than points
    std_none, _, _, _ = correlatedNoise(t[:3], np.zeros(3), series[:3], 1.0, derivatives=np.eye(3))
    assert np.all(np.isfinite(std_none)) and (std_none[0] <= 1.0)



def testCorrelatedNoiseAbsorbedByAFit():
    """ A curve fitted to the points follows their drift, so the residuals have less noise and a shorter
        correlation time. The derivatives of the fit correct for it.
    """

    rng = np.random.RandomState(1)
    t = np.arange(100)*0.04
    series = np.zeros(100)
    chol = np.linalg.cholesky(0.15*np.eye(100) + 0.85*np.exp(-np.abs(t[:, None] - t[None, :])/0.4))
    derivatives = np.vander(t - 2.0, 6)

    values = []
    for _ in range(20):
        noise = 10.0*chol.dot(rng.normal(size=100))
        residuals = noise - derivatives.dot(np.linalg.lstsq(derivatives, noise, rcond=None)[0])
        values.append([correlatedNoise(t, residuals, series, 0.1, derivatives=deriv)[0][0] \
            for deriv in (None, derivatives)])

    std_residuals, std_corrected = np.median(values, axis=0)
    assert std_residuals < 8.0
    assert np.isclose(std_corrected, 10.0, atol=2.0)



def testJackknifeIntervalOfTheMeanIsTheStudentInterval():
    """ The jackknife interval of the mean of a sample is the Student's t interval of the mean, as the
        jackknife standard error of the mean is the standard error of the sample over sqrt(n).
    """

    rng = np.random.RandomState(1)
    sample = rng.normal(10.0, 2.0, 8)
    n = len(sample)

    # Mean of the sample without every value in turn
    means_without = np.array([np.mean(np.delete(sample, i)) for i in range(n)])

    half_width = scipy.stats.t.ppf(0.975, n - 1)*np.std(sample, ddof=1)/np.sqrt(n)
    lower, upper = jackknifeInterval(np.mean(sample), means_without, ci=95.0)

    assert np.isclose(lower, np.mean(sample) - half_width)
    assert np.isclose(upper, np.mean(sample) + half_width)

    # One value gives no interval
    assert np.all(np.isnan(jackknifeInterval(10.0, [10.0])))



def testHermiteInterpolationOfACubicIsExact():
    """ Hermite interpolation reproduces a cubic polynomial and its derivative exactly, also from a grid stored
        in reverse order.
    """

    grid_t = np.array([3.0, 1.5, 0.0])
    coeffs = np.array([[0.5, -1.0, 2.0, 1.0], [-0.2, 0.3, 0.0, -4.0], [1.0, 0.0, -2.0, 0.5]])

    def _value(t):
        return np.array([np.polyval(c, t) for c in coeffs]).T

    def _derivative(t):
        return np.array([np.polyval(np.polyder(c), t) for c in coeffs]).T

    times = np.array([0.0, 0.4, 1.5, 2.2, 3.0])
    positions, velocities = hermiteInterpolate(grid_t, _value(grid_t), _derivative(grid_t), times)

    assert np.allclose(positions, _value(times), atol=1e-12)
    assert np.allclose(velocities, _derivative(times), atol=1e-12)



def testPercentileSigmaOfAGaussian():
    """ The standard deviation from the 16th and 84th percentiles of Gaussian samples is the one of the
        Gaussian, and None without percentiles.
    """

    samples = np.random.default_rng(3).normal(5.0, 2.0, 200000)
    sigma = percentileSigma(np.percentile(samples, [16, 50, 84]))

    assert abs(sigma - 2.0) < 0.05
    assert percentileSigma(None) is None



def testBoundaryDistanceOfTheRuns():
    """ The distance of a nominal value from a boundary is given in units of the spread of the runs, with the
        runs on the other side of the boundary marked, and None for a run without a value.
    """

    values = [9.0, 10.0, 11.0, None, 12.0]
    z, sigma, sides = boundaryDistance(10.5, values, 11.5)

    assert np.isclose(sigma, np.std([9.0, 10.0, 11.0, 12.0]))
    assert np.isclose(z, 1.0/sigma)
    assert sides == [False, False, False, None, True]
    assert boundaryDistance(None, values, 11.5) == (None, None, None)



def testCircularIntervalIsOneArc():
    """ The interval of angles is on one continuous arc around their circular mean, with its lower end below
        its upper one, also across 0/360 deg and for widely spread angles.
    """

    lower, upper = np.degrees(circularInterval(np.radians([358.0, 359.0, 0.0, 1.0, 2.0]*4), 95))
    assert -3.0 < lower < 0.0 < upper < 3.0

    lower, upper = np.degrees(circularInterval(np.radians([178.0, 180.0, 182.0]*4), 95))
    assert 177.0 < lower < 180.0 < upper < 183.0

    lower, upper = np.degrees(circularInterval(np.radians([0.0, 140.0, 220.0]), 95))
    assert lower < upper
    assert upper - lower < 360.0



def testBoundedLeastSquaresStep():
    """ Check the least-squares step against the exact solution and a grid of the steps inside of the box. """

    rng = np.random.default_rng(1)
    jacobian = rng.normal(size=(20, 2))
    residuals = rng.normal(size=20)
    step_max = np.array([10.0, 10.0])

    exact = -np.linalg.lstsq(jacobian, residuals, rcond=None)[0]
    step = boundedLeastSquaresStep(jacobian, residuals, -step_max, step_max, damping=1e-9)
    assert np.allclose(step, exact, rtol=1e-6)

    # Limit the first parameter, for which the best value of the other one is different
    step_max[0] = 0.3*np.abs(exact[0])
    step = boundedLeastSquaresStep(jacobian, residuals, -step_max, step_max, damping=1e-9)
    assert np.isclose(np.abs(step[0]), step_max[0], rtol=1e-12)
    grid = np.linspace(-1.0, 1.0, 20001)
    sums = np.sum((residuals[:, None] + jacobian[:, :1]*step[0] + jacobian[:, 1:]*grid)**2, axis=0)
    assert np.isclose(step[1], grid[np.argmin(sums)], atol=1e-4)
    assert np.abs(step[1] - exact[1]) > 1e-3

    # A parameter which cannot be moved, or which does not change the residuals, stays where it is
    step_max[0] = 0.0
    step = boundedLeastSquaresStep(jacobian, residuals, -step_max, step_max, damping=1e-9)
    assert step[0] == 0.0
    assert np.isclose(step[1], -np.dot(jacobian[:, 1], residuals)/np.sum(jacobian[:, 1]**2), rtol=1e-6)

    jacobian[:, 1] = 0.0
    assert np.array_equal(boundedLeastSquaresStep(jacobian, residuals, -step_max, step_max), [0.0, 0.0])
    step_max[0] = 10.0
    step = boundedLeastSquaresStep(jacobian, residuals, -step_max, step_max)
    assert (step[0] != 0) and np.isclose(step[1], 0.0, atol=1e-12)



def testValuesAtTheEndsOfAFastGrowingQuantity():
    """ Check that the values of a quantity which grows exponentially are recovered at both ends from noisy
        points, that values which are not known are left out, and that few points are enough.
    """

    rng = np.random.RandomState(1)
    t = np.arange(0, 3.0, 0.04)
    truth = -500.0*(np.exp(t) - 1 - t)

    # The scatter of the noise at the ends is 0.7 of that of one point
    errors = [np.array(valuesAtEnds(t, truth + rng.normal(0, 20.0, len(t)), 0.5)) - truth[[0, -1]] \
        for _ in range(200)]
    assert np.all(np.abs(np.mean(errors, axis=0)) < 10.0)
    assert np.all(np.std(errors, axis=0) < 17.0)

    # The last value is not known, and the ones before it do not change the first
    values = truth.copy()
    values[-3:] = np.nan
    first, last = valuesAtEnds(t, values, 0.5)
    assert np.isclose(first, truth[0], atol=10.0) and np.isnan(last)

    # Two points on each of two frames
    assert np.allclose(valuesAtEnds(np.array([0.0, 0.0, 0.1, 0.1]), np.array([1.0, 3.0, 5.0, 7.0]), 0.5), \
        [2.0, 6.0])



if __name__ == "__main__":

    # Run all tests
    test_list = [testMedianStddev, testWeightedMedian, testCircPercentileOfAnglesFrom0To360, \
        testCircPercentileOfAnglesFromMinus180To180, testClosestPointsOfManyLinesAreThoseOfEachLine, \
        testGraphConnectivity, testIntegratedAutocorrTime, testHermiteInterpolationOfACubicIsExact, \
        testPercentileSigmaOfAGaussian, testBoundaryDistanceOfTheRuns, testCircularIntervalIsOneArc, \
        testJackknifeIntervalOfTheMeanIsTheStudentInterval, testBoundedLeastSquaresStep, \
        testValuesAtTheEndsOfAFastGrowingQuantity, testCorrelatedNoiseOfThreeSeries, \
        testCorrelatedNoiseAbsorbedByAFit]

    for test in test_list:
        test()
        print("PASS {:s}".format(test.__name__))
