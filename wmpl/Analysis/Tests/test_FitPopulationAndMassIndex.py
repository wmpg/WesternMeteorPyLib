""" Tests of the population and mass indices fitted to a Gamma distribution. """

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest
import scipy.stats

from wmpl.Analysis.FitPopulationAndMassIndex import fitSlope


@pytest.mark.parametrize("mass", [True, False])
@pytest.mark.parametrize("ref_point", [None, 1.5])
def testFitSlope(mass, ref_point):
    """ Check the inflection point, reference point and reported index for masses and magnitudes. """

    # Sample the distribution at fixed quantiles
    data = scipy.stats.gamma.ppf(np.linspace(0.01, 0.99, 50), 4.0, scale=0.3)
    params, x_arr, inflection, ref, slope, index, _, _, sign, _ = fitSlope(data, mass, ref_point)

    # The minimum derivative is at the upper inflection point of the Gamma density
    shape, loc, scale = params
    upper = loc + scale*(shape - 1 + np.sqrt(shape - 1))
    assert abs(inflection - upper) <= (x_arr[1] - x_arr[0])/2

    # Automatic reference points differ by the units of the observations
    if ref_point is None:
        ref_point = inflection + (0.4 if mass else 1.0)
    assert ref == pytest.approx(ref_point)

    # The slope is the log ratio of the survival probabilities per unit interval
    lower_sf, upper_sf = scipy.stats.gamma.sf([ref - 0.01, ref + 0.01], *params)
    expected = np.log10(lower_sf/upper_sf)/0.02
    assert slope == pytest.approx(expected, rel=1e-10)
    assert index == pytest.approx(1 + expected if mass else 10**expected, rel=1e-10)
    assert sign == (1 if mass else -1)
