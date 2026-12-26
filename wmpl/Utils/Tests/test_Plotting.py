""" Tests of the helpers for plots: the ticks of logarithmic axes and the labels of numbers.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_Plotting.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from wmpl.Utils.Plotting import logAxis, numberLabel



@pytest.mark.parametrize('lower, upper, limits, exponents', [
    (1e-12, 1e-10, (1e-12, 1e-10), [-12, -11, -10]),
    (3e-9, 2e-7, (3e-9, 2e-7), [-8, -7]),
    (2e-5, 4e-5, (1e-5, 1e-4), [-5, -4]),
    (5e-6, 1.1e-5, (1e-6, 1.1e-5), [-6, -5]),
    (6e-5, 2e-4, (6e-5, 1e-3), [-4, -3]),
    (1e-9, 1e-9, (1e-10, 1e-9), [-10, -9]),
    (1e-10, 1e-2, (1e-10, 1e-2), [-10, -7, -4])])
def testLogAxis(lower, upper, limits, exponents):
    """ A logarithmic axis has two to four powers of ten, and a short one is extended to the next one. """

    axis_limits, ticks = logAxis(lower, upper)
    assert np.allclose(axis_limits, limits, rtol=1e-9)
    assert np.allclose(np.log10(ticks), exponents)



def testNumberLabel():
    """ Only very small and large numbers are written with a power of ten, unless it is wanted for all. """

    for value, label in ((12.65, "12.65"), (0.05, "0.05"), (0, "0"), (1e4, "10000"), (1e-8, "$10^{-8}$"), \
        (1.8e-8, "$1.8\\times10^{-8}$"), (-2e6, "$-2\\times10^{6}$")):

        assert numberLabel(value) == label

    assert numberLabel(0.05, power=True) == "$5\\times10^{-2}$"
