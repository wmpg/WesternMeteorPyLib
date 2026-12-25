""" Tests of the miscellaneous helpers.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_Misc.py -v
"""

from __future__ import print_function, division, absolute_import

from wmpl.Utils.Misc import precisionText, rangeTexts, spreadText, valueText



def testSpreadTextWithAndWithoutTheSpread():
    """ A value is given with its spread in the same format, alone without a spread, and "None" without a
        value.
    """

    assert spreadText(11.07123, 0.0341, "{:.3f}") == "11.071 +/- 0.034"
    assert spreadText(11.07123, None, "{:.3f}") == "11.071"
    assert spreadText(None, 0.0341, "{:.3f}") == "None"



def testValueTextOfAValueAndOfNone():
    """ A value is given in its format, and a missing value as "None". """

    assert valueText(1.23456, "{:.2f}") == "1.23"
    assert valueText(None, "{:.2f}") == "None"
    assert valueText(0.0, "{:.1f}") == "0.0"



def testPrecisionTextKeepsSmallValues():
    """ A value is given in its format unless the format rounds away more than 1% of it, when it is given
        with six significant digits.
    """

    # Values which the format shows closely enough keep the format
    assert precisionText(180.0, "{:.3f}") == "180.000"
    assert precisionText(0.1234567, "{:.3f}") == "0.123"
    assert precisionText(1.2345678e-6, "{:.2e}") == "1.23e-06"
    assert precisionText(0.0, "{:.3f}") == "0.000"

    # Values which the format rounds away are given with six significant digits
    assert precisionText(3.2e-4, "{:.3f}") == "0.00032"
    assert precisionText(0.1645, "{:.1f}") == "0.1645"
    assert precisionText(-0.0123456789, "{:.2f}") == "-0.0123457"



def testRangeTextsShowTheWidthOfTheRange():
    """ The values are given in their format, with more digits if the range is too narrow for it. """

    assert rangeTexts([30.0, 29.5, 30.6], "{:.3f}") == ["30.000", "29.500", "30.600"]
    assert rangeTexts([13.8801, 13.8795, 13.8812], "{:.3f}") == ["13.8801", "13.8795", "13.8812"]
    assert rangeTexts([2.0123e-5, 2.0101e-5, 2.0149e-5], "{:.2e}") == ["2.0123e-05", "2.0101e-05", \
        "2.0149e-05"]

    # A small value keeps two significant digits next to a large one
    assert rangeTexts([0.0015, 0.0001, 0.00002, 0.0123], "{:.4f}") == ["0.0015", "0.0001", "2e-05", "0.0123"]
    assert rangeTexts([0.0, 0.00012, 0.0123], "{:.4f}") == ["0.0000", "0.00012", "0.0123"]

    # Equal values keep the format, and the number of digits is limited
    assert rangeTexts([5.0, 5.0], "{:.1f}") == ["5.0", "5.0"]
    assert rangeTexts([5.0, 5.0 + 1e-12], "{:.1f}", max_digits=4) == ["5.0000", "5.0000"]
