""" Tests of the miscellaneous helpers.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_Misc.py -v
"""

from __future__ import print_function, division, absolute_import

import pytest

from wmpl.Utils.Misc import durationRangeText, durationText, plainFormat, powerText, precisionText, \
    rangeTexts, readNumber, spreadText, valueText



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



def testPlainFormat():
    """ An ordinary value is given without an exponent, with the same number of significant digits, and very
        small or large ones keep the exponent.
    """

    for value, text in ((12.5, "12.50"), (62.51, "62.51"), (2.5, "2.500"), (12345.6, "12346"), \
        (0.0125, "0.01250"), (-12.5, "-12.50"), (2e-5, "2.000e-05"), (2.5e5, "2.500e+05"), \
        (0.0, "0.000e+00")):

        assert plainFormat(value, "{:.3e}").format(value) == text

    # Other formats stay the same
    assert plainFormat(12.5, "{:.1f}") == "{:.1f}"



def testPowersOfTen():
    """ An exponent is written as a power of ten, which can be read again, and other texts stay the same. """

    for text, power in (("1.80e-08", "1.80x10^-8"), ("-2e+05", "-2x10^5"), ("1E-10", "1x10^-10"), \
        ("12.65", "12.65"), ("one-2", "one-2"), ("", "")):

        assert powerText(text) == power

    for text, value in (("1.80x10^-8", 1.8e-8), (" 1.8 x 10^-8 ", 1.8e-8), ("1.8*10^-8", 1.8e-8), \
        ("10^-8", 1e-8), ("1.8e-8", 1.8e-8), ("12.65", 12.65)):

        assert readNumber(text) == value

    for text in ("", "fast", "x10^-8", "1.8x10"):
        with pytest.raises(ValueError):
            readNumber(text)



def testDurationText():
    """ An elapsed time is given in the units which are easy to read. """

    for duration, text in ((0.0, "0 s"), (59.9, "59 s"), (60, "1 min"), (3599, "59 min"), \
        (3600, "1 h 0 min"), (7*3600 + 65, "7 h 1 min"), (86400, "1 day 0 h"), (2.6*86400, "2 days 14 h")):

        assert durationText(duration) == text



def testDurationRangeText():
    """ A rough duration is rounded to the outside, more for a long one, and is given in the units which are
        easy to read.
    """

    for low, high, text in ((61, 200, "1 to 4 min"), (11*60, 22*60, "10 to 25 min"), \
        (50*60, 100*60, "50 min to 2 h"), (4*3600, 7.2*3600, "4 to 8 h"), (20, 50, "less than 1 min"), \
        (0, 0, "less than 1 min"), (30, 200, "less than 4 min"), (30*3600, 50*3600, "30 h to 2.5 days"), \
        (7*86400, 9.1*86400, "7 to 10 days"), (60, 60, "about 1 min")):

        assert durationRangeText(low, high) == text
