""" Tests of the miscellaneous helpers.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_Misc.py -v
"""

from __future__ import print_function, division, absolute_import

from wmpl.Utils.Misc import precisionText, spreadText, valueText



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
