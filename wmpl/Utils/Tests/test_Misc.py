""" Tests of the miscellaneous helpers.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_Misc.py -v
"""

from __future__ import print_function, division, absolute_import

from wmpl.Utils.Misc import spreadText, valueText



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
