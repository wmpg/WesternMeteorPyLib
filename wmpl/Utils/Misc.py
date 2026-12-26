from __future__ import print_function, division, absolute_import

import re

import numpy as np


# Units of a rough duration with their length (s), the largest value for which they are used, the value from
#   which on it is rounded more, and the steps to which it is rounded below and above it
DURATION_UNITS = (("min", 60.0, 90.0, 10.0, (1.0, 5.0)), ("h", 3600.0, 36.0, 5.0, (0.5, 1.0)), \
    ("days", 86400.0, np.inf, 5.0, (0.5, 1.0)))


def valueFormat(value_format, value, unc_format, unc, std_name, multi=None, deg=False, callable_val=None, \
    callable_ci=None):
    """ Returns the formatted value with an uncertanty an confidence interval, if the uncertanty is given.

    Arguments:
        value_format: [str] String format for the value.
        value: [float] Value to put in the format.
        unc_format: [str] String format for the uncertainty.
        unc: [MCUncertainties]
        std_name: [str] Name of the uncertanty attribute, e.g. if it is 'x', then the uncertanty is 
            stored in uncertainties.x.

    Keyword arguments:
        multi: [float] Uncertanty multiplier. None by default. This is used to scale the uncertanty to
            different units (e.g. from m/s to km/s). The multiplier is applied after the callable function.
        deg: [bool] Converet radians to degrees if True. False by default.
        callable_val: [function] Call this function on the provided value. None by default.
        callable_ci: [function] Call this function on the provided confidence interval. None by default.
        """


    # Convert value from radiants to degrees
    if deg:
        if multi is None:
            multi = 1.0

        multi *= np.degrees(1.0)


    # Apply callable_val function
    if callable_val is not None:
        value = callable_val(value)


    # Apply the value multiplier, if given
    if multi is not None:
        value *= multi


    # Format the value
    ret_str = value_format.format(value)


    # Add computed uncertainties
    if unc is not None:

        # Fetch the 1 sigma uncertainty
        sig_unc = getattr(unc, std_name)

        if multi is not None:
            sig_unc *= multi

        # Construct symmetrical 1 sigma uncertainty
        ret_str += " +/- " + unc_format.format(sig_unc)

        # Add confidence interval if available
        if hasattr(unc, std_name + "_ci"):

            # Get the confidence interval
            ci_l, ci_u = np.array(getattr(unc, std_name + "_ci"))

            if callable_ci is not None:
                ci_l = callable_ci(ci_l)
                ci_u = callable_ci(ci_u)

            if multi is not None:
                ci_l *= multi
                ci_u *= multi

            # Format confidence interval
            ret_str += ", {:d}% CI [{:s}, {:s}]".format(int(unc.ci), \
                value_format.format(ci_l), value_format.format(ci_u))


    return ret_str



def spreadText(value, sigma, value_format):
    """ A value with its standard deviation, when there is one, in the same format.

    Arguments:
        value: [float] The value, or None.
        sigma: [float] The standard deviation, or None.
        value_format: [str] The format of both, e.g. "{:.3f}".

    Return:
        [str] The text, e.g. "11.071 +/- 0.034", or "None" without a value.
    """

    if value is None:
        return "None"

    if sigma is None:
        return value_format.format(value)

    return (value_format + " +/- " + value_format).format(value, sigma)



def valueText(value, value_format):
    """ A value in its format, or "None" if there is no value.

    Arguments:
        value: [float] The value, or None.
        value_format: [str] The format, e.g. "{:.4f}".

    Return:
        [str] The text.
    """

    if value is None:
        return "None"

    return value_format.format(value)



def precisionText(value, value_format, rel_error=0.01, sig_digits=6):
    """ A value in its format, or with more significant digits if the format would round away more than the
        given fraction of the value, e.g. "0.00032" instead of "0.000" for "{:.3f}".

    Arguments:
        value: [float] The value.
        value_format: [str] The format, e.g. "{:.3f}".

    Keyword arguments:
        rel_error: [float] The largest error of the shown value, as a fraction of the value. 0.01 by default.
        sig_digits: [int] Number of significant digits if the format rounds away more. 6 by default.

    Return:
        [str] The text.
    """

    text = value_format.format(value)

    # Show more significant digits if the format rounds away too much of the value
    if abs(float(text) - value) > rel_error*abs(value):
        text = "{:.{:d}g}".format(value, sig_digits)

    return text



def plainFormat(value, value_format, lowest=0.001, highest=1e5):
    """ Replace a format with an exponent by one without it if the value has an ordinary size, with the same
        number of significant digits, e.g. "{:.2f}" instead of "{:.3e}" for 12.5.

    Arguments:
        value: [float] The value.
        value_format: [str] The format, e.g. "{:.3e}" or "{:.3f}".

    Keyword arguments:
        lowest: [float] Smallest absolute value without an exponent. 0.001 by default.
        highest: [float] Absolute value from which on the exponent is used again. 1e5 by default.

    Return:
        [str] The format, which stays the same if it has no exponent.
    """

    if (value_format[-2] != 'e') or (not lowest <= abs(value) < highest):
        return value_format

    # Count the digits after the point from the first digit of the value
    n_digits = int(value_format[3:-2]) - int(np.floor(np.log10(abs(value))))

    return "{{:.{:d}f}}".format(max(n_digits, 0))



def powerText(text):
    """ Write the exponent of a number as a power of ten, e.g. "1.80x10^-8" instead of "1.80e-08".

    Arguments:
        text: [str] The number.

    Return:
        [str] The number, which stays the same if it has no exponent.
    """

    return re.sub(r"^([+-]?[\d.]+)e([+-]?\d+)$", lambda match: "{:s}x10^{:d}".format(match.group(1), \
        int(match.group(2))), text, flags=re.IGNORECASE)



def readNumber(text):
    """ Read a number whose exponent can also be written as a power of ten, see powerText.

    Arguments:
        text: [str] The number, e.g. "1.8e-8", "1.8x10^-8" or "10^-8".

    Return:
        [float] The number. A ValueError is raised if it cannot be read.
    """

    text = re.sub(r"\s*[x*\u00d7]\s*10\^", "e", text.strip())

    return float(re.sub(r"^10\^", "1e", text))



def rangeTexts(values, value_format, max_digits=8):
    """ Values in the same format, with more digits if their range would have less than two significant ones,
        e.g. "13.8801" and "13.8812" instead of "13.880" and "13.881" for "{:.3f}". A value which would still
        be rounded by more than 5% is given with two significant digits.

    Arguments:
        values: [list of float] The values, e.g. the median and the limits of its range.
        value_format: [str] The format, which has to be "{:.Nf}" or "{:.Ne}" with a number N.

    Keyword arguments:
        max_digits: [int] The largest number of digits after the point. 8 by default.

    Return:
        [list of str] The texts.
    """

    n_digits, kind = int(value_format[3:-2]), value_format[-2]

    # Compute the digits which the range needs, counted from the first digit if there is an exponent
    width = max(values) - min(values)
    if width > 0:
        n_needed = 1 - int(np.floor(np.log10(width)))
        if kind == 'e':
            n_needed += int(np.floor(np.log10(np.max(np.abs(values)))))
        n_digits = max(n_digits, min(n_needed, max_digits))

    return [precisionText(value, "{{:.{:d}{:s}}}".format(n_digits, kind), rel_error=0.05, sig_digits=2) \
        for value in values]



def durationText(duration):
    """ Describe an elapsed time, e.g. "45 s", "12 min", "1 h 5 min" or "2 days 3 h".

    Arguments:
        duration: [float] The time (s).

    Return:
        [str] The text.
    """

    minutes = int(duration/60)
    if minutes < 1:
        return "{:d} s".format(int(duration))

    if minutes < 60:
        return "{:d} min".format(minutes)

    if minutes < 24*60:
        return "{:d} h {:d} min".format(*divmod(minutes, 60))

    days, hours = divmod(minutes//60, 24)

    return "{:d} day{:s} {:d} h".format(days, "" if days == 1 else "s", hours)



def durationRangeText(low, high):
    """ Describe a rough range of a duration, e.g. "10 to 25 min" or "50 min to 2 h". It is rounded so that it
        does not look more precise than it is.

    Arguments:
        low: [float] The shortest duration (s), which is rounded down.
        high: [float] The longest duration (s), which is rounded up.

    Return:
        [str] The text.
    """

    numbers, units = [], []
    for duration, roundFunc in ((low, np.floor), (high, np.ceil)):

        for unit, length, largest, coarse, steps in DURATION_UNITS:
            value = duration/length
            if value < largest:
                break

        step = steps[0] if value < coarse else steps[1]
        numbers.append(step*roundFunc(value/step))
        units.append(unit)

    if numbers[0] == 0:
        return "less than {:g} {:s}".format(max(numbers[1], 1.0), units[1])

    if (numbers[0], units[0]) == (numbers[1], units[1]):
        return "about {:g} {:s}".format(numbers[0], units[0])

    if units[0] == units[1]:
        return "{:g} to {:g} {:s}".format(*numbers, units[1])

    return "{:g} {:s} to {:g} {:s}".format(numbers[0], units[0], numbers[1], units[1])
