from __future__ import print_function, division, absolute_import

import numpy as np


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
