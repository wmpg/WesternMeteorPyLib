""" Widgets of the window of the MetSim GUI in which the fits are set up and run. """

from __future__ import print_function, division, absolute_import

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor
from PyQt5.QtWidgets import QCheckBox, QComboBox, QFrame, QGridLayout, QGroupBox, QHeaderView, QLabel, \
    QLineEdit, QPushButton, QScrollArea, QStyledItemDelegate, QTreeWidget, QTreeWidgetItem, QWidget

from wmpl.Utils.Misc import plainFormat, powerText, precisionText, rangeTexts, readNumber
from wmpl.Utils.Plotting import logAxis, numberLabel


# Parameters of the fit window by their group, with their description, the unit in which the GUI shows them,
#   the size of this unit in the units of the constants, and their format, with the ones of a fragmentation
#   entry at the end
FIT_PARAMETERS = {
    'Main': {
        'm_init': ("Mass", "kg", 1.0, "{:.3e}"),
        'v_init': ("Speed", "km/s", 1000.0, "{:.3f}"),
        'zenith_angle': ("Zenith angle", "deg", np.radians(1.0), "{:.3f}"),
        'rho': ("Bulk density", "kg/m^3", 1.0, "{:.0f}"),
        'sigma': ("Ablation coefficient", "kg/MJ", 1e-6, "{:.4f}"),
        'gamma': ("Drag coefficient", "", 1.0, "{:.3f}"),
        'rho_grain': ("Grain density", "kg/m^3", 1.0, "{:.0f}")},
    'Erosion': {
        'erosion_height_start': ("Start height", "km", 1000.0, "{:.3f}"),
        'erosion_coeff': ("Erosion coefficient", "kg/MJ", 1e-6, "{:.4f}"),
        'erosion_mass_index': ("Mass index", "", 1.0, "{:.3f}"),
        'erosion_mass_min': ("Smallest grain mass", "kg", 1.0, "{:.2e}"),
        'erosion_mass_max': ("Largest grain mass", "kg", 1.0, "{:.2e}"),
        'erosion_height_change': ("Change height", "km", 1000.0, "{:.3f}"),
        'erosion_rho_change': ("Bulk density after the change", "kg/m^3", 1.0, "{:.0f}"),
        'erosion_sigma_change': ("Ablation coeff. after the change", "kg/MJ", 1e-6, "{:.4f}"),
        'erosion_coeff_change': ("Erosion coeff. after the change", "kg/MJ", 1e-6, "{:.4f}")},
    'Disruption': {
        'compressive_strength': ("Compressive strength", "kPa", 1000.0, "{:.2f}"),
        'disruption_erosion_coeff': ("Erosion coefficient", "kg/MJ", 1e-6, "{:.4f}"),
        'disruption_mass_index': ("Mass index", "", 1.0, "{:.3f}"),
        'disruption_mass_min_ratio': ("Smallest fragment mass", "%", 0.01, "{:.3f}"),
        'disruption_mass_max_ratio': ("Largest fragment mass", "%", 0.01, "{:.3f}"),
        'disruption_mass_grain_ratio': ("Mass in grains", "%", 0.01, "{:.3f}")},
    'Entry': {
        'height': ("Height", "km", 1000.0, "{:.3f}"),
        'mass_percent': ("Mass", "%", 1.0, "{:.3f}"),
        'sigma': ("Ablation coefficient", "kg/MJ", 1e-6, "{:.4f}"),
        'gamma': ("Drag coefficient", "", 1.0, "{:.3f}"),
        'erosion_coeff': ("Erosion coefficient", "kg/MJ", 1e-6, "{:.4f}"),
        'grain_mass_min': ("Smallest grain mass", "kg", 1.0, "{:.2e}"),
        'grain_mass_max': ("Largest grain mass", "kg", 1.0, "{:.2e}"),
        'mass_index': ("Mass index", "", 1.0, "{:.3f}")}
    }

# Constants which are not fitted but change the simulation, in the same form, with a unit and a format only
#   for the ones with a number
OTHER_CONSTANTS = {
    'dt': ("Time step dt", "s", 1.0, "{:.4f}"),
    'h_init': ("Height h_init at which the simulation begins", "km", 1000.0, "{:.1f}"),
    'h_kill': ("Height h_kill at which the simulation ends", "km", 1000.0, "{:.1f}"),
    'v_kill': ("Speed v_kill at which the simulation ends", "km/s", 1000.0, "{:.1f}"),
    'm_kill': ("Mass m_kill at which a fragment ends", "kg", 1.0, "{:.1e}"),
    'len_kill': ("Length len_kill at which the simulation ends", "km", 1000.0, "{:.1f}"),
    'P_0m': ("Power P_0m of magnitude zero", "W", 1.0, "{:.0f}"),
    'shape_factor': ("Shape factor", "", 1.0, "{:.3f}"),
    'shape_change_coeff': ("Shape change coefficient", "", 1.0, "{:.3f}"),
    'lum_eff_type': ("Model of the luminous efficiency", "", 1.0, "{:.0f}"),
    'lum_eff': ("Luminous efficiency", "%", 1.0, "{:.3f}"),
    'erosion_on': ("Erosion", ),
    'disruption_on': ("Disruption", ),
    'fragmentation_on': ("Fragmentation", ),
    'fragmentation_entries': ("Fragmentation entries", ),
    'erosion_bins_per_10mass': ("Number of grain sizes", "", 1.0, "{:.0f}"),
    'erosion_grain_distribution': ("Distribution of the grains", ),
    'erosion_grain_fractions': ("Fractions of grains", ),
    'atm_density_model': ("Atmosphere density", ),
    'atm_table_ht': ("Atmosphere density", ),
    'atm_table_log10_rho': ("Atmosphere density", ),
    'dens_co': ("Atmosphere density", )
    }

# Columns of the table of the parameters, of which the last one is only shown with a result
COLUMN_NAME, COLUMN_UNIT, COLUMN_VALUE, COLUMN_PRIOR, COLUMN_MIN, COLUMN_MAX, COLUMN_RESULT = range(7)

# Columns of the table with the result of a run
RUN_NAME, RUN_BEST, RUN_MEDIAN, RUN_RANGE, RUN_START = range(5)

# Style of the tables, and colors of the cells which can be edited, of the wrong ones, of the limits which are
#   not used, and of the errors and the results at a limit
TABLE_STYLE = "QAbstractItemView {background-color: #ececec; color: black}"
EDITABLE_COLOR = '#ffffff'
WRONG_COLOR = '#ffc9c9'
UNUSED_COLOR = '#a0a0a0'
RED_COLOR = '#d00000'

# Color of the medians and the ranges which only repeat the prior
PRIOR_COLOR = '#707070'

# Colors of the plots of the parameters: the prior and the 95% range, the 68% range, the median, the best
#   solution, the value in the GUI, and the background of the search
PRIOR_FACE_COLOR = '#a9c7e8'
RANGE_COLOR = '#6699cc'
MEDIAN_COLOR = '#1f3f6f'
BEST_COLOR = '#d55e00'
VALUE_COLOR = 'k'
SEARCH_COLOR = '#ececec'

# Number of plots of the ranges next to each other, and the height of a plot in lines of text
LIVE_COLUMNS = 2
LIVE_PLOT_LINES = 5

# Largest number of plots which are all below each other
MAX_SINGLE_COLUMN = 3

# Largest height of a message (lines)
MESSAGE_LINES = 8

# Descriptions of the kinds of the priors
PRIOR_LABELS = {'uniform': "uniform", 'log': "logarithmic", 'norm': "normal"}

# Part of the range of a prior next to its limits in which the value of the start is close to the limit, and
#   the same for a normal prior in standard deviations from its centre
CLOSE_TO_LIMIT = 0.02
FAR_FROM_CENTRE = 2.0



class FixedCells(QStyledItemDelegate):
    def createEditor(self, parent, option, index):
        """ Do not edit the cells of a column. """

        return None



def parameterDescription(full_name):
    """ Find the group and the description of a parameter.

    Arguments:
        full_name: [str] Name of the parameter in the constants, e.g. m_init or height_EF0.

    Return:
        (group, description): [tuple] Name of the group, e.g. Main or EF0, and the description, see
            FIT_PARAMETERS.
    """

    # Import it here, as it imports the GUI
    from wmpl.Dynesty.Likelihood import splitFragmentationName

    name, entry_suffix = splitFragmentationName(full_name)
    if entry_suffix:
        return entry_suffix[1:], FIT_PARAMETERS['Entry'][name]

    group = [key for key in FIT_PARAMETERS if (key != 'Entry') and (name in FIT_PARAMETERS[key])][0]

    return group, FIT_PARAMETERS[group][name]



def isGrainMass(name):
    """ Check if a parameter is the smallest or the largest mass of the grains, which are always written as
        powers of ten and plotted on a logarithmic axis.

    Arguments:
        name: [str] Name of the parameter in the constants, e.g. erosion_mass_min or grain_mass_max_EF0.

    Return:
        [bool] True if it is one of them.
    """

    return name.startswith(('erosion_mass_min', 'erosion_mass_max', 'grain_mass_'))



def parameterFormat(name, value, value_format):
    """ Choose the format in which all values of a parameter are written.

    Arguments:
        name: [str] Name of the parameter in the constants.
        value: [float] Usual value of the parameter, in the unit in which it is shown.
        value_format: [str] Its format, see FIT_PARAMETERS.

    Return:
        [str] The format. It only has an exponent for very small and large values, and for the grains.
    """

    return value_format if isGrainMass(name) else plainFormat(value, value_format)



def numberText(value, value_format):
    """ Write a number in its format, with the exponent as a power of ten.

    Arguments:
        value: [float] The number.
        value_format: [str] The format, see parameterFormat.

    Return:
        [str] The text, e.g. "12.65" or "1.80x10^-8".
    """

    return powerText(precisionText(value, value_format))



def lowestOnLogAxis(lower, value):
    """ Find where a logarithmic axis begins if the lowest value can be zero, or below it for a normal prior.

    Arguments:
        lower: [float] The lowest value.
        value: [float] Value of the start.

    Return:
        [float] The lowest value, or one which is 100 times smaller than the start.
    """

    return lower if lower > 0 else 0.01*value



def parameterLogAxis(name, lower, upper):
    """ Choose the limits and the ticks of the logarithmic axis of a parameter. A range without two powers of
        ten has its ends as ticks, and only the axis of the grains is extended to the next powers of ten.

    Arguments:
        name: [str] Name of the parameter in the constants.
        lower: [float] The lowest value, which has to be above zero.
        upper: [float] The highest value.

    Return:
        (limits, ticks): [tuple] The limits, and the values of the ticks.
    """

    limits, ticks = logAxis(lower, upper)
    if (not isGrainMass(name)) and ((limits[0] < lower) or (limits[1] > upper)):
        limits = ticks = [lower, upper]

    return limits, ticks



def describeConstants(names, const):
    """ Name constants with their values.

    Arguments:
        names: [list of str] Names of the constants.
        const: [Constants object] The constants with the values.

    Return:
        [list of str] E.g. "Bulk density (start: 1000 kg/m^3)" for every constant.
    """

    parameters = {name: group[name] for key, group in FIT_PARAMETERS.items() if key != 'Entry' \
        for name in group}

    descriptions = []
    for name in names:

        label, *number = parameters.get(name) or OTHER_CONSTANTS.get(name, (name, ))
        if number:
            unit_name, unit, value_format = number
            value = getattr(const, name)/unit
            label += " (start: {:s})".format("{:s} {:s}".format(numberText(value, \
                parameterFormat(name, value, value_format)), unit_name).rstrip())

        elif isinstance(getattr(const, name, None), bool):
            label += " (start: {:s})".format("on" if getattr(const, name) else "off")

        descriptions.append(label)

    # Several constants can have the same description
    return list(dict.fromkeys(descriptions))



def parameterLabel(full_name):
    """ Name a parameter as in the fit window.

    Arguments:
        full_name: [str] Name of the parameter in the constants, e.g. m_init or height_EF0.

    Return:
        [str] The label with its group, e.g. "Mass" or "Height (EF0)".
    """

    group, description = parameterDescription(full_name)

    return description[0] if group == 'Main' else "{:s} ({:s})".format(description[0], group)



def runDescription(run_parameters, name):
    """ Find how a parameter of a run is written. All its values are written in the same way.

    Arguments:
        run_parameters: [RunParameters object] Parameters of the run.
        name: [str] Name of the parameter.

    Return:
        (label, unit_name, unit, value_format): [tuple] Description with the group and the unit, unit, size of
            the unit, and format.
    """

    _, (_, unit_name, unit, value_format) = parameterDescription(name)
    label = parameterLabel(name)
    if unit_name:
        label = "{:s}, {:s}".format(label, unit_name)

    return label, unit_name, unit, parameterFormat(name, run_parameters.start[name]/unit, value_format)



class FitParameter(object):
    def __init__(self, name, group, description, item, value, defaults, default_kind, tied_name=None):
        """ Parameter which can be fitted with its prior, and its row in the fit window.

        Arguments:
            name: [str] Name of the parameter in the constants, e.g. m_init or height_EF0.
            group: [str] Name of its group, e.g. Main or EF0.
            description: [tuple] Description, unit, size of the unit and format, see FIT_PARAMETERS.
            item: [QTreeWidgetItem] The row.
            value: [float] Value from which the fit starts, in the units of the constants.
            defaults: [tuple of float] Lowest and highest value which are used if no others are typed. None if
                they have to be typed. They are 3 sigma from the value for a normal prior.
            default_kind: [str] Kind of the prior which is used if no other one is chosen: 'uniform', 'log'
                or 'norm'.

        Keyword arguments:
            tied_name: [str] Name of the parameter to which this one is equal unless it is chosen. None by
                default.
        """

        self.name = name
        self.group = group
        self.label, self.unit_name, self.unit, self.value_format = description
        self.item = item
        self.value = value
        self.defaults = defaults
        self.default_kind = default_kind
        self.tied_name = tied_name

        self.resetPrior()



    def resetPrior(self):
        """ Take the usual prior of the parameter. """

        self.kind = self.default_kind

        # Texts of the typed limits, or of the centre and the sigma of a normal prior, None for the default
        #   ones
        self.typed = [None, None]



    def hasUsualPrior(self):
        """ Check if the prior was not changed.

        Return:
            [bool] True if it is the usual one.
        """

        return (self.kind == self.default_kind) and (self.typed == [None, None])



    def changeKind(self, kind):
        """ Choose the kind of the prior. The typed limits are kept if the new kind also has limits.

        Arguments:
            kind: [str] 'uniform', 'log' or 'norm'.
        """

        if (kind != self.kind) and ('norm' in (kind, self.kind)):
            self.typed = [None, None]

        self.kind = kind



    def typeValue(self, i, text):
        """ Take a typed value of the prior. The default one is taken again if it is empty or not changed.

        Arguments:
            i: [int] 0 for the lowest value or the centre, 1 for the highest value or the sigma.
            text: [str] The text.
        """

        text = powerText(text.strip())
        self.typed[i] = None if text in ("", self.valueText(self.defaultValues()[i])) else text



    def typeLimit(self, i, text):
        """ Take a typed limit from the table. A normal prior becomes a uniform one, as it has no limits.

        Arguments:
            i: [int] 0 for the lowest and 1 for the highest value.
            text: [str] The text.
        """

        if self.kind == 'norm':

            # Do nothing if the text was not changed
            shown = self.shownLimits()
            if text.strip() == self.valueText(shown[i]):
                return None

            # Keep the other limit as it was shown
            usual = self.hasUsualPrior()
            self.changeKind('uniform')
            if not usual:
                self.typed = [self.valueText(limit) or None for limit in shown]

        self.typeValue(i, text)



    def fullLabel(self):
        """ Describe the parameter together with its group.

        Return:
            [str] E.g. "Mass" or "Height (EF0)".
        """

        return self.label if self.group == 'Main' else "{:s} ({:s})".format(self.label, self.group)



    def valueText(self, value):
        """ Write a value in the unit of the GUI.

        Arguments:
            value: [float] Value in the units of the constants, None if there is none.

        Return:
            [str] The text.
        """

        if value is None:
            return ""

        # Write all values of the parameter in the same way
        return numberText(value/self.unit, parameterFormat(self.name, self.value/self.unit, \
            self.value_format))



    def isChosen(self):
        """ Check if the parameter is ticked.

        Return:
            [bool] True if it is fitted.
        """

        return self.item.checkState(COLUMN_NAME) == Qt.Checked



    def defaultValues(self):
        """ Take the values of the prior which are used if no others are typed.

        Return:
            [tuple of float] Lowest and highest value, or the centre and the sigma of a normal prior. None if
                they have to be typed.
        """

        if self.kind != 'norm':
            return self.defaults

        if None in self.defaults:
            return self.value, None

        # Take a normal prior which is inside of the default limits
        distance = min(self.value - self.defaults[0], self.defaults[1] - self.value)
        if (self.default_kind == 'norm') or (distance <= 0):
            distance = (self.defaults[1] - self.defaults[0])/2

        return self.value, distance/3



    def priorValues(self):
        """ Read the values of the prior.

        Return:
            [list of float] Lowest and highest value, or the centre and the sigma of a normal prior, in the
                units of the constants. An error with a description is raised if they cannot be read.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.Likelihood import isPhysicalValue

        names = ("centre", "sigma") if self.kind == 'norm' else ("lowest value", "highest value")

        values = []
        for i, (text, default, name) in enumerate(zip(self.typed, self.defaultValues(), names)):

            if text is None:
                if default is None:
                    raise ValueError("Type the {:s} of: {:s}.".format(name, self.fullLabel()))
                values.append(default)
                continue

            try:
                values.append(readNumber(text)*self.unit)
            except ValueError:
                raise ValueError("The {:s} of {:s} is not a number: {:s}".format(name, self.fullLabel(), \
                    text))

            if name == "sigma":
                possible = 0 < values[-1] < np.inf
            else:
                possible = isPhysicalValue(self.name, values[-1])

            if not possible:
                raise ValueError("The {:s} of {:s} is not possible: {:s}".format(name, self.fullLabel(), \
                    text))

        return values



    def shownLimits(self):
        """ Take the limits of the values which are allowed, without a check if they can be used.

        Return:
            [list of float] Lowest and highest value, which are 3 sigma from the centre of a normal prior.
                None if they cannot be read.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitPriors import NORMAL_PRIOR_LIMIT

        # Take the exact limits of the usual prior
        if self.hasUsualPrior():
            return list(self.defaults)

        try:
            values = self.priorValues()
        except ValueError:
            return [None, None]

        if self.kind == 'norm':
            centre, sigma = values
            return [centre - NORMAL_PRIOR_LIMIT*sigma, centre + NORMAL_PRIOR_LIMIT*sigma]

        return values



    def limits(self):
        """ Read the lowest and the highest value of the prior, and check them.

        Return:
            [tuple of float] The limits in the units of the constants, which are 3 sigma from the centre of a
                normal prior. An error with a description is raised if they cannot be used.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitPriors import isInRange

        values = self.priorValues()
        limits = self.shownLimits()
        texts = [powerText("{:.7g}".format(number/self.unit)) for number in values + [self.value]]

        # The name of the sigma and the mean are not in the files, which are read by their order
        if (self.kind == 'norm') and (values[1] >= values[0]):
            raise ValueError("The sigma of {:s}, {:s}, is not below the centre, {:s}.".format( \
                self.fullLabel(), texts[1], texts[0]))

        if (self.kind == 'log') and (limits[0] <= 0):
            raise ValueError("The logarithmic prior of {:s} has to begin above zero. Choose a uniform one " \
                "to begin at zero.".format(self.fullLabel()))

        if limits[0] >= limits[1]:
            raise ValueError("The lowest value of {:s}, {:s}, is not below the highest one, {:s}.".format( \
                self.fullLabel(), *texts[:2]))

        if not isInRange(self.value, *limits):
            if self.kind == 'norm':
                raise ValueError("The value of {:s} now, {:s}, is more than 3 sigma from the centre of the " \
                    "prior, {:s}.".format(self.fullLabel(), texts[2], texts[0]))
            raise ValueError("The range of {:s} from {:s} to {:s} does not include the value now, " \
                "{:s}.".format(self.fullLabel(), *texts))

        return tuple(limits)



    def chosenPrior(self):
        """ Take the prior for the fit.

        Return:
            [tuple] Lowest and highest value and the kind of the prior, or the centre, the sigma and 'norm',
                see wmpl.Dynesty.FitPriors.priorsFromConstants. None if the usual one is used. An error with a
                description is raised if it cannot be used.
        """

        self.limits()

        return None if self.hasUsualPrior() else tuple(self.priorValues()) + (self.kind, )



    def describePrior(self):
        """ Describe the prior in words.

        Return:
            [str] E.g. "uniform, 85 to 90 km". An error with a description is raised if it cannot be used.
        """

        self.limits()
        texts = [typed or self.valueText(value) for typed, value in zip(self.typed, self.priorValues())]

        return "{:s}, {:s} {:s} {:s} {:s}".format(PRIOR_LABELS[self.kind], texts[0], \
            "+/-" if self.kind == 'norm' else "to", texts[1], self.unit_name).rstrip()



    def limitWarning(self):
        """ Warn if the value of the start is close to the end of the values which are allowed.

        Return:
            [str] The warning, empty if there is none. An error with a description is raised if the prior
                cannot be used.
        """

        limits = np.array(self.limits())
        value = self.value

        if self.kind == 'norm':

            centre, sigma = self.priorValues()
            distance = (value - centre)/sigma
            if abs(distance) > FAR_FROM_CENTRE:
                return "The value now is {:.1f} sigma from the centre, so the fit is pulled away from " \
                    "it.".format(abs(distance))

            return ""

        if self.kind == 'log':
            limits, value = np.log10(limits), np.log10(value)

        position = (value - limits[0])/(limits[1] - limits[0])
        for side, distance in (("lowest", position), ("highest", 1 - position)):
            if distance < CLOSE_TO_LIMIT:
                return "The value now is at the {:s} value, so better ones can be outside of the " \
                    "range.".format(side)

        return ""



    def update(self):
        """ Update the prior in the row. """

        problem = ""
        try:
            self.limits()
        except ValueError as e:
            problem = str(e)

        self.item.setText(COLUMN_PRIOR, PRIOR_LABELS[self.kind])

        limits = self.shownLimits() if self.kind == 'norm' else self.defaults
        for i, column in enumerate((COLUMN_MIN, COLUMN_MAX)):

            typed = (self.typed[i] is not None) and (self.kind != 'norm')
            self.item.setText(column, self.typed[i] if typed else self.valueText(limits[i]))

            wrong = bool(problem) and (typed or self.isChosen() or (self.kind == 'norm'))
            self.item.setBackground(column, QBrush(QColor(WRONG_COLOR if wrong else EDITABLE_COLOR)))
            self.item.setToolTip(column, problem or "{:s}Click twice to change it. Delete the text to get " \
                "the default value back.".format("3 sigma from the centre. " if self.kind == 'norm' else ""))

        # Show in bold what was changed
        for column, changed in ((COLUMN_PRIOR, self.kind != self.default_kind), \
            (COLUMN_MIN, self.typed[0] is not None), (COLUMN_MAX, self.typed[1] is not None)):

            font = self.item.font(column)
            font.setBold(changed)
            self.item.setFont(column, font)
            self.item.setForeground(column, QBrush(QColor('black' if self.isChosen() else UNUSED_COLOR)))



    def showResult(self, value, limit=None):
        """ Show the value of the fit in the row.

        Arguments:
            value: [float] Value in the units of the constants, None if there is none.

        Keyword arguments:
            limit: [str] 'min' or 'max' if the value is at a limit of the allowed values. None by default.
        """

        self.item.setText(COLUMN_RESULT, self.valueText(value))
        self.item.setForeground(COLUMN_RESULT, QBrush(QColor('black' if limit is None else RED_COLOR)))
        self.item.setToolTip(COLUMN_RESULT, "" if limit is None else "At the {:s} value of its range, so " \
            "the best value can be outside of it".format("lowest" if limit == 'min' else "highest"))

        font = self.item.font(COLUMN_RESULT)
        font.setBold(limit is not None)
        self.item.setFont(COLUMN_RESULT, font)



class PriorBox(QGroupBox):
    def __init__(self, updateFunc):
        """ Box in which the prior of one parameter is chosen and plotted.

        Arguments:
            updateFunc: [function] Function called without arguments after every change.
        """

        QGroupBox.__init__(self, "Prior")

        self.updateFunc = updateFunc
        self.parameter = None

        self.kind_box = QComboBox()
        for kind, label in PRIOR_LABELS.items():
            self.kind_box.addItem(label, kind)
        self.kind_box.setToolTip("Uniform: all values between the limits are equally likely.\nLogarithmic: " \
            "the same for the logarithm, for values which are only known by their order of magnitude." \
            "\nNormal: values close to the centre are more likely, for values which were measured in " \
            "another way.")
        self.kind_box.activated.connect(self.kindChanged)

        self.reset_button = QPushButton("Reset")
        self.reset_button.setToolTip("Take the usual prior of this parameter")
        self.reset_button.clicked.connect(self.resetPrior)

        layout = QGridLayout(self)
        layout.addWidget(QLabel("Type"), 0, 0)
        layout.addWidget(self.kind_box, 0, 1)
        layout.addWidget(self.reset_button, 0, 2)
        layout.setColumnStretch(1, 1)

        # The labels change with the kind of the prior
        self.value_labels, self.value_boxes, self.unit_labels = [], [], []
        for i in range(2):

            self.value_labels.append(QLabel())
            self.value_boxes.append(QLineEdit())
            self.unit_labels.append(QLabel())
            self.value_boxes[i].editingFinished.connect(lambda i=i: self.valueTyped(i))
            for column, widget in enumerate((self.value_labels[i], self.value_boxes[i], self.unit_labels[i])):
                layout.addWidget(widget, 1 + i, column)

        self.canvas = FigureCanvasQTAgg(Figure(facecolor='none', tight_layout={'pad': 0.5}))
        self.canvas.setStyleSheet("background-color: transparent")
        self.canvas.setMinimumSize(30*self.fontMetrics().averageCharWidth(), \
            5*self.fontMetrics().lineSpacing())
        self.axes = self.canvas.figure.add_subplot(111)
        layout.addWidget(self.canvas, 3, 0, 1, 3)
        layout.setRowStretch(3, 1)

        self.note_label = QLabel()
        self.note_label.setWordWrap(True)
        self.note_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.note_label.setMinimumHeight(2*self.fontMetrics().lineSpacing())
        layout.addWidget(self.note_label, 4, 0, 1, 3)

        self.showParameter(None)



    def showParameter(self, parameter):
        """ Show the prior of a parameter.

        Arguments:
            parameter: [FitParameter object] The parameter, None if no one is selected.
        """

        self.parameter = parameter

        for widget in [self.kind_box, self.reset_button] + self.value_boxes:
            widget.setEnabled(parameter is not None)

        self.axes.clear()
        self.axes.set_axis_off()

        if parameter is None:
            self.setTitle("Prior")
            for widget in self.value_labels + self.value_boxes + self.unit_labels:
                widget.setText("")
            self.note_label.setText("Select a parameter in the table to see its prior.")
            self.note_label.setStyleSheet("")
            self.canvas.draw_idle()
            return None

        self.setTitle("Prior of: {:s}".format(parameter.fullLabel()))
        self.kind_box.setCurrentIndex(self.kind_box.findData(parameter.kind))
        self.reset_button.setEnabled(not parameter.hasUsualPrior())

        # Show the typed values in bold
        labels = ("Centre", "Sigma") if parameter.kind == 'norm' else ("Lowest", "Highest")
        for i, default in enumerate(parameter.defaultValues()):

            typed = parameter.typed[i]
            self.value_labels[i].setText(labels[i])
            self.unit_labels[i].setText(parameter.unit_name)
            self.value_boxes[i].setText(parameter.valueText(default) if typed is None else typed)

            font = self.value_boxes[i].font()
            font.setBold(typed is not None)
            self.value_boxes[i].setFont(font)

        # Say what is wrong
        try:
            note, color = parameter.limitWarning(), RED_COLOR
            if not note:
                note, color = "The black line is the value in the GUI, from which the fit starts.", 'black'
            self.plotPrior()

        except ValueError as e:
            note, color = str(e), RED_COLOR

        self.note_label.setText(note)
        self.note_label.setStyleSheet("color: {:s}".format(color) if color == RED_COLOR else "")
        self.canvas.draw_idle()



    def plotPrior(self):
        """ Plot the probability of the values, and the value of the start. """

        parameter = self.parameter
        lower, upper, value = [number/parameter.unit for number in parameter.limits() + (parameter.value, )]
        axes = self.axes
        axes.set_axis_on()

        # Plot a logarithmic prior on a logarithmic axis, where it is uniform
        if (parameter.kind == 'log') or isGrainMass(parameter.name):
            limits, ticks = parameterLogAxis(parameter.name, lowestOnLogAxis(lower, value), upper)
            margin = (limits[1]/limits[0])**0.08
            values = np.geomspace(limits[0]/margin, limits[1]*margin, 200)
            axes.set_xscale('log')

        else:
            margin = 0.1*(upper - lower)
            values = np.linspace(lower - margin, upper + margin, 200)
            ticks = [lower, upper] if parameter.kind != 'norm' else [lower, (lower + upper)/2, upper]

        if parameter.kind == 'norm':
            centre, sigma = (lower + upper)/2, (upper - lower)/6
            axes.fill_between(values, np.exp(-0.5*((values - centre)/sigma)**2), color=PRIOR_FACE_COLOR)
        else:
            axes.fill_between([max(lower, values[0]), upper], [1.0, 1.0], color=PRIOR_FACE_COLOR)

        axes.set_xlim(values[0], values[-1])
        axes.axvline(value, color=VALUE_COLOR, linewidth=1.5)

        axes.set_ylim(0, 1.15)
        axes.set_yticks([])
        axes.set_ylabel("Probability", fontsize=8)
        axes.set_xlabel(parameter.unit_name, fontsize=8)
        axes.minorticks_off()
        axes.set_xticks(ticks)
        axes.set_xticklabels([numberLabel(tick, power=isGrainMass(parameter.name)) for tick in ticks], \
            fontsize=8)



    def kindChanged(self, index):
        """ Take the chosen kind of the prior. """

        self.parameter.changeKind(self.kind_box.itemData(index))
        self.updateFunc()



    def valueTyped(self, i):
        """ Take a typed value of the prior.

        Arguments:
            i: [int] Number of the box.
        """

        # The signal is also sent if the box is only left
        if self.parameter is None:
            return None

        typed = list(self.parameter.typed)
        self.parameter.typeValue(i, self.value_boxes[i].text())
        if self.parameter.typed != typed:
            self.updateFunc()



    def resetPrior(self, event):
        """ Take the usual prior again. """

        self.parameter.resetPrior()
        self.updateFunc()



class RunTable(QTreeWidget):
    def __init__(self):
        """ Table with the best values, the medians and the 95% ranges of the parameters of a run. """

        QTreeWidget.__init__(self)

        self.setHeaderLabels(["Parameter", "Best", "Median", "95% range", "Start"])
        self.setRootIsDecorated(False)
        self.setStyleSheet(TABLE_STYLE)
        for column in range(RUN_BEST, RUN_START + 1):
            self.headerItem().setTextAlignment(column, Qt.AlignRight)

        # Keep the ranges next to the medians
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(QHeaderView.ResizeToContents)

        self.setMinimumHeight(5*self.fontMetrics().lineSpacing())

        # Folder, parameters and shown result of the run, and if it still changes
        self.run_dir = None
        self.run_parameters = None
        self.summary = None
        self.preliminary = False



    def showRun(self, run_dir, summary, preliminary=False):
        """ Show a run. The table is only changed if there is something new.

        Arguments:
            run_dir: [str] Path to the folder of the run, None if there is none.
            summary: [dict] Result of the run, see wmpl.Dynesty.FitRun.summarizeResults. None if there is no
                result yet.

        Keyword arguments:
            preliminary: [bool] The run has not finished, so the values still change. False by default.
        """

        # Import it here, as it imports the GUI
        from wmpl.Dynesty.FitRun import RunParameters

        if run_dir != self.run_dir:

            self.clear()
            self.run_dir, self.run_parameters, self.summary = run_dir, None, None

            # Try again at the next update if the files cannot be read now
            if run_dir is not None:
                try:
                    self.run_parameters = RunParameters(run_dir)
                except (OSError, KeyError, ValueError):
                    self.run_dir = None
                    return None

                self.addRows()

        if (self.run_parameters is not None) and ((summary, preliminary) != (self.summary, \
            self.preliminary)):

            self.summary, self.preliminary = summary, preliminary
            self.headerItem().setText(RUN_RANGE, "95% so far" if preliminary else "95% range")
            self.updateRows()



    def addRows(self):
        """ Add a row with the start value for every parameter. """

        for name, value in self.run_parameters.start.items():

            label, _, unit, value_format = runDescription(self.run_parameters, name)
            item = QTreeWidgetItem(self, [label, "", "", "", numberText(value/unit, value_format)])
            for column in range(RUN_BEST, RUN_START + 1):
                item.setTextAlignment(column, Qt.AlignRight | Qt.AlignVCenter)



    def updateRows(self):
        """ Show the result, and how far it is limited by the priors. """

        posterior = self.run_parameters.posterior(self.summary) if self.summary is not None else {}

        for i, (name, limits) in enumerate(self.run_parameters.limits.items()):

            item = self.topLevelItem(i)
            _, unit_name, unit, value_format = runDescription(self.run_parameters, name)

            texts, tool_tips = ["", "", ""], []
            colors = 3*[PRIOR_COLOR if self.preliminary else 'black']
            at_limit = None
            if name in posterior:

                # Show as many digits as the width of the range needs
                best, median, lower, upper = [powerText(text) for text in rangeTexts([value/unit for value \
                    in posterior[name]], value_format)]
                texts = [best, median, "{:s} to {:s}".format(lower, upper)]

                # Do not let a range which was already known look like a measurement
                at_limit = self.summary[name]['at_limit']
                if self.summary[name]['repeats_prior']:
                    at_limit = None
                    texts[2] += " (prior)"
                    colors[1:] = [PRIOR_COLOR, PRIOR_COLOR]
                    tool_tips.append("The range is about as wide as 95% of what was allowed, so the fitted " \
                        "data say nothing new about this parameter")

                if at_limit is not None:
                    colors[2] = RED_COLOR
                    tool_tips.append("The range reaches the {:s} value which was allowed, so the " \
                        "observations do not limit it there".format("lowest" if at_limit == 'min' else \
                        "highest"))

                tool_tips.append("The run allowed {:s} to {:s} {:s}{:s}".format(numberText(limits[0]/unit, \
                    value_format), numberText(limits[1]/unit, value_format), unit_name, \
                    " (+/-3 sigma of a normal prior)" if self.run_parameters.isNormal(name) else ""))

            for column, text, color in zip((RUN_BEST, RUN_MEDIAN, RUN_RANGE), texts, colors):
                item.setText(column, text)
                item.setForeground(column, QBrush(QColor(color)))

            item.setToolTip(RUN_RANGE, "\n".join(tool_tips))
            font = item.font(RUN_RANGE)
            font.setBold(at_limit is not None)
            item.setFont(RUN_RANGE, font)



class MessageArea(QScrollArea):
    def __init__(self):
        """ Message which is as high as its text. It can be scrolled if it is longer than MESSAGE_LINES, so
            that it does not cover anything.
        """

        QScrollArea.__init__(self)

        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidgetResizable(True)
        self.setWidget(self.label)



    def showText(self, text):
        """ Show a text, or hide the area if there is none.

        Arguments:
            text: [str] The text.
        """

        self.label.setText(text)
        self.setVisible(bool(text))
        self.fitHeight()



    def fitHeight(self):
        """ Make the area as high as the text, up to MESSAGE_LINES. It is only lower in a small window. """

        line_height = self.fontMetrics().lineSpacing()

        # An empty label has no height
        height = min(max(self.label.heightForWidth(self.viewport().width()), 0), MESSAGE_LINES*line_height)
        self.setMinimumHeight(min(height, 2*line_height))
        self.setMaximumHeight(height)



    def resizeEvent(self, event):
        """ Fit the height to the new width. """

        QScrollArea.resizeEvent(self, event)
        self.fitHeight()



class LivePlots(QWidget):
    def __init__(self):
        """ Plots of the ranges of the parameters during a run, one for every parameter. """

        QWidget.__init__(self)

        self.note_label = QLabel()
        self.note_label.setWordWrap(True)

        self.zoom_checkbox = QCheckBox("Zoom in")
        self.zoom_checkbox.setToolTip("Show the ranges of now, and not the whole ranges of the priors")
        self.zoom_checkbox.toggled.connect(lambda checked: self.plotRanges())

        self.canvas = FigureCanvasQTAgg(Figure(facecolor='none'))
        self.canvas.setStyleSheet("background-color: transparent")
        self.canvas.mpl_connect('resize_event', lambda event: self.placePlots())

        # Scroll the plots with the wheel of the mouse
        self.canvas.wheelEvent = lambda event: event.ignore()

        scroll_area = QScrollArea()
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setWidget(self.canvas)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll_area.setMinimumWidth(45*self.fontMetrics().averageCharWidth())

        self.legend_label = QLabel("Blue: 95%, 68%, median. <span style='color: {:s}'>Orange</span>: best. " \
            "Dotted: start. Grey: prior.".format(BEST_COLOR))
        self.legend_label.setWordWrap(True)
        for widget in (self.legend_label, self.zoom_checkbox):
            widget.hide()

        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.note_label, 0, 0)
        layout.addWidget(self.zoom_checkbox, 0, 1, Qt.AlignTop)
        layout.addWidget(scroll_area, 1, 0, 1, 2)
        layout.addWidget(self.legend_label, 2, 0, 1, 2)
        layout.setColumnStretch(0, 1)
        layout.setRowStretch(1, 1)

        # Parameters and history of the shown run, and the ranges relative to the ground at every time
        self.run_parameters = None
        self.records = []
        self.ranges = {}

        # Number of plots next to each other
        self.n_columns = LIVE_COLUMNS



    def showRun(self, run_parameters, records, finished=False):
        """ Show the history of a run. The plots are only changed if there is something new.

        Arguments:
            run_parameters: [RunParameters object] Parameters of the run, None if there is none.
            records: [list of dict] The history, see wmpl.Dynesty.FitProgress.RunProgress.

        Keyword arguments:
            finished: [bool] The run has finished. False by default.
        """

        if run_parameters is None:
            records = []

        if not records:
            text = "There are no ranges of this run to plot" if finished else \
                "The ranges of the parameters are plotted here during a run"
        elif finished:
            text = "Ranges during the search (grey) and after it"
        elif records[-1]['explored']:
            text = "The search (grey) is finished, final samples"
        else:
            text = "<b>Preliminary:</b> not excluded by the search yet"

        if text != self.note_label.text():
            self.note_label.setText(text)

        if (run_parameters is self.run_parameters) and (records == self.records):
            return None

        # Convert only the new records, as this takes some time
        ranges = self.ranges if run_parameters is self.run_parameters else {}
        self.ranges = {record['time']: ranges.get(record['time']) or \
            run_parameters.recordRelativeToGround(record) for record in records}

        self.run_parameters, self.records = run_parameters, records
        for widget in (self.legend_label, self.zoom_checkbox):
            widget.setVisible(bool(records))
        self.plotRanges()



    def plotRanges(self):
        """ Plot the ranges of all parameters against the time. """

        figure = self.canvas.figure
        figure.clear()

        names = list(self.run_parameters.start) if self.records else []
        self.n_columns = 1 if len(names) <= MAX_SINGLE_COLUMN else LIVE_COLUMNS
        n_rows = int(np.ceil(len(names)/self.n_columns))
        self.canvas.setMinimumHeight(n_rows*LIVE_PLOT_LINES*self.fontMetrics().lineSpacing())

        # Choose a readable unit of the time
        times = np.array([record['time'] for record in self.records])
        time_unit, time_label = (3600.0, "h") if len(times) and (times[-1] > 7200) else (60.0, "min")
        searching = np.array([not record['explored'] for record in self.records], dtype=bool)

        for i, name in enumerate(names):

            axes = figure.add_subplot(n_rows, self.n_columns, i + 1)
            label, _, unit, _ = runDescription(self.run_parameters, name)

            lower, lower_68, median, upper_68, upper, best = np.transpose([self.ranges[record['time']][name] \
                for record in self.records])/unit
            axes.fill_between(times/time_unit, lower, upper, color=PRIOR_FACE_COLOR, linewidth=0)
            axes.fill_between(times/time_unit, lower_68, upper_68, color=RANGE_COLOR, linewidth=0)
            axes.plot(times/time_unit, median, color=MEDIAN_COLOR, linewidth=1.5)
            axes.plot(times/time_unit, best, color=BEST_COLOR, linewidth=1.0)
            axes.axhline(self.run_parameters.start[name]/unit, color=VALUE_COLOR, linewidth=0.8, \
                linestyle=':')

            # Mark the time of the search
            if np.any(searching) and (not searching[-1]):
                axes.axvspan(times[0]/time_unit, times[searching][-1]/time_unit, color=SEARCH_COLOR, \
                    zorder=-1)

            # Show the range of the prior, or the last ranges with some space around them
            prior_limits = [limit/unit for limit in self.run_parameters.limits[name]]
            limits = prior_limits
            logarithmic = isGrainMass(name) or self.run_parameters.isLogarithmic(name)
            if self.zoom_checkbox.isChecked():
                margin = 0.5*(upper[-1] - lower[-1])
                limits = [max(limits[0], lower[-1] - margin), min(limits[1], upper[-1] + margin)]

            # Mark the ends of the prior if the axis is longer
            ticks = limits
            if logarithmic:
                for limit in prior_limits:
                    axes.axhline(limit, color=UNUSED_COLOR, linewidth=0.8)
                axes.set_yscale('log')
                limits, ticks = parameterLogAxis(name, lowestOnLogAxis(limits[0], \
                    self.run_parameters.start[name]/unit), limits[1])

            axes.minorticks_off()
            axes.set_ylim(*limits)
            axes.set_yticks(ticks)
            axes.set_yticklabels([numberLabel(tick, power=isGrainMass(name)) for tick in ticks], fontsize=8)

            # Keep the labels at the ends away from the title and the next plot
            for tick_label, tick in zip(axes.get_yticklabels(), ticks):
                tick_label.set_verticalalignment({limits[0]: 'bottom', limits[1]: 'top'}.get(tick, 'center'))

            axes.set_xlim(times[0]/time_unit, max(times[-1], times[0] + 1.0)/time_unit)
            axes.tick_params(axis='x', labelsize=8)
            axes.set_title(label, fontsize=9, pad=3, loc='right')

            # The plots of a column have the same times
            if i >= len(names) - self.n_columns:
                axes.set_xlabel("Time ({:s})".format(time_label), fontsize=8, labelpad=1)
            else:
                axes.set_xticklabels([])

        self.placePlots()



    def placePlots(self):
        """ Leave space for the labels around the plots, which have the same size in a window of any size. """

        width, height = max(self.canvas.width(), 1), max(self.canvas.height(), 1)
        line, char = self.fontMetrics().lineSpacing(), self.fontMetrics().averageCharWidth()

        n_rows = max(int(np.ceil(len(self.canvas.figure.axes)/self.n_columns)), 1)
        margins = {'left': 8*char/width, 'right': 1 - 2*char/width, 'top': 1 - 1.3*line/height, \
            'bottom': 2.0*line/height}
        if (margins['left'] < margins['right']) and (margins['bottom'] < margins['top']):

            # The space between the plots is given relative to their mean size
            plot_width = (width - 10*char - 9*char*(self.n_columns - 1))/self.n_columns
            plot_height = (height - 3.3*line - 1.8*line*(n_rows - 1))/n_rows
            self.canvas.figure.subplots_adjust(wspace=max(9*char/plot_width, 0), \
                hspace=max(1.8*line/plot_height, 0), **margins)

        self.canvas.draw_idle()
