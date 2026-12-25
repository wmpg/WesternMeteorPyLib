""" Widgets of the window of the MetSim GUI in which the fits are set up and run. """

from __future__ import print_function, division, absolute_import

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QColor
from PyQt5.QtWidgets import QComboBox, QGridLayout, QGroupBox, QLabel, QLineEdit, QPushButton, \
    QStyledItemDelegate, QTreeWidget, QTreeWidgetItem

from wmpl.Utils.Misc import precisionText, rangeTexts


# Parameters of the fit window by their group, with their description, the unit in which the GUI shows them,
#   the size of this unit in the units of the constants, and their format. The last group is the one of the
#   parameters of a fragmentation entry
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

# Columns of the table of the parameters. The last one is only shown with a result
COLUMN_NAME, COLUMN_UNIT, COLUMN_VALUE, COLUMN_PRIOR, COLUMN_MIN, COLUMN_MAX, COLUMN_RESULT = range(7)

# Columns of the table with the result of a run
RUN_NAME, RUN_UNIT, RUN_START, RUN_BEST, RUN_MEDIAN, RUN_RANGE = range(6)

# Style of the tables, and colors of the cells which can be edited, of the wrong ones, of the limits which are
#   not used, and of the errors and the results at a limit
TABLE_STYLE = "QAbstractItemView {background-color: #ececec; color: black}"
EDITABLE_COLOR = '#ffffff'
WRONG_COLOR = '#ffc9c9'
UNUSED_COLOR = '#a0a0a0'
RED_COLOR = '#d00000'

# Color of the medians and the ranges which only repeat the prior
PRIOR_COLOR = '#707070'

# Colors of the plots of the parameters, for the prior, and for the value in the GUI
PRIOR_FACE_COLOR = '#a9c7e8'
VALUE_COLOR = 'k'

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

        # Texts of the typed limits, or of the centre and the sigma of a normal prior. None if the default
        #   ones are used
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

        default = self.defaultValues()[i]
        self.typed[i] = None if text.strip() in ("", self.valueText(default)) else text.strip()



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

        return "" if value is None else precisionText(value/self.unit, self.value_format)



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
                values.append(float(text)*self.unit)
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
        texts = ["{:.7g}".format(number/self.unit) for number in values + [self.value]]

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
            6*self.fontMetrics().lineSpacing())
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
        lower, upper = [limit/parameter.unit for limit in parameter.limits()]
        axes = self.axes
        axes.set_axis_on()

        # Plot a logarithmic prior on a logarithmic axis, where it is uniform
        ticks = [lower, upper]
        if parameter.kind == 'norm':
            centre, sigma = (lower + upper)/2, (upper - lower)/6
            ticks.insert(1, centre)
            values = np.linspace(lower - sigma, upper + sigma, 200)
            axes.fill_between(values, np.exp(-0.5*((values - centre)/sigma)**2), color=PRIOR_FACE_COLOR)
            axes.set_xlim(values[0], values[-1])

        else:
            axes.fill_between([lower, upper], [1.0, 1.0], color=PRIOR_FACE_COLOR)
            if parameter.kind == 'log':
                margin = (upper/lower)**0.1
                axes.set_xscale('log')
                axes.set_xlim(lower/margin, upper*margin)
            else:
                margin = 0.1*(upper - lower)
                axes.set_xlim(lower - margin, upper + margin)

        axes.axvline(parameter.value/parameter.unit, color=VALUE_COLOR, linewidth=1.5)

        axes.set_ylim(0, 1.15)
        axes.set_yticks([])
        axes.set_ylabel("Probability", fontsize=8)
        axes.set_xlabel(parameter.unit_name, fontsize=8)
        axes.minorticks_off()
        axes.set_xticks(ticks)
        axes.set_xticklabels(["{:.4g}".format(tick) for tick in ticks], fontsize=8)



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

        self.setHeaderLabels(["Parameter", "Unit", "Start", "Best", "Median", "95% range"])
        self.setRootIsDecorated(False)
        self.setStyleSheet(TABLE_STYLE)
        for column in range(RUN_START, RUN_RANGE + 1):
            self.headerItem().setTextAlignment(column, Qt.AlignRight)

        # Folder, parameters and shown result of the run
        self.run_dir = None
        self.run_parameters = None
        self.summary = None



    def showRun(self, run_dir, summary):
        """ Show a run. The table is only changed if there is something new.

        Arguments:
            run_dir: [str] Path to the folder of the run, None if there is none.
            summary: [dict] Result of the run, see wmpl.Dynesty.FitRun.summarizeResults. None if there is no
                result yet.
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

        if (self.run_parameters is not None) and (summary != self.summary):
            self.summary = summary
            self.updateRows()



    def addRows(self):
        """ Add a row with the start value for every parameter. """

        for name, value in self.run_parameters.start.items():

            group, (label, unit_name, unit, value_format) = parameterDescription(name)
            if group != 'Main':
                label = "{:s} ({:s})".format(label, group)

            item = QTreeWidgetItem(self, [label, unit_name, precisionText(value/unit, value_format)])
            for column in range(RUN_START, RUN_RANGE + 1):
                item.setTextAlignment(column, Qt.AlignRight | Qt.AlignVCenter)

        for column in (RUN_NAME, RUN_UNIT):
            self.resizeColumnToContents(column)



    def updateRows(self):
        """ Show the result, and how far it is limited by the priors. """

        posterior = self.run_parameters.posterior(self.summary) if self.summary is not None else {}

        for i, (name, limits) in enumerate(self.run_parameters.limits.items()):

            item = self.topLevelItem(i)
            _, (_, unit_name, unit, value_format) = parameterDescription(name)

            texts, tool_tips = ["", "", ""], []
            colors = ['black', 'black', 'black']
            at_limit = None
            if name in posterior:

                # Show as many digits as the width of the range needs
                best, median, lower, upper = rangeTexts([value/unit for value in posterior[name]], \
                    value_format)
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

                tool_tips.append("The run allowed {:s} to {:s} {:s}{:s}".format(precisionText( \
                    limits[0]/unit, value_format), precisionText(limits[1]/unit, value_format), unit_name, \
                    " (+/-3 sigma of a normal prior)" if self.run_parameters.isNormal(name) else ""))

            for column, text, color in zip((RUN_BEST, RUN_MEDIAN, RUN_RANGE), texts, colors):
                item.setText(column, text)
                item.setForeground(column, QBrush(QColor(color)))

            item.setToolTip(RUN_RANGE, "\n".join(tool_tips))
            font = item.font(RUN_RANGE)
            font.setBold(at_limit is not None)
            item.setFont(RUN_RANGE, font)

        for column in range(RUN_START, RUN_RANGE + 1):
            self.resizeColumnToContents(column)
