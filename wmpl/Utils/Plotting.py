""" Functions for plotting purposes. """

from __future__ import absolute_import, print_function, division

import os

import numpy as np
from matplotlib import cm
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

from wmpl.Config import config
from wmpl.Utils.OSTools import mkdirP




def saveImage(file_path, img, vmin=None, vmax=None, cmap=None, format=None, origin=None):
    """ Save numpy array to disk as image. """

    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
    from matplotlib.figure import Figure

    fig = Figure(figsize=img.shape[::-1], dpi=1, frameon=False)
    FigureCanvas(fig)
    fig.figimage(img, cmap=cmap, vmin=vmin, vmax=vmax, origin=origin)
    fig.savefig(file_path, dpi=1, format=format)
    fig.clf()
    del fig




def savePlot(plt_handle, file_path, output_dir='.', kwargs=None):
    """ Saves the plot to the given file path, with the DPI defined in configuration. 

    Arguments:
        plt_handle: [object] handle to the plot to the saved (usually 'plt' in the main program)
        file_path: [string] file name and path to which the plot will be saved

    Keyword arguments:
        kwargs: [dictionary] Extra keyword arguments to be passed to savefig. None by default.

    """


    if kwargs is None:
        kwargs = {}

    # Make the output directory, if it does not exist
    mkdirP(output_dir)

    # Save the plot (remove all surrounding white space)
    plt_handle.savefig(os.path.join(output_dir, file_path), dpi=config.plots_DPI, bbox_inches='tight', 
        **kwargs)




class Arrow3D(FancyArrowPatch):
    """ Arrow in 3D for plotting in matplotlib. 

    Arguments:
        xs: [list of floats] (origin, destination) pair for the X axis
        ys: [list of floats] (origin, destination) pair for the Y axis
        zs: [list of floats] (origin, destination) pair for the Z axis
    
    Source: 
        https://stackoverflow.com/questions/22867620/putting-arrowheads-on-vectors-in-matplotlibs-3d-plot

    """
    def __init__(self, xs, ys, zs, *args, **kwargs):

        FancyArrowPatch.__init__(self, (0,0), (0,0), *args, **kwargs)

        self._verts3d = xs, ys, zs


    def draw(self, renderer):
        self.do_3d_projection(renderer)

    def do_3d_projection(self, renderer=None):

        xs3d, ys3d, zs3d = self._verts3d

        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)

        self.set_positions((xs[0], ys[0]),(xs[1], ys[1]))

        if renderer is not None:
            FancyArrowPatch.draw(self, renderer)

        return np.min(zs) if zs.size else np.nan




def set3DEqualAxes(ax):
    """ Make axes of 3D plot have equal scale so that spheres appear as spheres, cubes as cubes, etc. 
        This is one possible solution to Matplotlib's ax.set_aspect('equal') and ax.axis('equal') not working 
        for 3D.

    Source: https://stackoverflow.com/a/31364297

    Arguments:
        ax: [matplotlib axis] Axis handle of a 3D plot.
    """

    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)

    # The plot bounding box is a sphere in the sense of the infinity norm, hence I call half the max range 
    # the plot radius
    plot_radius = 0.5*max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])




def stationColors(n_stations):
    """ Colors of the stations in the trajectory plots, so that every plot of the stations uses the same
        ones. The stations are expected to be sorted by the height of their first point, as in
        Trajectory.savePlots().

    Arguments:
        n_stations: [int] Number of stations.

    Return:
        (colors, alpha):
            - colors: [ndarray] RGBA color of every station, one row per station.
            - alpha: [float] Transparency of the markers, lower when there are many stations.
    """

    # Take the colors from the viridis colormap
    colors = cm.viridis(np.linspace(0, 0.8, n_stations))

    # Keep colors non-transparent if there are not a lot of stations
    alpha = 1.0

    # If there are more than 5 stations, interleave the colors with another colormap
    if n_stations > 5:
        colors_alt = cm.inferno(np.linspace(0, 0.8, n_stations))
        for i in range(n_stations):
            if i%2 == 1:
                colors[i] = colors_alt[i]

        # Add transparency for more stations
        alpha = 0.75

    return colors, alpha



def logAxis(lower, upper, max_ticks=4):
    """ Choose the limits and the ticks of a logarithmic axis, so that at least two powers of ten are on it. A
        shorter axis is extended to the next ones.

    Arguments:
        lower: [float] The smallest value, which has to be above zero.
        upper: [float] The largest value.

    Keyword arguments:
        max_ticks: [int] Largest number of ticks. 4 by default.

    Return:
        (limits, ticks): [tuple of ndarray] The limits, and the powers of ten.
    """

    log_lower, log_upper = np.log10(lower), np.log10(upper)

    # Find the powers of ten in the range, with a margin for rounding errors
    first, last = int(np.ceil(log_lower - 1e-9)), int(np.floor(log_upper + 1e-9))

    # Add the closer ones on both sides
    while last - first < 1:
        if log_lower - (first - 1) <= (last + 1) - log_upper:
            first -= 1
        else:
            last += 1

    step = int(np.ceil((last - first + 1)/max_ticks))
    ticks = 10.0**np.arange(first, last + 1, step)

    return np.array([min(lower, 10.0**first), max(upper, 10.0**last)]), ticks



def numberLabel(value, power=False):
    """ Write a number for the ticks of a plot. The exponent of a small or large number is a power of ten.

    Arguments:
        value: [float] The number.

    Keyword arguments:
        power: [bool] Write a number of any size with a power of ten. False by default.

    Return:
        [str] The label, e.g. "0.05" or "$1.8\\times10^{-8}$".
    """

    if (value == 0) or ((not power) and (0.001 <= abs(value) < 1e5)):
        return ("{:.4g}" if abs(value) < 1e4 else "{:.0f}").format(value)

    number, exponent = "{:.3e}".format(value).split('e')
    number = "" if float(number) == 1 else "{:g}\\times".format(float(number))

    return "${:s}10^{{{:d}}}$".format(number, int(exponent))




if __name__ == '__main__':

    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D


    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Test the arrow function
    a = Arrow3D([0.2, 3], [1, -2], [0, 1], mutation_scale=20, lw=3, arrowstyle="-|>", color="r")

    ax.add_artist(a)

    plt.show()