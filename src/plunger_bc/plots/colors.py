"""Shared probability scales for continuous starting layouts."""

from matplotlib.colors import LinearSegmentedColormap

INK = "#202934"
MUTED = "#495767"
GAP = "#cbd0d6"
UNDEFINED = "#202b35"
DIRECTION = LinearSegmentedColormap.from_list("right", ["#285b97", "#f7f5ed", "#b33c39"])
DIRECTION = DIRECTION.with_extremes(bad=UNDEFINED)
SUCCESS = LinearSegmentedColormap.from_list(
    "success",
    [(0, "#56162d"), (0.5, "#ac3434"), (0.75, "#e98950"), (0.875, "#ffc18a"), (1, "#fffaf0")],
)
