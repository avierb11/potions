"""
The parameter panel of the East River calibration GUI.

Holds the selected model's adjustable parameters in the panel below
the figure: the hydrology parameters of every zone (blue-themed), the
single catchment-proportion parameter (when the model has one), the
reactive-transport parameters of every zone (red-themed, one labelled
row per mineral in the reactive zones), and the calibrated initial
state.  The zones, their labels and colors, and their chemistry all
come from the selected `potions.gui.model_specs.ModelSpec`, so
switching the model rebuilds the panel in place (see
`ParamPanel.reload`).

Every parameter whose bounds are distinct is a spin-box cell whose
range can be re-edited by double-clicking the cell; the value's
displayed precision follows the current range (see `bound_decimals`).
A parameter whose bounds are identical is pinned and shown as a
read-only cell; double-clicking the cell opens a dialog that gives
it a range, converting it into a free cell.

In a themed group the cells form a compact grid that reads as one row
per zone: the zone's label (its color chip and display name) holds the
grid's left label column, and the zone's parameter cells run to the
right of it, wrapping onto continuation rows when the zone carries
more parameters than one row holds.  A reactive zone's kinetic
parameters take one row per mineral, labelled in the same column with
the mineral's name.  Each cell shows the parameter's symbol to the
left of its value (or pinned value) and is drawn with a thin border
and an alternating row shading, so the grid reads as a table of cells;
the labels stay undecorated, so a row's name reads as a gutter rather
than as one more cell.  Every group's title is left-aligned, so the
titles line up at the panel's left edge.

The "Simulation period" group at the head of the panel selects the
scored span: the two date pickers of the simulation, the spin-up spin
box warm up before it, and a caption summarizing the run; it emits
`simulation_changed` whenever one of them changes.

The "Plots" group carries the controls that select what the figures
draw: the river-concentration figure's streamflow toggle and river
species (shared with the zone-concentration figure), the zone
checkboxes (shared with the storage figure), the reaction-rate
figure's single mineral, and the two date pickers that set the
plotting window of every figure.  It emits `selection_changed`
whenever one of the controls changes.

The final group, "History", lists the previous runs in a dropdown
(the saved run directories and the session's in-memory runs, newest
first); the *Overlay previous results* checkbox asks the window to
draw the selected run's results faintly on the current figures, and
the *Use these parameters* button asks it to restore that run's
parameters to the panel without a re-run.
"""

import re
from typing import Final, NamedTuple, Sequence

import pandas as pd
from PySide6.QtCore import (
    QDate,
    QDateTime,
    QEvent,
    QMargins,
    QPoint,
    QObject,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QValidator,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import potions as pt

from potions.gui.common import (
    HYDRO_THEME,
    MINERAL_PARAMS,
    RT_DIM_PARAMS,
    RT_THEME,
    Theme,
    bound_decimals,
    param_label,
    param_symbol,
)
from potions.gui.data import (
    DEFAULT_WINDOW_END,
    DEFAULT_WINDOW_START,
    GuiInputData,
    PlotSelection,
    SimulationPeriod,
    default_simulation,
)

# ==== Constants ==== #
# The arrows of a group's collapse button, expanded or not.
ARROW_EXPANDED: Final[str] = "▾"
ARROW_COLLAPSED: Final[str] = "▸"

# The color chip left of a zone subheader, tinted with the zone's
# color from the figure palette.
ZONE_CHIP: Final[str] = "■"

# The range of the bound-edit dialog's spin boxes: wide enough for
# any of the model's bounds (a few thousands at most), with the
# decimals of the saved parameters.csv files.
BOUND_RANGE_MIN: Final[float] = -1e6
BOUND_RANGE_MAX: Final[float] = 1e6
BOUND_DECIMALS: Final[int] = 6

# The number of parameter columns in the parameter groups' cell
# grids: each parameter cell takes one column (a row holds five, the
# most any zone carries).  A group with a label column places its
# labels to the left of these columns, so a label and its cells share
# a row.
GRID_COLUMNS: Final[int] = 5

# The grid column that holds a labelled row's label (a zone name, or
# the name of the mineral whose kinetic parameters follow).  It sits
# outside the parameter columns, so `GRID_COLUMNS` always counts
# parameter cells.
LABEL_COLUMN: Final[int] = 0

# The left margin (pixels) that indents a mineral label under the zone
# label whose rows it continues, so the mineral reads as part of that
# zone rather than as another zone.  It is measured past the zone
# label's own left margin and its color chip (19px at the app's 12pt
# font), so a mineral name sits just right of the zone name above it.
MINERAL_LABEL_INDENT: Final[int] = 32

# The decoration of a themed group's cell grid, keyed by the
# theme's name: (the band of the even cell rows, the band of the
# odd cell rows, the color of the 1px border that draws the
# grid).  The two bands are close light shades — one near white,
# one a slightly darker variant of the theme's light background —
# tinted to match the group (blue-gray for the hydro groups, warm
# for the reactive-transport groups).  A new `Theme` must be
# registered here.
GRID_STYLES: Final[dict[str, tuple[str, str, str]]] = {
    HYDRO_THEME.name: ("#F7FAFC", "#E2EBF5", "#C6D5E4"),
    RT_THEME.name: ("#FEF9F8", "#F6E1DD", "#E2C6C1"),
}

# The four arrow keys, which move the keyboard focus between the
# parameter cells (all four navigate: the value box is edited by
# typing digits and committing with Enter, not by stepping with the
# arrows).  Shared by the free and pinned cell key handling.
_NAV_KEYS: Final[frozenset[Qt.Key]] = frozenset(
    {
        Qt.Key.Key_Left,
        Qt.Key.Key_Right,
        Qt.Key.Key_Up,
        Qt.Key.Key_Down,
    }
)

# The keys that commit a free cell's typed value and open its range
# dialog (the numeric keypad's Enter included).
_COMMIT_KEYS: Final[frozenset[Qt.Key]] = frozenset(
    {Qt.Key.Key_Return, Qt.Key.Key_Enter}
)

# The direction each navigation key moves the focus, as (x, y) in the
# panel's coordinates.  Right and Down are the forward directions — a
# miss at the panel's end wraps the focus to its first cell — and
# Left and Up the backward ones, which wrap to its last.
_NAV_DIRECTIONS: Final[dict[int, tuple[int, int]]] = {
    int(Qt.Key.Key_Left): (-1, 0),
    int(Qt.Key.Key_Right): (1, 0),
    int(Qt.Key.Key_Up): (0, -1),
    int(Qt.Key.Key_Down): (0, 1),
}


class GridSlot(NamedTuple):
    """
    Where one widget sits in a group's content grid.

    Attributes:
        row: The grid row the widget starts in.
        column: The grid column the widget starts in.
        column_span: How many columns the widget occupies.
        row_span: How many rows the widget occupies (a labelled row's
            label spans every row its zone's cells wrap onto).
        styled: Whether the widget is drawn as a grid cell (a border
            and a row band) or left undecorated (a label or header).
    """

    row: int
    column: int
    column_span: int
    row_span: int
    styled: bool


# Any partial float while typing ("7.", "1e", "-3."): accepted as
# Intermediate so the user may delete and retype any part of the
# value; a complete float() is Acceptable; anything else is Invalid.
_PARTIAL_FLOAT: Final[re.Pattern[str]] = re.compile(
    r"[+-]?(\d*\.?\d*([eE][+-]?\d*)?|\d*\.\d+)"
)


class LenientSpin(QDoubleSpinBox):
    """
    A spin box that accepts any parseable float while typing.

    The base `QDoubleSpinBox` validator rejects partial input and
    clamps out-of-range text while typing, so the value cannot be
    deleted and retyped.  This subclass overrides the two virtuals
    the commit path runs through:

    - `validate()` accepts any text `float()` parses (empty and
      partial input is Intermediate) and rejects garbage
      keystroke-wise.
    - `valueFromText()` returns the parsed float unclamped, so
      `interpret()`'s `setValue` -> `bound()` clamps to the correct
      side of the range on commit.

    Construct it with `setKeyboardTracking(False)` so `valueChanged`
    fires on commit (Enter / focus-out), not per keystroke.
    """

    def validate(self, input: str, pos: int) -> tuple[QValidator.State, str, int]:
        """
        Validate typed text against the spin box's lenient rules.

        Args:
            input: The proposed text (the Qt virtual's name for it).
            pos: The cursor position the text is validated for.

        Returns:
            The validator state for the text: Acceptable for any
            `float()`-parseable text, Intermediate for empty or
            partial input, Invalid for anything else.
        """
        text = input.strip()
        if not text:
            return (QValidator.State.Intermediate, input, pos)
        try:
            float(text)
            return (QValidator.State.Acceptable, input, pos)
        except ValueError:
            if _PARTIAL_FLOAT.fullmatch(text):
                return (QValidator.State.Intermediate, input, pos)
            return (QValidator.State.Invalid, input, pos)

    def valueFromText(self, text: str) -> float:
        """
        Convert text to the float it spells, unclamped.

        The commit path (`interpret()`'s `setValue`) clamps the value
        into the spin box's range, so returning the parsed float as-is
        lets out-of-range text clamp to the correct side on commit.

        Args:
            text: The typed text.

        Returns:
            The parsed float, or the base class's fallback for text
            `float()` cannot parse.
        """
        try:
            return float(text.strip())
        except ValueError:
            return super().valueFromText(text)


# =================== #


# ==== Widgets ==== #
class FreeCell(QWidget):
    """
    A single free-parameter cell: the parameter's symbol to the
    left of a spin box holding its value.

    The spin box is frameless: the group that hosts the cell draws
    the grid (a thin border and an alternating row shading, see
    `ThemedGroup`), which is the cell's only frame.  The spin box
    is clamped to the cell's (possibly user-edited) range, and its
    decimal precision and step width follow the range
    (`bound_decimals`).  The symbol carries the parameter's full
    label as its tooltip, so the cell shows only the symbol while
    the full name is available on hover.  Double-clicking anywhere
    on the cell emits `edit_requested`, which the panel answers by
    opening the dialog that edits both ends of the range.

    The cell's spin box takes the keyboard focus: the four arrow keys
    move the focus between the parameter cells (emitting
    `navigate_requested`, which the panel answers by focusing the
    nearest cell), and Enter commits the typed value — clamped into
    the range — before emitting `edit_requested`.

    Signals:
        value_changed: Emitted with the parameter key whenever the
            value changes.
        edit_requested: Emitted with the parameter key when the
            cell is double-clicked or Enter is pressed on it.
        navigate_requested: Emitted with the pressed arrow key's code
            when an arrow key moves the focus off this cell.

    Args:
        key: The parameter's bounds key.
        symbol: The parameter's short display symbol.
        label: The parameter's full label, shown as the cell's
            tooltip.
        bounds: The parameter's current (min, max) range.
        value: The parameter's current value, clamped into the range.
        theme: The theme of the group the cell belongs to, or None
            for an unthemed group; the symbol is tinted with it.
        parent: The parent widget; defaults to None.
    """

    value_changed = Signal(str)
    edit_requested = Signal(str)
    navigate_requested = Signal(int)

    def __init__(
        self,
        key: str,
        symbol: str,
        label: str,
        bounds: tuple[float, float],
        value: float,
        theme: Theme | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._key: str = key
        self._bounds: tuple[float, float] = bounds
        self._value: float = value

        # The frame drawn while this cell (or its spin box) holds the
        # keyboard focus: the group's accent colour, or None for an
        # unthemed group, which draws no frame.
        self._focus_accent: QColor | None = (
            QColor(theme.accent) if theme is not None else None
        )

        # The symbol to the left of the value, the value right-
        # aligned to the cell's right edge; the stretch between
        # them keeps the two pinned to opposite ends.
        layout: QHBoxLayout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(6)

        self._symbol: QLabel = QLabel(symbol)
        self._symbol.setToolTip(label)
        self._symbol.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        if theme is not None:
            self._symbol.setStyleSheet(f"color: {theme.accent};")
        layout.addWidget(self._symbol)
        layout.addStretch(1)

        # Frameless: the cell's border, drawn by the group, is the
        # cell's only frame, so the grid lines stay continuous.
        self._spin: LenientSpin = LenientSpin()
        self._spin.setToolTip(label)
        self._spin.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._spin.setStyleSheet(
            "border: none; background: transparent;"
            "QLineEdit { background: transparent; }"
        )
        self._spin.valueChanged.connect(self._on_value_edited)
        # Commit on Enter / focus-out, not per keystroke: typed text
        # survives until the value is committed (and clamped).
        self._spin.setKeyboardTracking(False)
        layout.addWidget(self._spin)

        self._line_edit: QLineEdit | None = self._spin.lineEdit()
        if self._line_edit is not None:
            # A double-click on the line edit never reaches the
            # cell's double-click handler, so the line edit is
            # watched for one (see `eventFilter`).
            self._line_edit.installEventFilter(self)
        # The spin box is the cell's focus widget and takes the key
        # events: the arrows navigate and Enter commits, so it is
        # watched too (see `eventFilter`).  A receiver-level filter
        # runs before the spin box's own key handling, which would
        # otherwise consume the arrows to step the value.
        self._spin.installEventFilter(self)
        # The symbol label swallows double-clicks the same way
        # (its selectable text eats the click), so it is watched
        # too (see `eventFilter`).
        self._symbol.installEventFilter(self)

        self.set_bounds(*bounds)

    def value(self) -> float:
        """The parameter's current value, in the current range."""
        return self._value

    def _has_focus(self) -> bool:
        """True when this cell or its spin box holds the keyboard focus."""
        return self.hasFocus() or self._spin.hasFocus()

    def paintEvent(self, event: QPaintEvent) -> None:
        """
        Paint the cell (the group's stylesheet band and border come
        first), then the accent frame on top while the cell holds the
        focus.
        """
        super().paintEvent(event)
        if self._focus_accent is not None and self._has_focus():
            painter = QPainter(self)
            painter.setPen(QPen(self._focus_accent, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(1, 1, -1, -1))
            painter.end()

    def set_value(self, value: float) -> None:
        """
        Clamp `value` into the current range and move the spin box.

        The spin box's signals are blocked while the value moves, so
        this does not re-emit `value_changed`; the caller re-emits
        when the change came from outside the cell (an edited
        range, a restored state).

        Args:
            value: The value to set, clamped into the range.
        """
        lo, hi = self._bounds
        self._value = min(max(value, lo), hi)
        self._spin.blockSignals(True)
        self._spin.setValue(self._value)
        self._spin.blockSignals(False)

    def set_bounds(self, lo: float, hi: float) -> None:
        """
        Replace the range, keeping the current (clamped) value.

        The spin box's range, decimal precision, and step width all
        follow the new bounds.  Like `set_value`, the spin box's
        signals are blocked, so the caller re-emits the resulting
        changes.

        Args:
            lo: The new lower bound.
            hi: The new upper bound.
        """
        self._bounds = (lo, hi)
        decimals: int = bound_decimals(lo, hi)
        self._spin.blockSignals(True)
        self._spin.setRange(lo, hi)
        self._spin.setDecimals(decimals)
        self._spin.setSingleStep(10.0 ** (-decimals))
        self._value = min(max(self._value, lo), hi)
        self._spin.setValue(self._value)
        self._spin.blockSignals(False)

    def _on_value_edited(self, value: float) -> None:
        """Record a user edit of the spin box and emit `value_changed`."""
        self._value = value
        self.value_changed.emit(self._key)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """
        Open the range dialog when the spin box's line edit or the
        symbol label is double-clicked (a click in either never
        reaches the cell's double-click handler), and take over the
        spin box's keyboard while it holds the focus: the arrow keys
        move the focus to the nearest cell and Enter commits the
        typed value before the range dialog opens (see
        `_on_spin_key_event`).

        Args:
            watched: The object the event was delivered to.
            event: The event itself.

        Returns:
            True when the event was consumed (the navigation and
            commit keys of the focused spin box), False otherwise.
        """
        if watched is self._spin:
            return self._on_spin_key_event(event)
        if (
            watched is self._line_edit
            or watched is self._symbol
        ) and event.type() == QEvent.Type.MouseButtonDblClick:
            self.edit_requested.emit(self._key)
        return False

    def _on_spin_key_event(self, event: QEvent) -> bool:
        """
        Handle one keyboard event delivered to the spin box.

        The receiver-level filter runs before the spin box's own key
        handling, so while the spin box holds the focus the navigation
        and commit keys never reach it: the arrow keys move the focus
        to the nearest cell instead of stepping the value, and Enter
        commits the typed value — clamped into the range, like the
        spin box's own Return handling — before the range dialog
        opens.  Accepting the shortcut override of those keys also
        keeps window-level shortcuts (the figure-flip actions) from
        firing on them.  Without the focus the events propagate
        untouched, so an unfocused spin box keeps its default
        behaviour.

        Args:
            event: The event itself.

        Returns:
            True when the event was consumed, False otherwise.
        """
        if not self._spin.hasFocus():
            return False
        if event.type() in (
            QEvent.Type.ShortcutOverride,
            QEvent.Type.KeyPress,
        ):
            assert isinstance(event, QKeyEvent)
            key: int = event.key()
            if event.type() == QEvent.Type.ShortcutOverride:
                if key in _NAV_KEYS or key in _COMMIT_KEYS:
                    event.accept()
                    return True
                return False
            if key in _NAV_KEYS:
                self.navigate_requested.emit(key)
                return True
            if key in _COMMIT_KEYS:
                self._spin.interpretText()
                self.edit_requested.emit(self._key)
                return True
        return False

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """
        Open the range dialog when any part of the cell is
        double-clicked, then forward the event.
        """
        self.edit_requested.emit(self._key)
        super().mouseDoubleClickEvent(event)


def compact_value(value: float) -> str:
    """
    A compact rendering of a pinned value: four decimals (the
    saved ``parameters.csv`` precision) with the trailing zeros
    stripped, so that a pinned value reads as "0", "1", or "5000"
    rather than "0.0000", "1.0000", or "5000.0000".

    Args:
        value: The pinned value.

    Returns:
        The compact text to show for the value.
    """
    return f"{value:.4f}".rstrip("0").rstrip(".")


class PinnedCell(QWidget):
    """
    A read-only cell for a pinned parameter, whose bounds are
    identical so there is nothing to adjust.

    The value is shown in a compact, disabled (grayed) label to
    the right of the symbol, rather than in a spin box: a
    disabled spin box's frame and buttons take up most of a narrow
    grid cell, so the fixed value is plain text (see
    `compact_value`).  The symbol carries the parameter's full
    label as its tooltip.  Double-clicking the cell emits
    `unlock_requested`, which the panel answers by opening the
    range dialog and converting the cell into a free cell.

    Like a free cell, the group that hosts it draws the grid.  The
    cell takes the keyboard focus itself: the four arrow keys move
    the focus between the parameter cells (emitting
    `navigate_requested`, which the panel answers by focusing the
    nearest cell), and Enter emits `unlock_requested`.

    Signals:
        unlock_requested: Emitted with the parameter key when the
            cell is double-clicked or Enter is pressed on it.
        navigate_requested: Emitted with the pressed arrow key's code
            when an arrow key moves the focus off this cell.

    Args:
        key: The parameter's bounds key.
        symbol: The parameter's short display symbol.
        label: The parameter's full label, shown as the cell's
            tooltip.
        value: The pinned value, shown in gray.
        parent: The parent widget; defaults to None.
    """

    unlock_requested = Signal(str)
    navigate_requested = Signal(int)

    def __init__(
        self,
        key: str,
        symbol: str,
        label: str,
        value: float,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._key: str = key

        # The cell takes the keyboard focus itself (it has no spin
        # box), and its focus frame is gray rather than a group
        # accent: a pinned parameter has no range to edit.
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._focus_accent: QColor = QColor("#9E9E9E")

        # The symbol to the left of the value, the value right-
        # aligned to the cell's right edge; the stretch between
        # them keeps the two pinned to opposite ends.
        layout: QHBoxLayout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(6)

        self._symbol: QLabel = QLabel(symbol)
        self._symbol.setToolTip(label)
        self._symbol.setStyleSheet("color: gray;")
        layout.addWidget(self._symbol)
        layout.addStretch(1)

        # A disabled label, not a spin box (see the class
        # docstring).  It is disabled so that a double-click on
        # the value is forwarded to this cell, as Qt does for
        # disabled children.  The label takes the cell's remaining
        # width, and its right alignment keeps the value at the
        # cell's right edge, as in a free cell.
        self._value: QLabel = QLabel(compact_value(value))
        self._value.setStyleSheet("color: gray;")
        self._value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self._value.setEnabled(False)
        layout.addWidget(self._value)

        self.setToolTip(
            "Pinned to a single value. Double-click to give this "
            "parameter a range."
        )

    def _has_focus(self) -> bool:
        """True when this cell holds the keyboard focus."""
        return self.hasFocus()

    def paintEvent(self, event: QPaintEvent) -> None:
        """
        Paint the cell (the group's stylesheet band and border come
        first), then the gray frame on top while the cell holds the
        focus.
        """
        super().paintEvent(event)
        if self._has_focus():
            painter = QPainter(self)
            painter.setPen(QPen(self._focus_accent, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.rect().adjusted(1, 1, -1, -1))
            painter.end()

    def event(self, event: QEvent) -> bool:
        """
        Veto the shortcut handling of the navigation and commit keys
        while this cell is the focus widget, so window-level
        shortcuts never fire on them and the keys reach the cell's
        own key handling instead.

        Args:
            event: The event itself.

        Returns:
            True when the event was consumed, False otherwise.
        """
        if event.type() == QEvent.Type.ShortcutOverride:
            assert isinstance(event, QKeyEvent)
            key: int = event.key()
            if key in _NAV_KEYS or key in _COMMIT_KEYS:
                event.accept()
                return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """
        Handle the keyboard: the arrow keys move the focus to the
        nearest cell (emitting `navigate_requested`), and Enter opens
        the unlock dialog (emitting `unlock_requested`).  Any other
        key keeps the default handling.

        Args:
            event: The event itself.
        """
        key: int = event.key()
        if key in _NAV_KEYS:
            self.navigate_requested.emit(key)
            return
        if key in _COMMIT_KEYS:
            self.unlock_requested.emit(self._key)
            return
        super().keyPressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """
        Emit `unlock_requested` for this cell, then forward the
        event (a double-click on the disabled value label is
        forwarded here by Qt).
        """
        self.unlock_requested.emit(self._key)
        super().mouseDoubleClickEvent(event)



class BoldHeader(QLabel):
    """
    A bold subheader inside a group: the caption of a plot-selection
    section, or the base of the mineral labels that `MineralHeader`
    indents into a group's label column.

    Args:
        text: The header's text, rendered bold.
        top_margin: The top margin (pixels) above the header.
        parent: The parent widget; defaults to None.
    """

    def __init__(
        self,
        text: str,
        top_margin: int = 2,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setText(f"<b>{text}</b>")
        self.setContentsMargins(4, top_margin, 4, 0)


def labeled_date_edit(
    label: str,
    value: str,
    minimum: str,
    maximum: str,
) -> tuple[QWidget, QDateEdit]:
    """
    A row widget of a label and a date picker showing `value`.

    The *Plots* group's plotting-period pickers are built this way,
    so a picker's label and date edit share one cell of the group's
    two-column grid instead of taking a cell each.  The picker spans
    the loaded record's window (from `minimum` to `maximum`), so a
    date outside the record cannot be selected.

    Args:
        label: The label text, left of the date edit.
        value: The initial date, as an ISO date.
        minimum: The earliest selectable date, as an ISO date.
        maximum: The latest selectable date, as an ISO date.

    Returns:
        The row widget and the date edit it holds.
    """
    row: QWidget = QWidget()
    layout: QHBoxLayout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(QLabel(label))
    edit: QDateEdit = QDateEdit()
    edit.setCalendarPopup(True)
    edit.setDisplayFormat("yyyy-MM-dd")
    edit.setDateRange(
        QDate.fromString(minimum, Qt.DateFormat.ISODate),
        QDate.fromString(maximum, Qt.DateFormat.ISODate),
    )
    edit.setDate(QDate.fromString(value, Qt.DateFormat.ISODate))
    layout.addWidget(edit)
    return row, edit


class ZoneHeader(QLabel):
    """
    The label of a zone's row in a group's label column: the zone's
    color chip (the zone's color from the model spec) followed by its
    display name.

    The label is vertically centered so that a zone whose parameters
    wrap onto several rows still has its name beside the middle of
    them, and it stays undecorated (no border or row band) so it reads
    as the row's name rather than as one more parameter cell.

    Args:
        zone: The zone's name; kept for the group's bookkeeping.
        label: The zone's display name.
        color: The zone's color from the model spec's palette.
        parent: The parent widget; defaults to None.
    """

    def __init__(
        self,
        zone: str,
        label: str,
        color: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._zone: str = zone
        self.setText(
            f'<span style="color: {color};">{ZONE_CHIP}</span> '
            f"<b>{label}</b>"
        )
        self.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.setContentsMargins(4, 4, 0, 0)


class MineralHeader(BoldHeader):
    """
    The label of a mineral's row in a group's label column: the
    mineral's name, indented under the zone label whose row it
    continues.

    The indent is what keeps a reactive zone's storage row and its
    mineral rows readable as one zone's block, now that each row has
    its own label instead of a shared zone header.

    Args:
        text: The mineral's name, rendered bold.
        parent: The parent widget; defaults to None.
    """

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent=parent)
        margins: QMargins = self.contentsMargins()
        self.setContentsMargins(
            MINERAL_LABEL_INDENT, margins.top(), 4, margins.right()
        )


class BoundsDialog(QDialog):
    """
    The range-edit dialog: two spin boxes prefilled with the
    current lower and upper bounds, an optional hint line, a "make
    static" checkbox, and OK / Cancel buttons.

    The spin boxes are lenient (`LenientSpin`), like the free-cell
    value boxes: out-of-range and partial text survives typing and
    clamps into the range on commit.

    With the checkbox unchecked, OK stays disabled until the two
    bounds form a strict range (lower < upper); the check runs on
    every change of either spin box.  Checking the box disables
    both spin boxes and sets them to the parameter's current value
    (the backed-up values are restored when the box is unchecked
    again), so the accepted result is a degenerate range that pins
    the parameter at that value.

    Args:
        title: The dialog's window title.
        lo: The current lower bound, prefilled in the lower spin box.
        hi: The current upper bound, prefilled in the upper spin box.
        hint: An optional gray hint line shown above the spin boxes.
        value: The parameter's current value; the static option
            pins the parameter at this value.
        parent: The parent widget; defaults to None.
    """

    def __init__(
        self,
        title: str,
        lo: float,
        hi: float,
        hint: str | None,
        value: float,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(340)
        self._value: float = value
        self._backed_up: tuple[float, float] = (lo, hi)

        layout: QVBoxLayout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        if hint is not None:
            hint_label: QLabel = QLabel(hint)
            hint_label.setWordWrap(True)
            hint_label.setStyleSheet("color: gray;")
            layout.addWidget(hint_label)

        self._static_checkbox: QCheckBox = QCheckBox(
            "Make value static and disable the range"
        )
        layout.addWidget(self._static_checkbox)

        rows: list[tuple[str, QDoubleSpinBox]] = []
        for caption, bound in (("Lower bound", lo), ("Upper bound", hi)):
            row: QHBoxLayout = QHBoxLayout()
            row.setSpacing(6)
            caption_label: QLabel = QLabel(caption)
            spin: QDoubleSpinBox = LenientSpin()
            spin.setKeyboardTracking(False)
            spin.setRange(BOUND_RANGE_MIN, BOUND_RANGE_MAX)
            spin.setDecimals(BOUND_DECIMALS)
            spin.setValue(bound)
            row.addWidget(caption_label)
            row.addWidget(spin)
            layout.addLayout(row)
            rows.append((caption, spin))

        self._min_spin: QDoubleSpinBox = rows[0][1]
        self._max_spin: QDoubleSpinBox = rows[1][1]

        buttons: QDialogButtonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        layout.addWidget(buttons)
        self._ok_button: QPushButton = buttons.button(
            QDialogButtonBox.StandardButton.Ok
        )

        # The button box does not wire itself to its parent dialog,
        # so the standard buttons are connected explicitly.
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        self._min_spin.valueChanged.connect(self._validate)
        self._max_spin.valueChanged.connect(self._validate)
        self._static_checkbox.toggled.connect(self._on_static_toggled)
        self._validate(0.0)

    def run(self) -> tuple[float, float] | None:
        """
        Show the dialog modally and collect the user's choice.

        Returns:
            The (lower, upper) bounds the user accepted.  When the
            static option is checked the result is degenerate
            (the current value, twice) and pins the parameter;
            otherwise it is the spin boxes' range.  None when the
            dialog was cancelled.
        """
        if self.exec() == QDialog.DialogCode.Accepted:
            if self._static_checkbox.isChecked():
                return (self._value, self._value)
            return (self._min_spin.value(), self._max_spin.value())
        return None

    def _on_static_toggled(self, checked: bool) -> None:
        """
        Freeze both spin boxes at the current value while the
        static option is on; restore the backed-up values when it
        is switched off again.
        """
        spins: list[QDoubleSpinBox] = [self._min_spin, self._max_spin]
        if checked:
            self._backed_up = (
                self._min_spin.value(),
                self._max_spin.value(),
            )
            for spin in spins:
                spin.blockSignals(True)
                spin.setValue(self._value)
                spin.blockSignals(False)
            for spin in spins:
                spin.setEnabled(False)
        else:
            for spin, backed in zip(spins, self._backed_up, strict=True):
                spin.blockSignals(True)
                spin.setValue(backed)
                spin.blockSignals(False)
            for spin in spins:
                spin.setEnabled(True)
        self._validate(0.0)

    def _validate(self, _value: float) -> None:
        """
        Enable OK when the choice is usable: either a strict
        (lower < upper) range, or the static option, which pins the
        parameter and needs no range at all.
        """
        if self._static_checkbox.isChecked():
            self._ok_button.setEnabled(True)
            return
        self._ok_button.setEnabled(
            self._min_spin.value() < self._max_spin.value()
        )


class ThemedGroup(QWidget):
    """
    A collapsible, optionally colored parameter-group container.

    The header is a checkable, auto-raise tool button carrying the
    group's title and a collapse arrow; the content widget holding
    the group's cells is shown or hidden with the button.  A group
    built with a `Theme` gets the theme's light background, an
    accent top border, and an accent-colored bold title; the
    neutral group (the plot selection) is built with `theme=None`
    and keeps the default palette.  The title button is sized to
    fit its text and left-aligned in a header row of the band, so
    every group's title starts at the panel's left edge (a
    stretched button would center the title, because `QToolButton`
    ignores the `text-align` style property).

    The content is a single vertical column by default.  A group built
    with `grid_columns` lays its cells out in a grid with that many
    *parameter* columns, read left to right, top to bottom.  A group
    built with `label_column` adds one narrow column on the left (see
    `LABEL_COLUMN`), which `add_labelled_row` fills with a row's label
    — a zone name, or the name of the mineral whose parameters follow
    — while that row's cells run to its right, wrapping onto
    continuation rows when the row holds more cells than one line, and
    the label spans them all.  A header added with `add_header` starts
    a new row and spans the whole grid, which is how the neutral group
    and the groups without a label column separate their sections.

    In a themed grid group, every cell is drawn as part of a visible
    grid: a thin border and an alternating row shading, tinted by the
    theme (see `GRID_STYLES`).  The row labels and headers stay
    undecorated, so each row reads as a name beside its cells rather
    than as one more cell.  A neutral group's cells keep the default
    look.

    Args:
        title: The title shown in the group's header.
        theme: The theme to apply, or None for the neutral group.
        collapsed: Whether the group starts collapsed.
        parent: The parent widget; defaults to None.
        grid_columns: The number of parameter columns in the content
            grid, or None for a single vertical column.
        label_column: Whether the grid reserves a column left of its
            parameter columns for the labels of `add_labelled_row`.
    """

    def __init__(
        self,
        title: str,
        theme: Theme | None,
        collapsed: bool = False,
        parent: QWidget | None = None,
        grid_columns: int | None = None,
        label_column: bool = False,
    ) -> None:
        super().__init__(parent)
        self._title: str = title
        self._theme: Theme | None = theme
        self._grid_columns: int | None = grid_columns
        self._label_column: bool = label_column
        # The grid cursor: the next empty slot, as a row and a
        # position among the parameter columns.
        self._next_row: int = 0
        self._next_column: int = 0
        self._grid_stretch_row: int = 0
        self._grid_positions: dict[int, GridSlot] = {}
        # The grid rows that hold cells.  A cell's band is decided by
        # how many cell rows lie above it, so labels and headers never
        # disturb the alternation.
        self._cell_rows: set[int] = set()

        layout: QVBoxLayout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(2)

        self._toggle: QToolButton = QToolButton(self)
        self._toggle.setCheckable(True)
        self._toggle.setAutoRaise(True)
        # The button is sized to fit its title rather than stretched
        # across the band: `QToolButton` ignores the `text-align`
        # style property, so a stretched button would center the
        # title.  Left-aligning the fitted button in the header row
        # below puts every title at the panel's left edge instead.
        self._toggle.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )

        header_row: QHBoxLayout = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.addWidget(self._toggle)
        header_row.addStretch(1)

        self._content: QWidget = QWidget(self)
        if grid_columns is not None:
            grid: QGridLayout = QGridLayout(self._content)
            grid.setContentsMargins(4, 0, 4, 4)
            grid.setSpacing(2)
            # Only the parameter columns stretch: the label column is
            # left as wide as the widest label it holds, so the cells
            # keep the width they had before it was added.
            for parameter_column in range(
                self._parameter_start(), self._total_columns()
            ):
                grid.setColumnStretch(parameter_column, 1)
            grid.setRowStretch(0, 1)
            self._content_layout: QGridLayout | QVBoxLayout = grid
        else:
            column: QVBoxLayout = QVBoxLayout(self._content)
            column.setContentsMargins(4, 0, 4, 4)
            column.addStretch()
            self._content_layout = column

        layout.addLayout(header_row)
        layout.addWidget(self._content)

        # The 4px left padding matches the content's left margin, so
        # a group's title lines up with the cells beneath it, themed
        # or not.
        padding: str = "padding: 4px 0 4px 4px;"
        if theme is not None:
            self.setObjectName(f"param_group_{id(self)}")
            self.setStyleSheet(
                f"#param_group_{id(self)} {{"
                f" background-color: {theme.light};"
                f" border-top: 3px solid {theme.accent};"
                " }"
                "QToolButton {"
                f" color: {theme.accent};"
                f" font-weight: bold; border: none; {padding}"
                " }"
            )
        else:
            self._toggle.setStyleSheet(f"QToolButton {{ {padding} }}")

        self._toggle.setChecked(not collapsed)
        self._set_header_text()
        self._content.setVisible(not collapsed)
        self._toggle.toggled.connect(self._on_toggled)

    @property
    def theme(self) -> Theme | None:
        """The theme applied to this group, or None for a neutral one."""
        return self._theme

    def content(self) -> QWidget:
        """
        The content widget holding the group's cells.

        Returns:
            The content widget, for membership tests when a cell
            must be moved between groups.
        """
        return self._content

    def _total_columns(self) -> int:
        """
        The grid's total column count: the parameter columns, plus the
        label column when the group has one.
        """
        assert self._grid_columns is not None
        return self._grid_columns + self._parameter_start()

    def _parameter_start(self) -> int:
        """
        The first grid column a parameter cell may take.

        A group with a label column keeps the columns up to and
        including `LABEL_COLUMN` for its row labels, so its parameter
        columns start just to the right of them.
        """
        return LABEL_COLUMN + 1 if self._label_column else 0

    def add_widget(self, widget: QWidget) -> None:
        """
        Add `widget` to the group's content, in the next free slot.

        In a grid group the slot is the next parameter cell in reading
        order; in a column group the widget is inserted above the
        trailing stretch.  A group whose rows carry labels is filled
        with `add_labelled_row` instead, which is what keeps a label
        and its cells on one row.

        Args:
            widget: The cell or caption to add.
        """
        if isinstance(self._content_layout, QGridLayout):
            grid: QGridLayout = self._content_layout
            self._place(
                grid,
                widget,
                self._next_row,
                self._parameter_start() + self._next_column,
                1,
                1,
                styled=True,
            )
            self._advance_cursor(1)
        else:
            assert isinstance(self._content_layout, QVBoxLayout)
            column: QVBoxLayout = self._content_layout
            column.insertWidget(column.count() - 1, widget)

    def add_header(self, header: QWidget) -> None:
        """
        Add a full-width `header` to the group's content.

        In a grid group the header starts a new row and spans every
        column of the grid, label column included; in a column group it
        is added like any other widget.

        Args:
            header: The header to add (a caption, or a section title of
                the neutral group).
        """
        if isinstance(self._content_layout, QGridLayout):
            grid: QGridLayout = self._content_layout
            self._begin_row()
            self._place(
                grid,
                header,
                self._next_row,
                0,
                1,
                self._total_columns(),
                styled=False,
            )
            self._next_row += 1
        else:
            self.add_widget(header)

    def add_labelled_row(
        self, label: QWidget, cells: Sequence[QWidget]
    ) -> None:
        """
        Add one labelled row of the grid: `label` in the label column,
        `cells` running to its right.

        The cells fill the row's parameter columns left to right and
        wrap onto as many continuation rows as they need; `label`
        spans all of those rows, so a row's name stays beside its
        cells however wide the row is.  Neither the label nor the empty
        columns to the right of a short row are decorated: the label is
        a gutter, not a cell.  The grid cursor ends at the row below
        the block, so the next label starts a new row even when this
        one left columns free.

        Args:
            label: The row's label (a zone or mineral name).
            cells: The parameter cells of the row, in display order.

        Raises:
            ValueError: Raised when the group was not built as a grid
                with a label column.
        """
        if self._grid_columns is None or not self._label_column:
            raise ValueError(
                "A labelled row needs a group built with grid columns "
                "and a label column."
            )
        assert isinstance(self._content_layout, QGridLayout)
        grid: QGridLayout = self._content_layout
        columns: int = self._grid_columns
        row: int = self._next_row
        row_count: int = max(1, -(-len(cells) // columns))
        self._place(
            grid, label, row, LABEL_COLUMN, row_count, 1, styled=False
        )
        for offset, cell in enumerate(cells):
            self._place(
                grid,
                cell,
                row + offset // columns,
                self._parameter_start() + offset % columns,
                1,
                1,
                styled=True,
            )
        self._next_row = row + row_count
        self._next_column = 0

    def _begin_row(self) -> None:
        """Move the grid cursor to the start of the next empty row."""
        if self._next_column != 0:
            self._next_row += 1
            self._next_column = 0

    def _advance_cursor(self, cell_count: int) -> None:
        """
        Move the grid cursor past `cell_count` parameter columns,
        wrapping onto the rows below when the current row fills up.

        Args:
            cell_count: How many parameter columns to move past.
        """
        assert self._grid_columns is not None
        columns: int = self._grid_columns
        self._next_column += cell_count
        self._next_row += self._next_column // columns
        self._next_column %= columns

    def _place(
        self,
        grid: QGridLayout,
        widget: QWidget,
        row: int,
        column: int,
        row_span: int,
        column_span: int,
        styled: bool,
    ) -> None:
        """
        Place `widget` in the grid slot that starts at (`row`,
        `column`), spanning `row_span` rows and `column_span` columns,
        and record the slot it took.

        A styled widget is also drawn as a cell of the grid: the
        border and the band of its cell row (see `_style_grid_cell`).

        A single stretch row is kept after the last placed row, so
        the content stays pinned to the top of the group.

        Args:
            grid: The content grid to place into.
            widget: The widget to place.
            row: The row to place it in.
            column: The column to place it in.
            row_span: How many rows the widget occupies.
            column_span: How many columns the widget occupies.
            styled: Whether to draw the widget as a grid cell.
        """
        grid.addWidget(widget, row, column, row_span, column_span)
        self._grid_positions[id(widget)] = GridSlot(
            row, column, column_span, row_span, styled
        )
        if styled:
            self._style_grid_cell(widget, row)
        last_row: int = row + row_span - 1
        if self._grid_stretch_row <= last_row:
            grid.setRowStretch(self._grid_stretch_row, 0)
            self._grid_stretch_row = last_row + 1
            grid.setRowStretch(self._grid_stretch_row, 1)

    def _cell_row_parity(self, row: int) -> int:
        """
        The alternating band of the cell row `row`: 0 for the
        group's first cell row, 1 for its second, and so on.

        Only rows that hold cells are counted (see `_cell_rows`), so
        the labels and headers of the grid do not disturb the
        alternation.

        Args:
            row: The grid row of the cell to look up.

        Returns:
            The row's band: 0 (the first band) or 1 (the second).
        """
        return sum(1 for cell_row in self._cell_rows if cell_row < row) % 2

    def _style_grid_cell(self, widget: QWidget, row: int) -> None:
        """
        Draw a cell of a themed grid: a 1px border and the band of
        its cell row (see `GRID_STYLES`), and remember its row as a
        cell row for the band of the rows below it.

        The rule is scoped to the cell's object name, so it does
        not cascade into the cell's children (the symbol label and
        the spin box keep their own styles).  Cells of a neutral
        group are left undecorated, as are the row labels and headers.

        Args:
            widget: The cell to draw.
            row: The grid row the cell occupies.
        """
        self._cell_rows.add(row)
        if self._theme is None:
            return
        band_a, band_b, line = GRID_STYLES[self._theme.name]
        band: str = band_a if self._cell_row_parity(row) == 0 else band_b
        object_name: str = f"grid_cell_{id(widget)}"
        widget.setObjectName(object_name)
        widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        widget.setStyleSheet(
            f"#{object_name} {{"
            f" background-color: {band};"
            f" border: 1px solid {line};"
            " }"
        )

    def replace_widget(self, old: QWidget, new: QWidget) -> None:
        """
        Replace `old` with `new` at the same position in the content.

        The old widget is removed from the layout and scheduled for
        deletion.  In a themed grid group, a replacement cell is
        re-drawn with the grid's border and the band of the row it
        takes over, so an unlocked parameter joins the grid like
        any other cell.

        Args:
            old: The widget to replace (a member of the content).
            new: The widget that takes its place.

        Raises:
            ValueError: Raised when `old` is not in the content
                layout.
        """
        if isinstance(self._content_layout, QGridLayout):
            grid: QGridLayout = self._content_layout
            slot: GridSlot | None = self._grid_positions.pop(id(old), None)
            if slot is None:
                raise ValueError(
                    "Cannot replace a widget that is not in this "
                    "group's content."
                )
            grid.removeWidget(old)
            old.deleteLater()
            self._place(
                grid,
                new,
                slot.row,
                slot.column,
                slot.row_span,
                slot.column_span,
                slot.styled,
            )
        else:
            assert isinstance(self._content_layout, QVBoxLayout)
            column: QVBoxLayout = self._content_layout
            index: int = column.indexOf(old)
            if index < 0:
                raise ValueError(
                    "Cannot replace a widget that is not in this "
                    "group's content."
                )
            column.removeWidget(old)
            old.deleteLater()
            column.insertWidget(index, new)

    def _set_header_text(self) -> None:
        """Restate the header with the arrow of the current state."""
        arrow: str = (
            ARROW_EXPANDED if self._toggle.isChecked() else ARROW_COLLAPSED
        )
        self._toggle.setText(f"{arrow} {self._title}")

    def _on_toggled(self, checked: bool) -> None:
        """Show or hide the content with the toggle button's state."""
        self._content.setVisible(checked)
        self._set_header_text()
    # =================== #


# ==== Public ==== #
class ParamPanel(QScrollArea):
    """
    The parameter panel of the main window: every adjustable model
    parameter, grouped by zone below the figure, plus the
    figure-selection controls.

    The groups, in order, are: *Simulation period* (the neutral group
    of the scored span's date pickers, the spin-up length, and a
    summary of the run they describe; it applies to the whole run and
    stays visible in both modes), *Hydrology* (blue-themed; one cell
    per zone parameter, in the spec's zone order), *Catchment
    proportion* (the single area-fraction parameter, only when the
    model has one), *Reactive transport* (red-themed; per-zone
    storage parameters and per-mineral kinetic parameters in every
    reactive zone), *Initial state* (red-themed; the calibrated
    exchange-site state per speciation zone), *Plots* (the
    streamflow toggle and river-species checkboxes of the
    river-concentration figure, the zone checkboxes of the storage
    and zone-concentration figures, the single mineral of the
    reaction-rate figure, and the two date pickers of the
    plotting window), and *History* (the previous-runs dropdown, the
    *Overlay previous results* checkbox, and the *Use these
    parameters* button).  The simulation-period and history groups
    keep no parameter cells, so a bounds reset leaves them in place,
    and the window fills the history dropdown and answers its two
    controls.

    In hydrology-only mode (the main window's *Hydrology only*
    checkbox), the *Reactive transport* and *Initial state* groups
    and the streamflow, river-species, and mineral controls of the
    *Plots* group are hidden by `set_hydro_only`; the zone checkboxes
    and the date window stay visible.  The hidden controls keep
    their state, so `selection()` still reports it (the window needs
    it when the user switches back to full mode).

    The parameter groups lay their cells out in a five-column grid:
    each cell (the symbol to the left of one parameter's value) takes
    one column, so a row holds five, the most parameters any zone
    carries.  *Hydrology* and *Reactive transport* reserve a narrow
    column left of those five for the label of each row — the zone's
    name, or a mineral's name indented under its zone — so every zone
    reads as one row of its own parameters beside its name rather than
    as a header row with cells below it.  *Catchment proportion* and
    *Initial state* hold too few parameters to name row by row and keep
    the plain grid.  Every group's title is left-aligned, so the titles
    line up at the panel's left edge.  The *Plots* group's controls take
    two per row.  In a themed group the cells are drawn as a visible
    grid (a thin border and an alternating row shading; see
    `ThemedGroup`) and the row labels stay undecorated.  Free parameters
    (distinct bounds) are editable spin-box cells; degenerate parameters
    (identical bounds) are pinned and shown as read-only cells that
    unlock on double-click.  A free cell's range can be re-edited
    by double-clicking the cell.

    Signals:
        value_changed: Emitted with the parameter key whenever a
            value changes (a spin box was edited, a range was
            edited, or a saved state was restored).
        bounds_changed: Emitted with the parameter key and its new
            (lower, upper) bounds when a range is edited or a pinned
            parameter is unlocked.
        selection_changed: Emitted with the current `PlotSelection`
            whenever a plot control changes.
        history_changed: Emitted (with no payload) whenever the
            history dropdown's selection or the overlay checkbox
            changes; the window then rebuilds the figures from the
            last results, re-applying or dropping the overlay.
        history_restore_requested: Emitted when the *Use these
            parameters* button is clicked; the window restores the
            selected run's parameters without a re-run.
        simulation_changed: Emitted with the current
            `SimulationPeriod` whenever a simulation-period control
            changes; the window reassembles the run inputs from it.

    Args:
        input_data: The loaded calibration inputs (parameter bounds
            and the reaction network).
        selection: The plot selection to start from.
        parent: The parent widget; defaults to None.
        simulation: The simulation period to start from; defaults to
            `default_simulation(input_data.window)`.
    """

    value_changed = Signal(str)
    bounds_changed = Signal(str, float, float)
    selection_changed = Signal(PlotSelection)
    history_changed = Signal()
    history_restore_requested = Signal()
    simulation_changed = Signal(object)

    def __init__(
        self,
        input_data: GuiInputData,
        selection: PlotSelection,
        parent: QWidget | None = None,
        simulation: SimulationPeriod | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self._input_data: GuiInputData = input_data
        self._simulation: SimulationPeriod = (
            simulation
            if simulation is not None
            else default_simulation(input_data.window)
        )
        self._bounds: dict[str, tuple[float, float]] = dict(input_data.bounds)
        # The default of a free parameter is the midpoint of its
        # bounds; a degenerate parameter is pinned to its bound.
        self._values: dict[str, float] = {
            key: (lo if lo == hi else 0.5 * (lo + hi))
            for key, (lo, hi) in input_data.bounds.items()
        }
        self._rows: dict[str, FreeCell | PinnedCell] = {}
        self._groups: dict[str, ThemedGroup] = {}
        # Hydrology-only mode: the reactive-transport groups and
        # checkboxes are hidden (`set_hydro_only`).
        self._hydro_only: bool = False

        container: QWidget = QWidget()
        self._container_layout: QVBoxLayout = QVBoxLayout(container)
        self._container_layout.setContentsMargins(8, 8, 8, 8)
        self._container_layout.setSpacing(0)
        self.setWidget(container)

        self._sim_group: ThemedGroup = self._build_simulation_group(
            self._simulation
        )
        self._container_layout.addWidget(self._sim_group)
        self._build_param_groups(first_build=True)
        self._plots_group: ThemedGroup = self._build_plots_group(selection)
        self._container_layout.addWidget(self._plots_group)
        self._history_group: ThemedGroup = self._build_history_group()
        self._container_layout.addWidget(self._history_group)
        self._container_layout.addStretch()

    def param_values(self) -> dict[str, float]:
        """
        The current value of every parameter.

        Returns:
            A mapping of parameter key to value, in the bounds' key
            order.
        """
        return {key: self._values[key] for key in self._input_data.bounds}

    def current_bounds(self) -> dict[str, tuple[float, float]]:
        """
        The panel's current bounds for every parameter.

        The bounds are the loaded defaults until the user edits them
        by double-clicking a free cell (or unlocks a pinned
        parameter); `reset_bounds` restores the defaults.

        Returns:
            A mapping of parameter key to (lower, upper) bound, in
            the bounds' key order.
        """
        return {key: self._bounds[key] for key in self._input_data.bounds}

    def selection(self) -> PlotSelection:
        """
        The current figure selection, as held by the controls' state.

        Returns:
            The `PlotSelection` of the checked river species (in the
            panel's order), the checked zones (in the panel's zone
            order), the selected mineral, the streamflow toggle, and
            the plotting window's dates.
        """
        return PlotSelection(
            species=[
                name
                for name, box in self._species_boxes.items()
                if box.isChecked()
            ],
            zones=[
                zone
                for zone, box in self._zone_boxes.items()
                if box.isChecked()
            ],
            mineral=self._mineral_combo.currentText(),
            streamflow=self._streamflow_box.isChecked(),
            window_start=self._window_from_edit.date().toString(
                Qt.DateFormat.ISODate
            ),
            window_end=self._window_to_edit.date().toString(
                Qt.DateFormat.ISODate
            ),
        )

    def set_selection(self, selection: PlotSelection) -> None:
        """
        Set the controls' state to `selection`.

        The controls' signals are blocked while this runs, so the
        panel does not re-emit `selection_changed`.  Names not in the
        panel's controls (a selection saved against a different
        network, or species that have since been removed) are
        ignored, and the plotting window is clamped so its start
        does not exceed its end.

        Args:
            selection: The plot selection to apply.
        """
        self._streamflow_box.blockSignals(True)
        self._streamflow_box.setChecked(selection.streamflow)
        self._streamflow_box.blockSignals(False)
        for name, box in self._species_boxes.items():
            box.blockSignals(True)
            box.setChecked(name in selection.species)
            box.blockSignals(False)
        for zone, box in self._zone_boxes.items():
            box.blockSignals(True)
            box.setChecked(zone in selection.zones)
            box.blockSignals(False)
        # The combo keeps its current entry when the saved mineral
        # is not among its items.
        self._mineral_combo.blockSignals(True)
        mineral_index: int = self._mineral_combo.findText(selection.mineral)
        if mineral_index >= 0:
            self._mineral_combo.setCurrentIndex(mineral_index)
        self._mineral_combo.blockSignals(False)
        for edit, value in (
            (self._window_from_edit, selection.window_start),
            (self._window_to_edit, selection.window_end),
        ):
            # A date the picker cannot represent (a selection saved
            # against a different record) is ignored.
            date: QDate = QDate.fromString(value, Qt.DateFormat.ISODate)
            if date.isValid():
                edit.blockSignals(True)
                edit.setDate(date)
                edit.blockSignals(False)
        self._clamp_window()

    def simulation(self) -> SimulationPeriod:
        """
        The current simulation period, as held by the controls' state.

        Returns:
            The `SimulationPeriod` of the two date pickers and the
            spin-up spin box.
        """
        return SimulationPeriod(
            pd.Timestamp(self._sim_from_edit.date().toPython()),
            pd.Timestamp(self._sim_to_edit.date().toPython()),
            self._sim_spinup_spin.value(),
        )

    def set_simulation(self, period: SimulationPeriod) -> None:
        """
        Set the simulation-period controls to `period`.

        The controls' signals are blocked while this runs, so the
        panel does not re-emit `simulation_changed`.  Dates outside
        the loaded record's span are clamped by the pickers, a *from*
        date standing past the *to* date lifts the *to* date, and a
        spin-up longer than the spin box's maximum is clamped to it.

        Args:
            period: The simulation period to apply.
        """
        for edit in (self._sim_from_edit, self._sim_to_edit):
            edit.blockSignals(True)
        self._sim_from_edit.setDate(
            QDate(period.start.year, period.start.month, period.start.day)
        )
        self._sim_to_edit.setDate(
            QDate(period.end.year, period.end.month, period.end.day)
        )
        self._clamp_simulation()
        for edit in (self._sim_from_edit, self._sim_to_edit):
            edit.blockSignals(False)
        self._sim_spinup_spin.blockSignals(True)
        self._sim_spinup_spin.setValue(period.spinup_days)
        self._sim_spinup_spin.blockSignals(False)
        self._simulation = self.simulation()
        self._sim_summary.setText(self._simulation_summary_text())

    def set_hydro_only(self, enabled: bool) -> None:
        """
        Hide (or show) the reactive-transport parts of the panel.

        In hydrology-only mode the *Reactive transport* and
        *Initial state* groups and the streamflow, river-species,
        and mineral controls of the *Plots* group are hidden; the
        zone checkboxes and the plotting window stay visible (the
        hydrology figures are drawn from them too).  The hidden
        controls keep their state, so `selection()` still reports it
        (the window needs it when the user switches back to full
        mode).

        Args:
            enabled: True for hydrology-only mode.
        """
        self._hydro_only = enabled
        for name in ("reactive", "initial"):
            group: ThemedGroup | None = self._groups.get(name)
            if group is not None:
                group.setVisible(not enabled)
        for header in (
            self._streamflow_header,
            self._species_header,
            self._mineral_header,
        ):
            header.setVisible(not enabled)
        self._streamflow_box.setVisible(not enabled)
        for box in self._species_boxes.values():
            box.setVisible(not enabled)
        self._mineral_combo.setVisible(not enabled)

    def reset_bounds(self) -> dict[str, float]:
        """
        Restore the bounds to the loaded defaults and rebuild the
        parameter groups.

        The current values are clamped into the restored ranges and
        the four parameter groups are rebuilt in place (the
        plot-selection group is kept).  A previously unlocked
        parameter is pinned again when its default bounds are
        degenerate.

        Returns:
            The clamped parameter values, keyed by bounds key in the
            bounds' key order.
        """
        self._bounds = dict(self._input_data.bounds)
        for key in self._values:
            lo, hi = self._bounds[key]
            self._values[key] = min(max(self._values[key], lo), hi)
        self._build_param_groups(first_build=False)
        return self.param_values()

    def reload(
        self,
        input_data: GuiInputData,
        selection: PlotSelection,
    ) -> None:
        """
        Replace the loaded inputs and rebuild every panel group.

        Used when the window switches the selected model: the new
        spec's bounds, zones, labels, colors, and chemistry replace
        the old ones, and every parameter starts at its new default
        (a pinned parameter at its bound, a free one at the midpoint
        of its range).  The plot-selection group is rebuilt from
        ``selection``, the simulation-period group is rebuilt from the
        panel's current period, and the history group is kept (the
        window refills its dropdown).  The hydrology-only visibility
        is re-applied.

        Args:
            input_data: The new model's assembled inputs.
            selection: The plot selection to start from.
        """
        self._input_data = input_data
        self._bounds = dict(input_data.bounds)
        self._values = {
            key: (lo if lo == hi else 0.5 * (lo + hi))
            for key, (lo, hi) in input_data.bounds.items()
        }
        self._rows = {}
        self._groups = {}
        while self._container_layout.count():
            item = self._container_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._sim_group = self._build_simulation_group(self._simulation)
        self._container_layout.addWidget(self._sim_group)
        self._build_param_groups(first_build=True)
        self._plots_group = self._build_plots_group(selection)
        self._container_layout.addWidget(self._plots_group)
        self._history_group = self._build_history_group()
        self._container_layout.addWidget(self._history_group)
        self._container_layout.addStretch()
        self.set_hydro_only(self._hydro_only)

    def set_values(self, values: dict[str, float]) -> None:
        """
        Update the panel's parameter values in place, keeping the bounds.

        Unlike `restore_state`, the bounds are left exactly as they
        are and the groups are not rebuilt: each value is clamped
        into the current bounds, recorded, and pushed into its free
        cell's spin box.  A pinned cell (degenerate bounds) needs no
        touch — its value is its bound, and the clamped value the
        panel records equals it.  Skipping the rebuild keeps the
        scroll area's position and the cells themselves, so adopting
        a line search's best point leaves the panel where the user
        left it.  No signals are emitted: this is a state set, not a
        user change.

        Args:
            values: The new parameter values, keyed by bounds key.
                Names not in the current bounds are ignored.
        """
        for key, value in values.items():
            if key not in self._bounds:
                continue
            lo, hi = self._bounds[key]
            self._values[key] = min(max(float(value), lo), hi)
            cell: FreeCell | PinnedCell | None = self._rows.get(key)
            if cell is not None and isinstance(cell, FreeCell):
                cell.set_value(self._values[key])

    def restore_state(
        self,
        values: dict[str, float],
        bounds: dict[str, tuple[float, float]],
    ) -> None:
        """
        Apply saved parameter values and bounds to the panel.

        Used at startup to restore a saved run: the saved bounds
        replace the panel's current ones (a parameter whose saved
        bounds are degenerate is pinned again, one with a range is a
        free cell again), and the saved values are clamped into the
        saved bounds.  Names not in the loaded bounds (a state saved
        against a different network) are ignored; names missing from
        the saved values fall back to their default (the midpoint of
        the bounds).  No signals are emitted: this is a state set,
        not a user change.

        Args:
            values: The saved parameter values, keyed by bounds key.
            bounds: The saved (lower, upper) bounds, keyed by bounds
                key.
        """
        self._bounds = {
            key: (float(lo), float(hi))
            for key, (lo, hi) in bounds.items()
            if key in self._input_data.bounds
        }
        self._values = {}
        for key, (lo, hi) in self._bounds.items():
            if key in values:
                value: float = min(max(float(values[key]), lo), hi)
            else:
                value = lo if lo == hi else 0.5 * (lo + hi)
            self._values[key] = value
        self._build_param_groups(first_build=False)

    # =================== #

    def _build_param_groups(self, first_build: bool) -> None:
        """
        Build (or rebuild, after `reset_bounds`) the parameter
        groups from the current bounds.

        A group the selected model does not have (the catchment
        proportion of a single-column model) is skipped.  A rebuild
        creates fresh (visible) groups, so the hydrology-only mode's
        visibility is re-applied at the end.

        Args:
            first_build: True for the initial build (the groups are
                appended to an empty container); False for a rebuild
                (the old groups are removed and the new ones inserted
                before the plot-selection group).
        """
        if first_build:
            # Index 0 is the simulation-period group, added before this
            # call by `__init__` and `reload`; the parameter groups
            # follow it.
            insert_at: int = 1
        else:
            for group in self._groups.values():
                self._container_layout.removeWidget(group)
                group.deleteLater()
            insert_at = self._container_layout.indexOf(self._plots_group)

        candidates: dict[str, ThemedGroup | None] = {
            "hydrology": self._populate_hydrology(),
            "proportion": self._populate_proportion(),
            "reactive": self._populate_reactive(),
            "initial": self._populate_initial(),
        }
        self._groups = {
            name: group
            for name, group in candidates.items()
            if group is not None
        }
        for offset, group in enumerate(self._groups.values()):
            self._container_layout.insertWidget(insert_at + offset, group)
        if self._hydro_only:
            for name in ("reactive", "initial"):
                optional_group: ThemedGroup | None = self._groups.get(name)
                if optional_group is not None:
                    optional_group.setVisible(False)

    def _populate_hydrology(self) -> ThemedGroup:
        """
        The blue-themed hydrology group: one labelled row per zone,
        the zone's label in the label column and its parameter cells
        to the right of it.
        """
        group: ThemedGroup = ThemedGroup(
            "Hydrology",
            HYDRO_THEME,
            grid_columns=GRID_COLUMNS,
            label_column=True,
        )
        spec = self._input_data.spec
        for zone in spec.zones:
            zone_class: type[pt.HydrologicZone] = (
                spec.model_class.get_zone_type(zone)
            )
            group.add_labelled_row(
                ZoneHeader(
                    zone, spec.zone_labels[zone], spec.zone_colors[zone]
                ),
                [
                    self._make_param_cell(f"{zone}.{param}", group.theme)
                    for param in zone_class.parameter_names()
                ],
            )
        return group

    def _populate_proportion(self) -> ThemedGroup | None:
        """
        The blue-themed catchment-proportion group: one cell, or None
        when the model has no catchment split.
        """
        if "proportion.1" not in self._bounds:
            return None
        group: ThemedGroup = ThemedGroup(
            "Catchment proportion", HYDRO_THEME, grid_columns=GRID_COLUMNS
        )
        self._add_param_cell(group, "proportion.1")
        caption: QLabel = QLabel(
            "Fraction of the catchment area in the distal (hillslope) "
            "column; the riparian column receives the remaining fraction."
        )
        caption.setWordWrap(True)
        caption.setStyleSheet("color: gray;")
        caption.setContentsMargins(4, 2, 4, 0)
        group.add_header(caption)
        return group

    def _populate_reactive(self) -> ThemedGroup:
        """
        The red-themed reactive-transport group: one labelled row per
        zone holding that zone's storage parameters, and one indented
        labelled row per mineral holding that mineral's kinetic
        parameters in every reactive zone.
        """
        group: ThemedGroup = ThemedGroup(
            "Reactive transport",
            RT_THEME,
            grid_columns=GRID_COLUMNS,
            label_column=True,
        )
        spec = self._input_data.spec
        mineral_names: list[str] = self._input_data.network.mineral_names
        for zone in spec.zones:
            group.add_labelled_row(
                ZoneHeader(
                    zone, spec.zone_labels[zone], spec.zone_colors[zone]
                ),
                [
                    self._make_param_cell(f"{zone}.{param}", group.theme)
                    for param in RT_DIM_PARAMS
                ],
            )
            if not spec.zone_configs[zone].do_reactions:
                continue
            for mineral_id, mineral_name in enumerate(mineral_names):
                group.add_labelled_row(
                    MineralHeader(mineral_name),
                    [
                        self._make_param_cell(
                            f"{zone}.{field}[{mineral_id}]", group.theme
                        )
                        for field in MINERAL_PARAMS
                    ],
                )
        return group

    def _populate_initial(self) -> ThemedGroup | None:
        """
        The red-themed initial-state group: the calibrated
        exchange-site state per speciation zone.

        None when the network has no exchange site: the bounds
        carry no initial-state cells then (the gate `data`
        applies when it builds them), so the group has nothing
        to show.
        """
        if not self._input_data.network.has_exchange:
            return None
        group: ThemedGroup = ThemedGroup(
            "Initial state", RT_THEME, grid_columns=GRID_COLUMNS
        )
        for zone in self._input_data.spec.speciation_zones:
            self._add_param_cell(group, f"initial_state.{zone}_x")
        return group

    def _add_param_cell(self, group: ThemedGroup, key: str) -> None:
        """
        Add the cell for one parameter to `group`'s content, in the
        next free slot of its grid.
        """
        group.add_widget(self._make_param_cell(key, group.theme))

    def _make_param_cell(
        self, key: str, theme: Theme | None
    ) -> FreeCell | PinnedCell:
        """
        Build the cell for one parameter as a free spin-box cell or a
        pinned cell according to its current bounds, and register it as
        the panel's cell for that key.

        The cell is not placed: the caller decides where it goes, which
        is what lets a labelled row hand all of a zone's cells to the
        group at once.

        Args:
            key: The parameter's bounds key.
            theme: The theme of the group the cell belongs to.

        Returns:
            The cell, which is also `self._rows[key]`.
        """
        symbol: str = param_symbol(key)
        label: str = param_label(
            key,
            self._input_data.network.mineral_names,
            zone_labels=self._input_data.spec.zone_labels,
        )
        lo, hi = self._bounds[key]
        if lo == hi:
            pinned_cell: PinnedCell = PinnedCell(
                key, symbol, label, self._values[key]
            )
            pinned_cell.unlock_requested.connect(self._on_unlock_requested)
            self._connect_navigation(pinned_cell)
            self._rows[key] = pinned_cell
        else:
            free_cell: FreeCell = FreeCell(
                key, symbol, label, (lo, hi), self._values[key], theme
            )
            free_cell.value_changed.connect(self._on_value_changed)
            free_cell.edit_requested.connect(self._on_bounds_edit)
            self._connect_navigation(free_cell)
            self._rows[key] = free_cell
        return self._rows[key]

    def _build_simulation_group(self, period: SimulationPeriod) -> ThemedGroup:
        """
        The neutral "Simulation period" group: the scored span's two
        date pickers, the spin-up length, and a caption summarizing
        the run they describe.

        The pickers span the loaded record's forcing window, so a
        scored date outside the record cannot be selected; the
        spin-up box allows up to half the record's days (the cap
        `load_input_data` applies).  The group applies to the whole
        run in both modes and keeps no parameter cells, so it stays
        out of `self._groups` and a bounds reset leaves it in place.

        Args:
            period: The simulation period to start from.
        """
        group: ThemedGroup = ThemedGroup(
            "Simulation period", None, grid_columns=2
        )
        # The pickers span the loaded record's forcing window.
        window_start: str = self._input_data.window[0].strftime("%Y-%m-%d")
        window_end: str = self._input_data.window[1].strftime("%Y-%m-%d")
        self._sim_from_row: QWidget
        self._sim_from_edit: QDateEdit
        self._sim_from_row, self._sim_from_edit = labeled_date_edit(
            "From",
            period.start.strftime("%Y-%m-%d"),
            window_start,
            window_end,
        )
        self._sim_from_edit.dateTimeChanged.connect(
            self._on_simulation_from_changed
        )
        group.add_widget(self._sim_from_row)
        self._sim_to_row: QWidget
        self._sim_to_edit: QDateEdit
        self._sim_to_row, self._sim_to_edit = labeled_date_edit(
            "To",
            period.end.strftime("%Y-%m-%d"),
            window_start,
            window_end,
        )
        self._sim_to_edit.dateTimeChanged.connect(
            self._on_simulation_to_changed
        )
        group.add_widget(self._sim_to_row)

        spin_row: QWidget = QWidget()
        spin_layout: QHBoxLayout = QHBoxLayout(spin_row)
        spin_layout.setContentsMargins(0, 0, 0, 0)
        spin_layout.addWidget(QLabel("Spin-up (days)"))
        self._sim_spinup_spin: QSpinBox = QSpinBox()
        self._sim_spinup_spin.setToolTip(
            "Days of warm-up integrated before the scored start; the "
            "measured series are ignored over them."
        )
        self._sim_spinup_spin.setRange(0, len(self._input_data.record) // 2)
        self._sim_spinup_spin.setSuffix(" d")
        self._sim_spinup_spin.setValue(period.spinup_days)
        self._sim_spinup_spin.valueChanged.connect(
            self._on_simulation_spinup_changed
        )
        spin_layout.addWidget(self._sim_spinup_spin)
        spin_layout.addStretch()
        group.add_widget(spin_row)

        self._sim_summary: QLabel = QLabel()
        self._sim_summary.setWordWrap(True)
        self._sim_summary.setStyleSheet("color: gray;")
        group.add_header(self._sim_summary)

        self._simulation = self.simulation()
        self._sim_summary.setText(self._simulation_summary_text())
        return group

    def _build_plots_group(self, selection: PlotSelection) -> ThemedGroup:
        """
        The neutral "Plots" group: the controls that select what the
        figures draw, in figure order — the river-concentration
        figure's streamflow toggle, the river-species checkboxes
        (shared with the zone-concentration figure), the zone
        checkboxes (shared with the storage figure), the
        reaction-rate figure's single mineral, and the two date
        pickers that set the plotting window of every figure.

        The streamflow, species, and mineral headers are hidden
        together with their controls in hydrology-only mode, so
        they are kept for `set_hydro_only`; the zone and window
        sections stay visible in both modes.

        Args:
            selection: The control state to start from.
        """
        group: ThemedGroup = ThemedGroup("Plots", None, grid_columns=2)

        self._streamflow_header: QWidget = BoldHeader(
            "Streamflow (river-concentration figure)"
        )
        group.add_header(self._streamflow_header)
        self._streamflow_box: QCheckBox = QCheckBox(
            "Simulated and measured streamflow (inverted axis)"
        )
        self._streamflow_box.toggled.connect(self._on_selection_changed)
        group.add_widget(self._streamflow_box)

        self._species_header: QWidget = BoldHeader(
            "River species (river- and zone-concentration figures)"
        )
        group.add_header(self._species_header)
        self._species_boxes: dict[str, QCheckBox] = {}
        for name in self._input_data.conc_df.columns:
            box: QCheckBox = QCheckBox(name)
            box.toggled.connect(self._on_selection_changed)
            self._species_boxes[name] = box
            group.add_widget(box)

        self._zone_header: QWidget = BoldHeader(
            "Zones (storage and zone-concentration figures)"
        )
        group.add_header(self._zone_header)
        self._zone_boxes: dict[str, QCheckBox] = {}
        spec = self._input_data.spec
        for zone in spec.zones:
            box = QCheckBox(spec.zone_labels[zone])
            box.toggled.connect(self._on_selection_changed)
            self._zone_boxes[zone] = box
            group.add_widget(box)

        self._mineral_header: QWidget = BoldHeader(
            "Mineral (reaction-rate figure)"
        )
        group.add_header(self._mineral_header)
        self._mineral_combo: QComboBox = QComboBox()
        for name in self._input_data.network.mineral_names:
            self._mineral_combo.addItem(name)
        self._mineral_combo.currentIndexChanged.connect(
            self._on_mineral_changed
        )
        group.add_widget(self._mineral_combo)

        self._window_header: QWidget = BoldHeader(
            "Plotting period (all figures, dates)"
        )
        group.add_header(self._window_header)
        # The pickers span the loaded record's window, so a date
        # outside the record cannot be selected.
        window_start: str = self._input_data.window[0].strftime("%Y-%m-%d")
        window_end: str = self._input_data.window[1].strftime("%Y-%m-%d")
        self._window_from_row: QWidget
        self._window_from_edit: QDateEdit
        self._window_from_row, self._window_from_edit = labeled_date_edit(
            "From",
            DEFAULT_WINDOW_START,
            window_start,
            window_end,
        )
        self._window_from_edit.dateChanged.connect(
            self._on_window_from_changed
        )
        group.add_widget(self._window_from_row)
        self._window_to_row: QWidget
        self._window_to_edit: QDateEdit
        self._window_to_row, self._window_to_edit = labeled_date_edit(
            "To",
            DEFAULT_WINDOW_END,
            window_start,
            window_end,
        )
        self._window_to_edit.dateChanged.connect(
            self._on_window_to_changed
        )
        group.add_widget(self._window_to_row)

        self.set_selection(selection)
        return group

    def _build_history_group(self) -> ThemedGroup:
        """
        The neutral "History" group: the previous-runs dropdown, the
        *Overlay previous results* checkbox, and the *Use these
        parameters* button.

        The group keeps no parameter cells, so it stays out of
        `self._groups` and a bounds reset leaves it in place; the
        window fills the dropdown (with the saved run directories
        and the session's runs, newest first) and answers the two
        controls.
        """
        group: ThemedGroup = ThemedGroup("History", None)

        self._history_combo: QComboBox = QComboBox()
        self._history_combo.setToolTip(
            "The previous runs: the saved run directories and this "
            "session's runs, newest first."
        )
        self._history_combo.currentIndexChanged.connect(
            self._on_history_changed
        )
        group.add_widget(self._history_combo)

        self._history_overlay_checkbox: QCheckBox = QCheckBox(
            "Overlay previous results"
        )
        self._history_overlay_checkbox.setToolTip(
            "Draw the selected previous run's results faintly (half "
            "transparent) on the current figures."
        )
        self._history_overlay_checkbox.toggled.connect(
            self._on_history_changed
        )
        group.add_widget(self._history_overlay_checkbox)

        restore_button: QPushButton = QPushButton("Use these parameters")
        restore_button.setToolTip(
            "Restore the selected previous run's parameters to the "
            "panel, without a re-run."
        )
        restore_button.clicked.connect(self._on_history_restore)
        group.add_widget(restore_button)

        return group

    def set_history_items(self, labels: list[str]) -> None:
        """
        Replace the history dropdown's items.

        The dropdown's signals are blocked while the items are
        replaced, so the change does not re-emit
        `history_changed`; the previous selection is kept when its
        label is still present.

        Args:
            labels: The labels of the previous runs, newest first.
        """
        previous: str = self._history_combo.currentText()
        self._history_combo.blockSignals(True)
        self._history_combo.clear()
        self._history_combo.addItems(labels)
        index: int = self._history_combo.findText(previous)
        if index >= 0:
            self._history_combo.setCurrentIndex(index)
        self._history_combo.blockSignals(False)

    def history_selected_index(self) -> int:
        """
        The index of the dropdown's selected previous run.

        Returns:
            The index, or -1 when the dropdown is empty.
        """
        return self._history_combo.currentIndex()

    def history_overlay_enabled(self) -> bool:
        """Whether the *Overlay previous results* checkbox is on."""
        return self._history_overlay_checkbox.isChecked()

    def _connect_navigation(self, cell: FreeCell | PinnedCell) -> None:
        """
        Route a cell's navigation requests to `_navigate`.

        The signal carries only the pressed key, so the lambda binds
        the requesting cell: each connection captures its own cell.

        Args:
            cell: The cell whose `navigate_requested` is connected.
        """
        cell.navigate_requested.connect(
            lambda key: self._navigate(cell, key)
        )

    def _navigate(self, cell: FreeCell | PinnedCell, key: int) -> None:
        """
        Move the keyboard focus to the parameter cell nearest to
        `cell` in the direction of `key`.

        The nearest cell is the one whose centre lies furthest along
        the direction and least to its side: a cell qualifies when it
        lies in front of the source — its centre is further along the
        direction — and within twice the side distance (a widening
        cone around the direction), and of the qualifying cells the
        one with the smallest combined distance wins, ties going to
        the cell that comes first in the panel's reading order.  When
        no cell qualifies — at the panel's ends — the focus wraps to
        the panel's first cell for the forward directions (Right,
        Down) and to its last cell for the backward ones (Left, Up).
        The target is scrolled into view and both cells repaint, so
        the focus frame follows the focus.

        Args:
            cell: The cell that currently holds the focus.
            key: The pressed navigation key's code.
        """
        direction: tuple[int, int] | None = _NAV_DIRECTIONS.get(key)
        if direction is None:
            return
        dx, dy = direction
        source: QPoint = cell.mapTo(self, cell.rect().center())
        target: FreeCell | PinnedCell | None = None
        best: float = float("inf")
        for candidate in self._rows.values():
            if candidate is cell:
                continue
            centre: QPoint = candidate.mapTo(
                self, candidate.rect().center()
            )
            delta_x: float = centre.x() - source.x()
            delta_y: float = centre.y() - source.y()
            forward: float = delta_x * dx + delta_y * dy
            if forward <= 0:
                continue
            sideways: float = abs(delta_x * dy - delta_y * dx)
            if sideways > 2 * forward:
                continue
            distance: float = forward + sideways
            if distance < best:
                best = distance
                target = candidate
        if target is None:
            reading_order: list[str] = list(self._rows)
            wrap: str = reading_order[0] if dx + dy > 0 else reading_order[-1]
            target = self._rows[wrap]
        if isinstance(target, FreeCell):
            target._spin.setFocus()
        else:
            target.setFocus()
        self.ensureWidgetVisible(target)
        cell.update()
        target.update()

    def _on_value_changed(self, key: str) -> None:
        """Record a free cell's new value and re-emit it to the window."""
        cell: FreeCell | PinnedCell = self._rows[key]
        if isinstance(cell, FreeCell):
            self._values[key] = cell.value()
        self.value_changed.emit(key)

    def _on_bounds_edit(self, key: str) -> None:
        """
        Open the range dialog for `key` and apply the user's choice:
        a strict range replaces the cell's bounds, while a degenerate
        (static) one pins the parameter at its displayed value.
        """
        label: str = param_label(
            key,
            self._input_data.network.mineral_names,
            zone_labels=self._input_data.spec.zone_labels,
        )
        lo, hi = self._bounds[key]
        decimals: int = bound_decimals(lo, hi)
        hint: str = f"Current range: {lo:.{decimals}f} to {hi:.{decimals}f}."
        result: tuple[float, float] | None = BoundsDialog(
            f"Edit range — {label}", lo, hi, hint, self._values[key], self
        ).run()
        if result is None:
            return
        new_lo, new_hi = result

        cell: FreeCell | PinnedCell = self._rows[key]
        if not isinstance(cell, FreeCell):
            return
        if new_lo == new_hi:
            # Static value: pin the parameter at the displayed value.
            v: float = new_lo
            self._bounds[key] = (v, v)
            self._values[key] = v
            # Convert exactly as the group builder does.
            group: ThemedGroup = self._group_of(key)
            pinned: PinnedCell = PinnedCell(
                key, param_symbol(key), label, v
            )
            group.replace_widget(cell, pinned)
            pinned.unlock_requested.connect(self._on_unlock_requested)
            self._connect_navigation(pinned)
            self._rows[key] = pinned
            self.bounds_changed.emit(key, v, v)
            self.value_changed.emit(key)
        else:
            self._bounds[key] = (new_lo, new_hi)
            cell.set_bounds(new_lo, new_hi)
            self._values[key] = cell.value()
            self.bounds_changed.emit(key, new_lo, new_hi)
            self.value_changed.emit(key)

    def _on_unlock_requested(self, key: str) -> None:
        """
        Open the range dialog for a pinned parameter and, if the user
        accepts a strict range, convert the cell into a free cell in
        place.  A degenerate (static) result is a no-op: the cell is
        already pinned at that value.
        """
        label: str = param_label(
            key,
            self._input_data.network.mineral_names,
            zone_labels=self._input_data.spec.zone_labels,
        )
        value: float = self._values[key]
        # A sensible first range around the pinned value: a symmetric
        # span of half the value, or ±1 for a value pinned at zero.
        span: float = abs(value) / 2 if value != 0 else 1.0
        lo, hi = value - span, value + span
        hint: str = (
            f"{label} is pinned to {value:.4f}.  Choose a range to make "
            "it adjustable; the current value is kept."
        )
        result: tuple[float, float] | None = BoundsDialog(
            f"Edit range — {label}", lo, hi, hint, value, self
        ).run()
        if result is None:
            return
        new_lo, new_hi = result
        if new_lo == new_hi:
            return
        self._bounds[key] = (new_lo, new_hi)
        self._values[key] = min(max(self._values[key], new_lo), new_hi)

        group: ThemedGroup = self._group_of(key)
        free_cell: FreeCell = FreeCell(
            key,
            param_symbol(key),
            label,
            (new_lo, new_hi),
            self._values[key],
            group.theme,
        )
        free_cell.value_changed.connect(self._on_value_changed)
        free_cell.edit_requested.connect(self._on_bounds_edit)
        self._connect_navigation(free_cell)
        group.replace_widget(self._rows[key], free_cell)
        self._rows[key] = free_cell

        self.bounds_changed.emit(key, new_lo, new_hi)
        self.value_changed.emit(key)

    def _on_selection_changed(self, _checked: bool) -> None:
        """A plot checkbox was toggled: recompute and emit the selection."""
        self.selection_changed.emit(self.selection())

    def _on_mineral_changed(self, _index: int) -> None:
        """The mineral combo moved: recompute and emit the selection."""
        self.selection_changed.emit(self.selection())

    def _on_window_from_changed(self, _date: QDate) -> None:
        """
        The *from* date moved: lift the *to* date to at least the
        *from* date, then emit the new window.
        """
        if self._window_to_edit.date() < self._window_from_edit.date():
            self._window_to_edit.blockSignals(True)
            self._window_to_edit.setDate(self._window_from_edit.date())
            self._window_to_edit.blockSignals(False)
        self.selection_changed.emit(self.selection())

    def _on_window_to_changed(self, _date: QDate) -> None:
        """
        The *to* date moved: lower the *from* date to at most the
        *to* date, then emit the new window.
        """
        if self._window_from_edit.date() > self._window_to_edit.date():
            self._window_from_edit.blockSignals(True)
            self._window_from_edit.setDate(self._window_to_edit.date())
            self._window_from_edit.blockSignals(False)
        self.selection_changed.emit(self.selection())

    def _clamp_window(self) -> None:
        """
        Keep the plotting window ordered without emitting: when the
        *from* date stands past the *to* date, the *to* date is
        lifted to it.  Used by `set_selection`, whose signal blocks
        make the emitted change redundant.
        """
        if self._window_to_edit.date() < self._window_from_edit.date():
            self._window_to_edit.blockSignals(True)
            self._window_to_edit.setDate(self._window_from_edit.date())
            self._window_to_edit.blockSignals(False)

    def _on_simulation_from_changed(self, _moment: QDateTime) -> None:
        """
        The *from* date moved: lift the *to* date to at least the
        *from* date, then re-emit the period.

        Mirrors `_on_window_from_changed`: the fix is applied with the
        other picker's signals blocked, so exactly one
        `simulation_changed` follows.
        """
        if self._sim_to_edit.date() < self._sim_from_edit.date():
            self._sim_to_edit.blockSignals(True)
            self._sim_to_edit.setDate(self._sim_from_edit.date())
            self._sim_to_edit.blockSignals(False)
        self._update_simulation()

    def _on_simulation_to_changed(self, _moment: QDateTime) -> None:
        """
        The *to* date moved: lower the *from* date to at most the *to*
        date, then re-emit the period.

        Mirrors `_on_window_to_changed`.
        """
        if self._sim_from_edit.date() > self._sim_to_edit.date():
            self._sim_from_edit.blockSignals(True)
            self._sim_from_edit.setDate(self._sim_to_edit.date())
            self._sim_from_edit.blockSignals(False)
        self._update_simulation()

    def _on_simulation_spinup_changed(self, _days: int) -> None:
        """The spin-up box moved: re-emit the period."""
        self._update_simulation()

    def _update_simulation(self) -> None:
        """Refresh the stored period and summary, then emit once."""
        self._simulation = self.simulation()
        self._sim_summary.setText(self._simulation_summary_text())
        self.simulation_changed.emit(self._simulation)

    def _clamp_simulation(self) -> None:
        """
        Keep the scored span ordered without emitting: when the *from*
        date stands past the *to* date, the *to* date is lifted to it.
        Used by `set_simulation`, whose signal blocks make the emitted
        change redundant.
        """
        if self._sim_to_edit.date() < self._sim_from_edit.date():
            self._sim_to_edit.blockSignals(True)
            self._sim_to_edit.setDate(self._sim_from_edit.date())
            self._sim_to_edit.blockSignals(False)

    def _simulation_summary_text(self) -> str:
        """
        The caption of the current period: its dates, warm-up length,
        and scored-day count.
        """
        period: SimulationPeriod = self._simulation
        scored_days: int = (period.end - period.start).days + 1
        return (
            f"{period.start.date()} → {period.end.date()}"
            f"  ·  {period.spinup_days} d warm-up"
            f"  ·  {scored_days} scored days"
        )

    def _on_history_changed(self) -> None:
        """Re-emit a change of the history dropdown or the overlay checkbox."""
        self.history_changed.emit()

    def _on_history_restore(self) -> None:
        """Re-emit the *Use these parameters* button's click."""
        self.history_restore_requested.emit()

    def _group_of(self, key: str) -> ThemedGroup:
        """
        The parameter group containing the cell for `key`.

        Args:
            key: The parameter's bounds key.

        Returns:
            The group whose content widget is the cell's parent.

        Raises:
            KeyError: Raised when no group contains the cell.
        """
        cell: FreeCell | PinnedCell = self._rows[key]
        for group in self._groups.values():
            if cell.parentWidget() is group.content():
                return group
        raise KeyError(f"No parameter group found for {key!r}.")
    # =================== #
# =============== #
