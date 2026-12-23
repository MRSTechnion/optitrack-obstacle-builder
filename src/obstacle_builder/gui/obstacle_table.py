"""
Obstacle table widget — shows rigid bodies with inline rename support.

Each row:
    ● colour dot  |  name (editable)  |  marker count  |  volume

Several rows can be selected (Ctrl / Shift + click).

Signals:
    selection_changed(names: list)      — the selected rows changed
    name_changed(old_name, new_name)    — user committed a rename
    delete_pressed()                    — the Delete key, on the selection
"""

from __future__ import annotations

from PyQt6.QtCore import QItemSelection, QItemSelectionModel, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPalette, QPen
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
)

from ..colours import default_colour
from ..geometry.hull import HullResult
from ..natnet.types import RigidBody


class _ColourHighlight(QStyledItemDelegate):
    """
    The selected row is tinted with its obstacle's own colour, with a line in
    that colour above and below it and bold text — instead of the theme's
    selection colour, which would hide the obstacle's colour.
    """

    def __init__(self, table: ObstacleTable):
        super().__init__(table)
        self._table = table

    def paint(self, painter, option, index):
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        option.state &= ~(QStyle.StateFlag.State_Selected | QStyle.StateFlag.State_HasFocus)
        if selected:
            option.font.setBold(True)
        super().paint(painter, option, index)
        if not selected:
            return
        colour = QColor(self._table.colour_for(self._table._row_to_name.get(index.row(), "")))
        r = option.rect
        if index.column() != 0:                       # the colour cell stays as it is
            tint = QColor(colour)
            tint.setAlpha(70)
            painter.fillRect(r, tint)
        painter.save()
        painter.setPen(QPen(colour.lighter(130), 2))
        painter.drawLine(r.left(), r.top() + 1, r.right(), r.top() + 1)
        painter.drawLine(r.left(), r.bottom(), r.right(), r.bottom())
        painter.restore()

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        if self._table.selectionModel().isSelected(index):
            option.font.setBold(True)


class ObstacleTable(QTableWidget):

    selection_changed = pyqtSignal(list)       # names, in table order
    name_changed      = pyqtSignal(str, str)   # old, new
    delete_pressed    = pyqtSignal()

    _COLUMNS = ("", "Name", "Markers", "Vol (cm³)")

    def __init__(self, parent=None):
        super().__init__(0, len(self._COLUMNS), parent)
        # Names used by things not in the table (e.g. points of interest),
        # which an obstacle cannot be renamed to (compared ignoring case)
        self.names_elsewhere = lambda: set()

        self.setHorizontalHeaderLabels(self._COLUMNS)
        self.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch
        )
        self.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Fixed
        )
        self.setColumnWidth(0, 20)
        self.setColumnWidth(2, 60)
        self.setColumnWidth(3, 70)

        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked)
        self.verticalHeader().setVisible(False)
        self.setAlternatingRowColors(True)
        self.setItemDelegate(_ColourHighlight(self))
        # No theme selection colour (it would cover the obstacle's): the
        # delegate draws the selection in the obstacle's own colour
        pal = self.palette()
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
            pal.setColor(group, QPalette.ColorRole.Highlight, QColor(0, 0, 0, 0))
            pal.setColor(group, QPalette.ColorRole.HighlightedText,
                         pal.color(group, QPalette.ColorRole.Text))
        self.setPalette(pal)

        # Internal state
        self._name_to_row:  dict[str, int]   = {}
        self._row_to_name:  dict[int, str]   = {}
        self._row_colours:  dict[int, str]   = {}
        self._editing_name: dict[int, str]   = {}   # row → original name

        self.itemSelectionChanged.connect(self._on_selection_changed)
        self.itemChanged.connect(self._on_item_changed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_from_hulls(
        self,
        hulls:   dict[str, HullResult],
        bodies:  list[RigidBody],
        marker_counts: dict[str, int] | None = None,   # overrides (saved sessions)
        unbuilt: list[str] = (),   # bodies that could not be built (listed, greyed)
    ):
        """
        Rebuild the table from the current hull results.
        Preserves any renames the user has already made.
        `unbuilt` rows can be selected (e.g. to make a flat gate a frame) but
        not renamed.
        """
        # Block signals while rebuilding to avoid spurious itemChanged events
        self.blockSignals(True)
        self.setRowCount(0)
        self._name_to_row.clear()
        self._row_to_name.clear()
        self._row_colours.clear()

        body_map = {b.name: b for b in bodies}

        for i, (name, hull) in enumerate(hulls.items()):
            colour = hull.colour or default_colour(i)
            body   = body_map.get(name)
            if hull.virtual:
                markers = "—"                              # drawn, not tracked
            elif marker_counts and name in marker_counts:
                markers = marker_counts[name]
            else:
                markers = body.marker_count if body else len(hull.vertices)
            volume_cm3 = round(hull.volume * 1e6, 1)

            self.insertRow(i)
            self._add_row(i, name, markers, volume_cm3, colour)
            glyph = ("□", "Frame") if hull.frame is not None else \
                    ("⊓", "Tunnel") if hull.tunnel is not None else \
                    ("⇡", "Extruded outline (from the floor up)") if hull.extrude is not None else \
                    (("○", "Cylinder on a loose marker") if hull.primitive.kind == "cylinder" else
                     ("▭", "Box on a loose marker")) if hull.primitive is not None else \
                    ("▦", "Virtual wall (drawn, for planners)") if hull.virtual else None
            if glyph:
                dot = self.item(i, 0)
                dot.setText(glyph[0])
                dot.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                dot.setForeground(QBrush(QColor("white")))
                dot.setToolTip(glyph[1])

        body_map = {b.name: b for b in bodies}
        for name in unbuilt:
            row = self.rowCount()
            self.insertRow(row)
            body = body_map.get(name)
            self._add_row(row, name, body.marker_count if body else 0, "—", "#555555")
            tip = ("Not built: tracking lost, too few markers, or markers in one plane.\n"
                   "A gate or hoop: choose Properties → Frame.")
            for col in range(self.columnCount()):
                item = self.item(row, col)
                item.setToolTip(tip)
                item.setForeground(QBrush(QColor("gray")))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)

        self.blockSignals(False)

    def clear(self):
        self.setRowCount(0)
        self._name_to_row.clear()
        self._row_to_name.clear()
        self._row_colours.clear()

    def colour_for(self, name: str) -> str:
        """Return the hex colour for the named obstacle."""
        row = self._name_to_row.get(name)
        if row is None:
            return "#888888"
        return self._row_colours.get(row, "#888888")

    def select_by_name(self, name: str):
        """Select the row with the given obstacle name (only it)."""
        self.select_names([name])

    def select_names(self, names):
        """Select the rows of these obstacles (only them)."""
        rows = [self._name_to_row[n] for n in names if n in self._name_to_row]
        model, sel = self.model(), self.selectionModel()
        selection = QItemSelection()
        for row in rows:
            selection.select(model.index(row, 0), model.index(row, self.columnCount() - 1))
        sel.select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        if rows:
            sel.setCurrentIndex(model.index(rows[0], 1), QItemSelectionModel.SelectionFlag.NoUpdate)

    def selected_names(self) -> list[str]:
        rows = sorted(i.row() for i in self.selectionModel().selectedRows())
        return [self._row_to_name[r] for r in rows if r in self._row_to_name]

    def keyPressEvent(self, event):
        if (event.key() == Qt.Key.Key_Delete
                and self.state() != QAbstractItemView.State.EditingState):
            self.delete_pressed.emit()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _add_row(
        self,
        row:        int,
        name:       str,
        markers:    int | str,
        volume_cm3: float | str,
        colour:     str,
    ):
        # Colour dot cell (not editable)
        dot = QTableWidgetItem()
        dot.setBackground(QBrush(QColor(colour)))
        dot.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        self.setItem(row, 0, dot)

        # Name cell (editable on double-click)
        name_item = QTableWidgetItem(name)
        name_item.setFlags(
            Qt.ItemFlag.ItemIsEnabled |
            Qt.ItemFlag.ItemIsSelectable |
            Qt.ItemFlag.ItemIsEditable
        )
        self.setItem(row, 1, name_item)

        # Marker count (not editable)
        mk = QTableWidgetItem(str(markers))
        mk.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        mk.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setItem(row, 2, mk)

        # Volume (not editable)
        vol = QTableWidgetItem(str(volume_cm3))
        vol.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        vol.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setItem(row, 3, vol)

        self._name_to_row[name] = row
        self._row_to_name[row]  = name
        self._row_colours[row]  = colour

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_selection_changed(self):
        self.selection_changed.emit(self.selected_names())

    def _on_item_changed(self, item: QTableWidgetItem):
        """Called when any cell is edited. We only care about column 1 (name)."""
        if item.column() != 1:
            return

        row      = item.row()
        new_name = item.text().strip()
        old_name = self._row_to_name.get(row, "")

        if not new_name:
            # Reject empty name — restore original
            self.blockSignals(True)
            item.setText(old_name)
            self.blockSignals(False)
            return

        if new_name == old_name:
            return

        # Check for duplicate names
        if new_name in self._name_to_row or new_name.lower() in {
                n.lower() for n in self.names_elsewhere()}:
            self.blockSignals(True)
            item.setText(old_name)
            self.blockSignals(False)
            return

        # Commit rename
        del self._name_to_row[old_name]
        self._name_to_row[new_name] = row
        self._row_to_name[row]      = new_name

        self.name_changed.emit(old_name, new_name)