"""
Collapsible section — a header you click to show or hide its contents,
like the panels in Blender's Properties editor or Maya's Attribute Editor.

Signals:
    toggled(expanded: bool)
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QSizePolicy, QToolButton, QVBoxLayout, QWidget


class CollapsibleSection(QWidget):

    toggled = pyqtSignal(bool)

    def __init__(self, title: str, content: QWidget, parent: QWidget | None = None,
                 expanded: bool = True):
        super().__init__(parent)
        self._header = QToolButton()
        self._header.setText(title)
        self._header.setCheckable(True)
        self._header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._header.setStyleSheet(
            "QToolButton { border: none; font-weight: bold; text-align: left; padding: 3px 0; }")
        self._header.toggled.connect(self._on_toggled)
        self.content = content

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self._header)
        layout.addWidget(content)
        self.set_expanded(expanded)

    def is_expanded(self) -> bool:
        return self._header.isChecked()

    def set_expanded(self, expanded: bool):
        self._header.setChecked(expanded)
        self._on_toggled(expanded)          # also when unchanged (initial state)

    def _on_toggled(self, expanded: bool):
        self._header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.content.setVisible(expanded)
        self.toggled.emit(expanded)
