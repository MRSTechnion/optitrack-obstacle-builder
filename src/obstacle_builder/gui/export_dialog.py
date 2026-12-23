"""
Export dialog — where and how to save the session (File → Export scene…).

    Folder     : where the session folder is created (remembered)
    Name       : the session folder's name, with the date and time added
                 unless unticked
    Notes      : free text saved in scene.json
    Also write : OBJ models next to the STLs, the whole scene as one OBJ,
                 a Gazebo world and/or an OctoMap

The dialog only collects ExportOptions; MainWindow.export_to() does the
export. It shows the folder that will be created; if a session of that
name exists, it says it will be replaced and asks before exporting (the
old one goes to the Trash).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..scene.scene_writer import session_folder_name

_BAD_CHARS = set('/\\:*?"<>|')


@dataclass
class ExportOptions:
    folder:   Path
    name:     str  = "session"
    add_time: bool = True
    notes:    str  = ""
    gazebo:   bool = False
    octomap:  bool = False
    obj:      bool = False
    scene_obj: bool = False

    def session_name(self) -> str:
        return session_folder_name(self.name, self.add_time)

    def target(self) -> Path:
        return self.folder / self.session_name()

    def replaces(self) -> bool:
        """A session of this name exists: exporting replaces it."""
        return self.target().exists()

    def problem(self) -> str | None:
        """Why this cannot be exported as is, or None."""
        name = self.session_name()
        if not name:
            return "Enter a name, or tick “Add date and time”."
        if _BAD_CHARS & set(name) or name in (".", "..") or name.startswith("."):
            return "The name cannot start with . or contain / \\ : * ? \" < > |"
        if self.target().exists() and not self.target().is_dir():
            return "A file (not a session folder) has this name in the folder."
        return None


class ExportDialog(QDialog):

    def __init__(self, options: ExportOptions, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Export scene")
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)   # never squeezed
        form = QFormLayout()
        layout.addLayout(form)

        self._folder = QLineEdit(str(options.folder))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self._folder, stretch=1)
        row.addWidget(browse)
        form.addRow("Folder:", row)

        self._name = QLineEdit(options.name)
        self._name.setPlaceholderText("session")
        self._add_time = QCheckBox("Add date and time")
        self._add_time.setChecked(options.add_time)
        self._add_time.setToolTip("e.g. setupA → setupA_20261129_121500, so names never collide")
        row = QHBoxLayout()
        row.addWidget(self._name, stretch=1)
        row.addWidget(self._add_time)
        form.addRow("Name:", row)

        self._preview = QLabel()
        form.addRow("", self._preview)

        self._notes = QLineEdit(options.notes)
        self._notes.setPlaceholderText("optional — saved in scene.json, e.g. experiment setup A")
        form.addRow("Notes:", self._notes)

        self._obj = QCheckBox("OBJ models (.obj)")
        self._obj.setChecked(options.obj)
        self._obj.setToolTip("Every model as OBJ too, next to its STL, with its colour "
                             "(models/materials.mtl). For Blender, Unity, Isaac Sim…")
        self._scene_obj = QCheckBox("Whole scene as one OBJ (scene.obj)")
        self._scene_obj.setChecked(options.scene_obj)
        self._scene_obj.setToolTip("Every model placed in the room, one named object each, "
                                   "with its colour (scene.mtl). To view or render the scene.")
        self._gazebo = QCheckBox("Gazebo world (world.sdf)")
        self._gazebo.setChecked(options.gazebo)
        self._gazebo.setToolTip("Run it with: gz sim world.sdf. Same as obstacle-builder-gazebo.")
        self._octomap = QCheckBox("OctoMap (octomap.bt)")
        self._octomap.setChecked(options.octomap)
        self._octomap.setToolTip("5 cm 3D occupancy map. Same as obstacle-builder-octomap.")
        grid = QGridLayout()
        grid.addWidget(self._obj, 0, 0)
        grid.addWidget(self._scene_obj, 0, 1)
        grid.addWidget(self._gazebo, 1, 0)
        grid.addWidget(self._octomap, 1, 1)
        grid.setColumnStretch(2, 1)
        form.addRow("Also write:", grid)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Export")
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        for w in (self._folder, self._name):
            w.textChanged.connect(self._update_preview)
        self._add_time.toggled.connect(self._update_preview)
        self._update_preview()
        self.resize(max(self.sizeHint().width(), 560), self.sizeHint().height())

    def options(self) -> ExportOptions:
        return ExportOptions(
            folder   = Path(self._folder.text().strip()).expanduser(),
            name     = self._name.text().strip(),
            add_time = self._add_time.isChecked(),
            notes    = self._notes.text().strip(),
            gazebo   = self._gazebo.isChecked(),
            octomap  = self._octomap.isChecked(),
            obj      = self._obj.isChecked(),
            scene_obj = self._scene_obj.isChecked(),
        )

    def accept(self):
        """Export — after confirming, if it replaces an existing session."""
        opts = self.options()
        if opts.replaces():
            answer = QMessageBox.question(
                self, "Replace session?",
                f"“{opts.session_name()}” already exists in\n{opts.folder}\n\n"
                "Replace it? The old folder, with everything in it, is moved to the Trash.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return                                   # back to the dialog
        super().accept()

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, "Choose the export folder",
                                                self._folder.text())
        if path:
            self._folder.setText(path)

    def _update_preview(self, *_):
        opts = self.options()
        problem = opts.problem()
        ok = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setEnabled(problem is None)
        if problem:
            self._preview.setText(problem)
            self._preview.setToolTip("")
            self._preview.setStyleSheet("color: #c0392b;")
        elif opts.replaces():
            self._preview.setText(f"Replaces the existing session: {opts.session_name()}")
            self._preview.setToolTip(f"{opts.target()}\nThe old folder is moved to the Trash.")
            self._preview.setStyleSheet("color: #e67e22;")
        else:
            self._preview.setText(f"Creates the folder: {opts.session_name()}")
            self._preview.setToolTip(str(opts.target()))
            self._preview.setStyleSheet("color: gray;")
