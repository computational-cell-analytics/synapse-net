import os
import sys
from contextlib import contextmanager
from pathlib import Path

import napari
import numpy as np
import qtpy.QtWidgets as QtWidgets

from napari.utils.notifications import show_info
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSpinBox, QComboBox, QCheckBox
)
from superqt import QCollapsible

try:
    from napari_skimage_regionprops import add_table
except ImportError:
    add_table = None


class _SilencePrint:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout


def _get_layer_voxel_size(layer):
    """Return the voxel size in nm of a layer and where it was found, or (None, None).

    The voxel size is read from ``layer.metadata["voxel_size"]`` (set by the SynapseNet reader), or else
    from ``layer.scale`` if the layer has a physical length unit.
    """
    axes = "zyx" if layer.ndim == 3 else "yx"
    voxel_size = layer.metadata.get("voxel_size")
    if voxel_size and all(voxel_size.get(ax, 0) > 0 for ax in axes):
        return {ax: float(voxel_size[ax]) for ax in axes}, "file metadata"
    if layer.ndim not in (2, 3):
        return None, None
    try:
        sizes = [(scale * unit).to("nm").magnitude for scale, unit in zip(layer.scale, layer.units)]
    except Exception:  # The unit is not a length, e.g. the default 'pixel'.
        return None, None
    return dict(zip(axes, sizes)), "layer scale"


class BaseWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.viewer = napari.current_viewer()
        self.attribute_dict = {}

    def _create_layer_selector(self, selector_name, layer_type="Image", prefer_substring=None):
        """Create a layer selector for an image or labels and store it in a dictionary.

        Args:
            selector_name (str): The name of the selector, used as a key in the dictionary.
            layer_type (str): The type of layer to filter for ("Image" or "Labels").
            prefer_substring (str, optional): If given, the selector auto-defaults to the first
                layer whose name contains this substring (case-insensitive); falls back to the first
                layer otherwise. Applied only when there is no valid current selection (initial
                population or the selected layer was removed); a user's manual choice is preserved.
        """
        if not hasattr(self, "layer_selectors"):
            self.layer_selectors = {}

        # Determine the annotation type for the widget
        if layer_type == "Image":
            layer_filter = napari.layers.Image
        elif layer_type == "Labels":
            layer_filter = napari.layers.Labels
        elif layer_type == "Shapes":
            layer_filter = napari.layers.Shapes
        else:
            raise ValueError("layer_type must be either 'Image' or 'Labels'.")

        selector_widget = QtWidgets.QWidget()
        image_selector = QtWidgets.QComboBox()
        layer_label = QtWidgets.QLabel(f"{selector_name}:")

        # Populate initial options
        self._update_selector(selector=image_selector, layer_filter=layer_filter, prefer_substring=prefer_substring)

        # Update selector on layer events
        self.viewer.layers.events.inserted.connect(
            lambda event: self._update_selector(image_selector, layer_filter, prefer_substring)
        )
        self.viewer.layers.events.removed.connect(
            lambda event: self._update_selector(image_selector, layer_filter, prefer_substring)
        )

        # Store the selector in the dictionary
        self.layer_selectors[selector_name] = selector_widget

        # Set up layout
        layout = QVBoxLayout()
        layout.addWidget(layer_label)
        layout.addWidget(image_selector)
        selector_widget.setLayout(layout)
        return selector_widget

    def _update_selector(self, selector, layer_filter, prefer_substring=None):
        """Update a single selector with the current image layers in the viewer.

        The user's current selection is preserved if that layer still exists. Only when there is
        no valid current selection (initial population, or the selected layer was removed) does the
        default apply: the first layer whose name contains ``prefer_substring`` (case-insensitive)
        if given, otherwise the first layer (QComboBox default).
        """
        previous = selector.currentText()
        selector.blockSignals(True)
        selector.clear()
        image_layers = [layer.name for layer in self.viewer.layers if isinstance(layer, layer_filter)]
        selector.addItems(image_layers)
        if previous in image_layers:
            selector.setCurrentText(previous)
        elif prefer_substring:
            needle = prefer_substring.lower()
            match = next((name for name in image_layers if needle in name.lower()), None)
            if match is not None:
                selector.setCurrentText(match)
        selector.blockSignals(False)
        if selector.currentText() != previous:
            selector.currentTextChanged.emit(selector.currentText())

    @contextmanager
    def _computing(self, button, busy_text, idle_text, message):
        """Show a busy state around a synchronous, GUI-thread-blocking action, then restore it.

        Disables and relabels ``button``, sets a wait cursor, shows ``message`` and forces one repaint
        so the busy state is painted *before* the blocking call — otherwise none of it would render
        until the call returned and the button would just look stuck. The cursor, button label and
        enabled state are restored on exit (also on error). Disabling the button also blocks a
        re-entrant second click while the action is in flight. All Qt calls are guarded so they no-op
        without a running QApplication.
        """
        app = QApplication.instance()
        button.setEnabled(False)
        button.setText(busy_text)
        if app is not None:
            QApplication.setOverrideCursor(Qt.WaitCursor)
        show_info(message)
        if app is not None:
            app.processEvents()
        try:
            yield
        finally:
            if app is not None:
                QApplication.restoreOverrideCursor()
            button.setEnabled(True)
            button.setText(idle_text)

    def _get_layer_selector_layer(self, selector_name):
        """Return the layer currently selected in a given selector."""
        if selector_name in self.layer_selectors:
            selector_widget = self.layer_selectors[selector_name]

            # Retrieve the QComboBox from the QWidget's layout
            image_selector = selector_widget.layout().itemAt(1).widget()

            if isinstance(image_selector, QComboBox):
                selected_layer_name = image_selector.currentText()
                if selected_layer_name in self.viewer.layers:
                    return self.viewer.layers[selected_layer_name]
        return None  # Return None if layer not found

    def _get_layer_selector_data(self, selector_name, return_metadata=False):
        """Return the data for the layer currently selected in a given selector."""
        if selector_name in self.layer_selectors:
            selector_widget = self.layer_selectors[selector_name]

            # Retrieve the QComboBox from the QWidget's layout
            image_selector = selector_widget.layout().itemAt(1).widget()

            if isinstance(image_selector, QComboBox):
                selected_layer_name = image_selector.currentText()
                if selected_layer_name in self.viewer.layers:
                    layer = self.viewer.layers[selected_layer_name]
                    if return_metadata:
                        return layer.metadata
                    # Lazy (dask / zarr) data is loaded into memory; multiscale data uses the full resolution.
                    if isinstance(layer, (napari.layers.Image, napari.layers.Labels)):
                        return np.asarray(layer.data[0] if layer.multiscale else layer.data)
                    return layer.data
        return None  # Return None if layer not found

    def _add_string_param(self, name, value, title=None, placeholder=None, layout=None, tooltip=None):
        if layout is None:
            layout = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel(title or name)
        if tooltip:
            label.setToolTip(tooltip)
        layout.addWidget(label)
        param = QtWidgets.QLineEdit()
        param.setText(value)
        if placeholder is not None:
            param.setPlaceholderText(placeholder)
        param.textChanged.connect(lambda val: setattr(self, name, val))
        if tooltip:
            param.setToolTip(tooltip)
        layout.addWidget(param)
        return param, layout

    def _add_float_param(self, name, value, title=None, min_val=0.0, max_val=1.0, decimals=2,
                         step=0.01, layout=None, tooltip=None):
        if layout is None:
            layout = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel(title or name)
        if tooltip:
            label.setToolTip(tooltip)
        layout.addWidget(label)
        param = QtWidgets.QDoubleSpinBox()
        param.setRange(min_val, max_val)
        param.setDecimals(decimals)
        param.setValue(value)
        param.setSingleStep(step)
        param.valueChanged.connect(lambda val: setattr(self, name, val))
        if tooltip:
            param.setToolTip(tooltip)
        layout.addWidget(param)
        return param, layout

    def _add_int_param(self, name, value, min_val, max_val, title=None, step=1, layout=None, tooltip=None):
        if layout is None:
            layout = QHBoxLayout()
        label = QLabel(title or name)
        if tooltip:
            label.setToolTip(tooltip)
        layout.addWidget(label)
        param = QSpinBox()
        param.setRange(min_val, max_val)
        param.setValue(value)
        param.setSingleStep(step)
        param.valueChanged.connect(lambda val: setattr(self, name, val))
        if tooltip:
            param.setToolTip(tooltip)
        layout.addWidget(param)
        return param, layout

    def _add_choice_param(self, name, value, options, title=None, layout=None, update=None, tooltip=None):
        if layout is None:
            layout = QHBoxLayout()
        label = QLabel(title or name)
        if tooltip:
            label.setToolTip(tooltip)
        layout.addWidget(label)

        # Create the dropdown menu via QComboBox, set the available values.
        dropdown = QComboBox()
        dropdown.addItems(options)
        if update is None:
            dropdown.currentIndexChanged.connect(lambda index: setattr(self, name, options[index]))
        else:
            dropdown.currentIndexChanged.connect(update)

        # Set the correct value for the value.
        dropdown.setCurrentIndex(dropdown.findText(value))

        if tooltip:
            dropdown.setToolTip(tooltip)

        layout.addWidget(dropdown)
        return dropdown, layout

    def _add_shape_param(self, names, values, min_val, max_val, step=1, title=None, tooltip=None):
        layout = QHBoxLayout()

        x_layout = QVBoxLayout()
        x_param, _ = self._add_int_param(
            names[0], values[0], min_val=min_val, max_val=max_val, layout=x_layout, step=step,
            title=title[0] if title is not None else title, tooltip=tooltip
        )
        layout.addLayout(x_layout)

        y_layout = QVBoxLayout()
        y_param, _ = self._add_int_param(
            names[1], values[1], min_val=min_val, max_val=max_val, layout=y_layout, step=step,
            title=title[1] if title is not None else title, tooltip=tooltip
        )
        layout.addLayout(y_layout)

        if len(names) == 3:
            z_layout = QVBoxLayout()
            z_param, _ = self._add_int_param(
                names[2], values[2], min_val=min_val, max_val=max_val, layout=z_layout, step=step,
                title=title[2] if title is not None else title, tooltip=tooltip
            )
            layout.addLayout(z_layout)
            return x_param, y_param, z_param, layout

        return x_param, y_param, layout

    def _make_collapsible(self, widget, title):
        parent_widget = QWidget()
        parent_widget.setLayout(QVBoxLayout())
        collapsible = QCollapsible(title, parent_widget)
        collapsible.addWidget(widget)
        parent_widget.layout().addWidget(collapsible)
        return parent_widget

    def _add_boolean_param(self, name, value, title=None, tooltip=None):
        checkbox = QCheckBox(name if title is None else title)
        checkbox.setChecked(value)
        checkbox.stateChanged.connect(lambda val: setattr(self, name, val))
        if tooltip:
            checkbox.setToolTip(tooltip)
        return checkbox

    def _add_path_param(self, name, value, select_type, title=None, placeholder=None, tooltip=None):
        assert select_type in ("directory", "file", "both")

        layout = QtWidgets.QHBoxLayout()
        label = QtWidgets.QLabel(title or name)
        if tooltip:
            label.setToolTip(tooltip)
        layout.addWidget(label)

        path_textbox = QtWidgets.QLineEdit()
        path_textbox.setText(str(value))
        if placeholder is not None:
            path_textbox.setPlaceholderText(placeholder)
        path_textbox.textChanged.connect(lambda val: setattr(self, name, val))
        if tooltip:
            path_textbox.setToolTip(tooltip)

        layout.addWidget(path_textbox)

        def add_path_button(select_type, tooltip=None):
            # Adjust button text.
            button_text = f"Select {select_type.capitalize()}"
            path_button = QtWidgets.QPushButton(button_text)

            # Call appropriate function based on select_type.
            path_button.clicked.connect(lambda: getattr(self, f"_get_{select_type}_path")(name, path_textbox))
            if tooltip:
                path_button.setToolTip(tooltip)
            layout.addWidget(path_button)

        if select_type == "both":
            add_path_button("file")
            add_path_button("directory")

        else:
            add_path_button(select_type)

        return path_textbox, layout

    def _get_directory_path(self, name, textbox, tooltip=None):
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Directory", "", QtWidgets.QFileDialog.ShowDirsOnly
        )
        if tooltip:
            directory.setToolTip(tooltip)
        if directory and Path(directory).is_dir():
            textbox.setText(str(directory))
        else:
            # Handle the case where the selected path is not a directory
            print("Invalid directory selected. Please try again.")

    def _get_file_path(self, name, textbox, tooltip=None):
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select File", "", "All Files (*)"
        )
        if tooltip:
            file_path.setToolTip(tooltip)
        if file_path and Path(file_path).is_file():
            textbox.setText(str(file_path))
        else:
            # Handle the case where the selected path is not a file
            print("Invalid file selected. Please try again.")

    def _create_voxel_size_param(self, selector_name):
        """Create the voxel size input (in nm), pre-filled from the layer chosen in ``selector_name``.

        The input has one field for xy and one for z. If 'isotropic' is checked, z follows xy.
        Where the voxel size was read from is reported as a notification and printed to the terminal.
        Returns the layout with the input.
        """
        def spinbox():
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(0.0, 10000.0)
            box.setDecimals(3)
            box.setSingleStep(0.1)
            box.setSpecialValueText("not set")
            return box

        self.voxel_size_xy, self.voxel_size_z = spinbox(), spinbox()
        self.voxel_size_isotropic = QCheckBox("isotropic")
        self.voxel_size_isotropic.setChecked(True)
        self.voxel_size_z.setEnabled(False)
        self._voxel_size_z_label = QLabel("voxel_size_z (nm)")

        def on_isotropic(checked):
            self.voxel_size_z.setEnabled(not checked)
            if checked:
                self.voxel_size_z.setValue(self.voxel_size_xy.value())

        def on_xy_changed(value):
            if self.voxel_size_isotropic.isChecked():
                self.voxel_size_z.setValue(value)

        self.voxel_size_isotropic.toggled.connect(on_isotropic)
        self.voxel_size_xy.valueChanged.connect(on_xy_changed)

        layout = QtWidgets.QGridLayout()
        layout.addWidget(QLabel("voxel_size_xy (nm)"), 0, 0)
        layout.addWidget(self._voxel_size_z_label, 0, 1)
        layout.addWidget(self.voxel_size_xy, 1, 0)
        layout.addWidget(self.voxel_size_z, 1, 1)
        layout.addWidget(self.voxel_size_isotropic, 1, 2)

        combobox = self.layer_selectors[selector_name].layout().itemAt(1).widget()
        combobox.currentTextChanged.connect(lambda _: self._prefill_voxel_size(selector_name))
        self._prefill_voxel_size(selector_name)
        return layout

    def _prefill_voxel_size(self, selector_name):
        layer = self._get_layer_selector_layer(selector_name)
        if layer is None:
            return
        is_3d = layer.ndim == 3
        for w in (self._voxel_size_z_label, self.voxel_size_z, self.voxel_size_isotropic):
            w.setVisible(is_3d)

        voxel_size, source = _get_layer_voxel_size(layer)
        if voxel_size is None:
            xy, z = 0.0, 0.0
            message = f"No voxel size found for '{layer.name}'. Please enter it in the advanced settings."
        else:
            xy, z = voxel_size["x"], voxel_size.get("z", 0.0)
            values = ", ".join(f"{ax}: {voxel_size[ax]:g}" for ax in ("zyx" if is_3d else "yx"))
            message = f"Voxel size of '{layer.name}' read from the {source}: {values} nm."
            if not np.isclose(voxel_size["x"], voxel_size["y"]):
                message += " x and y differ, using x for both."

        self.voxel_size_isotropic.setChecked(not is_3d or bool(np.isclose(xy, z)))
        self.voxel_size_xy.setValue(xy)
        self.voxel_size_z.setValue(z)
        print(f"INFO: {message}")
        show_info(f"INFO: {message}")

    def _get_voxel_size(self, ndim, return_as_list=True):
        """Return the voxel size from the input fields, or None if it is not set.

        Returns a list in zyx (or yx) order if ``return_as_list``, otherwise a dict keyed by axis name.
        """
        axes = "zyx" if ndim == 3 else "yx"
        voxel_size = {"x": self.voxel_size_xy.value(), "y": self.voxel_size_xy.value(), "z": self.voxel_size_z.value()}
        if any(voxel_size[ax] == 0.0 for ax in axes):
            return None
        if return_as_list:
            return [voxel_size[ax] for ax in axes]
        return {ax: voxel_size[ax] for ax in axes}

    def _save_table(self, save_path, data):
        ext = os.path.splitext(save_path)[1]
        if ext == "":  # No file extension given, By default we save to CSV.
            file_path = f"{save_path}.csv"
            data.to_csv(file_path, index=False)
        elif ext == ".csv":  # Extension was specified as csv
            file_path = save_path
            data.to_csv(file_path, index=False)
        elif ext == ".xlsx":  # We also support excel.
            file_path = save_path
            data.to_excel(file_path, index=False)
        else:
            raise ValueError(f"Invalid extension for table: {ext}. We support .csv or .xlsx.")
        return file_path

    def _add_properties_and_table(self, layer, table_data, save_path=""):
        layer.properties = table_data

        if add_table is not None:
            with _SilencePrint():
                add_table(layer, self.viewer)

        # Save table to file if save path is provided.
        if save_path != "":
            file_path = self._save_table(save_path, table_data)
            show_info(f"INFO: Added table and saved file to {file_path}.")

    def _add_or_update_layer(self, add_fn, name, data, scale, translate, layer_kwargs):
        """Add a layer via ``add_fn`` (e.g. ``self.viewer.add_labels``), or refresh it in place if a
        layer with this name already exists.

        On refresh the ``scale``/``translate`` are reapplied (when provided) because a persisted layer
        keeps its original transform, which may be stale if the source layer / voxel size changed
        between runs; any ``layer_kwargs`` (e.g. ``opacity``, ``blending``, ``colormap``) are reapplied
        too. On first add these go through the layer constructor. Returns the (new or existing) layer.

        A layer of a *different* type carrying this name is replaced rather than refreshed: assigning
        e.g. an (n, 2, ndim) vectors array to a Points layer left over from an earlier run would raise
        deep inside napari.
        """
        if name in self.viewer.layers:
            expected = f"add_{type(self.viewer.layers[name]).__name__.lower()}"
            if getattr(add_fn, "__name__", expected) != expected:
                del self.viewer.layers[name]
        if name in self.viewer.layers:
            layer = self.viewer.layers[name]
            layer.data = data
            if scale is not None:
                layer.scale = scale
            if translate is not None:
                layer.translate = translate
            for key, value in layer_kwargs.items():
                setattr(layer, key, value)
        else:
            ctor_kwargs = dict(layer_kwargs)
            if scale is not None:
                ctor_kwargs["scale"] = scale
            if translate is not None:
                ctor_kwargs["translate"] = translate
            layer = add_fn(data, name=name, **ctor_kwargs)
        return layer

    def add_or_update_labels(self, name, data, *, scale=None, translate=None, **layer_kwargs):
        """Add a Labels layer, or refresh it in place if one with this name already exists.

        See :meth:`_add_or_update_layer` for the refresh/transform semantics. Extra keyword arguments
        (``opacity``, ``blending``, ``colormap``, …) are forwarded to the layer. Returns the layer.
        """
        return self._add_or_update_layer(
            self.viewer.add_labels, name, data, scale, translate, layer_kwargs
        )

    def add_or_update_surface(self, name, vertices, faces, *, scale=None, translate=None,
                              values=None, **layer_kwargs):
        """Add a Surface layer, or refresh it in place if one with this name already exists.

        Surface layers colour by per-vertex ``values``; a constant array (the default) gives a
        flat-coloured surface. See :meth:`_add_or_update_layer` for the refresh/transform semantics.
        Returns the layer.
        """
        if values is None:
            values = np.ones(len(vertices), dtype="float32")
        return self._add_or_update_layer(
            self.viewer.add_surface, name, (vertices, faces, values), scale, translate, layer_kwargs
        )

    def add_or_update_points(self, name, points, *, scale=None, translate=None, **layer_kwargs):
        """Add a Points layer, or refresh it in place if one with this name already exists.

        ``points`` is an (n, ndim) array in the same coordinate frame as the other layers — i.e. voxel
        indices, with the physical placement left to ``scale``/``translate``. See
        :meth:`_add_or_update_layer` for the refresh/transform semantics. Returns the layer.

        For line-like data such as a skeleton, use :meth:`add_or_update_vectors` rather than Shapes: a
        Shapes layer needs ``shape_type``, which is a constructor-only argument and so cannot be
        reapplied on the refresh path, and thousands of individual line shapes render slowly.
        """
        return self._add_or_update_layer(
            self.viewer.add_points, name, points, scale, translate, layer_kwargs
        )

    def add_or_update_vectors(self, name, vectors, *, scale=None, translate=None, **layer_kwargs):
        """Add a Vectors layer, or refresh it in place if one with this name already exists.

        ``vectors`` is an (n, 2, ndim) array of ``[start, direction]`` pairs, in the same coordinate
        frame as the other layers — i.e. voxel indices, with the physical placement left to
        ``scale``/``translate``. This is the layer to use for the edges of a graph such as a skeleton:
        one instanced segment per edge, no constructor-only ``shape_type`` to reapply, and it stays
        responsive at edge counts where a Shapes layer does not. See :meth:`_add_or_update_layer` for
        the refresh/transform semantics. Returns the layer.
        """
        return self._add_or_update_layer(
            self.viewer.add_vectors, name, vectors, scale, translate, layer_kwargs
        )
