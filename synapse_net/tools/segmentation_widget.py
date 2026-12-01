import inspect
import re
from typing import Optional, Union

import napari
import numpy as np
import torch

from napari.utils.notifications import show_info
from qtpy.QtWidgets import QCheckBox, QComboBox, QLabel, QPushButton, QVBoxLayout, QWidget

from .base_widget import BaseWidget
from ..inference.active_zone import segment_active_zone
from ..inference.compartments import segment_compartments
from ..inference.cristae import segment_cristae
from ..inference.inference import (
    _segment_ribbon_AZ,
    compute_scale_from_voxel_size,
    get_model,
    get_model_training_patch_shape,
    get_model_training_resolution,
    get_segmentation_function,
    run_segmentation,
)
from ..inference.mitochondria import segment_mitochondria, segment_mitochondria_fibsem
from ..inference.util import _load_input, _resize_labels, _select_ome_zarr_level, get_default_tiling, get_device
from ..inference.vesicles import VESICLE_SEGMENTATION_MODES, segment_vesicles


# Models offered in the plugin per target structure; the first one is the default.
_STRUCTURE_MODELS = {
    "Vesicles": {
        "Tomography 3D": "vesicles_3d",
        "2D Micrographs": "vesicles_2d",
        "Cryo-ET": "vesicles_cryo",
        "Endbulb of Held": "vesicles_3d_endbulb",
        "Inner ear": "vesicles_3d_innerear",
    },
    "Mitochondria": {"Tomography": "mitochondria2", "FIB-SEM": "mitochondria_fibsem"},
    "Cristae": {"Tomography": "cristae5"},
    "Active zone": {"Tomography": "active_zone"},
    "Compartments": {"Tomography": "compartments"},
    "Ribbon synapse": {"Tomography": "ribbon"},
}

_MAX_MIN_SIZE = 100_000_000
_MITOCHONDRIA_PARAMETER_SPECS = {
    "min_size": {"type": "int", "min": 0, "max": _MAX_MIN_SIZE, "step": 1},
    "seed_distance": {"type": "int", "min": 0, "max": 10_000, "step": 1},
}
_POSTPROCESSING_PARAMETER_SPECS = {
    segment_vesicles: {
        "min_size": {"type": "int", "min": 0, "max": _MAX_MIN_SIZE, "step": 1},
        "mode": {"type": "choice", "options": list(VESICLE_SEGMENTATION_MODES)},
        "threshold": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.01, "decimals": 2},
    },
    segment_mitochondria: _MITOCHONDRIA_PARAMETER_SPECS,
    segment_mitochondria_fibsem: _MITOCHONDRIA_PARAMETER_SPECS,
    segment_active_zone: {
        "min_size": {"type": "int", "min": 0, "max": _MAX_MIN_SIZE, "step": 1},
        "foreground_threshold": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.01, "decimals": 2},
    },
    segment_compartments: {
        "boundary_threshold": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.01, "decimals": 2},
        "n_slices_exclude": {"type": "int", "min": 0, "max": 10_000, "step": 1},
        "min_z_extent": {"type": "int", "min": 0, "max": 10_000, "step": 1},
    },
    _segment_ribbon_AZ: {
        "threshold": {"type": "float", "min": 0.0, "max": 1.0, "step": 0.01, "decimals": 2},
        "n_slices_exclude": {"type": "int", "min": 0, "max": 10_000, "step": 1},
        "min_membrane_size": {
            "type": "int", "min": 0, "max": _MAX_MIN_SIZE, "step": 1, "default": 50_000,
        },
        "n_ribbons": {"type": "int", "min": 1, "max": 1_000, "step": 1},
    },
    segment_cristae: {
        "min_size": {
            "type": "int", "min": 0, "max": _MAX_MIN_SIZE, "step": 1,
            "tooltip": "Minimum cristae size in voxels. Smaller connected components are removed — "
                       "raise this to filter out small, detached cristae on the mitochondria membranes.",
        },
        "foreground_threshold": {
            "type": "float", "min": 0.0, "max": 1.0, "step": 0.01, "decimals": 2,
            "tooltip": "Probability cutoff for the cristae foreground. Higher values keep only more "
                       "confident predictions (less foreground).",
        },
        "erosion_distance_nm": {
            "type": "float", "min": 0.0, "max": 1_000.0, "step": 0.1, "decimals": 1,
            "tooltip": "Distance in nm to shrink the mitochondria mask inward before restricting "
                       "cristae to it. 0 disables erosion (rely on Minimum Size instead).",
        },
    },
}


def _load_custom_model(model_path: str, device: Optional[Union[str, torch.device]] = None) -> torch.nn.Module:
    model_path = _clean_filepath(model_path)
    if device is None:
        device = get_device(device)
    try:
        model = torch.load(model_path, map_location=torch.device(device), weights_only=False)
    except Exception as e:
        print(e)
        print("model path", model_path)
        return None
    return model


def _available_devices():
    available_devices = []
    for i in ["cuda", "mps", "cpu"]:
        try:
            device = get_device(i)
        except RuntimeError:
            pass
        else:
            available_devices.append(device)
    return available_devices


def _get_current_tiling(tiling_params: dict, model_type: str):
    # Read the tiling values from the spin boxes.
    tiling = {name: {axis: param.value() for axis, param in params.items()} for name, params in tiling_params.items()}
    if "2d" in model_type:  # A 2d model predicts single slices.
        tiling["tile"]["z"] = 1
        tiling["halo"]["z"] = 0
    show_info(f"Using tiling: {tiling}")
    return tiling


def _clean_filepath(filepath):
    """Cleans a given filepath by:
    - Removing newline characters (\n)
    - Removing escape sequences
    - Stripping the 'file://' prefix if present

    Args:
        filepath (str): The original filepath

    Returns:
        str: The cleaned filepath
    """
    # Remove 'file://' prefix if present
    if filepath.startswith("file://"):
        filepath = filepath[7:]

    # Remove escape sequences and newlines
    filepath = re.sub(r'\\.', '', filepath)
    filepath = filepath.replace('\n', '').replace('\r', '')

    return filepath


class SegmentationWidget(BaseWidget):
    def __init__(self):
        super().__init__()

        self.viewer = napari.current_viewer()
        layout = QVBoxLayout()

        # Create the image selection dropdown.
        self.image_selector_name = "Image data"
        self.image_selector_widget = self._create_layer_selector(self.image_selector_name, layer_type="Image")

        # Create buttons and widgets.
        self.predict_button = QPushButton("Run Segmentation")
        self.predict_button.clicked.connect(self.on_predict)
        self.model_selector_widget = self.load_model_widget()
        self.settings = self._create_settings_widget()

        # Add the widgets to the layout.
        layout.addWidget(self.image_selector_widget)
        layout.addWidget(self.model_selector_widget)
        layout.addWidget(self.settings)
        layout.addWidget(self.predict_button)

        self.setLayout(layout)

    @staticmethod
    def _clear_layout(layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            child_layout = item.layout()
            if widget is not None:
                widget.deleteLater()
            elif child_layout is not None:
                SegmentationWidget._clear_layout(child_layout)
                child_layout.deleteLater()

    def _update_tiling(self, model_type):
        patch_shape = None if model_type is None else get_model_training_patch_shape(model_type)
        tiling = get_default_tiling(patch_shape=patch_shape)
        for name, values in tiling.items():
            for axis, value in values.items():
                self.tiling[name][axis].setValue(value)

    def _update_postprocessing_settings(self, model_type):
        self._clear_layout(self.postprocessing_settings_layout)
        self.postprocessing_parameter_widgets = {}
        if model_type is None:
            return

        segmentation_function = get_segmentation_function(model_type)
        parameter_specs = _POSTPROCESSING_PARAMETER_SPECS.get(segmentation_function, {})
        function_parameters = inspect.signature(segmentation_function).parameters

        for name, spec in parameter_specs.items():
            if name not in function_parameters or function_parameters[name].default is inspect.Parameter.empty:
                raise ValueError(
                    f"Configured post-processing parameter '{name}' is not an optional parameter "
                    f"of {segmentation_function.__name__}."
                )
            default = spec.get("default", function_parameters[name].default)
            tooltip = spec.get("tooltip")
            if spec["type"] == "int":
                parameter_widget, parameter_layout = self._add_int_param(
                    name, default, min_val=spec["min"], max_val=spec["max"], step=spec["step"], tooltip=tooltip
                )
                self.postprocessing_settings_layout.addLayout(parameter_layout)
            elif spec["type"] == "float":
                parameter_widget, parameter_layout = self._add_float_param(
                    name,
                    default,
                    min_val=spec["min"],
                    max_val=spec["max"],
                    step=spec["step"],
                    decimals=spec["decimals"],
                    tooltip=tooltip,
                )
                self.postprocessing_settings_layout.addLayout(parameter_layout)
            elif spec["type"] == "bool":
                parameter_widget = self._add_boolean_param(name, default, tooltip=tooltip)
                self.postprocessing_settings_layout.addWidget(parameter_widget)
            elif spec["type"] == "choice":
                parameter_widget, parameter_layout = self._add_choice_param(
                    name, default, spec["options"], tooltip=tooltip
                )
                self.postprocessing_settings_layout.addLayout(parameter_layout)
            else:
                raise ValueError(f"Unsupported post-processing parameter type: {spec['type']}")
            self.postprocessing_parameter_widgets[name] = parameter_widget

    def _get_postprocessing_kwargs(self):
        kwargs = {}
        for name, widget in self.postprocessing_parameter_widgets.items():
            if isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QComboBox):
                value = widget.currentText()
            else:
                value = widget.value()
            kwargs[name] = value
        return kwargs

    def load_model_widget(self):
        model_widget = QWidget()
        layout = QVBoxLayout()

        self.structure_selector = QComboBox()
        self.structure_selector.addItems(["- choose -"] + list(_STRUCTURE_MODELS))
        self.model_selector = QComboBox()
        self.structure_selector.currentTextChanged.connect(self._update_model_selector)

        layout.addWidget(QLabel("Target Structure:"))
        layout.addWidget(self.structure_selector)
        layout.addWidget(QLabel("Model:"))
        layout.addWidget(self.model_selector)
        model_widget.setLayout(layout)
        return model_widget

    def _update_model_selector(self, structure):
        self.model_selector.clear()
        for label, model_type in _STRUCTURE_MODELS.get(structure, {}).items():
            self.model_selector.addItem(label, model_type)

    def _on_model_changed(self, _index):
        model_type = self.model_selector.currentData()
        self._update_tiling(model_type)
        self._update_postprocessing_settings(model_type)

    def on_predict(self):
        # Get the model and postprocessing settings.
        model_type = self.model_selector.currentData()
        structure = self.structure_selector.currentText().lower()
        custom_model_path = self.checkpoint_param.text()
        if model_type is None:
            show_info("INFO: Please choose a target structure.")
            return

        device = get_device(self.device_dropdown.currentText())

        image_layer = self._get_layer_selector_layer(self.image_selector_name)
        if image_layer is None:
            show_info("INFO: Please choose an image.")
            return

        with self._computing(
            self.predict_button, "Computing…", "Run Segmentation", "INFO: Running segmentation…"
        ):
            # Load the model. Override if user chose custom model.
            rescale_input = True
            if custom_model_path:
                model = _load_custom_model(custom_model_path, device)
                rescale_input = False
                if model:
                    show_info(f"INFO: Using custom model from path: {custom_model_path}")
                else:
                    show_info(f"ERROR: Failed to load custom model from path: {custom_model_path}")
                    return
            else:
                model = get_model(model_type, device)

            # Get the current tiling.
            tiling = _get_current_tiling(self.tiling, model_type)

            # Get the voxel size.
            voxel_size = self._get_voxel_size(image_layer.data.ndim, return_as_list=False)
            metadata = dict(image_layer.metadata)
            if voxel_size:
                metadata["voxel_size"] = voxel_size
            elif rescale_input:
                show_info("INFO: No voxel size given, the image is segmented without rescaling.")

            # For an OME-Zarr we segment the scale level that is closest to the training voxel size of the model.
            level, level_voxel_size = 0, voxel_size
            if voxel_size and rescale_input:
                level, level_voxel_size, full_shape, message = _select_ome_zarr_level(
                    image_layer.metadata.get("file_path", ""), get_model_training_resolution(model_type), voxel_size
                )
                if full_shape is not None and tuple(full_shape) != image_layer.data.shape:
                    level, level_voxel_size = 0, voxel_size
                elif message:
                    print(f"INFO: {message}")
                    show_info(f"INFO: {message}")
            if level > 0:
                image = _load_input(image_layer.metadata["file_path"], None, 0, scale_level=level)
            else:
                image = self._get_layer_selector_data(self.image_selector_name)

            # Determine the scaling based on the voxel size.
            scale = None
            if voxel_size and rescale_input:
                # Calculate scale so voxel_size is the same as in training.
                scale = compute_scale_from_voxel_size(level_voxel_size, model_type)
                scale_info = list(map(lambda x: np.round(x, 2), scale))
                show_info(f"INFO: Rescaled the image by {scale_info} to optimize for the selected model.")

            # Some models require an additional segmentation for inference or postprocessing.
            # For these models we read out the 'Extra Segmentation' widget.
            if model_type == "ribbon":  # Currently only the ribbon model needs the extra seg.
                extra_seg = self._get_layer_selector_data(self.extra_seg_selector_name)
                resolution = tuple(level_voxel_size[ax] for ax in "zyx")
                kwargs = {"extra_segmentation": extra_seg, "resolution": resolution}
            elif "cristae" in model_type:  # Cristae model expects 2 3D volumes
                kwargs = {
                    "extra_segmentation": self._get_layer_selector_data(self.extra_seg_selector_name),
                    "with_channels": True,
                    "channels_to_standardize": [0]
                }
            else:
                kwargs = {}
            if level > 0 and kwargs.get("extra_segmentation") is not None:
                kwargs["extra_segmentation"] = _resize_labels(kwargs["extra_segmentation"], image.shape)
            kwargs.update(self._get_postprocessing_kwargs())
            segmentation = run_segmentation(
                image, model=model, model_type=model_type, tiling=tiling, scale=scale, **kwargs
            )
            if level > 0:
                shape = image_layer.data.shape
                if isinstance(segmentation, dict):
                    segmentation = {name: _resize_labels(seg, shape) for name, seg in segmentation.items()}
                else:
                    segmentation = _resize_labels(segmentation, shape)

            # Add the segmentation layer(s), with the same transform as the image so that they overlay.
            layer_kwargs = dict(
                metadata=metadata, scale=image_layer.scale, translate=image_layer.translate, units=image_layer.units
            )
            if isinstance(segmentation, dict):
                for name, seg in segmentation.items():
                    self.viewer.add_labels(seg, name=name, **layer_kwargs)
            else:
                self.viewer.add_labels(segmentation, name=structure, **layer_kwargs)

        show_info(f"INFO: Segmentation of {structure} added to layers.")

    def _create_settings_widget(self):
        setting_values = QWidget()
        # setting_values.setToolTip(get_tooltip("embedding", "settings"))
        setting_values.setLayout(QVBoxLayout())

        # Create UI for the device.
        device = "auto"
        device_options = ["auto"] + _available_devices()

        self.device_dropdown, layout = self._add_choice_param("device", device, device_options)
        setting_values.layout().addLayout(layout)

        # Create UI for the tile shape. The values are set to the default tiling of the selected model.
        self.tiling = {"tile": {}, "halo": {}}
        self.tiling["tile"]["x"], self.tiling["tile"]["y"], self.tiling["tile"]["z"], layout = self._add_shape_param(
            ("tile_x", "tile_y", "tile_z"), (0, 0, 0), min_val=0, max_val=2048, step=16,
            # tooltip=get_tooltip("embedding", "tiling")
        )
        setting_values.layout().addLayout(layout)

        # Create UI for the halo.
        self.tiling["halo"]["x"], self.tiling["halo"]["y"], self.tiling["halo"]["z"], layout = self._add_shape_param(
            ("halo_x", "halo_y", "halo_z"), (0, 0, 0), min_val=0, max_val=512,
            # tooltip=get_tooltip("embedding", "halo")
        )
        setting_values.layout().addLayout(layout)

        setting_values.layout().addLayout(self._create_voxel_size_param(self.image_selector_name))

        self.checkpoint_param, layout = self._add_string_param(
            name="checkpoint", value="", title="Load Custom Model",
            placeholder="path/to/checkpoint.pt",
        )
        setting_values.layout().addLayout(layout)

        # Add selection UI for additional segmentation, which some models require for inference or postproc.
        self.extra_seg_selector_name = "Extra Segmentation"
        self.extra_selector_widget = self._create_layer_selector(self.extra_seg_selector_name, layer_type="Labels")
        setting_values.layout().addWidget(self.extra_selector_widget)

        # Add model-specific post-processing settings that are updated when the selected model changes.
        setting_values.layout().addWidget(QLabel("Post-processing:"))
        self.postprocessing_settings_widget = QWidget()
        self.postprocessing_settings_layout = QVBoxLayout()
        self.postprocessing_settings_layout.setContentsMargins(0, 0, 0, 0)
        self.postprocessing_settings_widget.setLayout(self.postprocessing_settings_layout)
        setting_values.layout().addWidget(self.postprocessing_settings_widget)
        self.postprocessing_parameter_widgets = {}
        self.model_selector.currentIndexChanged.connect(self._on_model_changed)
        self._on_model_changed(self.model_selector.currentIndex())

        settings = self._make_collapsible(widget=setting_values, title="Advanced Settings")
        return settings
