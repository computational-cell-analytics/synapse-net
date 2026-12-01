import inspect
import os
import time
import warnings
from glob import glob
from typing import Dict, List, Optional, Tuple, Union

import imageio.v3 as imageio
import elf.parallel as parallel
import numpy as np
import torch
import torch_em

from elf.io import open_file
from numpy.typing import ArrayLike
from scipy import ndimage
from scipy.ndimage import binary_closing
from skimage.measure import euler_number, regionprops
from skimage.morphology import remove_small_holes
from skimage.transform import rescale, resize
from torch_em.model.unet import Decoder
from torch_em.model.unetr import UNETRBase
from torch_em.util.prediction import predict_with_halo_pipelined
from tqdm import tqdm

from ..file_utils import read_ome_zarr_scale_levels, read_voxel_size


#
# Utils for prediction.
#


class _Scaler:
    def __init__(self, scale, verbose):
        self.verbose = verbose
        self._original_shape = None

        if scale is None:
            self.scale = None
            return

        # Convert scale to a NumPy array (ensures consistency)
        scale = np.atleast_1d(scale).astype(np.float64)

        # Check if scaling is effectively identity (1.0 in all dimensions)
        if np.allclose(scale, 1.0, atol=1e-3):
            self.scale = None
        else:
            self.scale = scale

    def scale_input(self, input_volume, is_segmentation=False):
        t0 = time.time()
        if self.scale is None:
            return input_volume

        if self._original_shape is None:
            self._original_shape = input_volume.shape
        elif self._original_shape != input_volume.shape:
            raise RuntimeError(
                "Scaler was called with different input shapes. "
                "This is not supported, please create a new instance of the class for it."
            )

        if is_segmentation:
            input_volume = rescale(
                input_volume, self.scale, preserve_range=True, order=0, anti_aliasing=False,
            ).astype(input_volume.dtype, copy=False)
        else:
            # Interpolate in float32: skimage would otherwise use float64, which needs twice the memory.
            dtype = input_volume.dtype
            input_volume = rescale(
                input_volume.astype("float32", copy=False), self.scale, preserve_range=True
            ).astype(dtype, copy=False)

        if self.verbose:
            print("Rescaled volume from", self._original_shape, "to", input_volume.shape, "in", time.time() - t0, "s")
        return input_volume

    def rescale_output(self, output, is_segmentation):
        t0 = time.time()
        if self.scale is None:
            return output

        assert self._original_shape is not None
        out_shape = self._original_shape
        if output.ndim > len(out_shape):
            assert output.ndim == len(out_shape) + 1
            out_shape = (output.shape[0],) + out_shape

        if is_segmentation:
            output = _resize_labels(output, out_shape)
        else:
            dtype = output.dtype
            output = resize(
                output.astype("float32", copy=False), out_shape, preserve_range=True
            ).astype(dtype, copy=False)

        if self.verbose:
            print("Resized prediction back to original shape", output.shape, "in", time.time() - t0, "s")

        return output


def _resize_labels(labels, shape):
    return resize(labels, shape, preserve_range=True, order=0, anti_aliasing=False).astype(labels.dtype, copy=False)


def select_scale_level(
    level_scales: List[Dict[str, float]], voxel_size: Dict[str, float], model_resolution: Dict[str, float],
) -> Tuple[int, Dict[str, float]]:
    """Select the level of an image pyramid whose voxel size is closest to the training resolution of a model.

    The distance of a level is the sum over the axes of the model of the absolute log ratio between its voxel size
    and the training resolution. If two levels are equally close the finer one is selected.

    Args:
        level_scales: The scale of each level, from fine to coarse, as mapping of axis to scale (in any unit).
        voxel_size: The voxel size of the first level in nm.
        model_resolution: The training resolution of the model in nm.

    Returns:
        The index of the selected level.
        The voxel size of the selected level in nm.
    """
    voxel_sizes = [
        {ax: vs * scale[ax] / level_scales[0][ax] for ax, vs in voxel_size.items()} for scale in level_scales
    ]
    distances = [sum(abs(np.log(vs[ax] / res)) for ax, res in model_resolution.items()) for vs in voxel_sizes]
    level = int(np.argmin(distances))
    return level, voxel_sizes[level]


def _select_ome_zarr_level(path, model_resolution, voxel_size):
    """Select the scale level of an OME-Zarr that is closest to the model resolution (in nm, keyed by axis).

    Returns the level, its voxel size, the shape of the first level and a message about the selection.
    If the path is not a multiscale OME-Zarr or the voxel size is unknown, the first level is used without a message.
    """
    axes = "".join(model_resolution)
    if not os.path.isdir(path):
        return 0, voxel_size, None, None
    try:
        levels = read_ome_zarr_scale_levels(path)
        if voxel_size is None:
            voxel_size = read_voxel_size(path)
    except Exception:
        return 0, voxel_size, None, None
    if len(levels) == 1 or voxel_size is None or any(voxel_size.get(ax, 0) <= 0 for ax in axes):
        return 0, voxel_size, None, None

    level, level_voxel_size = select_scale_level([lv["scale"] for lv in levels], voxel_size, model_resolution)
    message = (
        f"Segmenting scale level '{levels[level]['path']}' of {path} (voxel size {_format_voxel_size(level_voxel_size)}"
        f" nm), which is the closest to the training voxel size of the model ({_format_voxel_size(model_resolution)}"
        " nm)." + (" The segmentation is resized to the full resolution." if level > 0 else "")
    )
    return level, level_voxel_size, levels[0]["shape"], message


def _format_voxel_size(voxel_size):
    return ", ".join(f"{ax}: {voxel_size[ax]:g}" for ax in "zyx" if ax in voxel_size)


# TODO: use max_size directly once scikit-image>=0.26 is required.
_HOLE_SIZE_ARGUMENT = "max_size" if "max_size" in inspect.signature(remove_small_holes).parameters else "area_threshold"


def _remove_small_holes(mask, max_size):
    return remove_small_holes(mask, **{_HOLE_SIZE_ARGUMENT: max_size})


def _restore_legacy_attributes(model):
    # Models pickled with torch_em < 0.10.7 lack the attributes that the newer decoder reads in its forward pass.
    for module in model.modules():
        if isinstance(module, Decoder) and not hasattr(module, "explicit_skip_channels"):
            module.explicit_skip_channels = False
    return model


def _preprocess(input_volume, with_channels, channels_to_standardize):
    # We standardize the data for the whole volume beforehand.
    # If we have channels then the standardization is done independently per channel.
    if with_channels:
        input_volume = input_volume.astype(np.float32, copy=False)
        # TODO Check that this is the correct axis.
        if channels_to_standardize is None:  # assume all channels
            channels_to_standardize = range(input_volume.shape[0])
        for ch in channels_to_standardize:
            input_volume[ch] = torch_em.transform.raw.standardize(input_volume[ch])
    else:
        input_volume = torch_em.transform.raw.standardize(input_volume)
    return input_volume


def get_prediction(
    input_volume: ArrayLike,  # [z, y, x]
    tiling: Optional[Dict[str, Dict[str, int]]],  # {"tile": {"z": int, ...}, "halo": {"z": int, ...}}
    model_path: Optional[str] = None,
    model: Optional[torch.nn.Module] = None,
    verbose: bool = True,
    with_channels: bool = False,
    channels_to_standardize: Optional[List[int]] = None,
    mask: Optional[ArrayLike] = None,
    prediction: Optional[ArrayLike] = None,
    devices: Optional[List[str]] = None,
    preprocess: Optional[callable] = None,
    dtype: torch.dtype = torch.float32,
    batch_size: int = 1,
) -> ArrayLike:
    """Run prediction on a given volume.

    This function will automatically choose the correct prediction implementation,
    depending on the model type.

    Args:
        input_volume: The input volume to predict on.
        model_path: The path to the model checkpoint if 'model' is not provided.
        model: Pre-loaded model. Either model_path or model is required.
        tiling: The tiling configuration for the prediction. If not given, it is derived from the training
            patch shape for a torch_em checkpoint and from the available VRAM otherwise.
        verbose: Whether to print timing information.
        with_channels: Whether to predict with channels.
        channels_to_standardize: List of channels to standardize. Defaults to None.
        mask: Optional binary mask. If given, the prediction will only be run in
            the foreground region of the mask.
        prediction: An array like object for writing the prediction.
            If not given, the prediction will be computed in moemory.
        devices: The devices for running prediction. If not given will use the GPU
            if available, otherwise the CPU.
        preprocess: The function used to normalize the input. It should match the `raw_transform`
            used during training. Applied per block during prediction. If not given, torch_em
            standardization is used.
        dtype: The dtype for running the model. Pass `torch.bfloat16` to predict with bf16 autocast,
            which is much faster on GPUs with bf16 support. By default, the model runs in float32.
        batch_size: The number of blocks to stack into a single forward pass.
            Larger values can increase GPU throughput at the cost of higher memory usage.

    Returns:
        The predicted volume.
    """
    # make sure either model path or model is passed
    if model is None and model_path is None:
        raise ValueError("Either 'model_path' or 'model' must be provided.")

    if tiling is not None:
        print(f"Using tiling: {tiling}")

    # Normalize the whole input volume if it is a numpy array.
    # Otherwise we have a zarr array or similar as input, and can't normalize it en-block.
    # Normalization will be applied later per block in this case.
    if isinstance(input_volume, np.ndarray):
        input_volume = _preprocess(input_volume, with_channels, channels_to_standardize)

    if model is None:
        # torch_em expects the root folder of a checkpoint path instead of the checkpoint itself.
        if model_path.endswith("best.pt"):
            model_path = os.path.split(model_path)[0]
    if tiling is None:
        # Load a serialized model here already, to check whether it is a UNETR.
        if model is None and not os.path.isdir(model_path):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = torch.load(model_path, weights_only=False)
        tiling = _get_default_tiling_for_model(model, model_path)
    # Create updated_tiling with the same structure
    updated_tiling = {
        "tile": {},
        "halo": tiling["halo"]  # Keep the halo part unchanged
    }
    # Update tile dimensions
    for dim in tiling["tile"]:
        updated_tiling["tile"][dim] = tiling["tile"][dim] - 2 * tiling["halo"][dim]
    prediction = get_prediction_torch_em(
        input_volume, updated_tiling, model_path, model, verbose, with_channels,
        mask=mask, prediction=prediction, devices=devices, preprocess=preprocess, dtype=dtype,
        batch_size=batch_size,
    )

    return prediction


def _get_default_tiling_for_model(model, model_path):
    # A torch_em checkpoint stores the training dataset, so we can derive the tiling from the training patch shape.
    if model is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            init = torch.load(os.path.join(model_path, "best.pt"), map_location="cpu", weights_only=False)["init"]
        dataset = init["train_dataset"]
        while hasattr(dataset, "datasets"):  # Unwrap concatenated datasets.
            dataset = dataset.datasets[0]
        patch_shape = dict(zip("zyx"[-len(dataset.patch_shape):], dataset.patch_shape))
        # A UNETR resizes each tile to the input size of its encoder.
        # The tile must thus match the training patch shape, otherwise the input is scaled differently than in training.
        max_growth = 1.0 if "UNETR" in init["model_class"] else 1.2
        return get_default_tiling(patch_shape=patch_shape, max_growth=max_growth)

    if isinstance(model, UNETRBase):
        raise ValueError(
            "The tiling for a UNETR must match the patch shape that was used for training it. "
            "Pass it via 'tiling', e.g. 'tiling=get_default_tiling(patch_shape=patch_shape, max_growth=1.0)', "
            "or pass the path to the torch_em checkpoint, which stores the training patch shape."
        )
    return get_default_tiling()


def get_prediction_torch_em(
    input_volume: ArrayLike,  # [z, y, x]
    tiling: Dict[str, Dict[str, int]],  # {"tile": {"z": int, ...}, "halo": {"z": int, ...}}
    model_path: Optional[str] = None,
    model: Optional[torch.nn.Module] = None,
    verbose: bool = True,
    with_channels: bool = False,
    mask: Optional[ArrayLike] = None,
    prediction: Optional[ArrayLike] = None,
    devices: Optional[List[str]] = None,
    preprocess: Optional[callable] = None,
    dtype: torch.dtype = torch.float32,
    batch_size: int = 1,
) -> np.ndarray:
    """Run prediction using torch-em on a given volume.

    Args:
        input_volume: The input volume to predict on.
        model_path: The path to the model checkpoint if 'model' is not provided.
        model: Pre-loaded model. Either model_path or model is required.
        tiling: The tiling configuration for the prediction.
        verbose: Whether to print timing information.
        with_channels: Whether to predict with channels.
        mask: Optional binary mask. If given, the prediction will only be run in
            the foreground region of the mask.
        prediction: An array like object for writing the prediction.
            If not given, the prediction will be computed in moemory.
        devices: The devices for running prediction. If not given will use the GPU
            if available, otherwise the CPU.
        preprocess: The function used to normalize the input. It should match the `raw_transform`
            used during training. By default, torch_em standardization is used.
            Applied to the whole volume if the input is np.ndarray, otherwise applied per block.
        dtype: The dtype for running the model. Pass `torch.bfloat16` to predict with bf16 autocast,
            which is much faster on GPUs with bf16 support. By default, the model runs in float32.
        batch_size: The number of blocks to stack into a single forward pass.
            Larger values can increase GPU throughput at the cost of higher memory usage.

    Returns:
        The predicted volume.
    """
    # get block_shape and halo
    block_shape = [tiling["tile"]["z"], tiling["tile"]["y"], tiling["tile"]["x"]]
    halo = [tiling["halo"]["z"], tiling["halo"]["y"], tiling["halo"]["x"]]

    t0 = time.time()
    if devices is None:
        devices = ["cuda" if torch.cuda.is_available() else "cpu"]

    # Suppress warning when loading the model.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if model is None:
            if os.path.isdir(model_path):  # Load the model from a torch_em checkpoint.
                model = torch_em.util.load_model(checkpoint=model_path, device=devices[0])
            else:  # Load the model directly from a serialized pytorch model.
                model = torch.load(model_path, weights_only=False)
    model = _restore_legacy_attributes(model)

    # Run prediction with the model.
    with torch.no_grad():

        # Deal with 2D segmentation case
        if len(input_volume.shape) == 2:
            block_shape = [block_shape[1], block_shape[2]]
            halo = [halo[1], halo[2]]

        if mask is not None:
            if verbose:
                print("Run prediction with mask.")
            mask = mask.astype("bool")

        if preprocess is None:
            preprocess = None if isinstance(input_volume, np.ndarray) else torch_em.transform.raw.standardize

        def predict_with_autocast(net, inp):
            with torch.autocast(device_type=torch.device(devices[0]).type, dtype=dtype):
                return net(inp).float()

        prediction_function = None if dtype == torch.float32 else predict_with_autocast

        prediction = predict_with_halo_pipelined(
            input_volume, model, gpu_ids=devices,
            block_shape=block_shape, halo=halo,
            preprocess=preprocess, with_channels=with_channels, mask=mask,
            output=prediction, prediction_function=prediction_function,
            batch_size=batch_size,
        )
    if verbose:
        print("Prediction time in", time.time() - t0, "s")
    return prediction


def _get_file_paths(input_path, ext=".mrc"):
    if not os.path.exists(input_path):
        raise Exception(f"Input path not found {input_path}")

    if os.path.isfile(input_path) or input_path.rstrip(os.sep).endswith(ext):
        input_files = [input_path]
        input_root = None
    else:
        input_files = sorted(glob(os.path.join(input_path, "**", f"*{ext}"), recursive=True))
        input_root = input_path

    return input_files, input_root


def _load_input(img_path, extra_files, i, scale_level=0):
    # Load the input data.
    if os.path.splitext(img_path)[-1] == ".tif":
        input_volume = imageio.imread(img_path)

    else:
        with open_file(img_path, "r") as f:
            # Try to automatically derive the key with the raw data.
            keys = list(f.keys())
            if "multiscales" in f.attrs:  # OME-Zarr: use the selected scale level.
                key = f.attrs["multiscales"][0]["datasets"][scale_level]["path"]
            elif len(keys) == 1:
                key = keys[0]
            elif "data" in keys:
                key = "data"
            elif "raw" in keys:
                key = "raw"
            input_volume = f[key][:]

    assert input_volume.ndim in (2, 3)
    # For now we assume this is always tif.
    if extra_files is not None:
        extra_input = imageio.imread(extra_files[i])
        if scale_level > 0:
            extra_input = _resize_labels(extra_input, input_volume.shape)
        assert extra_input.shape == input_volume.shape
        input_volume = np.stack([input_volume, extra_input], axis=0)

    return input_volume


def _derive_scale(img_path, model_resolution, voxel_size=None):
    axes = "yx" if len(model_resolution) == 2 else "zyx"
    if voxel_size is None:
        try:
            voxel_size = read_voxel_size(img_path)
        except Exception:
            voxel_size = None

    if voxel_size is None or any(voxel_size.get(ax, 0) <= 0 for ax in axes):
        warnings.warn(
            f"The voxel size could not be read from the data for {img_path}. "
            "This data will not be scaled for prediction. Pass the voxel size explicitly to fix this."
        )
        return None

    scale = tuple(float(voxel_size[ax]) / res for ax, res in zip(axes, model_resolution))
    print("Rescaling the data at", img_path, "by", scale, "to match the training voxel size", model_resolution)
    return scale


def inference_helper(
    input_path: str,
    output_root: str,
    segmentation_function: callable,
    data_ext: str = ".mrc",
    extra_input_path: Optional[str] = None,
    extra_input_ext: str = ".tif",
    mask_input_path: Optional[str] = None,
    mask_input_ext: str = ".tif",
    force: bool = False,
    output_key: Optional[str] = None,
    model_resolution: Optional[Tuple[float, float, float]] = None,
    scale: Optional[Tuple[float, float, float]] = None,
    voxel_size: Optional[Dict[str, float]] = None,
    allocate_output: bool = False,
) -> None:
    """Helper function to run segmentation for mrc files.

    Args:
        input_path: The path to the input data.
            Can either be a folder. In this case all mrc files below the folder will be segmented.
            Or can be a single mrc file. In this case only this mrc file will be segmented.
        output_root: The path to the output directory where the segmentation results will be saved.
        segmentation_function: The function performing the segmentation.
            This function must take the input_volume as the only argument and must return only the segmentation.
            If you want to pass additional arguments to this function, use 'funtools.partial'
        data_ext: File extension for the image data. By default '.mrc' is used.
        extra_input_path: Filepath to extra inputs that need to be concatenated to the raw data loaded from mrc.
            This enables cristae segmentation with an extra mito channel.
        extra_input_ext: File extension for the extra inputs (by default .tif).
        mask_input_path: Filepath to mask(s) that will be used to restrict the segmentation.
        mask_input_ext: File extension for the mask inputs (by default .tif).
        force: Whether to rerun segmentation for output files that are already present.
        output_key: Output key for the prediction. If none will write an hdf5 file.
        model_resolution: The resolution / voxel size to which the inputs should be scaled for prediction.
            If given, the scaling factor will automatically be determined based on the voxel_size of the input data.
        scale: Fixed factor for scaling the model inputs. Cannot be passed together with 'model_resolution'.
        voxel_size: The voxel size of the inputs in nm, keyed by axis name. If given, it is used together with
            'model_resolution' instead of the voxel size read from each input file.
        allocate_output: Whether to allocate the output for the segmentation function.
    """
    if (scale is not None) and (model_resolution is not None):
        raise ValueError("You must not provide both 'scale' and 'model_resolution' arguments.")

    # Get the input files. If input_path is a folder then this will load all
    # the mrc files beneath it. Otherwise we assume this is an mrc file already
    # and just return the path to this mrc file.
    input_files, input_root = _get_file_paths(input_path, data_ext)

    # Load extra inputs if the extra_input_path was specified.
    if extra_input_path is None:
        extra_files = None
    else:
        extra_files, _ = _get_file_paths(extra_input_path, extra_input_ext)
        assert len(input_files) == len(extra_files)

    # Load the masks if they were specified.
    if mask_input_path is None:
        mask_files = None
    else:
        mask_files, _ = _get_file_paths(mask_input_path, mask_input_ext)
        assert len(input_files) == len(mask_files)

    for i, img_path in tqdm(enumerate(input_files), total=len(input_files), desc="Processing files"):
        # Determine the output file name.
        input_folder, input_name = os.path.split(img_path)

        if output_key is None:
            fname = os.path.splitext(input_name)[0] + "_prediction.tif"
        else:
            fname = os.path.splitext(input_name)[0] + "_prediction.h5"

        if input_root is None:
            output_path = os.path.join(output_root, fname)
        else:  # If we have nested input folders then we preserve the folder structure in the output.
            rel_folder = os.path.relpath(input_folder, input_root)
            output_path = os.path.join(output_root, rel_folder, fname)

        # Check if the output path is already present.
        # If it is we skip the prediction, unless force was set to true.
        if os.path.exists(output_path) and not force:
            if output_key is None:
                continue
            else:
                with open_file(output_path, "r") as f:
                    if output_key in f:
                        continue

        # For an OME-Zarr we segment the scale level that is closest to the model resolution.
        scale_level, this_voxel_size, full_shape = 0, voxel_size, None
        if scale is None and model_resolution is not None:
            scale_level, this_voxel_size, full_shape, message = _select_ome_zarr_level(
                img_path, dict(zip("yx" if len(model_resolution) == 2 else "zyx", model_resolution)), voxel_size
            )
            if message:
                print(message)

        # Load the input volume. If we have extra_files then this concatenates the
        # data across a new first axis (= channel axis).
        input_volume = _load_input(img_path, extra_files, i, scale_level)
        # Load the mask (if given).
        mask = None if mask_files is None else imageio.imread(mask_files[i])
        if mask is not None and scale_level > 0:
            mask = _resize_labels(mask, input_volume.shape[-mask.ndim:])

        # Determine the scale factor:
        # If the neither the 'scale' nor 'model_resolution' arguments were passed then set it to None.
        if scale is None and model_resolution is None:
            this_scale = None
        elif scale is not None:   # If 'scale' was passed then use it.
            this_scale = scale
        else:   # Otherwise 'model_resolution' was passed, use it to derive the scaling from the data
            assert model_resolution is not None
            this_scale = _derive_scale(img_path, model_resolution, this_voxel_size)

        # Run the segmentation.
        if allocate_output:
            segmentation = np.zeros(input_volume.shape, dtype="uint32")
            segmentation_function(input_volume, output=segmentation, mask=mask, scale=this_scale)
        else:
            segmentation = segmentation_function(input_volume, mask=mask, scale=this_scale)
        if scale_level > 0:
            segmentation = _resize_labels(segmentation, full_shape)

        # Write the result to tif or h5.
        os.makedirs(os.path.split(output_path)[0], exist_ok=True)

        if output_key is None:
            imageio.imwrite(output_path, segmentation, compression="zlib")
        else:
            with open_file(output_path, "a") as f:
                f.create_dataset(output_key, data=segmentation, compression="gzip")

        print(f"Saved segmentation to {output_path}.")


def get_default_tiling(
    is_2d: bool = False,
    patch_shape: Optional[Dict[str, int]] = None,
    max_growth: float = 1.2,
) -> Dict[str, Dict[str, int]]:
    """Determine the tile shape and halo depending on the available VRAM.

    If the patch shape that was used for training the model is given, then the tiling is derived from it:
    the tile shape is at least the training patch shape and grows by at most `max_growth` if the VRAM allows it.
    The halo is derived from the patch shape, on the CPU it is at most 4 in z and 16 in y and x.

    Args:
        is_2d: Whether to return tiling settings for 2d inference.
            Only used if `patch_shape` is not given, otherwise it is derived from the patch shape.
        patch_shape: The patch shape used for training the model, as a mapping of axis (z, y, x) to size.
            Only y and x for 2d models.
        max_growth: The maximal factor by which the tile shape may exceed the training patch shape.

    Returns:
        The default tiling settings for the available computational resources.
    """
    if patch_shape is not None:
        # A missing or singleton z axis means a 2d model, which predicts single slices.
        patch_shape = {"z": 1, **patch_shape}
        is_2d = patch_shape["z"] == 1
    tiling = _get_vram_tiling(is_2d)
    if patch_shape is None:
        return tiling

    # The tile shape must stay divisible by the pooling factors of the U-Net: 8 in z and 16 in y and x.
    # NOTE: fixed factors that fit all depth-4 U-Nets in the model registry, derive them from the model if needed.
    tile = {}
    for axis, size in patch_shape.items():
        factor = 8 if axis == "z" else 16
        max_size = max(size, int(size * max_growth) // factor * factor)
        tile[axis] = min(max(tiling["tile"][axis], size), max_size)
    halo = {axis: min(size // 4, 64) for axis, size in patch_shape.items()}
    # A large halo makes CPU inference slow, because the halo is predicted and then discarded.
    if get_device() == "cpu":
        halo = {axis: min(size, 4 if axis == "z" else 16) for axis, size in halo.items()}

    tiling = {"tile": tile, "halo": halo}
    print(f"Determined tile size for training patch shape {patch_shape}: {tiling}")
    return tiling


def _get_vram_tiling(is_2d):
    if is_2d:
        tile = {"x": 768, "y": 768, "z": 1}
        halo = {"x": 128, "y": 128, "z": 0}
        return {"tile": tile, "halo": halo}

    if torch.cuda.is_available():
        # The default halo size.
        halo = {"x": 64, "y": 64, "z": 16}

        # Determine the GPU RAM and derive a suitable tiling.
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9

        if vram >= 80:
            tile = {"x": 640, "y": 640, "z": 80}
        elif vram >= 40:
            tile = {"x": 512, "y": 512, "z": 64}
        elif vram >= 20:
            tile = {"x": 352, "y": 352, "z": 48}
        elif vram >= 10:
            tile = {"x": 256, "y": 256, "z": 32}
            halo = {"x": 64, "y": 64, "z": 8}  # Choose a smaller halo in z.
        else:
            raise NotImplementedError(f"Infererence with a GPU with {vram} GB VRAM is not supported.")

        tiling = {"tile": tile, "halo": halo}
        print(f"Determined tile size for CUDA: {tiling}")

    elif torch.backends.mps.is_available():  # Check for Apple Silicon (MPS)
        tile = {"x": 256, "y": 256, "z": 16}
        halo = {"x": 16, "y": 16, "z": 4}
        tiling = {"tile": tile, "halo": halo}
        print(f"Determined tile size for MPS: {tiling}")

    # I am not sure what is reasonable on a cpu. For now choosing very small tiling.
    # (This will not work well on a CPU in any case.)
    else:
        tiling = {
            "tile": {"x": 96, "y": 96, "z": 16},
            "halo": {"x": 16, "y": 16, "z": 4},
        }
        print(f"Determining default tiling for CPU: {tiling}")

    return tiling


def parse_tiling(
    tile_shape: Tuple[int, int, int],
    halo: Tuple[int, int, int],
    is_2d: bool = False,
    default_tiling: Optional[Dict[str, Dict[str, int]]] = None,
) -> Dict[str, Dict[str, int]]:
    """Helper function to parse tiling parameter input from the command line.

    Args:
        tile_shape: The tile shape. If None the default tile shape is used.
        halo: The halo. If None the default halo is used.
        is_2d: Whether to return tiling for a 2d model.
        default_tiling: The default tiling. If None it is determined from the available VRAM.

    Returns:
        The tiling specification.
    """

    if default_tiling is None:
        default_tiling = get_default_tiling(is_2d=is_2d)

    if tile_shape is None:
        tile_shape = default_tiling["tile"]
    else:
        assert len(tile_shape) == 3
        tile_shape = dict(zip("zyx", tile_shape))

    if halo is None:
        halo = default_tiling["halo"]
    else:
        assert len(halo) == 3
        halo = dict(zip("zyx", halo))

    tiling = {"tile": tile_shape, "halo": halo}
    return tiling


#
# Utils for post-processing.
#


def apply_size_filter(
    segmentation: np.ndarray,
    min_size: int,
    verbose: bool = False,
    block_shape: Tuple[int, int, int] = (128, 256, 256),
) -> np.ndarray:
    """Apply size filter to the segmentation to remove small objects.

    Args:
        segmentation: The segmentation.
        min_size: The minimal object size in pixels.
        verbose: Whether to print runtimes.
        block_shape: Block shape for parallelizing the operations.

    Returns:
        The size filtered segmentation.
    """
    if min_size == 0:
        return segmentation
    t0 = time.time()
    if segmentation.ndim == 2 and len(block_shape) == 3:
        block_shape_ = block_shape[1:]
    else:
        block_shape_ = block_shape
    ids, sizes = parallel.unique(segmentation, return_counts=True, block_shape=block_shape_, verbose=verbose)
    filter_ids = ids[sizes < min_size]
    segmentation[np.isin(segmentation, filter_ids)] = 0
    if verbose:
        print("Size filter in", time.time() - t0, "s")
    return segmentation


def _fill_holes_per_slice(mask, axes=(0, 1, 2)):
    """Fill the holes in each 2D slice of the mask, along each of the axes in turn."""
    for axis in axes:
        moved = np.moveaxis(mask, axis, 0)
        mask = np.moveaxis(np.stack([ndimage.binary_fill_holes(plane) for plane in moved]), 0, axis)
    return mask


def _count_tunnels(mask):
    """Count the tunnels (handles) of a 3D mask, with the object 26-connected and the background 6-connected.

    It follows from the Euler number = components - tunnels + cavities.
    """
    mask = np.pad(mask, 1)
    n_components = ndimage.label(mask, structure=np.ones((3, 3, 3)))[1]
    n_cavities = ndimage.label(~mask)[1] - 1
    return int(n_components + n_cavities - euler_number(mask, connectivity=3))


def _remove_tunnel_bridges(mask, closed):
    """Remove the parts that the post-processing added to an object and that give it a tunnel.

    Each connected component of closed & ~mask that touches mask in two or more places is a candidate,
    because only such a component can close a ring. From the largest to the smallest candidate, each is removed
    if the object has fewer tunnels without it. This undoes bridges between two parts of a mitochondrion that only
    come close, e.g. the two ends of a curled one ("holding hands").
    """
    full = np.ones((3, 3, 3), dtype=bool)
    added, _ = ndimage.label(closed & ~mask, structure=full)
    candidates = []
    for component_id, bb in enumerate(ndimage.find_objects(added), start=1):
        bb = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, n)) for s, n in zip(bb, mask.shape))
        component = added[bb] == component_id
        contact = ndimage.binary_dilation(component, structure=full) & mask[bb]
        if ndimage.label(contact, structure=full)[1] >= 2:
            candidates.append((bb, component))
    if not candidates:
        return closed

    closed = closed.copy()
    n_tunnels = _count_tunnels(closed)
    for bb, component in sorted(candidates, key=lambda candidate: -candidate[1].sum()):
        closed[bb][component] = False
        n_tunnels_without = _count_tunnels(closed)
        if n_tunnels_without < n_tunnels:
            n_tunnels = n_tunnels_without
        else:
            closed[bb][component] = True
    return closed


def _postprocess_seg_3d(
    seg, area_threshold=1000, iterations=4, iterations_3d=8, fill_holes=False, remove_tunnels=False
):
    """Smooth each object of a 3D segmentation in place.

    Each object is processed within its bounding box: small holes are removed, then it is closed with
    a 3D cross structure (`iterations` times) and a 3x3 structure in the XY plane (`iterations_3d` times).
    The closing may overwrite other objects.

    Args:
        seg: The segmentation.
        area_threshold: The maximal size of the holes that are removed.
        iterations: The number of iterations for the closing with the 3D cross structure.
        iterations_3d: The number of iterations for the closing with the 3x3 structure in the XY plane.
        fill_holes: Whether to fill the holes in each 2D slice of the closed object along z, y and x.
            Unlike the closing, the hole filling only writes into the background.
        remove_tunnels: Whether to remove the parts added by the closing and the hole filling that give the object
            a tunnel, see `_remove_tunnel_bridges`.

    Returns:
        The post-processed segmentation.
    """
    # Structure lement for 2d dilation in 3d.
    structure_element = np.ones((3, 3))  # 3x3 structure for XY plane
    structure_3d = np.zeros((1, 3, 3))  # Only applied in the XY plane
    structure_3d[0] = structure_element

    props = regionprops(seg)
    for prop in props:
        # Get bounding box and mask.
        bb = tuple(slice(start, stop) for start, stop in zip(prop.bbox[:3], prop.bbox[3:]))
        mask = seg[bb] == prop.label

        # Fill small holes and apply closing.
        mask = _remove_small_holes(mask, area_threshold)
        closed = np.logical_or(binary_closing(mask, iterations=iterations), mask)
        closed = np.logical_or(binary_closing(closed, iterations=iterations_3d, structure=structure_3d), closed)

        if fill_holes:
            free = np.isin(seg[bb], [0, prop.label]) | closed
            closed = closed | (_fill_holes_per_slice(closed) & free)
        if remove_tunnels:
            closed = _remove_tunnel_bridges(mask, closed)
        seg[bb][closed] = prop.label

    return seg


#
# Utils for torch device.
#

def _get_default_device():
    # Check that we're in CI and use the CPU if we are.
    # Otherwise the tests may run out of memory on MAC if MPS is used.
    if os.getenv("GITHUB_ACTIONS") == "true":
        return "cpu"
    # Use cuda enabled gpu if it's available.
    if torch.cuda.is_available():
        device = "cuda"
    # As second priority use mps.
    # See https://pytorch.org/docs/stable/notes/mps.html for details
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = "mps"
    # Use the CPU as fallback.
    else:
        device = "cpu"
    return device


def get_device(device: Optional[Union[str, torch.device]] = None) -> Union[str, torch.device]:
    """Get the torch device.

    If no device is passed the default device for your system is used.
    Else it will be checked if the device you have passed is supported.

    Args:
        device: The input device.

    Returns:
        The device.
    """
    if device is None or device == "auto":
        device = _get_default_device()
    else:
        device_type = device if isinstance(device, str) else device.type
        if device_type.lower() == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch CUDA backend is not available.")
        elif device_type.lower() == "mps":
            if not (torch.backends.mps.is_available() and torch.backends.mps.is_built()):
                raise RuntimeError("PyTorch MPS backend is not available or is not built correctly.")
        elif device_type.lower() == "cpu":
            pass  # cpu is always available
        else:
            raise RuntimeError(f"Unsupported device: {device}. Please choose from 'cpu', 'cuda', or 'mps'.")
    return device
