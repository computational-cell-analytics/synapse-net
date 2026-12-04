import os
from typing import Callable, List, Optional, Sequence, Union

from elf.io import open_file, is_dataset
from napari.types import LayerData
from synapse_net.file_utils import read_mrc, read_ome_zarr


PathLike = str
PathOrPaths = Union[PathLike, Sequence[PathLike]]
ReaderFunction = Callable[[PathOrPaths], List[LayerData]]


def _is_zarr(path):
    return path.endswith(".zarr") or any(os.path.exists(os.path.join(path, f)) for f in ("zarr.json", ".zarray", ".zgroup"))


def get_reader(path: PathOrPaths) -> Optional[ReaderFunction]:
    # If we recognize the format, we return the actual reader function.
    if isinstance(path, str):
        path = path.rstrip("/")
        if path.endswith((".mrc", ".rec", ".h5")) or _is_zarr(path):
            return read_image_volume
    # Otherwise we return None.
    return None


def _read_zarr(path):
    """Read an OME-Zarr, or a single scale level of it (e.g. 'data.ome.zarr/s3')."""
    import zarr

    try:
        return read_ome_zarr(path, lazy=True), path
    except ValueError:
        pass

    root, level = os.path.split(path)
    try:
        levels = [dataset["path"] for dataset in zarr.open_group(root, mode="r").attrs["multiscales"][0]["datasets"]]
    except Exception:
        raise ValueError(f"Cannot open {path}: it is neither an OME-Zarr nor a scale level of one.")
    if level not in levels:
        raise ValueError(f"Cannot open {path}: '{level}' is not a scale level in the metadata of {root} ({levels}).")
    scale_level = levels.index(level)
    return read_ome_zarr(root, scale_level=scale_level, lazy=True), f"{root}_{level}"


# For hdf5 files we read the full content.
def _read_hdf5(path):
    return_data = []

    def visitor(name, obj):
        if is_dataset(obj):
            data = obj[:]
            attributes = {"name": name}
            if str(data.dtype) in ("int32", "uint32", "int64", "uint64"):
                layer_type = "labels"
            else:
                layer_type = "image"
                attributes["colormap"] = "gray"

            return_data.append((data, attributes, layer_type))

    with open_file(path, mode="r") as f:
        f.visititems(visitor)

    return return_data


def read_image_volume(path: PathOrPaths) -> List[LayerData]:
    path = path.rstrip("/")
    fname, ext = os.path.splitext(os.path.basename(path))

    if ext in (".mrc", ".rec"):
        data, voxel_size = read_mrc(path)
    elif ext == ".h5":
        return _read_hdf5(path)
    else:
        (data, voxel_size), name = _read_zarr(path)
        fname = os.path.basename(name).replace(".ome.zarr", "").replace(".zarr", "")

    metadata = {"file_path": path, "voxel_size": voxel_size}
    return [(data, {"name": fname, "colormap": "gray", "metadata": metadata})]
