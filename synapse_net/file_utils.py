import os
import warnings
from typing import Dict, List, Optional, Tuple, Union

import mrcfile
import numpy as np
import pooch

try:
    import cryoet_data_portal as cdp
except ImportError:
    cdp = None

try:
    import zarr
except ImportError:
    zarr = None

try:
    import s3fs
except ImportError:
    s3fs = None


def get_cache_dir() -> str:
    """Get the cache directory of synapse net.

    Returns:
        The cache directory.
    """
    cache_dir = os.path.expanduser(pooch.os_cache("synapse-net"))
    return cache_dir


def get_data_path(folder: str, n_tomograms: Optional[int] = 1) -> Union[str, List[str]]:
    """Get the path to all tomograms stored as .rec or .mrc files in a folder.

    Args:
        folder: The folder with tomograms.
        n_tomograms: The expected number of tomograms.

    Returns:
        The filepath or list of filepaths of the tomograms in the folder.
    """
    file_names = os.listdir(folder)
    tomograms = []
    for fname in file_names:
        ext = os.path.splitext(fname)[1]
        if ext in (".rec", ".mrc"):
            tomograms.append(os.path.join(folder, fname))

    if n_tomograms is None:
        return tomograms
    assert len(tomograms) == n_tomograms, f"{folder}: {len(tomograms)}, {n_tomograms}"
    return tomograms[0] if n_tomograms == 1 else tomograms


def _parse_voxel_size(voxel_size, path):
    # The voxel sizes are stored in Angstrom in the MRC header, but we want them in nanometer.
    parsed_voxel_size = {"x": voxel_size.x / 10, "y": voxel_size.y / 10, "z": voxel_size.z / 10}
    if parsed_voxel_size["x"] <= 0 or parsed_voxel_size["y"] <= 0:
        warnings.warn(f"The voxel size is not set in the header of {path}. Please provide it manually.")
        return None
    return parsed_voxel_size


def read_voxel_size(path: str) -> Dict[str, float] | None:
    """Read the voxel size in nanometer from a mrc/rec or OME-Zarr file.

    The voxel size of mrc/rec files is stored in Angstrom, the voxel size of OME-Zarr files is converted
    from the unit given in the metadata. A warning is raised if the voxel size cannot be determined.

    Args:
        path: Path to the mrc/rec file or OME-Zarr.

    Returns:
        Mapping from the axis name to voxel size. None if the voxel size could not be read.
    """
    if path.rstrip("/").endswith(".zarr"):
        return read_ome_zarr(path, lazy=True)[1]
    with mrcfile.open(path, permissive=True) as mrc:
        voxel_size = _parse_voxel_size(mrc.voxel_size, path)
    return voxel_size


def read_mrc(path: str) -> Tuple[np.ndarray, Dict[str, float]]:
    """Read data and voxel size from mrc/rec file.

    Args:
        path: Path to mrc/rec file.

    Returns:
        The data read from the file.
        The voxel size read from the file.
    """
    with mrcfile.open(path, permissive=True) as mrc:
        voxel_size = _parse_voxel_size(mrc.voxel_size, path)
        data = np.asarray(mrc.data[:])
    assert data.ndim in (2, 3)

    # Transpose the data to match python axis order.
    data = np.flip(data, axis=1) if data.ndim == 3 else np.flip(data, axis=0)
    return data, voxel_size


_UNIT_TO_NM = {"angstrom": 0.1, "nanometer": 1.0, "micrometer": 1000.0}


def _get_level_scale(multiscales, dataset):
    """The scale of a level is the product of the dataset scale and the (optional) global multiscales scale."""
    scale = np.ones(len(multiscales["axes"]))
    for trafo in dataset["coordinateTransformations"] + multiscales.get("coordinateTransformations", []):
        if trafo["type"] == "scale":
            scale = scale * np.array(trafo["scale"])
    return scale


def read_ome_zarr_scale_levels(path: str) -> List[Dict]:
    """Read the scale levels of a local OME-Zarr.

    Args:
        path: Path to the OME-Zarr.

    Returns:
        For each scale level, from fine to coarse: a dict with the dataset 'path', its 'shape' and its 'scale',
            which maps each axis to the scale in the unit of the metadata.
    """
    if zarr is None:
        raise RuntimeError("The zarr library is required to read ome.zarr files.")
    f = zarr.open(path, mode="r")
    if "multiscales" not in f.attrs:
        raise ValueError(f"{path} is not an OME-Zarr: its metadata has no 'multiscales'.")
    multiscales = f.attrs["multiscales"][0]
    axes = [axis["name"] for axis in multiscales["axes"]]
    return [
        {
            "path": dataset["path"],
            "shape": f[dataset["path"]].shape,
            "scale": dict(zip(axes, _get_level_scale(multiscales, dataset).tolist())),
        }
        for dataset in multiscales["datasets"]
    ]


def read_ome_zarr(
    uri: str, scale_level: int = 0, fs=None, lazy: bool = False
) -> Tuple[np.ndarray, Optional[Dict[str, float]]]:
    """Read data and voxel size from an ome.zarr file.

    The voxel size is converted to nanometer. If the axis units are missing or not supported
    (supported: angstrom, nanometer, micrometer), a warning is raised and the voxel size is None.

    Args:
        uri: Path or url to the ome.zarr file.
        scale_level: The level of the multi-scale image pyramid to load.
        fs: S3 filesystem to use for initializing the store.
        lazy: Whether to return the zarr array instead of loading the data into memory.

    Returns:
        The data read from the file.
        The voxel size read from the file, or None if it could not be determined.
    """
    if zarr is None:
        raise RuntimeError("The zarr library is required to read ome.zarr files.")

    def parse_s3_uri(uri):
        return uri.removeprefix("s3://")

    if (uri.startswith("s3") or fs is not None) and s3fs is None:
        raise RuntimeError("The s3fs library is required to read ome.zarr files from s3.")

    if uri.startswith("s3"):
        if fs is None:
            fs = s3fs.S3FileSystem(anon=True)
        s3_uri = parse_s3_uri(uri)
        store = s3fs.S3Map(root=s3_uri, s3=fs, check=False)
    elif fs is not None:
        s3_uri = parse_s3_uri(uri)
        store = s3fs.S3Map(root=s3_uri, s3=fs, check=False)
    else:
        if not os.path.exists(uri):
            raise ValueError(f"Cannot find the filepath at {uri}.")
        store = uri

    f = zarr.open(store, mode="r")
    if "multiscales" not in f.attrs:
        raise ValueError(f"{uri} is not an OME-Zarr: its metadata has no 'multiscales'.")
    multiscales = f.attrs["multiscales"][0]

    axes = [axis["name"] for axis in multiscales["axes"]]
    assert set(axes) == set("xyz")
    units = [axis.get("unit") for axis in multiscales["axes"]]

    dataset = multiscales["datasets"][scale_level]
    scale = _get_level_scale(multiscales, dataset)

    if all(unit in _UNIT_TO_NM for unit in units):
        voxel_size = {axis: float(sc * _UNIT_TO_NM[unit]) for axis, sc, unit in zip(axes, scale, units)}
    else:
        warnings.warn(
            f"Cannot determine the voxel size of {uri}: the axis units {units} are missing or not supported "
            f"(supported: {', '.join(_UNIT_TO_NM)}). Please provide the voxel size manually."
        )
        voxel_size = None

    data = f[dataset["path"]]
    if not lazy:
        data = data[:]
    return data, voxel_size


def read_data_from_cryo_et_portal_run(
    run_id: int,
    output_path: Optional[str] = None,
    use_zarr_format: bool = True,
    processing_type: str = "denoised",
    id_field: str = "run_id",
    scale_level: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Read data and voxel size from a CryoET Data Portal run.

    Args:
        run_id: The ID of the experiment run.
        output_path: The path for saving the data. The data will be streamed if the path is not given.
        use_zarr_format: Whether to use the data in zarr format instead of mrc.
        processing_type: The processing type of the tomogram to download.
        id_field: The name of the id field. One of 'id' or 'run_id'.
            The 'id' references specific tomograms, whereas 'run_id' references a collection of experimental data.
        scale_level: The scale level to read from the data. Only valid for zarr data.

    Returns:
        The data read from the run.
        The voxel size read from the run.
    """
    assert id_field in ("id", "run_id")
    if output_path is not None and os.path.exists(output_path):
        return read_ome_zarr(output_path) if use_zarr_format else read_mrc(output_path)

    if cdp is None:
        raise RuntimeError("The CryoET data portal library is required to download data from the portal.")
    if s3fs is None:
        raise RuntimeError("The CryoET data portal download requires s3fs download.")

    client = cdp.Client()

    fs = s3fs.S3FileSystem(anon=True)
    tomograms = cdp.Tomogram.find(
        client, [getattr(cdp.Tomogram, id_field) == run_id, cdp.Tomogram.processing == processing_type]
    )
    if len(tomograms) == 0:
        return None, None
    if len(tomograms) > 1:
        raise NotImplementedError
    tomo = tomograms[0]

    if use_zarr_format:
        if output_path is None:
            scale_level = 0 if scale_level is None else scale_level
            data, voxel_size = read_ome_zarr(tomo.s3_omezarr_dir, scale_level=scale_level, fs=fs)
        else:
            # TODO: write the outuput to ome zarr, for all scale levels.
            raise NotImplementedError
    else:
        if scale_level is not None:
            raise ValueError
        if output_path is None:
            raise RuntimeError("You have to pass an output_path to download the data as mrc file.")
        fs.get(tomo.s3_mrc_file, output_path)
        data, voxel_size = read_mrc(output_path)

    return data, voxel_size
