"""Subject FreeSurfer labels transfer to fsLR grayordinates by surface position."""

import importlib
from collections import OrderedDict

import nibabel as nib
import numpy as np
import pytest
from nibabel.freesurfer import write_annot, write_geometry


def labels_api():
    try:
        return importlib.import_module("examples.bids_workflow.cortical_labels")
    except ModuleNotFoundError:
        pytest.fail("Cortical label transfer is not implemented")


CRAS = np.array([1.5, -20.0, 7.0])
NATIVE = np.array(
    [[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10], [10, 10, 10]], dtype=float
)
FACES = np.array([[0, 1, 2], [0, 2, 3], [1, 2, 4]], dtype=np.int32)


def _volume_info():
    return OrderedDict(
        head=np.array([2, 0, 20], dtype=np.int32),
        valid="1  # volume info valid",
        filename="orig.mgz",
        volume=np.array([256, 256, 256]),
        voxelsize=np.array([1.0, 1.0, 1.0]),
        xras=np.array([-1.0, 0, 0]),
        yras=np.array([0, 0, -1.0]),
        zras=np.array([0, 1.0, 0]),
        cras=CRAS,
    )


@pytest.fixture
def subject_surfaces(tmp_path):
    """Native FreeSurfer white surfaces and aparc annotations, plus fsLR whites
    whose vertices are permuted native vertices in scanner coordinates."""
    fs = tmp_path / "freesurfer/sub-07"
    (fs / "surf").mkdir(parents=True)
    (fs / "label").mkdir()
    ctab = np.array(
        [[25, 5, 25, 0, 0], [20, 30, 40, 0, 0], [220, 20, 100, 0, 0]], dtype=np.int32
    )
    names = [b"unknown", b"rostralmiddlefrontal", b"lateraloccipital"]
    fslr = {}
    order = [4, 0, 3, 1, 2]
    for hemi, code, side in (("lh", "L", "left"), ("rh", "R", "right")):
        write_geometry(
            str(fs / f"surf/{hemi}.white"), NATIVE, FACES, volume_info=_volume_info()
        )
        write_annot(
            str(fs / f"label/{hemi}.aparc.annot"),
            np.array([1, 1, 2, 2, 0]),
            ctab,
            names,
            fill_ctab=True,
        )
        coords = (NATIVE[order] + CRAS + 0.2).astype(np.float32)
        path = tmp_path / f"sub-07_hemi-{code}_space-fsLR_den-32k_white.surf.gii"
        nib.save(
            nib.gifti.GiftiImage(
                darrays=[
                    nib.gifti.GiftiDataArray(coords, intent="NIFTI_INTENT_POINTSET"),
                    nib.gifti.GiftiDataArray(FACES, intent="NIFTI_INTENT_TRIANGLE"),
                ]
            ),
            path,
        )
        fslr[side] = path
    return fs, fslr


def test_fslr_vertices_take_the_label_of_the_nearest_native_vertex(subject_surfaces):
    """Verify each fsLR cortical grayordinate takes the aparc label of the native
    white vertex at its position, and non-cortical grayordinates get no label."""
    fs, fslr = subject_surfaces
    axis = nib.cifti2.BrainModelAxis
    brain = (
        axis.from_surface([0, 1, 2], 5, name="CortexLeft")
        + axis.from_mask(np.ones((1, 1, 1), bool), name="ThalamusLeft")
        + axis.from_surface([3, 4], 5, name="CortexRight")
    )
    labels = labels_api().fslr_aparc_labels(fs, fslr, brain)
    # fsLR vertex k sits on native vertex order[k] = [4, 0, 3, 1, 2].
    assert labels.tolist() == [
        "unknown",
        "rostralmiddlefrontal",
        "lateraloccipital",
        "",
        "rostralmiddlefrontal",
        "lateraloccipital",
    ]


def test_white_meshes_sit_beside_the_midthickness_meshes(tmp_path):
    """Verify white-surface paths are derived from the fsLR midthickness mesh names."""
    meshes = {
        side: tmp_path
        / f"sub-07_hemi-{c}_space-fsLR_den-32k_desc-preproc_midthickness.surf.gii"
        for side, c in (("left", "L"), ("right", "R"))
    }
    white = labels_api().white_meshes(meshes)
    assert white["left"].name == (
        "sub-07_hemi-L_space-fsLR_den-32k_desc-preproc_white.surf.gii"
    )
    assert white["right"].parent == tmp_path


def test_prefrontal_regions_exclude_motor_cortex():
    """Verify the prefrontal label set covers lateral and orbital frontal cortex,
    not precentral or paracentral motor cortex."""
    regions = labels_api().PREFRONTAL
    assert {"rostralmiddlefrontal", "parstriangularis", "lateralorbitofrontal"} <= set(
        regions
    )
    assert not {"precentral", "paracentral"} & set(regions)
