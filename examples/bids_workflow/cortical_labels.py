"""Subject FreeSurfer aparc labels on fsLR grayordinates, matched by surface position.

fMRIPrep's fsLR white surfaces are the subject's own white surfaces resampled to
the fsLR mesh, so every fsLR vertex lies on the native FreeSurfer white surface.
Native vertices use FreeSurfer's surface RAS, offset from scanner RAS by the
volume's ``cras``; each fsLR vertex takes the label of the nearest shifted vertex.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.freesurfer import read_annot, read_geometry
from scipy.spatial import cKDTree

PREFRONTAL = (
    "superiorfrontal",
    "rostralmiddlefrontal",
    "caudalmiddlefrontal",
    "parsopercularis",
    "parstriangularis",
    "parsorbitalis",
    "lateralorbitofrontal",
    "medialorbitofrontal",
    "frontalpole",
)
_HEMISPHERES = (
    ("left", "lh", "CIFTI_STRUCTURE_CORTEX_LEFT"),
    ("right", "rh", "CIFTI_STRUCTURE_CORTEX_RIGHT"),
)


def white_meshes(meshes):
    """fsLR white-surface paths beside the given fsLR midthickness meshes."""
    return {
        side: Path(path).with_name(Path(path).name.replace("_midthickness.", "_white."))
        for side, path in meshes.items()
    }


def _native_labels(subject_dir, hemi, atlas):
    coords, _, meta = read_geometry(
        str(subject_dir / f"surf/{hemi}.white"), read_metadata=True
    )
    labels, _, names = read_annot(str(subject_dir / f"label/{hemi}.{atlas}.annot"))
    names = np.array([n.decode() for n in names] + [""], dtype=object)
    return coords + meta["cras"], names[labels]


def fslr_aparc_labels(subject_dir, fslr_white, brain, *, atlas="aparc"):
    """Label name per grayordinate; non-cortical grayordinates get ''."""
    subject_dir = Path(subject_dir)
    result = np.full(len(brain), "", dtype=object)
    for side, hemi, structure in _HEMISPHERES:
        selected = brain.name == structure
        if not selected.any():
            continue
        coords, labels = _native_labels(subject_dir, hemi, atlas)
        fslr = nib.load(fslr_white[side]).darrays[0].data
        _, nearest = cKDTree(coords).query(fslr[brain.vertex[selected]])
        result[selected] = labels[nearest]
    return result
