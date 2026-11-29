# ICBM 2009c MNI152 template (MNI export target)

`mni_icbm152_t1_tal_nlin_asym_09c_brain.nii.gz` is the ICBM 2009c nonlinear
asymmetric MNI152 T1 (Fonov et al., NeuroImage 2011; 1 mm, 193 x 229 x 193,
origin -96, -132, -78), skull-stripped with FreeSurfer 8.2's `mri_synthstrip`
and scaled to uint8. Source: FreeSurfer 8.2
`average/mni_icbm152_nlin_asym_09c/mni_icbm152_t1_tal_nlin_asym_09c.nii.gz`,
originally from
https://www.bic.mni.mcgill.ca/~vfonov/icbm/2009/mni_icbm152_nlin_asym_09c_nifti.zip.
See `COPYING` for the MNI licence.

Its grid is the target of recon-all's SynthMorph registration
(`mri/transforms/synthmorph.1.0mm.1.0mm/`), so both MNI export methods in
`services/mni_registration.py` write `MRI_mni.nii.gz` / `CT_mni.nii.gz` on this
grid. The ANTs fallback registers the skull-stripped patient MRI to it.

`fs_pial_2009c.npz` holds FreeSurfer pial surfaces of this template, used only
by `scripts/render_mni_electrodes.py` (group electrode figures). They come
from FreeSurfer 8.2 `recon-all -all` run on the full-head
`mni_icbm152_t1_tal_nlin_asym_09c.nii.gz` (2026-11-29, 0.6 h). Vertices are in
scanner RAS, which is MNI mm for this template; `cras` from the surface
header was added back onto FreeSurfer's tkr coordinates. Arrays:
`{lh,rh}_vertices` (float32), `{lh,rh}_faces` (int32) and `{lh,rh}_curv` (sign of `?h.curv`, int8).
Rebuild with `render_mni_electrodes.py --out x --bundle-surface-from <subject>/surf`.

`aseg_2009c.nii.gz` is that same recon-all's `aseg.mgz`, put back on this
template's 1 mm grid (`mri_vol2vol --regheader --interp nearest` onto
`rawavg.mgz`). The renderer uses it only to hide contacts that land on
unlabeled space (label 0), i.e. outside the brain.
