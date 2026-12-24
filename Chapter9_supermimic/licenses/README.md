# Sources and attribution

The Tienkung learners derive from the MIT-licensed zita-ch/supermimic_vibed,
commit ee0608f917d08a591356b9bdc7d94bd949157341. Its copyright and license are
preserved in SUPERMIMIC_LICENSE.txt. The actor position-feedback adaptation
references CuboiLeo/SuperMimic-Reproduced, commit ba6105349069bf040f1fdad60873d13138d505a2.

Original Tienkung files retain their source notices under
`data/raw/robot_description/Tienkung2Pro`; source commit and hashes are in
`source_manifest.json`. LAFAN1 human motion is from Ubisoft's
ubisoft-laforge-animation-dataset; retain its dataset terms and source attribution.
Model assets and motion data do not inherit the learner's MIT license.

## Motion data

The 40 reference names correspond to the [Ubisoft La Forge Animation Dataset (LAFAN1)](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), © 2018 Ubisoft Entertainment. See the upstream [license](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt) and [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The public repository contains only a checksum manifest for the course-specific retargeted clips. Supply your own authorized local files. Original BVH files cannot be used as robot joint CSVs directly.

Reference: Félix G. Harvey, Mike Yurick, Derek Nowrouzezahrai, and Christopher Pal. *Robust Motion In-betweening*, ACM Transactions on Graphics, 2020.

## Simulator

The external Direct project uses the [Isaac Lab v2.3.0 template](https://github.com/isaac-sim/IsaacLab/tree/v2.3.0/tools/template). See [ISAACLAB_LICENSE.txt](ISAACLAB_LICENSE.txt). Isaac Sim and Isaac Lab are installed separately.
