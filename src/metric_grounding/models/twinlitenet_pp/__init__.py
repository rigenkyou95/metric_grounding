"""TwinLiteNet++ model definition, copied unchanged from the legacy project.

Sources (highway_perception_v2/models/seg/twinlitenet_pp/, SHA256 of the legacy files):
- TwinLitePP.py  4a9308d217c207a889eb2f50c9ec17a08acf47d8abd7d5d7e83b21827a35069c
- TwinLite.py    f1f5c89b9b53d48decf0cf6d88e3b60df5506f64d357cc99a584cde11b95c77b
                 (identical to TwinLiteNet, github.com/chequanghuy/TwinLiteNet, MIT License,
                 see LICENSE_TwinLiteNet)
- blocks_pp.py   4414ed569f9696f96f3b06dd2783d1fdc1e3ab187cbedd5eb9f955624212dfa0

The files are byte-identical to the sources up to line endings (this repository stores LF);
tests/test_segmentation.py checks this. Do not edit them; wrap them instead
(metric_grounding.models.segmentation).
"""

from .TwinLitePP import TwinLiteNetPP

__all__ = ["TwinLiteNetPP"]
