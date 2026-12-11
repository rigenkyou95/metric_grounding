# E2-0 descriptive rows: our E1 inference wrappers (src/metric_grounding/models/fm_*.py, unchanged, with
# their E1 settings) run on exactly the same 652 MoGe-protocol KITTI views, through the same DIMED loader
# and metrics. Compared per image with the authors' results of the same model, this measures how far the
# E1 inference settings (fp16, UniDepthV2 resolution level, uint8 input) move s* on identical input.
#
# Input conversion: the loader gives a float image in [0, 1] (after its reprojection); the E1 wrappers take
# uint8 RGB, so the image is rounded to uint8 here (as E1 read 8-bit PNGs). Intrinsics: the loader's
# normalised K is converted to pixels (fx*W, fy*H, cx*W, cy*H), as the E1 wrappers expect.
import sys
from pathlib import Path
from typing import *

import click
import numpy as np
import torch

from moge.test.baseline import MGEBaselineInterface

REPO = Path(__file__).resolve().parents[2]


class Baseline(MGEBaselineInterface):
    def __init__(self, model: str, weights: str, device: str):
        if str(REPO / 'src') not in sys.path:
            sys.path.insert(0, str(REPO / 'src'))
        if model == 'unidepth_v2_vitl':
            from metric_grounding.models.fm_unidepth import UniDepthV2Model as M
        elif model == 'moge2_vitl':
            from metric_grounding.models.fm_moge import MoGe2Model as M
        elif model == 'depth_pro':
            from metric_grounding.models.fm_depth_pro import DepthProModel as M
        else:
            raise click.UsageError(f'unknown model {model}')
        self.model = M(weights)          # E1 defaults (device cuda)
        self.device = torch.device(device)

    @click.command()
    @click.option('--model', type=click.Choice(['unidepth_v2_vitl', 'moge2_vitl', 'depth_pro']), required=True)
    @click.option('--weights', type=click.Path(), required=True)
    @click.option('--device', type=str, default='cuda:0')
    @staticmethod
    def load(model: str, weights: str, device: str = 'cuda:0'):
        return Baseline(model, weights, device)

    @torch.inference_mode()
    def infer(self, image: torch.FloatTensor, intrinsics: Optional[torch.FloatTensor] = None) -> Dict[str, torch.Tensor]:
        if image.ndim != 3:
            raise ValueError('batch inference is not supported')
        _, h, w = image.shape
        rgb = (image.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        intr = None
        if intrinsics is not None:
            k = intrinsics.float().cpu().numpy()
            intr = {'fx': float(k[0, 0] * w), 'fy': float(k[1, 1] * h), 'cx': float(k[0, 2] * w), 'cy': float(k[1, 2] * h)}
        pred = self.model(np.ascontiguousarray(rgb), intr)
        return {'depth_metric': torch.from_numpy(pred.depth).to(self.device)}

    @torch.inference_mode()
    def infer_for_evaluation(self, image: torch.FloatTensor, intrinsics: torch.FloatTensor = None) -> Dict[str, torch.Tensor]:
        return self.infer(image, intrinsics)
