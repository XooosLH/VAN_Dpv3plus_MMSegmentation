# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from abc import ABC
import mmengine.fileio as fileio

from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


@DATASETS.register_module()
class CRACKDataset(BaseSegDataset):
    """My Crack dataset.
    Args:
        split (str): Split txt file
    """

    METAINFO = dict(
        classes=('background', 'crack'),
        palette=[[0, 0, 0], [128, 0, 0]]
    )

    def __init__(self, **kwargs):
        super(CRACKDataset, self).__init__(
            img_suffix='.jpg', seg_map_suffix='.png', **kwargs)
        # assert osp.exists(self.img_dir)
        assert fileio.exists(self.data_prefix['img_path'], self.backend_args)