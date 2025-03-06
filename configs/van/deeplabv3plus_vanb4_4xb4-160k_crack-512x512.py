_base_ = [
    '../_base_/models/deeplabv3plus_van.py', '../_base_/datasets/crack.py',
    '../_base_/default_runtime.py', '../_base_/schedules/schedule_20k.py'
]
crop_size = (512, 512)
data_preprocessor = dict(size=crop_size)
# model = dict(
#     data_preprocessor=data_preprocessor,
#     decode_head=dict(num_classes=2),
#     auxiliary_head=dict(num_classes=2))
# ckpt_path = 'https://download.openmmlab.com/mmsegmentation/v0.5/van_3rdparty/van-b2_3rdparty_20230522-636fac93.pth'
ckpt_path = 'https://download.openmmlab.com/mmsegmentation/v0.5/van_3rdparty/van-b4_3rdparty_20230522-1d71c077.pth'  # noqa
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        embed_dims=[64, 128, 320, 512],
        # depths=[3, 3, 12, 3],
        depths=[3, 6, 40, 3],
        init_cfg=dict(type='Pretrained', checkpoint=ckpt_path),
        drop_path_rate=0.4),
        # embed_dims=[96, 192, 480, 768],
        # depths=[3, 3, 24, 3],
        # init_cfg=dict(type='Pretrained', checkpoint=ckpt_path),
        # drop_path_rate=0.4),
    decode_head=dict(num_classes=2),
    auxiliary_head=dict(num_classes=2))
    # decode_head=dict(in_channels=[64, 128, 320, 512], num_classes=150),
    # auxiliary_head=dict(in_channels=320, num_classes=150))