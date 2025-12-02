_base_ = [
    '../_base_/models/deeplabv3plus_van.py', '../_base_/datasets/crack.py',
    '../_base_/default_runtime.py', '../_base_/schedules/schedule_20k.py'
]
crop_size = (512, 512)
data_preprocessor = dict(size=crop_size)
ckpt_path = 'https://download.openmmlab.com/mmsegmentation/v0.5/van_3rdparty/van-b4_3rdparty_20230522-1d71c077.pth'  # noqa
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        embed_dims=[64, 128, 320, 512],
        depths=[3, 6, 40, 3],
        init_cfg=dict(type='Pretrained', checkpoint=ckpt_path)),
    decode_head=dict(num_classes=2),
    auxiliary_head=dict(num_classes=2)
)
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
    # type='AdamW', lr=0.0006, betas=(0.9, 0.999), weight_decay=0.01),
    # type='AdamW', lr=0.00006, betas=(0.9, 0.999), weight_decay=0.01),
    # type='AdamW', lr=0.00001, betas=(0.9, 0.999), weight_decay=0.01),
    # type='AdamW', lr=0.0001, betas=(0.9, 0.999), weight_decay=0.01),
    # type='AdamW', lr=0.00003, betas=(0.9, 0.999), weight_decay=0.01),
    type='AdamW', lr=0.00008, betas=(0.9, 0.999), weight_decay=0.01),
    # type='AdamW', lr=0.00008, betas=(0.8, 0.999), weight_decay=0.01),
    # type='AdamW', lr=0.00008, betas=(0.9, 0.999), weight_decay=0.001),
    # type='AdamW', lr=0.00007, betas=(0.9, 0.999), weight_decay=0.01),
    # type='AdamW', lr=0.00009, betas=(0.9, 0.999), weight_decay=0.01),
    # type='AdamW', lr=0.0003, betas=(0.9, 0.999), weight_decay=0.01),
    clip_grad=None,
    paramwise_cfg=dict(
        custom_keys={
            'absolute_pos_embed': dict(decay_mult=0.),
            'relative_position_bias_table': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.)
        }))
# learning policy
param_scheduler = [
    dict(
        type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(
        type='PolyLR',
        power=1.0,
        begin=1500,
        end=80000,
        eta_min=0.0,
        by_epoch=False,
    )
]