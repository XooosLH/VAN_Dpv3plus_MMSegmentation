## 仿照数据集 synapse.py
dataset_type = 'CRACKDataset'  # 数据集类型，自定义
data_root = 'data/my_dataset'  # 数据根路径

img_size = (512, 512)  # 训练时裁剪的大小

# train_pipeline = [
#     dict(type='LoadImageFromFile'),  # 第一个流程，从文件路径加载图像
#     dict(type='LoadAnnotations'),  # 第2个流程，对于当前图像，加载它的标注图像
#     dict(type='RandomChoiceResize',
#          scales=[int(x * 0.1 * 1024) for x in range(5, 11)],
#          resize_type='ResizeShortestEdge',
#          max_size=2048),  # 按比例缩放
#     dict(type='RandomCrop', crop_size=img_size, cat_max_ratio=0.85),
#     dict(type='RandomFlip', prob=0.5),  # 翻转图像和其标注图像的数据增广流程， 翻转图像的概率为0.5
#     dict(type='PhotoMetricDistortion'),  # 光学上使用一些方法扭曲当前图像和其标注图像的数据增广流程
#     dict(type='PackSegInputs')  # 打包用于语义分割的输入数据
# ]
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    # dict(
    #     type='RandomResize',
    #     scale=(512, 512),  # 确保图片缩放到 512x512
    #     ratio_range=(0.5, 2.0),  # 图像缩放范围为 0.5 到 2 倍
    #     keep_ratio=True),
    # dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.95),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),# 光学上使用一些方法扭曲当前图像和其标注图像的数据增广流程
    dict(type='PackSegInputs'),
]

# test_pipeline = [
#     dict(type='LoadImageFromFile'),
#     dict(
#         type='MultiScaleFlipAug',
#         img_scale=[(512, 512), (1024, 1024)],  # 使用多种尺度进行测试
#         flip=True,
#         transforms=[
#             dict(type='Resize', keep_ratio=True),
#             dict(type='RandomCrop', crop_size=(512, 512)),
#             dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
#             dict(type='RandomFlip', prob=0.5),
#         ]),
#     dict(type='LoadAnnotations'),  # 加载数据集提供的语义分割标注
#     dict(type='PackSegInputs')  # 打包用于语义分割的输入数据
# ]
#
test_pipeline = [
    dict(type='LoadImageFromFile'),  # 第1个流程，从文件路径里加载图像
    # dict(type='Resize', scale=(512, 512), keep_ratio=False),
    dict(type='LoadAnnotations'),  # 加载数据集提供的语义分割标注
    dict(type='PackSegInputs')# 打包用于语义分割的输入数据
]

train_dataloader = dict(
    batch_size=2,  # 每一个GPU的batch size大小
    num_workers=4,  # 为每一个GPU预读取数据的进程个数
    persistent_workers=True,  # 在一个epoch结束后关闭worker进程，可以加快训练速度
    sampler=dict(type='InfiniteSampler', shuffle=True),  # 训练时进行随机洗牌(shuffle)
    dataset=dict(  # 训练数据集配置
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='images/train', seg_map_path='annotations/train'),
        pipeline=train_pipeline))
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),  # 训练时不进行随机洗牌(shuffle)
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='images/val',
            seg_map_path='annotations/val'),
        pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='images/test',
            seg_map_path='annotations/test'),
        pipeline=test_pipeline))

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator
