# 分类+分割方案

## 硬件与耗时评估

分类分割任务同时训练一个Encoder Only Mask Transfomer（EoMT）模型实现，Backbone使用vit_large_patch14_reg4_dinov2。

训练在4张NVIDIA RTX PRO 6000上进行，显存占用约20G，训练50个epoch大概耗时5h。在该配置下推理700复赛测试集图片的用时约1分钟。

## 环境配置指南

参考requirement.txt，使用标准的torch环境。

## 模型获取特别说明

我们提交初赛和复赛的模型权重到百度网盘链接：https://pan.baidu.com/s/1ij0Xnm-lnBRlqBXBc_ZAyA?pwd=jycp。
直接下载后放到项目路径下。同时还需要使用timm下载vit_large_patch14_reg4_dinov2的预训练权重。

## 运行指南

训练和推理分别运行train.sh以及inference.sh。

## 外部数据

我们额外扩充了OSTF、SynthScars和TSROIE数据集并加上比赛提供的训练集用于训练，以上数据集均为公共学术数据集，可以做学术目的研究但不得商用。
对于训练数据我们提前离线加入了噪声等一系列数据增强，以下提供了外部百度网盘链接：链接为: https://pan.baidu.com/s/1M3TRN9mb4gnTSDdCpPhtng?pwd=cnda 提取码: cnda 
将数据放到项目路径下，并修改config下路径。