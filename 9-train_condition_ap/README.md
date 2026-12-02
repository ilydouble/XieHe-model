# AP 椎体角点坐标提示训练

本实验沿用目录 `6-train_ap_model` 的 AP 椎体角点任务和 YOLO Pose 标签格式。图像以原有 3 通道进入 Backbone 和 Neck。每张图的提示由零个或多个 `[vertebra_id, corner_id, x, y]` 组成。椎体和角点编号做独热编码，坐标以数值输入两层 MLP。模型在提示之间做掩码平均，再为 Pose Head 的 P3、P4、P5 特征分别生成通道缩放和偏置：

```text
F' = (1 + Δγ) × F + β
```

提示不生成热力图。新分支初始输出零，空提示直接走原 YOLO 前向。加载时复制检查点中的实际网络模块，默认冻结原 YOLO 参数和 BatchNorm 统计量，只训练 FiLM。指定 `--fine-tune-yolo` 可同时微调原 YOLO。YOLO11l 的提示分支增加 85,344 个参数，FP32 权重占 333.4 KiB。

## 两阶段训练

从仓库根目录运行。示例从目录 `6` 的 20 类检查点启动，并沿用原图与 ROI 混合数据。

```bash
python -m pip install -r 9-train_condition_ap/requirements.txt

python 9-train_condition_ap/train_two_stage.py \
  --weights 6-train_ap_model/runs/corner/corner_20class_roi_mixed_v1-2/weights/best.pt \
  --data 6-train_ap_model/corner_data_roi_mixed.yaml \
  --device 0 --imgsz 800 --batch 4 --workers 4 --name film_ap_800 \
  --stage1-epochs 8 --stage2-epochs 92
```

| 阶段 | 更新范围 | 学习率 | 提示采样 |
| --- | --- | --- | --- |
| 第一阶段 | FiLM | `1e-3` | 80% 随机 1–3 个可见角点，20% 空提示 |
| 第二阶段 | YOLO 和 FiLM | YOLO `1e-5`，FiLM `1e-4` | 40% 空提示，30% 同一椎体四角，15% 随机 1–2 点，15% 随机 3 个或更多点 |

第二阶段按图随机选提示模式。多个散点模式在 3 到「可见点总数减 1」之间随机选数量，并从不同位置抽取可见点。例如 72 个点都可见时，随机组合可以包含 3–71 个点。`--stage2-max-points 12` 可限制这一模式的最大数量，`--stage2-variable-probability 0` 可恢复原来的 40% 空提示、40% 同一椎体四角、20% 随机 1–2 点。图片凑不齐所选模式时，会回退到少量可见散点。

两阶段各自使用 AdamW 和固定学习率。第二阶段从第一阶段的 `last.pt` 启动新优化器，YOLO 的 DFL 投影沿用 Ultralytics 的固定权重。两个阶段均使用轻微旋转、平移、缩放和亮度增强，Mosaic、MixUp、CutMix 与 Copy-Paste 均为 0。

默认输出分别位于 `9-train_condition_ap/runs/film_ap_800-stage1/` 和 `9-train_condition_ap/runs/film_ap_800-stage2/`。如已完成第一阶段，可用 `--stage1-weights /path/to/stage1/weights/last.pt` 替换 `--weights`，直接开始第二阶段。

常规验证和 `best.pt` 选择仍使用空提示。评估提示收益时，在相同留出图像上对比有无提示，只统计未提供的角点。

## 单阶段训练

从仓库根目录执行：

```bash
python -m pip install -r 9-train_condition_ap/requirements.txt

python 9-train_condition_ap/train.py \
  --weights 6-train_ap_model/runs/corner/corner_20class_roi_mixed_v1-2/weights/best.pt \
  --data 6-train_ap_model/corner_data_roi_mixed.yaml \
  --device 0 --epochs 200 --batch 16 --imgsz 640 --name film_l
```

`--weights` 使用与数据集椎体 ID、类名和四角形状匹配的 AP Pose 检查点。目录 `6` 中的 18 类权重需要匹配的 18 类数据配置。省略 `--data` 时使用目录 `6` 的标准角点数据配置。

训练从增强后仍可见、坐标有效的标签中，每图随机取 1–3 个提示，并以 20% 概率整图留空。姿态损失仍监督全部原始标注。常规验证以空提示运行，`best.pt` 按该验证结果保存。测试带提示的行为可直接使用 `last.pt`。衡量提示带来的收益时，在相同留出图像上对比有无提示，定位误差只统计未提供的角点。

## 单张图推理

```bash
python 9-train_condition_ap/predict.py \
  --weights 9-train_condition_ap/runs/film_l/weights/last.pt \
  --image /path/to/ap.jpg \
  --points '[[3,0,0.45,0.62],[8,2,0.56,0.72]]'
```

- `vertebra_id` 沿用数据集类别编号，例如 `3` 对应 `V3`。
- `corner_id` 为 `0=TL`、`1=TR`、`2=BR`、`3=BL`。
- `x` 和 `y` 以输入原图的宽、高归一化，范围为 `[0,1]`。推理入口将提示换算到 letterbox 后的坐标系。
- 省略 `--points` 即为空提示。命令输出 JSON，框和关键点均采用原图像素坐标。提示参与模型预测，输出坐标由 Pose Head 回归。
