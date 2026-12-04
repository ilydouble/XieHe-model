# 11 · 整图跨椎体纠错

YOLO‑Pose 第一次前向同时产生每节椎体的四角和整图 P3/P4/P5 特征。医生随机确认一节的四个角后，纠错头复用这些特征，以原有椎体编号、初始角点、置信度、确认标记和这次修改的坐标差为输入。每个未确认椎体的查询可以通过交叉注意力搜索整图特征，随后预测移动强度、中心平移和四角的形状残差。位移层初始化为零，更新时保留人工确认的四个坐标。

默认纠错头约 103 万参数。第一遍 YOLO 权重固定。训练每张片每轮随机抽一节完整已检出的椎体，未确认角点的真实坐标用于损失。严重错位目标的训练损失默认加权 3 倍，可以用 `--hard-weight 1` 做等权对照。推理可以共享一次实时 YOLO 前向，也可以复用先前导出的预测和特征。输出沿用 YOLO 检出的椎体编号。

## 全量训练和评估

在 Model 目录执行。数据读取沿用原来的训练、验证、测试划分。多尺度特征和原始预测由同一次前向一起导出，重跑缓存命令会补齐缺失文件。

```bash
python -u 11-spine_refine/prepare.py \
  --weights 6-train_ap_model/runs/corner/corner_20class_roi_mixed_v1-2/weights/best.pt \
  --output 11-spine_refine/runs/yolo_pyramid \
  --imgsz 800 --batch 4 --device 0

python -u 11-spine_refine/train.py \
  --predictions 11-spine_refine/runs/yolo_pyramid/predictions \
  --features 11-spine_refine/runs/yolo_pyramid/features \
  --output 11-spine_refine/runs/ap_refine_random \
  --device cuda:0 --epochs 60 --batch 8 --workers 4 --seed 0

python -u 11-spine_refine/evaluate.py \
  --predictions 11-spine_refine/runs/yolo_pyramid/predictions \
  --features 11-spine_refine/runs/yolo_pyramid/features \
  --weights 11-spine_refine/runs/ap_refine_random/best.pt \
  --output 11-spine_refine/runs/ap_refine_random/test.json \
  --device cuda:0 --anchor-draws 5 --seed 0
```

训练日志同时记录验证模型误差、同一组确认节的 `val_manual_only_px` 和两者差值 `val_gain_px`。测试报告只统计其他椎体，分别报告总体、相邻、较远和严重错位组，并记录联动后恶化至少 5 px 的角点比例。和 10 对照时，使用同一份初始预测、同样的测试片与锚点抽样设置。若需快速试跑，也可以直接把训练和评估的 `--predictions`、`--features` 指向 10 的 `yolo_p3` 缓存，得到全图单尺度版本。

## 单图推理

用当前医生的修正替换示例数字。坐标顺序为左上、右上、右下、左下。下面的命令使用同一次 YOLO 前向产生初始预测和纠错特征。已有原始 JSON 和特征文件时，用 `--predictions` 加 `--features` 代替 `--yolo`。

```bash
python 11-spine_refine/correct.py \
  --image /path/to/ap.png \
  --yolo 6-train_ap_model/runs/corner/corner_20class_roi_mixed_v1-2/weights/best.pt \
  --weights 11-spine_refine/runs/ap_refine_random/best.pt \
  --anchor 3 --corners '[[451,682],[506,683],[507,712],[450,710]]' \
  --output 11-spine_refine/runs/refined.json --device cuda:0
```
