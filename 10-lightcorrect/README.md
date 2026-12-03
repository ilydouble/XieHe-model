# LightCorrect 椎体角点交互纠错

现有 AP YOLO 负责首次预测。LightCorrect 读取已预测的四角、置信度和用户的本次移动，裁取包含该椎体和修正坐标的局部图像，再预测同一椎体各角点的位移。此前确认的点保持锁定，再次改同一个点时以最新输入为准。初始漏检的椎体没有可修正的四角，本版本在评估中单列漏检。

角点顺序为 TL、TR、BR、BL，编号 0–3。所有输入和输出坐标都是原图像素，椎体编号沿用训练集的 V 编号。

## 准备首次预测

从仓库根目录执行。已有预测可放在 `predictions/{train,val,test}/`。每张图对应同名 `.json` 或 `_result.json`，支持 API 的 `vertebrae` 对象（含旧版 `tl/tr/br/bl` 坐标）和 Ultralytics 的 `Results.to_json()` 列表。用于训练和评估的 JSON 需要与标签共享同一椎体编号和角点顺序。按纵向顺序重新编号的 API 结果需要先核对编号。

下面的命令使用固定 YOLO 权重补齐预测缓存。它保留模型原始类别编号，并跳过已有的 JSON。

```bash
python -m pip install -r 10-lightcorrect/requirements.txt

python 10-lightcorrect/prepare.py \
  --weights 6-train_ap_model/runs/corner/corner_20class_roi_mixed_v1-2/weights/best.pt \
  --output 10-lightcorrect/runs/predictions \
  --device 0 --imgsz 800
```

`--data` 默认读取仓库的 AP 角点数据 `datasets/pose_corner_data`，沿用患者隔离的 train、val、test 目录。若已有训练图的首次预测来自按患者分折的折外预测，可以直接用这些 JSON，让训练模拟的错误更接近新病例。验证和测试只读取各自分区。

## 训练与评估

训练优先选一部分 YOLO 实际误差较大的点，用标注模拟医生修正。有些训练样本还会模拟先前已确认的其他点。损失只监督尚未确认的可见角点位移。

```bash
python 10-lightcorrect/train.py \
  --predictions 10-lightcorrect/runs/predictions \
  --output 10-lightcorrect/runs/ap_lightcorrect \
  --device cuda:0 --epochs 30

python 10-lightcorrect/evaluate.py \
  --predictions 10-lightcorrect/runs/predictions \
  --weights 10-lightcorrect/runs/ap_lightcorrect/best.pt \
  --output 10-lightcorrect/runs/ap_lightcorrect/test.json \
  --device cuda:0
```

评估为每节椎体按首次预测误差选出相同的 1–3 次修正，逐步传入真实标注坐标。对比只改医生指出的点、把其他未确认点按同样位移平移、以及 LightCorrect。每轮只统计剩余未确认角点，同时输出比首次预测更差的角点比例。对照组使用相同病例、相同点击和相同待评分角点。

加 `--min-initial-error .02` 可单独评估最差角点误差达到图像对角线 2% 的已检出椎体。点选顺序使用标注模拟，实际临床交互效率需要医生实测。

## 单图逐次纠错

```bash
python 10-lightcorrect/correct.py \
  --image /path/to/ap.jpg \
  --predictions /path/to/yolo_prediction.json \
  --weights 10-lightcorrect/runs/ap_lightcorrect/best.pt \
  --edits '[[3,0,451.5,682],[3,1,506,683]]' \
  --output 10-lightcorrect/runs/corrected.json
```

`--edits` 中每项是 `[椎体ID, 角点ID, x, y]`，按给定顺序逐次应用。也可以一次只传一个修改，下次把上次输出作为 `--predictions`，继续保留锁定状态。

输出的每个角点都有 `manually_corrected`。医生亲自调整或确认过的点为 `true`，YOLO 首次预测和 LightCorrect 自动移动的点为 `false`。只有人工确认点会锁定并在后续修改中被模型视为参考锚点。旧的 `locked_corners` 索引列表仍可读取，输出也保留它供已有调用方使用。
