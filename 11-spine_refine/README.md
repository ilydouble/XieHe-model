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

## 带约束的位移传播版

在原训练命令加 `--anchor-constraints`，并换一个输出目录，例如 `11-spine_refine/runs/ap_refine_constrained`。继续复用同一批 YOLO 预测和多尺度特征。该选项生成新版权重，现有推理和评估入口也能读取先前的权重。

模型的输出包含按图像估计的基础修正和从确认节传过来的中心位移。基础分支读取确认标记，实际人工位移通过单独的传播分支进入结果。每节用一个 0 到 1 的系数，决定继承多少同方向的中心位移。训练时，根据目标椎体真实中心位移在确认节移动方向上的投影监督系数。传递项在人工中心位移为零时自动归零。额外损失会惩罚把原本较准的未确认角点明显带偏。

验证日志新增三个字段：

- `val_zero_edit_px` 是保留确认标记、把人工坐标换回初始 YOLO 坐标时的误差。
- `val_condition_gain_px` 是零位移误差减真实修正误差。正值表示人工位移有净收益。
- `val_condition_shift_px` 是给真实位移后，其他角点的预测平均改变了多少。预测发生变化只有在误差同时下降时才是收益。

评估时加 `--condition-ablation`，可在总体、相邻、较远和严重错位组分别查看上述对照。保存 `best.pt` 仍按验证总体误差选择，比较时同时检查严重错位组的净收益和较准角点被带偏的比例。

### 相邻椎体相对位置约束

训练时可再加 `--neighbor-weight 0.2`，并使用一个新的输出目录。这项损失比较相邻椎体的中心连线与**该张片人工标注的中心连线**，同时监督左右和上下的相对位置。经过人工确认的节使用确认坐标。只有两节都有四角监督时才计算该项，T13（V19）按解剖顺序放在 T12（V12）和 L1（V13）之间。

`--neighbor-weight` 默认为 0。严格对照可以让两组都使用 `--anchor-constraints`，只改变这个权重，沿用相同缓存和验证抽样。验证日志中的 `val_neighbor_vector_error_px` 是相邻中心向量的平均误差，`val_neighbor_manual_only_px` 使用同一锚点和同一批邻节，仅应用人工修改。角点误差和恶化比例仍按原来的口径比较。

## 第一步实验 · 余弦学习率、混合锚点与门控截断

从 `--anchor-constraints` 配置重新训练 100 轮，复用已有 YOLO 预测和 P3/P4/P5 特征缓存，邻节损失权重设为 0。训练时每张片有 70% 概率在可确认椎体中均匀随机选一节，有 30% 概率选 YOLO 初始中心误差最大的一节。均匀抽样也有机会抽到最差节。验证仍沿用固定的随机锚点。学习率从 `3e-4` 逐渐降到 `1e-5`，每轮记录在 `metrics.jsonl`。

训练保持软门控。验证和推理时，门控值小于 0.2 的椎体关闭锚点位移传播，仍可由基础分支做局部修正。门槛随权重保存，`evaluate.py` 和 `correct.py` 默认采用保存的值。

```bash
python -u 11-spine_refine/train.py \
  --predictions 11-spine_refine/runs/yolo_pyramid/predictions \
  --features 11-spine_refine/runs/yolo_pyramid/features \
  --output 11-spine_refine/runs/ap_refine_phase1 \
  --anchor-constraints --neighbor-weight 0 \
  --anchor-selection mixed --cosine-lr --anchor-gate-threshold 0.2 \
  --device cuda:0 --epochs 100 --batch 8 --workers 4 --seed 0

for policy in worst_center random; do
  python -u 11-spine_refine/evaluate.py \
    --predictions 11-spine_refine/runs/yolo_pyramid/predictions \
    --features 11-spine_refine/runs/yolo_pyramid/features \
    --weights 11-spine_refine/runs/ap_refine_phase1/best.pt \
    --output "11-spine_refine/runs/ap_refine_phase1/test_${policy}.json" \
    --split test --anchor-policy "$policy" --anchor-draws 5 \
    --condition-ablation --device cuda:0 --seed 0
done
```

`worst_center` 用标注离线选出每张片中心误差最大的一节，只评估其余椎体。先比较报告中 `all.model_px` 与同场景的 `all.manual_only_px`，再核对 `severe`、恶化至少 5 px 的比例和随机场景表现。如果需要调整门槛，用 `--split val --anchor-gate-threshold` 在验证集比较，确定后再跑测试集。

### 2026-12-05 实验记录 · `ap_refine_phase1`

按上面的配置在 A800 跑满了 100 轮。验证集只手改一节的基线为 **15.799 px**。旧 11 锚点约束版的最佳验证误差为 15.385 px（第 41 轮），本轮最低为 **15.291 px**（第 66 轮）。到第 100 轮，训练误差继续下降，验证误差回升至 15.456 px，因此测试使用第 66 轮的 `best.pt`。

| 轮次 | 学习率 | 训练误差 (px) | 验证误差 (px) | 验证净收益 (px) | 零位移验证误差 (px) |
|---|---:|---:|---:|---:|---:|
| 1 | 3.00e-4 | 9.654 | 15.766 | +0.033 | 15.766 |
| 66（`best.pt`） | 8.65e-5 | 8.763 | 15.291 | +0.508 | 15.576 |
| 100（`last.pt`） | 1.00e-5 | 8.445 | 15.456 | +0.342 | 15.634 |

验证净收益为只手改一节的误差减去联动后的误差。零位移对照保留确认标记，并把人工四角换回该节的 YOLO 初始预测。

#### 测试集对照

使用上一轮相同的 250 张测试片和锚点。每张片在 `worst_center` 做 1 次，在 `random_5` 无放回随机选 5 节，每节单独做一次。严重错位组指未确认椎体至少有一个角点的初始误差达到图像对角线的 2%。以下为未确认角点的平均误差，单位为 px。

| 场景 | 角点数 | 只手改一节 | 旧 10（V3） | 旧 11（锚点约束） | 第一步（截断 0.2） |
|---|---:|---:|---:|---:|---:|
| `worst_center` · 全部 | 16,980 | 13.057 | 12.290 | 13.375 | 12.971 |
| `worst_center` · 严重错位 | 292 | 143.583 | 129.399 | 119.915 | 114.599 |
| `random_5` · 全部 | 84,900 | 14.273 | 13.160 | 13.948 | 13.972 |
| `random_5` · 严重错位 | 1,800 | 147.588 | 139.175 | 142.235 | 138.830 |

`worst_center` 总体比旧 11 低 0.404 px，按图像配对自助法得到的 95% 置信区间为 [−0.778, −0.083] px。相比只手改一节低 0.086 px，差值区间为 [−0.412, +0.247] px。随机场景的总体误差与旧 11 接近，仍高于旧 10。

#### 门控与人工位移消融

下表均使用第一步第 66 轮的同一份权重，在 `worst_center` 比较。恶化比例以只手改一节为基准，统计未确认角点误差增加至少 5 px 的比例。

| 推理条件 | 总体误差 (px) | 严重错位组误差 (px) | 总体恶化比例 |
|---|---:|---:|---:|
| 真实人工位移，截断 0.2 | 12.971 | 114.599 | 4.74% |
| 真实人工位移，关闭截断 | 13.394 | 108.935 | 8.12% |
| 人工位移置零，保留确认标记 | 12.839 | 142.340 | 1.37% |

真实人工位移对严重错位组有明显收益。固定截断减少了总体误带偏，也拦下了部分对严重组有用的传播。初始较准的角点在只手改一节时平均误差为 10.623 px，开启截断后仍升到 11.109 px。后续可用第 66 轮作为对照，分别验证按接收节自身的异常证据控制传播，以及加入局部 P3 特征后的精修收益。

完整记录保存在本地运行目录，`runs/` 下的日志和权重由 Git 忽略。

- [训练日志 `metrics.jsonl`](runs/ap_refine_phase1/metrics.jsonl)
- [本轮测试对照和消融 `test_comparison.json`](runs/ap_refine_phase1/test_comparison.json)
- [上一轮 10 和 11 的测试对照](../10-lightcorrect/runs/cross_vertebra_joint_review_20261205.json)

### 接收节门控实验

两组都从第一步第 66 轮的 `ap_refine_phase1/best.pt` 起步，只训练 `anchor_transfer`。YOLO 预测和 P3/P4/P5 缓存可以直接复用。新输入列的初始权重为零，两组开始训练前的输出与原权重一致。

门控增加五项接收节自身的证据。几何项包括上下间距的对数比、中心到上下邻节连线的距离（按局部间距归一化）和双邻节可用标记。置信度项包括首次预测的四角置信度均值和最小值。所有证据使用首次预测，缺邻节时几何值置零。有 T13 时按解剖顺序计算相邻关系。

两组共用 15 轮、`1e-4` 到 `1e-5` 的余弦学习率和第一步的 7:3 抽样。只有 `receiver_zero` 增加零目标监督。对参与位移监督且四个角点的初始误差都不超过图像对角线 0.3% 的接收节，把门控监督目标设为零。

```bash
cache=11-spine_refine/runs/yolo_pyramid
runs=11-spine_refine/runs

for variant in receiver_features receiver_zero; do
  extra=()
  if [ "$variant" = receiver_zero ]; then
    extra=(--accurate-zero-threshold 0.003)
  fi
  python -u 11-spine_refine/train.py \
    --predictions "$cache/predictions" --features "$cache/features" \
    --init-weights "$runs/ap_refine_phase1/best.pt" \
    --output "$runs/ap_refine_$variant" \
    --anchor-constraints --anchor-receiver-features --train-anchor-only \
    --anchor-selection mixed --anchor-gate-threshold 0.2 --neighbor-weight 0 \
    --lr 1e-4 --cosine-lr --epochs 15 --batch 8 --workers 4 --seed 0 \
    --device cuda:0 "${extra[@]}" || break
done
```

在验证集对比同一权重的软门控与 0.2 截断。下方命令也会重新评估第 66 轮对照，三组使用相同锚点。

```bash
for variant in phase1 receiver_features receiver_zero; do
  for cutoff in 0 0.2; do
    for policy in worst_center random; do
      python -u 11-spine_refine/evaluate.py \
        --predictions "$cache/predictions" --features "$cache/features" \
        --weights "$runs/ap_refine_$variant/best.pt" \
        --output "$runs/ap_refine_$variant/val_${policy}_gate_${cutoff}.json" \
        --split val --anchor-policy "$policy" --anchor-draws 5 \
        --anchor-gate-threshold "$cutoff" --condition-ablation --seed 0 --device cuda:0
    done
  done
done
```

先看 `worst_center` 的 `all.condition_gain_px` 是否转为正值，再核对 `severe.model_px` 和 `initially_accurate.worsened_ge_5px_pct`。`initially_accurate` 沿用初始误差不超过图像对角线 1% 的角点口径。确定方案及阈值后，再在测试集对照。
