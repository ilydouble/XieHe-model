# LightCorrect 实验轨迹与命名

更新于 2026-12-04。本文记录 `10-lightcorrect` 的训练目录、实验口径和已确认的结果。运行产物保存在本目录下的 `runs/`，由各次运行和服务器回传生成。运行命令见 [README.md](README.md)。

## 1. 同一节椎体的角点纠错

初始版本用 AP YOLO‑Pose 给出各椎体四角，LightCorrect 根据人工确认的 1–3 个角预测**同一节**其余角的位移。YOLO 特征版复用 `runs/yolo_p3/predictions` 和 `runs/yolo_p3/features`。训练中约 75% 的样本按初始误差从大到小给出修正，其余样本打乱角点顺序。标准测试按初始误差选择模拟修正点，只统计同一节未确认的角点。

| 运行目录（相对 `runs/`） | 训练设置 | 已确认的结果 |
| --- | --- | --- |
| `ap_yolo_correct` | 初始 YOLO 特征版，30 轮 | 验证最低误差 8.81 px，第 30 轮。 |
| `augmentation-pilot-20261203/{control,augment}` | 本地同起点对照，128 张训练片、64 张验证片，6 轮。增强组在 40% 的纠错样本上模拟整节偏移或单角偏移。 | 改 1 点后，对照 9.18 px，增强 9.56 px。改 2 点后为 7.53 和 7.76 px。 |
| `ap_yolo_correct_control` | 从 30 轮权重继续训练 15 轮，学习率 `1e-4`，真实难例权重为 1。 | 验证最低误差 8.68 px，第 14 轮。 |
| `ap_yolo_correct_hard2` | 与上一组同起点继续训练 15 轮，学习率 `1e-4`。预测中心仍最接近正确节段且有角点初始误差达到图像对角线 1% 时，给予 2 倍损失权重。 | 验证最低误差 8.76 px，第 1 轮。按验证集选权重后，整体测试误差高于不加权对照。 |
| `ap_yolo_correct_scratch100` | 纠错头从头训练 100 轮，学习率 `3e-4`，种子 0，关闭合成增强与难例加权。 | 验证最低误差 8.24 px，第 98 轮。 |
| `ap_yolo_correct_scratch300` | 同样设置，从头训练 300 轮。 | 验证最低误差 7.93 px，第 280 轮。后续主动选点实验以这份 `best.pt` 为固定纠错头。 |

同一批 250 张测试片上，按初始误差修正 1、2、3 个角点，得到以下未确认角点平均误差。严重错位组的定义为该节至少一个角的初始误差达到图像对角线的 2%。组内有 26 张片、95 节已检出椎体。

| 固定纠错头 | 全部 · 改 1 点 | 全部 · 改 2 点 | 全部 · 改 3 点 | 严重错位 · 改 1 点 | 严重错位 · 改 2 点 | 严重错位 · 改 3 点 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 轮 | 9.17 | 7.54 | 5.01 | 101.14 | 77.60 | 30.45 |
| 100 轮 | 8.74 | 6.88 | 4.61 | 91.15 | 62.80 | 32.17 |
| 300 轮 | 8.31 | 6.78 | 4.87 | 74.01 | 58.01 | 42.30 |

单位为 px。确认点数变化后，参与评分的是不同数量的剩余角点。300 轮版在改 1 点时提升明显。改 3 点时，100 轮版留下的最后一个角误差更低。

本地报告：[合成增强对照](runs/augmentation-pilot-20261203/report.json)、[难例加权对照](runs/ap_yolo_correct_control/local-comparison-20261203/report.json)、[30 轮严重错位分析](runs/ap_yolo_correct/local-eval-20261203/severe-error-breakdown.json)、[100 轮测试](runs/ap_yolo_correct_scratch100/local-eval-20261203/three-corners-all.json)、[300 轮测试](runs/ap_yolo_correct_scratch300/local-eval-20261203/three-corners-all.json)。

## 2. 同节选点、第三点推荐与梯度对照

### 选点空间

固定 YOLO 和 300 轮 LightCorrect，枚举同一节所有 1、2、3 点组合。每次将选中的角换成人工标注，再评分剩余角点。严重错位组先固定第一点，再根据纠错后的真实误差选第二点，误差为 42.14 px。按初始误差一次选两个是 58.01 px。确认前两个最偏的角后，在余下两个中事后选最优的第三点，可以把最后一角的误差从 42.30 降到 36.66 px。知道所有标注时得到的选择只用于离线对照。

结果见 [1–2 点组合](runs/ap_yolo_correct_scratch300/local-eval-20261203/anchor-choice.json) 和 [1–3 点组合](runs/ap_yolo_correct_scratch300/local-eval-20261203/anchor-choice-three.json)。

### 第三个角点推荐器

固定 YOLO 和 300 轮版 LightCorrect。每节四角均可见时，枚举六种「已确认两个角」的组合。剩下的两个角分别作为两个候选动作，使用真实标注离线模拟该动作，将最后没改的角的误差作为训练目标。实际推荐只使用图像特征、当前预测和已经确认的坐标。

| 目录（相对 `runs/third_point_scratch300/`） | 用途 | 训练、验证、测试记录 |
| --- | --- | --- |
| `pilot-dataset/`、`pilot-model/` | 本地试跑，128 张训练片、64 张验证片、250 张测试片 | 13,830 / 6,882 / 26,964 |
| `pilot-seed-7/`、`pilot-seed-2026/` | 复用试跑数据的随机种子复验 | 同试跑数据 |
| `full/dataset/`、`full/model/` | 服务器全量，1,999 张训练片、250 张验证片、250 张测试片 | 215,796 / 26,862 / 26,970 |
| `full/local-evaluation/` | 本地复评、梯度对照和训练数据核查 | 复评使用本地相同测试片，少匹配到一节椎体 |

同一份本地测试缓存上，所有两点组合的最后一角误差为随机 7.38 px、试跑 6.96 px、全量 6.68 px。严重错位且先改最偏两点时，分别为 43.67、41.87、42.47 px。该子组的全量收益仍不稳定。全量训练中符合这个条件的记录有 316 条，约占训练记录的 0.15%。

结果见 [服务器全量报告](runs/third_point_scratch300/full/model/report.json)、[本地复评](runs/third_point_scratch300/full/local-evaluation/comparison.json) 和 [训练数据核查](runs/third_point_scratch300/full/local-evaluation/training-data-audit.json)。

### 其他选点实验

| 实验 | 评分口径 | 结果及报告 |
| --- | --- | --- |
| 梯度主动学习 | 各策略选 100 个角加入训练，只更新纠错头末层，再评价独立测试片。 | 梯度大小和对齐未稳定超过随机。[报告](runs/ap_yolo_correct_scratch300/local-eval-20261203/gradient-acquisition-small.json) |
| 整片点击预算 | 每张片从所有预测角点选 1–3 个，评分整张片纳入评估的角点。 | 选 3 点时，随机、LightCorrect 锚点敏感度、YOLO‑Pose 坐标梯度分别为 13.34、13.26、13.10 px。严重错位组的梯度收益不稳定。[报告](runs/ap_yolo_correct_scratch300/local-eval-20261203/yolo-pose-gradient-clicks.json) |
| YOLO 梯度选第三点 | 前两个角已固定，YOLO 初始梯度在剩下两个角中排序，只给最后一个角评分。 | 严重错位且先改最偏两点时，梯度 44.45 px，随机 43.67 px，全量推荐器 42.47 px。[报告](runs/third_point_scratch300/full/local-evaluation/third-point-yolo-gradient-comparison.json) |
| LightCorrect 梯度特征 | 两点确认后比较末层梯度直接选点、梯度加到推荐器、原推荐器。 | 所有两点组合分别为 7.22、6.65、6.68 px。最难组加梯度后由 42.47 升到 45.40 px。[全量报告](runs/third_point_scratch300/full/local-evaluation/last-layer-gradient-ablation.json) · [双层小样本](runs/third_point_scratch300/full/local-evaluation/two-layer-gradient-pilot.json) |
| 先随机抽一节，再选它的几个角 | 每张片先随机抽一节，再修正这节的 1–3 个角，只给这一节剩余角评分。 | YOLO 梯度在改 1 点时小幅优于随机，改 2–3 点及严重错位组的收益不稳定。[报告](runs/ap_yolo_correct_scratch300/local-eval-20261203/random-vertebra-clicks.json) |

## 3. 整节人工修正后的跨椎体模型

新任务以**整节椎体**为人工修正单位。每个样本从原始 YOLO 预测出发，把选中椎体的四角全部换成人工标注，训练跨椎体模型预测其他已检出椎体的位移。模型用同一套 YOLO 和 P3 缓存。损失和测试指标只统计其他椎体，另外区分相邻、较远和严重错位的未确认椎体。评估对照包括只改确认节，以及按确认节中心位移平移其他节。

| 运行目录（相对 `runs/`） | 训练策略 | 状态 |
| --- | --- | --- |
| `ap_cross_vertebra` | 初版默认随机训练，每张片每轮抽一节，初版服务器命令为 60 轮。 | 本地已通过流程冒烟。此目录的服务器报告尚未在本地看到。 |
| `ap_cross_vertebra_random_300` | `random`，每张片每轮等概率抽一节。 | 300 轮对照组，待录入结果。 |
| `ap_cross_vertebra_worst_300` | `worst`，每张片只选 YOLO 预测中心和标注中心相距最大的一节。中心取四角均值。 | 300 轮对照组，待录入结果。 |
| `ap_cross_vertebra_all_300` | `all`，每个合格椎体各生成一条独立训练样本。每条只确认一节，全部从这张片的原始 YOLO 预测开始。 | 300 轮对照组，待录入结果。 |

初版实现为提交 `59ffec8`，三种训练策略为 `7f4251a`。三组拟从头训练，使用同一原始分区、相同验证抽样规则、学习率和种子。若一张片有 18 节可用，`all` 每轮产生 18 条样本，另两组各产生 1 条。同跑 300 轮时，比较结果要连同总优化步数一起记录。

## 4. 结果回传时记录什么

- 运行目录名、代码提交、训练策略、初始权重，以及训练时用的 YOLO 权重和缓存目录。
- 训练轮数、每轮样本数、每轮优化步数、学习率、批大小和种子。
- `metrics.jsonl`、`best.pt`、`last.pt` 和 `test.json`。记录最佳轮次和评估时每张片的锚点抽样次数。
- 对同一批确认节，记录其他椎体在「只改确认节」和「跨节联动」两种条件下的误差，分列全部、相邻、较远和严重错位。不同修改单位或不同评分范围的像素误差分别读数。
