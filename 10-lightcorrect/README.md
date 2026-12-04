# LightCorrect 椎体角点交互纠错

现有 AP YOLO 负责首次预测。LightCorrect 读取已预测的四角、置信度和用户的本次移动，裁取包含该椎体和修正坐标的局部图像，再预测同一椎体各角点的位移。此前确认的点保持锁定，再次改同一个点时以最新输入为准。初始漏检的椎体没有可修正的四角，本版本在评估中单列漏检。

角点顺序为 TL、TR、BR、BL，编号 0–3。所有输入和输出坐标都是原图像素，椎体编号沿用训练集的 V 编号。

## 用全量数据训练 YOLO 特征版

YOLO 首次预测时同时缓存它送入 Pose Head 的 P3 特征。纠错模型从特征图中取预测点和人工确认点附近的区域，结合目前的四角坐标与人工确认标记，预测未确认点的位移。YOLO 在导出和训练过程中保持固定。

全量模式沿用训练、验证和测试原有划分，每轮遍历训练集的全部已匹配椎体。四角都可见时，每节椎体分别产生一次 1 点、2 点和 3 点确认的训练样本。确认点使用标注坐标，只有剩余的可见角点参与损失。部分样本优先选首次预测误差较大的点，其余随机选点。模型在同一次调用中同时接收选定的所有确认点。

```bash
python -m pip install -r 10-lightcorrect/requirements.txt

python 10-lightcorrect/prepare.py \
  --weights 6-train_ap_model/runs/corner/corner_20class_roi_mixed_v1-2/weights/best.pt \
  --output 10-lightcorrect/runs/yolo_p3/predictions \
  --features 10-lightcorrect/runs/yolo_p3/features \
  --device 0 --imgsz 800 --batch 4

python 10-lightcorrect/train.py \
  --predictions 10-lightcorrect/runs/yolo_p3/predictions \
  --features 10-lightcorrect/runs/yolo_p3/features \
  --output 10-lightcorrect/runs/ap_yolo_correct \
  --device cuda:0 --epochs 30 --batch 8 --workers 4

python 10-lightcorrect/evaluate.py \
  --predictions 10-lightcorrect/runs/yolo_p3/predictions \
  --features 10-lightcorrect/runs/yolo_p3/features \
  --weights 10-lightcorrect/runs/ap_yolo_correct/best.pt \
  --output 10-lightcorrect/runs/ap_yolo_correct/test.json \
  --device cuda:0
```

特征按图保存为 FP16 张量。YOLO11l、800 输入时每图约 5 MB，全部约 12 GB。更换 YOLO 权重或输入尺寸时使用新的缓存目录。单图纠错时在下文命令中加 `--features /path/to/image.pt` 并使用 YOLO 特征版权重。同一椎体列出的多个修改会一次应用。评估对照的整体平移使用这些修改的平均位移。

`train.py` 启动后显示训练集、验证集的缓存检查进度，并在每轮开头、首个批次及之后每 25 个批次输出进度。缺少某张片的预测或 P3 缓存时会给出路径，可重新运行 `prepare.py` 补齐。多进程模式等待单批数据超过 120 秒会报错，可用 `--loader-timeout` 调整，或用 `--workers 0` 核对单进程训练是否正常。

### 从头训练指定轮数

已有 `runs/yolo_p3` 预测与特征缓存时，运行 `bash 10-lightcorrect/train_from_scratch.sh 300` 从头训练 300 轮。脚本初始化新的纠错头，使用固定学习率 `3e-4` 和随机种子 0，结果保存到 `10-lightcorrect/runs/ap_yolo_correct_scratch300/`。省略轮数时默认 100。排查多进程加载时可设 `LIGHTCORRECT_WORKERS=0`。

### 可选的纠错样本增强

在训练命令中加 `--correction-augment 0.4`，会在每轮随机为 40% 的已匹配椎体生成一种预测错误，等概率模拟整节一起偏移或单角点偏移。位移从训练集真实预测误差较大的部分采样，验证和测试仍使用原始预测。这个选项默认是 0。

用 `--init-weights /path/to/best.pt --lr 1e-4` 可从已有纠错模型开始一次新训练。它加载模型权重并创建新优化器。比较增强是否有用时，两组使用相同初始权重、轮数和数据划分，一组保持 `--correction-augment 0`。

### 可选的真实难例加权

`--real-hard-weight 2 --real-hard-threshold 0.01` 将符合条件的真实训练样本的角点损失权重设为两倍。条件为至少一个初始角点误差达到图像对角线的 1%，且预测四角中心最接近同编号椎体的标注中心。最近中心只是筛查依据。其余样本仍以权重 1 训练，验证指标保持原来的计算方式。默认权重为 1；使用已有预测和特征缓存即可运行。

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

## 训练第三个角点推荐器

固定 AP YOLO 和 LightCorrect 权重。对四角可见的每节椎体，枚举六对已确认角点。每个状态用 LightCorrect 模拟两个候选的后续修正，分别把留下的最后一个角的误差作为标签。推荐器输入只使用局部特征、初始四角、确认标记和当前位移。验证集用于选择训练轮次，测试集用于最终比较。

服务器上从 Model 目录运行下面的脚本。脚本复用 `10-lightcorrect/runs/yolo_p3` 下的全量预测和特征缓存，使用 300 轮版 LightCorrect，依次生成数据、训练并评估。两步均在 CPU 上执行。

```bash
bash 10-lightcorrect/run_third_point.sh 60
```

第一个参数为推荐器训练轮数，默认 60。输出位于 `10-lightcorrect/runs/third_point_scratch300/full`。可用 `LIGHTCORRECT_PYTHON` 配置解释器，`LIGHTCORRECT_THREADS` 配置 CPU 线程数，`LIGHTCORRECT_OUTPUT` 配置另一个输出目录。脚本也支持 `LIGHTCORRECT_DATA`、`LIGHTCORRECT_PREDICTIONS`、`LIGHTCORRECT_FEATURES`、`LIGHTCORRECT_WEIGHTS` 和 `LIGHTCORRECT_DETECTOR_WEIGHTS`。

也可以按下面的命令分两步运行。生成数据后，可直接运行训练命令复用已有数据。更换 YOLO 或 LightCorrect 权重后，需使用相应的 YOLO 缓存，重新生成推荐数据，再训练推荐器。

```bash
python 10-lightcorrect/prepare_third_point.py \
  --predictions 10-lightcorrect/runs/yolo_p3/predictions \
  --features 10-lightcorrect/runs/yolo_p3/features \
  --detector-weights 6-train_ap_model/runs/corner/corner_20class_roi_mixed_v1-2/weights/best.pt \
  --weights 10-lightcorrect/runs/ap_yolo_correct_scratch300/best.pt \
  --output 10-lightcorrect/runs/third_point_scratch300/dataset

python 10-lightcorrect/train_third_point.py \
  --dataset 10-lightcorrect/runs/third_point_scratch300/dataset \
  --output 10-lightcorrect/runs/third_point_scratch300/model
```

数据目录包含 `train.pt`、`val.pt` 和 `test.pt`，权重目录包含 `best.pt` 和 `report.json`。`third_point.py` 提供加载与推理函数，加载时核对固定 YOLO 和 LightCorrect 的权重指纹。推荐函数接收原始 YOLO 预测与两个已确认坐标，返回建议修改的角点编号。

## 整节人工确认后的跨椎体纠错

加 `--whole-vertebra` 训练跨椎体权重。每个训练样本确认一节四角可见且已检出的椎体，用标注模拟四个角全部人工确认。纠错头读取整张片的 YOLO 角点、P3 局部特征和这一节的人工修正，更新其他已检出椎体。监督只来自其他椎体的可见角点。

### 训练与评估

从 Model 目录运行，复用已有的全量 YOLO 预测和 P3 特征：

```bash
python -u 10-lightcorrect/train.py --whole-vertebra \
  --predictions 10-lightcorrect/runs/yolo_p3/predictions \
  --features 10-lightcorrect/runs/yolo_p3/features \
  --output 10-lightcorrect/runs/ap_cross_vertebra \
  --device cuda:0 --epochs 60 --batch 8 --workers 4

python -u 10-lightcorrect/evaluate.py --whole-vertebra \
  --predictions 10-lightcorrect/runs/yolo_p3/predictions \
  --features 10-lightcorrect/runs/yolo_p3/features \
  --weights 10-lightcorrect/runs/ap_cross_vertebra/best.pt \
  --output 10-lightcorrect/runs/ap_cross_vertebra/test.json \
  --device cuda:0 --anchor-draws 5 --seed 0
```

训练参数 `--anchor-selection` 决定如何构建训练样本。三组分别从头训练，输出到不同目录。

| 策略 | 每轮如何构建样本 |
| --- | --- |
| `random`（默认） | 每张片从符合条件的椎体里等概率抽一节，每轮重新抽取。 |
| `worst` | 每张片选初始预测中心离标注中心最远的一节。中心是四角的平均坐标。 |
| `all` | 每张片的每节符合条件的椎体各生成一个样本，每个样本仍然只确认一节。 |

三组验证都采用同一个随机种子和抽样规则，每张验证片固定抽一节。`all` 每轮所含的训练样本和更新步数更多。训练开始时会打印每轮样本数，检查点也记录每轮优化器步数。要比较采样策略本身，可以根据这两个数调整轮数，尽量匹配训练步数。

评估默认每张片随机抽一节。`--anchor-draws 5` 表示同一张片最多抽五节，分别从原预测模拟五次独立操作，每次只确认一节。各方法使用同一批确认节，报告中只统计未确认椎体。相邻组按标注纵向顺序，取确认椎体上下最近的已检出椎体。`--min-initial-error .02` 可限定为只从初始误差较大的椎体里抽确认节。

### 对单张片执行整节纠错

传入原始 YOLO 预测、该图 P3 缓存和同一节的四个真实人工坐标。下面的角点坐标是示例，需替换成当前医生的修改。

```bash
python 10-lightcorrect/correct.py --whole-vertebra \
  --image /path/to/ap.png --predictions /path/to/yolo_prediction.json \
  --features /path/to/p3.pt --weights 10-lightcorrect/runs/ap_cross_vertebra/best.pt \
  --edits '[[3,0,451,682],[3,1,506,683],[3,2,507,712],[3,3,450,710]]' \
  --output 10-lightcorrect/runs/cross_vertebra_corrected.json
```

## 跨椎体粗移与 P3 重采样

加 `--whole-vertebra --recenter-p3` 启用两阶段纠错。继续使用原始 YOLO 预测和已有的 P3 缓存。旧版整节权重可以沿用原推理和评估命令，新结构需要从头训练纠错头。

每个目标椎体分别预测它应该继承多少人工锚点位移，以及局部位置要调整多少。模型用这两个分量得到粗移中心，在该中心重新采样 P3，再做四角精修。局部特征保留 5×5 空间布局。三个 128 维交互层交换椎体信息。训练包含真实中心位移对传播比例的监督、粗中心损失，以及对原本准确角点被带偏的惩罚。

默认 `--anchor-selection mixed`，70% 的训练样本均匀随机抽确认节，30% 选中心初始误差最大的一节。只要未确认目标的任意可见角初始误差达到图像对角线的 2%，默认就将该目标的损失加权 3 倍，包括疑似落在相邻椎体的预测。用 `--real-hard-weight 1` 可以做等权对照。验证始终固定随机确认节。优化器学习率按余弦曲线从 `--lr` 降到 `1e-5`。

```bash
python -u 10-lightcorrect/train.py --whole-vertebra --recenter-p3 \
  --predictions 10-lightcorrect/runs/yolo_p3/predictions \
  --features 10-lightcorrect/runs/yolo_p3/features \
  --output 10-lightcorrect/runs/ap_cross_vertebra_recenter \
  --device cuda:0 --epochs 60 --batch 8 --workers 4 --seed 0

python -u 10-lightcorrect/evaluate.py --whole-vertebra --condition-ablation \
  --predictions 10-lightcorrect/runs/yolo_p3/predictions \
  --features 10-lightcorrect/runs/yolo_p3/features \
  --weights 10-lightcorrect/runs/ap_cross_vertebra_recenter/best.pt \
  --output 10-lightcorrect/runs/ap_cross_vertebra_recenter/test.json \
  --device cuda:0 --anchor-draws 5 --seed 0
```

验证日志记录只改确认节的基线和净收益。评估用同一批确认节比较真实位移和零位移，并报告其他角点恶化至少 5 px 的比例。重采样使用整张 P3，若服务器的多进程共享内存不足，可以用 `--workers 0`。
