# 实验协议

|数据|病害 / 作物|训练池|验证|测试|每轮候选 / 支持|
|---|---:|---:|---:|---:|---:|
|[PlantWild v2](https://tqwei05.github.io/PlantWild/)|101 / 34|6426|2163|2121|4047 / 1616|
|[PlantDoc 分类版](https://github.com/pratikkayal/PlantDoc-Dataset)|27 / 13|2313|无独立验证集|226|1379 / 432|

每轮在同一带标签候选池比较随机与类内 K-means 选图。每类有 n 张训练原图时选入候选池 16 + ceil((n−16)/2) 张。16-shot 指参与适配的图像数，选图还使用了候选图的类别信息。30 轮编号对应种子 2062–2091。聚类与分类头优化固定 2027。每个原图的 20 个增强视图复用，查询图使用整图特征。

## 数组

用 numpy.load(..., allow_pickle=False) 打开文件。行顺序在同一数据集的不同设置间一致。y 是查询真值，g 将病害类编号映射到作物编号，均从 0 开始。

- wild.npz、doc.npz 对应测试集。zs、lp、tip 依次表示 ZS-LP、LP++、Tip-Adapter 的聚类选图结果，后缀 _random 为随机选图，_crop 为聚类加作物校正。预测形状为 [30, 查询图数]。
- validation.npz 是 PlantWild v2 验证集的四种选图预测。controls.npz 保存同一验证集上 HiE、HiE05、ours 的预测和 centroid、kcenter 支持图索引。
- *_plan.npz 保存 train_ids、train_y、pool、random、kmeans 和匹配对照 pairs、matched、各模型的 _matched 预测。索引只在本数据集内部使用。匹配对照按 10 个三轮组各取三对，逐类匹配支持图交集大小，对组内差值取平均后用 10 组估计区间。

## 指标

Macro Top-1 先在类内求正确率再平均。对错翻转率统计 435 个无序轮次对中同一查询图恰有一次正确的比例。错误一致性 κ 对每对轮次的二元正误结果扣除机会一致性，然后取均值。持续错误指 30 轮均错。轮次对共享轮次，不能当成 435 次独立实验。

C 表示病害正确，W 表示作物正确但病害错误，X 表示作物错误。CW 和 CX 分别是同作物与跨作物对错翻转。部分纠错指 WX 或 XX 变成 CW，此处的两轮均错与 30 轮持续错误有不同的统计范围。single.csv 按图像和轮次计数，persistent.csv 按图像计数，transitions.csv 按图像和轮次对计数。

## 可选单轮训练

另建环境并安装 requirements-features.txt（本地测试为 CPU 版 torch）。运行 python run_features.py features/input.npz outputs/predictions.npz。输入由使用者提供，按以下键存放未归一化的冻结 CLIP ViT-B/16 特征，顺序需与支持图、查询图和类别顺序对齐。

- views [16C,20,512]，text [C,512]，query [N,512] 为 float32。C 是病害类别数，N 是查询图数。
- y [16C] 此处是支持图病害编号，g [C] 为作物编号，均为连续整数。log_scale 为 CLIP 取指数之前的标量。
- src/adaptation.py 中 representatives 接收单类候选图按 ID 升序排列的整图特征，返回 16 个行号。run_features.py 直接读取已选支持图特征。
- 训练使用 ZS-LP 病害头和作物头，并计算 LP++ 与 Tip-Adapter 对照。Tip 的权重 1024、相似度系数 45 在 PlantWild v2 验证集选取，沿用至 PlantDoc。对每个分类器输出 raw、HiE、HiE05、crop 四种预测。若 q 为病害概率，Q 为按作物求和的概率，r 为作物头概率，四种排序分数依次为 q、qr、q√r、q√(r/Q)。

单轮核验使用 PlantWild v2 第 2062 轮的原始特征缓存。101 类聚类选择与记录一致，三种分类器的 raw 与 crop 预测各 2121 张，均与归档结果一致。其他轮次和 PlantDoc 复核使用保存的预测。

## 从原始数据定位实验图像

使用上表链接中的 PlantWild v2 扩展版和 PlantDoc 分类版。解压后，前者以各类别文件夹的上一级为根目录，后者以包含 train 和 test 的文件夹为根目录。原图留在本地即可。按相对路径读取，不要解码文件名中的 %20，也不要根据文件名重新排序或按相同比例重新抽样。

|文件|用途|
|---|---|
|[wild_splits.csv](../data/wild_splits.csv)|PlantWild v2 每张入选图像的路径、类别与划分|
|[doc_splits.csv](../data/doc_splits.csv)|PlantDoc 每张入选图像的路径、类别与划分|
|[class_counts.csv](../data/class_counts.csv)|128 个数据集内类别的原始类别名、作物映射和分区数量。PlantDoc 验证列留空|
|[excluded_images.csv](../data/excluded_images.csv)|两套数据中被剔除的 811 条记录及原因|

### PlantWild v2

原始 115 类共 11,488 张图。以解码后的像素检查完全重复。同标签重复组按路径字典序保留首张，排除 269 张（same_class_exact_noncanonical）。跨标签完全重复组全部排除，共 260 张（cross_class_exact_duplicate_group）。余下 10,959 张，再排除清洗后不足 30 张的 14 类，共 249 张（class_below_30）。没有系统剔除像素不同的近似图像。

将保留的 101 类按类分别划分。每类按原路径排序后，用种子 2027 和类名派生独立随机种子打乱。按 60%、20%、20% 分配，先向下取整，再按小数余量从大到小补齐，并列时依次优先 train、val、test。最终 10,710 张。可按下列逻辑复查类内顺序，实际成员以清单为准。

```python
import hashlib, random
key = f"course_tail_81_20_v1\0{2027}\0{class_name}".encode("utf-8")
seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
paths = sorted(relative_paths_for_one_class)
random.Random(seed).shuffle(paths)
```

### PlantDoc

本地分类版初审记录共 2,572 张。按像素查重后，排除 5 张重复图（exclude_exact_duplicate）及 24 张标签冲突图（exclude_label_conflict）。初审保留 2,543 张。另排除一对跨训练与测试集的同源玉米图，两个标签不同（source_conflict）。Tomato two spotted spider mites leaf 仅有两张训练图且无测试图，无法满足每类 16 张支持图及测试要求，移除该类（ineligible_class）。剩余 2,539 张保持原 train/test 归属。上述同源冲突是单独确认的个案，未作全面近重复筛查。

### 数值索引对齐

- 在各自数据集内，image_id 对应 *_plan.npz 中的训练索引值，不能直接当作 CSV 行号。PlantWild v2 保留原编号，存在空缺。class_id 对应病害或健康类，crop_id 对应 g[class_id]。
- split 为 train 的行不参与查询，query_index 留空。对 val 或 test 单独按 query_index 从 0 递增排列，即对应 validation.npz 或各自测试 NPZ 的 y 和预测矩阵的列。训练集合只用于构建候选池，具体每轮入选图见计划数组。
- 例如，若要查 PlantWild v2 第一轮聚类支持图，可在仓库根目录运行以下代码。

```python
import csv
import numpy as np
from pathlib import Path
with open("data/wild_splits.csv", encoding="utf-8-sig", newline="") as f:
    rows = {int(x["image_id"]): x for x in csv.DictReader(f)}
with np.load("data/wild_plan.npz", allow_pickle=False) as plan:
    support = [rows[int(i)] for i in plan["kmeans"][0]]
assert len(support) == 1616 and all(x["split"] == "train" for x in support)
print(support[0]["relative_path"])
```

## 重新执行划分与适配

replay.py 从已清洗的图像清单读取相对路径、类别和编号。它独立重算 PlantWild v2 的 train/val/test，从 PlantDoc 路径恢复原分区，再与 CSV 中的 split 比较。每轮使用 NumPy SeedSequence(seed).spawn(2) 分开生成候选池与随机支持图。训练图按 image_id 升序排列，逐类无放回抽取。聚类从每簇选择距离中心最近的真实图像。PlantWild v2 对每类选择结果按固定的 2027 随机序排列，PlantDoc 保留选图记录中的顺序，在适配前按编号升序排列。

清单已经应用去重和人工同源冲突处理。--root 检查保留图片的路径，不解码像素或重新判断标签。excluded_images.csv 用于复查剔除项。--save 会覆盖 outputs 中同名的 replay 文件，原始清单不变。

### 多轮训练的外部特征库

run_experiment.py 的第二个参数指向以下 NPY 文件所在目录。T 是训练图数，N 是测试图数，C 是类别数。全部图像和文本特征为 CLIP ViT-B/16 未归一化的 float32 输出。

|文件|顺序与内容|
|---|---|
|train_ids.npy、query_ids.npy|训练图 image_id 升序，测试图 image_id 按 query_index 排列。程序核验顺序。|
|whole.npy|[T,512] 训练原图整图特征，供类内聚类使用|
|views.npy|[T,20,512] 同一批训练图的 20 个增强特征，按原实验视图顺序缓存|
|text.npy|[C,512] 按 class_id 排列的类别提示特征|
|query.npy|[N,512] 测试整图特征|
|log_scale.npy|CLIP 的 logit_scale 标量，尚未取指数|

例：python run_experiment.py doc features/doc outputs/doc_30.npz --rounds 30

训练从第 2062 轮起，分别使用随机和 K-means 支持集。选图若不同于归档会停止并提示差异。选图一致后，程序用三种分类器输出 raw、HiE、HiE05、crop 的类别编号，形状为 [轮数,N]。只对原归档拥有的设置逐项报告预测差异。新文件不会替换 data 中的论文记录。reproduce.py 始终复核归档结果。此入口不含从原图生成特征、重训重叠匹配对照或重新搜索超参数。

## 从原图到测试预测

在仓库根目录运行。以 PlantDoc 为例，将图片根目录和权重目录换成本机路径。PlantWild v2 把 doc 换成 wild，原图目录直接指向包含类别子目录的 plantwild_v2。先安装 requirements-features.txt。使用 [OpenAI CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16/tree/57c216476eefef5ab752ec549e440a49ae4ae5f3) 同一版本的 pytorch_model.bin、vocab.json 和 merges.txt，三者置于同一目录。脚本会校验模型文件的 SHA-256，不联网下载。

```sh
python -m pip install -r requirements-features.txt
python audit_images.py doc "PATH_TO_IMAGES"
python extract_features.py doc "PATH_TO_IMAGES" "PATH_TO_WEIGHTS" features/doc
python run_experiment.py doc features/doc outputs/doc_first.npz --rounds 1
python matching.py
python run_experiment.py doc features/doc outputs/doc_pair.npz --matched --rounds 1
```

1. audit_images.py 按已保留与剔除两张清单的并集逐张解码，应用 EXIF 方向，转 RGB，比较宽、高和像素的 SHA-256。仅审核论文记录的版本，不扫描新增文件。PlantDoc 同标签重复按相对路径保留首张，test 在 train 之前。两张人工确认的同源冲突图从剔除清单读取，无法由像素去重自动识别。用 --output audit.csv 可将重新判定的全部记录另存。replay.py 的 --root 只检查路径。
2. extract_features.py 生成测试实验所需的训练整图、20 视图、测试整图、文本和温度数组。训练视图按原图编号独立确定种子，使用随机裁剪缩放和水平翻转。类别文本固定为 a photo of a plant disease called 加小写类别名。图像短边缩放到 224，再居中裁剪。支持 --device cpu 与 --device cuda。可用相同命令继续未完成的提取，原图、模型或环境变化后请换空目录。该入口针对这两套英语类名，不含验证集调参。
3. 默认重新聚类并严格核对原支持图。设备、解码或浮点计算差异可能造成特征和选图变化。若只想检验固定支持图下的适配，可给普通训练命令加 --archived-supports，直接读取原聚类编号。该模式不验证重新聚类。新训练输出不会覆盖归档，预测差异会逐项打印。需使用新的输出文件名。
4. matching.py 只需 NumPy。按固定种子 20261217 将 30 轮分成 10 个三元组，组内两两配对。对每类从两轮候选池中联合随机抽样，使两组 16 张支持图的交集数量等于该对原始聚类支持集的交集数量。枚举共享候选中分别仅分给左侧、右侧的数量，按可行组合数加权抽取，再抽取具体图片。生成后逐项核对原配对编号与全部支持图。--matched 从该控制组重新训练并保存三个病害分类器未经校正的预测，--rounds 表示配对数。普通模式的 --rounds 表示轮数。完整实验各取 30。
5. reproduce.py 仍只从随仓库附带的归档预测计算论文结果。重训的 NPZ 供独立核验，不能将单轮预测解释成论文中的 30 轮统计。
