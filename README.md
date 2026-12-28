# Do More Stable Predictions Mean Better Recognition?

**Support Set Selection and Error Transitions in Few-Shot Plant Disease Recognition** · R5 课程论文复核包

同一张病叶在 30 轮中始终判错和始终判对，对错翻转率都为零。这里用逐图预测复核平均准确率、对错翻转、错误一致性和持续错误，追踪作物校正前后哪些图被纠正、哪些图仍然判错。

## 快速复核

使用 Python 3.12，在项目根目录运行以下命令。安装 NumPy 后即可离线执行，无需 GPU、图像、模型权重或原项目。

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

程序检查候选池、每类 16 张原图、匹配组的逐类交集，然后生成 outputs/ 下的 9 个 CSV，与 expected/ 中的参考数值逐项比较。应看到 9 行 PASS。重复运行会覆盖 outputs/ 中的同名文件。请保留 Python 的断言检查。

|论文内容|复核结果|
|---|---|
|图 1，准确率接近的轮次对|close_pairs.csv|
|表 II、IV，跨分类器结果和选图对照|aggregates.csv|
|表 III，逐类匹配重叠数量|matched.csv、overlap.csv|
|表 V，PlantWild v2 验证集校正规则|calibration.csv|
|表 VI，配对效应及区间|effects.csv|
|错误转移与持续错误|transitions.csv、persistent.csv、single.csv|

例如在 PlantWild v2 测试集上，ZS-LP 随机选图、聚类选图、聚类加校正的 Macro Top-1 分别为 63.03%、63.70%、64.48%。相应的 30 轮持续错误图像数为 149、186、193。两类指标需要一起理解。

## 范围与文件

- data/ 保存数据集相对路径、数值索引、标签和预测。expected/ 保存参考统计。src/metrics.py 计算指标，reproduce.py 检查协议和对照。
- [实验说明与数据字典](docs/protocol.md) 给出数据来源、统计单位、符号和可选的单轮训练入口。
- 入口从保存的预测复算论文统计。原图审计与特征提取需要另备图像及本地权重，可由脚本生成训练所需缓存。此包不包含图像、文本提示缓存、模型权重或本机绝对路径。
- 引用方法和数据请参见[参考文献](docs/references.tex)。各数据集和第三方实现沿用各自使用条件。

## 数据划分清单

- [PlantWild v2](data/wild_splits.csv) 共 10,710 张，训练 6,426 张、验证 2,163 张、测试 2,121 张。
- [PlantDoc](data/doc_splits.csv) 共 2,539 张，训练 2,313 张、测试 226 张，沿用官方分区。
- [逐类数量和作物映射](data/class_counts.csv) · [剔除记录](data/excluded_images.csv) · [清洗规则及索引使用示例](docs/protocol.md)

按清单中的 relative_path 定位自行下载的图像。无需下载原图即可运行统计复核。

## 划分与实验代码

|命令|输入与作用|
|---|---|
| `python replay.py` | 使用清洗后清单重新计算两个数据集的划分、30 轮候选池和随机支持集，逐项比较原记录。只需要 NumPy。 |
| `python replay.py --dataset wild --root "路径" --save` | 附加核对原图是否存在，并把复算文件写入 outputs。PlantDoc 使用 doc。 |
| `python replay.py --dataset doc --whole features/doc/whole.npy` | 额外用冻结的 CLIP 整图特征重新聚类并核对 30 轮的支持图及顺序。 |
| `python run_experiment.py wild features/wild outputs/wild_1.npz --rounds 1` | 从特征库重新选图、训练并推理，打印与归档测试预测的差异。可设为 30 轮。 |

后两项需安装 requirements-features.txt 并自行准备特征。详见[文件格式和复现范围](docs/protocol.md)。原始照片、预训练模型和特征库均不随仓库分发。

## 原始图像审计、特征提取与重叠对照

- audit_images.py 重新检查清单中的全部原图，核对去重、人工排除项及划分。
- extract_features.py 与 src/encoder.py 从本地 CLIP 权重和图片生成特征库，支持中断后续跑。
- python matching.py 使用 NumPy 重建两套数据的重叠匹配对照。run_experiment.py --matched 可用外部特征重训。
- [完整命令与复现边界](docs/protocol.md#从原图到测试预测)。本仓库不分发原始数据和模型。
