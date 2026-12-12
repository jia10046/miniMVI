# miniMVI：从三个表达矩阵开始

**运行单位是单个样本。** 每个样本提供 gene、exon、isoform 三个原始计数矩阵及 barcode 对应的 celltype。三个视图不必按相同顺序存储。每份矩阵按“特征 × 细胞”放在 `SC_output/{gene,exon,isoform}/`，配套提供无表头的 `features.tsv` 和 `barcodes.tsv`。注释是带表头的 `<样本名>_meta.csv`，第一列为 barcode，默认细胞类型列名为 `Subtype`。不运行上游定量或细胞注释。

## 先验证安装

在解压后含 `pyproject.toml` 的目录运行：

```bash
python -m pip install -e ".[train]"
minimvi run --config examples/demo.json
```

自带三个**合成**矩阵，用于验证输入、运行和输出，不是论文数据。完整环境说明见 [README](README.md)。若只计算原始表达的可识别性，只需 `python -m pip install -e .`。

## 在服务器跑真实的小鼠样本

```bash
# 在 miniMVI 源码目录运行，先用一个样本检查输入
cfg=examples/mouse_paper.json
mouse=/path/to/mouse/analysis  # 改为保存本地小鼠数据的分析目录
args=(--config "$cfg"
      --input-root "$mouse/mouse_joint_transcriptome/07_single_cell_quantification_splisoquant_exon"
      --meta-root "$mouse/meta"
      --output-dir "$PWD/results/mouse_paper")
minimvi run "${args[@]}" --samples P14_SC_M5_HPC

# 确认后跑全部样本；已完成且配置相同的阶段会复用
nohup minimvi run "${args[@]}" > mouse_paper.log 2>&1 &
tail -f mouse_paper.log
```

流程：取细胞交集 → 依据注释与 QC 确定全细胞队列、每视图筛选 2000 个 HVG → 计算三个重构权重 → 用 Poisson 残差构建共享 KNN 超图 → 无监督重构与一致性训练 → 最终 32 维隐空间聚类。**残差只用于构图**；编码器与重构目标使用归一化后的 log1p 表达。超图 K=12 含中心细胞；K-means 的簇数默认来自保留的细胞类型数，它们不是同一参数。预处理不是预训练。各参数见 [参数表](README.md#configuration-reference)。

## 独立计算可识别性（图 2d、2e）

本命令一次分析一个样本的一份表达矩阵或一个类型模板矩阵 B。不需要其他视图、训练、聚类或隐空间，也不做 HVG 筛选。只使用这项功能时安装基础包即可：`python -m pip install -e .`。

### 输入方式一：表达矩阵与细胞类型

```bash
minimvi identifiability \
  --matrix examples/mouse_demo/matrices/DemoMouse/SC_output/gene \
  --meta examples/mouse_demo/meta/DemoMouse_meta.csv \
  --label-column Subtype \
  --output-dir results/demo_gene
```

- `--matrix` 指向一个含 `matrix.mtx`、`features.tsv`、`barcodes.tsv` 的目录，或一个 CSV/TSV 文件。矩阵必须是**特征 × 细胞**，数值非负且有限，默认输入原始计数。大矩阵建议用 MTX 目录。
- `--meta` 是注释 CSV/TSV，第一列为唯一 barcode，细胞类型列默认 `Subtype`。使用 `--label-column celltype` 可改列名。按 barcode 精确匹配，不依赖行顺序。未匹配或标签为空的细胞不纳入；`Unknown` 是有效类型。特征 ID 和细胞 ID 均须唯一。支持 gzip 压缩文件。

普通 CSV 示例（矩阵在前，注释在后）：

```csv
feature,cell_1,cell_2,cell_3
GeneA,4,2,0
GeneB,0,1,8
```

```csv
barcode,Subtype
cell_3,T cell
cell_1,B cell
cell_2,B cell
```

每个类型默认至少 1 个细胞、最低比例为 0，至少保留两种类型。设置 `--min-cells-per-type 10 --min-type-fraction 0.01` 可要求各类型同时达到 10 个细胞和 1%；分母是匹配到非空标签的全部细胞数。数据集专用的注释映射与置信度筛选需事先完成。

按细胞类型**先对每个特征求算术平均，再对类型均值列归一化至总量 10,000 并取 log1p**。这是表达矩阵入口的默认 `--normalization log1p`，并非先逐细胞归一化。若仅对原始类型均值计算指标，使用 `--normalization none`。

### 输入方式二：已有矩阵 B

```bash
minimvi identifiability --templates results/demo_gene/templates.tsv \
  --output-dir results/from_templates --formats png,pdf
```

`--templates` 接收带表头的**特征 × 细胞类型** CSV/TSV，首列为特征 ID，其他列名为类型名。直接读入 B，无需注释，默认不再次变换。如果传入的是未归一化的均值矩阵，且需要图 2 同样的归一化，显式指定 `--normalization log1p`。

### 已有小鼠配置时，批量处理单个视图

```bash
# 复用前面定义的 args；去掉 --samples 和样本名可处理配置中的全部样本
minimvi identifiability "${args[@]}" --view gene --samples P14_SC_M5_HPC
```

`--config` 模式只复用路径、样本和标签列。每个样本只读指定视图（默认 gene，可改 exon 或 isoform），不取三视图交集，不继承训练的细胞过滤阈值。输出在 `输出目录/<样本>/identifiability_<视图>/`。直接传入 `--matrix` 或 `--templates` 时则直接写入指定的新目录。输入与设置一致会复用已完成结果，改变参数时请换新目录。

### 输出：一张指标总表，两张图

打开 **`identifiability.tsv`**，按 `level` 和 `metric` 筛选，数值看 `value`。一行表示一个数值。空白字段表示该行不适用，数值列的 NA 表示未定义。

| level | metric | 读法 |
|---|---|---|
| `global` 整体 | I_min、I_cond、I_gm | 最小奇异值、条件数、奇异值几何平均。按完整类型空间计算，数值秩不足时分别为 0、inf、0。 |
| `directional` 方向 | singular_value、loading、weakest_share | direction 按 SV1 至 SVK 排列。loading 是带符号的右奇异向量分量。is_weakest 标记最弱方向，weakest_share 是该类型在所有并列最弱方向上的载荷平方和。 |
| `pairwise` 成对 | H、H_squared | 每对类型两行。H 越小，表达分布越相似。每个正总量的 B 列先对特征加 1e−12 并归一化为概率分布；两个分布的平方根向量之间的欧氏距离除以 √2 得 H。 |
| `single_type` 单类型 | I_type、residual_norm、column_norm | 将该类模板投影到其余模板张成的空间。残差范数除以自身范数得到 I_type，越大说明独立信息越多。零列的 I_type 和相关距离记为 NA。 |

`celltype` 和 `celltype_b` 标识类型或类型对，`n_cells`、`n_cells_b` 为对应细胞数；总体行的 n_cells 是纳入细胞总数。直接输入模板时不推断细胞数。

其他文件：`templates.tsv` 是真正用于计算的 B，可直接复用；`cells.csv` 只在输入细胞时生成，记录实际纳入的 barcode 和标签；`settings.json` 记录过滤统计、输入维度、秩及参数；`manifest.json` 用于判断能否复用。

- `fig2d_loadings.png`：行是细胞类型，列是奇异方向，颜色表示载荷绝对值，上方是对应奇异值。
- `fig2e_hellinger.png`：只画下三角的 H，不画 H²。颜色范围按本样本有效距离的最小值和最大值自适应，不含对角线。全部距离相同则稍微扩展色标；全部无效则标 NA，不放色标。两图均无红框。

默认 `figures_png/` 只输出 300 dpi PNG；`--formats png,pdf` 在 `figures_png_pdf/` 输出 PNG 和可编辑矢量 PDF，字体 8 pt。加 `--no-plots` 仅计算数值。已有总表时，只需其所在目录即可重绘：

```bash
minimvi plot --tables results/demo_gene --formats png,pdf
```

旧版表没有方向载荷，需从表达矩阵或模板 B 重新计算。聚类评估仍用 `minimvi evaluate`，其 ARI、NMI、AMI、Completeness、FMI 写入 `evaluate/clustering_metrics.tsv`，与可识别性总表无关。
