# miniMVI v0.2.0：Linux 服务器测试

在解压后的源码根目录（与 `pyproject.toml` 同级）执行。推荐在有可见 NVIDIA GPU 的计算节点运行，先确认 GPU 空闲或已分配给自己。集群指定了 GPU 时保留调度器的 CUDA_VISIBLE_DEVICES 设置。

## 1. 创建独立环境

```bash
nvidia-smi
mamba env list
mamba env create -f environment.yml
mamba activate miniMVI
export PYTHONNOUSERSITE=1
python -m pip install --no-index --no-build-isolation --no-deps -e .
python -c "from importlib.metadata import version; import minimvi; print(version('miniMVI'), minimvi.__file__)"
minimvi --help
```

已有同名环境时不要覆盖。已按本文件安装过则从激活开始。YAML 针对 Linux x86_64，使用 conda-forge 的 CUDA 版 PyTorch。环境解析和下载需要可用的 Conda 软件源，后面的本地安装不访问 PyPI。它是安装配置，不是你旧环境的逐包锁定副本。可在成功安装后记录实际包版本：

```bash
conda list --explicit -n miniMVI > miniMVI-linux-64-explicit.txt
```

## 2. 测试环境和示例

```bash
CUDA_VISIBLE_DEVICES=0 python -u server_test.py --device cuda
```

只有最后出现 `[PASS]` 才算完整通过。脚本检查稀疏传播及其梯度，运行单元测试，生成四层次可识别性总表和两张热图（PNG 和 PDF），再用合成输入训练、聚类并验证输出。每次创建独立的 `results/server_tests/cuda_*/DemoMouse/`。预期 144 个细胞、4 种类型、6 个类型对、3 个正权重之和为 3、144 × 12 的超边索引、144 × 32 的隐表示及 5 行聚类结果。示例分数不能代替独立生物数据验证。

若只想排查 GPU 与包依赖问题，可对照运行 `python -u server_test.py --device cpu`。这不会验证 CUDA。若 CUDA 版软件包无法解析，先确认显卡驱动和 Mamba 可用源，不要把 CPU 测试当成 GPU 已通过。

## 3. 在已有小鼠输入上运行

以下使用 Bash。从头计算时将 `mouse` 改成服务器的小鼠分析目录。若更换终端，重新激活环境并定义变量。

```bash
mouse=/path/to/mouse/analysis
sample=P14_SC_M5_HPC
out="$PWD/results/mouse_server_v020"
args=(--config examples/mouse_paper.json
      --input-root "$mouse/mouse_joint_transcriptome/07_single_cell_quantification_splisoquant_exon"
      --meta-root "$mouse/meta"
      --output-dir "$out")

# 单独验证原始 gene 表达的可识别性；不启动三视图训练
minimvi identifiability "${args[@]}" --samples "$sample" --view gene \
  --min-cells-per-type 30 --formats png,pdf
head -n 4 "$out/$sample/identifiability_gene/identifiability.tsv"

# 单样本三视图整合，使用示例配置的论文参数
nohup env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  minimvi run "${args[@]}" --samples "$sample" > mouse_one.log 2>&1 &
tail -f mouse_one.log
```

确认任务完成后查看 `$out/$sample/weights/weights.tsv`、`$out/$sample/train/encoder_latent_all.npy` 和 `$out/$sample/evaluate/clustering_metrics.tsv`。前一条可识别性命令只匹配 gene 和注释，整合则取三个视图的 barcode 交集，两者并非前后依赖。

确认单样本任务退出后，去掉 `--samples` 即按目录逐样本运行全部三视图整合。同配置、同路径且输入状态不变时复用已完成阶段。不要同时向相同样本的同一目录提交两个任务。

```bash
nohup env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  minimvi run "${args[@]}" > mouse_all.log 2>&1 &
tail -f mouse_all.log
```

如需对全部样本计算可识别性，单独调用 `minimvi identifiability "${args[@]}" --view gene --min-cells-per-type 30 --formats png,pdf`。不指定 `--formats` 时只输出 PNG。
