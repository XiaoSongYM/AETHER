# AETHER：AlphaEarth–POI 增强表示学习

中文 | [English](README.en-US.md)

AETHER 是一个轻量的多模态对齐框架，通过对比学习将 **AlphaEarth（AE）嵌入** 与 **由 POI 推导的城市语义** 对齐。
对齐后的表示可同时支持 **城市下游任务** 与 **以自然语言为条件的空间检索**。

<p align="center">
  <img src="figures/Illustration.png" width="900">
</p>

论文：
- https://arxiv.org/abs/2510.09894
- https://www.researchgate.net/publication/396458142

AlphaEarth 嵌入由 DeepMind 提出：
https://deepmind.google/blog/alphaearth-foundations-helps-map-our-planet-in-unprecedented-detail/

## 仓库结构

```
aether/            模型（AE 投影器、文本头）与数据工具
train.py           预训练
infer.py           由 AlphaEarth 栅格生成 AETHER 嵌入栅格
downstream/        LUC、SDM、LUD 与 GDP 评测（随机划分或地理分块划分）
retrieval/         定量组合式检索与相似度地图
tools/             用于密度对照实验的 POI 密度栅格
configs/           论文中使用的预训练与下游任务配置
data/              下游任务标签与检索目标
```

## 安装

```bash
conda create -n aether python=3.11
conda activate aether
pip install -r requirements.txt
```

所有命令均在仓库根目录下执行。

## 数据

**已随仓库包含在 `data/` 中**

| 文件 | 内容 | 来源与许可 |
|---|---|---|
| `downstream/ld_sdm_lsoa.geojson` | 4,994 个伦敦 LSOA 的 NS-SeC 类别占比 | ONS 2021 年人口普查，Open Government Licence |
| `downstream/sg_lud_h3.geojson` | 7,282 个 H3 分辨率 9 格网的土地利用构成 | URA Master Plan 2019，Singapore Open Data Licence |
| `downstream/sg_gdp_2020_3414.tif` | 2020 年 GDP 总量（PPP），v3 格网第 7 波段，EPSG:3414 | Kummu et al. (2025)，CC BY 4.0 |
| `retrieval/queries.json`、`retrieval/query_embeddings_*.npy` | 12 条检索查询（完整版、CQ、SQ）及其缓存的 `text-embedding-3-large` 向量 | 本工作 |
| `retrieval/london_overture_targets.csv` | 伦敦 AE 格网上每条查询对应的类别匹配 Overture POI，并标注是否为目标 | Overture Maps 2024-12-18.0，CDLA-Permissive-2.0 |

**训练好的 AETHER 嵌入**

论文中使用的 AETHER 嵌入栅格（128 波段、10 m、2024 年）可在 [Google Drive](https://drive.google.com/drive/folders/1_aMlFubQ9DXoe7vT7_NN1aYHS1mxjp_b?usp=sharing) 下载：

| 文件 | 大小 |
|---|---|
| `London_Embedding_AETHER_t3l.tif` | 23 GB |
| `Singapore_Embedding_AETHER_t3l.tif` | 12.8 GB |
| `sg_poi.gpkg` | 77 MB |

将这两个栅格分别放到 `data/embeddings/London_AETHER.tif` 和 `data/embeddings/Singapore_AETHER.tif`，即可在无需预训练的情况下运行下游任务。`sg_poi.gpkg` 包含用于对齐的 411,819 个新加坡 POI（Foursquare OS Places，Apache 2.0）及其文本描述，请放到 `data/poi/sg_poi.gpkg`。

**训练好的检查点**

`checkpoints/aether_london.pth` 与 `checkpoints/aether_singapore.pth` 是论文所用的最终轮模型，包含 AE 投影器和文本头。

**需另行获取的数据**

- *AlphaEarth 嵌入。* 在 Google Earth Engine 中导出 `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` 的 2024 年年度图层，每个城市导出为一个 64 波段 GeoTIFF，放到 `data/AE/{London,Singapore}_Embedding_2024AEF.tif`。
- *需授权数据。* 伦敦 OS/PointX POI 与伦敦 LUC 点（由 NLUD 派生）不可再分发。具备相应许可证的用户可向作者申请获取。

POI 文件必须包含点几何，以及按以下模板构造的 `description` 字段：
`A place of [subcategory], a type of [category], named [name].`

## 1. 预训练

```bash
python train.py --cfg configs/pretrain_london.yaml
python train.py --cfg configs/pretrain_singapore.yaml
```

POI 文本使用 OpenAI `text-embedding-3-large`（384 维）编码，因此必须设置 `OPENAI_API_KEY`。文本嵌入与 AE 窗口特征缓存在 `cache/` 下。检查点写入 `outputs/<run>_<config hash>/ckpts/`（每个 epoch 结束后保存为 `last.pth`），论文使用的是最后一轮的模型。

任意设置都可以在命令行中覆盖，消融实验与敏感性分析即由此实现：

```bash
python train.py --cfg configs/pretrain_london.yaml model.lambda=0.0            # 去掉 AE-AE 一致性
python train.py --cfg configs/pretrain_london.yaml model.ae_type=AEProjLinear  # 也可选 AEProj4Layer、AEProjTransformer3
python train.py --cfg configs/pretrain_london.yaml model.out_dim=64            # AETHER-d64
python train.py --cfg configs/pretrain_london.yaml text.backend=hf             # 使用 SentenceTransformer all-MiniLM-L6-v2
```

## 2. 推理

```bash
python infer.py --ae_tif data/AE/London_Embedding_2024AEF.tif \
    --ckpt checkpoints/aether_london.pth --out data/embeddings/London_AETHER.tif
```

`--mode window9` 会在投影前对每个波段在掩膜后的 9×9 基础窗口内取平均（推理池化对照）。缺失的 AE 值置为零，并在投影前对每个像素做 L2 归一化，因此无数据的像素会得到常量嵌入而非 nodata。投影器类型从检查点中读取，所以用 `model.ae_type=AEProjLinear`、`AEProj4Layer` 或 `AEProjTransformer3` 训练的模型均可用相同方式运行。

## 3. 下游任务

```bash
python -m downstream.run --cfg configs/downstream/ld_luc.yaml
python -m downstream.run --cfg configs/downstream/ld_sdm.yaml
python -m downstream.run --cfg configs/downstream/sg_lud.yaml
python -m downstream.run --cfg configs/downstream/sg_gdp.yaml
```

每次运行在 72/8/20 的划分上训练一个两层 MLP（128 个隐藏单元），对五个随机种子 {42, 24, 7, 0, 100} 各运行一次，并将单种子与平均后的指标写入 `outputs/downstream/`。GDP 目标用训练集统计量做 z-score 标准化，R²、MAE 与 RMSE 在原始尺度上报告（MAE 与 RMSE 单位为十亿 2017 年国际元）。`configs/downstream/sg_gdp_log.yaml` 改为在 log(1 + GDP) 上训练，并在标准化后的对数空间中报告指标。

| 选项 | 用途 |
|---|---|
| `--split block` | 10×10 地理分块划分 |
| `--emb <tif>` | 评测另一个嵌入栅格，例如 AlphaEarth 栅格 |
| `--add-density <tif>` | 拼接一个 POI 密度栅格（密度对照） |
| `--seeds 42 24` | 只运行部分随机种子 |
| `key=value` | 覆盖任意配置项，例如 `features.buffer_m=100`。带覆盖项或使用非默认种子的运行会保存到单独的文件夹 |

把密度栅格本身传给 `--emb` 即可得到仅密度对照。密度栅格的构建方式：

```bash
python tools/make_density_raster.py --poi <poi file> \
    --ref data/AE/Singapore_Embedding_2024AEF.tif --out data/density/Singapore_POI_density.tif
```

## 4. 检索

在伦敦进行定量组合式检索，同时使用完整查询以及 CQ（去除空间子句）和 SQ（替换空间子句）两种对照：

```bash
python -m retrieval.evaluate --ae_tif data/AE/London_Embedding_2024AEF.tif \
    --ckpt checkpoints/aether_london.pth --out outputs/retrieval
```

脚本对每条查询在大伦敦范围内（`data/retrieval/london_mask.tif`）的 25,586,949 个像素进行排序，同分时按像素索引确定次序，并以 11×11 像素的命中窗口报告 K ∈ {100, 1000, 10000} 时的 Recall@K 与类别条件空间精度（SP）。此外还报告随机水平 SP0，即满足空间条件的类别匹配候选所占比例。Mean SP 对具有有效 SP 的查询取平均。查询向量从 `data/retrieval` 读取，因此无需调用 API。

任意查询的相似度地图（需要 `OPENAI_API_KEY`）：

```bash
python -m retrieval.similarity_map --ae_tif data/AE/London_Embedding_2024AEF.tif \
    --ckpt checkpoints/aether_london.pth \
    --query "Green Park and Natural Reserve" --out outputs/maps/london_green_park.tif
```

## 引用

如在研究中使用 AETHER，请引用：

    @article{liu2025beyond,
    title   = {Beyond AlphaEarth: Toward Human-Centered Geospatial Foundation Models via POI-Guided Contrastive Learning},
    author  = {Liu, Junyuan and Qin, Quan and Dong, Guangsheng and Wang, Xinglei and Feng, Jiazhuang and Zeng, Zichao and Cheng, Tao},
    journal = {arXiv preprint arXiv:2510.09894},
    year    = {2025},
    url     = {https://arxiv.org/abs/2510.09894}
    }

## 许可

代码以 MIT 许可证发布。随附的数据与检查点沿用上文所列各来源的许可证。
