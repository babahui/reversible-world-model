# S6｜双向多模态 ODE：Channel Concat 与 Token Separation

目标：在同样的 200 万个 RGB / Depth / Normal 配对场景上比较两种融合方式。A、B 从同一份 SD3.5 Medium 预训练模型独立开始，分别训练一套共享速度场。每套模型通过三条边覆盖六个方向。先在验证集比较两组 5k 步结果，再跑满 46,875 步，最后对留出的 CC12M 和 NYUv2 测试集各评测一次。

- 配置：[A](configs/S6-A.json) / [B](configs/S6-B.json)。[研究设计和结果解释](docs/protocol.md)。
- 入口：`bash scripts/s6.sh`；完整代码在 `s6/`。以下命令均在项目根目录执行。使用 ZIP 时解压即可，不依赖原来的服务器或 S3 目录。
- 此仓库不含权重或数据。历史参考结果在 [S3 小样本基准](docs/S3-reference.md)，不是 S6 的成绩。

## 1. 新服务器：4 张 H100

Linux，Python 3.11，支持 CUDA 12.8 的驱动，单机可见 4 张卡。建议 80 GB/卡，主机内存 128 GB 或以上。新下载 MODUS-CC12M 的 1,471 个原始分片约 2.72 TB；另计训练随机访问包、模型、断点和报告。建议预留至少 4 TB 总盘，实测以分片和压缩率为准；训练包放本地 NVMe。已有全库可直接指定路径。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
export S6_ROOT=/data/s6
export CUDA_VISIBLE_DEVICES=0,1,2,3
mkdir -p "$S6_ROOT"
python -m unittest discover -s tests
bash scripts/s6.sh smoke
```

每个新终端都要重新激活环境并设置 `S6_ROOT`。smoke 使用小型随机 SD3 Transformer、合成输入，不下载模型；两种结构均应输出 OK，包含优化器更新、EMA 导出、断点恢复、六向求解。若失败，先排查 CUDA / NCCL，不要启动正式训练。

## 2. 预训练模型与原始数据

先用自己的 Hugging Face 账号获得 [SD3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) 访问权限。首次运行要联网下载 SD3.5、[Depth Anything V2 Base](https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf) 和 LPIPS 的 AlexNet。后两者只评测，不参与训练损失。

```bash
hf auth login
bash scripts/s6.sh models
```

已有权重时，可改用 `export S6_SD=/path/to/sd35` 和 `export S6_DAV=/path/to/dav2`。SD 根目录需含 diffusers 版 transformer、vae、text_encoder、text_encoder_2、text_encoder_3、tokenizer、tokenizer_2；不能直接传单文件 ckpt。离线前在同一用户下预缓存 LPIPS AlexNet。

**MODUS-CC12M 二选一：**
1. 已有之前交接文档中的全库：`export S6_RAW=/path/to/raw/cc12m`，确保该目录直接包含 `webdataset_shard_*.parquet`。无需重下。
2. 没有原始分片：`bash scripts/s6.sh download`。从 [MODUS-15Modality](https://huggingface.co/datasets/epfl-vilab-modus/MODUS-15Modality) 固定版本下载到 `$S6_ROOT/raw/cc12m`，逐片检查 SHA-256。只取 CC12M，不下载 SA-1B / JourneyDB。这是全库取样方案，不能仅提供任意 200 万条或旧版 20 万条。

**NYUv2**：从 [官方数据页](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) 取得 labeled 数据 `nyu_depth_v2_labeled.mat`，放入 `$S6_ROOT/` 或设置 `export S6_NYU=/path/to/nyu_depth_v2_labeled.mat`。需要含 images、depths、rawDepths 的原始 HDF5 文件，程序只打开清单中的 654 张。

## 3. 排除留出图，准备配对样本

```bash
bash scripts/s6.sh prepare
```

先校验原始版本和原始文件，再生成只读训练包及审计文件。全库扫描可能较久，日志包含候选数和过滤原因。训练不需要重读 Parquet。检查：

- `$S6_ROOT/pack/audit.json`：training_count=2000000、heldout_overlap=0；`train.tsv`、`val.tsv`、`test.tsv` 分别为 2,000,000 / 2,000 / 2,000 行（另计表头）。NYU 单独为 `nyu.npz`。
- `conditioning.pt`：空提示词向量、训练集抽取 8,192 张的 VAE 均值和标准差、数据包标识。A、B 必须复用同一份。只有缓存步骤失败时，重新执行 `python -m s6.cache --data "$S6_ROOT/pack" --sd "${S6_SD:-$S6_ROOT/models/sd35}"`。
- 将临时 pack 构建中断后，可在没有 audit.json 时重新执行 prepare，从头扫描；完整包不自动覆盖。不要在训练时修改 pack。未入选的少量备用样本可能留在 train.bin 尾部或内部，只有 train.npy 索引中的 200 万张可由训练集读取。

## 4. 训练与断点恢复

```bash
bash scripts/s6.sh pilot
# 查看 $S6_ROOT/reports/val_5000_4/index.html 后继续
bash scripts/s6.sh full
bash scripts/s6.sh test
```

四卡串行：pilot 分别训练 A 和 B 至 5,000 步，使用原 46,875 步日程，不会提前退火。full 依次续训两组至 46,875 步；test 输出 CC12M 2,000 张和 NYUv2 654 张的全量配对结果。只运行某组到指定步数：`bash scripts/s6.sh train B 10000`。500、2k、5k、10k 及之后约每 5k 用固定 256 张验证；每 15,625 步全验证一次，末次补做 16 / 32 步验证。任意共同验证节点可执行 `bash scripts/s6.sh report val_2000_4`。

- 每 2,500 步、每轮末和指定停止点保存滚动断点，`latest.json` 在所有 rank 成功写入后更新。中断后重跑相同命令。只支持相同 GPU 数、PyTorch 版本、配置、micro batch、缓存和优化器参数顺序的恢复。不要手动改 step。
- 默认每卡 4，累积 8，全局 128。如显存不足，在首次训练前设置 `export S6_MICRO=2`，自动累积 16。A/B 使用同一设置。用 `S6_WORKERS` 调整每个进程的加载线程数。按实测速率预估耗时：剩余步数 × 稳定每步秒数，另加验证和写盘。
- 输出目录 `$S6_ROOT/runs/S6-A` 和 `S6-B`，包括 experiment.json、train.jsonl、滚动分片、5k 和每轮结束时的独立 EMA 权重。训练开始前检查可用空间，避免同时保留太多大权重。

## 5. 单张推理

示例：用 A 的 5k 权重从一张深度图生成 RGB。输入为 8 位单通道相对深度图，近白远黑，不接受彩色热力图。无目标图或配对参考图条件。

```bash
python -m s6.infer --sd "${S6_SD:-$S6_ROOT/models/sd35}" \
  --weights "$S6_ROOT/runs/S6-A/ema_5000.pt" \
  --input /data/example/depth.png --task DR --steps 4 --seed 4444 \
  --out "$S6_ROOT/example/DR"
```

任务代码 `DR RD NR RN DN ND`，从左往右读。R=RGB，D=深度，N=法线。原始 MODUS 法线输入须加 `--modus-normal` 翻转 x；模型输出法线再输入时无需翻转。输出 prediction.png 为可视图，prediction.npy 是 CHW、范围 [-1,1] 的预测；深度额外输出 relative_depth.png 可用于中转。不要把深度彩色展示图当下一步输入。

## 6. 查看和回传

```text
$S6_ROOT/reports/
  val_5000_4.zip        初步对照
  val_46875_4.zip       全程验证
  test_46875_4.zip      CC12M 测试
  nyu_46875_4.zip       NYUv2 跨域测试
```

将所需 ZIP 直接回传即可，无需提供大模型或原始数据。解压打开 index.html，可看六方向和经深度中转的同图 A/B 对照、输入、参考、配对差异及 95% bootstrap 区间。comparison.csv 为汇总，A/ 和 B/ 下含 metrics.json、per_image.csv、固定前 12 张示例、实验配置与日志。图像只展示子集，指标按报告中的 n 统计。若修改输入清单、checkpoint 步数或推理步数导致两组不一致，报告会拒绝配对。只在验证集调参，勿反复查看测试结果后选模型。

想通过本机浏览器查看：在训练服务器运行 `python -m http.server 8000 --bind 127.0.0.1 --directory "$S6_ROOT/reports"`，从本地转发 SSH 端口后打开 `http://localhost:8000/`，不要对外暴露权重目录。
