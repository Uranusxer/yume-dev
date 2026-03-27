# Wan2.2 5B TI2V 移植变更清单

本文档详尽列出 Causal Forcing 从 Wan2.1 1.3B T2V 移植到 Wan2.2 5B TI2V 过程中所有新增和修改的文件。

---

## 一、新增文件

### 1. `wan22/modules/causal_model.py` (804行)

**用途**：Wan2.2 的因果注意力 Transformer 模型，对应 Wan2.1 的 `wan/modules/causal_model.py`。

**核心改动**：
- **模型维度**：`dim=3072`, `num_heads=24`, `head_dim=128`（Wan2.1: `dim=1536`, `num_heads=12`）
- **VAE 通道**：`in_dim=48`, `out_dim=48`（Wan2.1: `in_dim=16`, `out_dim=16`），匹配 Wan2.2 VAE 的 `z_dim=48`
- **动态 `frame_seqlen`**：通过 `(H // patch_h) * (W // patch_w)` 动态计算，不再硬编码 1560
- **统一 Cross-Attention**：使用 `WanCrossAttention`（Wan2.2 unified），不再区分 T2V/I2V registry
- **`cross_attn_norm=True`**：默认启用 cross-attention 归一化
- **`flex_attention` dtype 管理**：
  - RoPE (`causal_rope_apply`) 返回 `float32`，需将 `v` cast 到 `float32` 匹配 `q/k` 的 dtype
  - `flex_attention` 输出是 `float32`，投影前 cast 回 `self.o.weight.dtype`（bfloat16）
- **Block mask 缓存失效**：Teacher Forcing 模式下序列长度翻倍，需要追踪 `_block_mask_is_tf` 标志来决定是否重建 mask
- **模型类型**：支持 `'t2v'`, `'ti2v'`（不支持 Wan2.1 的 CLIP-based `'i2v'`）

**包结构**：
- `wan22/__init__.py` — 空包初始化
- `wan22/modules/__init__.py` — 空模块初始化
- `wan22/modules/causal_model.py` — 因果模型实现

### 2. `utils/wan2_2_wrapper.py` (357行)

**用途**：Wan2.2 的封装器层，提供与 `utils/wan_wrapper.py`（Wan2.1）相同的接口。

**包含三个封装类**：

#### `Wan22DiffusionWrapper`
- 封装 `wan22.modules.causal_model.CausalWanModel`（因果模型）或 `Wan2.2/wan/modules/model.WanModel`（双向模型）
- **`forward()`**：接收 `(x, conditional_dict, timestep)` + 可选 KV cache 参数，内部转换为 Wan2.2 transformer 的 forward 格式
- **per-token timestep**：Wan2.2 使用 `[B, F]` 形状的 per-frame timestep（Wan2.1 用 `[B]`）
- **双向模型加载**：使用 `importlib` + 假包层级 (`wan22_pkg`) 避免与 `wan/` 包名冲突
  - 先加载 `Wan2.2/wan/modules/attention.py` 到 `wan22_pkg.modules.attention`
  - 再加载 `Wan2.2/wan/modules/model.py` 到 `wan22_pkg.modules.model`
- **`autocast` 保护**：双向模型的 forward 用 `torch.amp.autocast('cuda', dtype=torch.bfloat16)` 包裹，防止 modulation 层将输入 cast 到 float32 导致后续 linear 层 dtype 不匹配
- **List 输出处理**：双向 `WanModel.forward()` 返回 `List[Tensor]`，通过 `torch.stack` 合并
- **`enable_gradient_checkpointing()`**：对不支持的模型（双向 WanModel）优雅降级
- **`_convert_x0_to_flow_pred()`**：静态方法，将 x0 预测转换为 flow prediction

#### `Wan22TextEncoder`
- 封装 UMT5-XXL 文本编码器
- 加载 tokenizer 和 T5 模型权重
- `forward()` 返回 `{"prompt_embeds": tensor[B, 512, 4096]}`

#### `Wan22VAEWrapper`
- 封装 Wan2.2 Video VAE
- **关键修复**：`temperal_downsample=[False, True, True]`（Wan2.2 VAE 训练时使用此配置，不是默认的 `[True, True, True]`）
- `z_dim = 48`
- `encode_to_latent()` / `decode_to_pixel()` 提供标准接口
- `decode_to_pixel()` 接受 `**kwargs` 以兼容 `use_cache` 参数

### 3. `model/base_wan2_2.py` (380行)

**用途**：Wan2.2 版本的基类，对应 `model/base.py` 中的 `BaseModel` 和 `SelfForcingModel`。

**包含**：
- **常量定义**：`WAN22_NUM_HEADS=24`, `WAN22_HEAD_DIM=128`, `WAN22_NUM_LAYERS=30`, `WAN22_PATCH_SIZE=(1,2,2)`, `WAN22_VAE_STRIDE=(4,16,16)`
- **`compute_frame_seq_length(H, W)`**：动态计算 frame_seq_length
- **`BaseModel22`**：
  - `_initialize_models()`：使用 `Wan22DiffusionWrapper`/`Wan22TextEncoder`/`Wan22VAEWrapper`
  - `_create_training_pipeline()`：传入 Wan2.2 特定的 `frame_seq_length`, `num_heads`, `head_dim`, `num_transformer_blocks` 给训练 pipeline
  - 其余逻辑（`generator_loss`, `__call__`）与 `BaseModel` 相同
- **`SelfForcingModel22`**：
  - 继承 `BaseModel22`
  - `_run_generator()` 和 `compute_distribution_matching_loss()` 与 Wan2.1 版本相同
  - 创建 `SelfForcingTrainingPipeline` / `BidirectionalTrainingPipeline` 时传入 Wan2.2 参数

### 4. `model/diffusion_wan2_2.py` (112行)

**用途**：Stage 1 — AR Diffusion with Teacher Forcing（Wan2.2 版本）

- **`CausalDiffusion22(BaseModel22)`**
- 与 `CausalDiffusion` 逻辑完全相同（flow matching MSE loss + training_weight）
- 区别仅在于继承 `BaseModel22` 而非 `BaseModel`

### 5. `model/ode_regression_wan2_2.py` (101行)

**用途**：Stage 2a — ODE Regression（Wan2.2 版本）

- **`ODERegression22(BaseModel22)`**
- 接收预计算的 ODE trajectory 数据
- 与 `ODERegression` 逻辑相同

### 6. `model/naive_consistency_wan2_2.py` (180行)

**用途**：Stage 2b — Consistency Distillation（Wan2.2 版本）

- **`NaiveConsistency22(BaseModel22)`**
- 管理 3 个模型：`generator`, `generator_ema`, `teacher`
- **修复**：构造 `CausalDiffusionInferencePipeline` 时直接传入 `generator=self.teacher` 和 `text_encoder=self.text_encoder`，避免 pipeline 内部用 Wan2.1 wrapper 加载 Wan2.2 路径
- `num_latent_frames` 从 config 的 `image_or_video_shape` 动态获取（不再硬编码 21）
- `discrete_cd_N` 从 config 获取，默认 48

### 7. `model/dmd_wan2_2.py` (282行)

**用途**：Stage 3 — DMD Distribution Matching Distillation（Wan2.2 版本）

- **`DMD22(SelfForcingModel22)`**
- 管理 3 个 5B 模型：`generator`, `real_score`（双向 teacher）, `fake_score`（双向 critic）
- 双向模型通过 `Wan22DiffusionWrapper(..., is_causal=False)` 加载
- 与 `DMD` 逻辑相同（KL grad + distribution matching + critic denoising loss）

### 8. 配置文件（4个）

#### `configs/wan2_2_ar_diffusion_tf_framewise.yaml` (48行)
- Stage 1 配置
- `model_version: "wan2.2"`, `trainer: diffusion`
- `image_or_video_shape: [1, 31, 48, 22, 40]`（对应 1280×704 分辨率）
- `model_kwargs.model_name: /cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B`
- `timestep_shift: 5.0`（Wan2.1 用 8.0）

#### `configs/wan2_2_causal_ode_framewise.yaml` (39行)
- Stage 2a 配置
- `trainer: ode`
- `denoising_step_list: [1000, 750, 500, 250]`

#### `configs/wan2_2_causal_cd_framewise.yaml` (59行)
- Stage 2b 配置
- `trainer: consistency_distillation`
- `discrete_cd_N: 48`

#### `configs/wan2_2_causal_forcing_dmd_framewise.yaml` (54行)
- Stage 3 配置
- `trainer: score_distillation`
- `num_training_frames: 31`

---

## 二、修改的文件

### 1. `model/__init__.py`

**改动**：新增 4 个 Wan2.2 模型类的导入和导出

```python
# 新增导入
from .diffusion_wan2_2 import CausalDiffusion22
from .ode_regression_wan2_2 import ODERegression22
from .naive_consistency_wan2_2 import NaiveConsistency22
from .dmd_wan2_2 import DMD22

# __all__ 新增
"CausalDiffusion22", "ODERegression22", "NaiveConsistency22", "DMD22"
```

### 2. `train.py`

**改动**：新增 `_patch_model_class_for_wan22(config)` 函数

- 检测 `config.model_version == "wan2.2"` 时，monkey-patch 各 trainer 模块中的模型类引用
- 将 `trainer.diffusion.CausalDiffusion` 替换为 `CausalDiffusion22`
- 将 `trainer.ode.ODERegression` 替换为 `ODERegression22`
- 将 `trainer.distillation.DMD` 替换为 `DMD22`
- 将 `trainer.naive_cd.NaiveConsistency` 替换为 `NaiveConsistency22`
- 这样无需修改 trainer 代码，训练入口自动路由到 Wan2.2 模型

### 3. `inference.py`

**改动**：

1. **新增 `_is_wan22(config)` 辅助函数**
2. **Wan2.2 分支**：当检测到 `model_version == "wan2.2"` 时：
   - 使用 `Wan22DiffusionWrapper`, `Wan22TextEncoder`, `Wan22VAEWrapper` 创建模型
   - 计算并设置 `config.frame_seq_length`, `config.num_heads`, `config.head_dim`, `config.num_transformer_blocks`
   - 将模型传入 pipeline 构造函数
3. **动态 noise shape**：从 `config.image_or_video_shape` 获取 `C, H, W`，不再硬编码 `16, 60, 104`（Wan2.1 的值）

### 4. `pipeline/causal_inference.py`

**改动**：参数化 KV cache 维度

- 新增属性：`self.num_heads`, `self.head_dim`（从 args 获取，默认值保持 Wan2.1 的 12, 128）
- `self.num_transformer_blocks` 和 `self.frame_seq_length` 改为从 args 获取
- KV cache 初始化：`[batch_size, kv_cache_size, 12, 128]` → `[batch_size, kv_cache_size, self.num_heads, self.head_dim]`
- Cross-attn cache 同理

### 5. `pipeline/causal_diffusion_inference.py`

**改动**：与 `causal_inference.py` 相同的参数化

- 新增 `self.num_heads`, `self.head_dim` 从 args 获取
- KV cache 和 cross-attn cache 的形状使用参数化值
- 同时应用于 `kv_cache_pos` 和 `kv_cache_neg`（正/负 prompt 各一套 cache）

### 6. `pipeline/teacher_forcing_training.py`

**改动**：

- 构造函数新增参数：`frame_seq_length=1560`, `num_heads=12`, `head_dim=128`, `num_transformer_blocks=30`
- 原硬编码值改为使用参数
- 注释从 "Wan specific" 改为 "Model-specific"

### 7. `pipeline/self_forcing_training.py`

**改动**：与 `teacher_forcing_training.py` 相同

- 构造函数新增 4 个参数
- KV cache / cross-attn cache 形状参数化

### 8. `pipeline/bidirectional_training.py`

**改动**：与上述训练 pipeline 相同

- 构造函数新增 4 个参数
- 原硬编码值改为使用参数

---

## 三、外部依赖目录

### `Wan2.2/` (未修改，外部引入)

Wan2.2 官方代码，作为外部依赖放置在项目根目录。包含：
- `Wan2.2/wan/modules/model.py` — 双向 WanModel（5B）
- `Wan2.2/wan/modules/attention.py` — Wan2.2 注意力实现
- `Wan2.2/wan/modules/vae2_2.py` — Wan2.2 Video VAE 工厂函数

通过 `importlib` 动态加载，避免与已有 `wan/` 包名冲突。

---

## 四、Wan2.1 vs Wan2.2 关键参数对比

| 参数 | Wan2.1 1.3B | Wan2.2 5B TI2V |
|------|-------------|----------------|
| `dim` | 1536 | 3072 |
| `num_heads` | 12 | 24 |
| `head_dim` | 128 | 128 |
| `num_layers` | 30 | 30 |
| `in_dim` / `out_dim` | 16 | 48 |
| VAE `z_dim` | 16 | 48 |
| VAE stride | (4, 8, 8) | (4, 16, 16) |
| `frame_seq_length` | 1560 (固定) | 动态计算 |
| `timestep_shift` | 8.0 | 5.0 |
| 训练帧数 (latent) | 21 | 31 |
| 推理帧数 (latent) | 81 | 可配置 |
| 分辨率 | 480×832 | 1280×704 |
| `temperal_downsample` | [True, True, True] | [False, True, True] |
| Cross-Attention | T2V/I2V 分离 | 统一 WanCrossAttention |

---

## 五、测试通过项目

| 测试项 | 状态 | 说明 |
|--------|------|------|
| Text Encoder 加载 + 编码 | ✅ | UMT5-XXL 加载正常 |
| VAE 加载 + 编码/解码 | ✅ | z_dim=48, stride=(4,16,16) |
| 因果模型加载 + 前向 (普通/TF) | ✅ | 5B 参数, flex_attention |
| 双向模型加载 + 前向 | ✅ | importlib + autocast |
| KV Cache 推理管线 | ✅ | 24 heads, 动态 seq_length |
| Stage 1 训练步 (forward+backward) | ✅ | CausalDiffusion22 |
| Stage 2a 训练步 | ✅ | ODERegression22 |
| Stage 2b 模型创建 + forward | ✅ | NaiveConsistency22 (3×5B) |
| Stage 3 DMD loss (forward+backward) | ✅ | compute_distribution_matching_loss |
| Stage 3 Critic loss (forward) | ✅ | fake_score 前向 + denoising loss |
| CausalDiffusionInferencePipeline | ✅ | KV cache 初始化 + 单步 forward |
| CausalInferencePipeline | ✅ | KV cache 初始化 + 单步 forward |

---

## 六、发现并修复的 Bug

1. **VAE `temperal_downsample` 不匹配**：默认 `[True,True,True]` 但 checkpoint 用 `[False,True,True]` 训练 → 加载权重时 missing keys
2. **VAE 缺少 `z_dim` 属性**：wrapper 未暴露 `z_dim=48`
3. **`flex_attention` dtype 错误**：RoPE 返回 float32 但 v 是 bfloat16 → 添加显式 cast
4. **`self.o` linear dtype 不匹配**：flex_attention 输出 float32，权重 bfloat16 → cast 回 weight dtype
5. **`importlib` 相对导入失败**：双向模型 `from .attention import` 无父包 → 创建假包层级
6. **双向模型 dtype 不匹配**：modulation 将输入变为 float32 → 用 autocast 包裹
7. **双向模型 List 输出**：`WanModel.forward()` 返回 `List[Tensor]` → 添加 isinstance 检查
8. **Block mask 缓存失效**：TF 模式序列长度翻倍 → 追踪模式标志
9. **`decode_to_pixel` 缺少 kwargs**：pipeline 传 `use_cache=False` → 添加 `**kwargs`
10. **`NaiveConsistency22` pipeline 创建**：未传 generator/text_encoder → pipeline 用 Wan2.1 wrapper 加载 Wan2.2 路径失败
11. **`enable_gradient_checkpointing` 不支持**：双向 WanModel 无此方法 → 优雅降级
