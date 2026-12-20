# FastDSAC 改动记录（`debug/FastDSAC`：`9c65ef7` ~ `23e2d95`）

本文件整理 `debug/FastDSAC` 分支自 `9c65ef7692fad5a201b8893d46da672dadd513d9`（含）至当前 `HEAD`（`23e2d95`）共 6 次提交的新增/改动内容及实现功能。

---

## 提交总览

| Commit | 日期 | 摘要 | 涉及文件 |
|---|---|---|---|
| `9c65ef7` | 2026-12-09 | 修复 AdamW 权重衰减分组 + 新增 Drive Critic 特征/动作对齐投影与紧凑头 | `fast_dsac.py`, `ocean/torch.py`, `rl.py`, `config_schema.py`, `opengigaflow.yaml`, `README.md` |
| `ba9286a` | 2026-12-09 | 支持关闭 `policy_noise`、修复 warmup 调度器、新增预算告警与诊断、新增单卡基线配置 | `fast_dsac.py`, `rl.py`, `config_schema.py`, `opengigaflow.yaml`, `README.md`, `scripts/cluster_configs/fastdsac_drive_base.yaml` |
| `bdcd57a` | 2026-12-09 | 降低 FastDSAC 日志采样频率至 2s + 修正分轴 `dq_da` 梯度幅值尺度 | `fast_dsac.py`, `rl.py` |
| `03eac1c` | 2026-12-09 | 暴露 `fastdsac.log_interval_seconds` 配置项 | `opengigaflow.yaml`, `config_schema.py`, `rl.py` |
| `79b243f` | 2026-12-10 | 新增 Critic 端零采样开销优先学习（PAL 损失加权 + 类 PPO 标准化 TD 过滤） | `fast_dsac.py`, `rl.py`, `config_schema.py`, `opengigaflow.yaml` |
| `23e2d95` | 2026-12-10 | 新增 `tanh_mean_gaussian` 光滑均值高斯头与 `critic_clip_actions` 动作域对齐 | `fast_dsac.py`, `rl.py`, `config_schema.py`, `opengigaflow.yaml` |

---

## 分提交改动与功能说明

### 1. `9c65ef7` — 权重衰减分组修复与 Drive Critic 对齐投影
- **AdamW 权重衰减分组（`split_decay_parameters` / `resolve_weight_decay`）**：
  - `fastdsac.weight_decay` 默认从 `0.1` 调整为 `0.01`（与 PPO 对齐），且仅作用于非归一化层的 2D+ 矩阵权重；bias、LayerNorm 仿射参数及所有 1D/标量参数衰减固定为 `0.0`。
  - `fastdsac.alpha_weight_decay` 默认设为 `0.0`，防止 `log_alpha` 被拉向 0。
  - 新增 `upgrade_legacy_optimizer_state`，恢复旧版单参数组 checkpoint 时自动迁移优化器与学习率调度器状态。
- **Drive Critic 特征/动作对齐投影与紧凑头**：
  - 新增 `fastdsac.critic_action_embed_dim`（默认 `128`）与 `fastdsac.critic_obs_embed_dim`（默认 `null`），在 `FastDSACDriveCritic` 中对动作/观测特征做 `Linear -> LayerNorm -> GELU` 投影后再拼接进入 Q 头（`0` 或 `null` 保持原始维度）。
  - 新增 `fastdsac.compact_heads`（默认 `false`），开启后在 `DriveBackbone` 之上使用 1 层 Actor/Critic 头替代 3 层头。
  - 完善 checkpoint 权重校验与 MFU/FLOPs 统计。

### 2. `ba9286a` — `policy_noise` 可关闭、调度器修复与单卡基线配置
- **允许关闭 target 截断噪声**：`fastdsac.policy_noise` 支持设为 `null` 或 `0`（关闭 `rsample_target`，避免小回报尺度下引入 `+13.82` 的 `target_log_prob` 偏移）。
- **修复 Warmup 学习率调度**：CosineAnnealingLR 的 `T_max` 改为 `total_rounds - learning_starts - 1`，且仅在实际执行过对应更新后才推进 actor/critic/alpha 调度器。
- **预算汇总与诊断增强**：
  - 新增 `summarize_fastdsac_budget`，启动时打印 `effective_replay_ratio`、总回放容量和 warmup 步数，当回放比 `< 1.0` 时输出告警。
  - 补充 `log_alpha`、`std_long_mean`、`std_lat_mean`、`dq_da_long_abs_mean`、`dq_da_lat_abs_mean` 诊断日志。
- **新增单卡 Drive 基线配置**：新增 `scripts/cluster_configs/fastdsac_drive_base.yaml`（适配 24GB 显存：`vec.num_envs=4`、`buffer_size=256`、`batch_size=4096`、`utd=2.0`、`critic_backbone=independent`、`policy_noise=null`、`gamma=0.99`、`num_steps=3`、`reward_scale=5.0` 等）。

### 3. `bdcd57a` — 日志节奏与分轴 `dq_da` 尺度修正
- 将 FastDSAC 日志/诊断轮次最小间隔从 `0.25s` 调整为 `2.0s`（`FASTDSAC_LOG_INTERVAL_SECONDS`），减少同步与诊断开销。
- 将 `dq_da_long_abs_mean` / `dq_da_lat_abs_mean` 乘以 batch size 还原为单样本梯度幅值，避免随 `batch_size` 缩放。

### 4. `03eac1c` — 暴露日志间隔配置
- 新增 `fastdsac.log_interval_seconds`（默认 `2.0`），支持通过 YAML/CLI 动态调整日志与诊断间隔，且续训时不强制与旧 checkpoint 一致。

### 5. `79b243f` — Critic 端零采样开销优先学习（PAL 加权 + 标准化 TD 过滤）
- 保持 `FastDSACReplay` 纯均匀采样与 `update_pol` 全量均匀更新不变，仅在 `update_main` 中通过纯张量函数 `compute_critic_priority_weights` 计算尺度不变的标准化 TD 分数 $z_i = \frac{|\delta_{1,i}| + |\delta_{2,i}|}{2(\frac{1}{2}(\sigma_{1,\text{detach},i} + \sigma_{2,\text{detach},i}) + b)}$（无 CPU-GPU 同步，兼容 `torch.compile`）。
- **PAL 损失加权**（`critic_pal_enabled`，默认 `false`）：按 `z.clamp(min=min_td).pow(alpha).clamp(max=max_weight)` 对 Critic loss 加权。
- **类 PPO 标准化 TD 过滤**（`critic_td_filter_enabled`，默认 `false`）：按分位数丢弃 batch 内 $z_i$ 最低的 `drop_fraction` 样本；`keep_events=true` 时基于 reward normalization/scale 之前的 `raw_rewards` 与 `bootstrap < 0.5` 强制保留终止帧与高奖励事件帧。
- **双开关叠加与归一化**：同时开启时权重相乘（亦兼容 `per_weights`），再做均值归一化 `norm_w = eff_w / eff_w.mean().clamp_min(1e-8)` 维持有效学习率尺度不变。
- 新增 `losses/fastdsac/*` 监控项：`critic_td_norm_mean`、`critic_td_norm_p95`、`critic_filter_kept_fraction`、`critic_pal_weight_max`。

### 6. `23e2d95` — 自驾动作域适配（`tanh_mean_gaussian` + `critic_clip_actions`）
- **光滑有界均值高斯头（`fastdsac.action_distribution=tanh_mean_gaussian`）**：
  - 将均值头硬截断 `clamp(mu, -1, 1)` 替换为单次 `torch.tanh(mu.float())`，消除高频贴边控制时的零梯度死区；采样分布仍保持无 Jacobian 修正的 `GaussDistribution(mu, std)`，且确定性/评估输出不重复 `tanh`。
- **Env-Critic 动作域对齐（`fastdsac.critic_clip_actions`，默认 `false`）**：
  - `FastDSACCollector` 仍保留未裁剪策略采样动作（确保 `action_clip_fraction` 监控准确）；
  - `update_main` 中送入 `qnet` 与 `qnet_target` 的动作裁剪至 `[-1, 1]`；
  - `update_pol` 中送入 `policy_q` 的 `new_actions` 使用 STE 裁剪（`new_actions + (new_actions.clamp(-1, 1) - new_actions).detach()`），前向对齐环境执行域、反向 `dQ/da` 梯度直通。

---

## 新增/调整配置项速查（`fastdsac.*`）

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `critic_action_embed_dim` | `128` | Critic 动作对齐投影维度（`0`/`null` 关闭） |
| `critic_obs_embed_dim` | `null` | Critic 观测特征对齐投影维度（`0`/`null` 关闭） |
| `compact_heads` | `false` | `true` 使用 1 层 Actor/Critic 头 |
| `weight_decay` | `0.01` | Actor/Critic 矩阵权重共享 AdamW 衰减 |
| `alpha_weight_decay` | `0.0` | 温度参数 `log_alpha` 衰减 |
| `policy_noise` | `0.001` | Target 截断半径；`null`/`0` 关闭 |
| `log_interval_seconds` | `2.0` | 日志与诊断最小时间间隔（秒） |
| `critic_pal_enabled` | `false` | 开启 Critic 端 PAL 损失加权 |
| `critic_pal_alpha` / `min_td` / `max_weight` | `0.5` / `1.0` / `5.0` | PAL 幂次、下界截断与上界截断 |
| `critic_td_filter_enabled` | `false` | 开启 Critic 端标准化 TD 分位数过滤 |
| `critic_td_filter_drop_fraction` | `0.5` | 丢弃 batch 底部 $z_i$ 比例（`[0.0, 0.95]`） |
| `critic_td_filter_keep_events` / `event_reward_threshold` | `true` / `0.05` | 强制保留终止帧及 `|raw_reward| > threshold` 事件帧 |
| `action_distribution` | `gaussian` | 可选 `gaussian` / `tanh_gaussian` / `tanh_mean_gaussian` |
| `critic_clip_actions` | `false` | Critic 输入裁剪至 `[-1, 1]`（Actor 侧 STE 梯度直通） |

---

## 2026-12-10：Critic 热路径精简、低 TD 漏留与目标熵退火

### 新增／改动与实现功能

- **Critic 热路径精简**：PAL 与 TD 过滤均关闭时，跳过标准化 TD 分数计算及排序；仅启用 PAL 时不排序；启用 TD 过滤时每次更新只计算过滤阈值所需的一次分位数。`critic_td_norm_p95` 移到 `log_target` 日志分支，仅在启用 PAL 或过滤时记录；双开关关闭时跳过该项及相关优先学习指标。
- **低 TD 样本漏留**：在事件帧保留之后，按 `critic_td_filter_leak_fraction` 随机保留部分低 TD 样本，再沿用现有均值归一化。默认 `0.0` 不增加随机采样，保持原有筛选结果。
- **目标熵线性退火**：`target_entropy_end=null` 保持初始目标熵；配置终值后，先保持初值，再按 agent-steps 线性变化至终值。未指定退火总步数时采用 `total_rounds * num_envs`；开始比例为 `1.0` 时在总步数处切换到终值。
- **编译与续训**：策略更新读取固定地址的 0-D device Tensor，退火在外层原地写入，避免因目标熵数值变化重编译。checkpoint 保存配置及已有 agent-steps，恢复时据此重建当前目标熵。旧 checkpoint 缺失字段时采用关闭默认值。日志新增 `losses/fastdsac/target_entropy`。

### 新增配置项速查（`fastdsac.*`）

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `critic_td_filter_leak_fraction` | `0.0` | 低 TD 样本漏留概率，范围 `[0.0, 1.0]` |
| `target_entropy_end` | `null` | 目标熵终值；`null` 关闭退火，设置时须为有限数值 |
| `target_entropy_anneal_steps` | `null` | 退火总 agent-steps，须为正整数；`null` 使用 `total_rounds * num_envs` |
| `target_entropy_anneal_start_frac` | `0.0` | 开始退火的进度比例，范围 `[0.0, 1.0]` |

## 2026-12-11：Cached-TD 索引预筛与自适应 UTD

### 新增／改动与实现功能

- `CachedTDFastDSACReplay` 先抽取候选坐标，只读取缓存 TD 分数和事件标记，再用固定长度 `topk` 选出 Critic batch。仅对选中坐标读取完整 transition，不计算全局 `cumsum`，不增加网络前向。Actor 和温度更新使用均匀候选前缀的观测。
- 新槽位分数为 `1e6`，事件分数至少为 `1e5`，随机漏留分数至少为 `2e5`。这些分数提供优先级；有限候选池和有限 batch 无法保证每条新样本在覆盖前都被访问，也无法保证事件帧全部入选。
- Critic 沿用已有 TD 计算结果，在编译函数外写回缓存；仅日志轮计算预筛诊断，指标位于 `losses/fastdsac/prescreen_*`。原 replay 与 PER replay 保持原实现，预筛与 PER 互斥。
- 自适应 UTD 每轮独立抽取标量候选，使用已访问分数的最大值更新 EMA，按阈值通过率缩放本轮更新预算。每轮读取一次 GPU 标量以决定 Python 更新次数；每次网络更新的 batch 大小固定。EMA、缩放系数及缓存随 full checkpoint 保存，配置沿用已有一致性校验。
- 预筛 replay 沿用原有均匀抽样布局，利用 collector 提供的 CPU agent IDs 维护有效 agent 列表，采样时无需 GPU `nonzero` 或标量读取。恢复时一次性重建这份列表。编译兼容性指固定 shape 的网络更新；整个 replay 采样函数不纳入 CUDA Graph。

### 新增配置项速查（`fastdsac.*`）

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `replay_prescreen_enabled` | `false` | 开启索引预筛 |
| `replay_prescreen_oversample_factor` | `2.0` | 候选池倍数，有限且 `>= 1` |
| `replay_prescreen_leak_fraction` | `0.05` | 随机漏留概率，范围 `[0, 1]` |
| `replay_prescreen_keep_events` | `true` | 提升事件帧的排序分数 |
| `replay_prescreen_event_reward_threshold` | `0.05` | 原始奖励事件阈值，有限且 `>= 0`；终止帧也记为事件 |
| `replay_prescreen_adaptive_utd` | `false` | 开启预算缩放，要求预筛开启且显式设置 `utd` |
| `replay_prescreen_ema_beta` | `0.25` | 最大已访问 TD 的 EMA 新值权重，范围 `(0, 1]` |
| `replay_prescreen_threshold_scale` | `0.05` | EMA 阈值倍数，有限且 `>= 0` |
| `replay_prescreen_min_utd_scale` | `0.25` | 更新预算缩放下界，范围 `(0, 1]` |

## 2026-12-11：Compact Replay、Critic LayerNorm 与稳定性诊断

### 新增／改动与实现功能

- `replay_compact_next_obs=false` 沿用完整下一步观测存储。开启后不分配 `next_observations`，`dones` 和 `truncations` 使用 `torch.bool`；对外采样仍返回原有整数标志位。单步与多步均保存 `int64 step_ids`，collector 同步开启步数追踪，恢复训练时从已保存步号继续。
- Compact Replay 保存每个 agent 的最新真实下一步观测。写入新帧前，将上一帧需要独立保存的下一步观测放入边界表；`int32 boundary_ptr` 初始为 `-1`。采样按最新帧、边界表、下一槽位的顺序取观测，多步采样使用实际结束位置。
- 边界包含截断、终止、步号不连续，以及下一观测与新帧观测不一致。终止帧虽不参与 bootstrap，采样仍会返回其真实观测，因此也需要保存。边界表初始容量为 `max(n_env * 2, int(n_env * buffer_size * 0.04))`。槽位覆盖时释放旧边界，通过环形顺序选择空位；`boundary_owners` 记录占用。密集边界耗尽容量时扩容，避免覆盖有效数据。固定 4% 容量无法对任意边界密度保证无损，显存收益随实际边界密度变化。
- 所有新增状态进入 `_checkpoint_fields`，扩容后的边界表也可恢复。`rl.py` 的启动预估计入单份观测、最新观测、初始边界表、占用表、指针、布尔标志、步号和写入位置；密集边界导致的后续扩容额外占用显存。示例为 8 个 agent、512 槽、824 维 BF16 观测：完整存储 `13615232` 字节，compact 初始存储 `7139952` 字节，下降 `47.56%`。此比例为张量存储量，不代表训练总显存。
- `critic_head_layer_norm=true` 在 Critic 的 `net`、`mu`、`std` 隐藏 Linear 与 GELU 之间加入 LayerNorm，最终输出层保持原结构。关闭时保留原层序和权重 key。共享与独立 Critic 均通过现有构建入口传入；checkpoint 校验检查开关与权重结构，并兼容原 compact head 层序识别。LayerNorm 可约束中间特征尺度；长训练梯度尖峰的实际改善仍需训练数据确认。
- 仅 `log_target=true` 时计算 `q_signed_td_mean = 0.5 * (td1.float().mean() + td2.float().mean())` 与 `q_twin_diff_mean = (qf1.float() - qf2.float()).abs().mean()`，沿用 `losses/fastdsac/` 日志入口。前者为目标 Q 减在线 Q 的平均值，正值表示在线 Q 相对目标偏低；后者为双 Q 平均绝对差。
- 温度优化器更新后，用命名常量 `LOG_ALPHA_MIN=-12.0`、`LOG_ALPHA_MAX=2.0` 夹紧 `log_alpha`，包括 AMP scaler 路径，限制 `alpha` 约在 `[6e-6, 7.4]`。
- YAML、配置 schema 和 BaseArgs 的 `policy_noise` 默认值统一为 `null`，目标动作使用原分布采样。显式正数继续使用现有截断逻辑。原 `0.001` 在两维动作下仅 `-log(clip)` 部分就贡献约 `+13.82` 的 log_prob；改默认值消除该来源。此项按本次要求改变默认训练行为，已有 checkpoint 中显式保存的值继续恢复。
- `Actor.__init__` 的 `log_std_init` 默认值由笔误 `--3` 修正为 `-3.0`；训练中显式传入的配置值继续生效。

### 新增配置项速查（`fastdsac.*`）

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `replay_compact_next_obs` | `false` | 开启下一步观测复用与稀疏边界存储；边界密集时自动扩容 |
| `critic_head_layer_norm` | `false` | 在 Critic 隐藏 Linear 后加入 LayerNorm |
| `policy_noise` | `null` | 调整默认值；显式正数保留目标动作截断，`0` 等同关闭 |

### 本地验证

本次本地文件为 `tests/unit_tests/test_fastdsac_stability_local.py`，不提交或推送。覆盖随机混合轨迹中的连续步、终止、截断、跳步、单帧、环形覆盖及 `n_steps=1/3`，逐元素比较完整采样结果；同时覆盖边界表扩容、序列化恢复、初始字节预估与实际张量字节数、LayerNorm 权重结构校验、日志轮诊断、温度夹紧及目标动作截断的 log_prob 偏移。

CUDA 下对 compact head 与 LayerNorm 各开关组合运行 `torch.compile(fullgraph=True)`，分别使用 `default` 和 `reduce-overhead`，连续三轮前向与反向，检查 graph break 为空且唯一图数量为 1。使用已有 `/home/cyy/projects/PufferDrive/.venv` 的 PyTorch `2.13.0+cu130`；当前 checkout 没有 `.venv`。本次检查不包含长时间训练或 24G 整体启动占用测量。


## PPO 与 FastDSAC 模型保存及历史快照

每个 run 的文件位于 `experiments/<run>/`，其 `config.yaml` 记录网络与环境配置。以下路径均相对于 run 目录。

### PPO

| 文件 | 用途 |
|---|---|
| `models/model_*.pt` | 周期保存的纯 policy 权重，按 epoch 命名，每次保存清理旧文件，仅留最新。 |
| `best_models/best_trainer_state_*.pt` | 当前最高训练 score 对应的纯 policy 权重，仅留最佳。 |
| `trainer_state.pt` | 完整续跑状态，含 policy、optimizer、scheduler、epoch、global_step、最佳分数和 RNG 等。 |
| `final_model.pt` | 训练段结束时输出的最新纯 policy 权重，文件名可由 `train.final_model_name` 设置。 |
| `snapshots/ppo_model_step_*.pt` | 按 agent-steps 里程碑保存的历史纯 policy 权重。 |

设置 `train.snapshot_interval_steps=10000000000`，即每 10B agent-steps 保存一次历史权重。默认 null，0 也关闭。只接受非负整数或 null。每个 epoch 结束检查里程碑，若一次跨过多个间隔，保存最新跨过的里程碑对应的模型。文件名使用 13 位零填充的里程碑步数，例如 `ppo_model_step_0010000000000.pt`。仅 rank 0 写入，步数沿用 PPO trainer 的 global_step。

续跑时，同间隔读取 `trainer_state.pt` 中的 last_snapshot_bucket；旧状态缺少字段、或者更换间隔时，按恢复步数整除当前间隔重新计算。再次启动同一 run 时需继续传入所需快照间隔。使用 `load_model_path` 加载权重时，如果权重与同 run 的 trainer_state.pt 完全匹配，沿用现有自动配对续跑机制，否则从权重开启新的 optimizer 和 schedule。

```bash
source .venv/bin/activate
opengigaflow train run_name=ppo_10b train.snapshot_interval_steps=10000000000
# 续跑时重复使用原 run_name 和快照间隔
opengigaflow train run_name=ppo_10b train.snapshot_interval_steps=10000000000
```

### FastDSAC

| 文件 | 用途 |
|---|---|
| `models/fastdsac_model.pt` | 最新模型，包含 actor、critic、target_critic、log_alpha、配置和训练统计。 |
| `best_models/best_fastdsac_model.pt` | 当前最高训练 score 的模型。 |
| `fastdsac_model.pt` | 训练段结束时输出的最新模型。 |
| `trainer_state.pt` | `fastdsac.checkpoint_format=full` 时存储完整训练状态，包含 replay、优化器、进度和随机状态等。 |
| `snapshots/fastdsac_model_step_*.pt` | 历史模型，格式与最新模型一致。 |

`fastdsac.checkpoint_format=weights` 保存模型权重及其配置和统计，`full` 额外保存完整续跑状态。使用 `load_model_path` 热启动时加载模型权重，以新 replay 重新预热，学习率与目标熵退火从预热结束后开始。完整续跑通过 trainer_state.pt 恢复，包括 replay 与快照进度。

`fastdsac.snapshot_interval_steps` 的单位、默认关闭和里程碑命名方式与 PPO 一致。FastDSAC 在每轮采集与更新完成后检查，跨过多个间隔时保存最新跨过的里程碑。full 续跑同间隔恢复 last_snapshot_bucket，旧状态或更改间隔时按已采集 agent-steps 重算。未显式指定间隔时，完整续跑继承已保存的间隔。

```bash
opengigaflow train fastdsac.enabled=true run_name=fastdsac_10b fastdsac.snapshot_interval_steps=10000000000
```

### 原子写入与评估

两种历史快照共用目录级 flock 排他锁。持锁检查目标文件（包括符号链接），已存在直接跳过；新文件写入同目录 .tmp 后用 os.replace 原子提交，finally 清理临时文件。历史快照独立于 models/，周期保存与最佳模型维护均不会清理 snapshots/。

PPO 与 FastDSAC 的快照可直接用于以下评估，将 CKPT 指向对应 run 中实际保存的快照，保留上一级 run 的 config.yaml。CARLA 按脚本要求配置 CARLA_ROOT、GARAGE_WORK_DIR、GARAGE_PY 与 SERVER_PY。

```bash
RUN_DIR=experiments/ppo_10b
CKPT="$RUN_DIR/snapshots/ppo_model_step_0010000000000.pt"
opengigaflow eval selfplay_fast load_model_path="$CKPT"

# CARLA longest6 v1 (Slurm)
mkdir -p experiments/logs
RUN_DIR="$RUN_DIR" CKPT="$PWD/$CKPT" sbatch scripts/slurm/eval_longest6_v1.sh

# FastDSAC 使用相同评估命令，改为对应目录和快照文件
# experiments/fastdsac_10b/snapshots/fastdsac_model_step_0010000000000.pt
```
## TS-DSAC（Two-Scale Distributional Critic）

### 设计与奖励分解

FastDSAC 的单个高斯 Critic 同时学习大事件和小幅连续奖励。TS-DSAC 为每个 Q 网络增加独立的事件分布（Event）和稠密分布（Dense），让两路更新分别使用自己的预测标准差和 EMA。训练时保留环境原本的奖励权重。

Replay 仍存储原有的单步奖励。在 _gather 中，以未经 reward_transform 和 reward_scale 的单步奖励 r 判断事件：

- event = (abs(r) >= two_scale_event_threshold) OR done。
- 将原本的奖励变换后的单步奖励 r' 全部交给事件路或稠密路。r_ev = where(event, r', 0)，r_dn = r' - r_ev。
- 两路分别使用相同的有效窗口、终止截断规则和 gamma 聚合 n-step 回报，随后应用原有的 reward_scale 及可选的线性运行奖励归一化。
- 基础 Replay、Cached TD Replay 及 PER Replay 共享此聚合过程。两路奖励只存在于采样后的 batch，Replay 的持久张量形状和存储字节数保持一致。

有限单步奖励满足 r_ev + r_dn = r' 的逐元素精确恒等式。门槛基于奖励总量，因此某个转移同时包含大事件和塑形奖励时，整个单步奖励归到事件路。奖励抵消可能影响事件识别。独立浮点折扣求和和目标计算允许正常的舍入误差。

### 双路 Critic 与数学等价性

两个高斯 Q 网络各自输出 (mu_ev, std_ev, mu_dn, std_dn)，保留原 backbone、动作与观测编码器，以及均值与标准差各自的前置特征层，新增 Dense 路的两个最终线性投影。共享和独立 backbone 均接入此结构。每路均值使用 v_min/v_max 限制，标准差使用 softplus；紧凑头、LayerNorm 和 FP32 head 沿用原配置。Actor 的 policy_values 直接返回每个 twin 的 mu_ev + mu_dn。

设 R_ev 和 R_dn 是同一个窗口的两路折扣回报，b 是原 bootstrap 掩码，d = gamma^n，alpha 是原温度。两路 Bellman 均值目标分别为：

- T_ev = R_ev + b d (Q_next_ev - alpha log_pi)
- T_dn = R_dn + b d Q_next_dn

于是 T_ev + T_dn = R_ev + R_dn + b d (Q_next_ev + Q_next_dn - alpha log_pi)。当 use_cdq=true 时，使用两个 twin 的总均值比较，统一选择同一个 twin 的两个分量。关闭 CDQ 时，分别平均两个 twin 的对应分量。熵项仅计入事件路，Actor 继续优化完整 Q_total - alpha log_pi。

这些等式保证实数算术下回报与 Bellman 均值目标对原奖励及熵目标的可加性。两路采用独立的分布拟合、独立采样、目标裁剪及方差 EMA，因此联合分布、参数梯度和学习轨迹会发生变化。两路均值的独立裁剪也会改变网络可表示的总均值范围。实际稠密路的方差收缩程度及 CARLA 分数需要通过训练与评估测量。

每个分量沿用 FastDSAC 的 Gaussian NLL 梯度形式，独立维护 twin 的 mean_std EMA，并以 3 * mean_std 裁剪用于方差更新的采样目标。均值梯度的系数是 (mean_std^2 + bias) / (std^2 + bias)。降低 dense bias 可以放大局部 std 小于该路 EMA 时的小 TD 梯度；具体放大倍数取决于预测 std 与 EMA 的比值。Critic 总损失为 loss_ev + two_scale_dense_loss_weight * loss_dn。

PAL、TD filter、PER 和 Cached TD prescreen 使用 z = max(z_ev, z_dn)。每路 z 由双 Q 的平均绝对 TD 除以该路平均标准差与对应 bias 之和得到。

### 配置

| fastdsac 配置 | 默认值 | 用途 |
|---|---|---|
| two_scale_critic_enabled | false | 启用双路 Critic 和采样奖励分解 |
| two_scale_event_threshold | 0.25 | 原始单步奖励绝对值事件门槛 |
| two_scale_dense_bias | 0.001 | Dense 路 DSAC 方差偏置 |
| two_scale_dense_loss_weight | 1.0 | Dense 路 Critic 损失系数 |

三个数值参数须为有限正数。关闭开关时使用原单头网络、奖励聚合及单头训练逻辑。模型权重中保存双路参数和配置，full 续跑文件额外保存四组 EMA、优化器、Replay 与原训练状态。weights 热启动使用匹配的 Critic 结构，并重新预热 Replay 和 EMA。旧 checkpoint 缺少双路配置时默认使用原单头结构。

示例：

```bash
opengigaflow train fastdsac.enabled=true fastdsac.two_scale_critic_enabled=true run_name=ts_dsac
```

### 监控

SwanLab 的 losses/fastdsac/ 下增加 q_ev_mean、q_ev_std、q_dn_mean、q_dn_std、qf_loss_ev、qf_loss_dn、td_norm_ev、td_norm_dn。四组 EMA 随 full checkpoint 一并保存。总 Critic loss、Actor loss 和原训练指标继续记录。

### 验证

本地测试覆盖原始门槛和 done 分类、单步精确分解、3-step 折扣聚合、Replay 存储、两种 head 布局、LayerNorm、双路前向反向、Actor 总均值、小方差梯度系数、旧配置、Shared/Independent weights 热启动和 full 续跑，Cached TD/PER 优先级反馈，以及 Shared/Independent 两种 Critic 的 CUDA reduce-overhead 双路更新。

最终运行全部 test_fastdsac*.py（原有 86 项，新增 19 项），结果为 105 passed，15 条依赖弃用警告，耗时 68.99 秒。实际使用 WSL 中已有的 PyTorch 2.13.0+cu130 环境和 pytest，CUDA 可用。新增测试使用真实 Critic 更新、保存与恢复接口；未进行长时间自动驾驶训练、CARLA 评估或 SPS 测量。

---

## FastDSAC 高并发自动驾驶调参演进与组件定型（Phase 1–7，论文参考）

本节汇总单卡 RTX 4090 (24 GB)、`vec.num_envs=16`（16,384 并发 agent）、与 PPO 严格对齐的 `train.total_timesteps=1T` 公平调度下的系统化实验结论，供论文方法章节、消融实验表及附录超参表直接参考。

### 1. 关键问题发现与演进路径（400M 同条件对照）

在 1B → 10B 长跑验收中，早期基于自研预筛的冠军配置 `p4c` 在 `selfplay_fast` 全面领先 10B PPO（`129.52` vs `40.93 km/inf`，`score 0.0990` vs `0.0040`，`comfort 97.9%`），但在严格交规的 **CARLA Longest6 v1** 上 `DS` 从 1B 的 `25.90` 掉到 10B 的 `12.88`（`RC` 持平 `57.4%`，但 `IP` 从 `0.532 → 0.279`，`offroad 4.46/km`、`veh_col 2.72/km`、`red_light 1.09/km`）。

定位到两大结构性根因：
1. **非均匀 TD 预筛饿死平稳巡航步**：`lane_center_rate` 随优先采样强度单调下跌（无预筛 `52.9%` → `prescreen 2x 44.7%` → `3x 43.9%` → `3x+PAL 41.6%`，1B/10B 停在 `37.4–39.5%`），Critic 在平稳巡航区的精细斜率严重欠拟合；同时 `p4c` 的 `weight_decay=0.001 + actor_update_interval=1` 强耦合依赖高过采样，一旦放松预筛便直接塌缩进 `tanh` 饱和死区（`p5b`）。
2. **多尺度奖励方差淹没**：单步稀疏事件（`1.0 ~ 3.5`）比稠密交规小奖励（`lane_center ~3e-4`、`lane_align ~1e-3`）大 3~4 个数量级，单头 DSAC 的 $1/(\sigma^2 + b)$ 方差归一化将小奖励淹没在事件方差中。

基于上述诊断，Phase 5–7 通过 **“回归成熟纯均匀 PAL 基座 → 引入 TS-DSAC 双头解耦 → 曲线驱动耦合调参”** 实现了 400M 步全指标跃升：

| 阶段 / 运行名 | 核心演进 | 400M `dist/inf` | `lane_center` | `ep_len` | `offroad` | `goal` | `score` | `avg_speed` | SPS / VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `p4c`（旧冠军） | `prescreen 3x + adaptive_utd + PAL + wd=1e-3, actint=1` | 182.6 m | 41.6% | ~90 | 22.4% | 0.043 | 0.00074 | — | 290k / 13.5G |
| `p5c`（成熟基座） | 去掉预筛 → **纯均匀回放 + 温和 PAL** + `actint=2, wd=0.01` | 215.4 m | 55.8% | 153.3 | 18.5% | 0.041 | 0.00070 | 1.474 m/s | 257k / 12.8G |
| `p6a`（TS-DSAC 默认） | `p5c` + **`TS-DSAC`**（`dnw=1.0, dense_bias=0.001`） | 204.1 m | 54.1% | 147.8 | 20.7% | 0.037 | 0.00040 | 1.458 m/s | 257k / 13.4G |
| `p6c`（耦合版） | `p6a` + **`dnw=3.0`** + **`te=-1.8, alpha_lr=2e-4`** | 279.6 m（峰 308.1 m） | **62.1%（峰 63.5%）** | 179.2（峰 206.1） | 16.7% | 0.054 | 0.00120 | 1.646 m/s | 250–270k / 12.9G |
| **`p7c`（定型冠军）** | `p6c` + **`actor_lr=3e-4, critic_lr=4e-4, tau=0.008`** | **317.1 m** | **60.9%** | **180.6** | **15.7%** | **0.061** | **0.0020** | **1.859 m/s** | 245–266k / 12.9G |

> 注：`p7c` 在 400M 步的 `offroad (15.7%)`、`lane_center (60.9%)`、`ep_len (180.6)` 已全面超过 `p4c` 跑 10B 步的水平（`17.3% / 39.5% / 138.4`），`q_dn_std` 收敛至 `0.203`（事件头 `0.516` 的 `1/2.5`），`q_dn_mean = +0.085` 率先转正，`critic_grad_norm = 0.472`、`comfort_violation = 0.000`。

### 2. 各组件使用情况与实验定论（保留 vs 淘汰）

#### 已验证有效并保留的组件
- **双头方差解耦 Critic（`TS-DSAC`）**：`two_scale_critic_enabled=true, threshold=0.25, dense_bias=0.001, dense_loss_weight=3.0`。零 SPS 损耗（`257k`），零额外 Replay 显存；因 Dense 路 `mean_std_dn^2` 比 Event 路小约 9 倍，必须配 `dense_loss_weight=3.0` 补齐传给共享主干的梯度幅度。
- **纯均匀回放 + 温和 PAL（Fujimoto et al., NeurIPS 2020）**：`replay_prescreen_enabled=false, critic_td_filter_enabled=false, critic_pal_enabled=true, min_td=1.0, alpha=0.25, max_weight=3.0`。零分布偏移、不饿死平稳巡航步，仅温和抬高顶部离群 TD 样本权重。
- **标准延迟策略更新与正则护栏**：`actor_update_interval=2, alpha_update_interval=2, weight_decay=0.01, max_grad_norm=0.5`。彻底消除高并发初期 `mu_raw` 飙升导致的 `tanh` 饱和死区。
- **探索温度防塌缩耦合**：`target_entropy=-1.8 → -3.5 (start_frac=0.15, anneal_steps=10B)` + `alpha_lr=0.0002`。修复原 `-2.2 + 5e-4` 导致 `log_alpha` 在 150M 前跌至 `-8.6` 压低车速与 goal 的问题。
- **奖励对数压缩 + 缩放**：`train.normalize_rewards=true`（`sign(r)*log1p(|r|)`）+ `reward_scale=5.0`。用于稳住单步大惩罚早期尖峰，配合 `TS-DSAC` 兼顾小奖励灵敏度。
- **高并发工程优化**：`replay_compact_next_obs=true`（4090 显存从 ~19 GB 降至 ~12.9 GB，纯无损）、`critic_backbone=shared`、`critic_head_layer_norm=true`、`compact_heads=false`、`compile_mode=reduce-overhead`、`amp_dtype=bf16`、`fp32_heads=true`。

#### 已实验证伪并明确淘汰的配置 / 组件
- **自研 `replay_prescreen` + `adaptive_utd`**（`p4c`、`p5b`）：过采样高 TD 样本会系统性压低 `lane_center`（10B 时拖垮 CARLA `IP`），且与弱正则耦合脆弱，已彻底关闭。
- **强激活 `PAL`（`min_td=0.2, alpha=0.4`，`p7a`）**：将 `max_w` 推至 `5.43`、`critic_grad_norm` 飙升 4×，与 DSAC 异方差校准冲突（136M `dist/inf` 仅 `28.8m` vs `p6c` `85.8m`）。
- **关闭 `normalize_rewards`（`p2b` `rs=5.0`、`p5a` `rs=2.0`）**：早期未压缩大惩罚直接将 Actor 推入 `tanh` 饱和死区（`mu_raw_abs > 9`, `actor_grad_norm = 0`）。
- **紧凑头 `compact_heads=true`（`p7b`）**：仅提速 +8%（`288k`），但 1 层浅头导致 `TS-DSAC` 双头容量不足、`q_dn_std` 膨胀近 2×（`0.698` vs `0.360`）、`critic_grad_norm` 升至 `11.78`。
- **`utd=3.0`（`p6b`）**：虽单步样本效率高，但在 `reduce-overhead` CUDAGraphs 下触发周期性显存池回收，SPS 锯齿跌至 `21k–70k`。
- **其余已排除项**：`critic_backbone=independent`（`p2a`，慢 28% 且收敛差）、`buffer_size=512`（`p1b`，自博弈过期样本过多）、`batch_size=32768`（`p1a/p4b`，降低更新频次或吞吐）、`num_steps=1`（`p4d`，0.3s 视野过短碰撞飙升）、`gamma=0.995`（`p3c`，`dq_da` 暴涨塌缩）、`critic_max_grad_norm=5.0`（`p4a`，早期 TD 尖峰击穿 Critic）。

### 3. 最终定型超参布局（`p7c`，可直接用于论文附录与长跑复现）

| 板块 | 关键配置项与定型取值 |
|---|---|
| **并发与显存** | `vec.num_envs=16`（16,384 agents），`buffer_size=256`（4.19M transitions），`batch_size=16384`，`replay_compact_next_obs=true`，`compile_mode=reduce-overhead`，`amp=true (bf16)`，显存 ~12.9 GB，4090 吞吐 ~250–266k SPS |
| **网络结构** | `policy.backbone_layer_norm=true`，`critic_backbone=shared`，`critic_obs_embed_dim=512`，`critic_action_embed_dim=128`，`actor_hidden_dim=512`，`critic_hidden_dim=1024`，`critic_head_layer_norm=true`，`compact_heads=false`，`action_distribution=tanh_mean_gaussian`，`std_max=[-0.3, -1.2]` |
| **优化与更新** | `utd=2.0`，`num_steps=3`（0.9s 前瞻），`gamma=0.999`，`actor_update_interval=2`，`alpha_update_interval=2`，`target_update_interval=1`，`target_tau=0.008`，`actor_lr=3e-4 → 7.5e-5`，`critic_lr=4e-4 → 1.3e-4`，`weight_decay=0.01`，`max_grad_norm=0.5` |
| **探索温度** | `auto_alpha=true`，`initial_alpha=0.001`，`alpha_lr=0.0002`，`alpha_weight_decay=0.0`，`target_entropy=-1.8 → -3.5`（`anneal_steps=10B`, `start_frac=0.15`） |
| **奖励与双头解耦** | `train.normalize_rewards=true`，`reward_scale=5.0`，`bias=0.1`，`sigma_ema_decay=0.995`，`v_min=-100, v_max=100`，`two_scale_critic_enabled=true`，`two_scale_event_threshold=0.25`，`two_scale_dense_bias=0.001`，`two_scale_dense_loss_weight=3.0` |
| **回放与优先级** | 纯均匀回放（`replay_prescreen_enabled=false`, `critic_td_filter_enabled=false`, `per.enabled=false`）+ 温和 PAL（`critic_pal_enabled=true`, `min_td=1.0`, `alpha=0.25`, `max_weight=3.0`） |
| **调度与快照** | `train.total_timesteps=1000000000000`（1T 公平调度），`checkpoint_format=weights`，`snapshot_interval_steps=1000000000`（每 1B 自动归档独立权重） |

标准启动命令模板（1B 验收示例；改 `stop_after_epochs` 即可直跑 10B）：

```bash
opengigaflow train \
  fastdsac.enabled=true \
  run_name=fastdsac-champion-p7c-1T \
  train.data_dir=experiments/fastdsac-champion-p7c-1T \
  vec.num_envs=16 \
  policy.backbone_layer_norm=true \
  train.normalize_rewards=true \
  fastdsac.reward_scale=5.0 \
  train.compile_mode=reduce-overhead \
  train.total_timesteps=1000000000000 \
  train.stop_after_epochs=61036 \
  fastdsac.checkpoint_format=weights \
  fastdsac.snapshot_interval_steps=1000000000 \
  fastdsac.replay_compact_next_obs=true \
  fastdsac.compact_heads=false \
  fastdsac.buffer_size=256 \
  fastdsac.batch_size=16384 \
  fastdsac.utd=2.0 \
  fastdsac.critic_head_layer_norm=true \
  fastdsac.weight_decay=0.01 \
  fastdsac.actor_update_interval=2 \
  fastdsac.alpha_update_interval=2 \
  fastdsac.actor_lr=0.0003 \
  fastdsac.actor_lr_end=0.000075 \
  fastdsac.critic_lr=0.0004 \
  fastdsac.critic_lr_end=0.00013 \
  fastdsac.target_tau=0.008 \
  fastdsac.alpha_lr=0.0002 \
  fastdsac.target_entropy=-1.8 \
  fastdsac.target_entropy_end=-3.5 \
  fastdsac.target_entropy_anneal_steps=10000000000 \
  fastdsac.target_entropy_anneal_start_frac=0.15 \
  fastdsac.critic_td_filter_enabled=false \
  fastdsac.replay_prescreen_enabled=false \
  fastdsac.critic_pal_enabled=true \
  fastdsac.critic_pal_min_td=1.0 \
  fastdsac.critic_pal_alpha=0.25 \
  fastdsac.critic_pal_max_weight=3.0 \
  fastdsac.two_scale_critic_enabled=true \
  fastdsac.two_scale_event_threshold=0.25 \
  fastdsac.two_scale_dense_bias=0.001 \
  fastdsac.two_scale_dense_loss_weight=3.0 \
  swanlab=true \
  swanlab_project=opengigaflow
```

## RLPD-FastDSAC 人类驾驶数据自博弈链路（Step 1 + Step 2）

### 1. 实验目标与架构

采用 PPO、HR-PPO、FastDSAC、RLPD-FastDSAC 的 2×2 对照设计。PPO 使用 on-policy 自博弈更新，HR-PPO 在此基础上使用人类数据约束策略；FastDSAC 的 off-policy 更新可直接从固定人类数据与在线经验中混合采样，使 Critic 与 Actor 同时学习人类轨迹的奖励和长期价值，BC 为可选辅助项。实验设计见 [RLPD-FastDSAC 人类驾驶数据计划](docs/rlpd_fastdsac_human_demo_plan.md)。

### 2. Step 1：Waymo 数据提取与回放验证

已有 Waymo 数据历史服务器根目录为 `/home2T/cyy/womd_native_1213`，转换器为 Waymo native 仓库的 `data_utils/womd_to_opengigaflow3_map.py`。本地使用 `data/waymo_demo_sample/native_converted`，通过 native BIN reader 和 Waymo audit 仓库的 `data_utils/build_womd_vehicle_routes.py` 构建路线，从 0.1s 日志均匀降采样至 0.3s（stride=3）。

- `scripts/extract_human_demos.py` 使用每个仿真步的有符号实际速度（由 ego observation 的原生速度归一化还原）与实际全局航向，闭环反演纵向及横向 jerk。
- `--agents sdc` 默认仅提取 SDC；`--agents all` 逐辆提取初始有效且有合法路线的人类车辆，其他车辆保持日志回放。转换阶段可同时为多车创建路线。整条轨迹累计位移低于 2m 时过滤；中间正常停车保留。
- `--goal-source gt_map` 为默认值，支持 `gt` 和 `route`。回放检查碰撞、出界、红灯与停牌违规，并使用原始日志的车框重叠记录筛查。每段数据重新执行动作，核对 observation/reward。
- `--shard-size N` 将单个分片限制为 N 条 transition，并将 `--output` 解释为分片目录；`--max-hours H` 按实际有效 transition 截断。报告和分片 metadata 记录 `total_driving_hours = transitions * dt / 3600`，分片内部记录独立时长。
- 采用文件夹批量读取与逐片写盘。跨分片边界按截断处理，以免 n-step 跨越缺失的后续数据。

2026-12-19，本地五个 Waymo 场景（dt=0.3s，轨迹为实际保留的连续片段）：

| 提取方式 | 有效轨迹 | Transitions | 驾驶小时 | ADE（m） | FDE（m） | 回放碰撞率 / 出界率 |
|---|---:|---:|---:|---:|---:|---:|
| 原有 SDC / gt | 2 | 58 | 0.004833 | 0.1206 | 0.3015 | 0% / 0% |
| 闭环 SDC / gt | 2 | 60 | 0.005000 | 0.1988 | 0.4081 | 0% / 0% |
| 闭环 SDC / gt_map | 2 | 60 | 0.005000 | 0.1988 | 0.4081 | 0% / 0% |
| 闭环多车 / gt_map（重新构建多车路线） | 45 | 761 | 0.063417 | 0.2882 | 0.6195 | 0% / 0% |

原样例每张地图只有一条 SDC route，多车扩量使用同五张 native 地图补建路线。多车数据相比闭环 SDC 的有效驾驶时长增加约 12.68 倍。保留片段的红灯、停牌违规率均为 0%，多车回放的 observation/reward 最大复现误差均为 0。闭环 SDC 多保留 2 条 transition，ADE/FDE 同时升高；本批次 gt_map 与 gt 的回放误差和保留量相同；动作最大绝对差为 0，观测最大绝对差为 1.0。批量提取默认采用 gt_map，使目标点使用地图中心线语义。

### 3. Step 2：FastDSAC 混合回放与吞吐优化

核心文件为 `opengigaflow/fast_dsac.py`、`opengigaflow/ocean/torch.py`、`opengigaflow/rl.py`、`opengigaflow/config_schema.py` 与 `opengigaflow/config/opengigaflow.yaml`。

- DemoReplayBuffer 是固定的只读回放，支持单文件或分片目录，使用 learner 的 gamma、n-step 和奖励变换；分别从在线与 Demo 回放采样，按 agent-step 线性退火 demo_ratio。PER 的 priority 回写仅更新在线样本，Demo 权重固定为 1。
- Q-Filtered BC 使用 Q(s, a_human) > Q(s, a_policy) 门控，仅对 is_demo 样本施加 MSE 或 NLL；以 batch 内 Demo 数作为归约分母。
- 纯 RLPD 的非诊断轮次无需额外 Demo Critic 前向。BC 关闭 Q-Filter 时同样省去该前向。启用 Q-Filter 时仅计算必要的 Q 比较；日志均值等归约只在诊断轮次计算。
- BC 采用原 batch 静态形状掩码归约，复用本轮 Actor 计算的分布，非诊断更新可运行 torch.compile。诊断更新保留 eager 路径。
- storage_device=auto 时，CUDA learner 且 Demo 张量总量小于 4GiB、显存可用时常驻 learner GPU，采样无需 PCIe 传输。CPU 驻留时，对 CUDA learner 的采样批进行 pinned-memory 非阻塞传输。纯在线 FastDSAC 仍可单独运行。

### 4. 配置速查表

以下配置均位于 `fastdsac.demo_replay`。

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `enabled` | false | 开启 RLPD 混合回放 |
| `path` | null | Demo .pt 文件或分片目录 |
| `demo_ratio` | 0.5 | 初始每批 Demo 占比 |
| `demo_ratio_end` | null | 可选退火目标，允许 0 |
| `demo_ratio_anneal_steps` | null | 线性退火的采集 agent-step 数 |
| `bc_weight` | 0.0 | BC 权重，0 为纯 RLPD |
| `bc_q_filter` | true | Q 比较门控 |
| `bc_loss_type` | mse | mse / nll |
| `max_transitions` | null | Demo 加载数量上限 |
| `storage_device` | auto | auto / cpu / cuda，cuda 需要 CUDA learner |

### 5. 常用命令

在项目本地激活环境后运行。

```bash
source .venv/bin/activate
# SDC 回放与验证
python scripts/extract_human_demos.py --maps data/waymo_demo_sample/compatible_dt03 --goal-source gt_map --output output/demo_sdc.pt

# 从原始 native 地图补建多车路线、提取和分片（最多 0.5h）
python scripts/extract_human_demos.py   --native-source data/waymo_demo_sample/native_converted   --native-reader ~/projects/PufferDrive3.0_waymo_native/data_utils/mirror_map_bin.py   --route-builder ~/projects/PufferDrive3.0_waymo_audit/data_utils/build_womd_vehicle_routes.py   --maps output/demo_maps_dt03 --stride 3 --agents all --goal-source gt_map   --shard-size 100000 --max-hours 0.5 --output output/demo_05h

# 纯 RLPD
opengigaflow train fastdsac.enabled=true fastdsac.demo_replay.enabled=true   fastdsac.demo_replay.path=output/demo_05h fastdsac.demo_replay.bc_weight=0   fastdsac.demo_replay.storage_device=auto swanlab=true swanlab_project=opengigaflow run_name=rlpd-fastdsac-05h

# RLPD + Q-Filtered BC
opengigaflow train fastdsac.enabled=true fastdsac.demo_replay.enabled=true   fastdsac.demo_replay.path=output/demo_05h fastdsac.demo_replay.bc_weight=0.1   fastdsac.demo_replay.bc_q_filter=true fastdsac.demo_replay.storage_device=auto   swanlab=true swanlab_project=opengigaflow run_name=rlpd-fastdsac-bc-05h

# 纯在线 FastDSAC
opengigaflow train fastdsac.enabled=true fastdsac.demo_replay.enabled=false   swanlab=true swanlab_project=opengigaflow run_name=fastdsac-online

# 单元测试
python -m pytest tests/unit_tests/test_fastdsac_demo_replay.py -q
python -m pytest tests/unit_tests -q
```

五场景对比报告（本地）：`output/step1_delivery_gt.json`、`output/step1_delivery_gt_map.json`、`output/step1_delivery_all/report.json`。

### 6. 本地验证结果

- 486 项单元测试分三批及 CUDA BC 编译专项执行，481 项通过、5 项按自身条件跳过。其中 DemoReplayBuffer 专项 34 项全部通过，覆盖 CPU / auto / CUDA 驻留、PER 隔离、MSE/NLL 掩码归约、额外 Critic 前向次数及编译调度。RTX 4060 Laptop GPU 上实际执行 torch.compile 的 Q-Filtered BC 更新通过。
- 三组本地 CPU 端到端训练（纯 RLPD、RLPD + BC、纯在线）均完成 144 agent-steps、8 次 Critic 更新、8 次 Actor 更新，并保存 checkpoint；RLPD 组 Demo 占比 0.5，BC 组诊断损失为 0.08858。使用最终分片目录 `output/step1_delivery_all`。
- 0.001 小时截断验证得到 12 条 transition；保留的多车数据按完整轨迹优先分到五个分片，单片上限为 200 条。
- 仿真 rollout golden 通过。原 PPO train golden 在本地 Torch 2.13 / 原生 CPU 运行出现指标偏差；使用 HEAD 的 PPO 源码复现完全相同的偏差。仓库 golden 固定 Torch 2.11 CPU 与 QEMU Haswell，本地缺少对应环境，尚未通过该项 golden 检查。保留原 golden 数值。
- 全部数据构建、训练与验证均在本地 WSL 执行。4090 大 batch 的 SPS 和显存占用等待目标硬件测量。

## Waymo SDC-only 三档人类驾驶数据（dt=0.3s）

数据根目录为 `data/waymo_sdc_demos_dt03/`。使用 `--agents sdc --goal-source gt_map --stride 3`，按完整保留轨迹段边界构建严格前缀嵌套的 10min、30min 和 3h 数据。来源包括实验室服务器两个真实 native 工作目录和原始 WOMD training TFRecord，本地 WSL 完成地图转换、提取与闭环回放验证。

| 档位 | 扫描场景 | 有效 SDC | 保留率 | transitions | 实际时长（h） | ADE（m） | FDE（m） | 碰撞 / 出界 / 红灯 / 停牌违规率 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 10min | 92 | 71 | 77.17% | 1990 | 0.165833 | 0.0992 | 0.2062 | 均为 0% |
| 30min | 300 | 210 | 70.00% | 6004 | 0.500333 | 0.1041 | 0.2071 | 均为 0% |
| 3h | 2119 | 1293 | 61.02% | 35994 | 2.999500 | 0.1058 | 0.2300 | 均为 0% |

- `fastdsac.demo_replay.path` 可分别设置为 `data/waymo_sdc_demos_dt03/tiers/10min`、`data/waymo_sdc_demos_dt03/tiers/30min`、`data/waymo_sdc_demos_dt03/tiers/3h`。
- 三档均通过 `DemoReplayBuffer` 本地 CPU 加载验证，dt=0.3、obs_dim=824、act_dim=2、有限值、严格文件前缀及 n_steps=3 轨迹边界均匹配。
- HR-PPO 的离散 BC 锚点直接复用同一档位的 `observations` 和 `actions`。通过原生 4×3 jerk 动作表将连续动作映射为离散类别，使用相应地图进行评估。
- 数据字典、动作分布、筛选口径、逐场景来源和 30h 续跑说明见 [README](data/waymo_sdc_demos_dt03/README.md) 和 [manifest](data/waymo_sdc_demos_dt03/manifest.json)。

## HR-PPO 离散 BC 锚点适配

BC 使用与 RLPD-FastDSAC 相同的 `data/waymo_sdc_demos_dt03/tiers/{10min,30min,3h}`。按照物理 jerk 最近邻生成 12 类标签，按 `episode_id` 划分训练集和验证集。模型复用 `DriveBackbone` 与 PPO actor head，保存验证损失最低的一轮。观测的 `[11:29]` 为 18 个 reward conditioning 数值，训练时从演示数据读取标称值，PPO 更新时可在锚点输入副本中恢复这些值。

| 配置（`train.bc_anchor.*`） | 默认值 | 含义 |
| --- | --- | --- |
| `enabled` | `false` | 启用冻结锚点，需 `policy.action_type=discrete` |
| `checkpoint_path` | `null` | BC 权重路径 |
| `kl_coef` | `0.1` | KL 权重 |
| `kl_coef_end` / `kl_coef_anneal_steps` | `null` | 可选线性退火终点及全局 agent 步数 |
| `kl_direction` | `forward` | `KL(anchor || policy)`，亦支持 `reverse` |
| `reset_reward_conditioning` | `true` | 恢复锚点训练时的标称 conditioning |

正式训练示例（4090，依次训练）：

```bash
source .venv/bin/activate
for tier in 10min 30min 3h; do
  python scripts/train_bc_anchor.py --data-dir data/waymo_sdc_demos_dt03/tiers/$tier \
    --output models/bc_anchors/$tier.pt --device cuda --max-epochs 100 --val-patience 10 --seed 42
done
```

在同一 PPO 环境配置下启动 HR-PPO（沿用本仓库当前 1T 公共训练调度）：

```bash
export SWANLAB_LOGDIR=./swanlog
for tier in 10min 30min 3h; do
  run_name=HR-PPO-${tier}-kl0.1-seed42-$(date +%Y%m%d-%H%M%S)
  python -m opengigaflow.rl train policy.action_type=discrete fastdsac.enabled=false \
    train.bc_anchor.enabled=true train.bc_anchor.checkpoint_path=models/bc_anchors/$tier.pt \
    train.bc_anchor.kl_coef=0.1 train.seed=42 train.total_timesteps=1000000000000 \
    swanlab=true swanlab_project=opengigaflow \
    run_name=$run_name train.data_dir=experiments/$run_name
done
```

日志包含 `losses/bc_kl_loss`、`losses/bc_kl_weighted`、`losses/bc_anchor_entropy`、`losses/bc_kl_coef`。本地 10min 演示训练 5 轮，训练 loss 从 1.760077 降至 0.868080，最佳验证 loss 0.977728（第 3 轮），准确率 61.58%。

本地新增单元测试 8 项通过。CPU 上使用真实 Drive 环境各运行 32 agent steps（2 次 PPO 更新），HR-PPO 的 KL 从 1.495586 降到 1.423589，锚点熵从 0.991733 到 0.992877，最终加权 KL 为 0.142359。纯 PPO 完成两次更新，日志中没有 BC 字段。本地缺少 TensorBoard，短程运行通过自定义本地日志记录器读取指标。多卡 DDP 尚未实机运行。
按固定 48 步计划先运行 32 步后重启，HR-PPO 成功恢复第 2 轮，完成第 3 轮（48 步），继续记录 KL 和锚点熵。
