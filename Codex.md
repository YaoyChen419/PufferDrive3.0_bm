# FastDSAC 接入方案与改动记录

当前分支为 `debug/FastDSAC`，OpenGigaFlow 起点为 `cda8d31`。本文件记录当前方案、各步完成情况和仍需确认的事项。

## 接入边界

- 先接原始 FastDSAC 的 critic 目标与损失、actor 和温度损失、更新频率、target 软更新及均匀回放规则。`BaseArgs` 的原始默认值保留。运行配置沿用 3.0 的设备、精度、编译开关和梯度裁剪上限。
- 原始来源为 `luge66/FastDSAC@7c916b430d474ee80df0dc391ddfd1c90c50bbe0`。SPiCED 的 `02f748e3` 用于对照此前的原始算法提取。3.0 网络直接使用原始 Actor 和双分布 Q 头。
- 当前 FastDSAC 复用 3.0 的前馈 DriveBackbone。Actor 与 Critic 各持有一套主干，Q1 和 Q2 共用 Critic 的主干。
- 沿用作者的目录、配置层级、训练与评估入口。PPO 默认启用作者已有的连续策略。FastDSAC 只在需要的位置追加专属字段和入口。

## 3.0 环境与配置

环境步长已经在 `opengigaflow/config/opengigaflow.yaml` 的 `env.dt` 中设为 `0.3` 秒。它是 Hydra 配置的默认值，可通过 CLI 覆盖。FastDSAC 直接从现有环境工厂读取生效的 `env` 和 `vec`，配置中只保留一处步长来源。调试时查看运行目录中 `fastdsac_model.pt` 保存的配置和实际参数。

| 所在配置段 | 3.0 当前设置 | 接入时的处理 |
|---|---|---|
| `env` | `simulation_mode: gigaflow`、`dt: 0.3`、`scenario_length: 1200`，开启首局错峰和提前结束 | 沿用当前地图、奖励、步长与重置规则。完整场景上限对应 `1200 × 0.3 = 360` 模拟秒。 |
| `vec` | 多进程环境要求 worker 数与 Drive 实例数相等，`batch_size` 表示每次接收的 worker 数 | 单卡调试时通过现有 `vec.*` 参数设置并行规模，实例默认值继续留在作者配置原处。 |
| `policy` | Drive 接收纵向与横向两维归一化 jerk | PPO 默认使用连续高斯策略。PPO 和 FastDSAC 均从环境动作空间读取维度、范围和 dtype。 |
| `train` | PPO 的 `bptt_horizon: 128` 用于 rollout 和 GAE | FastDSAC 按原始单步 TD 定义样本。 |

3.0 把重置前观测和上一动作的回报一起返回，同时清零下一动作的 mask。FastDSAC 采集时按 agent ID 配对动作与回报，单独判断这条样本是否有效。真实终止停止 bootstrap，时间截断使用 3.0 返回的重置前观测。重置后的第一帧作为下一次采集的起点。

3.0 现有样本筛选服务于 PPO，依据本轮 rollout 的 advantage。原始 FastDSAC 首阶段使用均匀回放。后续要引入优先回放时，再确定优先级、样本单位和是否需要时序片段。

## 按作者版式追加
代码注释一律使用英文
| 路径 | 拟新增内容 |
|---|---|
| `opengigaflow/config/opengigaflow.yaml` | 顶层 `fastdsac:` 默认关闭，支持显式覆盖采集轮转数、名义学习批量和每槽回放容量。 |
| `opengigaflow/config_schema.py` | 追加 FastDSAC 配置字段和专属校验。继续复用当前环境、向量和资源校验。 |
| `opengigaflow/rl.py` | 在现有训练入口派发 FastDSAC，复用配置、环境工厂和运行目录，完成后保存 Actor、Critic 和目标 Critic。 |
| `opengigaflow/fast_dsac.py` | 保留原始学习计算、网络头、回放和许可，按 Actor、Critic 两支管理参数和梯度。 |
| `opengigaflow/ocean/torch.py` | 复用 DriveBackbone，新增 FastDSAC 的 Actor 和 Critic 包装及构造入口。 |

## 执行顺序

1. **配置和算法核心。** 按表新增字段和入口，逐项对照原始损失、更新调度与默认值。网络待接期间，FastDSAC 入口给出明确状态。
2. **3.0 采样与回放接口。** 复用环境收发，核对普通步骤、真实终止、时间截断和重置后的第一帧。单卡并行规模和回放内存按 3.0 的实际观测维度计算。任何运行时容量覆盖都在调试配置里显式记录。
3. **两套前馈主干。** 按 3.0 的网络配置构造 Actor 和 Critic 的主干，连接原始三个头，核对二维连续动作和两支各自的更新。
4. **按结果再改组件。** 依据实际问题，每次只改一项。优先回放、时序长度和新版编码器分别记录改动原因与结果。

## FastDSAC 环境接口方案

### 复用现有入口

在 `opengigaflow/rl.py` 的 FastDSAC 训练段接入采集。复用 `load_env`、`vecenv.async_reset`、`recv`、`send` 和 `close`。从规范化后的 YAML 继承 `env` 和 `vec`，沿用 `env.dt=0.3`、现有奖励、地图和重置规则。让向量工厂处理 `vec.num_workers=auto` 和 `vec.batch_size=auto`。二维连续 jerk 的维度、范围和 dtype 从 `single_action_space` 读取，观测布局从 `single_observation_space` 读取。PPO、模拟器、动作解码和向量后端保持现有实现。

### 采集与回报配对

`recv()` 返回观测、奖励、终止、截断、环境统计、agent ID 和 mask。每次收发按返回的 agent ID 对应同一组 worker。初次收包只得到初始观测。后续用 agent ID 找到上次发送的观测、动作和有效标记，再配对本次奖励和下一观测。共享缓冲需要在 worker 重写前复制仍要保留的数据。

mask 表示当前帧对应的下一动作是否可作为学习样本，上一动作的样本有效性取发送时记录的 mask。盲视和幽灵刹车 agent 也可能被 mask，但环境仍接收一整组动作。采集继续给整组提供策略动作，mask 只控制样本入库。回放保存裁剪前的策略采样动作。奖励直接使用 3.0 的返回值，归一化由原始学习器配置决定。

| 环境返回 | 采集与回放处理 |
|---|---|
| 普通一步，上一动作有效 | 写入当前回报和下一观测，`done=False`、`truncation=False`。 |
| 真实终止，包括同时出现终止与截断 | 写入上一动作的最后一条有效经验，`done=True`、`truncation=False`。真实终止优先，停止 bootstrap。 |
| 场景提前结束、到时或地图重采样，且未真实终止 | 写入上一动作的有效经验，`done=True`、`truncation=True`，使用这一帧的重置前观测做 bootstrap。下一帧才是新场景起点。 |
| 初次收包、只执行重置的收包、上一动作无效 | 当前观测可作后续采集起点。没有有效的上一动作和回报可写入回放。 |

### 回放与训练时钟

采集输出沿用学习器既有 TensorDict 字段：根层为 `observations` 和 `actions`，`next` 下为 `observations`、`rewards`、`dones`、`truncations`。Drive 单步回放直接使用标量折扣 `gamma`。agent ID 只用于配对和回放写入。

原始均匀回放按 agent 槽位整批写入，并从每个槽位均匀抽取历史。3.0 每包的有效样本量会变化。建议在平台侧为每个 agent 槽位单独记录写入位置和有效条数，在有数据的槽位上沿用等额、槽内均匀抽样。空槽排除在抽样外，记录参与抽样的槽位数和实际训练条数。完全有效时，用同样的抽样数量核对与原始回放的对应关系。若实际训练需要固定批量补齐或全局均匀抽样，先单独评估它对样本权重的影响。

学习时钟以所有 worker 各完成一次收包轮转为单位；预热条件和每轮梯度更新次数沿用原始 FastDSAC。分别记录收包槽位、有效入库经验、实际学习样本和梯度更新次数。接入时核对初始收包、重置帧、空回放及学习率调度的计数，避免把一次部分收包当成一次完整更新周期。

真实运行前按槽位数和观测维度显式配置回放容量。以 16 worker、每 worker 1,024 个槽位、默认观测 824 维为例，两份 FP32 观测每保留 128 步约占 12.88 GiB。原始 `buffer_size=51200` 在该规模下仅这两份观测就约占 5.03 TiB。原始算法默认值保留。本阶段先用小环境和少量经验验证接口，4090 实训的容量覆盖单独确定并记录。

### 回放与时钟的实际差异

`FastDSACReplay` 复用原始回放的存储字段，给每个 agent 槽位独立记录有效长度和写入位置。按原版的 `max(1, batch_size // num_agents)` 给每个有数据的槽位分配同样的抽样数，槽内均匀有放回抽样。空槽跳过，所以实际学习批量可能小于名义批量。当前 3.0 适配支持对称观测、单步 TD 和原始默认关闭的奖励归一化。

单组和多组都沿用 3.0 的顺序。每收到一组数据，就用当前策略发送该组的下一步动作，完整轮转收齐后才执行 FastDSAC 更新。更新前已经发送的动作继续使用旧权重，观测沿用 3.0 的原始编码输入。收完最后一轮也照常发送，步数和回放只计入已经收回的数据。初始收包不计训练步。预热判断仍为 `global_step > learning_starts`，每轮更新次数和学习率调度时机沿用原版。预热期间调度器先于第一次优化器更新，PyTorch 会提示这一顺序，当前保留原行为。

### 验证顺序

1. 用两组轮转收包检查 agent ID 配对，覆盖普通一步、真实终止、截断、同时终止与截断、重置和 mask 无效的情况。
2. 用少量 3.0 环境采集，核对二维动作、真实重置前观测、样本字段，以及部分收包与完整轮转的计数。固定动作只用于这一步验证。
3. 对接少量真实回放经验，核对梯度归属、裁剪、目标网络更新和模型保存。4090 上的正式训练规模另行验证。

## 连续动作与环境边界

- 3.0 原有的连续 PPO 从高斯分布采样，用原始动作计算对数概率并保存到 rollout。发送时才按 Drive 的动作空间裁剪。当前默认启用这条训练路径。
- FastDSAC 的采集使用相同的发送规则，回放写入裁剪前的策略采样动作。学习器内部沿用原始高斯采样、对数概率和 Q 计算。
- Drive 接收形状为 `[agent_batch, 2]` 的 FP32 动作，纵向和横向 jerk 都在 `[-1, 1]` 内。物理量解码、`env.dt`、奖励、终止和重置由 3.0 环境处理。
- 评估默认的 `mean` 对连续策略取高斯均值。CARLA 和 nuPlan 在动作出口使用同一动作空间约束。已有的离散 checkpoint 按其保存的配置加载，继续使用离散动作表。

## Actor／Critic 双主干

默认观测为 824 维。Actor 和 Critic 各用一套 3.0 DriveBackbone，各自输出 1024 维特征，层数和宽度读取现有 `policy` 配置。Actor 使用原始高斯头，生成环境要求的二维连续 jerk。采集层按动作空间裁剪并发送 FP32 动作。回放保存裁剪前的策略采样动作。Critic 把自己的观测特征与动作拼接，交给独立的 Q1 和 Q2。目标 Critic 持有独立的主干和双 Q 副本。

- Critic 阶段更新 Critic 主干和 Q1/Q2，三者作为一组裁剪。
- Actor 阶段更新 Actor 主干和策略头，二者作为一组裁剪。Critic 参数固定，保留 Q 对动作的梯度。
- 两组沿用 `train.max_grad_norm`，默认 0.5。原始三个头的层数、损失公式、更新时钟和 PPO 路径保持原样。
- 运行入口保留 3.0 有效槽位计数和交通控制类别，沿用 BF16 主干和 FP32 输出头。回放容量可用 `fastdsac.buffer_size` 显式配置，实际参数随模型保存。

### 三套独立主干

Actor、Q1 和 Q2 分别构造一套 3.0 DriveBackbone，各自接原始 FastDSAC 头。两个 Q 的目标副本也分别保留自己的主干。Actor 整支使用 0.5 梯度上限，两个 Q 的主干及输出头合并计算范数，共用一个 0.5 上限。Actor 阶段继续固定两条 Critic 支路，只通过 Q 对动作的梯度更新 Actor。环境仍接收范围内的二维 FP32 连续动作。

切换行 `# critic_factory = independent_critic_factory` 位于 `opengigaflow/ocean/torch.py` 的 `build_fastdsac_drive` 内。当前默认运行 Actor／Critic 双主干。

## FastDSAC 训练日志和终端面板

- 训练使用 3.0 的 SwanLab、TensorBoard 和终端面板。沿用现有开关、运行名和输出目录。运行目录保存 config.yaml，FastDSAC 模型和远端配置记录学习器实际参数。
- environment/ 指标直接来自 Drive 的 infos。PPO 和 FastDSAC 共用 3.0 的字段展开、episode 加权和窗口归约。距离和违规先按窗口求和，再按 3.0 的分母生成比率。只用于终端的窗口总量继续从曲线中排除。
- 日志横轴和 SPS 使用走过的 agent 槽位数。FastDSAC 首次重置收包不计步，每完成一轮全 worker 收发后加上总槽位数。FastDSAC 面板把进度记作 Round，预计剩余时间根据目标轮数换算出的总 agent-step 计算。
- fastdsac/ 报告累计有效经验、累计抽样条数和 Critic 更新次数。losses/fastdsac/ 记录发布窗口内最近一次更新轮的原始学习指标。预热期间没有损失点。learning_rate/ 分别记录 Actor、Critic 和温度优化器的当前学习率。
- 面板沿用 CPU、GPU、DRAM 和 VRAM 采样，计时分为 Collect 和 Train。当前没有 FastDSAC 模型 FLOPs 估算，省略 MFU。日志观察原有收发和更新流程，奖励、样本有效性、学习时钟和学习计算沿用当前实现。

## FastDSAC 定期保存与续训

- fastdsac.checkpoint_format 默认 full，可设为 weights 跳过 trainer_state.pt 和回放序列化，保留评估权重及最佳模型。该模式产物用于评估，续训需要已有的完整存档。
- train.checkpoint_interval 按完整采集轮次计算。每到间隔和本次训练结束保存 trainer_state.pt 与 models/fastdsac_model.pt，保留最新版本。本次退出时同步生成运行目录下的 fastdsac_model.pt，评估入口沿用原路径。
- 同一 train.data_dir 重新启动会自动恢复，也可用 train.resume_state_path 指定存档。续训沿用存档的环境、网络、回放和总轮数。本次只跑若干轮时，用 train.stop_after_epochs 限制本次运行。
- trainer_state.pt 保存模型和目标网络、三个优化器及调度器、梯度缩放器、Q 标准差统计、回放内容及位置、训练计数和 RNG 状态。存档写完再替换旧文件。回放随完整训练状态存盘，写入时需要为新旧两份训练状态预留空间。
- Drive 从正常重置开始新场景。恢复时丢弃前一进程的在途动作，首次收发仍不计训练步。学习更新的时钟沿用存档中的轮次。

- 定期和结束保存时，按 PPO 的规则用最近已汇总的训练采集 score 比较历史最佳值。仅严格超过才替换 best_models/best_fastdsac_model.pt，文件可直接用于统一评估。trainer_state.pt 同时保存历史最佳分数。跨目录续训时，已有最佳权重随存档一起迁移。单独移动存档时应一并保留 best_models。

## FastDSAC 优先经验回放

- 通过 fastdsac.per.enabled=true 开启。默认关闭，保留均匀回放。PER 默认 alpha=0.4、beta0=0.4、epsilon=1e-6。beta 按完成的采集轮次占目标轮次的比例升至 1。
- 各有数据的 agent 槽位沿用原样本配额。槽内按优先级有放回抽取单条有效 transition，继续做单步 TD。新入库的位置使用历史最大优先质量，重复抽中的位置取本批最大新质量。
- 优先级信号取本次 Critic 前向中两个 Q 的绝对均值 TD 残差的平均。整个回放池共用一张累计优先级权重表，每次按全池概率有放回抽取起点。用全池有效条数 N 和起点抽样概率 P 计算 (N × P)^(-beta)，权重只用于 Critic 两支逐样本损失归约。Actor 和温度共用这批观测，沿用各自原有的均值归约。
- 每次 Critic 更新只计算一次双 Q 和目标。随后回写优先级，再按原有频率更新 Actor 和温度。训练日志记录 fastdsac/per_beta。续训保存并恢复优先质量、历史最大质量和退火进度。已有均匀回放存档仍可按原模式恢复。

## 时序目标与训练间隔

- 暂保留 FastDSAC 单步 TD。底层 Critic 支持按实际步数计算 gamma 的幂。后续若接入 3-step，均匀回放和 PER 共用连续样本构造。必须检查同一 agent 的环境步是否连续，处理 mask 中断、真实终止和时间截断。默认 dt=0.3 秒时，3-step 直接使用奖励的窗口为 0.9 秒。PPO 则在 128 格 rollout 内计算 GAE。
- PPO 每攒齐一个 rollout 计算一次 GAE 和 advantage 筛选，再对保留样本随机重排并训练 3 遍。FastDSAC 每完成一次全 worker 收发轮转，在预热后进行 2 次抽样和 Critic 更新，其中第二批还用于 Actor 和温度。PER 每次 Critic 更新后回写该批优先级。
- 以 16 worker × 1024 槽位、vec.batch_size=auto 为例。每次收包 8 个 worker，2 次收包完成 1 轮，对应 16384 个采集槽位。128 轮累计 2097152 个槽位。按 PPO 实测的 masked_fraction=0.271、kept_fraction=0.906、优化器批量 32768 和残批处理估算，PPO 约做 126 次优化器更新，Actor 和 Critic 的样本复用率各约 1.97。FastDSAC 在预热后、槽位均有数据、学习批量 32768 时，对应 256 次 Critic 和 128 次 Actor 更新，样本复用率为 4 和 2。PER 开启时抽样与回写各 256 次。
- 做对照时使用相同采集槽位数作为分母，分别报告实际 Critic 和 Actor 样本量、更新次数及 SPS。16 worker 时，FastDSAC 将学习批量设为 16384 可把 Critic 样本复用率降到约 2，Actor 则约为 1。更改学习批量会改变每次计算规模，更新触发频率保持原规则。筛选和抽样次数按各自环节报告。

## 维护与改动摘要

每次动手前读项目根目录的 `AGENTS.md` 和 `CLAUDE.md`，以当前分支的解释和操作细则为准。每次改动完成后，在此处追加一条记录，写明日期、涉及文件、改动内容、验证结果和待确认事项。

| 日期 | 涉及文件 | 改动摘要 | 验证与状态 |
|---|---|---|---|
| 2026-11-30 | `Codex.md` | 建立 FastDSAC 分区方案。记录 `env.dt=0.3` 的配置来源、原始算法边界及 Mode B 网络接入顺序。 | 已读仓库操作说明并核对 YAML。现有 SwanLab 工作区改动已保留，FastDSAC 实现待开始。 |
| 2026-11-30 | `opengigaflow/config/opengigaflow.yaml`、`opengigaflow/config_schema.py`、`opengigaflow/rl.py`、`opengigaflow/fast_dsac.py`、`opengigaflow/fast_dsac.LICENSE`、`pyproject.toml`、`MANIFEST.in` | 完成第一阶段。追加默认关闭的 `fastdsac.enabled` 和独立训练入口，引入原始默认参数、均匀回放、归一化、损失及更新逻辑，并留出 actor、critic 网络工厂接口。环境用当前 `env` 和 `vec` 配置，`env.dt` 默认 `0.3` 秒。 | 源码比对确认原始参数、回放、归一化及损失计算一致。定点验证通过 Hydra 默认值与覆盖、PPO 与 FastDSAC 派发、CPU 回放与 critic、actor、温度及 target 更新。入口在网络和采集适配接通前明确停止。未启动模拟训练。 |
| 2026-11-30 | `Codex.md` | 补充 3.0 环境接口方案，明确动作与回报配对、终止和截断、回放适配以及训练时钟。 | 已核对向量收发、C 重置、Python 重采样和原始回放源码。本轮只更新方案。 |
| 2026-11-30 | `opengigaflow/rl.py`、`Codex.md` | 完成环境接入第 1 步。FastDSAC 采集按 3.0 的 agent ID 配对动作与回报，发送整组连续动作。动作在发送边界按环境范围裁剪，该阶段回放字段保存实际传入环境的动作。当前口径见「连续动作与环境边界」。按发送时的 mask 决定样本有效性，真实终止优先于截断，保留重置前观测。沿用 3.0 的原始奖励。 | CPU 两组轮转收包验证通过，覆盖普通步、mask、共享观测覆盖、动作边界、终止、截断和重置。真实模拟器、回放写入和训练时钟待接，Mode B 网络留到后续。 |
| 2026-11-30 | `opengigaflow/fast_dsac.py`、`opengigaflow/rl.py`、`Codex.md` | 完成环境接入第 2 步。接通有效样本均匀回放及完整轮转的预热、抽样、更新和调度。记录空槽处理、原始策略返回值和多组收发时序。 | CPU 验证通过空回放、环形覆盖、单组及双组时钟、替身网络闭环更新。原始算法函数和默认值经源码对照一致。Mode B、真实模拟器和 CUDA 待接通后验证。 |
| 2026-11-30 | `opengigaflow/rl.py`、`Codex.md` | 单组和多组均对齐 3.0 的收发顺序。每组收包后先发送动作，完整轮转结束再更新。 | CPU 定点验证通过单组、双组的逐组收发、权重生效时机、最后一轮发送及更新次数。 |
| 2026-11-30 | `opengigaflow/ocean/torch.py`、`opengigaflow/fast_dsac.py`、`opengigaflow/rl.py`、FastDSAC 配置、`Codex.md` | 接入一个 3.0 共享主干和原始 Actor／Q1／Q2，Actor 与 Critic 的梯度都更新共享主干，各阶段按默认 0.5 裁剪。训练使用原入口，保存模型和生效参数。 | 本机 4060、两个真实 worker、BF16 主干与 FP32 头跑通。关闭编译时完成 896 agent-step、6 次 Critic 和 3 次 Actor 更新，核对两阶段梯度、目标网络及保存。开启编译和融合槽位编码时完成 768 agent-step、2 次 Critic 和 1 次 Actor 更新。4090 正式规模待验证。 |
| 2026-11-30 | `opengigaflow/ocean/torch.py`、`opengigaflow/fast_dsac.py`、`opengigaflow/rl.py`、`Codex.md` | 采用方案二。Actor 和 Critic 各用一套 3.0 主干，Q1/Q2 共用 Critic 主干。两支分别裁剪，保存两个在线主干。 | 本机 4060、两个真实 worker 完成 768 agent-step、2 次 Critic 和 1 次 Actor 更新。确认所有发出的动作是范围内的二维 FP32，两支参数独立更新。验证关闭编译，融合编码保持开启。 |
| 2026-11-30 | `opengigaflow/ocean/torch.py`、`Codex.md` | 增加 Actor、Q1 和 Q2 各自独立的三主干接法。切换行保留为注释，双 Q 梯度合并裁剪。 | 在验证进程内启用三主干，本机 4060、两个真实 worker 完成 768 agent-step、2 次 Critic 和 1 次 Actor 更新。确认三套主干参数独立、目标 Critic 两套主干、联合裁剪和二维 FP32 动作。验证关闭编译，融合编码保持开启。 |
| 2026-12-01 | `opengigaflow/config/opengigaflow.yaml`、`rl.py`、`pytorch.py`、CARLA／nuPlan 动作出口、`tests/unit_tests/test_action_selection.py` | PPO 默认启用连续策略。PPO、FastDSAC、评估和联仿在动作出口按 Drive 动作空间裁剪。PPO 保留原始采样和对数概率，当时的 FastDSAC 回放保留发送动作。当前口径见「连续动作与环境边界」。评估的 `mean` 支持连续高斯策略。 | 真实 Drive 环境，CPU PPO 完成 512 agent-step 并保存模型，`selfplay_fast` 默认 `mean` 完成 1 场、500 步并输出指标。RTX 4060 上 FastDSAC 完成 768 agent-step、2 次 Critic 和 1 次 Actor 更新，634 条有效经验，损失有限并保存模型。逐批核对三条路径的二维 FP32 动作和范围，核对旧 checkpoint 的离散配置恢复。短跑关闭编译，CARLA／nuPlan 已核对语法，待联仿实跑。 |
| 2026-12-01 | opengigaflow/rl.py、Codex.md | FastDSAC 复用 3.0 的日志后端、环境指标归约和终端面板。修正 PPO 和 FastDSAC 共用的指标展开函数引用。用 agent-step 作为日志横轴，按轮次显示采集进度。分别记录算法损失、三组学习率及回放计数。 | RTX 4060 上两次真实 Drive 短跑均完成 768 agent-step、2 次 Critic 和 1 次 Actor 更新。核对 episode 加权、真实完成回合的距离和违规指标、最终日志步数及两路输出一致。日志后端通过本地记录器验证，未上传，也未生成 TensorBoard 事件文件。短跑关闭编译。审查后清理临时训练目录。 |
| 2026-12-01 | opengigaflow/rl.py、fast_dsac.py、ocean/torch.py、评估配置与回放、viz.py | 同一个 opengigaflow eval <benchmark> load_model_path=<checkpoint> 入口按权重内容加载 PPO 或 FastDSAC。FastDSAC 复用训练用的 Actor 构造与原始高斯参数。配置随模型目录读取，旧 FastDSAC 独立模型可读取内嵌配置。沿用 3.0 的动作选择、环境、指标和回放。回放缺省状态价值时显示短横线。 | RTX 4060 短跑保存 FastDSAC checkpoint，CPU 下验证带 config.yaml 和独立 checkpoint 均可完成 selfplay_fast，仓库旧离散 PPO 也通过同一入口。各运行 1 场、500 步。核对 mean、mode、sample 的高斯动作和对数概率，确认可生成 FastDSAC HTML 回放。验证关闭编译，临时产物已清理。 |
| 2026-12-01 | opengigaflow/rl.py、opengigaflow/fast_dsac.py | FastDSAC 复用训练平台的 checkpoint 间隔、阶段停止和续训入口。恢复学习器、回放、轮次和随机状态，并从 Drive 正常重置。 | RTX 4060 上真实 Drive 短跑在第 5、10、12 轮保存，从第 12 轮显式恢复到第 13 轮，再同目录自动恢复到第 14 轮。最终 896 agent-step、6 次 Critic 更新。核对回放、采集 Actor、温度、优化器、调度进度、Q 标准差和 CPU／CUDA RNG。验证关闭编译，临时产物已清理。 |
| 2026-12-01 | opengigaflow/rl.py、Codex.md | FastDSAC 按 PPO 的训练采集 score 保存最佳评估权重，保留一个 best 模型。续训继承最佳分数，跨目录恢复时继承已有权重。 | RTX 4060 真实 Drive 短跑，使用固定的日志输入验证缺分、持平、回落和刷新。第 8 轮首次保存，第 12、13 轮未替换，第 14 轮刷新。核对统一评估配置可识别最佳权重，临时产物已清理。 |
| 2026-12-01 | opengigaflow/fast_dsac.py、rl.py、FastDSAC 配置 | 增加默认关闭的槽内 PER 与 Critic 损失加权。三支共用优先批，复用 Critic 前向的双 Q 残差更新优先级。保存并恢复回放优先级和 beta 进度。 | CPU 核对抽样概率、权重和重复索引回写。固定 Critic 参数后，对照确认权重仅改变 Critic 损失，网络前向次数一致。RTX 4060 上真实 Drive 通过均匀回放、PER 与续训，续训累计 896 agent-step、6 次 Critic 更新。默认编译路径完成 768 agent-step、2 次 Critic 和 1 次 Actor 更新。临时训练产物已清理。 |
| 2026-12-01 | opengigaflow/rl.py、opengigaflow/fast_dsac.py、opengigaflow/ocean/torch.py | FastDSAC 接入平台 compile_mode、GPU NUMA 绑核、收包线程亲和性及观测内存锁页。以实际学习批次计算 Actor、双 Q 和目标 Q 的矩阵乘法量，沿用 PPO 的 BF16 GPU 峰值口径记录 MFU、MFU_rollout、MFU_train。保留两种算法原有的 FP32 矩阵乘精度设置。 | RTX 4060 真实 Drive 测到锁页注册、default 编译和三项 MFU，完成 768 agent-step、2 次 Critic 和 1 次 Actor 更新。本机 WSL 未报告 GPU NUMA 节点，核对后端绑核接口和回退分支。临时产物已清理。 |
| 2026-12-01 | FastDSAC 配置、opengigaflow/rl.py、Codex.md | 增加权重存档模式，保留默认完整存档。 | 核对 Hydra 配置、普通和最佳评估权重加载，验证权重模式跳过回放读取与续训文件写入。 |
| 2026-12-01 | opengigaflow/fast_dsac.py、opengigaflow/rl.py | PER 完成索引及权重计算后释放累计数组。学习更新和优先级回写完成后释放批数据，避免与下次取样叠加。 | 核对固定种子下采样索引、概率权重及回放数据逐项一致，验证上一批在下一次抽样前释放。4090 峰值显存待实测。 |
| 2026-12-01 | opengigaflow/fast_dsac.py、opengigaflow/ocean/torch.py | FastDSAC 的 Actor 更新只计算双 Q 均值，跳过两路标准差。按实际执行的矩阵乘法更新 Actor 阶段 MFU 估算。PPO rollout 的观测由 train.rollout_dtype 决定，当前默认为 FP16。 | CPU 定点对照覆盖共享和独立 Critic 主干，双 Q 均值及动作梯度逐元素一致。确认 Actor 路径不执行标准差分支，Critic 完整前向仍可训练标准差。两种 Actor 路径均通过 torch.compile 的 aot_eager 验证。4090 的编译吞吐待实测。 |
| 2026-12-01 | opengigaflow/fast_dsac.py、opengigaflow/rl.py | FastDSAC 回放按 train.rollout_dtype 保存当前观测和下一观测，采样后转回 FP32。回放容量检查按实际存储字节计算。16 workers、128 步、PER 开启时，默认 FP16 回放约 6.50 GiB，FP32 约 12.94 GiB。 | CPU 对照验证均匀回放、PER、环形覆盖及新旧存档跨精度恢复。FP16 传输输入下，固定种子的整批学习数据、PER 权重和回写值与 FP32 回放逐项一致。4090 峰值待实测。 |
| 2026-12-01 | opengigaflow/fast_dsac.py、opengigaflow/ocean/torch.py、opengigaflow/rl.py、配置 YAML | 新 FastDSAC 训练沿用 3.0 主干，Actor 头和独立的 Q1／Q2 头各用一层隐藏层，宽度读取 policy.actor_hidden_size 和 policy.critic_hidden_size。默认宽度 256，在线参数 7,878,153。fastdsac.total_timesteps 以 agent-step 为单位，向上取整为内部 total_rounds，学习率调度和 PER beta 使用该轮数。空值沿用原默认采集轮数，续训沿用存档预算。旧存档读取原宽头和旧轮数，300M 步的新实验传 fastdsac.total_timesteps=300000000。 | 真实 Drive C 环境的 CPU 短跑设定 705 步，704 步保存后续训，768 步完成，完成 2 次 Critic、1 次 Actor 更新且 PER beta 到 1。确认新旧 Actor 权重均可加载，双 Q 均值路径能传回动作梯度。验证关闭编译，4090 稳态 SPS 与长期 Actor 梯度待测。 |
| 2026-12-01 | opengigaflow/fast_dsac.py、opengigaflow/ocean/torch.py | FastDSAC 从 Drive 动作空间读取边界。用执行动作训练在线 Q，并将 Actor 查询 Q 和 TD 目标动作限制在同一范围内。高斯提议继续提供对数概率和熵。 | CPU 和 CUDA 定点验证覆盖两个 Q 调用、逐维非对称边界及反传。范围内动作保留 Q 梯度，越界动作的 Q 梯度为 0。验证使用替身网络且关闭编译，长期驾驶曲线待测。 |
| 2026-12-01 | opengigaflow/rl.py、opengigaflow/config/opengigaflow.yaml | FastDSAC 复用 PPO 的单卡种子规则。向量环境构造使用 vec.seed 与 train.seed 派生的环境种子，重置使用 train.seed。两条路径默认开启 train.normalize_rewards，共用 sign(r) × log1p(abs(r))。FastDSAC 回放保存原始环境奖励，采样后对学习奖励做变换。面板细分收包、回放写入、推理与发送、学习采样和更新。待办：FastDSAC 的 FP32 matmul 精度固定为 high，PPO 读取 train.tf32 和 train.torch_deterministic。后续再对齐。 | 真实 Drive CPU 短跑完成 960 agent-step 和 8 次 Critic 更新，核对环境初始化和重置种子、原始回放奖励、实际学习奖励及所有新增计时项。验证关闭编译，4090 吞吐待实测。 |
| 2026-12-01 | opengigaflow/fast_dsac.py、opengigaflow/ocean/torch.py、opengigaflow/rl.py | 采集 Actor 只采样动作。Drive 单步回放使用标量折扣，双 Q 共用 Bellman 目标，各自计算分布截断。编译函数返回训练指标和 PER 误差，日志容器写入及优先级回写放在编译区外。 | 固定种子对照验证 CPU 和 CUDA 的动作、损失、梯度范数、更新后参数和 PER 误差逐项一致，覆盖单步、显式多步字段、有无 PER 及两种双 Q 目标选法。aot_eager 验证编译更新。真实 Drive CPU 完成 960 agent-step、8 次 Critic 和 4 次 Actor 更新。4090 默认编译模式的 SPS 待实测。 |
| 2026-12-01 | opengigaflow/rl.py、opengigaflow/config/opengigaflow.yaml | 新 FastDSAC 训练默认与 PPO 共用 train.total_timesteps，fastdsac.total_timesteps 留给单次覆盖。续训沿用存档预算。启动指令只列算法入口及本次偏离 YAML 默认值的配置，调试按需显式传值。 | 定点核对共享默认值、300M agent-step 换算、独立覆盖及新旧存档的预算恢复。 |
| 2026-12-02 | README.md | 补充单卡 FastDSAC 的 300M agent-step 启动示例，说明共用默认配置、SwanLab 和模型输出位置。 | 检查 Bash 语法、配置键及 32 workers 时的预算换算。 |
| 2026-12-02 | README.md | FastDSAC 启动示例为单次训练及其子进程设置 OMP_NUM_THREADS=1。 | 已核对 Bash 命令语法。 |
| 2026-12-02 | opengigaflow/rl.py、opengigaflow/fast_dsac.py、opengigaflow/ocean/torch.py | 按 SPiCED 统一学习端动作表示。Drive 接收限幅后的控制，回放、在线双 Q、Actor 查 Q 和 TD 目标使用各自裁剪前的策略提议。训练存档升级到 v2，避免载入 v1 的限幅动作回放。 | CPU 和 CUDA 定点核对有效槽位、实际发送动作、回放采样、三条 Q 输入和越界提议的动作梯度。使用替身环境及网络，完整训练曲线待测。 |
| 2026-12-02 | opengigaflow/rl.py、README.md | 新 FastDSAC 训练使用原算法的 H → H/2 → H/4 递减输出头。Actor 和 Critic 的 H 分别读取 3.0 的 policy.actor_hidden_size 与 policy.critic_hidden_size，默认均为 256。续训读取存档的头部拓扑和宽度。 | 真实 Drive CPU 短跑完成 768 agent-step、2 次 Critic 和 1 次 Actor 更新。核对 Actor、在线双 Q、目标双 Q 权重形状，确认新权重以及旧单层、旧宽递减权重均可用于评估。长期训练待测。 |
| 2026-12-02 | opengigaflow/config/opengigaflow.yaml、opengigaflow/config_schema.py、opengigaflow/rl.py | 3.0 FastDSAC 新训练从 YAML 读取 log_std 下限 -5、上限 0、初始值 -2。续训保留存档中的探索参数。 | 定点核对 YAML 解析、训练入口传参、Actor 初始化和上下界、参数覆盖及续训兼容。长期训练待测。 |
| 2026-12-02 | opengigaflow/config/opengigaflow.yaml、opengigaflow/config_schema.py、opengigaflow/rl.py | 3.0 FastDSAC 新训练的折扣因子默认设为 0.999。续训读取存档折扣，生效值写入实验配置。 | 核对 PPO 与 FastDSAC 的默认值、FastDSAC 独立覆盖及旧存档折扣恢复。 |
| 2026-12-02 | opengigaflow/config/opengigaflow.yaml、opengigaflow/config_schema.py、opengigaflow/rl.py、opengigaflow/fast_dsac.py、README.md | 接入 Drive FastDSAC n-step。多步采集按 agent 记录真实收包步号，采样沿环形槽读取连续奖励并截短缺步、最新项和回合边界。奖励逐步变换后折扣累计，只取起点观测与末端观测。PER 沿用起点索引和现有双 Q TD 误差。恢复多步存档后为新采集留出步号间隔。默认 1-step，首次多步实验使用 fastdsac.num_steps=3、gamma=0.999。 | CPU 和 CUDA 独立数值对照覆盖 1/3/5-step、终止、截断、缺步、环形覆盖及 PER 起点回写。真实 Drive CPU 3-step PER 由 960 步续训至 1152 步，采得实际长度 1/2/3，验证重置前后步号隔离。长跑和吞吐待测。 |
| 2026-12-02 | opengigaflow/fast_dsac.py | 复核 n-step 计算，使用同一末端索引读取位置与终止标记，省去第二次环形位置运算。 | 在 CPU 与 CUDA 上把真实回放输出送入学习器，按独立公式对照连续三步、终止、截断、缺步及最新样本的 TD 误差和 PER 起点写回。核对单步奖励与单步存档字段。 |
| 2026-12-02 | README.md、opengigaflow/config/opengigaflow.yaml、opengigaflow/rl.py、opengigaflow/fast_dsac.py | 3.0 FastDSAC 每次 Critic 更新固定抽取 32768 条，启动入口拒绝其他批量，README 省略该默认参数。有效槽位不足或无法整除时仍抽齐，槽间尽量均分，余数随机分配。PER 保留槽内概率与原起点回写。 | CPU 和 CUDA 验证均匀回放及 PER 在 1、10007、16384、32768、40000 个有效槽位下都返回 32768 条，核对余数分配、多步样本和 PER 回写。 |
| 2026-12-02 | opengigaflow/config/opengigaflow.yaml、opengigaflow/config_schema.py、opengigaflow/rl.py、opengigaflow/fast_dsac.py | 将目标动作半径公开为 fastdsac.policy_noise，默认 0.001，续训沿用存档值。每次上报复用当轮最后一批 Critic 计算，记录 alpha、bootstrap_fraction、target_log_prob、target_entropy_term、target_entropy_term_abs、target_reward_abs。奖励与熵项按同一批允许 bootstrap 的样本计算，奖励使用进入 TD Target 的值。无可 bootstrap 样本时以 bootstrap_fraction=0 标记。 | 配置默认值、覆盖、非法值和旧存档兼容通过。CPU 和 CUDA 的 1-step、3-step 对照中，原有损失、更新后参数及 PER TD 误差逐项一致。核对诊断数值、空样本、aot_eager 编译和训练循环日志节奏。Drive 长跑中的熵项与奖励比值待测。 |
| 2026-12-02 | opengigaflow/config/opengigaflow.yaml、opengigaflow/config_schema.py、opengigaflow/rl.py | FastDSAC 允许通过 CLI 覆盖 fastdsac.v_min 和 fastdsac.v_max。两者限制 Q 均值，默认 -250.0 和 250.0。续训读取存档范围。 | 核对 Hydra 默认值、覆盖、非法范围、续训参数及双 Q 均值裁剪。 |
| 2026-12-02 | opengigaflow/fast_dsac.py、opengigaflow/ocean/torch.py、opengigaflow/rl.py | 通过现有 FastDSAC 日志上报 log_std_saturation_fraction、mu_saturation_fraction、dq_da_norm。前两项按样本和动作维度统计裁剪前严格越界比例，后一项取 Actor 实际使用的双 Q 聚合值的批均值对策略提议动作的梯度范数。每个日志轮只取最后一次 Actor 更新。普通更新沿用配置的编译方式，诊断批使用 eager 读取中间梯度，复用 Actor 和 Critic 前向。 | CPU、CUDA 小批量核对界内、越界及诊断开关前后的损失和 Actor 更新，验证 CPU aot_eager 与 CUDA default 编译设置。远程训练曲线待验证。 |
| 2026-12-02 | 本地 Drive 短测 | RTX 4060、种子 42、256 个槽位、每次 Critic 抽样 1024 条、3-step PER、关闭编译。两组从头训练，每组 28,672 个 agent-step、101 次 Actor 更新，唯一组间差异为 log_std_max 取 0 或 0.4。 | 两组均在第 32 轮、8192 agent-step 首次归零，之后 81 次 Actor 更新均为零。两路越界比例均为 100%，同期动作梯度仍非零。配置文件与训练公式沿用原设置，临时产物已清理。 |
| 2026-12-02 | 本地 Actor 更新诊断 | 复现两组 Drive 短测，在第 31 轮以同一批观测重放 AdamW 更新并分别替换主干和头部参数。0.4 组的主干特征 RMS 从 10.20 升到 12.38，原始均值和 log_std 的批均值分别从 0.947、0.034 升到 1.404、0.877。 | 原更新重放一致。当前总梯度主要来自 Q 项，范数约 0.274，低于裁剪阈值 0.5。0.4 组仅保留已有优化器状态、将当前梯度置零，均值与 log_std 仍分别有 100% 和 99.9% 越界。仅清零 AdamW 一阶矩、保留当前梯度和二阶矩时，两者越界率为 99.2% 和 37.9%。诊断后清理临时文件。 |
| 2026-12-02 | 本地 Drive 短测 | 沿用种子 42、256 个槽位、Critic 批量 1024、3-step PER、log_std_max=0.4 和关闭编译的配置，仅切换 policy.backbone_layer_norm。该配置同时作用于 Actor、在线 Critic 和目标 Critic。两组均从头跑 28,672 个 agent-step、101 次 Actor 更新。 | 关闭组在第 32 轮归零，连续 81 次为零。开启组 101 次均非零，第 32 轮 Actor 梯度为 0.0386，两路均未越界。结束时 Actor 梯度为 0.00212，均值和 log_std 越界率分别为 100% 和 50%，仍需检查长程表现。临时产物已清理。 |
| 2026-12-02 | 本地 Drive 短测 | 保持 Backbone LayerNorm 开启、log_std_max=0.4、种子 42、256 个槽位、Critic 批量 1024、3-step PER 和关闭编译，仅在临时进程中对比 Actor 均值 clamp 与 tanh。每组从头完成 28,672 个 agent-step 和 101 次 Actor 更新。 | clamp 的均值原始输出梯度从第 47 轮起连续 66 次归零。tanh 组 101 次均非零，结束时降至 2.38×10⁻⁹，而动作梯度为 4.05×10⁻⁴，所有均值分量绝对值仍超过 0.99。永久代码和 YAML 保持原配置，临时产物已清理。 |
| 2026-12-02 | 本地 Drive 短测 | 保持 Backbone LayerNorm 开启、log_std_max=0.4、种子 42、Critic 批量 1024、3-step PER 和关闭编译。对 clamp 与 tanh 均值分别比较 Q 均值范围 ±5 和 ±100，每组 28,672 个 agent-step。 | 两种均值方案各自的 101 条梯度与 Q 诊断记录跨范围逐项一致，监测到的原始在线及目标 Q 均值全部在 ±5 内。clamp 均值梯度 66 次归零，tanh 结束时为 2.38×10⁻⁹，两组结束时均值均贴边。后续沿用原版 clamp 与 Backbone LayerNorm，临时文件已清理。 |
| 2026-12-02 | 本地 Drive 双因素短测 | 补齐均值 Clamp／Tanh 与 log_std Clamp／Sigmoid 的对照。四组保持 Backbone LayerNorm、种子 42、256 个槽位、Critic 批量 1024、3-step PER、Q 均值范围 ±5、log_std 范围 [-5, 0.4]，关闭编译。Sigmoid 在原初始偏置 -2 处对齐输出和一阶导数。各组从头训练 28,672 个 agent-step、101 次 Actor 更新。 | C 组均值仍从第 47 轮连续 66 次归零，D 组均值梯度始终非零，结束时为 9.52×10⁻¹⁰，低于 B 组的 2.38×10⁻⁹。两组 Sigmoid 的标准差输出梯度均未归零，四组结束时均值绝对值超过 0.99 的比例均为 100%。短测未评估长期驾驶表现。实验映射只在临时进程中启用。 |
| 2026-12-02 | 本地 Drive 预热对照 | 保留原版均值和 log_std 的 Clamp，开启 Backbone LayerNorm。种子 42、256 槽位、Critic 批量 1024、3-step PER、Q 均值范围 ±5、log_std 范围 [-5, 0.4]，关闭编译。仅比较 learning_starts=10 和 100，各执行 101 次 Actor 更新。 | 首次更新时回放有效样本为 2508 和 19757。均值输出梯度分别在第 36 和第 35 次 Actor 更新首次归零，之后均持续为零。Actor 总梯度和标准差支路均保持非零，两组结束时均值越界率均为 100%。本地预热延长未缓解均值锁死。临时产物已清理。 |
| 2026-12-02 | 本地 Drive 预热对照 | PPO 的 batch_size=auto 按总槽位数乘 128 步构造首个 rollout。FastDSAC 在 round_index - 1 > learning_starts 时学习，因此本地设 learning_starts=126，让第一次更新对齐第 128 采集轮。其余沿用前两组预热对照。 | 256 槽位在 32,768 个计数步时开始学习，回放有 24,868 条有效经验。均值梯度在第 35 次 Actor 更新、第 162 采集轮首次归零，随后 67 次均为零。两路总梯度口径下 Actor 保持非零，标准差支路保持非零。临时产物已清理。 |
| 2026-12-02 | 本地 Drive Head LayerNorm 对照 | 保持 Backbone LayerNorm、原版 Clamp、learning_starts=126、种子 42、256 个槽位、Critic 批量 1024、3-step PER、Q 均值 ±5、log_std 上限 0.4 和关闭编译。按 3.0 的位置在 FastDSAC 两侧头部的隐藏线性层和 GELU 之间插入 LayerNorm，涵盖 Actor、在线双 Q 和目标双 Q。两组各 58,368 agent-step 和 101 次 Actor 更新。 | 关闭组第 35 次 Actor 更新首次均值归零，连续 67 次为零；开启组推迟到第 88 次，连续 14 次为零。两组末尾均值越界率均为 100%。开启组结束时 log_std 越界率为 0%、关闭组为 50%。开启组第 1 次记录的 Critic 梯度范数为 7.78，超出 0.5 裁剪阈值。该对照合并切换两侧头部，无法单独归因。临时产物已清理，正式实现及 YAML 未改。 |
| 2026-12-02 | FastDSAC 配置、训练入口、README.md | 在 fastdsac 分区将 backbone_layer_norm 默认设为 true。新训练将该值用于 Actor 和 Critic 主干，续训沿用存档中的主干结构。 | 已核对默认值、显式关闭、旧存档与新存档续训取值、PPO 默认值。两侧头部及激活函数仍用原设置。 |
| 2026-12-02 | opengigaflow/fast_dsac.py、opengigaflow/rl.py | 将 BaseArgs.learning_starts 固定为 126。新 FastDSAC 训练首更落在第 128 采集轮，对齐 PPO 自动批量的默认首轮采集长度。续训沿用存档预热值。 | 定点核对实际触发条件及旧存档的取值。32 个环境、每环境 1024 个槽位时，首更对应 4,194,304 agent-step。 |
| 2026-12-02 | 本地 Drive Actor 学习率短测 | 最新 AutoDL 已用 log_std_max=0.4，首次 Actor 总梯度为零出现在 7,503,872 agent-step，两路同时饱和且动作梯度仍非零。保留原版 Clamp、Backbone LayerNorm、learning_starts=126、1-step、PER、Q 均值 ±250 和 policy_noise=0.001。用 256 个槽位和 Critic 批量 1024 从头短测，关闭编译，种子 42，控制 Critic 和温度学习率均为 3e-4，仅对照 Actor 常数学习率。 | 3e-4、1e-4 在第 30、64 次 Actor 更新首次总梯度归零。3e-5 在 200 次内总梯度和均值梯度均未归零；结束时两路越界均为 0，均值输出梯度约 8.17×10⁻⁴。正式训练仍待验证。 |
| 2026-12-02 | FastDSAC 配置、学习器、训练入口、README.md | 新训练可用 fastdsac.actor_learning_rate 设置常数 Actor 学习率。省略时沿用原来的 3e-4。显式覆盖与 Critic 和温度的调度解耦，续训按存档恢复。 | 验证 Hydra 覆盖、非正值与非有限值校验、旧新存档取值，以及 CPU 学习器三个优化器从起始到调度终点的实际学习率。 |
| 2026-12-03 | opengigaflow/rl.py | FastDSAC Collector 将已配对转移的下一帧无效 mask 纳入 dones，沿用真实终止优先于截断及截断可 bootstrap 的规则。 | 定点验证普通转移、真实终止、单独截断、同时终止与截断、仅 mask 中断和 n-step 窗口。按已有训练环境配置在本地用随机动作采样四个种子，共 786,188 条已配对转移。mask 失效且无终止截断的转移 0 条，已有真实终止覆盖 22,696 条，单独截断覆盖 29,365 条。临时文件已清理。 |
| 2026-12-03 | opengigaflow/fast_dsac.py | FastDSAC 在同一 Actor 上报批记录均值裁剪前后绝对值均值、Clamp 局部梯度通过比例、最终均值线性层的裁剪前梯度范数和实际更新范数。复用现有前向，统计权重与偏置。 | CPU 和 CUDA 对照覆盖界内与完全饱和，核对优化器更新差值和诊断开关前后参数逐元素一致。饱和时可观测到均值梯度为零但 AdamW 仍更新参数。 |
| 2026-12-03 | opengigaflow/rl.py、opengigaflow/fast_dsac.py、opengigaflow/ocean/env_binding.h | FastDSAC 在上报轮从已配对转移统计纵横向动作裁剪比例、原始与执行动作 RMS、裁剪后物理 jerk 指令 RMS，以及观测中的加速度变化 RMS 和其时间差分 jerk。加速度差分保留重置前截断观测并剔除终止槽。Actor 更新批另记裁剪后纵横向均值。修正文档的当前回放口径。 | 定点对照覆盖纵向非对称缩放、横向缩放、重置前截断、真实终止过滤和有符号均值。真实 Drive 运行 4 轮已核对回放原始动作和诊断输出。正式训练的动作裁剪比例待采集。 |
| 2026-12-03 | opengigaflow/fast_dsac.py | FastDSAC PER 在全池按起点优先级有放回抽样，并以全池有效条数和抽样概率计算 Critic 重要性权重。复用槽位环形回放、连续步窗口和 TD 误差回写。每次 Critic 更新仍抽 32768 条。 | CPU 和 CUDA 核对抽样频率、权重、跨环尾、缺步、终止、截断及存档恢复。RTX 4060 用 256 槽位、回放容量 128、关闭编译分别运行 1 步和 3 步，各完成 36864 agent-step 和 34 次 Critic 更新，最终权重均已生成。最终目标奖励绝对值均值为 0.01557 和 0.04884，bootstrap 比例为 92.9% 和 87.9%。短测用于验证训练链路。 |
| 2026-12-03 | opengigaflow/ocean/torch.py | DriveBackbone 初始化校验观测切片总宽度，并复用同一组宽度切片。 | 1824 条真实 Drive 观测，7 段宽度合计 824。复制相同权重并对齐主干归一化后，PPO 与 FastDSAC 的 Actor、在线 Critic 和目标 Critic 输出在 CPU FP32、CUDA FP32、CUDA BF16 fused 路径的最大绝对差均为 0。观测空间宽度改成 825 时构造直接报错。 |
| 2026-12-03 | 本地 FastDSAC Compact Head 对照 | 临时拆分 Actor 和 Critic 的 Compact 开关。A 原始，B 仅 Actor，C 仅 Critic，D 同时开启。RTX 4060、训练种子 42、256 槽位、Backbone LayerNorm 开启、Actor LR 3e-5、log_std_max 0.4、全局 PER、1-step、Critic 批量 32768、关闭编译，各跑 49152 agent-step 和 130 次 Critic 更新。 | 每组 33 个均值头梯度记录均非零，均值饱和比例均为 0。末次梯度范数 A/B/C/D 为 0.223/0.691/0.547/1.496。固定三个评估种子，各跑 90 仿真步，每有效车辆步平均奖励为 -0.03689/-0.11634/-0.04330/-0.08914。四组仅比较早期表现，临时产物已清理。 |
| 2026-12-03 | FastDSAC Replay 到 Critic Target 核对 | 在真实异步 Drive 步进中强制加入地图截断，用正式入口的观测口径独立重建转移、奖励变换、有效步数和 bootstrap。CUDA 对照使用固定批量 2048 条用于诊断。 | 3528 条配对转移中有 3059 条普通、331 条截断、138 条终止。1-step/3-step PER TD 残差最大差为 1.19e-7/2.38e-7，分布式 Critic 损失绝对差为 0/1.49e-8。该对照验证计算链路，尚未验证已训练 Q 的动作排序或回报校准。 |
| 2026-12-03 | 冻结 Critic 的 Drive 动作排序对照 | 使用旧实验 36044800 agent-step 权重。六个种子各选四辆车，初始纵向动作取 -0.5、0、+0.5，横向与其余车辆动作固定，后续共用均值中心目标策略和随机序列。比较 Actor 所用 min(Q1,Q2) 的排序和折扣回报。 | 原环境有 52/72 条轨迹被全场早停截断，有限窗口软回报同向 29/71。仅在评估中关闭全场早停后，72 条轨迹均至真实终止，软回报同向 61/71，只计变换后环境奖励时同向 60/72。软回报最佳动作命中 15/24，Q 在 23/24 个起点偏好 +0.5。结果只覆盖旧权重和起步纵向动作，尚需用当前训练权重复测。 |
| 2026-12-03 | FastDSAC 配置、学习器、训练入口、README 和单元测试 | 沿用 Hydra，注册独立优化器参数、按 Critic 次数计的 Actor/Alpha/Target 更新间隔、动作维度级探索范围、奖励缩放和 PER 退火。UTD 按有效入库量累计额度，未设置时沿用旧调度。完整存档保存额度、更新计数和实际生效配置。 | 配置与 FastDSAC 测试 31 项通过。RTX 4060 默认调度首更执行两次 Critic 更新、共抽 65536 条。真实 CPU 续训从 Critic/Actor/Alpha/Target=2/0/1/0 恢复到 12/4/6/3，核对优化器步数、回放与 PER 状态和更新额度。冲突 UTD 被拒绝。SwanLab 本地替身收到实际生效配置及全部新字段。 |
| 2026-12-03 | FastDSAC Head 宽度独立配置 | 新训练从 fastdsac.actor_hidden_dim 和 fastdsac.critic_hidden_dim 读取首层宽度，默认 512/1024。新值至少为 4 且能被 4 整除。续训按存档宽度重建，旧存档缺字段时从首层权重恢复。启动日志记录实际层尺寸、参数量及来源。 | 真实 Drive 构建 A 256/256、B 256/512、C 256/1024、D 512/1024，Actor 与在线双 Q 参数量为 8037128/8858632/11091464/11501832。核对在线及目标双 Q、3×1024 Backbone 和 PPO 宽度隔离。默认及 B 组 CLI 短测、旧权重评估、缺字段续训、冲突宽度拒绝均通过。 |
| 2026-12-03 | FastDSAC Tanh-squashed Gaussian | 新训练可用 fastdsac.action_distribution=tanh_gaussian 去掉潜在均值硬裁剪。采集、回放和 Actor 查 Q 使用有界动作，目标动作先在潜空间做原均值中心截断，再叠加 tanh 和第二个 Jacobian 修正。评估模式随权重保存，默认保留 gaussian 对照。 | 对照普通与目标动作密度、饱和边界评估、aot_eager 前向和真实 Drive 权重加载。潜在均值为 ±1.5 时，硬裁剪梯度为 0，tanh 梯度为 0.1807。真实 CPU 短测完成 6 次 Critic 更新，回放动作绝对值最大约 0.3494。 |
| 2026-12-03 | FastDSAC 有界动作链路核对 | 用 tanh_gaussian、3-step、PER 和 0.01 目标截断半径跑真实 Drive。临时将潜在均值设为 3.5/-12，逐元素核对 Actor 到 Drive 动作缓冲、有效入库、采样及三路 Q 输入。 | 14 次 Critic 更新。288 条采集动作与 Drive 缓冲完全一致，233 条有效转移入库一致，1792 条 Replay 到在线 Q、1792 条目标动作到目标 Q、896 条 Actor 到 Q 均一致。每条路径动作绝对值最大均为 1，无额外越界。 |
| 2026-12-03 | FastDSAC 高斯分布接口 | Tanh Gaussian 的 sample、mode、log_prob 和 entropy 统一使用变换后的动作空间。独立查询对数概率时，动作边界及越界值返回负无穷。Actor 在生成动作时使用潜变量计算带 Jacobian 的对数概率。KL 只接受同类分布。新训练通过 fastdsac.action_distribution 选择模式，权重加载沿用存档模式。 | 5 项定点检查通过。CPU 和 CUDA 上以相同权重和随机种子对照 Gaussian 与 Tanh Gaussian，修复前后的训练采样、目标采样和确定性动作逐元素一致。两份本地权重分别按各自模式加载，并各用 64 个动作完成一次真实 Drive 步进。 |
| 2026-12-03 | FastDSAC 全局 weight_decay CLI | 在 FastDSAC 分区注册 weight_decay，作为 Actor、Critic、Alpha 的 AdamW 默认值。各优化器专属配置优先。未设置时沿用 BaseArgs 的 0.1。 | 11 项配置检查通过，核对 CLI 覆盖传入实际优化器、Alpha 专属值优先与负数校验。另验证缺省为 0.1、显式传 0 生效。 |
| 2026-12-03 | FastDSAC 双 Q 主干拓扑 CLI | fastdsac.critic_backbone 接受 shared 和 independent。默认 Actor 与 Critic 各用一套主干，independent 下 Q1 和 Q2 各用一套。在线与目标 Critic 使用同一拓扑。续训按存档恢复，旧存档可从 Critic 权重识别拓扑和首层宽度，显式冲突时报错。 | 单种子真实 Drive 关闭编译。共享与独立模式各完成 6 次 Critic 更新和 3 次 Actor 更新，独立模式存档续训后累计 14 次 Critic 与 7 次 Actor 更新。CUDA BF16 核对两个在线 Q 主干分别更新、两个目标主干按各自在线参数做 Polyak 更新，以及 Actor 查 Q 时只传回动作梯度。两项 CLI／存档检查通过。 |
