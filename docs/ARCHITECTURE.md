# ReHAM 运行路径与适配边界

LIBERO10-Collision、ReHAM Dynamic、RoboLab 启动不同的环境。每局用相同的 [create_session](../src/reham/agent/session.py) 创建一个独立的策略实例。实例之间不共享队列、地图、持物状态或模型历史。复验方式见[验证报告](VALIDATION.md)，历史来源见[基线](BASELINE.md)。

## 从计划定位当前实现

[实施计划](ONE_SYSTEM_PLAN.md) 保留迁移前的目录和问题描述。下列旧文件已经移除。若需查阅原文，可从 `e8c27b9` 读取 `src/reham/robots/panda/` 下的同名文件。日志仍保留部分旧事件名，便于和旧运行逐步对照。

| 计划里的旧文件 | 当前实现 |
| --- | --- |
| `reham_dyna.py` | [材料运动与观测](../src/reham/execution/material.py)、[动作衔接](../src/reham/execution/tracked_motion.py) |
| `v3_trace.py` | [执行引擎](../src/reham/execution/engine.py)、[逐拍控制](../src/reham/execution/servo.py)、[TRACE 会话](../src/reham/execution/trace.py) |
| `v3_turbo_protocol.py` | [模型协议](../src/reham/agent/protocol.py)、[动作解析](../src/reham/agent/actions.py) |
| `reham_dyna_clock.py`、`reham_dyna_intercept.py` | [物理时间与保位](../src/reham/execution/clock.py)、[动态认证和交接](../src/reham/execution/intercept.py) |
| `v3_turbo_planning.py`、`v3_turbo_gpu_near.py` | [场景距离场](../src/reham/world/gpu_esdf.py)、[近场查询](../src/reham/world/gpu_near.py) |
| `v3_turbo_kinematics.py`、`v3_turbo_rollout.py` | [运动学](../src/reham/execution/trace_kinematics.py)、[预测](../src/reham/execution/trace_rollout.py) |

## 从配置到第一帧

| 谁提供 | 内容 | 在哪里生效 |
| --- | --- | --- |
| [环境配置](../configs) | 模拟器、任务与初态、机器人、频率、等待时物理时间推进量、终止观察窗口、评测上限 | [入口](../run.py) 与[启动器](../src/reham/runtime/config.py) 选择解释器和环境。环境构造和计分分别由 [MuJoCo](../src/reham/benchmarks/mujoco/episodes.py) 和 [RoboLab](../src/reham/benchmarks/robolab/eval_client.py) 负责 |
| 设备标定 | 传感器与视图名的对应、跟踪视图、夹具姿态和尺寸、运动学、关节限制、驱动与测量模型 | [Panda](../src/reham/robots/panda/binding.py) 和 [DROID](../src/reham/robots/droid/binding.py) 将原始观测和物理接口交给会话 |
| [共享策略](../src/reham/agent/policy.py) | 模型、协议、历史长度、感知和复核时间窗、TRACE 总预算以及所有决策代码 | 三个进程都运行 [run_episode](../src/reham/agent/loop.py) 和 [ExecutionEngine](../src/reham/execution/engine.py) |

启动时的配置校验保证驱动和模拟器兼容。任务 ID、仿真物体真值、评分及任务专有的接触信息留在评测侧。核心读取自然语言指令、同步图像、深度、关节等可用测量、物理时间和剩余预算。

每局的 `session` 事件列出有效参数、调用和时间上限、视图标定、步进方和等待倍率。`policy_sha256` 覆盖参数、协议以及 agent、perception、world、execution、geometry 和 traceplan 的源码。驱动、适配器和标定分别记录摘要。真正加载分割模型时，[检测器输入](../src/reham/perception/assets.py) 使用同一个文件句柄完成 SHA-256 计算和读取，登记权重、分词词表、SAM 源码及置信度阈值。`policy_end.detector_assets` 和评测结果都保存这些值。未触发懒加载的局记录为空。共享代码摘要与模型资产摘要需要分别校验。行为等价还需用相同输入做交叉回放。

## 每轮决策

1. [FrameSet](../src/reham/perception/frames.py) 先按物理传感器名校验完整性、曝光时间和关节读数，再映射到提示词中的视图。显示坐标和原生光学深度分别保存。视图乱序或重复投送不能改变像素含义。
2. [协议](../src/reham/agent/protocol.py) 根据可用视图和标定生成提示词。[解析器](../src/reham/agent/actions.py) 将紧凑回复转换成[有序批次](../src/reham/execution/batch.py)。允许只测量、同轮测量并执行、完成和报告阻塞。失效的像素引用只影响依赖它的候选，模型给出的原始下标保留在日志中。
3. [请求窗口](../src/reham/execution/clock.py) 保存模型看到的曝光。物理时间推进时，测量仍绑定原图，随后追踪到返回时刻。新鲜度、剩余时域与实测运动决定是否预测、重规划或停止。模型等待暂停时，控制拍之间测得的运动仍然有效。
4. [执行引擎](../src/reham/execution/engine.py) 管理队列、测量历史、检查点和反馈。世界坐标保持固定，相对位移按段入口实测姿态解析，物体锚点保留绑定和有效期。候选切换需要原入口仍然有效。已有实际动作的中断带着测量和原因回到决策循环。
5. [调用预算](../src/reham/agent/budget.py) 取客户端和评测器剩余额度的较小值，并检查墙钟、物理步、等待和终止预留。预录回复走同一解析和决策链。记录用完后不会转发在线请求。

## 世界模型与载荷

[MaterialRuntime](../src/reham/execution/material.py) 连接[运动证据](../src/reham/world/dynamics.py)、[实体跟踪](../src/reham/world/tracker.py)和[场景地图](../src/reham/world/scene.py)。识别运动、短暂丢失后的重观测、静止确认以及再激活均使用曝光秒数。观察间隔受运动证据和即将发生的操作约束。不同帧率的采样步数可以不同。

桌面支撑有观测到的边界。占用、已见自由和未知区域分别记录。物体被手遮挡、另一相机在同一时刻看到远处背景，均不足以清除实测表面。[持物材料归属](../src/reham/execution/grasp_map.py) 和带时间的深度反证决定哪些旧点能撤销。两侧手指用各自的实测位置，预测轨迹不能直接当作已扫过的自由空间。

[表面历史](../src/reham/world/surfaces.py) 把碰撞采样位置与每次实测的坐标分开。3 mm 采样格跨越占据格边界时，两侧的观测时间独立。静止物体回到地图前，每个受保护点距离本拍观测和对应的碰撞采样位置都须在 6 mm 内，并且至少有三个不同的格子提供证据。若最近观测对应的采样位置过远，继续在同一半径内检查其他实测点。

同一坐标再次出现时只更新它的最新观测时间。例如先看到 A，再在同一格内看到 B，最后又看到 A，B 的几何和时间都保留。单局内，未被反证的不同坐标会持续占用内存。长时间运行、深度噪声较大且反复采集同一区域时，融合耗时也会增加。当前没有按年龄或数量自动删除这些点。见[到达顺序测试](../tests/world/test_fresh_surface.py)和[实测开销](VALIDATION.md#表面历史开销)。

同格中的多次观测可以补充几何信息。只有每个保留点都通过归属检查，才可让载荷在自身查询中忽略这一格。已取得的实测点与额外的轮廓证据分开保存，后者只能解释同次采集的第二条射线。它不能独自认领一个格子，也不允许删除地图或给手臂提供豁免。详见[轮廓证据反例](../tests/trace/test_grasp_edge_evidence.py)和[动态清图反例](../tests/world/test_fused_ownership.py)。

[PayloadReleaseMachine](../src/reham/execution/payload.py) 统一维护夹持和释放状态。闭合请求本身不证明抓住了物体。被拒绝的开爪不能卸掉碰撞体。开爪后仍可能处于 `RELEASE_UNCONFIRMED`，需要重新观测间隙或[独立的材料分离证据](../src/reham/execution/release.py)。释放物和支承物分别跟踪，支承物的别名不构成第二个独立运动物体。

[LoadSnapshot](../src/reham/execution/trace_body.py) 将当前视觉补点和手内配准几何绑定到规划、发车、制动及交接。静态转运在原认证球完整覆盖当前补点时可沿用同一轨迹。动态扫掠与接触预演使用实测点，点位变化时重新认证。

## 规划与逐拍控制

[TransitPolicy](../src/reham/execution/transit.py) 调用 [TraceSession](../src/reham/execution/trace.py) 构造请求并解释搜索、认证与交接。驱动提供几何、运动学和控制参数。候选种子仅供搜索使用。提交前复验起点、载荷和材料归属、目标有效期、精确近场几何、手部与手臂路径上的占用变化。移动目标还需满足[到达窗口和接触交接](../src/reham/execution/intercept.py)。详见 [TRACE](TRACE.md)。

[StepCommitGate](../src/reham/execution/steps.py) 统一检查每条原生命令的入口、预测和执行结果。未通过准入时零提交。宿主可能在命令执行后停止，缺失最终传感器回执的动作单独对账，不能重发或记作通过后检。接触控制、限位与自碰恢复共享决策规则。关节 PD 与绝对 OSC 保留不同的预测和命令编译，物理能力限制见[驱动说明](DRIVES.md)。

准入前和传感、扫掠检查结束后都核对宿主剩余时间。超时后停止新增策略动作，仍允许受检制动和环境要求的收尾。两个驱动共用 `StepLedger` 判断实际执行了哪些动作。额外的仿真审计副本只供离线核对。候选消耗了若干规划保位拍，不能据此断言它已经触碰目标，也不能用这段等待重新获得一次完成复核。

## 完成与官方判分

[Finish](../src/reham/agent/finish.py) 先确认最后一次相关动作之后的曝光。必要时执行受检撤手和静置，检查释放、滑脱、支撑参考系下的相对位移和可见性。对已独立跟踪的释放物，分别用请求、返回和静置后各自对应的实测点和深度核对可见性。证据充分可直接结束。仍需语义判断时每次暂定完成至多追加一次复核。余额不足、不能安全等待或仍有未决问题时记录 `finish_unconfirmed`。实际执行纠正动作后才能重新获得复核机会。

同一支撑面的多条观测轨迹可能因视角改变而交换拟合排名。[参考系测试](../tests/core/test_finish.py) 要求原支撑轨迹再次独立通过当前曝光、支撑几何和共同运动历史检查，才能在原坐标系比较位移。换成同名新实体、原支撑不可见或历史不足时保留 `lost_reference`。相对位移超过 8 mm 仍报告 `relative_drift`。日志 `finish_reference_change` 记录相关实体、比较前后的支撑轨迹和可用的位移。

| 场景 | 评测侧额外工作 |
| --- | --- |
| LIBERO10-Collision | 分开记录首次达成、终态、全程违规和 10 步受检终止窗口。初始化步骤与终止步骤独立 |
| ReHAM Dynamic | 要求策略确认、10 步通过后检及末 10 步稳定。严格成功另要求无场景碰撞 |
| RoboLab | 官方主线程拥有终止权。策略结束后继续逐拍检查保位，单列策略步、宿主保位、最后未获回执的物理步和官方结果。官方成功、原始子任务进度和 Score(total) 分开报告 |

## 增加环境或设备

适配职责分布在环境启动器、设备接口和标定文件里。两个适配层通过 `create_session(harness, calibration, driver)` 进入策略。可以在 [第四环境的 make_session](../tests/core/test_one_system.py) 中看到一个可执行的组装例子。它用合成 RGB-D 和受控驱动测试共享决策，尚未接入第四个正式评测器。

1. **增加 benchmark**。在 [configs](../configs) 中添加环境描述，文件名会自动成为 CLI 入口。若沿用兼容的驱动和宿主，在对应环境层增加任务加载、原始观测和独立计分。例如 MuJoCo 的 [episode_for、monitor_for 和 task_success](../src/reham/benchmarks/mujoco/episodes.py) 分别负责这三项中的任务、监测与计分。新增模拟器还要在 [RUNNERS](../src/reham/runtime/config.py) 注册解释器与步进方，配置其依赖和资源检查。只改配置中的 `benchmark` 文本不能切换任务加载器。
2. **标定机器人**。为 [Calibration](../src/reham/agent/protocol.py) 提供具名相机映射、追踪视图、控制周期、手部坐标转换与开度。设备侧把原生读数转换为策略使用的单位，并提供 FK、IK、机器人采样点、控制预测和可行的偏置候选。[Panda 入口](../src/reham/robots/panda/binding.py) 与 [DROID 入口](../src/reham/robots/droid/binding.py) 只负责会话组装。
3. **逐拍传输**。参照 [OSC](../src/reham/robots/panda/step_gate.py) 或 [关节 PD](../src/reham/robots/droid/droid_sim.py) 为实际发送的命令实现编译、限幅和预测。设备实现返回本拍反馈，或者报告宿主中断。所有控制阶段经过同一提交门。动作队列、候选选择、重复尝试与恢复归[执行引擎](../src/reham/execution/engine.py)和[段执行](../src/reham/execution/control.py)管理。
4. **检查边界**。固定输入并只换标签，核对模型内容、证书、拒绝原因和回执。接着单独换时钟和观测，验证运动响应能随证据改变。最后使用真实模拟器核对等待、抓放和终止计数。只动适配层时，`policy_sha256` 应保持一致，适配器、设备和标定摘要按实际变化分别记录。

快速回归可在仓库根目录执行。

```bash
.venv-panda/bin/python -m pytest -q tests/core/test_one_system.py tests/core/test_control.py \
    tests/core/test_drive_admission.py tests/core/test_shared_grasp_intent.py
```

## 来源与资产

迁移采用本机工作树，记录的 HEAD 仅用于定位。来源包括 agentic_trace_fast 的 `v3_p22_gpu`（`1eee05b`）、ReHAM_dyna_exec_fix 的执行修复（`c0c4929`）、ReHAM_Robolab 的 C 工作树（`5f476d5` 加本地更新）。C 参数以 `robolab120_C_698630da_seed0` 冻结记录为依据，见[固定配置测试](../tests/droid/test_profile.py)。

- 源自 ReHAM_Robolab 的 MIT 许可代码随附 [ROBOLAB_LICENSE](ROBOLAB_LICENSE)。来自 LIBERO 的 stock 任务样例随附 [LIBERO_LICENSE](LIBERO_LICENSE)。
- `assets/droid_robot_geometry.npz` 派生自 NVIDIA 的 Franka Panda 与 Robotiq 2F-85 USD 资产（© 2026 NVIDIA Corporation），保留 [CC BY-NC-SA 4.0 声明](../assets/LICENSE)。
- 本地验证使用 Libero10-Collision `337099c`、RoboLab `dc33838`、SAM 3 `f1647e8` 和本机适配版 LIBERO。模拟器、模型权重、第三方源码和 Python 环境通过外部依赖提供，各自遵循其原有许可。
