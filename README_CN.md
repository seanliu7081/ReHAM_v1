# ReHAM

<p align="left">
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-informational?style=for-the-badge" alt="English"></a>
  <a href="README_CN.md"><img src="https://img.shields.io/badge/语言-中文%20(CN)-2ea44f?style=for-the-badge" alt="中文"></a>
</p>

LIBERO10-Collision、ReHAM Dynamic 和 RoboLab 共用 [ReHAMSession](src/reham/agent/session.py)。三个启动命令选择不同的仿真器、任务和硬件接口。提示词、动作语义、运动证据、TRACE 搜索与认证、抓放和恢复规则在共享核心中定义一次。

```mermaid
flowchart TB
    Env["Benchmark Adapter<br/>任务、观测、时钟、预算"] --> Session["ReHAMSession"]
    Env --> Score["独立评测和终止记录"]
    Session -->|同步观测| World["Perception 和 World Model"]
    Session -->|任务和预算| Agent["Agent"]
    World -->|场景证据| Agent
    World -->|几何与运动| Trace["TRACE Planner"]
    Agent <-->|动作与反馈| Engine["Execution Engine"]
    Trace <-->|请求与证书| Engine
    Engine <-->|逐拍准入与回执| Robot["Robot Adapter<br/>标定、几何、驱动预测"]
    Robot -->|原生命令| Env
    classDef shared fill:#e5f3ef,stroke:#358477,color:#15483c
    class Session,World,Agent,Trace,Engine shared
```

例如，暂停模型等待的环境仍可在控制过程中发现移动目标。启用时间补偿的环境中，已确认静止的目标可以走静态路径。两种行为由同一份观测和预测规则决定。

查阅[验收结果](docs/VALIDATION.md)可看到四项交叉实验、固定回复仿真、动态任务配对和在线评测的范围。[系统边界](docs/ARCHITECTURE.md)说明新增环境或机器人时应提供的接口。

## 快速检查

从仓库根目录运行。顶层入口只用 Python 标准库，会调用相应的模拟器解释器。

```bash
python3 run.py libero --check
python3 run.py dynamic --check
python3 run.py robolab --check
python3 run.py dynamic --dry-run --task belt_pick --init 0
```

`--check` 检查本地依赖、资源和控制频率，输出策略摘要。`optional_compiler` 单独报告 Numba 和 coverage 版本及导入结果。无法导入时，近场和编译加速部分使用参考路径。实际是否启用 CUDA 近场请查 `trace_warmup.gpu_near`。`--dry-run` 只打印最终命令。这两个操作均不会启动仿真或发送模型请求。更多选项见 `python3 run.py <profile> --help`。

| 环境入口 | 任务 | 物理设备和相机 | 默认时钟和收尾 |
| --- | --- | --- | --- |
| [libero](configs/libero.json) | LIBERO10-Collision t00 至 t09 | Panda 20 Hz，绝对 OSC，外部和腕部 | 模型等待时暂停，结尾 10 步受检静置 |
| [dynamic](configs/dynamic.json) | ReHAM Dynamic | Panda 20 Hz，绝对 OSC，外部和腕部 | 按推理、感知和规划耗时推进，结尾 10 步受检静置 |
| [robolab](configs/robolab.json) | RoboLab-120 | DROID 15 Hz，补偿关节 PD，左右外部和腕部 | 官方主线程锁步，单独计算宿主收尾 |

三者使用同一份 [Policy](src/reham/agent/policy.py)。先前的 Fast、Dyna 修复版和 RoboLab C（full + F7/F8/F9）仅用于历史对照。[架构说明](docs/ARCHITECTURE.md) 解释了什么决定动态预测、何时可以切换候选以及如何核对同一份策略。

## 用固定回复运行

以下示例需要真实模拟器和相应 GPU。输入文件只固定模型回复，感知、规划和执行仍根据实时观测运行。回放耗尽会结束请求，绝不会回退到在线模型。

```bash
python3 run.py libero --task t00 --episode 0 --gpu 0 \
    --replay-responses tests/fixtures/one_system/wait.jsonl
python3 run.py dynamic --task belt_place --init 0 --gpu 0 --sim-model-latency 0.2 \
    --replay-responses tests/fixtures/manipulation/dynamic_seated.jsonl
python3 run.py robolab --task-dirs benchmark --task BlockStackingOrderAgnosticTask \
    --device cuda:0 --video-mode none --replay-responses tests/fixtures/manipulation/robolab.jsonl
```

- 第一条只等待一拍再请求完成。后两条演练一次局部抓放，随后按脚本报告 `blocked`。这些样例的目的、证据和已知局限见 [验证报告](docs/VALIDATION.md)。
- 统一动作格式为 JSON 数组或 JSONL，每条含 `s`、`why`、`meas`、`ops`、`boxes`。所有环境均支持同轮测量与执行、单独测量、视觉检查点、返修和完成复核。使用提示词列出的视图名。历史日志转换工具只在 [offline](src/reham/offline) 中使用。
- Panda 的 `--gpu` 采用物理 PCI 顺序，进程内部使用 CUDA 0。RoboLab 沿用 Isaac Lab 设备参数。物理等待补偿会受到运行负载影响。固定的模拟推理时延不能代替线上模型时延。

## 运行在线策略

移除 `--replay-responses` 后会发送真实模型请求。支持 `OPENAI_API_KEY` 或项目的 ChatGPT 授权。默认授权目录为 `~/.config/reham/chatgpt_plan`，也可指定 `REHAM_AUTH_STORE`。授权工具为 `scripts/chatgpt_login.py`。仓库不含凭据。

```bash
python3 run.py libero --task t00 --episode 0 --gpu 0
python3 run.py dynamic --task belt_pick --init 0 --gpu 0
python3 run.py robolab --task-dirs benchmark --task JugsOnShelfTask --device cuda:0
```

Panda 用 `--out` 设置输出目录。RoboLab 用 `--output-folder-name`，默认 headless、seed 0、default 指令，每次一个环境，每任务一局。查看每局的 `events.jsonl` 和 `steps.jsonl` 可核对策略、相机、预算和逐步控制回执。Panda 汇总写入 `summary.json`，RoboLab 官方汇总写入 `episode_results.jsonl`。策略提交完成、环境终止和官方成功是独立字段。

## 离线回归

```bash
python3 scripts/test.py --mesa
python3 scripts/test.py --gpu 0 --mesa
```

默认禁用 CUDA。用 `--only panda` 运行共用核心、场景、TRACE 和 Panda 测试，用 `--only droid` 运行关节驱动和宿主测试。`--mesa` 增加三条基于 OSMesa 的 MuJoCo 控制烟测，使用空分割候选。真实 SAM、GPU 规划和官方宿主回放单独验证。详见 [验收矩阵与复现步骤](docs/VALIDATION.md)。

## 运行环境

本机已用被 Git 忽略的链接接好外部资源。源代码不需要三个旧算法仓库，完整复制时需另外提供模拟器、模型和相应依赖。这里采用源码检出目录运行，`pyproject.toml` 只声明 Python 包的基础依赖，模拟器和数据单独准备。

如果本机已有配置好的 ReHAM 副本，可以在新检出目录执行以下命令。脚本解析并直接链接外部资源，不链接旧副本的源码。

```bash
python3 scripts/link_runtime.py --from-checkout /path/to/configured/ReHAM_v1
```

也可逐项配置。脚本接受部分参数，已有不同目标时会停止并保留原文件。

```bash
python3 scripts/link_runtime.py \
  --panda-env /path/to/panda-venv --droid-env /path/to/droid-venv \
  --libero /path/to/LIBERO --collision /path/to/Libero10-Collision \
  --robolab /path/to/RoboLab --sam3 /path/to/sam3 \
  --checkpoint /path/to/sam3.1_multiplex.pt
```

- Panda 环境为 Python 3.10、MuJoCo 3.2.6、robosuite 1.4.1、PyTorch 2.10.0+cu128、Triton 3.6.0。使用适配过的 LIBERO 和 Libero10-Collision 数据。
- DROID 环境为 Python 3.12、Isaac Sim 6.0.1.0、Isaac Lab 3.0.0b2.post1、PyTorch 2.11.0+cu128。需要已配置的 RoboLab 环境与其场景资产。
- 支持用 `REHAM_PANDA_PYTHON`、`REHAM_DROID_PYTHON` 指定解释器绝对路径，用 `REHAM_SAM3_CHECKPOINT` 指定 SAM 3.1 权重。DROID 使用的预计算几何随仓库保存。

来源、资产许可、适配边界和已验证范围见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。
