# Cosmos Curator 的 Pixi 使用指南

本文档基于当前项目,说明 Pixi 是什么、本项目的 `pixi.toml` 如何组织,以及如何使用和扩展。

## 一、Pixi 是什么

Pixi 是一个用 Rust 编写的、跨平台的**包管理与环境管理工具**(由 [prefix.dev](https://prefix.dev) 开发)。

- **基于 Conda 生态**:从 conda-forge 等渠道获取包,同时支持 PyPI,可在同一项目里混用 conda 和 pip 包。
- **项目级依赖管理**:用 `pixi.toml`(或 `pyproject.toml`)声明依赖,类似 `package.json` / `Cargo.toml`。
- **锁文件**:自动生成 `pixi.lock`,保证跨机器、跨平台可复现。
- **跨平台**:支持 Linux、macOS、Windows。
- **多环境支持**:一个项目里可定义多个隔离的环境(features / environments)。
- **任务运行器**:在配置里定义 `tasks`,用 `pixi run <task>` 执行(类似 npm scripts)。

一句话:可以把 Pixi 理解为「conda + npm scripts + 锁文件」的结合体。

## 二、本项目的 `pixi.toml` 结构

核心思路:先定义可复用的 **feature(功能块)**,再把多个 feature 组合成实际使用的 **environment(环境)**。

### Features(依赖的积木)

| Feature | 作用 |
|---------|------|
| `core` | 核心依赖:attrs、pydantic、pandas、ray、cosmos-xenna、pytest 等,几乎所有环境的基础 |
| `tools` | 开发工具:ruff、pre-commit、python-build,并把项目以可编辑方式安装 |
| `cluster` | 集群/GPU 监控:nvitop、nvtop、awscli |
| `dev` | 开发/测试:mypy、pytest-mock、torch、各种 type stubs |
| `runtime` | GPU 推理运行时:CUDA 13、torch、vllm、cvcuda、PyAV、paddleocr 等重量级依赖 |
| `cuml` | RAPIDS cuML(GPU 加速机器学习) |
| `transformers` | 新版 transformers(>=4.57,<5)+ sentence-transformers |
| `legacy-transformers` | 旧版 transformers(==4.55.4),给老模型用 |
| `seedvr` | SeedVR2 超分辨率依赖(diffusers 等) |
| `paddle-ocr` | PaddleOCR 文字检测,独立隔离 |
| `sam3` | SAM3 分割,需要 transformers>=5.0,与上面 transformers 冲突,故单独隔离 |
| `tracing` | OpenTelemetry 分布式追踪,几乎所有环境都带(每个 Ray worker 都会用) |
| `profiling` | 性能分析(pyinstrument、memray) |

`pixi.toml` 中大量的版本 pin 和注释,主要为了:修 CVE 安全漏洞、避免依赖冲突(尤其防止 torch 被别的包拉低版本)、以及 conda-forge 版本太旧改用 PyPI。

### Environments(feature 的组合)

```toml
[environments]
tools = ["tools"]
cluster = ["tools", "cluster"]
cuml = ["core", "cuml", "tracing"]
default = ["core", "runtime", "transformers", "tracing", "profiling"]
dev = ["tools", "cluster", "core", "transformers", "tracing", "profiling", "dev"]
legacy-transformers = ["core", "legacy-transformers", "tracing", "profiling"]
model-download = ["core", "tracing"]
paddle-ocr = ["core", "paddle-ocr", "tracing", "profiling"]
seedvr = ["core", "runtime", "transformers", "seedvr", "tracing", "profiling"]
sam3 = ["core", "runtime", "sam3", "tracing", "profiling"]
```

- `default` = core + runtime + transformers + tracing + profiling → 主运行环境,含 GPU 推理全套。
- `dev` = 几乎所有 feature → 本地开发。
- `sam3` 与 `default` 分开:SAM3 需要 transformers≥5,而 default 用 <5,不能共存,故拆成独立环境,靠不同 Ray worker 在同一节点并行。

## 三、使用 Pixi(日常操作)

### 1. 初始化环境

```bash
git submodule update --init --recursive   # 拉取 cosmos-xenna 子模块
./devset.sh                               # 安装 git hooks + 冒烟测试
```

`devset.sh` 会触发 pixi 解析并安装环境(生成/使用 `pixi.lock`)。

### 2. 运行已定义的 task

`pixi run <task>` 会自动在正确的环境里执行。项目里已有的:

```bash
pixi run ruff format          # 格式化
pixi run ruff check --fix     # lint
pixi run mypy                 # 类型检查
pixi run build                # 打 client wheel
pixi run hello-world          # 跑示例 pipeline
```

其他可用 task:`model-download`、`run-pipeline`、`video-pipeline`、`gputest`、`cosmos-curator`、`pre-commit`、`pytest`、`nvitop`、`nvtop`。

### 3. 指定环境运行任意命令

每个 task 归属某个 feature,pixi 会挑一个包含它的环境。要明确指定环境用 `-e`:

```bash
pixi run -e default python -m xxx     # 在 default 环境跑
pixi run -e dev pytest                # 在 dev 环境跑测试
pixi run --as-is -e default gputest   # GPU 测试(如 AGENTS.md 所示)
```

### 4. 进入某个环境的交互式 shell

```bash
pixi shell -e default      # 激活 default 环境的 shell
pixi shell -e dev
```

### 5. CPU 测试 vs GPU 测试

```bash
pytest                                # CPU 测试(env-marked 测试默认排除)
cosmos-curator local launch --curator-path . -- pixi run --as-is -e default gputest
```

## 四、扩展项目

### 场景 A:给某个环境加依赖

不要手写版本再祈祷,优先让 pixi 解析最新兼容版本。本项目依赖按 **feature** 组织,通常直接编辑 `pixi.toml` 对应的 `[feature.xxx.dependencies]` 或 `[feature.xxx.pypi-dependencies]`,然后 `pixi install`。

- conda 包 → 放 `[feature.xxx.dependencies]`
- 只在 PyPI 有 / conda-forge 版本太旧 → 放 `[feature.xxx.pypi-dependencies]`(项目里有大量注释说明原因)

例如给 `dev` 加一个 conda 包:

```toml
[feature.dev.dependencies]
some-package = "*"
```

然后:

```bash
pixi install         # 重新解析并更新 pixi.lock
```

改完记得跑一次质量检查:

```bash
pixi run ruff format && pixi run ruff check --fix && pixi run mypy
```

### 场景 B:新增一个隔离环境

当你要引入和现有环境冲突的依赖(比如 SAM3 需要 `transformers>=5`,而 default 用 `<5`),就新建 feature + environment。参考 `sam3` 的做法:

```toml
# 1) 定义 feature
[feature.myenv.pypi-dependencies]
some-conflicting-lib = ">=2.0"

# 2) 组合成环境(几乎都要带 core + tracing)
[environments]
myenv = ["core", "myenv", "tracing", "profiling"]
```

`tracing` 几乎所有环境都带(因为每个 Ray worker 都会调用追踪 hook),`profiling` 用于跑 stage 的环境。

### 场景 C:新增一个 pipeline / stage

参考 `cosmos_curator/pipelines/examples/hello_world_pipeline.py`。三个要点:

1. **Task**:继承 `PipelineTask`,用 `@attrs.define`。
2. **Stage**:继承 `CuratorStage`,实现 `resources`(CPU/GPU 需求)和 `process_data`;需要模型就加 `model` 属性 + `stage_setup`。
3. **运行**:`run_pipeline(tasks, stages)`,可用 `CuratorStageSpec(MyStage(), num_workers_per_node=N)` 调并发。

```python
@attrs.define
class MyTask(PipelineTask):
    data: str
    result: str | None = None


class MyStage(CuratorStage):
    @property
    def resources(self) -> CuratorStageResource:
        return CuratorStageResource(cpus=1.0, gpus=0.0)

    def process_data(self, tasks: list[MyTask]) -> list[MyTask] | None:
        for t in tasks:
            t.result = t.data.upper()
        return tasks
```

### 场景 D:新增一个模型(与 Pixi 环境联动最紧密)

这是 Pixi 多环境隔离在代码里落地的地方。参考 `cosmos_curator/models/gpt2.py` 的 `GPT2` 模式:

1. **继承 `ModelInterface`**,实现三个必需项:
   - `conda_env_name` → 返回该模型要跑在哪个 Pixi 环境(如 `"default"`、`"sam3"`、`"legacy-transformers"`)。
   - `model_id_names` → 权重的 HF ID 列表。
   - `setup()` → 在**目标环境的远程 actor 里**加载模型(不能在 `__init__` 里加载)。

2. **依赖导入要按环境守卫**,避免在错误环境里 import 失败:

```python
if pixi_utils.is_running_in_env("default"):
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
```

3. **注册模型**:模型清单来自 JSON 配置,`get_all_models()` 读取 `cosmos_curator/configs/all_models.json`。新模型要在该 JSON 里加一条(含 `model_id` 等),这样 `model-download` 才能下载权重。

**关键心智模型**:`stage_setup_on_node()`(每节点一次)→ `stage_setup()`(每 worker 一次,在目标 conda 环境的远程 actor 里跑)→ `process_data()`(按 batch)。模型的 `conda_env_name` 决定它进哪个 Pixi 环境,从而让冲突依赖在同一条 pipeline 里共存。

## 五、扩展后的检查清单

1. `pixi install` —— 更新 `pixi.lock`(务必提交,保证可复现)。
2. `pixi run ruff format && pixi run ruff check --fix && pixi run mypy` —— 全局跑,不只改过的文件。
3. 加了模型 / GPU stage → 跑 GPU 测试验证。
4. 提交:Conventional Commits,如 `git commit -m "feat: add xxx model"`。
