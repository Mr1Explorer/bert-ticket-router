# 基于 BERT 的电商工单分类与智能分流

“取消订单”交给订单组，“取消退货”交给退换组，“取消退款”交给退款组。这个项目用中文 BERT 和 BiLSTM 识别 **13 类客服意图**，给出处理队列、前三个候选类别和分流理由。信息不足、置信度低或包含多项诉求的消息进入人工复核队列。

**直接体验**　[下载源码](https://github.com/Mr1Explorer/bert-ticket-router/archive/refs/heads/main.zip)，解压后用浏览器打开 [reports/index.html](reports/index.html)。可以回放 44 条示例的实际预测，切换三种分流策略，查看各类别的误判。要输入新消息，请使用下方的本地模型包。

**快速核对**　在项目根目录运行以下命令。只需 Python 3.12 标准库，无需安装依赖或下载原始语料。

```console
python -m experiments.verify
```

[数据和标注规则](data/README.md) · [实验分析与误判](reports/README.md) · [800 条匿名预测](reports/decisions.csv) · [逐类指标](reports/per_class.csv) · [训练代码](experiments) · [推理与服务](router)

## 离线结果

数据来自公开脱敏客服对话，包含 4,800 条 AI 辅助标注消息和 5,000 条用于蒸馏的未标注消息。800 条独立测试消息只用于最终评估。标签定义和数据划分见[数据卡](data/README.md)。

| 方法 | 全量 Macro-F1 | 全量分类正确数 |
| --- | ---: | ---: |
| 关键词规则 | 0.7544 | 620 / 800 |
| FastText | 0.7803 | 643 / 800 |
| 随机森林 | 0.7745 | 630 / 800 |
| 字符 TF-IDF + 逻辑回归 | 0.7913 | 643 / 800 |
| BiLSTM · 硬标签 | 0.8185 | 661 / 800 |
| BiLSTM · 扩展蒸馏 | 0.8234 | 668 / 800 |
| **中文 BERT · FP32** | **0.8863** | **709 / 800** |
| BERT · ONNX INT8 | 0.8842 | 708 / 800 |
| BiLSTM → BERT · 两级分流 | 0.8822 | 707 / 800 |

- **分类效果**　BERT 相比验证集选出的最强传统基线，测试 Macro-F1 提高 0.0950。逐样本配对重采样得到的差值 95% 区间为 [0.0644, 0.1291]。
- **推理开销**　在 i5-9300H 上，以单条输入、双线程测量 ONNX。BERT 动态量化后文件从 409.4 MB 缩至 153.4 MB，P50 从 27.86 ms 降至 16.83 ms。计时包括清洗、分词与模型计算，不含 HTTP 和数据库。
- **工单分流**　两级策略自动分流 509 条，覆盖率 **63.6%**。其中 495 条分类正确，自动部分准确率 **97.25%**。其余 291 条转人工复核。按全部 800 条消息计算，模型的首选类别有 707 条正确，准确率为 88.38%。

![两级分流对 800 条测试消息的处理路径](reports/routing.svg)

## 一条消息如何进入队列

1. 用与训练相同的清洗逻辑处理文本，隐藏常见号码、链接和邮箱。BiLSTM 给出候选类别。遇到过短、过长、明确要求人工或带明显多诉求连接词的文本，保留它的建议并交人工。
2. 对可分流的业务类别，若小模型校准后置信度达到 97.5%，直接分流。否则由动态量化的 BERT 复判。BERT 需要达到 92%，且最终类别不能是“其他或信息不足”。
3. 预览不写库。点击“创建工单”后，服务把清洗后的消息、原始模型建议、模型版本和队列状态写入 SQLite。人工可以完成复核或纠正一次。相同请求编号的重试不会多建工单，过期的复核提交会收到 HTTP 409。

| 自拟消息 | 模型建议 | 系统动作 |
| --- | --- | --- |
| 我下错单了，麻烦帮我取消这个订单。 | 取消与拒收 | 订单服务组 |
| 鞋子我打算留下了，怎么取消退货申请？ | 退换与取件 | 退换服务组 |
| 我不小心点了退款，能不能撤销退款申请？ | 退款与退回款项 | 退款核算组 |
| 上次说的那个问题，后来怎么样了？ | 其他或信息不足 | 人工复核 |
| 我想改一下地址，另外还要补开发票。 | 发票服务 | 多诉求规则触发人工复核 |

## 启动实时分流台

使用 64 位 CPython 3.12。仓库不分发原始聊天、模型权重或工单数据库。可以按下一节自行训练，或将**可信、匹配版本**的本地模型包放在 `runs/bundle/`。启动时会核对标签顺序和模型文件哈希。

```text
runs/bundle/
  policy.json       # 模型版本、校准参数、门槛、文件校验值
  student.onnx      # 轻量 BiLSTM
  vocab.json        # 字符表
  bert.int8.onnx    # 中文 BERT
  tokenizer.json    # BERT 分词器
```

在新建的虚拟环境里执行以下命令。推理只使用 CPU，不需要 CUDA、PyTorch 或云端 API。

```console
python -m pip install -r requirements.txt
python run.py
```

Windows 也可以双击 `start.cmd`。它会在项目下创建或复用 `.venv`，首次安装需要访问 Python 软件源。默认使用 `http://127.0.0.1:8765/`，若端口占用则显示新地址。可用 `python run.py --port 8766 --no-browser` 指定端口并禁止自动打开浏览器。按 Ctrl+C 停止。

**体验流程**　先点击三种“取消”比较队列，再载入示例并切换到“需复核”，给同时改地址和补开发票的工单选择主诉求，最后打开“已复核”查看原始判断与人工结论。实验报告与本机工单分开保存。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `ROUTER_MODE` | `cascade` | 可选 `teacher` 或 `student`，分别使用独立校准的单模型策略 |
| `ROUTER_BUNDLE` | `runs/bundle` | 推理模型目录 |
| `ROUTER_DB` | `local/tickets.sqlite` | 本机工单数据库 |
| `ROUTER_RUN` | `runs` | 训练与评测产物根目录。自定义时请另设 `ROUTER_BUNDLE` 指向对应模型包 |

## 从原始输入复现实验

请先阅读[数据卡](data/README.md)及上游使用条件。训练推荐使用单独虚拟环境，按显卡和驱动选用 [PyTorch 官方安装方式](https://pytorch.org/get-started/locally/) 安装 2.8.0。此次训练使用 Windows、Python 3.12.7、PyTorch 2.8.0+cu126、GTX 1650 4 GB。CPU 也能运行，耗时会更长。请预留数 GB 的缓存和导出空间。

在仓库根目录依次执行以下命令。

```console
python -m pip install -r requirements-train.txt
python -m experiments.prepare
python -m experiments.baselines
python -m experiments.teacher
python -m experiments.student
python -m experiments.export
python -m experiments.calibrate
python -m experiments.evaluate
python -m experiments.benchmark
python -m experiments.verify --reports runs/reports
python -m experiments.replay --reports runs/reports
python -m experiments.examples
python -m experiments.showcase --reports runs/reports
```

- `prepare` 从上游固定版本获取并校验原始文件和 [bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese)。也可预先放入 `runs/inputs/chat.txt` 和 `runs/inputs/bert/`。`--data-only` 只准备数据。
- `teacher` 全参数微调 BERT，按验证集 Macro-F1 保存最佳轮次。`student` 比较三组监督方式。`export` 比较四组动态量化设置。`calibrate` 只用校准集，锁定温度与分流门槛。
- 新生成的模型、评测文件和离线报告分别在 `runs/bundle`、`runs/reports` 和 `runs/reports/index.html`。网页中的“实验报告”固定展示仓库的归档版本。不同硬件和依赖可能产生数值差异，参考值见 [reports/](reports)。
- `verify` 核对现有表格和统计量。`replay` 则需要本地测试文本和**同一次实验**的模型包，逐条核对类别、动作、末级模型和理由。若只想重放归档结果，用匹配版本模型包及 `prepare --data-only` 生成的测试集运行 `python -m experiments.replay`。

## 接口与测试

| 接口 | 用途 |
| --- | --- |
| `GET /health`、`GET /api/meta` | 模型版本、策略、类别与队列 |
| `POST /api/predict` | 请求体为 `{"text":"怎么取消退货申请？"}`，返回 Top 3、分流门槛、模型路径与建议，不保存工单 |
| `POST /api/tickets` | 创建工单，可带 `Idempotency-Key` 请求头。同一编号搭配不同内容返回 409 |
| `GET /api/tickets?state=review&limit=8&offset=0` | 状态筛选、分页和各状态数量 |
| `POST /api/tickets/{id}/review` | 提交 `{"revision":0,"label":"r"}` 复核，保留原始预测 |
| `GET /api/report` | 固定测试集的汇总结果 |

```console
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

未放入模型包时，测试会跳过需要真实 ONNX 权重的部分。其他测试包含输入校验、并发写入、重复提交、复核冲突、分流边界和报告一致性。

## 运行范围

- 这是 AI 辅助开发的个人项目，按单句识别主要诉求。工单仅在本地队列流转，不连接电商平台，也不执行实际退款或发货。
- 服务按单机使用设计，数据保存在本机 SQLite 中。请使用虚构消息，避免输入个人信息或支付资料。请勿将服务暴露到公网。
- 语料和预训练模型的权利归原权利人。仓库仅包含源码、标签清单、示例及离线评测结果。
