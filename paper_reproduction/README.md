# QEvasion 原论文公开材料复现

## RoBERTa-base 三类清晰度分类复现

按作者仓库固定提交 `ff78482fe3ee63b76ce427ea4b8ee2b690fe8896` 的 `direct_clarity` 分支复现直接三类分类。输入依次是完整采访问题、完整回答和目标子问，保留作者模板 `Question:`、`Answer:`、`Subanswer:`。基础权重和词表固定于 [RoBERTa-base 发布修订](https://huggingface.co/FacebookAI/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b)。[作者训练脚本](https://github.com/konstantinosftw/Question-Evasion/blob/ff78482fe3ee63b76ce427ea4b8ee2b690fe8896/scripts/encoder_train.py) · [作者推理脚本](https://github.com/konstantinosftw/Question-Evasion/blob/ff78482fe3ee63b76ce427ea4b8ee2b690fe8896/scripts/encoder_inference.py)

### 数据与运行设置

作者代码将 CSV 读为 DataFrame，后续却按 `dataset["train"]` 访问样本。发布版训练 CSV 的九类名也没有数字前缀。本次按原始行序读取，去掉作者映射键的编号后逐项核对。Explicit 映射为 Direct Reply，Implicit、Dodging、Deflection、Partial/half-answer、General 映射为 Indirect，Declining to answer、Claims ignorance、Clarification 映射为 Direct Non-Reply。先以 13 条有效训练样本、9 条验证样本和 12 条测试输入实测反向传播、保存及独立进程重载。

正式训练沿用前 2,700 行训练、其余 748 行验证、512 词元上限、批量 1、学习率 `1e-5`、5 轮及保存末轮的设置。按完整词元数过滤后保留 1,769 条训练样本和 418 条验证样本，共 8,845 次参数更新。原始训练和验证划分分别有 2,640 和 732 个不同的规范化输入三元组，与测试集也无三元组重复。两个划分共享 1 个采访 URL。原始测试 CSV 只有文本与标注，没有采访 URL。

种子固定为 `20251201`。现代 PyTorch 使用融合 AdamW，`betas=(0.9, 0.999)`、`eps=1e-6`、`weight_decay=0`。训练用 BF16 autocast、FP32 参数和优化器状态、SDPA，并将已掩蔽的填充裁至 8 的倍数。推理用 FP32、固定填充到 512 词元，超长输入从右端截断。相对于作者旧版 AdamW 和固定填充训练，以上调整用于当前 CUDA 环境。

### 运行与独立评分

在项目根目录按项目 README 安装环境后执行。作者 CSV 由 Git 对象读取，脚本校验作者提交文件和模型权重的 SHA-256。训练、重载推理和评分分三个进程运行。

```powershell
$py = Resolve-Path .venv/Scripts/python.exe
$work = Join-Path ([System.IO.Path]::GetTempPath()) ("qevasion-roberta-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $work | Out-Null
$author = Join-Path $work "upstream"
$model = Join-Path $work "base-model"
$checkpoint = Join-Path $work "checkpoint"
$run = Join-Path $work "run"
git clone https://github.com/konstantinosftw/Question-Evasion.git $author
& $py -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('FacebookAI/roberta-base', revision='e2da8e2f811d1448a5b465c236feacd80ffbac7b', local_dir=sys.argv[1], allow_patterns=['config.json','merges.txt','model.safetensors','tokenizer_config.json','vocab.json'])" $model
& $py paper_reproduction/reproduce_roberta.py train --repo $author --model-dir $model --checkpoint $checkpoint --output $run --seed 20251201
& $py paper_reproduction/reproduce_roberta.py predict --repo $author --checkpoint $checkpoint --output $run
& $py paper_reproduction/reproduce_roberta.py score --repo $author --output $run
```

推理进程先逐文件校验新模型，再重载并对 317 行全部预测。评分读取三位原始标注，将标签映射至三类后采用严格多数。12 行含映射表未定义的标签，2 行无严格多数，新模型可计分 303 行。与旧 Llama-2-7B 结果逐条对照时使用事先固定的 302 个共同 ID，其中另外剔除旧预测无法映射的 1 行。论文表 3 的 RoBERTa-base 直接分类在作者专家裁决口径下报告 Accuracy 0.640、F1 0.530。[论文表 3](https://aclanthology.org/2024.findings-emnlp.300.pdf#page=7)

| 预测来源和评分范围 | 可评分行数 | Accuracy | Macro-P | Macro-R | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本次 RoBERTa-base，可确定金标的作者测试行 | 303 | 0.6601 | 0.2200 | 0.3333 | 0.2651 |
| 本次 RoBERTa-base，固定共同子集 | 302 | 0.6589 | 0.2196 | 0.3333 | 0.2648 |
| 作者公开 Llama-2-7B 预测，固定共同子集 | 302 | 0.4967 | 0.4565 | 0.5522 | 0.4673 |

GPU 训练和保存共耗时 404.1 秒，五轮验证准确率均为 0.5072。317 条测试输入有 144 条超长并被截断。模型将全部测试输入判为 Indirect。可计分范围内，Direct Reply、Indirect、Direct Non-Reply 的真实支持数分别为 81、200、22，F1 分别为 0、0.7952、0。当前设置的模型收敛到多数类，准确率反映 Indirect 的占比，Macro-F1 低于论文报告值。

训练配置、环境、各轮损失和校验值见 [训练记录](roberta_direct_clarity/roberta_training.json)，模型重载记录见 [推理记录](roberta_direct_clarity/roberta_inference.json)，逐条输出和独立计分见 [预测 CSV](roberta_direct_clarity/roberta_predictions.csv) 和 [评分 JSON](roberta_direct_clarity/roberta_metrics.json)。[实际运行日志](roberta_direct_clarity/run.log)。 [Windows 控制台现场截图](roberta_direct_clarity/roberta_live_checkpoint_scoring.png)记录了重新加载第五轮检查点、执行推理和独立计分。五轮训练过程见运行日志。

## 标注评估组件

主论文为 Thomas、Filandrianos、Lymperaiou、Zerva 和 Stamou 的 “I Never Said That”，发表于 Findings of EMNLP 2024，5204–5233 页。论文先拆分政治访谈的多重提问，经人工校验后分别判断完整回答有无提供各子问题所需的信息。它比较直接预测三类清晰度与预测九类回避策略再上卷两种路径，使用编码器微调、生成模型提示与 LoRA 调优。本目录重跑作者公开的反事实摘要标注检验，并审计其模型评估脚本的输入。课程项目的模型训练、问句改写实验和预测另由主流程生成。[论文原文](https://aclanthology.org/2024.findings-emnlp.300/) · [作者版本](https://github.com/konstantinosftw/Question-Evasion/tree/ff78482fe3ee63b76ce427ea4b8ee2b690fe8896)

## 运行

需要 Git 和 Python 3.10 或更高版本。以下命令从 `coursework_nlp` 目录在 PowerShell 运行。首次执行将作者库克隆到临时目录；脚本始终从指定 Git 对象读取数据，不依赖当前检出的分支或工作树换行。

```powershell
$paperRepo = Join-Path ([System.IO.Path]::GetTempPath()) 'szu-qevasion-author'
git clone https://github.com/konstantinosftw/Question-Evasion $paperRepo
python .\paper_reproduction\reproduce_thomas.py --repo $paperRepo --output .\paper_reproduction\author_artifacts.json
python .\paper_reproduction\replay_published_predictions.py --repo $paperRepo --output .\paper_reproduction\published_prediction_replay.json
```

复现使用作者的 `find_start_position`、`extract_original_label`、`extract_counterfactual_label` 和 `find_disagreement` 原函数。运行器从哈希校验通过的固定源文件加载这四个纯函数，把仅用于计算精确匹配比例的 `accuracy_score` 替换为 Python 逐条计数，统计分子与分母。原 `utils.py` 导入了与这四个函数无关的模糊匹配库和句子编码器，隔离函数可避免额外依赖与模型下载。复现器以受限反序列化读取作者的预测索引，保留逐文件 SHA-256 与缺项检查。

## 实测与范围

| 标注员 | 作者 JSON 记录 | 作者代码匹配并评价的子问题 | 选择诱导标签 | 选择率 | 作者命令行输出的不同意率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 31 | 36 | 4 | 11.11% | 88.89% |
| 2 | 31 | 36 | 3 | 8.33% | 91.67% |
| 3 | 31 | 36 | 3 | 8.33% | 91.67% |

作者附录 A.3 解释，其反事实摘要会在标注员看到的分解文本中注入与原访谈不符的信息，以检查标注员是否仅凭摘要判类。论文报告选择诱导标签的比例均不高于 0.08。当前作者库的三个 JSON 各含 31 项，原函数以匹配成功的子问题计分，复跑分母为 36，所得选择率见表。公开材料无法确认论文数字对应的进一步筛选或计分口径，本次保留差异和输入校验值。两次隔离 Python 进程输出的 `author_artifacts.json` 逐字节相同，SHA-256 为 `44676d6420dcc6fbff8110fccdde9939e7360e0224321bcf164b6249df591d`。该哈希包括环境版本字段，其他环境可按 JSON 比较计数和输入哈希。[附录 A.3](https://aclanthology.org/2024.findings-emnlp.300.pdf) · [作者计分代码](https://github.com/konstantinosftw/Question-Evasion/blob/ff78482fe3ee63b76ce427ea4b8ee2b690fe8896/scripts/counterfactual_summaries_analysis.py)

模型评估方面，论文第 4–5 节说明其评估使用 317 个共同标注问答，多数投票后由专家裁决无多数的个案。发布库中当前原始 CSV 也含 317 行，但 `results.py` 的映射没有覆盖 11 次 `2.9 Diffusion` 和 1 次 `2.5 Contradictory` 原标注。15 个已发布预测文件中 3 个各缺 1–2 个原始测试行索引，代码在缺项时未重置当前预测，还重复列出一个预测文件。复现工作核查了这些输入与路径，因此论文表 3 的训练与推理结果只在引用处按论文口径陈述。课程项目使用的 Hugging Face 发布版官方测试集为 308 条，另建采访来源分组评估，随项目模型、输入表示和切分也均不同。[作者模型结果脚本](https://github.com/konstantinosftw/Question-Evasion/blob/ff78482fe3ee63b76ce427ea4b8ee2b690fe8896/scripts/results.py) · [Hugging Face 数据卡](https://huggingface.co/datasets/ailsntua/QEvasion)

本项目固定回答的反事实诊断面向模型行为。等义改写保留问题的信息需求，依 CheckList 的不变性思想评价。经语义核对的不相关替换借鉴 CAT 的单侧替换思路，同时依任务含义考虑 `Ambivalent` 与明确拒答的边界。CAT 原作者以自动替换和任务默认关系标签评测多个公开基准，本项目使用人工逐条核对的小型题集以控制语义。查文时，CAT 论文给出的代码地址返回 404，课程诊断据论文描述独立实现。[Ribeiro 等，ACL 2020](https://aclanthology.org/2020.acl-main.442/) · [Elazar 等，Findings of EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.205/)

## 作者公开预测链复算

直接按作者索引接合 Llama-2-7B 三类预测文件和 317 条原始测试记录。先排除任一标注值不在作者映射表的 12 条记录，再排除映射后三人无严格多数的 2 条记录，最后排除预测值不能映射的 1 条记录。预测索引覆盖原始 317 条，缺失索引为 0。剩余 302 条的 Accuracy 为 0.4967，Macro-F1 为 0.4673。JSON 保存被排除索引、可评分金标与预测、混淆矩阵及输入哈希。本结果对应公开预测的可评分子集，论文表 3 使用专家裁决后的评价协议。[逐行复算](published_prediction_replay.json)
