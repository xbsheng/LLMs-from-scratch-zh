# Build A Large Language Model (From Scratch) — 中英双语版

> 本仓库是 [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) 的中英双语版本。

📖 **原书**: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) by Sebastian Raschka (Manning, 2024)

## 翻译说明

- **翻译模式**: 中英双语对照 — 每个 Markdown 单元格保留英文原文，附中文翻译
- **未翻译内容**: 代码单元格、LaTeX 公式、URL 保持原样
- **技术术语**: 采用「中文(English)」格式，如：注意力机制 (Attention Mechanism)
- **翻译工具**: 使用 OpenAI 兼容 API 自动翻译，每 24 小时同步上游更新

## 章节目录

| 章节 | 主题 | 主要 Notebook | 练习解答 |
|------|------|--------------|---------|
| 第 1 章 | 理解大语言模型 | [第一章导读](#第一章导读) | — |
| 第 2 章 | 处理文本数据 | [Notebook](ch02/01_main-chapter-code/ch02.ipynb) | [练习解答](ch02/01_main-chapter-code/exercise-solutions.ipynb) |
| 第 3 章 | 编写注意力机制 | [Notebook](ch03/01_main-chapter-code/ch03.ipynb) | [练习解答](ch03/01_main-chapter-code/exercise-solutions.ipynb) |
| 第 4 章 | 从零实现 GPT 模型 | [Notebook](ch04/01_main-chapter-code/ch04.ipynb) | [练习解答](ch04/01_main-chapter-code/exercise-solutions.ipynb) |
| 第 5 章 | 在无标注数据上预训练 | [Notebook](ch05/01_main-chapter-code/ch05.ipynb) | [练习解答](ch05/01_main-chapter-code/exercise-solutions.ipynb) |
| 第 6 章 | 针对分类的微调 | [Notebook](ch06/01_main-chapter-code/ch06.ipynb) | [练习解答](ch06/01_main-chapter-code/exercise-solutions.ipynb) |
| 第 7 章 | 针对指令遵循的微调 | [Notebook](ch07/01_main-chapter-code/ch07.ipynb) | [练习解答](ch07/01_main-chapter-code/exercise-solutions.ipynb) |
| 附录 A | PyTorch 入门 | [张量与训练](appendix-A/01_main-chapter-code/code-part1.ipynb) · [多 GPU](appendix-A/01_main-chapter-code/code-part2.ipynb) | [练习解答](appendix-A/01_main-chapter-code/exercise-solutions.ipynb) |
| 附录 B | 参考文献与延伸阅读 | [上游资源](https://github.com/rasbt/LLMs-from-scratch/tree/768fc57d4e125627ad45aa3ceae85ec2b6f0b8ae/appendix-B) | — |
| 附录 C | 练习解答 | [上游索引](https://github.com/rasbt/LLMs-from-scratch/tree/768fc57d4e125627ad45aa3ceae85ec2b6f0b8ae/appendix-C) | 相关本地链接列在各章 |
| 附录 D | 完善训练循环 | [Notebook](appendix-D/01_main-chapter-code/appendix-D.ipynb) | — |
| 附录 E | 使用 LoRA 进行参数高效微调 | [Notebook](appendix-E/01_main-chapter-code/appendix-E.ipynb) | — |

### Bonus Notebooks

各章节还包含丰富的扩展 notebooks，涵盖：

- BPE 分词器实现、数据加载器原理 (ch02)
- 高效多头注意力、缓冲区理解 (ch03)
- FLOPs 性能分析 (ch04)
- 多种 LLM 架构实现：LLaMA、Qwen3、Gemma3/4、OLMo3、Tiny-Aya (ch05)
- 情感分类、DPO 偏好调优、指令数据集生成 (ch06-07)

## 第一章导读

第一章从语言建模的任务出发。模型根据已有 token 预测下一个 token，反复采样就能生成完整文本。同一预测目标可以用大量无标注文本来预训练。做分类或遵循指令时，再以符合任务的样例微调。阅读后续 Notebook 时可以沿这条路径区分三个阶段。

- 第 2–4 章先把文字变成训练样本，再用因果注意力和前馈层组装 GPT。
- 第 5 章使用无标注文本预训练，并用独立的验证集观察模型是否仍在进步。
- 第 6–7 章分别用分类标签和指令数据训练任务行为。读练习时，先确认损失函数在哪些 token 上计算，再检查评测样本有没有混进训练数据。

来源：[Manning 原版目录](https://www.manning.com/books/build-a-large-language-model-from-scratch) · [作者配套代码目录](https://github.com/rasbt/LLMs-from-scratch#table-of-contents)

## 原版资源与配套代码修订

本地双语 Notebook 的同步基线是 [768fc57](https://github.com/rasbt/LLMs-from-scratch/tree/768fc57d4e125627ad45aa3ceae85ec2b6f0b8ae)。核对至 2026-12-17 的 [5c08640](https://github.com/rasbt/LLMs-from-scratch/tree/5c086406c49b09a1186f2a68c6db92d343b038ef)，两者相差 [58 个提交](https://github.com/rasbt/LLMs-from-scratch/compare/768fc57d4e125627ad45aa3ceae85ec2b6f0b8ae...5c086406c49b09a1186f2a68c6db92d343b038ef)。

| 修订 | 对照重点 |
| --- | --- |
| [第 7 章 Alpaca 练习](https://github.com/rasbt/LLMs-from-scratch/commit/46b020233ec5504a85ccc067197b43e12965a442) | 本地练习已明确区分两个数据文件名，避免复用旧数据。 |
| [Gutenberg 预训练入口](https://github.com/rasbt/LLMs-from-scratch/commit/5c086406c49b09a1186f2a68c6db92d343b038ef) | 关闭调试模式时应选正式训练配置；对照启动参数和实际模型大小。 |
| [Qwen3 Instruct 的 tokenizer](https://github.com/rasbt/LLMs-from-scratch/commit/9f3448c2feb169cfcfff068724392ac53aba59d7) | 指令模型示例需要使用对应的 tokenizer，核对提示模板与模型变体。 |
| [Gemma 4 的跨层 KV 共享](https://github.com/rasbt/LLMs-from-scratch/commit/e5030afcbe34730c2f99337662df503004bf01c7) | 分别检查带 KV 缓存和无缓存示例的跨层共享。 |
| [Tiny Aya 的起始 token](https://github.com/rasbt/LLMs-from-scratch/commit/a5a40a02f2fc036faec7968989a1ffca62f8fca0) | 本地两个 Tiny Aya Notebook 已取消聊天模板后的重复 BOS；普通文本编码保留默认行为。 |

原书正文与图像由出版社提供。勘误请从 [Manning 书页的 Errata 入口](https://www.manning.com/books/build-a-large-language-model-from-scratch) 查看，配套代码的改动见上游提交。延伸练习可用[作者逐章视频课](https://www.manning.com/livevideo/master-and-build-large-language-models)与[自测题](https://www.manning.com/books/test-yourself-on-build-a-large-language-model-from-scratch)。

## 自动同步

仓库配置了每日检查上游更新的 GitHub Action。最近已合并的更新以仓库同步基线为准。流程如下：

1. 每天北京时间 00:00 检查上游是否有新提交
2. 对比 `.ipynb` 文件，定位变更的 Markdown 单元格
3. 仅重新翻译**内容有变化**的单元格（增量翻译，节省 token）
4. 自动创建 PR 等待人工审核合并

```
上游更新 → 检测变更 → 增量翻译 → 生成 PR → 人工审核 → 合并
```

## 本地运行

```bash
# 克隆仓库
git clone https://github.com/xbsheng/LLMs-from-scratch-zh.git
cd LLMs-from-scratch-zh

# 配置 API
cp .env.example .env
# 编辑 .env 填入 API key

# 安装依赖
pip install openai

# 首次全量翻译（或使用 --incremental 增量翻译）
python scripts/translate_notebook.py . . --incremental
```

## 贡献翻译

欢迎提 PR 改善翻译质量！特别关注：

- 技术术语翻译是否准确
- 长句是否通顺
- 格式是否保持一致

## 致谢

感谢 [Sebastian Raschka](https://sebastianraschka.com/) 创建了这个优秀的开源教程。

## 引用

```bibtex
@book{build-llm-from-scratch,
  author       = {Sebastian Raschka},
  title        = {Build A Large Language Model (From Scratch)},
  publisher    = {Manning},
  year         = {2024},
  isbn         = {9781633437166},
  url          = {https://www.manning.com/books/build-a-large-language-model-from-scratch},
  github       = {https://github.com/rasbt/LLMs-from-scratch}
}
```
