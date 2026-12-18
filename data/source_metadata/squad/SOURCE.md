# SQuAD 1.1

[Stanford Question Answering Dataset](https://rajpurkar.github.io/SQuAD-explorer/)，Rajpurkar、Zhang、Lopyrev、Liang，2016。段落来自 Wikipedia。[固定 Parquet 版本](https://huggingface.co/datasets/rajpurkar/squad/tree/7b6d24c440a36b6815f21b70d25016731768db1f) 的 plain_text 训练集和验证集。许可 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，分发时须保留归属、说明修改并按相同许可分享改编内容。数据不进入 Git。

读取 id、context、question、answers.text 和 answers.answer_start。按文件隔离完全相同的段落，加入问答标签后使用指定 Tokenizer 编码。参考答案只用第一个源标注，保留标注总数并核验字符位置。没有服务到达、生成观测或原始 Token。下载大小、校验值和落盘路径见[清单](../../../configs/datasets/text.json)。
