# HumanEval

[OpenAI HumanEval](https://github.com/openai/human-eval)，Chen 等，2021。[固定 Parquet 版本](https://huggingface.co/datasets/openai/openai_humaneval/tree/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544) 的 test 文件。[MIT 许可和版权声明](https://github.com/openai/human-eval/blob/master/LICENSE) 应随分发副本保留。数据不进入 Git。

仅投影 task_id、prompt、canonical_solution 三列。逐字保留题目和参考实现，Token 长度由指定 Tokenizer 计算。未读取测试字段或运行任何样本代码。没有推理服务观测、时序或会话。文件摘要及本地路径见[清单](../../../configs/datasets/text.json)。
