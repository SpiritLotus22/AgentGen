# RAGPulse

本机使用 [flashserve/RAGPulse](https://github.com/flashserve/RAGPulse/tree/7da286becf0f049b2bcb1e5a11d9ba8eb638eff4) 的公开数据目录，版本、Git blob 和文件大小见 [metadata.json](metadata.json)。保留上游 [MIT License](LICENSE)。原始数据仅保存在 Git 忽略目录。

按[上游说明](https://github.com/flashserve/RAGPulse/blob/7da286becf0f049b2bcb1e5a11d9ba8eb638eff4/README.md)将提交时刻解释为相对起点的秒数。主表含会话 ID、输入与输出长度及分类型的组件列表。五张字典将本类型的 ID 映射到 Token 数。发布方未提供可用来还原 Token 的正文。引用不跨类型匹配，保留顺序与重复。组件长度和与主表 ISL 存在差异，导入时保留两种口径。
