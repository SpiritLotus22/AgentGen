# 固定数据来源的元数据快照

本目录保留项目导入公开来源时保存的上游 README、许可、API 元数据、schema 及下载脚本。具体来源版本与原始数据路径见 [固定样本清单](../../configs/datasets/public_subsets.json)，各来源的字段语义与限制见 [来源审计](../../docs/DATA_SOURCES.md)。

保留每个来源文件中的归属与许可说明。上游 Bailian 的三个 Git LFS 对象的 SHA256、大小与原文件校验值保存在 [lfs-pointers.json](bailian/lfs-pointers.json)，不将上游 LFS pointer 注册为本仓库的数据对象。真实数据仍需从对应固定版本下载。

本目录不包含已下载的原始数据、Corpus 或 Tokenizer 文件。它们在新设备上分别准备到 `data/raw/`、`data/processed/` 和 `data/tokenizers/`。
