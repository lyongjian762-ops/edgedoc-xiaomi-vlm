# 端侧 OCR 小型测试集索引

实验使用 10 张第三方样本，开发组与保留组各 5 张。索引包含数据集版本、样本编号、来源行及文件校验值。[样本索引](manifest.json)

`holdout` 记录 S5 试验时的分组。S6 已将其中的样本用于诊断和方案迭代，后续正式质量验证需要另行锁定样本。各报告的诊断 CER 使用明确的历史归一化和参考范围。[质量指标](../../docs/ocr-quality-metrics-v1.md)

OmniDocBench v1.5 的使用范围见数据卡。CORD v2 来自 NAVER Clova，采用 CC BY 4.0。获取图像和标注时请遵循原数据集的授权和引用要求。[OmniDocBench 数据卡](https://huggingface.co/datasets/opendatalab/OmniDocBench/blob/91fe284bbfacfa687959ae3eb00846ca852aa907/README.md) · [CORD v2 数据卡](https://huggingface.co/datasets/naver-clova-ix/cord-v2/blob/7f0115a4b758a71d6473b8d085751692da2fef98/README.md)
