# 示例（Example）

本目录是一个**示例**，演示 txt2image 输入文件的写法，不是程序运行必需的文件。

- `prompts.toml` —— 输入文件示例：3 条 `[[image]]` 条目，覆盖了常见写法——
  单行提示词、多行提示词（三引号）、从外部 `.txt` 读取（`prompt_file`）、
  子目录输出、每条自定义分辨率
- `prompts/portrait.txt` —— 被第三条 `prompt_file` 引用的提示词文本

## 如何使用

**直接试用示例**：保持根目录 `config.toml` 的 `prompts_file` 指向
`example/prompts.toml`，先演练再正式运行：

```bash
python txt2image.py --dry-run
python txt2image.py
```

**写你自己的提示词**：复制 `prompts.toml` 到任意位置（建议放到 `example/`
之外），删掉示例条目、改成你的内容，然后把 `config.toml` 的 `prompts_file`
改为你的文件路径。

路径解析规则：

- `prompts.toml` 里 `prompt_file` 的相对路径基于**该文件自身所在目录**解析
- 每条 `output` 的相对路径基于 `config.toml` 的 `output_dir` 解析

字段说明见根目录 `README.md` 的「prompts.toml 写法」一节。
