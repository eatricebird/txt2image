# txt2image

调用智谱 **GLM-Image** 模型文生图，并把生成的图片批量下载到本地。

- 支持一个输入文件里写**任意多条提示词**，每条自带输出路径、文件名和分辨率
- API Key 从**密钥文件**读取，不写在代码里
- 输出已存在时默认**跳过**（不重复花钱）；`--overwrite` 覆盖
- 限流 / 服务端错误自动重试；下载失败会打印 30 天有效的图片链接供手动补救
- `--dry-run` 先校验配置再花钱

## 目录结构

```
txt2image/
├── txt2image.py      主程序
├── config.toml       全局配置（密钥文件、输出目录、默认分辨率……）
├── example/          示例：prompts.toml + 提示词文本（说明见 example/README.md）
├── design/           设计产物：生成本项目所用的原始提示词（prompt.md）
├── api_key.txt       密钥文件（已加入 .gitignore，绝不提交）
├── output/           默认输出目录（运行时自动创建）
└── tests/            单元测试
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 到 https://bigmodel.cn/apikey/platform 免费申请调用智谱大模型的API Key，填入 api_key.txt

# 3. 演练：只校验配置、打印计划，不调用接口、不花钱
python txt2image.py --dry-run

# 4. 正式运行（glm-image 0.1 元/张）
python txt2image.py
```

## prompts.toml 写法

完整示例见 `example/prompts.toml`（另附 `example/README.md` 使用说明）。每条 `[[image]]` 生成一张图片：

```toml
[[image]]
name   = "cat"                 # 可选：短标签，用于日志和 --only 筛选（须唯一）
prompt = """一只可爱的小猫咪，坐在阳光明媚的窗台上"""   # 必填（或用 prompt_file）
output = "cat.png"             # 必填：相对路径基于 output_dir，子目录自动创建
size   = "1280x1280"           # 可选：覆盖 config.toml 的默认分辨率

[[image]]
prompt_file = "prompts/portrait.txt"   # 从 .txt 读取长提示词（与 prompt 二选一）
output = "portrait.jpg"        # 无扩展名自动补 .png
size   = "1728x960"
```

**写提示词的注意事项**

- 多行长提示词用三引号 `'''...'''`，无需转义
- 提示词里写 Windows 路径时用**单引号** `'C:\dir\x'` 或正斜杠：双引号字符串里
  `"C:\new\x"` 的 `\n` 会被 TOML 解析成换行
- 同一文件内 `output` 重复、`name` 重复都会报错

## 典型工作流

**批次里只有一张不满意** —— 只重跑它，不用单独建提示词文件：

```bash
python txt2image.py --only cat
```

**重生成一张并保留旧的做对比** —— 把那条的 `output` 改成 `cat2.jpg`（或复制一条改），再：

```bash
python txt2image.py --only cat     # 新图存到 cat2.jpg，旧的 cat.png 不动
```

想原位替换则加 `--overwrite`。`--only` 按 `name` → 输出文件名（`cat.png`）→ 主文件名（`cat`）的顺序匹配；拿不准时先 `--dry-run` 看命中了哪几条。

## 命令行参数

| 参数 | 说明 |
|---|---|
| `--config PATH` | 配置文件路径（默认：脚本同目录 `config.toml`） |
| `--dry-run` | 只校验配置并打印计划，不调用接口、不花钱 |
| `--only NAME` | 只运行匹配条目（可重复） |
| `--workers N` | 并发数，默认 1；建议不超过 3，避免触发限流（1302） |
| `--overwrite / --no-overwrite` | 覆盖已存在的输出（默认取 config.toml） |
| `-v, --verbose` | 调试日志 |

退出码：`0` 全部成功/跳过；`1` 有失败；`2` 配置/校验错误；`130` 用户中断（Ctrl+C）。

## config.toml 参考

| 键 | 默认 | 说明 |
|---|---|---|
| `key_file` | `api_key.txt` | 密钥文件路径 |
| `prompts_file` | `prompts.toml` | 输入文件路径 |
| `output_dir` | `output` | 默认输出目录 |
| `model` | `glm-image` | `glm-image` / `cogview-4-250304` / `cogview-4` / `cogview-3-flash` |
| `size` | `1280x1280` | 默认分辨率（每条可覆盖） |
| `quality` | `hd` | glm-image 仅支持 `hd` |
| `watermark_enabled` | `true` | 是否加水印 |
| `overwrite` | `false` | 已存在时是否覆盖 |
| `timeout_seconds` | `180` | 生图/下载超时 |
| `retries` | `3` | 限流/服务端错误时 SDK 自动重试次数 |
| `proxy` | — | 可选，如 `"http://127.0.0.1:7890"`（httpx 不读 Windows 系统代理） |

## 分辨率规则（glm-image）

- 推荐：`1280x1280`、`1568x1056`、`1056x1568`、`1472x1088`、`1088x1472`、`1728x960`、`960x1728`
- 自定义：宽高均为 **32 的整数倍**，像素总数 ≤ 2²²（4,194,304）；超出 512–2048 会警告但允许尝试

## 常见错误码

| 提示 | 原因与处理 |
|---|---|
| 鉴权失败（HTTP 401 / 1000 等） | api_key.txt 里的密钥错误、不完整或过期（申请地址：https://bigmodel.cn/apikey/platform） |
| 提示词超长（1261） | glm-image 最长 1000 字符 |
| 内容安全审核（1301） | 调整提示词措辞 |
| 限流/模型繁忙（1302/1305） | SDK 已自动重试仍失败：稍后再试或降低 `--workers` |
| 余额不足或配额用尽（1113/1308 等） | 充值或等待限额重置 |
| 模型名不存在（1211） | 检查 config.toml 的 `model` |

## FAQ

- **超时后重试会重复计费吗？** 有可能：生图请求已发出但响应超时，SDK 重试会再次计费。网络稳定时影响可忽略。
- **下载失败怎么办？** 程序会把图片的临时链接（30 天内有效）打印在失败原因里，可手动下载。
- **`*.part` 文件是什么？** 下载中的临时文件；程序崩溃残留的 `.part` 可以安全删除，下次运行会覆盖。
- **记事本改了配置就报错？** 保存为 **UTF-8** 编码（带 BOM 也可以，程序会自动去掉）。
- **公司网络连不上？** 在 config.toml 填 `proxy`；若代理做 TLS 拦截报证书错误，设置 `SSL_CERT_FILE` 指向公司根证书。

## 运行测试

```bash
python -m unittest discover -s tests -t . -v
```

全部离线，不访问网络、不产生费用。
