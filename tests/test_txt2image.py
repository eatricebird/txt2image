"""txt2image 单元测试（全部离线，不访问网络）。

运行：python -m unittest discover -s tests -t . -v
"""

import json
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import txt2image as t2i

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def setUpModule():
    # 让被测代码的日志静默，同时不影响 assertLogs 的工作方式
    t2i.LOG.addHandler(logging.NullHandler())
    t2i.LOG.propagate = False


def tearDownModule():
    t2i.LOG.handlers.clear()
    t2i.LOG.propagate = True


def make_cfg(tmp: Path, **over) -> t2i.Config:
    base = dict(key_file=tmp / "api_key.txt", prompts_file=tmp / "prompts.toml",
                output_dir=tmp / "output", base_dir=tmp, model="glm-image",
                size=(1280, 1280), quality="hd", watermark_enabled=True,
                overwrite=False, retries=3, timeout=180, proxy=None)
    base.update(over)
    return t2i.Config(**base)


class TempDirTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)


# --------------------------------------------------------------------------- #
# 纯函数
# --------------------------------------------------------------------------- #

class TestNormalizeSize(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(t2i.normalize_size("1280x1280"), (1280, 1280))
        self.assertEqual(t2i.normalize_size("1280×1280"), (1280, 1280))
        self.assertEqual(t2i.normalize_size("1280X1280"), (1280, 1280))
        self.assertEqual(t2i.normalize_size("1280*1280"), (1280, 1280))
        self.assertEqual(t2i.normalize_size(" 1280x720 "), (1280, 720))

    def test_bad(self):
        for s in ("abc", "1280", "12x", "-5x5", "1.5x2", ""):
            with self.assertRaises(t2i.ConfigError):
                t2i.normalize_size(s)


class TestValidateSize(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(t2i.validate_size("glm-image", 1024, 1024), [])
        self.assertEqual(t2i.validate_size("cogview-4", 1024, 1024), [])
        # 2^22 恰好等于上限，允许
        self.assertEqual(t2i.validate_size("glm-image", 2048, 2048), [])

    def test_multiple(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.validate_size("glm-image", 1000, 1000)
        with self.assertRaises(t2i.ConfigError):
            t2i.validate_size("cogview-4", 1000, 1000)

    def test_pixel_cap(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.validate_size("glm-image", 2112, 2048)
        with self.assertRaises(t2i.ConfigError):
            t2i.validate_size("cogview-4", 2112, 1024)

    def test_range_warning_only(self):
        warns = t2i.validate_size("glm-image", 32, 32)
        self.assertTrue(warns and "推荐范围" in warns[0])


class TestValidatePrompt(TempDirTest):
    def test_strip(self):
        self.assertEqual(t2i.validate_prompt("glm-image", "  一只猫  ", "s"), "一只猫")

    def test_empty(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.validate_prompt("glm-image", "   ", "s")

    def test_limit(self):
        t2i.validate_prompt("glm-image", "好" * 1000, "s")
        with self.assertRaises(t2i.ConfigError):
            t2i.validate_prompt("glm-image", "好" * 1001, "s")
        # cogview 无本地长度限制
        t2i.validate_prompt("cogview-4", "好" * 5000, "s")


class TestSanitizeOutputPath(TempDirTest):
    def call(self, output, **kw):
        return t2i.sanitize_output_path(output, self.tmp / "output",
                                        kw.get("source", "s"))

    def test_relative(self):
        p, warns = self.call("cat.png")
        self.assertEqual(p, self.tmp / "output" / "cat.png")
        self.assertEqual(warns, [])

    def test_nested_and_auto_ext(self):
        self.assertEqual(self.call("posters/pic")[0],
                         self.tmp / "output" / "posters" / "pic.png")

    def test_absolute(self):
        raw = str(self.tmp / "elsewhere" / "x.png")
        p, _ = self.call(raw)
        self.assertEqual(p, Path(raw))

    def test_illegal_char(self):
        with self.assertRaises(t2i.ConfigError):
            self.call("a:b.png")

    def test_reserved_name(self):
        with self.assertRaises(t2i.ConfigError):
            self.call("con.png")

    def test_trailing_dot(self):
        with self.assertRaises(t2i.ConfigError):
            self.call("cat.")

    def test_parent_ref(self):
        with self.assertRaises(t2i.ConfigError):
            self.call("a/../cat.png")

    def test_control_char_hint(self):
        with self.assertRaises(t2i.ConfigError) as cm:
            self.call("ca\nt.png")
        self.assertIn("单引号", str(cm.exception))

    def test_bad_ext(self):
        with self.assertRaises(t2i.ConfigError):
            self.call("x.exe")

    def test_drive_relative(self):
        with self.assertRaises(t2i.ConfigError):
            self.call("D:foo.png")

    def test_root_relative(self):
        with self.assertRaises(t2i.ConfigError):
            self.call("\\x.png")

    def test_long_path_warning(self):
        p, warns = self.call("d" * 200 + ".png")
        self.assertTrue(warns)


class TestDetectImageFormat(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(t2i.detect_image_format(b"\x89PNG\r\n\x1a\nXXXX"), "png")
        self.assertEqual(t2i.detect_image_format(b"\xff\xd8\xff\xe0"), "jpeg")
        self.assertEqual(t2i.detect_image_format(b"GIF89a...."), "gif")
        self.assertEqual(t2i.detect_image_format(b"RIFF1234WEBP"), "webp")
        self.assertEqual(t2i.detect_image_format(b"BM......"), "bmp")
        self.assertIsNone(t2i.detect_image_format(b"<html>...."))
        self.assertIsNone(t2i.detect_image_format(b""))


class TestExtractAndDescribe(unittest.TestCase):
    def _status_error(self, status, body):
        resp = SimpleNamespace(status_code=status, text=body)
        return t2i.APIStatusError("Error code: %s, with error text %s" % (status, body),
                                  response=resp)

    def test_extract_json(self):
        body = json.dumps({"error": {"code": "1000", "message": "身份验证失败"}},
                          ensure_ascii=False)
        e = self._status_error(401, body)
        status, code, message = t2i.extract_api_error(e)
        self.assertEqual((status, code, message), (401, "1000", "身份验证失败"))

    def test_extract_non_json(self):
        e = self._status_error(502, "<html>Bad Gateway</html>")
        status, code, message = t2i.extract_api_error(e)
        self.assertEqual(status, 502)
        self.assertIsNone(code)
        self.assertTrue(message)

    def test_describe_fatal(self):
        for status, code in ((401, None), (None, "1000"), (403, None),
                             (429, "1113"), (429, "1308")):
            err = t2i.describe_api_error(status, code, "msg")
            self.assertTrue(err.fatal, msg=f"{status}/{code} 应为 fatal")

    def test_describe_non_fatal(self):
        err = t2i.describe_api_error(429, "1302", "msg")
        self.assertFalse(err.fatal)
        self.assertIn("限流", str(err))
        self.assertIn("超长", str(t2i.describe_api_error(400, "1261", "msg")))
        self.assertIn("内容安全", str(t2i.describe_api_error(400, "1301", "msg")))
        self.assertIn("模型名不存在", str(t2i.describe_api_error(400, "1211", "msg")))
        self.assertIn("服务端", str(t2i.describe_api_error(500, None, "msg")))
        self.assertIn("代理", str(t2i.describe_api_error(407, None, "msg")))
        self.assertFalse(t2i.describe_api_error(500, None, "msg").fatal)


# --------------------------------------------------------------------------- #
# 文件加载
# --------------------------------------------------------------------------- #

class TestReadToml(TempDirTest):
    def test_bom_ok(self):
        f = self.tmp / "a.toml"
        f.write_bytes(b"\xef\xbb\xbf" + 'a = 1\nname = "x"\n'.encode("utf-8"))
        self.assertEqual(t2i.read_toml(f), {"a": 1, "name": "x"})

    def test_missing(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.read_toml(self.tmp / "nope.toml")

    def test_bad_encoding(self):
        f = self.tmp / "b.toml"
        f.write_bytes(b"\xa0\xa1\xa2")
        with self.assertRaises(t2i.ConfigError):
            t2i.read_toml(f)

    def test_bad_syntax(self):
        f = self.tmp / "c.toml"
        f.write_text("a = = 1", encoding="utf-8")
        with self.assertRaises(t2i.ConfigError):
            t2i.read_toml(f)


class TestLoadApiKey(TempDirTest):
    def write(self, data):
        f = self.tmp / "k.txt"
        if isinstance(data, bytes):
            f.write_bytes(data)
        else:
            f.write_text(data, encoding="utf-8")
        return f

    def test_plain(self):
        self.assertEqual(t2i.load_api_key(self.write("abc123.def456\r\n")),
                         "abc123.def456")

    def test_key_value(self):
        self.assertEqual(t2i.load_api_key(self.write("API_KEY = abc.def")), "abc.def")

    def test_bom_quotes(self):
        self.assertEqual(t2i.load_api_key(self.write("﻿\"abc.def\"\n")), "abc.def")

    def test_gbk_fallback(self):
        raw = "在此填入你的密钥".encode("gbk")
        with self.assertRaises(t2i.ConfigError) as cm:  # 解码成功但内容是占位中文
            t2i.load_api_key(self.write(raw))
        self.assertIn("占位", str(cm.exception))

    def test_placeholder(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.load_api_key(self.write("YOUR_API_KEY_HERE"))

    def test_empty(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.load_api_key(self.write("\n \n"))

    def test_missing_file(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.load_api_key(self.tmp / "nokey.txt")

    def test_no_dot_warns(self):
        with self.assertLogs("txt2image", level="WARNING") as cm:
            key = t2i.load_api_key(self.write("abcdef1234567890"))
        self.assertEqual(key, "abcdef1234567890")
        self.assertTrue(any("不像智谱" in m for m in cm.output))


class TestLoadConfig(TempDirTest):
    def write(self, body):
        f = self.tmp / "config.toml"
        f.write_text(body, encoding="utf-8")
        return f

    def test_defaults(self):
        cfg = t2i.load_config(self.write(""))
        self.assertEqual(cfg.model, "glm-image")
        self.assertEqual(cfg.size, (1280, 1280))
        self.assertEqual(cfg.quality, "hd")
        self.assertTrue(cfg.watermark_enabled)
        self.assertFalse(cfg.overwrite)
        self.assertEqual(cfg.key_file, self.tmp / "api_key.txt")
        self.assertEqual(cfg.output_dir, self.tmp / "output")
        self.assertIsNone(cfg.proxy)

    def test_unknown_key(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.load_config(self.write('siz = "1280x1280"'))

    def test_bad_model(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.load_config(self.write('model = "gpt"'))

    def test_bad_quality(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.load_config(self.write('quality = "standard"'))

    def test_bad_size(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.load_config(self.write('size = "1000x1000"'))
        with self.assertRaises(t2i.ConfigError):
            t2i.load_config(self.write('size = "1300×1300"'))

    def test_bad_timeout(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.load_config(self.write("timeout_seconds = 9999"))

    def test_bad_overwrite(self):
        with self.assertRaises(t2i.ConfigError):
            t2i.load_config(self.write('overwrite = "yes"'))

    def test_proxy(self):
        cfg = t2i.load_config(self.write('proxy = "http://127.0.0.1:7890"'))
        self.assertEqual(cfg.proxy, "http://127.0.0.1:7890")


class TestLoadPrompts(TempDirTest):
    def write_prompts(self, body):
        f = self.tmp / "prompts.toml"
        f.write_text(body, encoding="utf-8")
        return f

    def test_valid(self):
        self.write_prompts(
            '[[image]]\nname = "cat"\nprompt = "一只猫"\noutput = "cat.png"\n'
            '[[image]]\nname = "poster"\nprompt = """\n竖版海报\n多行内容\n"""\n'
            'output = "posters/poster.png"\nsize = "1056x1568"\n'
            '[[image]]\nprompt_file = "prompt.txt"\noutput = "portrait.jpg"\n')
        (self.tmp / "prompt.txt").write_text("  从文件读取的提示词  \n", encoding="utf-8")
        cfg = make_cfg(self.tmp)
        tasks, warns = t2i.load_prompts(self.tmp / "prompts.toml", cfg)
        self.assertEqual([t.name for t in tasks], ["cat", "poster", None])
        self.assertEqual(tasks[0].size, (1280, 1280))
        self.assertEqual(tasks[1].size, (1056, 1568))
        self.assertEqual(tasks[2].size, (1280, 1280))
        self.assertEqual(tasks[0].output, self.tmp / "output" / "cat.png")
        self.assertEqual(tasks[1].output, self.tmp / "output" / "posters" / "poster.png")
        self.assertEqual(tasks[2].output, self.tmp / "output" / "portrait.jpg")
        self.assertEqual(tasks[1].prompt, "竖版海报\n多行内容")
        self.assertEqual(tasks[2].prompt, "从文件读取的提示词")
        self.assertEqual(warns, [])

    def test_missing_output(self):
        self.write_prompts('[[image]]\nprompt = "x"\n')
        with self.assertRaises(t2i.ConfigError) as cm:
            t2i.load_prompts(self.tmp / "prompts.toml", make_cfg(self.tmp))
        self.assertIn("第 1 条", str(cm.exception))

    def test_duplicate_output(self):
        self.write_prompts('[[image]]\nprompt = "a"\noutput = "cat.PNG"\n'
                           '[[image]]\nprompt = "b"\noutput = "cat.png"\n')
        with self.assertRaises(t2i.ConfigError) as cm:
            t2i.load_prompts(self.tmp / "prompts.toml", make_cfg(self.tmp))
        self.assertIn("重复", str(cm.exception))

    def test_both_prompt_sources(self):
        self.write_prompts('[[image]]\nprompt = "a"\nprompt_file = "p.txt"\noutput = "x.png"\n')
        with self.assertRaises(t2i.ConfigError):
            t2i.load_prompts(self.tmp / "prompts.toml", make_cfg(self.tmp))

    def test_prompt_file_missing(self):
        self.write_prompts('[[image]]\nprompt_file = "nope.txt"\noutput = "x.png"\n')
        with self.assertRaises(t2i.ConfigError):
            t2i.load_prompts(self.tmp / "prompts.toml", make_cfg(self.tmp))

    def test_unknown_entry_key(self):
        self.write_prompts('[[image]]\nprompt = "a"\noutput = "x.png"\nsiz = "1x1"\n')
        with self.assertRaises(t2i.ConfigError):
            t2i.load_prompts(self.tmp / "prompts.toml", make_cfg(self.tmp))

    def test_duplicate_name(self):
        self.write_prompts('[[image]]\nname = "cat"\nprompt = "a"\noutput = "a.png"\n'
                           '[[image]]\nname = "cat"\nprompt = "b"\noutput = "b.png"\n')
        with self.assertRaises(t2i.ConfigError):
            t2i.load_prompts(self.tmp / "prompts.toml", make_cfg(self.tmp))

    def test_empty_file(self):
        self.write_prompts("x = 1\n")
        with self.assertRaises(t2i.ConfigError):
            t2i.load_prompts(self.tmp / "prompts.toml", make_cfg(self.tmp))

    def test_bad_entry_size(self):
        self.write_prompts('[[image]]\nprompt = "a"\noutput = "x.png"\nsize = "1000x1000"\n')
        with self.assertRaises(t2i.ConfigError) as cm:
            t2i.load_prompts(self.tmp / "prompts.toml", make_cfg(self.tmp))
        self.assertIn("第 1 条", str(cm.exception))


# --------------------------------------------------------------------------- #
# 生图与任务执行（mock，不联网）
# --------------------------------------------------------------------------- #

def make_client(gen):
    return SimpleNamespace(images=SimpleNamespace(generations=gen))


class TestGenerateImage(TempDirTest):
    def task(self, tmp):
        return t2i.ImageTask(index=1, name="cat", prompt="一只猫",
                             output=tmp / "output" / "cat.png", size=(1280, 1280),
                             model="glm-image", source="prompts.toml 第 1 条")

    def test_ok(self):
        gen = mock.Mock(return_value=SimpleNamespace(
            data=[SimpleNamespace(url="http://u/img.png")], model_extra=None))
        url = t2i.generate_image(make_client(gen), self.task(self.tmp), make_cfg(self.tmp))
        self.assertEqual(url, "http://u/img.png")
        gen.assert_called_once()

    def test_content_filter_warning(self):
        resp = SimpleNamespace(data=[SimpleNamespace(url="http://u/img.png")],
                               model_extra={"content_filter":
                                            [{"role": "assistant", "level": 0}]})
        with self.assertLogs("txt2image", level="WARNING") as cm:
            url = t2i.generate_image(make_client(mock.Mock(return_value=resp)),
                                     self.task(self.tmp), make_cfg(self.tmp))
        self.assertEqual(url, "http://u/img.png")
        self.assertTrue(any("内容安全标记" in m for m in cm.output))

    def test_empty_data(self):
        resp = SimpleNamespace(data=[], model_extra=None)
        with self.assertRaises(t2i.ApiError):
            t2i.generate_image(make_client(mock.Mock(return_value=resp)),
                               self.task(self.tmp), make_cfg(self.tmp))

    def test_401_maps_to_fatal(self):
        body = json.dumps({"error": {"code": "1000", "message": "身份验证失败"}},
                          ensure_ascii=False)
        err = t2i.APIStatusError("e", response=SimpleNamespace(status_code=401, text=body))
        gen = mock.Mock(side_effect=err)
        with self.assertRaises(t2i.ApiError) as cm:
            t2i.generate_image(make_client(gen), self.task(self.tmp), make_cfg(self.tmp))
        self.assertTrue(cm.exception.fatal)
        self.assertIn("鉴权", str(cm.exception))

    def test_timeout(self):
        err = t2i.APITimeoutError(request=SimpleNamespace())
        gen = mock.Mock(side_effect=err)
        with self.assertRaises(t2i.ApiError) as cm:
            t2i.generate_image(make_client(gen), self.task(self.tmp), make_cfg(self.tmp))
        self.assertIn("超时", str(cm.exception))

    def test_generic_zai_error(self):
        gen = mock.Mock(side_effect=t2i.ZaiError("boom"))
        with self.assertRaises(t2i.ApiError) as cm:
            t2i.generate_image(make_client(gen), self.task(self.tmp), make_cfg(self.tmp))
        self.assertIn("网络/SDK 错误", str(cm.exception))


class TestRunTask(TempDirTest):
    def task(self, filename="cat.png"):
        return t2i.ImageTask(index=1, name="cat", prompt="一只猫",
                             output=self.tmp / "output" / filename,
                             size=(1280, 1280), model="glm-image", source="s")

    def test_skipped_without_api_call(self):
        dest = self.tmp / "output" / "cat.png"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"x")
        gen = mock.Mock()
        with mock.patch.object(t2i, "generate_image", gen):
            res = t2i.run_task(self.task(), make_cfg(self.tmp), make_client(gen))
        self.assertEqual(res.status, "skipped")
        gen.assert_not_called()

    def test_ok(self):
        with mock.patch.object(t2i, "generate_image",
                               return_value="http://u"), \
             mock.patch.object(t2i, "download_image", return_value=(100, "png")), \
             mock.patch.object(t2i, "finalize_image",
                               return_value=self.tmp / "output" / "cat.png"):
            res = t2i.run_task(self.task(), make_cfg(self.tmp), None)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.nbytes, 100)
        self.assertEqual(res.saved_to, self.tmp / "output" / "cat.png")

    def test_fatal_api_error(self):
        err = t2i.ApiError("鉴权失败", fatal=True)
        with mock.patch.object(t2i, "generate_image", side_effect=err):
            res = t2i.run_task(self.task(), make_cfg(self.tmp), None)
        self.assertEqual(res.status, "failed")
        self.assertTrue(res.fatal)

    def test_download_error_includes_url(self):
        with mock.patch.object(t2i, "generate_image", return_value="http://u/x.png"), \
             mock.patch.object(t2i, "download_image",
                               side_effect=t2i.DownloadError("磁盘错误")):
            res = t2i.run_task(self.task(), make_cfg(self.tmp), None)
        self.assertEqual(res.status, "failed")
        self.assertIn("http://u/x.png", res.detail)
        self.assertIn("30 天", res.detail)


class TestFinalizeImage(TempDirTest):
    PNG_MAGIC = b"\x89PNG\r\n\x1a\n" + b"rest"

    def part(self, dest, data):
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(data)
        return part

    @unittest.skipUnless(HAS_PIL, "需要 Pillow")
    def test_jpeg_to_png_conversion(self):
        dest = self.tmp / "out" / "y.png"
        dest.parent.mkdir(parents=True)
        part = self.part(dest, b"")
        Image.new("RGB", (4, 4), (255, 0, 0)).save(part, "JPEG")
        saved = t2i.finalize_image(part, dest, "jpeg", True, "[#1]")
        self.assertEqual(saved, dest)
        self.assertFalse(part.exists())
        self.assertEqual(Image.open(dest).format, "PNG")

    @unittest.skipUnless(HAS_PIL, "需要 Pillow")
    def test_png_to_jpg_drops_alpha(self):
        dest = self.tmp / "out" / "z.jpg"
        dest.parent.mkdir(parents=True)
        part = self.part(dest, b"")
        Image.new("RGBA", (4, 4), (255, 0, 0, 128)).save(part, "PNG")
        saved = t2i.finalize_image(part, dest, "png", True, "[#1]")
        self.assertEqual(saved, dest)
        with Image.open(dest) as im:
            self.assertEqual(im.mode, "RGB")
            self.assertEqual(im.format, "JPEG")

    def test_matching_ext_renames(self):
        dest = self.tmp / "out" / "x.png"
        dest.parent.mkdir(parents=True)
        part = self.part(dest, self.PNG_MAGIC)
        saved = t2i.finalize_image(part, dest, "png", True, "[#1]")
        self.assertEqual(saved, dest)
        self.assertTrue(dest.read_bytes().startswith(self.PNG_MAGIC))
        self.assertFalse(part.exists())

    def test_fallback_rename_without_pillow(self):
        dest = self.tmp / "out" / "w.png"
        dest.parent.mkdir(parents=True)
        part = self.part(dest, self.PNG_MAGIC)
        with mock.patch.object(t2i, "_load_pillow", return_value=None):
            saved = t2i.finalize_image(part, dest, "jpeg", True, "[#1]")
        self.assertEqual(saved, dest.with_suffix(".jpg"))
        self.assertTrue(saved.exists())
        self.assertFalse(part.exists())

    def test_fallback_refuses_existing(self):
        dest = self.tmp / "out" / "v.png"
        dest.parent.mkdir(parents=True)
        dest.with_suffix(".jpg").write_bytes(b"old")
        part = self.part(dest, self.PNG_MAGIC)
        with mock.patch.object(t2i, "_load_pillow", return_value=None):
            with self.assertRaises(t2i.DownloadError):
                t2i.finalize_image(part, dest, "jpeg", False, "[#1]")


class TestDownloadCreatesDirs(TempDirTest):
    """回归测试：下载目标目录不存在时自动创建（生产中曾因此 Errno 2 全部失败）。"""

    PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32

    def _fake_httpx(self, payload):
        class FakeResp:
            status_code = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_bytes(self, chunk_size=65536):
                yield payload

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def stream(self, method, url):
                return FakeResp()

        return mock.patch.object(t2i.httpx, "Client", FakeClient)

    def test_download_creates_nested_dirs(self):
        dest = self.tmp / "deep" / "nested" / "cat.png"
        with self._fake_httpx(self.PNG):
            nbytes, fmt = t2i.download_image("http://u/x.png", dest, make_cfg(self.tmp))
        self.assertEqual((nbytes, fmt), (len(self.PNG), "png"))
        part = dest.with_name(dest.name + ".part")
        self.assertTrue(part.exists())  # 下载完成后 .part 仍在，等待 finalize

    def test_run_task_full_path(self):
        dest = self.tmp / "output" / "sub" / "x.png"
        task = t2i.ImageTask(index=1, name="cat", prompt="一只猫", output=dest,
                             size=(1280, 1280), model="glm-image", source="s")
        with self._fake_httpx(self.PNG), \
             mock.patch.object(t2i, "generate_image", return_value="http://u/x.png"):
            res = t2i.run_task(task, make_cfg(self.tmp), None)
        self.assertEqual(res.status, "ok")
        self.assertTrue(dest.exists())
        self.assertTrue(dest.read_bytes().startswith(self.PNG))
        self.assertFalse(dest.with_name(dest.name + ".part").exists())


class TestFilterOnly(TempDirTest):
    def tasks(self):
        return [
            t2i.ImageTask(index=1, name="cat", prompt="a",
                          output=self.tmp / "o" / "cat.png", size=(1, 1),
                          model="glm-image", source="s"),
            t2i.ImageTask(index=2, name=None, prompt="b",
                          output=self.tmp / "o" / "dog.png", size=(1, 1),
                          model="glm-image", source="s"),
        ]

    def test_by_name(self):
        got, errs = t2i.filter_only(self.tasks(), ["cat"])
        self.assertEqual([t.index for t in got], [1])
        self.assertEqual(errs, [])

    def test_by_filename_and_stem(self):
        got, _ = t2i.filter_only(self.tasks(), ["dog.png"])
        self.assertEqual([t.index for t in got], [2])
        got, _ = t2i.filter_only(self.tasks(), ["dog"])
        self.assertEqual([t.index for t in got], [2])

    def test_no_match_suggests(self):
        got, errs = t2i.filter_only(self.tasks(), ["ct"])
        self.assertEqual(got, [])
        self.assertTrue(errs and "是否想写" in errs[0])


# --------------------------------------------------------------------------- #
# main / dry-run（临时项目，离线）
# --------------------------------------------------------------------------- #

def make_project(tmp: Path, config_extra: str = "", prompts_body=None) -> Path:
    (tmp / "api_key.txt").write_text("YOUR_API_KEY_HERE", encoding="utf-8")
    (tmp / "config.toml").write_text(
        'key_file = "api_key.txt"\n'
        'prompts_file = "prompts.toml"\n'
        'output_dir = "output"\n' + config_extra, encoding="utf-8")
    body = prompts_body if prompts_body is not None else (
        '[[image]]\nname = "cat"\nprompt = "一只猫"\noutput = "cat.png"\n')
    (tmp / "prompts.toml").write_text(body, encoding="utf-8")
    return tmp / "config.toml"


class TestMainDryRun(TempDirTest):
    def test_dry_run_ok(self):
        cfgpath = make_project(self.tmp)
        with self.assertLogs("txt2image", level="WARNING") as cm:
            rc = t2i.main(["--config", str(cfgpath), "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertTrue(any("占位" in m for m in cm.output))
        self.assertFalse((self.tmp / "output").exists())

    def test_bad_size(self):
        cfgpath = make_project(self.tmp, config_extra='size = "1000x1000"\n')
        self.assertEqual(t2i.main(["--config", str(cfgpath), "--dry-run"]), 2)

    def test_unknown_config_key(self):
        cfgpath = make_project(self.tmp, config_extra='siz = "1280x1280"\n')
        self.assertEqual(t2i.main(["--config", str(cfgpath), "--dry-run"]), 2)

    def test_bad_quality(self):
        cfgpath = make_project(self.tmp, config_extra='quality = "standard"\n')
        self.assertEqual(t2i.main(["--config", str(cfgpath), "--dry-run"]), 2)

    def test_only_no_match(self):
        cfgpath = make_project(self.tmp)
        rc = t2i.main(["--config", str(cfgpath), "--dry-run", "--only", "nosuch"])
        self.assertEqual(rc, 2)

    def test_only_suggests_close_match(self):
        cfgpath = make_project(self.tmp)
        with self.assertLogs("txt2image", level="ERROR") as cm:
            rc = t2i.main(["--config", str(cfgpath), "--dry-run", "--only", "ct"])
        self.assertEqual(rc, 2)
        self.assertTrue(any("是否想写" in m for m in cm.output))

    def test_real_run_placeholder_key_fails(self):
        cfgpath = make_project(self.tmp)
        rc = t2i.main(["--config", str(cfgpath)])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
