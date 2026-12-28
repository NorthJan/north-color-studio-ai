# North Color Studio AI

在 Apple 芯片 Mac 上批量处理汽车照片。车身和部件识别、预览与 JPG 导出都在本机完成。导出分层 PSD 时，应用会调用本机的 Adobe Photoshop 2027。

[下载 v1.1.0](https://github.com/NorthJan/north-color-studio-ai/releases/tag/v1.1.0) · [使用说明](使用说明.md) · [验证记录](docs/验证.md)

## 安装应用

1. 登录有仓库访问权的 GitHub 账号，打开 Releases，下载 `North-Color-Studio-AI-v1.1.0-macOS-arm64.zip` 和 `SHA256SUMS.txt`。GitHub 自动生成的 Source code 压缩包只含源码。
2. 在下载目录运行 `shasum -a 256 -c SHA256SUMS.txt`，核对下载结果。
3. 解压应用，移入「应用程序」并打开。发行包包含两个 ONNX 模型及运行环境。应用仅做了本地签名，未经过 Apple 公证。如系统限制打开，可在下方按源码构建。

当前版本在 Apple M4 Max 上验证，未测试 Intel Mac 或较旧的 macOS。请先用少量照片检查每个拍摄场景的车窗、反光、尾翼和多车识别。

## 工作流程

- 选择照片或文件夹，等待主体与部件分割。通过「AI 蒙版」查看和补画车身、车漆、轮毂、车灯及玻璃区域。
- 选择七种风格之一或中性起点。可以调节曝光、色温、环境压暗程度、细节与颗粒，保存自定义预设。
- 用分割线对比原片，或逐步查看六个调色阶段。选中多张照片后点「同步参数」，各照片保留自己的测光与笔画。
- 在「裁剪与旋转」中保存各比例构图，导出多比例 JPG、参数记录与一份未裁剪的 16 位 PSD 母版。通过任务列表处理暂停、重试和取消排队。

## 从源码构建

需要 macOS、Apple 芯片、Xcode Command Line Tools 和 uv。下列命令在项目根目录执行。使用单独的虚拟环境，构建脚本会把其中的运行依赖一同打包。

```sh
uv python install 3.12
uv venv --managed-python --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/models.py
./build.sh
open "dist/North Color Studio AI.app"
```

源码仓库不含模型权重。首次执行模型脚本时从上游下载并逐个核对 SHA-256。若已有解压的应用，可改用下列命令离线恢复权重，再执行构建。

```sh
.venv/bin/python scripts/models.py --app "$HOME/Applications/North Color Studio AI.app"
.venv/bin/python scripts/models.py --check
```

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `North.swift` | Mac 窗口、文件选择和本地 WebKit 通信 |
| `studio.py` | 仅监听本机的服务、照片库和任务队列 |
| `core/` | Core Image 解码、Vision 轮廓、车辆检测、调色与 Photoshop 脚本 |
| `engine/parts.py` | 部件分割与 OpenCV 后备算法 |
| `ui/` | 中文调色面板、蒙版笔刷和任务列表 |
| `scripts/models.py` | 模型下载、离线恢复及完整性校验 |

## 测试

运行 ` .venv/bin/python core/test_framing.py` 验证几何算法。指定下述照片后也可用 `.venv/bin/python tests/multiratio.py` 验证 30 张 × 5 个画幅。

先构建，然后用绝对路径指定一张可见轮毂、玻璃和车灯的汽车照片。照片、导出结果、缓存及界面截图均保留在本机。

```sh
export NORTH_TEST_IMAGE="/absolute/path/to/car.ARW"
.venv/bin/python tests/check.py
.venv/bin/python tests/batch.py
```

以上测试会调用 Photoshop。批处理测试使用同一张照片的 30 份预览副本，另造一份损坏文件验证错误处理，结果目录在运行时打印。

界面测试另需安装 Playwright 和 Chromium。建议使用独立测试环境，以免将浏览器依赖带入应用。

```sh
uv venv --python 3.12 .venv-test
uv pip install --python .venv-test/bin/python playwright
.venv-test/bin/playwright install chromium
PLAYWRIGHT_PYTHON="$PWD/.venv-test/bin/python" ./tests/run-ui.sh
```

## 模型与运行范围

车辆主体使用 [mobilint/YOLO11n-seg](https://huggingface.co/mobilint/YOLO11n-seg) 和 macOS Vision。部件识别使用 [beaunix/colcar-vision](https://huggingface.co/beaunix/colcar-vision)，详见[部件模型说明](engine/models/MODEL_CREDITS.md)。第三方模型及依赖各自的权利和许可保持不变。本仓库未为项目代码指定公开授权许可。
