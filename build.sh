#!/bin/zsh
set -eu
cd "${0:A:h}"
.venv/bin/python scripts/models.py --check
BASE=$(.venv/bin/python -c 'import sys;assert sys.version_info[:2]==(3,12);print(sys.base_prefix)')
[[ -f "$BASE/lib/libpython3.12.dylib" ]] || { echo "Use a uv-managed Python 3.12 runtime." >&2; exit 1; }
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/north-build.XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
APP="$STAGE/North Color Studio AI.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>local.north.colorstudio</string>
<key>CFBundleName</key><string>North Color Studio AI</string>
<key>CFBundleExecutable</key><string>NorthStudio</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleIconFile</key><string>North</string>
<key>CFBundleShortVersionString</key><string>1.1.0</string>
<key>CFBundleVersion</key><string>110</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSAppleEventsUsageDescription</key><string>在 Photoshop 中生成分层文件和蒙版通道。</string>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
PLIST
swiftc North.swift -O -o "$APP/Contents/MacOS/NorthStudio"
S="$APP/Contents/Resources/Studio"
mkdir -p "$S"
swiftc -O core/Decode.swift -o core/decode
swiftc -O core/Subject.swift -o core/subject
swift core/Icon.swift "$STAGE/North.iconset"
iconutil -c icns "$STAGE/North.iconset" -o "$APP/Contents/Resources/North.icns"
mkdir -p "$S"/{core,engine/models,ui,runtime/bin}
cp studio.py "$S/"
cp core/{decode,subject,compose.jsx,grade.py,layout.py,framing.py,vision.py,vehicle.onnx} "$S/core/"
cp engine/parts.py "$S/engine/"
cp engine/models/{car_parts_model.onnx,MODEL_CREDITS.md} "$S/engine/models/"
cp ui/{index.html,style.css,studio.js,framing.js,framing.css} "$S/ui/"
cp "$BASE/bin/python3.12" "$S/runtime/bin/"
cp -R "$BASE/lib" "$S/runtime/"
rm -rf "$S/runtime/lib/python3.12/site-packages" "$S/runtime/lib/pkgconfig"
mkdir -p "$S/runtime/lib/python3.12/site-packages"
cp -R .venv/lib/python3.12/site-packages/. "$S/runtime/lib/python3.12/site-packages/"
find "$S" -type d -name __pycache__ -prune -exec rm -rf {} +
# The uv interpreter records the build machine's absolute prefix. Only edit staged files.
.venv/bin/python - "$BASE" "$S/runtime/lib/python3.12" <<'PYCONFIG'
import sys
from pathlib import Path
for config in Path(sys.argv[2]).glob('_sysconfigdata*.py'):
    config.write_text(config.read_text().replace(sys.argv[1], '/opt/north/runtime'))
PYCONFIG
lib="$S/runtime/lib/libpython3.12.dylib"
install_name_tool -id @rpath/libpython3.12.dylib "$lib"
codesign --force --sign - "$lib"
codesign --force --sign - "$APP"
codesign --verify "$APP"
mkdir -p dist
if [[ -e "dist/North Color Studio AI.app" ]]; then
    mv "dist/North Color Studio AI.app" "dist/North Color Studio AI.$(date +%s).app"
fi
mv "$APP" dist/
echo "Built dist/North Color Studio AI.app"
