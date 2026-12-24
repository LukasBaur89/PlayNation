#!/usr/bin/env bash
# A64.1: CoreMLProbe (eigenstaendige Diagnose-App, NICHT Shipping). Baut nur die Probe-App + Modell.
set -euo pipefail
if [ -z "${DEVELOPER_DIR:-}" ]; then
  if [ -d /Applications/Xcode_26.3.app ]; then
    export DEVELOPER_DIR=/Applications/Xcode_26.3.app
  else
    XC_NEWEST="$(ls -d /Applications/Xcode*.app 2>/dev/null | sort -V | tail -1 || true)"
    if [ -n "$XC_NEWEST" ]; then export DEVELOPER_DIR="$XC_NEWEST"; fi
  fi
fi
echo "DEVELOPER_DIR=${DEVELOPER_DIR:-system default} arch=$(uname -m)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT=out_probe
rm -rf "$OUT"
mkdir -p "$OUT/Payload/CoreMLProbe.app"
SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
echo "=== SDK: $SDK"
echo "=== CoreMLProbe"
xcrun --sdk iphoneos swiftc -parse-as-library -target arm64-apple-ios18.4 -sdk "$SDK" -O \
  tools/CoreMLProbe/CoreMLProbe.swift -o "$OUT/Payload/CoreMLProbe.app/CoreMLProbe" \
  -framework UIKit -framework Foundation -framework CoreML -framework QuartzCore -framework Metal -framework MetalFX
echo "=== coremlcompiler (main + zero-identity + v1-small + v2-init)"
xcrun coremlcompiler compile tools/CoreMLProbe/A64ResidualV0.mlpackage "$OUT/Payload/CoreMLProbe.app/"
xcrun coremlcompiler compile tools/CoreMLProbe/A64ResidualV0_zero.mlpackage "$OUT/Payload/CoreMLProbe.app/"
xcrun coremlcompiler compile tools/CoreMLProbe/A64ResidualV1.mlpackage "$OUT/Payload/CoreMLProbe.app/"
xcrun coremlcompiler compile tools/CoreMLProbe/A64ResidualV2.mlpackage "$OUT/Payload/CoreMLProbe.app/"
cp tools/CoreMLProbe/A64V2ParityInput.f16 "$OUT/Payload/CoreMLProbe.app/"
cp tools/CoreMLProbe/A64V2ParityRef.f32 "$OUT/Payload/CoreMLProbe.app/"
cp tools/CoreMLProbe/A64RealLuma1920x1080.raw "$OUT/Payload/CoreMLProbe.app/"
cp tools/CoreMLProbe/A64RealLuma1920x1080.json "$OUT/Payload/CoreMLProbe.app/"
ls -la "$OUT/Payload/CoreMLProbe.app/"
cat > "$OUT/Payload/CoreMLProbe.app/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key><string>com.playnation.app</string>
  <key>CFBundleExecutable</key><string>CoreMLProbe</string>
  <key>CFBundleName</key><string>CoreMLProbe</string>
  <key>CFBundleDisplayName</key><string>CoreMLProbe</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>MinimumOSVersion</key><string>18.4</string>
  <key>UIDeviceFamily</key><array><integer>1</integer><integer>2</integer></array>
  <key>UILaunchScreen</key><dict/>
  <key>UISupportedInterfaceOrientations</key>
  <array><string>UIInterfaceOrientationLandscapeLeft</string><string>UIInterfaceOrientationLandscapeRight</string></array>
</dict>
</plist>
PLIST
cd "$OUT"
zip -qry CoreMLProbe-unsigned.ipa Payload
ls -lh CoreMLProbe-unsigned.ipa
