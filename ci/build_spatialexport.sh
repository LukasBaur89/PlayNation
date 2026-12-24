#!/usr/bin/env bash
# A64.7: SpatialExport-Probe (eigenstaendige Diagnose-App, NICHT Shipping). Echte MetalFX-Spatial-Basis exportieren.
set -euo pipefail
if [ -z "${DEVELOPER_DIR:-}" ]; then
  if [ -d /Applications/Xcode_26.3.app ]; then export DEVELOPER_DIR=/Applications/Xcode_26.3.app; else XC_NEWEST="$(ls -d /Applications/Xcode*.app 2>/dev/null | sort -V | tail -1 || true)"; if [ -n "$XC_NEWEST" ]; then export DEVELOPER_DIR="$XC_NEWEST"; fi; fi
fi
echo "DEVELOPER_DIR=${DEVELOPER_DIR:-system default} arch=$(uname -m)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
OUT=out_export; rm -rf "$OUT"; mkdir -p "$OUT/Payload/SpatialExport.app"
SDK="$(xcrun --sdk iphoneos --show-sdk-path)"; echo "=== SDK: $SDK"
xcrun --sdk iphoneos swiftc -parse-as-library -target arm64-apple-ios18.4 -sdk "$SDK" -O \
  tools/SpatialExport/SpatialExport.swift -o "$OUT/Payload/SpatialExport.app/SpatialExport" \
  -framework UIKit -framework Foundation -framework QuartzCore -framework Metal -framework MetalFX
cp tools/SpatialExport/A64StreamYUV.yuv "$OUT/Payload/SpatialExport.app/"
cat > "$OUT/Payload/SpatialExport.app/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.playnation.app</string>
<key>CFBundleExecutable</key><string>SpatialExport</string>
<key>CFBundleName</key><string>SpatialExport</string>
<key>CFBundleDisplayName</key><string>SpatialExport</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string><key>CFBundleVersion</key><string>1</string>
<key>MinimumOSVersion</key><string>18.4</string>
<key>UIDeviceFamily</key><array><integer>1</integer><integer>2</integer></array>
<key>UILaunchScreen</key><dict/>
<key>UISupportedInterfaceOrientations</key><array><string>UIInterfaceOrientationLandscapeLeft</string><string>UIInterfaceOrientationLandscapeRight</string></array>
</dict></plist>
PLIST
cd "$OUT"; zip -qry SpatialExport-unsigned.ipa Payload; ls -lh SpatialExport-unsigned.ipa
