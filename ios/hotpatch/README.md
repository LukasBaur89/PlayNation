# iOS-Hot-Patch – Build OHNE Mac, OHNE GitHub-Runner, OHNE gemieteten Mac

**Kurzfassung:** Änderungen an `ios/Pylux/Bridge/VideoDecoder.m` (inkl. aller O3D-/Shader-Strings, Defaults,
Parser) lassen sich komplett lokal auf Windows bauen, signieren und auf dem iPad installieren:

```powershell
python ios/hotpatch/hot_ios.py                # baut + signiert -> E:\pxplay\iosBuilds\PlayNation-hot-signed.ipa
python ios/hotpatch/hot_ios.py --install      # zusätzlich installieren, starten, pxhot.txt prüfen
```

Ablauf ca. 1–2 Minuten. Kein GitHub Actions, kein macOS-Runner, kein Xcode nötig.

## Voraussetzungen (einmalig, alles schon eingerichtet)

| Was | Wo (Default, per Env überschreibbar) |
|---|---|
| MSYS2 clang/lld/llvm-nm (arm64-crossfähig) | `C:\msys64\clang64\bin\clang.exe`, `ld64.lld.exe`, `llvm-nm.exe` (`PXHOT_MSYS`) |
| iPhoneOS-SDK 26.4 | `E:\pxplay\iossdks\iPhoneOS26.4.sdk` (`PXHOT_SDK`) – aus `xybp888/iOS-SDKs` (sparse checkout, Symlinks materialisiert!) |
| Basis-IPA (unsigned, arm64) | `E:\pxplay\iosBuilds\base\PlayNation-6758-unsigned.ipa` (`PXHOT_BASE_IPA`) – kann jedes unsigned PlayNation-IPA sein |
| Build-Ausgabe | `E:\pxplay\iosBuilds\` (`PXHOT_OUT`): `PlayNation-hot-signed.ipa`, `PlayNation-hot-unsigned.ipa`, `libpxhot.dylib`, `work/` |
| zsign + Zertifikat + Profil | `E:\playnation\zsign\zsign.exe`, `signing.p12` (pw `playnation`), `profiles\playnation.mobileprovision` |
| Gerät | iPad-UDID/Bundle in `E:\pxplay\sr001\pn_remote.py` (pymobiledevice3, WLAN `--remotepairing`) |

Fehlt das SDK: `git clone --filter=blob:none --no-checkout --depth 1 https://github.com/xybp888/iOS-SDKs.git iossdks`;
`git sparse-checkout set iPhoneOS26.4.sdk`; `git checkout`. Danach müssen die **Git-Symlinks** im SDK als echte
Dateien materialisiert werden (Windows-Git schreibt sonst nur den Linktext, z. B. `libSystem.tbd` mit 15 Bytes →
`ld64.lld: unhandled file type`): für jeden `ls-files -s`-Eintrag mit Modus `120000` die Zieldatei kopieren
(macht `E:\pxplay\o3d\hot\fix_sdk_symlinks.py` als Vorlage).

## Wie es funktioniert (und warum)

1. **Übersetzen:** `clang -target arm64-apple-ios18.4 -isysroot <SDK> -fobjc-arc -fblocks`
   kompiliert `VideoDecoder.m` (dabei werden dieselben `PATCH_HDR`-Ersetzungen wie in
   `ci/build_playnation.sh` angewandt: `output10Bit`, 8-bit-Fallback, PQ-Attachments).
2. **Klassen umbenennen** (in der Kopie, nicht im Repo): `PyluxVideoDecoder` → `PNHotVideoDecoder`,
   `PXFSRRenderer` → `PNHotFSRRenderer`, `PXPlaceboRenderer` → `PNHotPlaceboRenderer`,
   `PyluxVideoDecoderVideoSampleCallback` → `PNHotVideoSampleCallback`. Die Klasse wird als **NSObject**-Subklasse
   deklariert (nicht als Subklasse von `PyluxVideoDecoder` – die App exportiert keine ObjC-Klassensymbole) und
   bekommt die Properties/Ivars `width/height/codec/frameCallback/output10Bit` per `@synthesize`.
3. **Dylib linken** (`ld64.lld -dylib … -undefined dynamic_lookup`, alle Frameworks als `-framework`).
4. **app-lokale Symbole:** Die App exportiert nur Swift-Symbole; C-Funktionen/ObjC-Klassen der App sind `t`
   (lokal) → dyld findet sie nicht per `dynamic_lookup` (`symbol not found in flat namespace …`).
   Der erste Link wird daher per `llvm-nm -u` + Symboltabelle des Basis-Binaries analysiert; für jede
   app-lokale **Funktion** generiert das Skript eine Assembly-Trampoline (`Tramps.s`: `adrp/ldr/br x16`) plus
   einen Resolver (`Resolver.c`), der das Symbol zur Laufzeit aus der **nlist** des Main-Executables
   (inkl. Slide, `__LINKEDIT`) sucht. (Aktuell 10 Funktionen: `PXFG_*` Framegen + `chiaki_session_bridge_get_video_rx_snapshot`.)
5. **Injektion:** `LC_LOAD_DYLIB @executable_path/Frameworks/libpxhot.dylib` wird in den freien
   **Header-Padding-Bereich** (zwischen Load Commands und `__TEXT`-Section, ~6,8 KB frei) geschrieben –
   keine Offsets verschieben. Dylib nach `PlayNation.app/Frameworks/`.
6. **Signieren:** IPA zippen, `zsign` signiert App **und** `Frameworks/libpxhot.dylib`.
7. **Laufzeit-Hook (`HotGlue.m`):** Konstruktor hängt sich per `class_addMethod` auf
   `+alloc`/`+allocWithZone:` von `PyluxVideoDecoder` und liefert `PNHotVideoDecoder`-Instanzen aus.
   Somit läuft der gesamte neu kompilierte Code (Decoder, `PXFSRRenderer.render` mit O3D-Pipeline).
   `HotGlue.m` protokolliert nach `Documents/pxhot.txt` (`constructor`, `allocWithZone`, `created …`,
   `setDisplayLayer`, `createSession done`, `DNR selector …` bei fehlenden Selektoren).

## Wichtige Fallstricke (haben uns Stunden gekostet)

- **ARC + `+alloc`/`+allocWithZone:`:** Rückgabe braucht `__attribute__((ns_returns_retained))`, sonst
  autorelease → Objekt wird zu früh freigegeben → `unrecognized selector` auf wiederverwendetem Speicher.
- **ARC + init-Swizzle:** NIEMALS `initWith…` swizzlen, wenn die Ersatzmethode nicht zur `init`-Familie gehört
  (Name muss mit `init` beginnen) – ARC release't sonst das Ergebnis → Use-after-free. (Trace-Swizzles nur für
  `setDisplayLayer:`, `reset`, `createSession`, `feedSample:…`, `dealloc`.)
- **`setOutput10Bit:`:** Steht nur in der von CI gepatchten Header-Version, nicht im Repo – muss als Property
  deklariert werden, sonst `DNR selector setOutput10Bit:`.
- **Kein `-fmodules`** nötig; `-Wno-everything` gegen Warnungen.
- **SDK-Symlinks** müssen echte Dateien sein (siehe oben).
- **Dyld-Fehler sichtbar machen:** `python -m pymobiledevice3 developer dvt launch --stream <BID> --udid … --remotepairing`
  zeigt stderr der App (dyld/NSException-Meldungen). Crash-Reports: `pymobiledevice3 crash ls` / `crash pull <out> <name>`
  (`parse_ips.py` als Vorlage). Achtung: `--stream` und andere remotepairing-Befehle (HID-Tap) können parallel laufen,
  `syslog live` blockiert dagegen den Kanal.

## Verifikation

- `Documents/pxhot.txt` (per `pymobiledevice3 apps pull <BID> Documents/pxhot.txt …`): letzte Session endet mit
  `createSession done` (kein `DNR`, kein Abbruch).
- Screenshot während des Streams (`pymobiledevice3 developer dvt screenshot`).
- **Strong-Preset-Test:** extreme Werte pushen (z. B. `px.o3d.pop=0.12`, `contactAmt=0.8`, `castAmt=0.8`,
  `bgDesat=1.0`, `vignette=0.6`, `bloom=1.5`). Wenn das Bild sichtbar stark reagiert, sind die neuen
  Metal-Kernel zur Laufzeit kompiliert und aktiv. Danach normales Preset (`o3d_ctl.py push`) wiederherstellen.
- Hinweis: `Documents/perf.json` wird von der alten Binary geschrieben → `o3d*`-Felder sind 0 (kosmetisch).

## Grenzen

- Nur `VideoDecoder.m`. Swift-Dateien oder andere ObjC-Dateien brauchen einen Full-Build (GitHub-CI oder
  perspektivisch Swift-Cross-Toolchain – die iOS-SDK enthält `usr/lib/swift`).
- Die neue Dylib hat eigene statische Variablen; exportierte C-Funktionen, die die App direkt aufruft
  (`PXPlacebo*`, `PXPlaceboSaveShaderCache`), zeigen weiter auf die alte Kopie → libplacebo-Direktpfad
  (`px.placebo`) nicht garantiert; Standard ist aus.
- `PyluxVideoDecoderVideoSampleCallback` (Callback-Zeiger aus Swift) läuft weiter in der alten Binary, ruft aber
  Methoden auf unserer Instanz auf → dynamischer Dispatch in die neue Klasse (funktioniert).
