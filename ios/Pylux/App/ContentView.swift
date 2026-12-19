// PlayNation main screen built from the PXPlay FXML layouts.

import SwiftUI
import Combine
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var hostStore = HostStore()
    @State private var showSettings = false
    @State private var showAccountView = false
    @State private var npsso = SecureStore.shared.npsso
    @State private var isLoggedIn = !SecureStore.shared.npsso.isEmpty

    var body: some View {
        NavigationStack {
            PXHomeView(
                hostStore: hostStore,
                isLoggedIn: isLoggedIn,
                onSignIn: { showAccountView = true },
                onSettings: { showSettings = true }
            )
            .navigationBarHidden(true)
        }
        .preferredColorScheme(.dark)
        .onAppear {
            pxApplyHdr120Defaults()
            pxApplyImageQuality6248()
            pxApplyStickFix6249()
            let storedNpsso = SecureStore.shared.npsso
            if !storedNpsso.isEmpty {
                isLoggedIn = true
                hostStore.exchangeNpssoAndDiscover(storedNpsso)
            }
        }
        .sheet(isPresented: $showSettings, onDismiss: {
            let freshNpsso = SecureStore.shared.npsso
            if freshNpsso != npsso {
                npsso = freshNpsso
                isLoggedIn = !freshNpsso.isEmpty
                if !freshNpsso.isEmpty {
                    hostStore.exchangeNpssoAndDiscover(freshNpsso)
                }
            }
        }) {
            NavigationStack {
                PXPlaySettingsView()
                    .environmentObject(hostStore)
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Fertig") { showSettings = false }
                        }
                    }
            }
        }
        .sheet(isPresented: $showAccountView, onDismiss: {
            let freshNpsso = SecureStore.shared.npsso
            if freshNpsso != npsso {
                npsso = freshNpsso
                isLoggedIn = !freshNpsso.isEmpty
                if !freshNpsso.isEmpty {
                    hostStore.exchangeNpssoAndDiscover(freshNpsso)
                }
            }
        }) {
            NavigationStack {
                AccountView(isLoggedIn: $isLoggedIn)
                    .environmentObject(hostStore)
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Fertig") { showAccountView = false }
                        }
                    }
            }
        }
    }
}

#Preview {
    ContentView()
}

// MARK: - PXPlay UI (merged from PXPlayUI.swift)

// PXPlay-style UI for PlayNation.
// Structure and labels follow the original PXPlay FXML layouts:
// MenuView.fxml, HomeView.fxml, SettingView.fxml,
// StreamingSettingsView.fxml and VideoSettingsView.fxml.


enum PXTheme {
    static let backgroundTop = Color(red: 0.05, green: 0.20, blue: 0.55)
    static let backgroundBottom = Color(red: 0.02, green: 0.08, blue: 0.28)
    static let card = Color.white.opacity(0.08)
    static let cardBorder = Color.white.opacity(0.16)
    static let accent = Color(red: 0.0, green: 0.62, blue: 0.95)
    static let secondaryText = Color.white.opacity(0.62)
}

struct PXBackground: View {
    var body: some View {
        LinearGradient(
            colors: [PXTheme.backgroundTop, PXTheme.backgroundBottom],
            startPoint: .top,
            endPoint: .bottom
        )
    }
}

// MARK: - Home (MenuView + HomeView)

func pxApplyBestSettings() {
    var prefs = StreamPreferences.load()
    prefs.resolutionIndex = 3
    prefs.fps = 60
    prefs.bitrate = 100000
    prefs.codec = 2
    prefs.save()

    let d = UserDefaults.standard
    d.set(2, forKey: "px.bitrateMode")
    d.set(100000, forKey: "px.bitrateValue")
    d.set(false, forKey: "px.automaticRemote")
    d.set(0, forKey: "px.videoFormat")
    d.set(0, forKey: "px.ambient")
    d.set(1, forKey: "px.terminationAction")
    d.set(true, forKey: "px.hotkeyClose")
    d.set(false, forKey: "px.disableKeyboard")
    d.set(true, forKey: "px.gyroReset")
    d.set(0, forKey: "px.operatingMode")
    d.set(false, forKey: "px.performanceOverlay")
    d.set(false, forKey: "px.wifiLock")
    d.set(false, forKey: "px.disableAudio")
    d.set(false, forKey: "px.compatMode")

    d.set(1, forKey: "px.renderer")
    d.set(0, forKey: "px.decoder")
    // 6248: gemessene Bildkette. MagicSR Balanced 2x + RCAS -0.10 +
    // kantenmaskierte Entkoernung 0.5 (siehe pxApplyImageQuality6248).
    d.set(3, forKey: "px.superRes")
    d.set(0, forKey: "px.placebo")
    d.set(false, forKey: "px.metalFX")
    d.set(false, forKey: "px.metalFXWanted")
    d.set(0, forKey: "px.mfxSplit")
    d.set(false, forKey: "px.forceHdr")
    d.set(1, forKey: "px.renderingPreset")
    d.set(0, forKey: "px.customShader")
    d.set(0, forKey: "px.fsr1")
    d.set(-0.15, forKey: "px.fsr1Sharpness")
    d.set(false, forKey: "px.magicLanczos")
    d.set(0.0, forKey: "px.magicDenoise")
    d.set(1.0, forKey: "px.magicDenoiseOut")
    d.set(1, forKey: "px.magicSharpenLevel")
    d.set(0.004, forKey: "px.magicDnLo")
    d.set(0.04, forKey: "px.magicDnHi")
    d.set(60, forKey: "px.displayHz")
    d.set(0, forKey: "px.frameGeneration")
    d.set(true, forKey: "px.vsync")
    d.set(1, forKey: "px.framePacing")
    d.set(0, forKey: "px.framePresentation")
    d.set(true, forKey: "px.errorConcealment")
    d.set(true, forKey: "px.bitstreamParsing")
    d.set(false, forKey: "px.softwareFallback")

    d.set(0.0, forKey: "px.sharpness")
    d.set(0.0, forKey: "px.texture")
    d.set(0.0, forKey: "px.denoise")

    d.set(false, forKey: "px.useKeyboardAsGamepad")
    d.set(false, forKey: "px.alwaysRequestKeyFrame")
    d.set(1, forKey: "px.gamepadRefreshRate")
    // 6247: Spitzenfilter standardmaessig AN. Der rechte Stick meldet im
    // Ruhezustand Ausreisser bis +-1.0 (gemessen); ohne Filter geht jede
    // Spitze als Vollausschlag an die Konsole.
    d.set(1, forKey: "px.stickFilter")
    d.set(1, forKey: "px.bufferedFrames")
    d.synchronize()
}

/// 6165: HDR + luminance roll-off + frame generation. The SDR path was too
/// expensive (HQ tone map ~13-17 ms) and its 8-bit intermediate broke the
/// frame-gen blit (fgWin=0). HDR passthrough is 7-8.5 ms, the 6154 roll-off
/// keeps the sky from clipping, and the 16-bit intermediate makes frame
/// generation work. One-time defaults; the UI can change them afterwards.
func pxApplyHdr120Defaults() {
    let d = UserDefaults.standard
    let key = "px.hdr120Defaults6210"
    guard !d.bool(forKey: key) else { return }

    d.set(true, forKey: "px.hdr10")           // HDR PQ passthrough + roll-off hook
    d.set(false, forKey: "px.forceHdr")
    d.set(true, forKey: "px.metalFX")
    d.set(true, forKey: "px.metalFXWanted")
    d.set(1, forKey: "px.mfx16")              // 16F intermediate: frame-gen blit needs it
    d.set(1, forKey: "px.frameGeneration")
    d.set(0, forKey: "px.mfxSplit")
    d.set(120, forKey: "px.displayHz")
    d.set(2, forKey: "px.bufferedFrames")     // queue 6
    // 6172: the install reset wiped these internal renderer keys, and the
    // previous migrations never wrote them. Without px.placebo the view leaves
    // the libplacebo CAMetalLayer hidden and shows the raw AVSampleBuffer layer:
    // soft, grey, no MetalFX, no frame generation. This is what happened.
    d.set(1, forKey: "px.placebo")
    d.set(2, forKey: "px.superRes")
    d.set(1, forKey: "px.renderer")
    d.set(0, forKey: "px.decoder")
    d.set(1, forKey: "px.renderingPreset")
    d.set(true, forKey: "px.vsync")
    d.set(1, forKey: "px.framePacing")
    // 6170: raw HDR passthrough. hdrPeak == hdrGamePeak disables the roll-off
    // hook; the neutral pr* values disable every colour/brightness term in the
    // photoreal shader (only CAS/detail sharpening remains). The renderer drops
    // color_map, peak-detect, dither, deband and sigmoidization, and MetalFX
    // runs linear on PQ instead of applying the perceptual SDR curve.
    d.set(800.0, forKey: "px.hdrPeak")
    d.set(800.0, forKey: "px.hdrGamePeak")
    d.set(1.0, forKey: "px.hdrLight")
    d.set(0, forKey: "px.srcPrim")
    d.set(true, forKey: "px.photoreal")
    // 6175: less sharpening on the 1080p stream; the new post-upscale CAS
    // (px.cas) does the detail work at panel resolution, where it belongs.
    d.set(0.15, forKey: "px.prCAS")
    d.set(1.0, forKey: "px.prSat")
    d.set(1.0, forKey: "px.prContrast")
    d.set(1.0, forKey: "px.prGamma")
    d.set(0.0, forKey: "px.prTemp")
    d.set(0.0, forKey: "px.prLift")
    d.set(0.0, forKey: "px.prTeal")
    d.set(0.0, forKey: "px.prGrain")
    d.set(0.30, forKey: "px.prDetail")
    d.set(false, forKey: "px.prLUT")
    d.set(0.0, forKey: "px.prDeband")
    d.set(0, forKey: "px.toneMode")
    d.set(0, forKey: "px.tone")
    d.set(0, forKey: "px.toneAuto")
    d.set(false, forKey: "px.deband")

    // 6175: sharpening on the upscaled image and a ghost-free frame-gen
    // fallback. Both are live over remote.json (cas / fgFallback).
    d.set(0.25, forKey: "px.cas")
    d.set(1, forKey: "px.fgFallback")
    // 6249: Spitzenfilter AN. Der rechte DualSense-Stick meldet im Ruhezustand
    // Ausreisser bis +-1.0; ohne Filter wird jede Spitze ein Vollausschlag.
    d.set(1, forKey: "px.stickFilter")

    // 6176: quality first. EWA Lanczos instead of MetalFX Spatial, no
    // sharpening on the 1080p stream (it only made encoder noise visible),
    // and no interpolated frames - all three can be switched back live.
    d.set(1, forKey: "px.upscaler")
    d.set(0.0, forKey: "px.prCAS")
    d.set(0.0, forKey: "px.prDetail")
    d.set(0.2, forKey: "px.cas")
    d.set(0, forKey: "px.frameGeneration")

    // 6190: measured on the device, 2732x1536, HDR:
    //   EWA                  ~16 ms  -> never 120 Hz
    //   MetalFX              9.1 ms  -> just over the 8.3 ms budget
    //   MetalFX, no roll-off 7.7 ms  -> fits, 120 Hz is reachable
    // The HDR roll-off hook alone cost 1.4 ms (900->700 nits). With peak ==
    // game peak the renderer does no tone mapping, which is also the "raw HDR"
    // the picture was tuned for.
    // 6210: the configuration that was measured and accepted on the device
    // (60 fps, 1-3 ms, flat memory). The previous block - MetalFX + frame
    // generation + 120 Hz - was measured at 41 fps with hard edges, so a fresh
    // install must not land there again. Everything below is deliberate:
    d.set(1, forKey: "px.upscaler")        // EWA (libplacebo), not MetalFX
    d.set(0, forKey: "px.ewaSharp")        // lanczossharp; 4-lobe was ~10x slower
    d.set(false, forKey: "px.metalFXWanted")
    d.set(false, forKey: "px.metalFX")
    d.set(true, forKey: "px.photoreal")    // sharpening on the 1080p stage
    d.set(0.30, forKey: "px.prCAS")
    d.set(0.20, forKey: "px.prDetail")
    d.set(1.0, forKey: "px.prSat")         // neutral: no colour grading
    d.set(1.0, forKey: "px.prContrast")
    d.set(1.0, forKey: "px.prGamma")
    d.set(0, forKey: "px.fsr1")
    // px.cas sharpens on the panel resolution and cost 11-19 ms there. It stays
    // off; the sharpening above is the cheap equivalent.
    d.set(0.0, forKey: "px.cas")
    d.set(0, forKey: "px.frameGeneration") // no synthetic frames
    d.set(60, forKey: "px.displayHz")      // 120 Hz without frame gen only costs power
    d.set(800.0, forKey: "px.hdrPeak")     // gentle roll-off, blacks untouched
    d.set(900.0, forKey: "px.hdrGamePeak")
    d.set(1.0, forKey: "px.hdrLight")

    var prefs = StreamPreferences.load()
    prefs.motionSource = .off
    // 6173: the on-screen controls can leave a phantom stick/touch that pans
    // the camera while a physical controller is used. Off by default; the UI
    // can turn them back on.
    prefs.onScreenControlsEnabled = false
    prefs.touchpadOnlyEnabled = false
    prefs.save()

    d.set(true, forKey: key)
    d.synchronize()
}

/// 6248: gemessene Bildkette (12.12.2026, GPU-Dump 3840x2160 -> 2732x1537).
///
/// MagicSR Balanced 2x ist der KI-Upscaler (DLSS-artig, raeumlich):
/// 1920x1080 -> 3840x2160. Danach RCAS -0.10 und eine leichte, nur auf
/// flache Flaechen wirkende Entkoernung auf Zielgroesse.
///
/// Messung gegen den bisherigen Stand (MagicSR Balanced + RCAS -0.05):
///   RCAS -0.10   Textur +8,0 %  Tiefe +2,3 %  Alias +3,4 %  Korn -2,1 %
///   dnOut 0.5    Korn -26,2 %   Textur -2,6 % (nur Flaechen, Kanten bleiben)
/// Zusammen: mehr Textur/Tiefe als vorher, deutlich weniger Korn, Alias weiter
/// unter dem der MetalFX-2x-Kette. Der Display-Downscale (magicLanczos aus)
/// war in allen drei Metriken besser als Lanczos/Bilinear/Box.
func pxApplyImageQuality6248() {
    let d = UserDefaults.standard
    let key = "px.imageQuality6248"
    guard !d.bool(forKey: key) else { return }

    d.set(3, forKey: "px.superRes")          // MagicSR Speed (KI, 2x)
    d.set(0, forKey: "px.placebo")           // GPU-Pfad, nicht libplacebo
    d.set(0.0, forKey: "px.cas")             // CAS im Placebo-Pfad: aus
    d.set(false, forKey: "px.magicLanczos")  // Anzeige skaliert (gemessen besser)
    d.set(-0.15, forKey: "px.fsr1Sharpness") // RCAS
    d.set(1, forKey: "px.magicSharpenLevel") // Vendor-Sharpen 1: +22,8 % Textur
    d.set(0.0, forKey: "px.magicDenoise")    // vor der KI nachweislich wirkungslos
    d.set(1.0, forKey: "px.magicDenoiseOut") // -24 % Korn bei voller Textur
    d.set(0.004, forKey: "px.magicDnLo")
    d.set(0.04, forKey: "px.magicDnHi")
    d.set(false, forKey: "px.metalFX")
    d.set(false, forKey: "px.metalFXWanted")
    d.set(0, forKey: "px.frameGeneration")   // keine synthetischen Bilder
    d.set(60, forKey: "px.displayHz")
    d.set(true, forKey: "px.hdr10")
    d.set(2, forKey: "px.bitrateMode")
    d.set(80000, forKey: "px.bitrateValue")
    d.set(true, forKey: key)
    d.synchronize()
}

/// 6249: Controller-Drift des rechten Sticks.
///
/// Gemessen am Gerät: der rechte Stick ruht bei -0.03 bis -0.06 (Y) und
/// meldet sporadisch Spitzen bis +-1.0. Beides zusammen erzeugt den
/// "Kamera zieht nach oben"-Effekt. Fix:
///   - Spitzenfilter (5er-Median + Slew) an,
///   - getrennte Deadzones (rechts 0.22 statt 0.20),
///   - einmalige Neukalibrierung des Ruhepunkts.
/// Live tunen: params.txt mit dzL=... / dzR=... (0.05-0.40), stickRecal=1.
func pxApplyStickFix6249() {
    let d = UserDefaults.standard
    let key = "px.stickFix6249"
    guard !d.bool(forKey: key) else { return }
    d.set(1, forKey: "px.stickFilter")
    d.set(0.20, forKey: "px.stickDeadzoneL")
    d.set(0.22, forKey: "px.stickDeadzoneR")
    d.set(1, forKey: "px.stickRecal")
    d.set(true, forKey: key)
    d.synchronize()
}

struct PXBestSettingsButton: View {
    @State private var applied = false

    var body: some View {
        Button {
            pxApplyBestSettings()
            applied = true
        } label: {
            Label("Beste Qualität anwenden", systemImage: "wand.and.stars")
        }
        .alert("Beste Werte gesetzt", isPresented: $applied) {
            Button("OK", role: .cancel) {}
        } message: {
            Text("1080p, 60 FPS, 80 Mbit, HEVC + HDR, MagicSR Balanced + RCAS + Entkörnungsstufe.")
        }
    }
}

struct PXHomeView: View {
    @ObservedObject var hostStore: HostStore
    let isLoggedIn: Bool
    let onSignIn: () -> Void
    let onSettings: () -> Void

    var body: some View {
        ZStack {
            PXBackground().ignoresSafeArea()

            VStack(spacing: 0) {
                HStack(spacing: 12) {
                    Image(systemName: "play.tv.fill")
                        .font(.system(size: 22, weight: .semibold))
                        .foregroundColor(.white)
                    Text("PlayNation")
                        .font(.system(size: 24, weight: .heavy, design: .rounded))
                        .foregroundColor(.white)
                    Spacer()
                    Button(action: onSettings) {
                        Image(systemName: "gearshape.fill")
                            .font(.system(size: 18))
                            .foregroundColor(.white.opacity(0.85))
                            .frame(width: 44, height: 40)
                    }
                }
                .padding(.horizontal, 20)
                .padding(.top, 8)

                VStack(spacing: 12) {
                    PXMenuButton(
                        title: "Lokal verbinden",
                        icon: "wifi",
                        action: { hostStore.setDiscoveryActive(true) }
                    )
                    PXMenuButton(
                        title: "Remote verbinden",
                        icon: "globe",
                        action: {
                            if isLoggedIn {
                                hostStore.setDiscoveryActive(true)
                            } else {
                                onSignIn()
                            }
                        }
                    )
                    PXMenuButton(
                        title: "Konsole aufwecken",
                        icon: "power",
                        action: { hostStore.setDiscoveryActive(true) }
                    )
                    if !isLoggedIn {
                        Button(action: onSignIn) {
                            Text("PSN anmelden")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundColor(.white)
                                .padding(.vertical, 8)
                                .frame(maxWidth: .infinity)
                                .background(PXTheme.card)
                                .clipShape(RoundedRectangle(cornerRadius: 10))
                        }
                    }
                }
                .padding(.horizontal, 18)
                .padding(.vertical, 14)

                RemotePlayView(isLoggedIn: isLoggedIn, onSignInTapped: onSignIn)
                    .environmentObject(hostStore)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
    }
}

struct PXMenuButton: View {
    let title: String
    let icon: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 14) {
                Image(systemName: icon)
                    .font(.system(size: 18, weight: .semibold))
                    .foregroundColor(.white)
                    .frame(width: 38, height: 38)
                    .background(PXTheme.accent.opacity(0.35))
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                Text(title)
                    .font(.system(size: 17, weight: .bold))
                    .foregroundColor(.white)
                Spacer()
                Image(systemName: "chevron.right")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(PXTheme.secondaryText)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
            .background(PXTheme.card)
            .overlay(
                RoundedRectangle(cornerRadius: 14)
                    .stroke(PXTheme.cardBorder, lineWidth: 1)
            )
            .clipShape(RoundedRectangle(cornerRadius: 14))
        }
        .buttonStyle(.plain)
    }
}

// MARK: - Settings (SettingView + StreamingSettingsView + VideoSettingsView)

struct PXPlaySettingsView: View {
    @EnvironmentObject var hostStore: HostStore

    var body: some View {
        List {
            Section {
                PXBestSettingsButton()
            } footer: {
                Text("Setzt 1080p, 60 FPS, 100 Mbit, HEVC+HDR und die Bildfilter auf die empfohlenen Werte.")
            }

            Section {
                NavigationLink("Streaming") { PXStreamingSettingsView() }
                NavigationLink("Video") { PXVideoSettingsView() }
                NavigationLink("Audio") { PXAudioSettingsView() }
                NavigationLink("Gamepad") { PXGamepadSettingsView() }
                NavigationLink("Tastatur") { PXKeyboardSettingsView() }
                NavigationLink("Oberfläche") { PXUISettingsView() }
                NavigationLink("Experimentell") { PXExperimentalSettingsView() }
                NavigationLink("Logging") { PXLoggingSettingsView() }
            } footer: {
                Text("Die Einstellungen entsprechen PXPlay. Nicht jede PXPlay-Option hat auf iOS eine eigene Hardware-Entsprechung; die Stream-Optionen werden direkt übernommen.")
            }

            Section {
                NavigationLink("Alle bisherigen Einstellungen") {
                    SettingsView().environmentObject(hostStore)
                }
            }
        }
        .navigationTitle("Einstellungen")
        .navigationBarTitleDisplayMode(.inline)
        .scrollContentBackground(.hidden)
        .background(PXBackground().ignoresSafeArea())
        .preferredColorScheme(.dark)
    }
}

struct PXOption<Content: View>: View {
    let title: String
    let summary: String?
    let content: Content

    init(title: String, summary: String? = nil, @ViewBuilder content: () -> Content) {
        self.title = title
        self.summary = summary
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.system(size: 15, weight: .semibold))
                .foregroundColor(.white)
            content
            if let summary {
                Text(summary)
                    .font(.system(size: 11))
                    .foregroundColor(PXTheme.secondaryText)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.vertical, 2)
    }
}

struct PXStreamingSettingsView: View {
    @State private var prefs = StreamPreferences.load()
    @AppStorage("px.bitrateMode") private var bitrateMode = 2
    @AppStorage("px.bitrateValue") private var bitrateValue = 100000
    @AppStorage("px.automaticRemote") private var automaticRemote = false
    @AppStorage("px.videoFormat") private var videoFormat = 0
    @AppStorage("px.ambient") private var ambient = 0
    @AppStorage("px.terminationAction") private var terminationAction = 0
    @AppStorage("px.hotkeyClose") private var hotkeyClose = true
    @AppStorage("px.disableKeyboard") private var disableKeyboard = false
    @AppStorage("px.gyroReset") private var gyroReset = true
    @AppStorage("px.operatingMode") private var operatingMode = 0
    @AppStorage("px.performanceOverlay") private var performanceOverlay = false
    @AppStorage("px.wifiLock") private var wifiLock = false
    @AppStorage("px.disableAudio") private var disableAudio = false
    @AppStorage("px.compatMode") private var compatMode = false

    var body: some View {
        Form {
            Section("Streaming") {
                PXOption(title: "Auflösung", summary: "Höhere Auflösung erfordert eine stabile und schnelle Verbindung.") {
                    Picker("Auflösung", selection: $prefs.resolutionIndex) {
                        Text("2160p (3840x2160) - Test").tag(4)
                        Text("Beste (1080p)").tag(3)
                        Text("Hoch (720p)").tag(2)
                        Text("Standard (540p)").tag(1)
                        Text("Niedrig (360p)").tag(0)
                    }
                    .labelsHidden()
                    .onChange(of: prefs.resolutionIndex) { _ in prefs.save() }
                }

                PXOption(title: "Bildwiederholrate") {
                    Picker("FPS", selection: $prefs.fps) {
                        Text("60 FPS").tag(60)
                        Text("30 FPS").tag(30)
                    }
                    .labelsHidden()
                    .onChange(of: prefs.fps) { _ in prefs.save() }
                }

                PXOption(title: "Bitrate-Modus", summary: "Auto passt die Bitrate laufend an. Startwert beginnt mit dem Wert und passt weiter an. Manuell hält die Bitrate fest.") {
                    Picker("Bitrate-Modus", selection: $bitrateMode) {
                        Text("Auto").tag(0)
                        Text("Bitrate-Startwert").tag(1)
                        Text("Manuell").tag(2)
                    }
                    .labelsHidden()
                    .onChange(of: bitrateMode) { _ in applyBitrate() }
                }

                if bitrateMode != 0 {
                    PXOption(title: "Bitrate-Wert", summary: "Ein hoher Wert erfordert ein stabiles und schnelles Netzwerk.") {
                        HStack {
                            TextField("kbps", value: $bitrateValue, format: .number)
                                .keyboardType(.numberPad)
                                .textFieldStyle(.roundedBorder)
                            Text("kbps").foregroundColor(PXTheme.secondaryText)
                        }
                        .onChange(of: bitrateValue) { _ in applyBitrate() }
                    }
                }

                PXOption(title: "Automatische Remote-Verbindung", summary: "Experimentell: nutzt PSN-Anmeldedaten, um automatisch eine Internet-Verbindung aufzubauen.") {
                    Toggle("Automatische Remote-Verbindung", isOn: $automaticRemote).labelsHidden()
                }

                PXOption(title: "Videostream-Format", summary: "Legt fest, wie das Video den Bildschirm ausfüllt.") {
                    Picker("Videostream-Format", selection: $videoFormat) {
                        Text("An Bildschirm anpassen").tag(0)
                        Text("Vergrößert").tag(1)
                        Text("Gestreckt").tag(2)
                    }
                    .labelsHidden()
                }

                PXOption(title: "Ambient-Hintergrund", summary: "Füllt den ungenutzten Bereich um das Video.") {
                    Picker("Ambient-Hintergrund", selection: $ambient) {
                        Text("Aus").tag(0)
                        Text("Ambient-Farben").tag(1)
                        Text("Unscharfes Video").tag(2)
                        Text("Ränder erweitern").tag(3)
                    }
                    .labelsHidden()
                }

                PXOption(title: "Aktion bei Stream-Ende") {
                    Picker("Aktion bei Stream-Ende", selection: $terminationAction) {
                        Text("Nichts").tag(0)
                        Text("Menü anzeigen").tag(1)
                        Text("App beenden").tag(2)
                    }
                    .labelsHidden()
                }

                Toggle("Hotkey zum Schließen", isOn: $hotkeyClose)
                Toggle("Tastatur deaktivieren", isOn: $disableKeyboard)
                Toggle("Gyro-Reset aktivieren", isOn: $gyroReset)
                Toggle("Stream-Performance-Overlay", isOn: $performanceOverlay)
                Toggle("WLAN-Zugangspunkt fixieren", isOn: $wifiLock)
                Toggle("Audioverarbeitung deaktivieren", isOn: $disableAudio)
                Toggle("Stream-Kompatibilitätsmodus", isOn: $compatMode)

                PXOption(title: "Betriebsmodus") {
                    Picker("Betriebsmodus", selection: $operatingMode) {
                        Text("Normal").tag(0)
                        Text("Spielemodus").tag(1)
                    }
                    .labelsHidden()
                }
            }

            Section {
                Button("Einstellungen zurücksetzen", role: .destructive) {
                    prefs = StreamPreferences()
                    prefs.save()
                    bitrateMode = 1
                    bitrateValue = 50000
                    automaticRemote = false
                    videoFormat = 0
                    ambient = 0
                    terminationAction = 0
                    hotkeyClose = true
                    disableKeyboard = false
                    gyroReset = true
                    operatingMode = 0
                    performanceOverlay = false
                    wifiLock = false
                    disableAudio = false
                    compatMode = false
                }
            }
        }
        .navigationTitle("Streaming")
        .navigationBarTitleDisplayMode(.inline)
        .scrollContentBackground(.hidden)
        .background(PXBackground().ignoresSafeArea())
        .preferredColorScheme(.dark)
        .onAppear { applyBitrate() }
    }

    private func applyBitrate() {
        prefs.bitrate = bitrateMode == 0 ? 0 : min(1000000, max(2000, bitrateValue))
        prefs.save()
    }
}

struct PXVideoSettingsView: View {
    @State private var prefs = StreamPreferences.load()
    @AppStorage("px.hdr10") private var hdrOutput = false
    @AppStorage("px.customShaderName") private var customShaderName = ""
    @AppStorage("px.customShaderImportedText") private var importedShaderText = ""
    @AppStorage("px.customShaderText") private var customShaderText = ""
    @State private var showShaderImporter = false

    private let pxCASShader = """
//!HOOK MAIN
//!BIND HOOKED
//!DESC PlayNation CAS (mild)

vec4 hook() {
    vec4 c = HOOKED_texOff(vec2( 0.0,  0.0));
    vec4 n = HOOKED_texOff(vec2( 0.0, -1.0));
    vec4 s = HOOKED_texOff(vec2( 0.0,  1.0));
    vec4 w = HOOKED_texOff(vec2(-1.0,  0.0));
    vec4 e = HOOKED_texOff(vec2( 1.0,  0.0));

    vec3 mn = min(min(n.rgb, s.rgb), min(w.rgb, e.rgb));
    vec3 mx = max(max(n.rgb, s.rgb), max(w.rgb, e.rgb));
    mn = min(mn, c.rgb);
    mx = max(mx, c.rgb);

    vec3 rcp = 1.0 / max(mx, vec3(1e-5));
    vec3 amp = clamp(min(mn, 1.0 - mx) * rcp, 0.0, 1.0);
    amp = sqrt(amp);

    vec3 wgt = amp * -0.12;
    vec3 res = (c.rgb + wgt * (n.rgb + s.rgb + w.rgb + e.rgb)) / (1.0 + 4.0 * wgt);
    return vec4(clamp(res, 0.0, 1.0), c.a);
}
"""

    private let pxFilmGrain = """
//!HOOK MAIN
//!BIND HOOKED
//!DESC PlayNation Filmkorn (dezent)

float px_hash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vec4 hook() {
    vec4 c = HOOKED_tex(HOOKED_pos);
    float l = dot(c.rgb, vec3(0.2126, 0.7152, 0.0722));
    float g = px_hash(HOOKED_pos * HOOKED_size) - 0.5;
    float amp = 0.02 * (0.4 + 0.6 * l);
    return vec4(clamp(c.rgb + g * amp, 0.0, 1.0), c.a);
}
"""

    private let pxAdaptiveSharpen = """
// Adaptive sharpen - version 2021-10-17 (bacondither / igv), mild preset
//!HOOK OUTPUT
//!BIND HOOKED
//!DESC adaptive-sharpen

#define curve_height    0.5
#define overshoot_ctrl  false
#define curveslope      0.5
#define L_compr_low     0.167
#define L_compr_high    0.334
#define D_compr_low     0.250
#define D_compr_high    0.500
#define scale_lim       0.1
#define scale_cs        0.056
#define pm_p            1.0

#define max4(a,b,c,d)  ( max(max(a, b), max(c, d)) )
#define soft_if(a,b,c) ( sat((a + b + c + 0.056/2.5)/(maxedge + 0.03/2.5) - 0.85) )
#define soft_lim(v,s)  ( sat(abs(v/s)*(27.0 + pow(v/s, 2.0))/(27.0 + 9.0*pow(v/s, 2.0)))*s )
#define wpmean(a,b,w)  ( pow(w*pow(abs(a), pm_p) + abs(1.0-w)*pow(abs(b), pm_p), (1.0/pm_p)) )
#define get(x,y)       ( HOOKED_texOff(vec2(x, y)).rgb )
#define sat(x)         ( clamp(x, 0.0, 1.0) )
#define dxdy(val)      ( length(fwidth(val)) )
#define CtL(RGB)       ( sqrt(dot(sat(RGB)*sat(RGB), vec3(0.2126, 0.7152, 0.0722))) )
#define b_diff(pix)    ( (blur-luma[pix])*(blur-luma[pix]) )

vec4 hook() {
    vec3 c[25] = vec3[](get( 0, 0), get(-1,-1), get( 0,-1), get( 1,-1), get(-1, 0),
                        get( 1, 0), get(-1, 1), get( 0, 1), get( 1, 1), get( 0,-2),
                        get(-2, 0), get( 2, 0), get( 0, 2), get( 0, 3), get( 1, 2),
                        get(-1, 2), get( 3, 0), get( 2, 1), get( 2,-1), get(-3, 0),
                        get(-2, 1), get(-2,-1), get( 0,-3), get( 1,-2), get(-1,-2));
    float e[13] = float[](dxdy(c[0]),  dxdy(c[1]),  dxdy(c[2]),  dxdy(c[3]),  dxdy(c[4]),
                          dxdy(c[5]),  dxdy(c[6]),  dxdy(c[7]),  dxdy(c[8]),  dxdy(c[9]),
                          dxdy(c[10]), dxdy(c[11]), dxdy(c[12]));
    float luma[25] = float[](CtL(c[0]), CtL(c[1]), CtL(c[2]), CtL(c[3]), CtL(c[4]), CtL(c[5]), CtL(c[6]),
                             CtL(c[7]),  CtL(c[8]),  CtL(c[9]),  CtL(c[10]), CtL(c[11]), CtL(c[12]),
                             CtL(c[13]), CtL(c[14]), CtL(c[15]), CtL(c[16]), CtL(c[17]), CtL(c[18]),
                             CtL(c[19]), CtL(c[20]), CtL(c[21]), CtL(c[22]), CtL(c[23]), CtL(c[24]));
    float c0_Y = luma[0];
    float blur = (2.0 * (luma[2]+luma[4]+luma[5]+luma[7]) + (luma[1]+luma[3]+luma[6]+luma[8]) + 4.0 * luma[0]) / 16.0;
    float c_comp = sat(0.266666681f + 0.9*exp2(blur * blur * -7.4));
    float edge = ( 1.38*b_diff(0)
                 + 1.15*(b_diff(2) + b_diff(4) + b_diff(5) + b_diff(7))
                 + 0.92*(b_diff(1) + b_diff(3) + b_diff(6) + b_diff(8))
                 + 0.23*(b_diff(9) + b_diff(10) + b_diff(11) + b_diff(12)) ) * c_comp;
    vec2 cs = vec2(L_compr_low, D_compr_low);
    const vec3 w1 = vec3(0.5, 1.0, 1.41421356237);
    const vec3 w2 = vec3(0.86602540378, 1.0, 0.54772255751);
    vec3 dW = pow(mix( w1, w2, sat(2.4*edge - 0.82)), vec3(2.0));
    float modif_e0 = 3.0 * e[0] + 0.02/2.5;
    float weights[12] = float[](( min(modif_e0/e[1],  dW.y) ), ( dW.x ),
                                ( min(modif_e0/e[3],  dW.y) ), ( dW.x ), ( dW.x ),
                                ( min(modif_e0/e[6],  dW.y) ), ( dW.x ),
                                ( min(modif_e0/e[8],  dW.y) ), ( min(modif_e0/e[9],  dW.z) ),
                                ( min(modif_e0/e[10], dW.z) ), ( min(modif_e0/e[11], dW.z) ),
                                ( min(modif_e0/e[12], dW.z) ));
    weights[0] = (max(max((weights[8]  + weights[9])/4.0,  weights[0]), 0.25) + weights[0])/2.0;
    weights[2] = (max(max((weights[8]  + weights[10])/4.0, weights[2]), 0.25) + weights[2])/2.0;
    weights[5] = (max(max((weights[9]  + weights[11])/4.0, weights[5]), 0.25) + weights[5])/2.0;
    weights[7] = (max(max((weights[10] + weights[11])/4.0, weights[7]), 0.25) + weights[7])/2.0;
    float lowthrsum = 0.0;
    float weightsum = 0.0;
    float neg_laplace = 0.0;
    for (int pix = 0; pix < 12; ++pix) {
        float lowthr = sat((20.*4.5*c_comp*e[pix + 1] - 0.221));
        neg_laplace += luma[pix+1] * luma[pix+1] * weights[pix] * lowthr;
        weightsum += weights[pix] * lowthr;
        lowthrsum += lowthr / 12.0;
    }
    neg_laplace = sqrt(neg_laplace / weightsum);
    float sharpen_val = curve_height/(curve_height*curveslope*edge + 0.625);
    float sharpdiff = (c0_Y - neg_laplace)*(lowthrsum*sharpen_val + 0.01);
    float temp;
    for (int i1 = 0; i1 < 24; i1 += 2) {
        temp = luma[i1];
        luma[i1] = min(luma[i1], luma[i1+1]);
        luma[i1+1] = max(temp, luma[i1+1]);
    }
    for (int i2 = 24; i2 > 0; i2 -= 2) {
        temp = luma[0];
        luma[0] = min(luma[0], luma[i2]);
        luma[i2] = max(temp, luma[i2]);
        temp = luma[24];
        luma[24] = max(luma[24], luma[i2-1]);
        luma[i2-1] = min(temp, luma[i2-1]);
    }
    float min_dist = min(abs(luma[24] - c0_Y), abs(c0_Y - luma[0]));
    min_dist = min(min_dist, scale_lim*(1.0 - scale_cs) + min_dist*scale_cs);
    sharpdiff = wpmean(max(sharpdiff, 0.0), soft_lim( max(sharpdiff, 0.0), min_dist ), cs.x )
              - wpmean(min(sharpdiff, 0.0), soft_lim( min(sharpdiff, 0.0), min_dist ), cs.y );
    float sharpdiff_lim = sat(c0_Y + sharpdiff) - c0_Y;
    return vec4(sharpdiff_lim + c[0], HOOKED_texOff(0).a);
}
"""


    private var hevc: Bool {
        get { prefs.codec == 1 || prefs.codec == 2 }
        nonmutating set {
            prefs.codec = newValue ? (hdr ? 2 : 1) : 0
            prefs.save()
        }
    }

    private var hdr: Bool {
        get { prefs.codec == 2 }
        nonmutating set {
            prefs.codec = newValue ? 2 : (hevc ? 1 : 0)
            prefs.save()
        }
    }

    private func applyShader(_ text: String) {
        UserDefaults.standard.set(text, forKey: "px.customShaderText")
    }

    private func applyShaderChoice(_ value: Int) {
        switch value {
        case 1: applyShader(pxCASShader)
        case 2: applyShader(pxAdaptiveSharpen)
        case 3: applyShader(pxFilmGrain)
        case 4:
            if !importedShaderText.isEmpty {
                UserDefaults.standard.set(importedShaderText, forKey: "px.customShaderText")
            }
        default: break
        }
    }

    private func syncBitratePref() {
        let d = UserDefaults.standard
        let mode = d.integer(forKey: "px.bitrateMode")
        let value = d.integer(forKey: "px.bitrateValue")
        prefs.bitrate = mode == 0 ? 0 : min(1000000, max(2000, value))
        prefs.save()
    }

    /// Alle Bildfilter aus: Durchreich-Basis (superRes 0 = direkt, sonst nichts).
    private func resetImageFilters() {
        let d = UserDefaults.standard
        let zeros: [String] = [
            "px.casStrength", "px.clar", "px.adaptiveSharp", "px.refine",
            "px.magicSharpenLevel", "px.magicMSAA", "px.magicPostSharp", "px.cleanStrength",
            "px.magicDenoise", "px.magicDenoiseOut", "px.temporalDenoise", "px.deblock",
            "px.sharpness", "px.texture", "px.denoise", "px.cas", "px.clarity", "px.prCAS",
            "px.prDetail", "px.prGrain", "px.prDeband", "px.denoiseFlat", "px.clampAmount",
            "px.filterAntiring", "px.filterClamp", "px.aaStrength", "px.nisSharp"
        ]
        for k in zeros { d.set(0.0, forKey: k) }
        let offs: [String] = [
            "px.casLuma", "px.magicLanczos", "px.magicTemporal", "px.chromaBilateral",
            "px.smaa", "px.smaaPre", "px.edgeAA", "px.freeze", "px.nis", "px.easu",
            "px.frameGeneration", "px.fsr1", "px.customShader", "px.photoreal", "px.deband",
            "px.debandStage", "px.filterCustom", "px.clampMode", "px.placebo", "px.mfxSplit",
            "px.mfx16"
        ]
        for k in offs { d.set(false, forKey: k) }
        d.set(0, forKey: "px.magicSharpenLevel")
        d.set(0.002, forKey: "px.magicDnLo")
        d.set(0.010, forKey: "px.magicDnHi")
        d.set(0.002, forKey: "px.denoiseLo")
        d.set(0.010, forKey: "px.denoiseHi")
        d.set(true, forKey: "px.smaaPost")
        d.set(0, forKey: "px.superRes")
        d.set(0, forKey: "px.upscaler")
        d.set(true, forKey: "px.metalFX")
        d.set(true, forKey: "px.metalFXWanted")
        d.set(true, forKey: "px.hdrAuto")
        d.set(0, forKey: "px.magicPostSharp")
        // 6319: fsr1Sharpness = 1.0 schaltet RCAS komplett aus.
        d.set(1.0, forKey: "px.fsr1Sharpness")
    }

    /// 6319: MetalFX 2x ohne jeden weiteren Filter (RCAS aus, kein Dither, sonst nichts).
    private func resetMetalFXClean() {
        resetImageFilters()
        let d = UserDefaults.standard
        d.set(3, forKey: "px.superRes")
        d.set(1.0, forKey: "px.fsr1Sharpness")
        d.set(0, forKey: "px.upscaler")
        d.set(true, forKey: "px.metalFX")
        d.set(true, forKey: "px.metalFXWanted")
        d.set(true, forKey: "px.mfxPanel")
    }

    private func resetAllVideoDefaults() {
        let d = UserDefaults.standard
        let keys = ["px.renderer", "px.decoder", "px.forceHdr", "px.bitrateMode", "px.bitrateValue",
                    "px.alwaysRequestKeyFrame", "px.swapDepth", "px.bufferedFrames", "px.videoFormat",
                    "px.errorConcealment", "px.softwareFallback", "px.compatMode", "px.bitstreamParsing",
                    "px.displayHz", "px.inputHz", "px.vsync", "px.framePacing", "px.frameGeneration",
                    "px.fgFallback", "px.framePresentation", "px.hdrAuto", "px.hdrPeak", "px.hdrGamePeak",
                    "px.hdrLight", "px.srcPrim", "px.superRes", "px.placebo", "px.upscaler", "px.metalFX",
                    "px.metalFXWanted",
                    "px.easu", "px.nis", "px.nisSharp", "px.ewaSharp", "px.mfxSplit", "px.mfx16", "px.mfxPanel",
                    "px.renderingPreset", "px.fsr1", "px.fsr1Sharpness", "px.magicSharpenLevel", "px.magicMSAA",
                    "px.magicPostSharp", "px.magicLanczos", "px.magicTemporal", "px.casStrength", "px.casLuma",
                    "px.clar", "px.adaptiveSharp", "px.refine", "px.sharpness", "px.texture", "px.denoise",
                    "px.cleanStrength", "px.magicDenoise", "px.magicDenoiseOut", "px.magicDnLo", "px.magicDnHi",
                    "px.temporalDenoise", "px.deblock", "px.chromaBilateral", "px.smaa", "px.smaaPre", "px.smaaPost",
                    "px.smaaQuality", "px.edgeAA", "px.aaStrength", "px.antiAliasing", "px.freeze", "px.photoreal",
                    "px.prCAS", "px.prDetail", "px.prGrain", "px.prDeband", "px.cas", "px.clampMode", "px.clampAmount",
                    "px.denoiseFlat", "px.denoiseLo", "px.denoiseHi", "px.deband", "px.debandStage", "px.debandStrength",
                    "px.clarity", "px.clarityT", "px.clarityE", "px.clarityR", "px.clarityGrid", "px.filterCustom",
                    "px.filterBlur", "px.filterRadius", "px.filterAntiring", "px.filterClamp", "px.customShader",
                    "px.customShaderText", "px.customShaderName", "px.customShaderImportedText"]
        for k in keys { d.removeObject(forKey: k) }
        customShaderText = ""
        importedShaderText = ""
        customShaderName = ""
        prefs = StreamPreferences()
        prefs.save()
        hdrOutput = false
    }

    var body: some View {
        Form {
            // MARK: Decoder & Stream
            Section("Decoder & Stream (greift beim Verbinden)") {
                PXOption(title: "Auflösung", summary: "Höhere Auflösung erfordert eine stabile und schnelle Verbindung.") {
                    Picker("Auflösung", selection: $prefs.resolutionIndex) {
                        Text("2160p (3840x2160) - Test").tag(4)
                        Text("Beste (1080p)").tag(3)
                        Text("Hoch (720p)").tag(2)
                        Text("Standard (540p)").tag(1)
                        Text("Niedrig (360p)").tag(0)
                    }
                    .labelsHidden()
                    .onChange(of: prefs.resolutionIndex) { _ in prefs.save() }
                }
                PXOption(title: "Bildwiederholrate Stream") {
                    Picker("FPS", selection: $prefs.fps) {
                        Text("60 FPS").tag(60)
                        Text("30 FPS").tag(30)
                    }
                    .labelsHidden()
                    .onChange(of: prefs.fps) { _ in prefs.save() }
                }
                Toggle("HEVC Video Decoder (H.265)", isOn: Binding(get: { hevc }, set: { hevc = $0 }))
                Toggle("HDR (PS5)", isOn: Binding(
                    get: { hdrOutput },
                    set: { on in
                        hdrOutput = on
                        hdr = on
                    }))
                PXLiveToggle("HDR erzwingen", key: "px.forceHdr", fallback: false)
                PXLivePicker("Video-Decoder", key: "px.decoder", options: [
                    PXLiveOption(0, "Auto (Hardware)"), PXLiveOption(1, "Software")], fallback: 0)
                PXLivePicker("Video-Rendering-Engine", key: "px.renderer", options: [
                    PXLiveOption(0, "Auto"), PXLiveOption(1, "Metal"), PXLiveOption(2, "OpenGL")], fallback: 1)
                PXLivePicker("Bitrate-Modus", key: "px.bitrateMode", options: [
                    PXLiveOption(0, "Auto"), PXLiveOption(1, "Bitrate-Startwert"), PXLiveOption(2, "Manuell (fest)")],
                    fallback: 0, onChange: { _ in syncBitratePref() })
                PXLiveIntField("Bitrate", key: "px.bitrateValue", range: 2000...1000000, fallback: 100000,
                               suffix: "kbit/s", onChange: { _ in syncBitratePref() })
                PXLiveToggle("Immer Keyframe anfordern", key: "px.alwaysRequestKeyFrame", fallback: false)
                PXLivePicker("Swapchain-Tiefe (Present)", key: "px.swapDepth", options: [
                    PXLiveOption(2, "2 – minimal"), PXLiveOption(3, "3"), PXLiveOption(4, "4 – tief")], fallback: 2)
                PXLivePicker("Gepufferte Videobilder", key: "px.bufferedFrames", options: [
                    PXLiveOption(0, "Wenige (3)"), PXLiveOption(1, "Mittel (4)"), PXLiveOption(2, "Viele (6)")], fallback: 0)
                PXLivePicker("Videostream-Format", key: "px.videoFormat", options: [
                    PXLiveOption(0, "An Bildschirm anpassen"), PXLiveOption(1, "Vergrößert"), PXLiveOption(2, "Gestreckt")], fallback: 0)
                PXLiveToggle("Fehlerverdeckung", key: "px.errorConcealment", fallback: true)
                PXLiveToggle("Software-Decoder-Fallback", key: "px.softwareFallback", fallback: false)
                PXLiveToggle("Bitstream-Parsing (Alt, wird nicht ausgewertet)", key: "px.bitstreamParsing", fallback: true)
                PXLiveToggle("Stream-Kompatibilitätsmodus", key: "px.compatMode", fallback: false)
            }

            // MARK: Takt
            Section("Bildtakt / Frame-Pacing (sofort)") {
                PXLivePicker("Display-Wiederholrate", key: "px.displayHz", options: [
                    PXLiveOption(60, "60 Hz"), PXLiveOption(120, "120 Hz (ProMotion)")], fallback: 60)
                PXLiveIntField("Controller-Abtastrate", key: "px.inputHz", range: 60...240, fallback: 120, suffix: "Hz")
                PXLiveToggle("VSync", key: "px.vsync", fallback: true)
                PXLivePicker("Frame Pacing", key: "px.framePacing", options: [
                    PXLiveOption(0, "Aus"), PXLiveOption(1, "Minimale Latenz"), PXLiveOption(2, "Ausgeglichen")], fallback: 1)
                PXLiveToggle("Frame Generation (Zwischenbilder)", key: "px.frameGeneration", fallback: false)
                PXLivePicker("Frame-Generation-Fallback", key: "px.fgFallback", options: [
                    PXLiveOption(0, "Aus"), PXLiveOption(1, "An (ohne Doppelbilder)")], fallback: 1)
                PXLivePicker("Frame-Präsentation", key: "px.framePresentation", options: [
                    PXLiveOption(0, "VSync"), PXLiveOption(1, "Sofort")], fallback: 0)
            }

            // MARK: HDR
            Section("HDR & Farbe (sofort)") {
                PXLiveToggle("HDR-Auto (MagicSR nur SDR, sonst MetalFX)", key: "px.hdrAuto", fallback: true)
                PXLiveIntField("HDR Display-Peak", key: "px.hdrPeak", range: 100...4000, fallback: 1000, suffix: "nits")
                PXLiveIntField("HDR Quell-/Spiel-Peak", key: "px.hdrGamePeak", range: 100...10000, fallback: 1000, suffix: "nits")
                PXLiveSlider("HDR-Lichtverstärkung", key: "px.hdrLight", range: 0.5...2.0, step: 0.05, fallback: 1.0)
                PXLivePicker("Quell-Primaries (HDR)", key: "px.srcPrim", options: [
                    PXLiveOption(0, "BT.2020 (Container)"), PXLiveOption(1, "BT.709")], fallback: 0)
            }

            // MARK: Skalierung
            Section("Skalierung / Upscaling-Technik (sofort)") {
                PXLivePicker("Skalierung (superRes)", key: "px.superRes", options: [
                    PXLiveOption(0, "Aus – 1080p direkt anzeigen"),
                    PXLiveOption(1, "1,5× (1440p, MetalFX)"),
                    PXLiveOption(2, "2× (2160p, MetalFX)"),
                    PXLiveOption(3, "2× MagicSR Speed (KI-Modell)"),
                    PXLiveOption(4, "2× MagicSR Balanced (KI-Modell)")
                ], fallback: 0)
                PXLiveToggle("libplacebo-Zweig (placebo)", key: "px.placebo", fallback: false)
                PXLivePicker("Upscaler-Technik", key: "px.upscaler", options: [
                    PXLiveOption(0, "MetalFX Spatial + Frame Generation"),
                    PXLiveOption(1, "libplacebo EWA Lanczos")], fallback: 0)
                PXLiveToggle("MetalFX verwenden", key: "px.metalFX", fallback: false, onChange: { v in
                    UserDefaults.standard.set(v, forKey: "px.metalFXWanted")
                })
                PXLiveToggle("EASU (FSR1, 10-Bit-HDR)", key: "px.easu", fallback: true)
                PXLiveToggle("NIS-Upscaler (HDR)", key: "px.nis", fallback: false)
                PXLiveSlider("NIS-Schärfe", key: "px.nisSharp", range: 0...1, step: 0.05, fallback: 1.0)
                PXLivePicker("EWA-Kernel", key: "px.ewaSharp", options: [
                    PXLiveOption(0, "lanczossharp"), PXLiveOption(1, "lanczos4sharpest"),
                    PXLiveOption(2, "robidouxsharp"), PXLiveOption(3, "robidoux"),
                    PXLiveOption(4, "bilinear")], fallback: 0)
                PXLivePicker("MetalFX Split-Vergleich", key: "px.mfxSplit", options: [
                    PXLiveOption(0, "Aus"),
                    PXLiveOption(1, "Upscaler A/B (links EWA · rechts MetalFX)"),
                    PXLiveOption(2, "Look A/B (roh · gefiltert)")], fallback: 0)
                PXLiveToggle("MetalFX direkt auf Panelgröße (2732×1537 statt 2× + Downscale)", key: "px.mfxPanel", fallback: true)
                PXLiveToggle("Float-Zwischenformat RGBA16F (experimentell, Standard aus)", key: "px.floatMid", fallback: false)
                PXLiveToggle("Konsole: Adaptive-Resize-Modus (an = wie bisher; wirkt ab nächstem Verbinden)", key: "px.adaptiveResize", fallback: true)
                PXLiveToggle("Temporal Anti-Shimmer (experimentell, Standard aus)", key: "px.temporalAA", fallback: false)
                PXLiveSlider("Temporal Anti-Shimmer Stärke", key: "px.temporalAAStrength", range: 0...1, step: 0.05, fallback: 0.5)
                PXLiveToggle("Global-Motion Temporal AA (experimentell, Standard aus)", key: "px.flowAA", fallback: false) // 6329
                PXLiveToggle("Kachel-Bewegung (experimentell, braucht Global-Motion an)", key: "px.tileFlow", fallback: false) // 6335
                PXLiveToggle("Frame-Interpolation (experimentell, braucht Kachel an)", key: "px.frameInterp", fallback: false) // 6338
                PXLiveSlider("Motion-Skala (Schätzung)", key: "px.flowScale", range: 0.1...1.0, step: 0.05, format: "%.2f", fallback: 0.35) // 6330
                PXLiveToggle("HDR-Linear-Pfad (experimentell, Standard aus)", key: "px.hdrLinear", fallback: false) // 6326
                PXLiveSlider("HDR-Linear Gain (1,0 = Original-Nits)", key: "px.hdrLinGain", range: 0.02...4.0, step: 0.01, fallback: 1.0) // 6464/6493
                PXLiveSlider("Schatten-Lift (nur Tiefen, 0=aus)", key: "px.shadowLift", range: 0.0...0.10, step: 0.005, fallback: 0.0) // 6332
                PXLiveSlider("HDR-Kontrast Papierweiß (Mitten, 0=aus, −=Gegenzug)", key: "px.paperWhite", range: -1.0...1.0, step: 0.05, fallback: 0.0) // 6334
                PXLiveSlider("Detail-Transfer (Textur, 0=aus)", key: "px.detailAmt", range: 0.0...1.5, step: 0.05, fallback: 0.0) // 6337
                PXLiveSlider("Detail-Schwelle (Rauschgrenze)", key: "px.detailFloor", range: 0.0...0.05, step: 0.002, fallback: 0.008) // 6337
                PXLiveSlider("Sättigung (1,0=Original, kleiner=dezenter)", key: "px.saturation", range: 0.65...1.10, step: 0.05, fallback: 1.0) // 6344
                PXLiveSlider("Weißabgleich Rot (kleiner = kühler)", key: "px.wbR", range: 0.80...1.10, step: 0.01, fallback: 0.93) // 6462
                PXLiveSlider("Weißabgleich Blau (größer = kühler)", key: "px.wbB", range: 0.90...1.25, step: 0.01, fallback: 1.09) // 6462
                PXLiveSlider("Dunst-Entfernung Dehaze (0=aus)", key: "px.dehaze", range: 0.0...1.0, step: 0.05, fallback: 0.0) // 6345
                PXLiveSlider("Lokaler Kontrast (Textur-Körper, 0=aus)", key: "px.localContrast", range: 0.0...1.5, step: 0.1, fallback: 0.0) // 6353
                PXLiveToggle("Auto-Belichtung (experimentell)", key: "px.autoGain", fallback: false) // 6354
                PXLiveToggle("RGB-Direkt-Präsentation (experimentell)", key: "px.directRGB", fallback: false) // 6356
                PXLiveToggle("Temporal-Scaler Sonde (experimentell)", key: "px.tempScaler", fallback: false) // 6357
                PXLiveToggle("Temporal-Jitter (mit Sonde testen)", key: "px.tempJitter", fallback: false) // 6363
                PXLiveSlider("MV-Vorzeichen (Sonden-Test)", key: "px.mvSign", range: -1.0...1.0, step: 1.0, format: "%.0f", fallback: -1.0) // 6364
                PXLiveSlider("Jitter-Vorzeichen (Sonden-Test)", key: "px.jitSign", range: -1.0...1.0, step: 1.0, format: "%.0f", fallback: 1.0) // 6366
                PXLiveToggle("Dichte MV-Verfeinerung (Lucas-Kanade)", key: "px.denseFlow", fallback: true) // 6367
                PXLiveToggle("Temporal-AutoExposure (Leck-Test)", key: "px.tempAutoExp", fallback: true) // 6369
                PXLiveToggle("Temporal-MV-Kerne (Leck-Test)", key: "px.tempKernels", fallback: true) // 6369
                PXLiveSlider("Temporal-Tiefe 0=Parallaxe 1=Dummy", key: "px.tempDepthMode", range: 0.0...1.0, step: 1.0, format: "%.0f", fallback: 0.0) // 6369
                PXLiveSlider("Temporal-Reset 0=auto 1=nie 2=immer", key: "px.tempResetMode", range: 0.0...2.0, step: 1.0, format: "%.0f", fallback: 0.0) // 6369
                PXLiveSlider("Temporal-Neuerstellung alle N Frames (0=aus)", key: "px.tempRecreate", range: 0.0...240.0, step: 30.0, format: "%.0f", fallback: 0.0) // 6369
                PXLiveToggle("Temporal-Ausgabe 1080p, dann Spatial (schneller)", key: "px.tempOut1080", fallback: true) // 6370
                PXLiveSlider("Temporal-Kernelmaske 0-31 (16=Jitter 8=Refine 4=Expand 2=Smooth 1=Est)", key: "px.tempKernelMask", range: 0.0...31.0, step: 1.0, format: "%.0f", fallback: 31.0) // 6373
                PXLiveSlider("Temporal-MV-Zeitglättung (1=aus, 0,3=stark)", key: "px.tempMVAlpha", range: 0.05...1.0, step: 0.05, format: "%.2f", fallback: 0.45) // 6376
                PXLiveToggle("Temporal-Jitter bilinear (exakte Subpixel)", key: "px.tempJitterLin", fallback: true) // 6378
                PXLiveSlider("MV-Deadzone px (statisch=0)", key: "px.tempMVDead", range: 0.0...3.0, step: 0.5, format: "%.1f", fallback: 1.0) // 6379
                PXLiveSlider("Jitter-Skalierung", key: "px.tempJitterScale", range: 0.0...1.5, step: 0.25, format: "%.2f", fallback: 1.0) // 6379
                PXLiveSlider("Jitter-Periode Frames (0=fortlaufend)", key: "px.tempJitterPeriod", range: 0.0...32.0, step: 8.0, format: "%.0f", fallback: 0.0) // 6379
                PXLiveSlider("Tiefen-Mischung (0.5=alt, 1=voll)", key: "px.tempDepthMix", range: 0.0...1.0, step: 0.25, format: "%.2f", fallback: 0.5) // 6379
                PXLiveToggle("Temporal-Reactive-Mask (UI/Textur frisch)", key: "px.tempReactive", fallback: false) // 6380
                PXLiveSlider("Reactive-Diff-Gain", key: "px.tempReactiveAmt", range: 0.0...10.0, step: 0.5, format: "%.1f", fallback: 2.5) // 6382
                PXLiveSlider("Reactive-UI-Boost", key: "px.tempReactiveUI", range: 0.0...1.5, step: 0.1, format: "%.1f", fallback: 0.8) // 6380
                PXLiveSlider("Reactive-Mask-Zeitglättung (1=aus)", key: "px.tempMaskEMA", range: 0.05...1.0, step: 0.05, format: "%.2f", fallback: 0.5) // 6383
                PXLiveSlider("MV-Fehler-Gate (0=streng, 6=aus)", key: "px.tempMVErrMax", range: 0.0...6.0, step: 0.2, format: "%.1f", fallback: 1.2) // 6384
                PXLiveSlider("Temporal-Spatial-Detail (0=aus)", key: "px.tempSpatAmt", range: 0.0...1.5, step: 0.1, format: "%.1f", fallback: 0.6) // 6397
                PXLiveSlider("PiperSR-Detail (ANE, 0=aus)", key: "px.tempPiperAmt", range: 0.0...1.5, step: 0.1, format: "%.1f", fallback: 0.0) // 6398
                PXLiveSlider("Piper-Warp-Korrektur (-1..1)", key: "px.tempPiperWarp", range: -2.0...2.0, step: 0.5, format: "%.1f", fallback: -1.0) // 6401
                PXLiveToggle("Duplikat-Frames überspringen (Thermal)", key: "px.dupSkip", fallback: true) // 6407
                PXLiveSlider("Duplikat-Schwelle Mittel (0..4)", key: "px.dupThresh", range: 0.0...4.0, step: 0.5, format: "%.1f", fallback: 1.5) // 6407
                PXLiveSlider("Duplikat-Anteil stark geändert (0..0.1)", key: "px.dupFrac", range: 0.0...0.10, step: 0.01, format: "%.2f", fallback: 0.01) // 6407
                PXLiveToggle("Präsentations-Pacer (glättet Ruckeln)", key: "px.pacer", fallback: true) // 6409
                PXLiveToggle("Bildschirm aufnehmen (Diagnose)", key: "px.screenRec", fallback: false) // 6423
                PXLiveSlider("Piper-Submit-Gate Bewegung px/Frame", key: "px.tempPiperGate", range: 0.0...12.0, step: 1.0, format: "%.0f", fallback: 2.0) // 6406
                PXLiveSlider("Piper-Mindestabstand ms", key: "px.tempPiperMinMs", range: 0.0...5000.0, step: 250.0, format: "%.0f", fallback: 1500.0) // 6406
                PXLiveToggle("Vision-Flow (Apple, dichte MVs)", key: "px.tempVisionFlow", fallback: false) // 6396
                PXLiveSlider("Vision-Genauigkeit (0-3)", key: "px.tempVisionAcc", range: 0.0...3.0, step: 1.0, format: "%.0f", fallback: 1.0) // 6396
                PXLiveSlider("Temporal-MV-Grid (48/96/128)", key: "px.tempGrid", range: 48.0...128.0, step: 8.0, format: "%.0f", fallback: 48.0) // 6389
                PXLiveToggle("Debug-Farben (Problemkarte)", key: "px.debugColors", fallback: false) // 6385
                PXLiveSlider("Tonkurve PXPlay-Stil (0=aus)", key: "px.tonemap", range: 0.0...1.0, step: 0.05, fallback: 0.0) // 6346
                PXLiveToggle("16-Bit-Zwischenpuffer (mfx16; SDR im Code derzeit aus, HDR immer an)", key: "px.mfx16", fallback: false)
                PXLivePicker("Qualitätspreset (renderingPreset)", key: "px.renderingPreset", options: [
                    PXLiveOption(0, "Standard"), PXLiveOption(1, "Hohe Qualität (HQ)"),
                    PXLiveOption(2, "Performance"), PXLiveOption(3, "Sehr hohe Qualität")], fallback: 1)
            }

            // MARK: Schaerfe
            Section("Schärfe (sofort)") {
                PXLivePicker("Vendor-Schärfe MagicSR (0–5)", key: "px.magicSharpenLevel", options: [
                    PXLiveOption(0, "0 – aus"), PXLiveOption(1, "1"), PXLiveOption(2, "2"),
                    PXLiveOption(3, "3"), PXLiveOption(4, "4"), PXLiveOption(5, "5 – max")], fallback: 0)
                PXLiveToggle("MagicSR MSAA (EASU2x + Lanczos3HV davor)", key: "px.magicMSAA", fallback: false)
                PXLiveToggle("MagicSR Lanczos (auf Displaygröße verkleinern)", key: "px.magicLanczos", fallback: true)
                PXLiveToggle("MagicSR temporal", key: "px.magicTemporal", fallback: false)
                PXLiveSlider("RCAS (1.0 = aus, kleiner = schärfer)", key: "px.fsr1Sharpness", range: -0.6...1, step: 0.05, fallback: 0.2)
                PXLiveSlider("Post-Schärfe (nach Downscale)", key: "px.magicPostSharp", range: -0.6...1, step: 0.05, fallback: 0)
                PXLiveSlider("CAS (1080p, kantenadaptiv)", key: "px.casStrength", range: 0...1, step: 0.05, fallback: 0)
                PXLiveToggle("CAS nur Luma", key: "px.casLuma", fallback: false)
                PXLiveSlider("Klarheit (clar, GPU 5×5)", key: "px.clar", range: 0...1, step: 0.05, fallback: 0)
                PXLiveSlider("Adaptiv schärfen", key: "px.adaptiveSharp", range: 0...1, step: 0.05, fallback: 0)
                PXLiveSlider("Luma-Refine", key: "px.refine", range: 0...1, step: 0.05, fallback: 0)
                PXLiveSlider("CoreImage Sharpness (nur superRes = 0)", key: "px.sharpness", range: 0...1, step: 0.05, fallback: 0)
            }

            // MARK: Glaettung
            Section("Rauschen / Glättung (sofort)") {
                PXLiveSlider("Clean (bilateral, vor Upscaler)", key: "px.cleanStrength", range: 0...1, step: 0.05, fallback: 0)
                PXLiveSlider("Denoise vor Skalierung (MagicSR)", key: "px.magicDenoise", range: 0...2, step: 0.05, fallback: 1.0)
                PXLiveSlider("Denoise Ausgabe (dnOut)", key: "px.magicDenoiseOut", range: 0...2, step: 0.05, fallback: 0)
                PXLiveSlider("Denoise-Schwelle lo (MagicSR)", key: "px.magicDnLo", range: 0...0.2, step: 0.002, format: "%.3f", fallback: 0.002)
                PXLiveSlider("Denoise-Schwelle hi (MagicSR)", key: "px.magicDnHi", range: 0...0.3, step: 0.002, format: "%.3f", fallback: 0.010)
                PXLiveSlider("Temporal Denoise", key: "px.temporalDenoise", range: 0...0.8, step: 0.02, fallback: 0)
                PXLiveSlider("Deblock (Codec-Blockkanten)", key: "px.deblock", range: 0...1, step: 0.05, fallback: 0)
                PXLiveToggle("Chroma bilateral", key: "px.chromaBilateral", fallback: true)
                PXLiveSlider("CoreImage Texture (Unsharp, nur superRes = 0)", key: "px.texture", range: 0...1, step: 0.05, fallback: 0)
                PXLiveSlider("CoreImage Denoise (nur superRes = 0)", key: "px.denoise", range: 0...1, step: 0.05, fallback: 0)
            }

            // MARK: Kanten
            Section("Kanten / Anti-Aliasing (sofort)") {
                PXLiveToggle("SMAA 1x", key: "px.smaa", fallback: false)
                PXLiveToggle("SMAA vor Skalierung", key: "px.smaaPre", fallback: true)
                PXLiveToggle("SMAA nach Skalierung", key: "px.smaaPost", fallback: true)
                PXLivePicker("SMAA-Qualität", key: "px.smaaQuality", options: [
                    PXLiveOption(0, "Niedrig (4 Schritte)"), PXLiveOption(1, "Mittel (8)"),
                    PXLiveOption(2, "Hoch (16)"), PXLiveOption(3, "Ultra (32)")], fallback: 0)
                PXLiveToggle("Edge-AA (kantenbasiert)", key: "px.edgeAA", fallback: false)
                PXLiveSlider("Edge-AA Stärke", key: "px.aaStrength", range: 0...1, step: 0.05, fallback: 0.55)
                PXLiveToggle("Anti-Aliasing (Altpfad, im GPU-Pfad ohne Stufe)", key: "px.antiAliasing", fallback: true)
                PXLiveToggle("Mess-Freeze (hält den Quellframe)", key: "px.freeze", fallback: false)
            }

            // MARK: libplacebo
            Section("libplacebo / Photoreal / Schärfung (nur placebo = an)") {
                PXLiveToggle("Photoreal-Hook (CAS/Detail/Korn)", key: "px.photoreal", fallback: true)
                PXLiveSlider("prCAS", key: "px.prCAS", range: 0...1, step: 0.05, fallback: 0.30)
                PXLiveSlider("prDetail", key: "px.prDetail", range: 0...1, step: 0.05, fallback: 0.25)
                PXLiveSlider("prGrain (Korn)", key: "px.prGrain", range: 0...0.05, step: 0.005, format: "%.3f", fallback: 0.015)
                PXLiveSlider("prDeband (Stärke)", key: "px.prDeband", range: 0...1, step: 0.05, fallback: 1.0)
                PXLiveSlider("Feinschärfe nach Upscaling (cas)", key: "px.cas", range: 0...1, step: 0.05, fallback: 0.25)
                PXLiveToggle("Clamp-Schärfung", key: "px.clampMode", fallback: false)
                PXLiveSlider("Clamp-Stärke", key: "px.clampAmount", range: 0...2, step: 0.05, fallback: 0.6)
                PXLiveSlider("Flächen-Denoise", key: "px.denoiseFlat", range: 0...1, step: 0.05, fallback: 0)
                PXLiveSlider("Flächen-Denoise lo", key: "px.denoiseLo", range: 0...0.1, step: 0.002, format: "%.3f", fallback: 0.002)
                PXLiveSlider("Flächen-Denoise hi", key: "px.denoiseHi", range: 0...0.2, step: 0.002, format: "%.3f", fallback: 0.010)
                PXLiveToggle("Deband (libplacebo-Standard)", key: "px.deband", fallback: true)
                PXLiveToggle("Deband-Stufe (eigene Stufe, 6211)", key: "px.debandStage", fallback: false)
                PXLiveSlider("Deband-Stärke", key: "px.debandStrength", range: 0.5...12, step: 0.5, format: "%.1f", fallback: 3.0)
                PXLiveSlider("Klarheit (libplacebo)", key: "px.clarity", range: 0...1.5, step: 0.05, fallback: 0)
                PXLiveSlider("Klarheit Schwelle", key: "px.clarityT", range: 0.0005...0.05, step: 0.0005, format: "%.4f", fallback: 0.010)
                PXLiveSlider("Klarheit Kanten", key: "px.clarityE", range: 0.02...1, step: 0.02, fallback: 0.18)
                PXLiveIntField("Klarheit Radius (Quellpixel)", key: "px.clarityR", range: 3...31, fallback: 9)
                PXLivePicker("Klarheit Raster", key: "px.clarityGrid", options: [
                    PXLiveOption(3, "3×3"), PXLiveOption(5, "5×5")], fallback: 3)
                PXLiveToggle("Eigener EWA-Filter", key: "px.filterCustom", fallback: false)
                PXLiveSlider("Filter-Blur", key: "px.filterBlur", range: 0.5...1.5, step: 0.01, fallback: 0.88)
                PXLiveSlider("Filter-Radius", key: "px.filterRadius", range: 2...4, step: 0.1, format: "%.1f", fallback: 3.2)
                PXLiveSlider("Filter-Antiring", key: "px.filterAntiring", range: 0...1, step: 0.05, fallback: 0)
                PXLiveSlider("Filter-Clamp", key: "px.filterClamp", range: 0...1, step: 0.05, fallback: 0)
            }

            // MARK: Eigener Shader
            Section("Eigener Shader (libplacebo)") {
                PXLivePicker("Bildqualität-Shader", key: "px.customShader", options: [
                    PXLiveOption(0, "Kein Shader"),
                    PXLiveOption(1, "CAS (mild)"),
                    PXLiveOption(2, "Adaptive Sharpen"),
                    PXLiveOption(3, "Filmkorn (dezent)"),
                    PXLiveOption(4, "Importierter Shader")], fallback: 0,
                    onChange: { v in applyShaderChoice(v) })
                if !customShaderName.isEmpty {
                    Text("Datei: \(customShaderName)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Button("Shader importieren (.hook / Textdatei)") { showShaderImporter = true }
                TextEditor(text: $customShaderText)
                    .font(.system(size: 10, design: .monospaced))
                    .frame(minHeight: 120)
            }

            // MARK: Reset
            Section {
                Button("Alle Bildfilter aus (Durchreich-Basis: superRes 0, direkt)") {
                    resetImageFilters()
                }
                Button("MetalFX 2× sauber (superRes 3, RCAS 1.0 = aus, sonst nichts)") {
                    resetMetalFXClean()
                }
                Button("Einstellungen zurücksetzen", role: .destructive) {
                    resetAllVideoDefaults()
                }
            }
        }
        .navigationTitle("Video")
        .navigationBarTitleDisplayMode(.inline)
        .fileImporter(isPresented: $showShaderImporter, allowedContentTypes: [.text, .data]) { result in
            if case .success(let url) = result {
                let access = url.startAccessingSecurityScopedResource()
                defer { if access { url.stopAccessingSecurityScopedResource() } }
                if let text = try? String(contentsOf: url, encoding: .utf8) {
                    importedShaderText = text
                    UserDefaults.standard.set(text, forKey: "px.customShaderText")
                    customShaderName = url.lastPathComponent
                    UserDefaults.standard.set(4, forKey: "px.customShader")
                    applyShader(text)
                }
            }
        }
        .scrollContentBackground(.hidden)
        .background(PXBackground().ignoresSafeArea())
        .preferredColorScheme(.dark)
    }
}

// MARK: - Smaller PXPlay categories

struct PXAudioSettingsView: View {
    @AppStorage("px.disableAudio") private var disableAudio = false
    @State private var prefs = StreamPreferences.load()

    var body: some View {
        Form {
            Section("Audio") {
                Toggle("Audioverarbeitung deaktivieren", isOn: $disableAudio)
                PXOption(title: "Lautstärke") {
                    Slider(value: Binding(
                        get: { Double(prefs.rumbleIntensity) / 100.0 },
                        set: { prefs.rumbleIntensity = Int($0 * 100); prefs.save() }
                    ), in: 0...1)
                }
            }
        }
        .navigationTitle("Audio")
        .navigationBarTitleDisplayMode(.inline)
        .scrollContentBackground(.hidden)
        .background(PXBackground().ignoresSafeArea())
        .preferredColorScheme(.dark)
    }
}

struct PXGamepadSettingsView: View {
    @State private var prefs = StreamPreferences.load()

    var body: some View {
        Form {
            Section("Gamepad") {
                Toggle("Vibration aktivieren", isOn: Binding(
                    get: { prefs.rumbleEnabled },
                    set: { prefs.rumbleEnabled = $0; prefs.save() }
                ))
                Toggle("Adaptive Trigger", isOn: Binding(
                    get: { prefs.adaptiveTriggersEnabled },
                    set: { prefs.adaptiveTriggersEnabled = $0; prefs.save() }
                ))
                Toggle("Touch-Haptik", isOn: Binding(
                    get: { prefs.touchHapticsEnabled },
                    set: { prefs.touchHapticsEnabled = $0; prefs.save() }
                ))
                PXOption(title: "Vibrationsstärke") {
                    Slider(value: Binding(
                        get: { Double(prefs.rumbleIntensity) / 300.0 },
                        set: { prefs.rumbleIntensity = Int($0 * 300); prefs.save() }
                    ), in: 0...1)
                }
            }
        }
        .navigationTitle("Gamepad")
        .navigationBarTitleDisplayMode(.inline)
        .scrollContentBackground(.hidden)
        .background(PXBackground().ignoresSafeArea())
        .preferredColorScheme(.dark)
    }
}

struct PXKeyboardSettingsView: View {
    @AppStorage("px.useKeyboardAsGamepad") private var useKeyboardAsGamepad = false

    var body: some View {
        Form {
            Section("Tastatur") {
                Toggle("Tastatur als Gamepad verwenden", isOn: $useKeyboardAsGamepad)
            }
        }
        .navigationTitle("Tastatur")
        .navigationBarTitleDisplayMode(.inline)
        .scrollContentBackground(.hidden)
        .background(PXBackground().ignoresSafeArea())
        .preferredColorScheme(.dark)
    }
}

struct PXUISettingsView: View {
    @State private var prefs = StreamPreferences.load()

    var body: some View {
        Form {
            Section("Oberfläche") {
                Toggle("On-Screen-Controller", isOn: Binding(
                    get: { prefs.onScreenControlsEnabled },
                    set: { prefs.onScreenControlsEnabled = $0; prefs.save() }
                ))
                Toggle("Nur Touchpad-Leiste", isOn: Binding(
                    get: { prefs.touchpadOnlyEnabled },
                    set: { prefs.touchpadOnlyEnabled = $0; prefs.save() }
                ))
                Toggle("Performance-Overlay", isOn: Binding(
                    get: { prefs.streamStatsOverlayEnabled },
                    set: { prefs.streamStatsOverlayEnabled = $0; prefs.save() }
                ))
                Toggle("Cross/Moon tauschen", isOn: Binding(
                    get: { prefs.swapCrossMoon },
                    set: { prefs.swapCrossMoon = $0; prefs.save() }
                ))
            }
        }
        .navigationTitle("Oberfläche")
        .navigationBarTitleDisplayMode(.inline)
        .scrollContentBackground(.hidden)
        .background(PXBackground().ignoresSafeArea())
        .preferredColorScheme(.dark)
    }
}

struct PXExperimentalSettingsView: View {
    @AppStorage("px.alwaysRequestKeyFrame") private var alwaysRequestKeyFrame = false
    @AppStorage("px.gamepadRefreshRate") private var gamepadRefreshRate = 1
    @AppStorage("px.bufferedFrames") private var bufferedFrames = 1

    var body: some View {
        Form {
            Section("Experimentell") {
                Toggle("Immer einen Keyframe anfordern", isOn: $alwaysRequestKeyFrame)
                PXOption(title: "Aktualisierungsrate des Gamepads") {
                    Picker("Gamepad-Refresh", selection: $gamepadRefreshRate) {
                        Text("Niedrig").tag(0)
                        Text("Mittel").tag(1)
                        Text("Hoch").tag(2)
                    }
                    .labelsHidden()
                }
                PXOption(title: "Gepufferte Videobilder") {
                    Picker("Gepufferte Videobilder", selection: $bufferedFrames) {
                        Text("Wenige").tag(0)
                        Text("Mittel").tag(1)
                        Text("Viele").tag(2)
                    }
                    .labelsHidden()
                }
            }
        }
        .navigationTitle("Experimentell")
        .navigationBarTitleDisplayMode(.inline)
        .scrollContentBackground(.hidden)
        .background(PXBackground().ignoresSafeArea())
        .preferredColorScheme(.dark)
    }
}

struct PXInGameSettingsView: View {
    var body: some View {
        List {
            Section {
                PXBestSettingsButton()
            }
            NavigationLink("Streaming") { PXStreamingSettingsView() }
            NavigationLink("Video & Bildfilter") { PXVideoSettingsView() }
            NavigationLink("Audio") { PXAudioSettingsView() }
            NavigationLink("Gamepad") { PXGamepadSettingsView() }
            NavigationLink("Tastatur") { PXKeyboardSettingsView() }
            NavigationLink("Oberfläche") { PXUISettingsView() }
            NavigationLink("Experimentell") { PXExperimentalSettingsView() }
            NavigationLink("Logging") { PXLoggingSettingsView() }
        }
        .scrollContentBackground(.hidden)
        .background(PXBackground().ignoresSafeArea())
        .navigationTitle("Einstellungen")
        .navigationBarTitleDisplayMode(.inline)
        .preferredColorScheme(.dark)
    }
}

struct PXLoggingSettingsView: View {
    @State private var prefs = StreamPreferences.load()

    var body: some View {
        Form {
            Section("Logging") {
                Toggle("Ausführliches Logging", isOn: Binding(
                    get: { prefs.logVerbose },
                    set: { prefs.logVerbose = $0; prefs.save() }
                ))
            }
        }
        .navigationTitle("Logging")
        .navigationBarTitleDisplayMode(.inline)
        .scrollContentBackground(.hidden)
        .background(PXBackground().ignoresSafeArea())
        .preferredColorScheme(.dark)
    }
}


// MARK: - Live-Bildregler (6318)
// Direkt an UserDefaults gebunden: der Decoder liest diese Schluessel in jedem
// Frame bzw. in seinem Live-Takt. Kein Neustart, kein Reconnect.

private struct PXLiveOption: Identifiable {
    let id: Int
    let title: String
    init(_ id: Int, _ title: String) {
        self.id = id
        self.title = title
    }
}

private func pxStoredDouble(_ key: String, _ fallback: Double) -> Double {
    let d = UserDefaults.standard
    return d.object(forKey: key) == nil ? fallback : d.double(forKey: key)
}

private struct PXLiveSlider: View {
    let label: String
    let key: String
    let range: ClosedRange<Double>
    var step: Double = 0.05
    var format: String = "%.2f"
    var fallback: Double = 0
    var onChange: ((Double) -> Void)? = nil
    @State private var value: Double = 0

    init(_ label: String, key: String, range: ClosedRange<Double>, step: Double = 0.05,
         format: String = "%.2f", fallback: Double = 0, onChange: ((Double) -> Void)? = nil) {
        self.label = label
        self.key = key
        self.range = range
        self.step = step
        self.format = format
        self.fallback = fallback
        self.onChange = onChange
    }

    var body: some View {
        HStack(spacing: 8) {
            Text(label).font(.system(size: 12)).frame(width: 176, alignment: .leading)
            Slider(value: Binding(get: { value }, set: { v in
                value = v
                UserDefaults.standard.set(v, forKey: key)
                onChange?(v)
            }), in: range, step: step)
            Text(String(format: format, value))
                .font(.system(size: 11).monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(width: 52, alignment: .trailing)
        }
        .onAppear { reload() }
        .onReceive(NotificationCenter.default.publisher(for: UserDefaults.didChangeNotification)) { _ in reload() }
    }

    private func reload() {
        let v = pxStoredDouble(key, fallback)
        value = min(max(v, range.lowerBound), range.upperBound)
    }
}

private struct PXLiveToggle: View {
    let label: String
    let key: String
    var fallback: Bool = false
    var onChange: ((Bool) -> Void)? = nil
    @State private var on: Bool = false

    init(_ label: String, key: String, fallback: Bool = false, onChange: ((Bool) -> Void)? = nil) {
        self.label = label
        self.key = key
        self.fallback = fallback
        self.onChange = onChange
    }

    var body: some View {
        Toggle(label, isOn: Binding(get: { on }, set: { v in
            on = v
            UserDefaults.standard.set(v, forKey: key)
            onChange?(v)
        }))
        .font(.system(size: 12))
        .onAppear { reload() }
        .onReceive(NotificationCenter.default.publisher(for: UserDefaults.didChangeNotification)) { _ in reload() }
    }

    private func reload() {
        let d = UserDefaults.standard
        on = d.object(forKey: key) == nil ? fallback : d.bool(forKey: key)
    }
}

private struct PXLivePicker: View {
    let label: String
    let key: String
    let options: [PXLiveOption]
    var fallback: Int = 0
    var onChange: ((Int) -> Void)? = nil
    @State private var sel: Int = 0

    init(_ label: String, key: String, options: [PXLiveOption], fallback: Int = 0,
         onChange: ((Int) -> Void)? = nil) {
        self.label = label
        self.key = key
        self.options = options
        self.fallback = fallback
        self.onChange = onChange
    }

    var body: some View {
        Picker(label, selection: Binding(get: { sel }, set: { v in
            sel = v
            UserDefaults.standard.set(v, forKey: key)
            onChange?(v)
        })) {
            ForEach(options) { o in
                Text(o.title).tag(o.id)
            }
        }
        .pickerStyle(.menu)
        .font(.system(size: 12))
        .onAppear { reload() }
        .onReceive(NotificationCenter.default.publisher(for: UserDefaults.didChangeNotification)) { _ in reload() }
    }

    private func reload() {
        let d = UserDefaults.standard
        var v = d.object(forKey: key) == nil ? fallback : d.integer(forKey: key)
        if !options.contains(where: { $0.id == v }) { v = fallback }
        sel = v
    }
}

private struct PXLiveIntField: View {
    let label: String
    let key: String
    let range: ClosedRange<Int>
    var fallback: Int = 0
    var suffix: String = ""
    var onChange: ((Int) -> Void)? = nil
    @State private var text: String = ""

    init(_ label: String, key: String, range: ClosedRange<Int>, fallback: Int = 0,
         suffix: String = "", onChange: ((Int) -> Void)? = nil) {
        self.label = label
        self.key = key
        self.range = range
        self.fallback = fallback
        self.suffix = suffix
        self.onChange = onChange
    }

    var body: some View {
        HStack(spacing: 8) {
            Text(label).font(.system(size: 12)).frame(width: 176, alignment: .leading)
            TextField("", text: $text)
                .keyboardType(.numberPad)
                .textFieldStyle(.roundedBorder)
                .font(.system(size: 12).monospacedDigit())
                .multilineTextAlignment(.trailing)
                .onChange(of: text) { _ in commit() }
                .onSubmit { normalize() }
            if !suffix.isEmpty {
                Text(suffix).font(.system(size: 11)).foregroundStyle(.secondary)
            }
        }
        .onAppear { reload() }
        .onDisappear { normalize() }
    }

    private func reload() {
        let d = UserDefaults.standard
        let v = d.object(forKey: key) == nil ? fallback : d.integer(forKey: key)
        text = String(v)
    }

    private func commit() {
        guard let n = Int(text) else { return }
        let c = min(max(n, range.lowerBound), range.upperBound)
        UserDefaults.standard.set(c, forKey: key)
        onChange?(c)
    }

    private func normalize() {
        let d = UserDefaults.standard
        let n = Int(text) ?? (d.object(forKey: key) == nil ? fallback : d.integer(forKey: key))
        let c = min(max(n, range.lowerBound), range.upperBound)
        UserDefaults.standard.set(c, forKey: key)
        onChange?(c)
        text = String(c)
    }
}
