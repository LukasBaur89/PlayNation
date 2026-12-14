// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
// Stream screen matching Android's StreamActivity

import SwiftUI
import UIKit
import os.log

private let streamViewLog = OSLog(subsystem: "com.pylux.stream", category: "StreamView")

private func chiakiQuitReasonDescription(_ reason: Int32) -> String {
    switch reason {
    case 0: return "Stream stopped normally."
    case 1: return "Stopped."
    case 0x01000001: return "Session request failed (unknown reason)."
    case 0x01000002: return "Connection refused by console. It may be in use or not ready."
    case 0x01000003: return "Streaming is already in use on the console."
    case 0x01000004: return "The console ended streaming unexpectedly. Please wait and try again."
    case 0x02000001: return "Control connection failed (unknown)."
    case 0x02000002: return "Control connection refused. Check network settings."
    case 0x04000001: return "Stream connection timed out."
    default:
        return String(format: "Stream ended (code: 0x%08x).", UInt32(bitPattern: reason))
    }
}

enum DisplayMode: String, CaseIterable {
    case fit = "Fit"
    case zoom = "Zoom"
    case stretch = "Stretch"
}

struct StreamView: View {
    let connectInfo: StreamConnectInfo
    @Environment(\.dismiss) private var dismiss
    @StateObject private var session: StreamSession
    @State private var showOverlay = true
    @State private var showSettings = false
    @AppStorage("px.volume") private var streamVolume = 1.0
    // 6147: the two picture switches that are worth changing while playing, so
    // they are reachable from the in-stream bar instead of leaving the game.
    @AppStorage("px.frameGeneration") private var frameGeneration = 0
    @AppStorage("px.hdrLight") private var hdrLight = 1.0
    @State private var displayMode: DisplayMode = .fit
    @State private var onScreenControls: Bool
    @State private var touchpadOnly: Bool
    @State private var showStats: Bool
    @State private var showAudioPanel = false
    @State private var showImagePanel = false
    @State private var statsText: String = ""
    /// Previous cumulative dropped-frame total so the overlay can show drops *this tick*
    /// (per second) instead of a lifetime total. -1 = uninitialized.
    @State private var lastDroppedFrames: Int64 = -1
    @State private var showQuitAlert = false
    @State private var showErrorAlert = false
    @State private var errorMessage = ""
    @State private var showPinAlert = false
    @State private var pinIncorrect = false
    @State private var pinEntry = ""
    @State private var videoHostView: StreamVideoUIView?
    @State private var hideOverlayTask: Task<Void, Never>?
    @State private var pipClosedByUser = false
    @State private var pipIsPossible = false
    @StateObject private var donationCoordinator = DonationPromptCoordinator.shared

    init(connectInfo: StreamConnectInfo) {
        self.connectInfo = connectInfo
        let prefs = StreamPreferences.load()
        let tpOnly = prefs.touchpadOnlyEnabled
        let fullOn = prefs.onScreenControlsEnabled
        _onScreenControls = State(initialValue: tpOnly ? false : fullOn)
        _touchpadOnly = State(initialValue: tpOnly)
        _showStats = State(initialValue: prefs.streamStatsOverlayEnabled)
        _session = StateObject(wrappedValue: StreamSession(connectInfo: connectInfo, input: StreamInput()))
    }

    private func persistStreamOverlayPreferences() {
        var p = StreamPreferences.load()
        p.onScreenControlsEnabled = onScreenControls
        p.touchpadOnlyEnabled = touchpadOnly
        p.streamStatsOverlayEnabled = showStats
        p.save()
    }

    private var isConnected: Bool {
        if case .connected = session.state { return true }
        return false
    }

    /// Single compact top row with short labels, e.g.
    /// "4.7 Mbps • PL 1.1% • DF/s 0 • 60 FPS • 90 ms • 1280×720".
    private func updateStats() {
        // No native read unless the overlay is actually showing — zero cost when off.
        guard showStats, isConnected, let m = session.metrics() else { return }
        let drops: Int64 = lastDroppedFrames < 0 ? 0 : max(0, Int64(m.droppedFrames) - lastDroppedFrames)
        lastDroppedFrames = Int64(m.droppedFrames)
        var parts: [String] = []
        parts.append(String(format: "%.1f Mbps", m.bitrateMbps))
        parts.append(String(format: "PL %.1f%%", m.packetLoss * 100.0))
        parts.append("DF/s \(drops)")
        parts.append(String(format: "%.0f FPS", m.fps))
        if m.rttMs > 0 { parts.append(String(format: "%.0f ms", m.rttMs)) }
        parts.append("\(m.width)×\(m.height)")
        statsText = parts.joined(separator: "   •   ")
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // Full-screen video bounds; fit/zoom/stretch come only from AVLayerVideoGravity (matches Android
            // SurfaceView in a full-screen AspectRatioFrameLayout — a fixed 16:9 SwiftUI box made fit≈zoom for 16:9 streams).
            StreamVideoView(
                aspectRatio: CGFloat(connectInfo.videoWidth) / CGFloat(max(connectInfo.videoHeight, 1)),
                displayMode: displayMode
            ) { view in
                videoHostView = view
                session.attachToView(view)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .ignoresSafeArea()
            .clipped()

            // Always show at least PS when full/touchpad controls are off (no tap-to-show overlay anymore).
            StreamTouchControlsOverlayRepresentable(
                mode: touchpadOnly ? .touchpadOnly : (onScreenControls ? .full : .psOnly),
                streamInput: session.input,
                onPSButtonPressed: {
                    showOverlay = true
                    scheduleHideOverlay()
                }
            )
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .ignoresSafeArea()
            .allowsHitTesting(true)

            // Performance stats overlay: single top-centered row. Stays visible while
            // toggled on and connected, independent of the auto-hiding control bar.
            if showStats, isConnected {
                VStack {
                    Text(statsText)
                        .font(.system(size: 12, weight: .regular, design: .monospaced))
                        .foregroundColor(.white)
                        .lineLimit(1)
                        .fixedSize()
                        .padding(.horizontal, 12)
                        .padding(.vertical, 5)
                        .background(Color.black.opacity(0.4))
                        .cornerRadius(6)
                        .padding(.top, 1)
                        .allowsHitTesting(false)
                    Spacer()
                }
                .transition(.opacity)
            }

            // 6274: Live-Bildpanel mit Profilen (AI / HDR / nativ).
            if showImagePanel {
                VStack {
                    Spacer()
                    ImagePanelView(onClose: { showImagePanel = false })
                        .padding(.horizontal, 20)
                        .padding(.bottom, 86)
                }
                .transition(.move(edge: .bottom))
                .zIndex(41)
            }

            // 6270: Live-Audio-Panel (EQ, Bass, Raum) ohne Stream zu verlassen.
            if showAudioPanel {
                VStack {
                    Spacer()
                    AudioPanelView(onClose: { showAudioPanel = false })
                        .padding(.horizontal, 20)
                        .padding(.bottom, 86)
                }
                .transition(.move(edge: .bottom))
                .zIndex(40)
            }

            // Bottom overlay bar (matches Android's stream overlay)
            if showOverlay {
                VStack {
                    Spacer()
                    overlayBar
                }
                .transition(.move(edge: .bottom))
            }

            // Full-screen connecting overlay (above touch controls so STUN/holepunch is always visible)
            if case .connecting = session.state {
                ZStack {
                    Color.black.opacity(0.62)
                        .ignoresSafeArea()
                    VStack(spacing: 18) {
                        ProgressView()
                            .progressViewStyle(CircularProgressViewStyle(tint: .white))
                            .scaleEffect(1.35)
                        Text(session.connectionPhase.isEmpty ? "Connecting…" : session.connectionPhase)
                            .font(.headline)
                            .foregroundColor(.white)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 28)
                        Text("This can take a while on some networks.")
                            .font(.subheadline)
                            .foregroundColor(.white.opacity(0.72))
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 36)
                    }
                }
                .allowsHitTesting(true)
            }

            // PIN entry in-stream (not .alert TextField, not fullScreenCover): those paths use separate UIKit
            // controllers that can force portrait and fight AppOrientationLock, then crash when rotating back.
            if showPinAlert {
                LoginPinEntryView(
                    pinIncorrect: pinIncorrect,
                    pinEntry: $pinEntry,
                    onSubmit: {
                        let pin = pinEntry
                        pinEntry = ""
                        showPinAlert = false
                        session.sendLoginPin(pin)
                    },
                    onCancel: {
                        pinEntry = ""
                        showPinAlert = false
                        session.pause()
                        dismiss()
                    }
                )
                .zIndex(20_000)
                .allowsHitTesting(true)
            }
        }
        // NavigationStack / fullScreenCover still propose safe-area-inset size to children; expand to physical edges
        // so zoom (resizeAspectFill) can use full width (Android SurfaceView is match_parent).
        .ignoresSafeArea()
        .statusBar(hidden: true)
        .onAppear {
            // Match Android StreamActivity userLandscape (async so presentation from parent is committed).
            DispatchQueue.main.async { AppOrientationLock.lockLandscapeForStream() }
            session.pipManager.pipClosedByUser = { [weak session] in
                session?.pause()
                pipClosedByUser = true
            }
            session.resume()
            scheduleHideOverlay()
        }
        .onChange(of: onScreenControls) { on in
            if on { touchpadOnly = false }
            if !on && !touchpadOnly { session.input.clearTouchOverlayState() }
            persistStreamOverlayPreferences()
        }
        .onChange(of: touchpadOnly) { on in
            if on { onScreenControls = false }
            if !on && !onScreenControls { session.input.clearTouchOverlayState() }
            persistStreamOverlayPreferences()
        }
        .onChange(of: showStats) { on in
            if on { lastDroppedFrames = -1 } // first tick reads 0, not the lifetime total
            persistStreamOverlayPreferences()
        }
        // Refresh the overlay once per second to match libchiaki's CONNECTIONQUALITY
        // cadence. The closure no-ops (no native read) unless the overlay is showing.
        .onReceive(Timer.publish(every: 1, on: .main, in: .common).autoconnect()) { _ in
            updateStats()
        }
        .onDisappear {
            session.input.clearTouchOverlayState()
            AppOrientationLock.unlockAfterStream()
            donationCoordinator.cancelScheduledOffer()
            donationCoordinator.flushStreamTime()
            if !session.pipManager.isActive {
                session.pause()
            }
        }
        .sheet(isPresented: $donationCoordinator.showPaywall) {
            DonationPaywallView()
        }
        .onChange(of: session.menuRequestToken) { _ in
            // OPTIONS+SHARE chord fired -> surface the in-stream menu (auto-hides), same as a tap.
            showOverlay = true
            scheduleHideOverlay()
        }
        .onChange(of: session.state) { newState in
            switch newState {
            case .connected:
                if let view = videoHostView {
                    session.attachToView(view)
                }
                lastDroppedFrames = -1 // reset stats baseline for the new session
                donationCoordinator.markConnected()
                donationCoordinator.scheduleOfferIfEligible()
            case .quit(_, _):
                donationCoordinator.cancelScheduledOffer()
                donationCoordinator.flushStreamTime()
                showQuitAlert = true
            case .createError(let code, let message):
                donationCoordinator.cancelScheduledOffer()
                donationCoordinator.flushStreamTime()
                if let m = message, !m.isEmpty {
                    errorMessage = "\(m) (code \(code))"
                } else {
                    errorMessage = "Connection failed (code \(code))"
                }
                showErrorAlert = true
            case .loginPinRequest(let incorrect):
                donationCoordinator.cancelScheduledOffer()
                donationCoordinator.flushStreamTime()
                pinIncorrect = incorrect
                pinEntry = ""
                showPinAlert = true
            case .connecting:
                donationCoordinator.cancelScheduledOffer()
            default:
                break
            }
        }
        .alert("Stream Ended", isPresented: $showQuitAlert) {
            Button("OK") { dismiss() }
        } message: {
            if case .quit(let reason, let reasonStr) = session.state {
                let msg = reasonStr ?? chiakiQuitReasonDescription(reason)
                Text(msg)
            } else {
                Text("The stream has ended.")
            }
        }
        .alert("Connection Error", isPresented: $showErrorAlert) {
            Button("OK") { dismiss() }
        } message: {
            Text(errorMessage)
        }
        .onChange(of: showPinAlert) { show in
            if show {
                AppOrientationLock.lockLandscapeForStream()
            }
        }
        .onChange(of: pipClosedByUser) { closed in
            if closed { dismiss() }
        }
        .onReceive(session.pipManager.$isPossible) { possible in
            pipIsPossible = possible
        }
        .sheet(isPresented: $showSettings, onDismiss: {
            withAnimation { showOverlay = false }
        }) {
            NavigationStack {
                PXInGameSettingsView()
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Fertig") { showSettings = false }
                        }
                    }
            }
            .preferredColorScheme(.dark)
        }
    }

    // MARK: - PXPlay in-stream bar (remote button panel)

    private var overlayBar: some View {
        HStack(spacing: 0) {
            HStack(spacing: 10) {
                remoteIcon("mic.fill", enabled: false)
                remoteIcon("speaker.minus.fill") {
                    streamVolume = max(0.0, streamVolume - 0.1)
                    scheduleHideOverlay()
                }
                remoteIcon("speaker.plus.fill") {
                    streamVolume = min(1.5, streamVolume + 0.1)
                    scheduleHideOverlay()
                }
                // 6270: Live-Audio (10-Band-EQ, Bass, Raum/3D).
                remoteIcon("waveform") {
                    showImagePanel = false
                    showAudioPanel.toggle()
                    scheduleHideOverlay()
                }
                // 6274: Live-Bildprofile (AI / HDR / native Schaerfe).
                remoteIcon("camera.filters") {
                    showAudioPanel = false
                    showImagePanel.toggle()
                    scheduleHideOverlay()
                }
            }

            Spacer(minLength: 8)

            HStack(spacing: 22) {
                remoteIcon("square.and.arrow.up") {
                    session.input.pulseButton(UInt32(1 << 13))
                    scheduleHideOverlay()
                }
                psButton
                remoteIcon("ellipsis") {
                    session.input.pulseButton(UInt32(1 << 12))
                    scheduleHideOverlay()
                }
            }

            Spacer(minLength: 8)

            HStack(spacing: 10) {
                aspectButton
                // 6147: live picture switches. Frame generation and the HDR
                // display light both take effect on the next frame.
                remoteIcon(frameGeneration > 0 ? "bolt.fill" : "bolt.slash") {
                    frameGeneration = frameGeneration > 0 ? 0 : 1
                    scheduleHideOverlay()
                }
                remoteIcon("sun.min.fill") {
                    hdrLight = max(0.5, hdrLight - 0.1)
                    scheduleHideOverlay()
                }
                remoteIcon("sun.max.fill") {
                    hdrLight = min(1.6, hdrLight + 0.1)
                    scheduleHideOverlay()
                }
                remoteIcon("rectangle.compress.vertical") {
                    withAnimation { showOverlay = false }
                }
                remoteIcon("gearshape.fill") {
                    hideOverlayTask?.cancel()
                    showSettings = true
                }
                remoteIcon("xmark") {
                    session.pause()
                    dismiss()
                }
            }
        }
        .padding(.horizontal, 22)
        .frame(height: 72)
        .background(
            LinearGradient(
                colors: [Color.black.opacity(0.0), Color.black.opacity(0.88)],
                startPoint: .top,
                endPoint: .bottom
            )
        )
    }

    private func remoteIcon(_ icon: String, enabled: Bool = true, action: @escaping () -> Void = {}) -> some View {
        Button(action: action) {
            Image(systemName: icon)
                .font(.system(size: 19, weight: .medium))
                .foregroundColor(.white.opacity(enabled ? 0.92 : 0.35))
                .frame(width: 44, height: 44)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
    }

    private var psButton: some View {
        Button {
            session.input.pulseButton(UInt32(1 << 15))
            scheduleHideOverlay()
        } label: {
            Text("PS")
                .font(.system(size: 16, weight: .heavy, design: .rounded))
                .foregroundColor(.white)
                .frame(width: 54, height: 54)
                .background(
                    Circle()
                        .fill(
                            LinearGradient(
                                colors: [Color(red: 0.10, green: 0.45, blue: 1.0),
                                         Color(red: 0.0, green: 0.22, blue: 0.70)],
                                startPoint: .top,
                                endPoint: .bottom
                            )
                        )
                        .overlay(Circle().stroke(Color.white.opacity(0.25), lineWidth: 1))
                )
        }
        .buttonStyle(.plain)
        .accessibilityLabel("PS-Taste")
    }

    private var aspectButton: some View {
        Button {
            switch displayMode {
            case .fit: displayMode = .zoom
            case .zoom: displayMode = .stretch
            case .stretch: displayMode = .fit
            }
            scheduleHideOverlay()
        } label: {
            Image(systemName: aspectIcon)
                .font(.system(size: 19, weight: .medium))
                .foregroundColor(.white.opacity(0.92))
                .frame(width: 44, height: 44)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private var aspectIcon: String {
        switch displayMode {
        case .fit: return "rectangle.arrowtriangle.2.inward"
        case .zoom: return "arrow.up.left.and.arrow.down.right"
        case .stretch: return "arrow.left.and.right"
        }
    }

    private func scheduleHideOverlay() {
        hideOverlayTask?.cancel()
        hideOverlayTask = Task {
            try? await Task.sleep(nanoseconds: 4_000_000_000) // 4 seconds, matches Android
            if !Task.isCancelled {
                withAnimation { showOverlay = false }
            }
        }
    }
}

// MARK: - Login PIN entry (in-stream overlay; avoids UIAlertController and fullScreenCover)

private struct LoginPinEntryView: View {
    let pinIncorrect: Bool
    @Binding var pinEntry: String
    let onSubmit: () -> Void
    let onCancel: () -> Void
    @State private var keyboardBottomInset: CGFloat = 0

    var body: some View {
        ZStack {
            Color.black.opacity(0.92)
                .ignoresSafeArea()
            VStack(spacing: 18) {
                Text(pinIncorrect ? "Incorrect PIN" : "Login PIN required")
                    .font(.title2.bold())
                    .foregroundStyle(.white)
                    .multilineTextAlignment(.center)
                Text(
                    pinIncorrect
                        ? "The PIN was incorrect. Enter the PIN shown on your console."
                        : "Enter the PIN displayed on your console."
                )
                .font(.body)
                .foregroundStyle(.white.opacity(0.88))
                .multilineTextAlignment(.center)
                TextField("PIN", text: $pinEntry)
                    .keyboardType(.numberPad)
                    .textContentType(.oneTimeCode)
                    .multilineTextAlignment(.center)
                    .font(.system(size: 26, weight: .medium, design: .monospaced))
                    .padding(.vertical, 12)
                    .padding(.horizontal, 16)
                    .background(RoundedRectangle(cornerRadius: 12).fill(Color.white.opacity(0.15)))
                    .foregroundStyle(.white)
                    .frame(maxWidth: 280)
                    .onChange(of: pinEntry) { newValue in
                        let digits = String(newValue.filter(\.isNumber).prefix(4))
                        if digits != newValue {
                            pinEntry = digits
                        }
                    }
                HStack(spacing: 24) {
                    Button("Cancel", role: .cancel, action: onCancel)
                        .foregroundStyle(.white)
                    Button("Submit", action: onSubmit)
                        .buttonStyle(.borderedProminent)
                        .disabled(pinEntry.count != 4)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .padding(.horizontal, 28)
            .padding(.top, 52)
            .padding(.bottom, 20 + keyboardBottomInset)
        }
        .onReceive(NotificationCenter.default.publisher(for: UIResponder.keyboardWillChangeFrameNotification)) { note in
            guard let frame = note.userInfo?[UIResponder.keyboardFrameEndUserInfoKey] as? CGRect else { return }
            let duration = (note.userInfo?[UIResponder.keyboardAnimationDurationUserInfoKey] as? Double) ?? 0.25
            let inset = keyboardBottomOverlap(keyboardFrameScreen: frame)
            withAnimation(.easeOut(duration: duration)) {
                keyboardBottomInset = inset
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: UIResponder.keyboardWillHideNotification)) { note in
            let duration = (note.userInfo?[UIResponder.keyboardAnimationDurationUserInfoKey] as? Double) ?? 0.25
            withAnimation(.easeOut(duration: duration)) {
                keyboardBottomInset = 0
            }
        }
    }

    private func keyboardBottomOverlap(keyboardFrameScreen: CGRect) -> CGFloat {
        guard let window = UIApplication.shared.connectedScenes
            .compactMap({ $0 as? UIWindowScene })
            .flatMap({ $0.windows })
            .first(where: { $0.isKeyWindow })
        else {
            return max(0, UIScreen.main.bounds.height - keyboardFrameScreen.minY)
        }
        let kbInWindow = window.convert(keyboardFrameScreen, from: nil)
        return max(0, window.bounds.maxY - kbInWindow.minY)
    }
}

// MARK: - 6270: Live-Audio-Panel

/// Kompaktes Panel fuer den laufenden Stream: 10-Band-PEQ, Bass-Shelf,
/// Bass-Limiter und HRTF-Raum. Alle Regler schreiben direkt in
/// UserDefaults; der Audio-Callback uebernimmt sie binnen 200 ms.
private struct AudioPanelView: View {
    let onClose: () -> Void

    @AppStorage("px.audioEQ0") private var eq0 = 0.0
    @AppStorage("px.audioEQ1") private var eq1 = 0.0
    @AppStorage("px.audioEQ2") private var eq2 = 0.0
    @AppStorage("px.audioEQ3") private var eq3 = 0.0
    @AppStorage("px.audioEQ4") private var eq4 = 0.0
    @AppStorage("px.audioEQ5") private var eq5 = 0.0
    @AppStorage("px.audioEQ6") private var eq6 = 0.0
    @AppStorage("px.audioEQ7") private var eq7 = 0.0
    @AppStorage("px.audioEQ8") private var eq8 = 0.0
    @AppStorage("px.audioEQ9") private var eq9 = 0.0
    @AppStorage("px.audioBass") private var bass = 0.0
    @AppStorage("px.audioRoom") private var room = 0.30
    @AppStorage("px.audioWidth") private var width = 1.0
    @AppStorage("px.audioBassComp") private var bassComp = 0.6
    @AppStorage("px.audio3D") private var spatial = false

    private let columns = [GridItem(.flexible()), GridItem(.flexible())]

    var body: some View {
        VStack(spacing: 9) {
            HStack(spacing: 8) {
                Image(systemName: "waveform")
                    .foregroundColor(.cyan)
                Text("Audio")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundColor(.white)
                Text("10-Band · Bass · 3D-Raum")
                    .font(.system(size: 11))
                    .foregroundColor(.white.opacity(0.55))
                Spacer()
                Button(action: onClose) {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 20))
                        .foregroundColor(.white.opacity(0.65))
                }
                .buttonStyle(.plain)
            }

            LazyVGrid(columns: columns, spacing: 5) {
                band("32", $eq0)
                band("64", $eq1)
                band("125", $eq2)
                band("250", $eq3)
                band("500", $eq4)
                band("1k", $eq5)
                band("2k", $eq6)
                band("4k", $eq7)
                band("8k", $eq8)
                band("16k", $eq9)
            }

            HStack(spacing: 14) {
                macro("Bass", $bass, 0...12, String(format: "%+.0f dB", bass))
                macro("Raum", $room, 0...1, String(format: "%.0f %%", room * 100))
                macro("Breite", $width, 0...1.5, String(format: "%.2f", width))
            }

            HStack(spacing: 16) {
                Toggle("3D-Raum", isOn: $spatial)
                    .toggleStyle(.switch)
                    .font(.system(size: 12))
                    .foregroundColor(.white)
                Toggle("Bass-Limiter", isOn: Binding(
                    get: { bassComp > 0.01 },
                    set: { bassComp = $0 ? 0.7 : 0.0 }
                ))
                .toggleStyle(.switch)
                .font(.system(size: 12))
                .foregroundColor(.white)
                Spacer(minLength: 4)
                preset("Flat")
                preset("XM4")
                preset("Bass")
                preset("Raum")
            }
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 16)
                .fill(Color.black.opacity(0.72))
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(Color.white.opacity(0.12), lineWidth: 1)
        )
    }

    private func band(_ label: String, _ value: Binding<Double>) -> some View {
        HStack(spacing: 5) {
            Text(label)
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundColor(.white.opacity(0.65))
                .frame(width: 26, alignment: .trailing)
            Slider(value: value, in: -12...12)
                .tint(.cyan)
            Text(String(format: "%+.0f", value.wrappedValue))
                .font(.system(size: 10, design: .monospaced))
                .foregroundColor(.white.opacity(0.8))
                .frame(width: 22, alignment: .leading)
        }
    }

    private func macro(_ label: String, _ value: Binding<Double>,
                       _ range: ClosedRange<Double>, _ readout: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Text(label)
                    .font(.system(size: 11, weight: .medium))
                Spacer(minLength: 2)
                Text(readout)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundColor(.white.opacity(0.6))
            }
            Slider(value: value, in: range)
                .tint(.cyan)
        }
        .foregroundColor(.white)
        .frame(maxWidth: .infinity)
    }

    private func preset(_ name: String) -> some View {
        Button(name) { applyPreset(name) }
            .font(.system(size: 11, weight: .semibold))
            .foregroundColor(.white)
            .padding(.horizontal, 9)
            .padding(.vertical, 5)
            .background(Capsule().fill(Color.white.opacity(0.14)))
            .buttonStyle(.plain)
    }

    private func applyPreset(_ name: String) {
        var eq = [Double](repeating: 0, count: 10)
        var b = 0.0
        var r = 0.30
        var w = 1.0
        var comp = 0.6
        switch name {
        case "XM4":
            eq = [2, 1, 0, -1, 0, 1, 1.5, 1, 0.5, 0]
            b = 4; r = 0.35; w = 1.1; comp = 0.75
        case "Bass":
            eq = [4, 5, 3, 0, 0, 0, 0, 0, 0, 0]
            b = 8; r = 0.30; w = 1.0; comp = 0.9
        case "Raum":
            eq = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            b = 2; r = 0.65; w = 1.2; comp = 0.6
        default:
            break
        }
        let u = UserDefaults.standard
        for i in 0..<10 { u.set(eq[i], forKey: "px.audioEQ\(i)") }
        u.set(b, forKey: "px.audioBass")
        u.set(r, forKey: "px.audioRoom")
        u.set(w, forKey: "px.audioWidth")
        u.set(comp, forKey: "px.audioBassComp")
        u.set(true, forKey: "px.audio3D")
    }
}

// MARK: - 6274: Live-Bildpanel

private struct ImagePanelView: View {
    let onClose: () -> Void

    @AppStorage("px.superRes") private var superRes = 3
    @AppStorage("px.magicSharpenLevel") private var sharpen = 1
    @AppStorage("px.magicLanczos") private var lanczos = false
    @AppStorage("px.magicPostSharp") private var postSharp = 0.0
    @AppStorage("px.fsr1Sharpness") private var rcas = -0.15
    @AppStorage("px.magicDenoiseOut") private var denoise = 0.75
    @AppStorage("px.magicMSAA") private var msaa = 1
    @AppStorage("px.hdrAuto") private var hdrAuto = true
    @AppStorage("px.cleanStrength") private var clean = 0.5
    @AppStorage("px.deblock") private var deblock = 0.0
    @AppStorage("px.adaptiveSharp") private var adaptiveSharp = 0.0
    @AppStorage("px.casStrength") private var casStrength = 0.4
    @AppStorage("px.chromaBilateral") private var chroma = false
    @AppStorage("px.temporalDenoise") private var temporal = 0.0
    @AppStorage("px.easu") private var easu = false
    @AppStorage("px.aiHdr") private var aiHdr = false
    @AppStorage("px.aiDetail") private var aiDetail = false
    @AppStorage("px.aiDetailStrength") private var aiDetailStrength = 0.5
    @AppStorage("px.nis") private var nis = false
    @AppStorage("px.nisSharp") private var nisSharp = 1.0
    @AppStorage("px.refine") private var refine = 0.0
    @AppStorage("px.edgeAA") private var edgeAA = 1
    @AppStorage("px.aaStrength") private var aaStrength = 0.30
    @AppStorage("px.smaa") private var smaa = true
    @AppStorage("px.smaaQuality") private var smaaQuality = 1

    var body: some View {
        VStack(spacing: 9) {
            HStack(spacing: 8) {
                Image(systemName: "camera.filters")
                    .foregroundColor(.cyan)
                Text("Bild")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundColor(.white)
                Text("AI · HDR · native Schärfe")
                    .font(.system(size: 11))
                    .foregroundColor(.white.opacity(0.55))
                Spacer()
                Button(action: onClose) {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 20))
                        .foregroundColor(.white.opacity(0.65))
                }
                .buttonStyle(.plain)
            }

            HStack(spacing: 8) {
                profile("AI Scharf") { setProfile(ai: true, native: false) }
                profile("AI Nativ") { setProfile(ai: true, native: true) }
                profile("HDR 10") { setProfile(ai: false, native: false) }
                profile("HDR Nativ") { setProfile(ai: false, native: true) }
            }

            HStack(spacing: 14) {
                slider("RCAS", $rcas, -0.40...0.10, String(format: "%.2f", rcas))
                slider("Denoise", $denoise, 0...1.5, String(format: "%.2f", denoise))
                slider("Clean", $clean, 0...1, String(format: "%.2f", clean))
                slider("CAS", $casStrength, 0...1, String(format: "%.2f", casStrength))
                slider("AI-Detail", $aiDetailStrength, 0...1, String(format: "%.2f", aiDetailStrength))
                slider("NIS", $nisSharp, 0...1, String(format: "%.2f", nisSharp))
                slider("Refine", $refine, 0...1, String(format: "%.2f", refine))
                slider("Deblock", $deblock, 0...1, String(format: "%.2f", deblock))
                slider("Adaptiv", $adaptiveSharp, 0...1, String(format: "%.2f", adaptiveSharp))
                slider("Text-AA", Binding(
                    get: { edgeAA != 0 ? aaStrength : 0 },
                    set: { v in
                        if v < 0.01 { edgeAA = 0; aaStrength = 0 }
                        else { edgeAA = 1; aaStrength = v }
                    }
                ), 0...0.6, String(format: "%.2f", edgeAA != 0 ? aaStrength : 0))
                slider("Vendor", Binding(
                    get: { Double(sharpen) },
                    set: { sharpen = Int($0.rounded()) }
                ), 0...3, "\(sharpen)")
            }

            HStack(spacing: 16) {
                Toggle("MSAA", isOn: Binding(
                    get: { msaa != 0 },
                    set: { msaa = $0 ? 1 : 0 }
                ))
                .toggleStyle(.switch)
                .font(.system(size: 12))
                .foregroundColor(.white)
                Toggle("HDR-Auto", isOn: $hdrAuto)
                    .toggleStyle(.switch)
                    .font(.system(size: 12))
                    .foregroundColor(.white)
                Toggle("SMAA", isOn: $smaa)
                    .toggleStyle(.switch)
                    .font(.system(size: 12))
                    .foregroundColor(.white)
                Text(hdrAuto && superRes >= 3 ? "HDR → MetalFX 10-bit" :
                     (superRes >= 3 ? "MagicSR (AI, 8-bit)" : "MetalFX (10-bit)"))
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundColor(.white.opacity(0.55))
                Spacer()
            }

            HStack(spacing: 14) {
                Toggle("Chroma", isOn: $chroma)
                    .toggleStyle(.switch).font(.system(size: 12)).foregroundColor(.white)
                Toggle("Deblock", isOn: Binding(
                    get: { deblock > 0.01 },
                    set: { deblock = $0 ? 0.3 : 0.0 }
                )).toggleStyle(.switch).font(.system(size: 12)).foregroundColor(.white)
                Toggle("Temporal", isOn: Binding(
                    get: { temporal > 0.01 },
                    set: { temporal = $0 ? 0.4 : 0.0 }
                )).toggleStyle(.switch).font(.system(size: 12)).foregroundColor(.white)
                Toggle("EASU", isOn: $easu)
                    .toggleStyle(.switch).font(.system(size: 12)).foregroundColor(.white)
                Toggle("AI-HDR", isOn: $aiHdr)
                    .toggleStyle(.switch).font(.system(size: 12)).foregroundColor(.white)
                Toggle("AI-Detail", isOn: Binding(
                    get: { aiDetail },
                    set: { aiDetail = $0; if $0 { aiHdr = false; nis = false } }
                )).toggleStyle(.switch).font(.system(size: 12)).foregroundColor(.white)
                Toggle("NIS", isOn: Binding(
                    get: { nis },
                    set: { nis = $0; if $0 { aiDetail = false; aiHdr = false } }
                )).toggleStyle(.switch).font(.system(size: 12)).foregroundColor(.white)
                Spacer()
            }

            Picker("SMAA-Qualität", selection: $smaaQuality) {
                Text("Niedrig").tag(0)
                Text("Mittel").tag(1)
                Text("Hoch").tag(2)
                Text("Ultra").tag(3)
            }
            .pickerStyle(.segmented)
            .font(.system(size: 11))
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 16)
                .fill(Color.black.opacity(0.72))
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(Color.white.opacity(0.12), lineWidth: 1)
        )
    }

    private func setProfile(ai: Bool, native: Bool) {
        let u = UserDefaults.standard
        u.set(ai ? 3 : 2, forKey: "px.superRes")
        u.set(ai ? 1 : 0, forKey: "px.magicSharpenLevel")
        u.set(native, forKey: "px.magicLanczos")
        u.set(native ? -0.10 : 0.0, forKey: "px.magicPostSharp")
        u.set(ai ? -0.15 : -0.20, forKey: "px.fsr1Sharpness")
        u.set(0.75, forKey: "px.magicDenoiseOut")
        u.set(native ? 0.3 : 0.5, forKey: "px.cleanStrength")
        u.set(0, forKey: "px.edgeAA")
        u.set(0.30, forKey: "px.aaStrength")
        u.set(true, forKey: "px.smaa")
        u.set(1, forKey: "px.smaaQuality")
        u.set(0.0, forKey: "px.deblock")
        u.set(0.4, forKey: "px.casStrength")
        u.set(1, forKey: "px.magicMSAA")
        // AI explizit -> HDR-Auto aus (8-Bit-Pfad zeigt bei HDR die Farbverschiebung).
        // HDR-Profil -> Auto an (10-Bit bleibt korrekt).
        u.set(!ai, forKey: "px.hdrAuto")
    }

    private func profile(_ name: String, _ action: @escaping () -> Void) -> some View {
        Button(name, action: action)
            .font(.system(size: 11, weight: .semibold))
            .foregroundColor(.white)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Capsule().fill(Color.white.opacity(0.14)))
            .buttonStyle(.plain)
    }

    private func slider(_ label: String, _ value: Binding<Double>,
                        _ range: ClosedRange<Double>, _ readout: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                Text(label).font(.system(size: 11, weight: .medium))
                Spacer(minLength: 2)
                Text(readout)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundColor(.white.opacity(0.6))
            }
            Slider(value: value, in: range)
                .tint(.cyan)
        }
        .foregroundColor(.white)
        .frame(maxWidth: .infinity)
    }
}
