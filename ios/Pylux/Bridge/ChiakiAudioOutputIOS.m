// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
// PCM playback: Chiaki decodes Opus to int16; we buffer and feed AudioQueue (pull callback, ring buffer).

#import "ChiakiAudioOutputIOS.h"
#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <dispatch/dispatch.h>
#import <pthread.h>
#import <stdlib.h>
#import <string.h>
#import <math.h>
#import <os/log.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define RING_BYTES (512 * 1024)
// Smaller queue buffers = lower audio latency (PXPlay feels more direct).
// 4 x 2048 bytes at 48 kHz stereo is ~43 ms instead of ~85 ms.
#define NUM_AQ_BUFS 4
#define AQ_BUF_BYTES 2048

static os_log_t g_audio_log;

// MARK: - 6270: Live-DSP (10-Band-PEQ, Bass-Limiter, HRTF-Raum)
//
// Laeuft direkt im AudioQueue-Pull-Callback auf dem bereits vorhandenen
// PCM-Strom. Kein zusaetzlicher Puffer, keine neue Latenz. Die Parameter
// werden alle 200 ms auf dem Main-Thread gelesen und per Trylock an den
// Audio-Thread uebergeben.

#define PX_EQ_BANDS 10

typedef struct {
    float b0, b1, b2, a1, a2;
    float z1, z2;
} PXBiquad;

static inline float px_bq(PXBiquad *q, float x) {
    float y = q->b0 * x + q->z1;
    q->z1 = q->b1 * x - q->a1 * y + q->z2;
    q->z2 = q->b2 * x - q->a2 * y;
    return y;
}

static void px_bq_reset(PXBiquad *q) {
    q->z1 = q->z2 = 0.0f;
}

static void px_bq_peaking(PXBiquad *q, float sr, float f, float gainDb, float Q) {
    float A = powf(10.0f, gainDb / 40.0f);
    float w0 = 2.0f * (float)M_PI * f / sr;
    float c = cosf(w0);
    float s = sinf(w0);
    float alpha = s / (2.0f * Q);
    float b0 = 1.0f + alpha * A;
    float b1 = -2.0f * c;
    float b2 = 1.0f - alpha * A;
    float a0 = 1.0f + alpha / A;
    float a1 = -2.0f * c;
    float a2 = 1.0f - alpha / A;
    q->b0 = b0 / a0; q->b1 = b1 / a0; q->b2 = b2 / a0;
    q->a1 = a1 / a0; q->a2 = a2 / a0;
}

static void px_bq_lowshelf(PXBiquad *q, float sr, float f, float gainDb, float S) {
    float A = powf(10.0f, gainDb / 40.0f);
    float w0 = 2.0f * (float)M_PI * f / sr;
    float c = cosf(w0);
    float s = sinf(w0);
    float alpha = s / 2.0f * sqrtf((A + 1.0f / A) * (1.0f / S - 1.0f) + 2.0f);
    float twoSqrtAalpha = 2.0f * sqrtf(A) * alpha;
    float b0 = A * ((A + 1.0f) - (A - 1.0f) * c + twoSqrtAalpha);
    float b1 = 2.0f * A * ((A - 1.0f) - (A + 1.0f) * c);
    float b2 = A * ((A + 1.0f) - (A - 1.0f) * c - twoSqrtAalpha);
    float a0 = (A + 1.0f) + (A - 1.0f) * c + twoSqrtAalpha;
    float a1 = -2.0f * ((A - 1.0f) + (A + 1.0f) * c);
    float a2 = (A + 1.0f) + (A - 1.0f) * c - twoSqrtAalpha;
    q->b0 = b0 / a0; q->b1 = b1 / a0; q->b2 = b2 / a0;
    q->a1 = a1 / a0; q->a2 = a2 / a0;
}

static void px_bq_highpass(PXBiquad *q, float sr, float f, float Q) {
    float w0 = 2.0f * (float)M_PI * f / sr;
    float c = cosf(w0);
    float s = sinf(w0);
    float alpha = s / (2.0f * Q);
    float b0 = (1.0f + c) / 2.0f;
    float b1 = -(1.0f + c);
    float b2 = (1.0f + c) / 2.0f;
    float a0 = 1.0f + alpha;
    float a1 = -2.0f * c;
    float a2 = 1.0f - alpha;
    q->b0 = b0 / a0; q->b1 = b1 / a0; q->b2 = b2 / a0;
    q->a1 = a1 / a0; q->a2 = a2 / a0;
}

static void px_bq_lowpass(PXBiquad *q, float sr, float f, float Q) {
    float w0 = 2.0f * (float)M_PI * f / sr;
    float c = cosf(w0);
    float s = sinf(w0);
    float alpha = s / (2.0f * Q);
    float b0 = (1.0f - c) / 2.0f;
    float b1 = 1.0f - c;
    float b2 = (1.0f - c) / 2.0f;
    float a0 = 1.0f + alpha;
    float a1 = -2.0f * c;
    float a2 = 1.0f - alpha;
    q->b0 = b0 / a0; q->b1 = b1 / a0; q->b2 = b2 / a0;
    q->a1 = a1 / a0; q->a2 = a2 / a0;
}

typedef struct {
    float eqDb[PX_EQ_BANDS];
    float bassDb;
    float room;      // 0..1
    float width;     // 0..1.5
    float bassComp;  // 0..1
    int spatial;     // 0/1
} PXAudioParams;

typedef struct {
    int ready;
    int rate;
    int channels;
    PXBiquad hp[2];
    PXBiquad eq[PX_EQ_BANDS][2];
    PXBiquad shelf[2];
    PXBiquad lp[2];
    float env;
    float gr;
    float lim;
    float cfL;
    float cfR;
    float *delay;
    int delayLen;
    int delayPos;
    float *rev[4];
    int revLen[4];
    int revPos[4];
    float revLp[4];
    PXAudioParams params;
} PXAudioDSP;

static const float kPXEqFreq[PX_EQ_BANDS] = {
    32.0f, 64.0f, 125.0f, 250.0f, 500.0f, 1000.0f, 2000.0f, 4000.0f, 8000.0f, 16000.0f
};

static void px_dsp_apply(PXAudioDSP *d, const PXAudioParams *p) {
    for (int b = 0; b < PX_EQ_BANDS; b++) {
        px_bq_peaking(&d->eq[b][0], (float)d->rate, kPXEqFreq[b], p->eqDb[b], 1.15f);
        px_bq_peaking(&d->eq[b][1], (float)d->rate, kPXEqFreq[b], p->eqDb[b], 1.15f);
    }
    px_bq_lowshelf(&d->shelf[0], (float)d->rate, 90.0f, p->bassDb, 0.8f);
    px_bq_lowshelf(&d->shelf[1], (float)d->rate, 90.0f, p->bassDb, 0.8f);
    px_bq_lowpass(&d->lp[0], (float)d->rate, 120.0f, 0.707f);
    px_bq_lowpass(&d->lp[1], (float)d->rate, 120.0f, 0.707f);
    d->params = *p;
}

static void px_dsp_init(PXAudioDSP *d, int rate, int channels) {
    memset(d, 0, sizeof(*d));
    d->rate = rate;
    d->channels = channels;
    d->gr = 1.0f;
    d->lim = 1.0f;
    px_bq_highpass(&d->hp[0], (float)rate, 30.0f, 0.707f);
    px_bq_highpass(&d->hp[1], (float)rate, 30.0f, 0.707f);
    d->delayLen = 4096;
    d->delay = calloc((size_t)d->delayLen, sizeof(float));
    int lens[4] = { 1557, 1617, 1491, 1422 };
    for (int i = 0; i < 4; i++) {
        d->revLen[i] = (int)((float)lens[i] * (float)rate / 48000.0f);
        if (d->revLen[i] < 64) d->revLen[i] = 64;
        d->rev[i] = calloc((size_t)d->revLen[i], sizeof(float));
    }
    PXAudioParams p;
    memset(&p, 0, sizeof(p));
    p.bassDb = 0.0f;
    p.room = 0.30f;
    p.width = 1.0f;
    p.bassComp = 0.6f;
    p.spatial = 0;
    px_dsp_apply(d, &p);
    d->ready = d->delay && d->rev[0] && d->rev[1] && d->rev[2] && d->rev[3];
}

static void px_dsp_free(PXAudioDSP *d) {
    free(d->delay); d->delay = NULL;
    for (int i = 0; i < 4; i++) { free(d->rev[i]); d->rev[i] = NULL; }
    d->ready = 0;
}

static inline float px_soft_limit(float x) {
    if (x > 1.0f) return 1.0f;
    if (x < -1.0f) return -1.0f;
    return x;
}

static void px_dsp_process(PXAudioDSP *d, int16_t *io, size_t frames) {
    if (!d->ready || d->channels != 2) return;
    const PXAudioParams p = d->params;
    const int mask = d->delayLen - 1;
    const float width = p.spatial ? p.width : 1.0f;
    const int itd = (int)(0.00035f * (float)d->rate * width);
    const float cfGain = p.spatial ? (0.16f * width) : 0.0f;
    const float room = p.spatial ? p.room : 0.0f;
    const float bassComp = p.bassComp;

    for (size_t n = 0; n < frames; n++) {
        float l = (float)io[n * 2] / 32768.0f;
        float r = (float)io[n * 2 + 1] / 32768.0f;

        l = px_bq(&d->hp[0], l);
        r = px_bq(&d->hp[1], r);
        for (int b = 0; b < PX_EQ_BANDS; b++) {
            l = px_bq(&d->eq[b][0], l);
            r = px_bq(&d->eq[b][1], r);
        }
        l = px_bq(&d->shelf[0], l);
        r = px_bq(&d->shelf[1], r);

        // Bass nur unter 120 Hz begrenzen: der Rest bleibt unangetastet,
        // dadurch kein Pumpen und kein "Roehren" bei tiefen Einsaetzen.
        float lowL = px_bq(&d->lp[0], l);
        float lowR = px_bq(&d->lp[1], r);
        float lowEnv = fmaxf(fabsf(lowL), fabsf(lowR));
        d->env = lowEnv > d->env ? lowEnv : d->env * 0.9993f;
        // Schwelle bewusst hoch: der Shelf-Boost soll hoerbar bleiben.
        // Erst echte Pegelspitzen (> -5 dBFS im Tiefton) werden begrenzt,
        // nicht jeder normale Bass - sonst hebt der Limiter den Boost auf.
        float targetGr = 1.0f;
        if (bassComp > 0.001f && d->env > 0.55f) {
            targetGr = powf(0.55f / d->env, 0.60f);
        }
        // Schnelle Attacke, langsame Release: verhindert Pumpen und
        // Klirren bei tiefen, langen Bassnoten.
        if (targetGr < d->gr) d->gr += (targetGr - d->gr) * 0.010f;
        else d->gr += (targetGr - d->gr) * 0.0006f;
        float g = 1.0f + (d->gr - 1.0f) * bassComp;
        // Etwas Make-up, damit begrenzte Spitzen nicht leiser wirken.
        float makeup = 1.0f + (1.0f - g) * 0.20f;
        l = (l - lowL) + lowL * g * makeup;
        r = (r - lowR) + lowR * g * makeup;

        // Breite (M/S), danach Crossfeed + Early Reflections + Raum.
        float mid = (l + r) * 0.5f;
        float side = (l - r) * 0.5f * width;
        l = mid + side;
        r = mid - side;

        d->delay[d->delayPos] = (l + r) * 0.5f;
        int readL = (d->delayPos - itd) & mask;
        int readR = (d->delayPos - itd - 7) & mask;
        float cfInL = d->delay[readR];
        float cfInR = d->delay[readL];
        d->cfL += 0.22f * (cfInL - d->cfL);
        d->cfR += 0.22f * (cfInR - d->cfR);
        l += d->cfR * cfGain;
        r += d->cfL * cfGain;

        if (room > 0.001f) {
            int t1 = (d->delayPos - (int)(0.011f * d->rate)) & mask;
            int t2 = (d->delayPos - (int)(0.017f * d->rate)) & mask;
            int t3 = (d->delayPos - (int)(0.023f * d->rate)) & mask;
            int t4 = (d->delayPos - (int)(0.029f * d->rate)) & mask;
            l += d->delay[t1] * 0.075f * room;
            r += d->delay[t2] * 0.055f * room;
            l += d->delay[t3] * 0.040f * room;
            r += d->delay[t4] * 0.030f * room;

            float in = (l + r) * 0.5f * 0.35f;
            float wet = 0.0f;
            for (int i = 0; i < 4; i++) {
                float y = d->rev[i][d->revPos[i]];
                d->revLp[i] += 0.32f * (y - d->revLp[i]);
                d->rev[i][d->revPos[i]] = in + d->revLp[i] * 0.78f;
                d->revPos[i]++;
                if (d->revPos[i] >= d->revLen[i]) d->revPos[i] = 0;
                wet += (i & 1) ? -y : y;
            }
            wet *= 0.22f * room;
            l += wet;
            r += wet * 0.86f;
        }
        d->delayPos = (d->delayPos + 1) & mask;

        // Sanfter Peak-Limiter: haelt Spitzen unter 0 dBFS, ohne Dauer-Pumpen.
        float peak = fmaxf(fabsf(l), fabsf(r));
        float targetLim = peak > 0.97f ? 0.97f / peak : 1.0f;
        if (targetLim < d->lim) d->lim = targetLim;
        else d->lim += (1.0f - d->lim) * 0.00035f;
        l *= d->lim;
        r *= d->lim;

        io[n * 2] = (int16_t)lrintf(px_soft_limit(l) * 32767.0f);
        io[n * 2 + 1] = (int16_t)lrintf(px_soft_limit(r) * 32767.0f);
    }
}

typedef struct PyluxChiakiAudioOutput {
    AudioQueueRef aq;
    AudioQueueBufferRef bufs[NUM_AQ_BUFS];
    int n_bufs;
    uint32_t channels;
    uint8_t *ring;
    size_t ring_cap;
    size_t read_pos;
    size_t byte_count;
    pthread_mutex_t mtx;
    PXAudioDSP dsp;
    PXAudioParams params;
    int paramsDirty;
    pthread_mutex_t param_mtx;
} PyluxChiakiAudioOutput;

// Ein globaler Parameter-Timer reicht (es gibt immer nur einen Stream).
// Dispatch-Quellen duerfen unter ARC nicht in einem C-Struct liegen.
static dispatch_source_t g_audio_param_timer;
static PyluxChiakiAudioOutput *g_audio_param_owner;

static size_t ring_space(PyluxChiakiAudioOutput *a) {
    return a->ring_cap - a->byte_count;
}

static void ring_push(PyluxChiakiAudioOutput *a, const void *data, size_t len) {
    pthread_mutex_lock(&a->mtx);
    if (len > ring_space(a)) {
        os_log_with_type(g_audio_log, OS_LOG_TYPE_DEFAULT, "[ChiakiAudio] ring overflow, dropping %zu bytes", len);
        pthread_mutex_unlock(&a->mtx);
        return;
    }
    size_t w = (a->read_pos + a->byte_count) % a->ring_cap;
    size_t first = len;
    if (w + first > a->ring_cap)
        first = a->ring_cap - w;
    memcpy(a->ring + w, data, first);
    memcpy(a->ring, (const uint8_t *)data + first, len - first);
    a->byte_count += len;
    pthread_mutex_unlock(&a->mtx);
}

static size_t ring_pop(PyluxChiakiAudioOutput *a, void *dst, size_t max) {
    pthread_mutex_lock(&a->mtx);
    size_t n = max < a->byte_count ? max : a->byte_count;
    size_t first = n;
    if (a->read_pos + first > a->ring_cap)
        first = a->ring_cap - a->read_pos;
    memcpy(dst, a->ring + a->read_pos, first);
    memcpy((uint8_t *)dst + first, a->ring, n - first);
    a->read_pos = (a->read_pos + n) % a->ring_cap;
    a->byte_count -= n;
    pthread_mutex_unlock(&a->mtx);
    return n;
}

static void ring_reset(PyluxChiakiAudioOutput *a) {
    pthread_mutex_lock(&a->mtx);
    a->read_pos = 0;
    a->byte_count = 0;
    pthread_mutex_unlock(&a->mtx);
}

/// Chiaki calls settings from a worker thread; AVAudioSession and AudioQueue setup must run on the main thread.
static void run_on_main(void (^block)(void)) {
    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_sync(dispatch_get_main_queue(), block);
    }
}

static float px_pref_float(NSString *key, float def) {
    NSUserDefaults *u = [NSUserDefaults standardUserDefaults];
    NSNumber *n = [u objectForKey:key];
    return n ? n.floatValue : def;
}

static BOOL px_pref_bool(NSString *key, BOOL def) {
    NSUserDefaults *u = [NSUserDefaults standardUserDefaults];
    NSNumber *n = [u objectForKey:key];
    return n ? n.boolValue : def;
}

static void px_params_tick(PyluxChiakiAudioOutput *ao) {
    if (!ao) return;
    PXAudioParams p;
    for (int i = 0; i < PX_EQ_BANDS; i++) {
        NSString *key = [NSString stringWithFormat:@"px.audioEQ%d", i];
        float v = px_pref_float(key, 0.0f);
        if (v < -12.0f) v = -12.0f;
        if (v > 12.0f) v = 12.0f;
        p.eqDb[i] = v;
    }
    p.bassDb = px_pref_float(@"px.audioBass", 0.0f);
    if (p.bassDb < 0.0f) p.bassDb = 0.0f;
    if (p.bassDb > 12.0f) p.bassDb = 12.0f;
    p.room = px_pref_float(@"px.audioRoom", 0.30f);
    if (p.room < 0.0f) p.room = 0.0f;
    if (p.room > 1.0f) p.room = 1.0f;
    p.width = px_pref_float(@"px.audioWidth", 1.0f);
    if (p.width < 0.0f) p.width = 0.0f;
    if (p.width > 1.5f) p.width = 1.5f;
    p.bassComp = px_pref_float(@"px.audioBassComp", 0.6f);
    if (p.bassComp < 0.0f) p.bassComp = 0.0f;
    if (p.bassComp > 1.0f) p.bassComp = 1.0f;
    p.spatial = px_pref_bool(@"px.audio3D", NO) ? 1 : 0;

    pthread_mutex_lock(&ao->param_mtx);
    if (memcmp(&p, &ao->params, sizeof(p)) != 0) {
        ao->params = p;
        ao->paramsDirty = 1;
    }
    pthread_mutex_unlock(&ao->param_mtx);

    // Diagnose: wird der DSP wirklich verarbeitet und welcher Bass kommt an?
    static int lastReady = -1;
    static float lastAppliedBass = -999.0f;
    int ready = ao->dsp.ready;
    if (ready != lastReady) {
        lastReady = ready;
        [[NSUserDefaults standardUserDefaults] setBool:(ready != 0) forKey:@"px.audioDSP"];
    }
    float appliedBass = ao->dsp.params.bassDb;
    if (fabsf(appliedBass - lastAppliedBass) > 0.01f) {
        lastAppliedBass = appliedBass;
        [[NSUserDefaults standardUserDefaults] setFloat:appliedBass forKey:@"px.audioAppliedBass"];
    }
}

static void audio_teardown(PyluxChiakiAudioOutput *ao) {
    if (!ao->aq)
        return;
    AudioQueueStop(ao->aq, true);
    for (int i = 0; i < ao->n_bufs; i++) {
        if (ao->bufs[i]) {
            AudioQueueFreeBuffer(ao->aq, ao->bufs[i]);
            ao->bufs[i] = NULL;
        }
    }
    ao->n_bufs = 0;
    AudioQueueDispose(ao->aq, true);
    ao->aq = NULL;
    ring_reset(ao);
}

static void aq_output_callback(void *userdata, AudioQueueRef q, AudioQueueBufferRef buf) {
    (void)q;
    PyluxChiakiAudioOutput *ao = userdata;
    UInt32 cap = buf->mAudioDataBytesCapacity;
    size_t n = ring_pop(ao, buf->mAudioData, cap);
    if (n < cap)
        memset((uint8_t *)buf->mAudioData + n, 0, cap - n);

    // 6270: Live-DSP. Parameter werden nur uebernommen, wenn der Main-Timer
    // sie geaendert hat; der Trylock haelt den Audio-Thread nie an.
    if (ao->dsp.ready && ao->channels == 2) {
        if (pthread_mutex_trylock(&ao->param_mtx) == 0) {
            if (ao->paramsDirty) {
                px_dsp_apply(&ao->dsp, &ao->params);
                ao->paramsDirty = 0;
            }
            pthread_mutex_unlock(&ao->param_mtx);
        }
        px_dsp_process(&ao->dsp, (int16_t *)buf->mAudioData, cap / 4);
    }

    // PXPlay-style stream volume (0.0 - 1.5); default is full volume.
    NSNumber *storedVolume = [[NSUserDefaults standardUserDefaults] objectForKey:@"px.volume"];
    float volume = storedVolume ? storedVolume.floatValue : 1.0f;
    if (volume < 0.0f) volume = 0.0f;
    if (volume > 1.5f) volume = 1.5f;
    if (volume < 0.999f || volume > 1.001f) {
        int16_t *samples = (int16_t *)buf->mAudioData;
        size_t count = cap / sizeof(int16_t);
        for (size_t i = 0; i < count; i++) {
            int32_t value = (int32_t)((float)samples[i] * volume);
            if (value > 32767) value = 32767;
            if (value < -32768) value = -32768;
            samples[i] = (int16_t)value;
        }
    }

    buf->mAudioDataByteSize = cap;
    AudioQueueEnqueueBuffer(ao->aq, buf, 0, NULL);
}

void *ios_chiaki_audio_output_create(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        g_audio_log = os_log_create("com.pylux.stream", "ChiakiAudio");
    });
    PyluxChiakiAudioOutput *ao = calloc(1, sizeof(*ao));
    if (!ao)
        return NULL;
    ao->ring_cap = RING_BYTES;
    ao->ring = malloc(ao->ring_cap);
    if (!ao->ring) {
        free(ao);
        return NULL;
    }
    pthread_mutex_init(&ao->mtx, NULL);
    pthread_mutex_init(&ao->param_mtx, NULL);

    // Parameter-Poller: liest die Live-Regler alle 200 ms und markiert sie
    // fuer den Audio-Thread. Laeuft auf dem Main-Queue, nie im Callback.
    g_audio_param_owner = ao;
    if (!g_audio_param_timer) {
        g_audio_param_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
                                                     dispatch_get_main_queue());
        if (g_audio_param_timer) {
            dispatch_source_set_timer(g_audio_param_timer,
                                      dispatch_time(DISPATCH_TIME_NOW, 200ull * NSEC_PER_MSEC),
                                      200ull * NSEC_PER_MSEC, 50ull * NSEC_PER_MSEC);
            dispatch_source_set_event_handler(g_audio_param_timer, ^{
                px_params_tick(g_audio_param_owner);
            });
            dispatch_resume(g_audio_param_timer);
        }
    }
    return ao;
}

void ios_chiaki_audio_output_free(void *ptr) {
    if (!ptr)
        return;
    PyluxChiakiAudioOutput *ao = ptr;
    if (g_audio_param_owner == ao) g_audio_param_owner = NULL;
    run_on_main(^{
        audio_teardown(ao);
    });
    px_dsp_free(&ao->dsp);
    pthread_mutex_destroy(&ao->param_mtx);
    pthread_mutex_destroy(&ao->mtx);
    free(ao->ring);
    free(ao);
}

void ios_chiaki_audio_output_settings(uint32_t channels, uint32_t rate, void *ptr) {
    PyluxChiakiAudioOutput *ao = ptr;
    if (!ao || channels < 1 || channels > 8 || rate < 8000)
        return;

    ao->channels = channels;

    run_on_main(^{
        audio_teardown(ao);

        px_dsp_free(&ao->dsp);
        if (channels == 2) {
            px_dsp_init(&ao->dsp, (int)rate, (int)channels);
            px_params_tick(ao);
            os_log(g_audio_log, "[ChiakiAudio] DSP ready %d Hz stereo eq10+3d", rate);
        }

        NSError *nserr = nil;
        AVAudioSession *session = [AVAudioSession sharedInstance];
        // Reset session before reconfiguring; avoids paramErr -50 when category/options change mid-stream.
        [session setActive:NO error:nil];

        // Plain Playback only: AllowBluetoothA2DP + Playback yields AVAudioSessionErrorCodeBadParam (-50) when a
        // mediaplaybackd sibling session exists (e.g. Safari in-app browser after Add to Library). DefaultToSpeaker
        // is invalid with Playback (PlayAndRecord only). See pylux.log SessionCore.mm:517 / AudioAnalytics Session_Error.
        if (![session setCategory:AVAudioSessionCategoryPlayback error:&nserr]) {
            os_log_with_type(g_audio_log, OS_LOG_TYPE_ERROR, "[ChiakiAudio] setCategory failed: %{public}@", nserr.localizedDescription);
        }
        [session setMode:AVAudioSessionModeMoviePlayback error:&nserr];
        [session setPreferredSampleRate:(double)rate error:&nserr];
        [session setPreferredIOBufferDuration:0.01 error:&nserr];
        if (![session setActive:YES error:&nserr])
            os_log_with_type(g_audio_log, OS_LOG_TYPE_ERROR, "[ChiakiAudio] setActive failed: %{public}@", nserr.localizedDescription);

        AudioStreamBasicDescription fmt;
        memset(&fmt, 0, sizeof(fmt));
        fmt.mSampleRate = rate;
        fmt.mFormatID = kAudioFormatLinearPCM;
        fmt.mFormatFlags = kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked;
        fmt.mBitsPerChannel = 16;
        fmt.mChannelsPerFrame = channels;
        fmt.mBytesPerFrame = (fmt.mBitsPerChannel / 8) * channels;
        fmt.mFramesPerPacket = 1;
        fmt.mBytesPerPacket = fmt.mBytesPerFrame;

        OSStatus st = AudioQueueNewOutput(&fmt, aq_output_callback, ao, NULL, NULL, 0, &ao->aq);
        if (st != noErr) {
            os_log_with_type(g_audio_log, OS_LOG_TYPE_ERROR, "[ChiakiAudio] AudioQueueNewOutput failed: %d", (int)st);
            ao->aq = NULL;
            return;
        }

        ao->n_bufs = 0;
        for (int i = 0; i < NUM_AQ_BUFS; i++) {
            AudioQueueBufferRef b = NULL;
            st = AudioQueueAllocateBuffer(ao->aq, AQ_BUF_BYTES, &b);
            if (st != noErr || !b)
                break;
            memset(b->mAudioData, 0, AQ_BUF_BYTES);
            b->mAudioDataByteSize = AQ_BUF_BYTES;
            AudioQueueEnqueueBuffer(ao->aq, b, 0, NULL);
            ao->bufs[ao->n_bufs++] = b;
        }

        st = AudioQueueStart(ao->aq, NULL);
        if (st != noErr)
            os_log_with_type(g_audio_log, OS_LOG_TYPE_ERROR, "[ChiakiAudio] AudioQueueStart failed: %d", (int)st);
        else
            os_log(g_audio_log, "[ChiakiAudio] stream started ch=%u rate=%u", channels, rate);
    });
}

void ios_chiaki_audio_output_frame(int16_t *buf, size_t total_interleaved_samples, void *ptr) {
    PyluxChiakiAudioOutput *ao = ptr;
    if (!ao || !buf || total_interleaved_samples == 0)
        return;
    ring_push(ao, buf, total_interleaved_samples * sizeof(int16_t));
}

void ios_chiaki_opus_frame_bridge(int16_t *buf, size_t samples_per_channel, void *user) {
    PyluxChiakiAudioOutput *ao = user;
    if (!ao || !ao->channels || !buf || samples_per_channel == 0)
        return;
    ios_chiaki_audio_output_frame(buf, samples_per_channel * ao->channels, user);
}
