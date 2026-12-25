// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

#ifndef CHIAKI_VIDEORECEIVER_H
#define CHIAKI_VIDEORECEIVER_H

#include "common.h"
#include "log.h"
#include "video.h"
#include "takion.h"
#include "frameprocessor.h"
#include "bitstream.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CHIAKI_VIDEO_PROFILES_MAX 8

/* IQ-014 Exp1: cumulative receive statistics (experiment branch, always counted).
 * Single writer = receive thread. Snapshot readers use the seq odd/even
 * protocol; all fields are atomic. Never reset mid-session (only init):
 * consumers form measurement windows by snapshot differencing. */
#define CHIAKI_VIDEO_RX_BUCKET_COUNT 256


typedef struct chiaki_video_rx_snapshot_t
{
	uint64_t session_epoch;
	uint64_t monotonic_us;
	uint64_t au_count;
	uint64_t au_flush_success;
	uint64_t au_callback_accepted;
	uint64_t au_bytes_callback_accepted;
	uint64_t fec_recovered_au;
	uint64_t fec_recovered_source_units;
	uint64_t fec_failed_au;
	uint64_t flush_failed_au;
	uint64_t ref_repair_au;
	uint64_t lost_au_cum;
	uint64_t idr_count;
	uint64_t cra_count;
	uint64_t idr_au_bytes_sum;
	uint64_t idr_au_bytes_max;
	uint64_t profile_header_bytes;
	uint64_t profile_switch_count;
	uint64_t units_total; // IQ-014 bwLoss test: sum of units_in_frame_total over video AV packets
	uint64_t units_fec; // IQ-014 bwLoss test: sum of units_in_frame_fec (parity units) over video AV packets
	int32_t profile_index_start;
	int32_t profile_index_end;
	uint64_t first_au_mono_us;
	uint64_t last_au_mono_us;
	int64_t current_bucket_index; /* -1 if no AU yet */
	bool bucket_window_valid; /* oldest needed bucket still in ring */
	uint64_t bucket_bytes[CHIAKI_VIDEO_RX_BUCKET_COUNT];
	int64_t bucket_index[CHIAKI_VIDEO_RX_BUCKET_COUNT];
} ChiakiVideoRxSnapshot;

/* Opaque stats impl (atomics stay in .c files only, repo precedent);
 * definition only in lib/src/videoreceiver.c */
typedef struct chiaki_video_rx_stats ChiakiVideoRxStats;
CHIAKI_EXPORT ChiakiVideoRxStats *chiaki_video_rx_stats_new(void);
CHIAKI_EXPORT void chiaki_video_rx_stats_free(ChiakiVideoRxStats *stats);
CHIAKI_EXPORT void chiaki_video_rx_stats_record_au(ChiakiVideoRxStats *stats, uint64_t now_us, uint64_t frame_size, bool idr, bool cra);
CHIAKI_EXPORT void chiaki_video_rx_stats_record_fec_success(ChiakiVideoRxStats *stats, uint64_t recovered_source_units);
CHIAKI_EXPORT void chiaki_video_rx_stats_record_fec_failed(ChiakiVideoRxStats *stats, uint64_t lost_au);
CHIAKI_EXPORT void chiaki_video_rx_stats_record_flush_failed(ChiakiVideoRxStats *stats);
CHIAKI_EXPORT void chiaki_video_rx_stats_record_ref_repair(ChiakiVideoRxStats *stats);
CHIAKI_EXPORT void chiaki_video_rx_stats_record_lost(ChiakiVideoRxStats *stats, uint64_t lost_au);
CHIAKI_EXPORT void chiaki_video_rx_stats_record_profile_header(ChiakiVideoRxStats *stats, uint64_t header_bytes, int32_t profile_index, bool is_switch);
CHIAKI_EXPORT bool chiaki_video_rx_stats_snapshot(const ChiakiVideoRxStats *stats, ChiakiVideoRxSnapshot *out, uint64_t now_us);

typedef struct chiaki_video_receiver_t
{
	struct chiaki_session_t *session;
	ChiakiLog *log;
	ChiakiVideoProfile profiles[CHIAKI_VIDEO_PROFILES_MAX];
	size_t profiles_count;
	int profile_cur; // < 1 if no profile selected yet, else index in profiles

	int32_t frame_index_cur; // frame that is currently being filled
	int32_t frame_index_prev; // last frame that has been at least partially decoded
	int32_t frame_index_prev_complete; // last frame that has been completely decoded
	ChiakiFrameProcessor frame_processor;
	ChiakiPacketStats *packet_stats;

	int32_t frames_lost;
	uint64_t cumulative_frames_lost; // running total for the stats overlay (never reset mid-session)
	int32_t reference_frames[16];
	ChiakiBitstream bitstream;
	ChiakiVideoRxStats *rx_stats; // IQ-014 Exp1, opaque (single writer: receive thread)
} ChiakiVideoReceiver;

CHIAKI_EXPORT bool chiaki_video_receiver_get_rx_snapshot(ChiakiVideoReceiver *video_receiver, ChiakiVideoRxSnapshot *out, uint64_t now_us);

CHIAKI_EXPORT void chiaki_video_receiver_init(ChiakiVideoReceiver *video_receiver, struct chiaki_session_t *session, ChiakiPacketStats *packet_stats);
CHIAKI_EXPORT void chiaki_video_receiver_fini(ChiakiVideoReceiver *video_receiver);

/**
 * Called after receiving the Stream Info Packet.
 *
 * @param video_receiver
 * @param profiles Array of profiles. Ownership of the contained header buffers will be transferred to the ChiakiVideoReceiver!
 * @param profiles_count must be <= CHIAKI_VIDEO_PROFILES_MAX
 */
CHIAKI_EXPORT void chiaki_video_receiver_stream_info(ChiakiVideoReceiver *video_receiver, ChiakiVideoProfile *profiles, size_t profiles_count);

CHIAKI_EXPORT void chiaki_video_receiver_av_packet(ChiakiVideoReceiver *video_receiver, ChiakiTakionAVPacket *packet);

static inline ChiakiVideoReceiver *chiaki_video_receiver_new(struct chiaki_session_t *session, ChiakiPacketStats *packet_stats)
{
	ChiakiVideoReceiver *video_receiver = CHIAKI_NEW(ChiakiVideoReceiver);
	if(!video_receiver)
		return NULL;
	chiaki_video_receiver_init(video_receiver, session, packet_stats);
	return video_receiver;
}

static inline void chiaki_video_receiver_free(ChiakiVideoReceiver *video_receiver)
{
	if(!video_receiver)
		return;
	chiaki_video_receiver_fini(video_receiver);
	free(video_receiver);
}

#ifdef __cplusplus
}
#endif

#endif // CHIAKI_VIDEORECEIVER_H
