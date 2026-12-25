// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

#include <chiaki/videoreceiver.h>
#include <chiaki/session.h>
#include <chiaki/time.h>

#include <string.h>
#include <stdatomic.h>
uint32_t g_iq013_last_frame_index = 0; // IQ-013 diagnostic

static ChiakiErrorCode chiaki_video_receiver_flush_frame(ChiakiVideoReceiver *video_receiver);

static void add_ref_frame(ChiakiVideoReceiver *video_receiver, int32_t frame)
{
	if(video_receiver->reference_frames[0] != -1)
	{
		memmove(&video_receiver->reference_frames[1], &video_receiver->reference_frames[0], sizeof(int32_t) * 15);
		video_receiver->reference_frames[0] = frame;
		return;
	}
	for(int i=15; i>=0; i--)
	{
		if(video_receiver->reference_frames[i] == -1)
		{
			video_receiver->reference_frames[i] = frame;
			return;
		}
	}
}

static bool have_ref_frame(ChiakiVideoReceiver *video_receiver, int32_t frame)
{
	for(int i=0; i<16; i++)
		if(video_receiver->reference_frames[i] == frame)
			return true;
	return false;
}

/* IQ-014 Exp1 stats. Single writer (receive thread); seq odd/even guards
 * snapshots from other threads. All counters cumulative for receiver life. */
struct chiaki_video_rx_stats
{
	_Atomic uint64_t seq;
	_Atomic uint64_t session_epoch;
	_Atomic uint64_t au_count;
	_Atomic uint64_t au_flush_success;
	_Atomic uint64_t au_callback_accepted;
	_Atomic uint64_t au_bytes_callback_accepted;
	_Atomic uint64_t fec_recovered_au;
	_Atomic uint64_t fec_recovered_source_units;
	_Atomic uint64_t fec_failed_au;
	_Atomic uint64_t flush_failed_au;
	_Atomic uint64_t ref_repair_au;
	_Atomic uint64_t lost_au_cum;
	_Atomic uint64_t idr_count;
	_Atomic uint64_t cra_count;
	_Atomic uint64_t idr_au_bytes_sum;
	_Atomic uint64_t idr_au_bytes_max;
	_Atomic uint64_t profile_header_bytes;
	_Atomic uint64_t profile_switch_count;
	_Atomic uint64_t units_total;
	_Atomic uint64_t units_fec;
	_Atomic int32_t profile_index_start;
	_Atomic int32_t profile_index_end;
	_Atomic uint64_t first_au_mono_us;
	_Atomic uint64_t last_au_mono_us;
	_Atomic uint64_t bucket_bytes[CHIAKI_VIDEO_RX_BUCKET_COUNT];
	_Atomic int64_t bucket_index[CHIAKI_VIDEO_RX_BUCKET_COUNT];
};

static _Atomic uint64_t g_video_rx_epoch = 1;

static void rx_stats_begin(ChiakiVideoRxStats *s)
{
	atomic_fetch_add_explicit(&s->seq, 1, memory_order_acq_rel);
}

static void rx_stats_end(ChiakiVideoRxStats *s)
{
	atomic_fetch_add_explicit(&s->seq, 1, memory_order_acq_rel);
}

static void rx_record_flush_success(ChiakiVideoRxStats *s)
{
	rx_stats_begin(s);
	atomic_fetch_add_explicit(&s->au_flush_success, 1, memory_order_seq_cst);
	rx_stats_end(s);
}

static void rx_stats_init(ChiakiVideoRxStats *s)
{
	atomic_init(&s->seq, 0);
	atomic_init(&s->session_epoch, atomic_fetch_add_explicit(&g_video_rx_epoch, 1, memory_order_seq_cst));
	atomic_init(&s->au_count, 0);
	atomic_init(&s->au_flush_success, 0);
	atomic_init(&s->au_callback_accepted, 0);
	atomic_init(&s->au_bytes_callback_accepted, 0);
	atomic_init(&s->fec_recovered_au, 0);
	atomic_init(&s->fec_recovered_source_units, 0);
	atomic_init(&s->fec_failed_au, 0);
	atomic_init(&s->flush_failed_au, 0);
	atomic_init(&s->ref_repair_au, 0);
	atomic_init(&s->lost_au_cum, 0);
	atomic_init(&s->idr_count, 0);
	atomic_init(&s->cra_count, 0);
	atomic_init(&s->idr_au_bytes_sum, 0);
	atomic_init(&s->idr_au_bytes_max, 0);
	atomic_init(&s->profile_header_bytes, 0);
	atomic_init(&s->profile_switch_count, 0);
	atomic_init(&s->units_total, 0);
	atomic_init(&s->units_fec, 0);
	atomic_init(&s->profile_index_start, -1);
	atomic_init(&s->profile_index_end, -1);
	atomic_init(&s->first_au_mono_us, 0);
	atomic_init(&s->last_au_mono_us, 0);
	for(size_t i=0; i<CHIAKI_VIDEO_RX_BUCKET_COUNT; i++)
	{
		atomic_init(&s->bucket_bytes[i], 0);
		atomic_init(&s->bucket_index[i], -1);
	}
}

CHIAKI_EXPORT ChiakiVideoRxStats *chiaki_video_rx_stats_new(void)
{
	ChiakiVideoRxStats *s = (ChiakiVideoRxStats *)malloc(sizeof(ChiakiVideoRxStats));
	if(!s)
		return NULL;
	rx_stats_init(s);
	return s;
}

CHIAKI_EXPORT void chiaki_video_rx_stats_free(ChiakiVideoRxStats *stats)
{
	free(stats);
}

CHIAKI_EXPORT void chiaki_video_rx_stats_record_au(ChiakiVideoRxStats *s, uint64_t now_us, uint64_t frame_size, bool idr, bool cra)
{
	if(!s)
		return;
	rx_stats_begin(s);
	uint64_t first = atomic_load_explicit(&s->first_au_mono_us, memory_order_seq_cst);
	if(first == 0)
	{
		first = now_us;
		atomic_store_explicit(&s->first_au_mono_us, now_us, memory_order_seq_cst);
	}
	atomic_store_explicit(&s->last_au_mono_us, now_us, memory_order_seq_cst);
		atomic_fetch_add_explicit(&s->au_count, 1, memory_order_seq_cst);
	atomic_fetch_add_explicit(&s->au_callback_accepted, 1, memory_order_seq_cst);
	atomic_fetch_add_explicit(&s->au_bytes_callback_accepted, frame_size, memory_order_seq_cst);
	if(idr)
	{
		atomic_fetch_add_explicit(&s->idr_count, 1, memory_order_seq_cst);
		atomic_fetch_add_explicit(&s->idr_au_bytes_sum, frame_size, memory_order_seq_cst);
		uint64_t cur = atomic_load_explicit(&s->idr_au_bytes_max, memory_order_seq_cst);
		while(frame_size > cur && !atomic_compare_exchange_weak_explicit(&s->idr_au_bytes_max, &cur, frame_size, memory_order_seq_cst, memory_order_seq_cst))
		{
		}
	}
	if(cra)
		atomic_fetch_add_explicit(&s->cra_count, 1, memory_order_seq_cst);
	if(now_us >= first)
	{
		uint64_t idx = (now_us - first) / 1000000;
		size_t slot = (size_t)(idx % CHIAKI_VIDEO_RX_BUCKET_COUNT);
		if(atomic_load_explicit(&s->bucket_index[slot], memory_order_seq_cst) != (int64_t)idx)
		{
			atomic_store_explicit(&s->bucket_index[slot], (int64_t)idx, memory_order_seq_cst);
			atomic_store_explicit(&s->bucket_bytes[slot], frame_size, memory_order_seq_cst);
		}
		else
			atomic_fetch_add_explicit(&s->bucket_bytes[slot], frame_size, memory_order_seq_cst);
	}
	rx_stats_end(s);
}

CHIAKI_EXPORT void chiaki_video_rx_stats_record_fec_success(ChiakiVideoRxStats *s, uint64_t recovered_source_units)
{
	rx_stats_begin(s);
	atomic_fetch_add_explicit(&s->fec_recovered_au, 1, memory_order_seq_cst);
	atomic_fetch_add_explicit(&s->fec_recovered_source_units, recovered_source_units, memory_order_seq_cst);
	atomic_fetch_add_explicit(&s->au_flush_success, 1, memory_order_seq_cst);
	rx_stats_end(s);
}

CHIAKI_EXPORT void chiaki_video_rx_stats_record_fec_failed(ChiakiVideoRxStats *s, uint64_t lost_au)
{
	rx_stats_begin(s);
	atomic_fetch_add_explicit(&s->fec_failed_au, 1, memory_order_seq_cst);
	atomic_fetch_add_explicit(&s->flush_failed_au, 1, memory_order_seq_cst); /* fec_failed is a subset of all failed flushes */
	atomic_fetch_add_explicit(&s->lost_au_cum, lost_au, memory_order_seq_cst);
	rx_stats_end(s);
}

CHIAKI_EXPORT void chiaki_video_rx_stats_record_flush_failed(ChiakiVideoRxStats *s)
{
	rx_stats_begin(s);
	atomic_fetch_add_explicit(&s->flush_failed_au, 1, memory_order_seq_cst);
	rx_stats_end(s);
}

CHIAKI_EXPORT void chiaki_video_rx_stats_record_ref_repair(ChiakiVideoRxStats *s)
{
	rx_stats_begin(s);
	atomic_fetch_add_explicit(&s->ref_repair_au, 1, memory_order_seq_cst);
	rx_stats_end(s);
}

CHIAKI_EXPORT void chiaki_video_rx_stats_record_lost(ChiakiVideoRxStats *s, uint64_t lost_au)
{
	rx_stats_begin(s);
	atomic_fetch_add_explicit(&s->lost_au_cum, lost_au, memory_order_seq_cst);
	rx_stats_end(s);
}

static void rx_record_packet_units(ChiakiVideoRxStats *s, uint64_t total, uint64_t fec)
{
	rx_stats_begin(s);
	atomic_fetch_add_explicit(&s->units_total, total, memory_order_seq_cst);
	atomic_fetch_add_explicit(&s->units_fec, fec, memory_order_seq_cst);
	rx_stats_end(s);
}

CHIAKI_EXPORT void chiaki_video_rx_stats_record_profile_header(ChiakiVideoRxStats *s, uint64_t header_bytes, int32_t profile_index, bool is_switch)
{
	rx_stats_begin(s);
	atomic_fetch_add_explicit(&s->profile_header_bytes, header_bytes, memory_order_seq_cst);
	if(is_switch)
		atomic_fetch_add_explicit(&s->profile_switch_count, 1, memory_order_seq_cst);
	if(atomic_load_explicit(&s->profile_index_start, memory_order_seq_cst) == -1)
		atomic_store_explicit(&s->profile_index_start, profile_index, memory_order_seq_cst);
	atomic_store_explicit(&s->profile_index_end, profile_index, memory_order_seq_cst);
	rx_stats_end(s);
}

CHIAKI_EXPORT bool chiaki_video_rx_stats_snapshot(const ChiakiVideoRxStats *s, ChiakiVideoRxSnapshot *out, uint64_t now_us)
{
	if(!s)
		return false;
	for(int attempt=0; attempt<32; attempt++)
	{
		uint64_t seq1 = atomic_load_explicit(&s->seq, memory_order_seq_cst);
		if(seq1 & 1)
			continue;
		out->session_epoch = atomic_load_explicit(&s->session_epoch, memory_order_seq_cst);
		out->monotonic_us = now_us;
		out->au_count = atomic_load_explicit(&s->au_count, memory_order_seq_cst);
		out->au_flush_success = atomic_load_explicit(&s->au_flush_success, memory_order_seq_cst);
		out->au_callback_accepted = atomic_load_explicit(&s->au_callback_accepted, memory_order_seq_cst);
		out->au_bytes_callback_accepted = atomic_load_explicit(&s->au_bytes_callback_accepted, memory_order_seq_cst);
		out->fec_recovered_au = atomic_load_explicit(&s->fec_recovered_au, memory_order_seq_cst);
		out->fec_recovered_source_units = atomic_load_explicit(&s->fec_recovered_source_units, memory_order_seq_cst);
		out->fec_failed_au = atomic_load_explicit(&s->fec_failed_au, memory_order_seq_cst);
		out->flush_failed_au = atomic_load_explicit(&s->flush_failed_au, memory_order_seq_cst);
		out->ref_repair_au = atomic_load_explicit(&s->ref_repair_au, memory_order_seq_cst);
		out->lost_au_cum = atomic_load_explicit(&s->lost_au_cum, memory_order_seq_cst);
		out->idr_count = atomic_load_explicit(&s->idr_count, memory_order_seq_cst);
		out->cra_count = atomic_load_explicit(&s->cra_count, memory_order_seq_cst);
		out->idr_au_bytes_sum = atomic_load_explicit(&s->idr_au_bytes_sum, memory_order_seq_cst);
		out->idr_au_bytes_max = atomic_load_explicit(&s->idr_au_bytes_max, memory_order_seq_cst);
		out->profile_header_bytes = atomic_load_explicit(&s->profile_header_bytes, memory_order_seq_cst);
		out->profile_switch_count = atomic_load_explicit(&s->profile_switch_count, memory_order_seq_cst);
		out->units_total = atomic_load_explicit(&s->units_total, memory_order_seq_cst);
		out->units_fec = atomic_load_explicit(&s->units_fec, memory_order_seq_cst);
		out->profile_index_start = atomic_load_explicit(&s->profile_index_start, memory_order_seq_cst);
		out->profile_index_end = atomic_load_explicit(&s->profile_index_end, memory_order_seq_cst);
		out->first_au_mono_us = atomic_load_explicit(&s->first_au_mono_us, memory_order_seq_cst);
		out->last_au_mono_us = atomic_load_explicit(&s->last_au_mono_us, memory_order_seq_cst);
		for(size_t i=0; i<CHIAKI_VIDEO_RX_BUCKET_COUNT; i++)
		{
			out->bucket_bytes[i] = atomic_load_explicit(&s->bucket_bytes[i], memory_order_seq_cst);
			out->bucket_index[i] = atomic_load_explicit(&s->bucket_index[i], memory_order_seq_cst);
		}
		uint64_t seq2 = atomic_load_explicit(&s->seq, memory_order_seq_cst);
		if(seq1 != seq2)
			continue;
		if(out->first_au_mono_us == 0 || now_us < out->first_au_mono_us)
		{
			out->current_bucket_index = -1;
			out->bucket_window_valid = false;
		}
		else
		{
			int64_t cur = (int64_t)((now_us - out->first_au_mono_us) / 1000000);
			out->current_bucket_index = cur;
			/* Gaps are logical zero buckets: the last-256s window is always
			 * reconstructable from absolute slot indices once first AU is known. */
			out->bucket_window_valid = true;
			(void)cur;
		}
		return true;
	}
	return false;
}

CHIAKI_EXPORT bool chiaki_video_receiver_get_rx_snapshot(ChiakiVideoReceiver *video_receiver, ChiakiVideoRxSnapshot *out, uint64_t now_us)
{
	return chiaki_video_rx_stats_snapshot(video_receiver->rx_stats, out, now_us);
}

static void rx_scan_idr_cra(const uint8_t *buf, size_t size, bool *idr, bool *cra)
{
	*idr = false;
	*cra = false;
	for(size_t i=0; i + 3 < size; i++)
	{
		if(buf[i] == 0 && buf[i+1] == 0 && buf[i+2] == 1)
		{
			unsigned int nal_type = (buf[i+3] >> 1) & 0x3f;
			if(nal_type == 19 || nal_type == 20)
				*idr = true;
			else if(nal_type == 21)
				*cra = true;
			i += 3;
		}
	}
}

CHIAKI_EXPORT void chiaki_video_receiver_init(ChiakiVideoReceiver *video_receiver, struct chiaki_session_t *session, ChiakiPacketStats *packet_stats)
{
	video_receiver->session = session;
	video_receiver->log = session->log;
	memset(video_receiver->profiles, 0, sizeof(video_receiver->profiles));
	video_receiver->profiles_count = 0;
	video_receiver->profile_cur = -1;

	video_receiver->frame_index_cur = -1;
	video_receiver->frame_index_prev = -1;
	video_receiver->frame_index_prev_complete = 0;

	chiaki_frame_processor_init(&video_receiver->frame_processor, video_receiver->log);
	video_receiver->packet_stats = packet_stats;

	video_receiver->frames_lost = 0;
	video_receiver->cumulative_frames_lost = 0;
	video_receiver->rx_stats = chiaki_video_rx_stats_new();
	memset(video_receiver->reference_frames, -1, sizeof(video_receiver->reference_frames));
	chiaki_bitstream_init(&video_receiver->bitstream, video_receiver->log, video_receiver->session->connect_info.video_profile.codec);
}

CHIAKI_EXPORT void chiaki_video_receiver_fini(ChiakiVideoReceiver *video_receiver)
{
	for(size_t i=0; i<video_receiver->profiles_count; i++)
		free(video_receiver->profiles[i].header);
	chiaki_frame_processor_fini(&video_receiver->frame_processor);
	chiaki_video_rx_stats_free(video_receiver->rx_stats);
	video_receiver->rx_stats = NULL;
}

CHIAKI_EXPORT void chiaki_video_receiver_stream_info(ChiakiVideoReceiver *video_receiver, ChiakiVideoProfile *profiles, size_t profiles_count)
{
	if(video_receiver->profiles_count > 0)
	{
		CHIAKI_LOGE(video_receiver->log, "Video Receiver profiles already set");
		return;
	}

	memcpy(video_receiver->profiles, profiles, profiles_count * sizeof(ChiakiVideoProfile));
	video_receiver->profiles_count = profiles_count;

	CHIAKI_LOGI(video_receiver->log, "Video Profiles:");
	for(size_t i=0; i<video_receiver->profiles_count; i++)
	{
		ChiakiVideoProfile *profile = &video_receiver->profiles[i];
		CHIAKI_LOGI(video_receiver->log, "  %zu: %ux%u", i, profile->width, profile->height);
		//chiaki_log_hexdump(video_receiver->log, CHIAKI_LOG_DEBUG, profile->header, profile->header_sz);
	}
}

CHIAKI_EXPORT void chiaki_video_receiver_av_packet(ChiakiVideoReceiver *video_receiver, ChiakiTakionAVPacket *packet)
{
	// IQ-014 bwLoss test: FEC parity sent by the console per video packet.
	if(packet->is_video)
		rx_record_packet_units(video_receiver->rx_stats, packet->units_in_frame_total, packet->units_in_frame_fec);
	// old frame?
	ChiakiSeqNum16 frame_index = packet->frame_index;
	ChiakiErrorCode err = CHIAKI_ERR_SUCCESS;
	if(video_receiver->frame_index_cur >= 0
		&& chiaki_seq_num_16_lt(frame_index, (ChiakiSeqNum16)video_receiver->frame_index_cur))
	{
		CHIAKI_LOGW(video_receiver->log, "Video Receiver received old frame packet");
		return;
	}

	// check adaptive stream index
	if(video_receiver->profile_cur < 0 || video_receiver->profile_cur != packet->adaptive_stream_index)
	{
		if(packet->adaptive_stream_index >= video_receiver->profiles_count)
		{
			CHIAKI_LOGE(video_receiver->log, "Packet has invalid adaptive stream index %u >= %u",
					(unsigned int)packet->adaptive_stream_index,
					(unsigned int)video_receiver->profiles_count);
			return;
		}
		bool rx_is_switch = video_receiver->profile_cur >= 0;
		video_receiver->profile_cur = packet->adaptive_stream_index;

		ChiakiVideoProfile *profile = video_receiver->profiles + video_receiver->profile_cur;
		CHIAKI_LOGI(video_receiver->log, "Switched to profile %d, resolution: %ux%u", video_receiver->profile_cur, profile->width, profile->height);
		if(video_receiver->session->video_sample_cb)
			video_receiver->session->video_sample_cb(profile->header, profile->header_sz, 0, false, video_receiver->session->video_sample_cb_user);
		chiaki_video_rx_stats_record_profile_header(video_receiver->rx_stats, profile->header_sz, packet->adaptive_stream_index, rx_is_switch);
		if(!chiaki_bitstream_header(&video_receiver->bitstream, profile->header, profile->header_sz))
			CHIAKI_LOGW(video_receiver->log, "Failed to parse video header");
	}

	// next frame?
	if(video_receiver->frame_index_cur < 0 ||
		chiaki_seq_num_16_gt(frame_index, (ChiakiSeqNum16)video_receiver->frame_index_cur))
	{
		if(video_receiver->packet_stats)
			chiaki_frame_processor_report_packet_stats(&video_receiver->frame_processor, video_receiver->packet_stats);

		// last frame not flushed yet?
		if(video_receiver->frame_index_cur >= 0 && video_receiver->frame_index_prev != video_receiver->frame_index_cur)
			err = chiaki_video_receiver_flush_frame(video_receiver);

		if(err != CHIAKI_ERR_SUCCESS)
			CHIAKI_LOGW(video_receiver->log, "Video receiver could not flush frame.");

		ChiakiSeqNum16 next_frame_expected = (ChiakiSeqNum16)(video_receiver->frame_index_prev_complete + 1);
		if(chiaki_seq_num_16_gt(frame_index, next_frame_expected)
			&& !(frame_index == 1 && video_receiver->frame_index_cur < 0)) // ok for frame 1
		{
			CHIAKI_LOGW(video_receiver->log, "Detected missing or corrupt frame(s) from %d to %d", next_frame_expected, (int)frame_index);
			err = stream_connection_send_corrupt_frame(&video_receiver->session->stream_connection, next_frame_expected, frame_index - 1);
			if(err != CHIAKI_ERR_SUCCESS)
				CHIAKI_LOGW(video_receiver->log, "Error sending corrupt frame.");
		}

		video_receiver->frame_index_cur = frame_index;
		err = chiaki_frame_processor_alloc_frame(&video_receiver->frame_processor, packet);
		if(err != CHIAKI_ERR_SUCCESS)
			CHIAKI_LOGW(video_receiver->log, "Video receiver could not allocate frame for packet.");
	}

	err = chiaki_frame_processor_put_unit(&video_receiver->frame_processor, packet);
	if(err != CHIAKI_ERR_SUCCESS)
		CHIAKI_LOGW(video_receiver->log, "Video receiver could not put unit.");

	// if we are currently building up a frame
	if(video_receiver->frame_index_cur != video_receiver->frame_index_prev)
	{
		// if we already have enough for the whole frame, flush it already
		if(chiaki_frame_processor_flush_possible(&video_receiver->frame_processor))
			err = chiaki_video_receiver_flush_frame(video_receiver);
		if(err != CHIAKI_ERR_SUCCESS)
			CHIAKI_LOGW(video_receiver->log, "Video receiver could not flush frame.");
	}
}

static ChiakiErrorCode chiaki_video_receiver_flush_frame(ChiakiVideoReceiver *video_receiver)
{
	uint8_t *frame;
	size_t frame_size;
	ChiakiFrameProcessorFlushResult flush_result = chiaki_frame_processor_flush(&video_receiver->frame_processor, &frame, &frame_size);

	if(flush_result == CHIAKI_FRAME_PROCESSOR_FLUSH_RESULT_FEC_FAILED)
	{
		ChiakiSeqNum16 next_frame_expected = (ChiakiSeqNum16)(video_receiver->frame_index_prev_complete + 1);
		stream_connection_send_corrupt_frame(&video_receiver->session->stream_connection, next_frame_expected, video_receiver->frame_index_cur);
		chiaki_video_rx_stats_record_fec_failed(video_receiver->rx_stats, (uint64_t)(video_receiver->frame_index_cur - next_frame_expected + 1));
		video_receiver->frames_lost += video_receiver->frame_index_cur - next_frame_expected + 1;
		video_receiver->frame_index_prev_complete = video_receiver->frame_index_cur;
		video_receiver->frame_index_prev = video_receiver->frame_index_cur;
		CHIAKI_LOGW(video_receiver->log, "FEC failed for frame %d, requesting resend", (int)video_receiver->frame_index_cur);
		return CHIAKI_ERR_SUCCESS;
	}

	if(flush_result == CHIAKI_FRAME_PROCESSOR_FLUSH_RESULT_FAILED)
	{
		chiaki_video_rx_stats_record_flush_failed(video_receiver->rx_stats);
		CHIAKI_LOGW(video_receiver->log, "Failed to complete frame %d", (int)video_receiver->frame_index_cur);
		return CHIAKI_ERR_UNKNOWN;
	}

	/* IQ-014: fec() does not raise units_source_received, so the difference
	 * to units_source_expected is the number of FEC-recovered source units. */
	if(flush_result == CHIAKI_FRAME_PROCESSOR_FLUSH_RESULT_FEC_SUCCESS)
		chiaki_video_rx_stats_record_fec_success(video_receiver->rx_stats,
			(uint64_t)(video_receiver->frame_processor.units_source_expected - video_receiver->frame_processor.units_source_received));
	else
		rx_record_flush_success(video_receiver->rx_stats);

	bool succ = flush_result != CHIAKI_FRAME_PROCESSOR_FLUSH_RESULT_FEC_FAILED;
	bool recovered = false;

	ChiakiBitstreamSlice slice;
	if(chiaki_bitstream_slice(&video_receiver->bitstream, frame, frame_size, &slice))
	{
		if(slice.slice_type == CHIAKI_BITSTREAM_SLICE_P)
		{
			ChiakiSeqNum16 ref_frame_index = video_receiver->frame_index_cur - slice.reference_frame - 1;
			if(slice.reference_frame != 0xff && !have_ref_frame(video_receiver, ref_frame_index))
			{
				for(unsigned i=slice.reference_frame+1; i<16; i++)
				{
					ChiakiSeqNum16 ref_frame_index_new = video_receiver->frame_index_cur - i - 1;
					if(have_ref_frame(video_receiver, ref_frame_index_new))
					{
						if(chiaki_bitstream_slice_set_reference_frame(&video_receiver->bitstream, frame, frame_size, i))
						{
							recovered = true;
							CHIAKI_LOGW(video_receiver->log, "Missing reference frame %d for decoding frame %d -> changed to %d", (int)ref_frame_index, (int)video_receiver->frame_index_cur, (int)ref_frame_index_new);
						}
						break;
					}
				}
				if(!recovered)
				{
					chiaki_video_rx_stats_record_lost(video_receiver->rx_stats, 1);
					video_receiver->frames_lost++;
					CHIAKI_LOGW(video_receiver->log, "Missing reference frame %d for decoding frame %d", (int)ref_frame_index, (int)video_receiver->frame_index_cur);
					video_receiver->frame_index_prev = video_receiver->frame_index_cur;
					video_receiver->frame_index_prev_complete = video_receiver->frame_index_cur;
					return CHIAKI_ERR_SUCCESS;
				}
			}
		}
	}

	if(succ && video_receiver->session->video_sample_cb)
	{
		g_iq013_last_frame_index = (uint32_t)video_receiver->frame_index_cur; // IQ-013 diagnostic
		if(recovered)
			chiaki_video_rx_stats_record_ref_repair(video_receiver->rx_stats);
		bool cb_succ = video_receiver->session->video_sample_cb(frame, frame_size, video_receiver->frames_lost, recovered, video_receiver->session->video_sample_cb_user);
		if(cb_succ)
		{
			bool rx_idr, rx_cra;
			rx_scan_idr_cra(frame, frame_size, &rx_idr, &rx_cra);
			chiaki_video_rx_stats_record_au(video_receiver->rx_stats, chiaki_time_now_monotonic_us(), frame_size, rx_idr, rx_cra);
		}
		video_receiver->cumulative_frames_lost += (uint64_t)video_receiver->frames_lost;
		video_receiver->frames_lost = 0;
		if(!cb_succ)
		{
			succ = false;
			CHIAKI_LOGW(video_receiver->log, "Video callback did not process frame successfully.");
		}
		else
		{
			add_ref_frame(video_receiver, video_receiver->frame_index_cur);
			CHIAKI_LOGV(video_receiver->log, "Added reference %c frame %d", slice.slice_type == CHIAKI_BITSTREAM_SLICE_I ? 'I' : 'P', (int)video_receiver->frame_index_cur);
		}
	}

	video_receiver->frame_index_prev = video_receiver->frame_index_cur;

	if(succ)
		video_receiver->frame_index_prev_complete = video_receiver->frame_index_cur;

	return CHIAKI_ERR_SUCCESS;
}
