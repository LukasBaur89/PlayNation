// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

#include <munit.h>

#include <chiaki/videoreceiver.h>
#include <string.h>
#include <stdlib.h>

static MunitResult test_init_zero(const MunitParameter params[], void *data)
{
	(void)params; (void)data;
	ChiakiVideoRxStats *s = chiaki_video_rx_stats_new();
	munit_assert_not_null(s);
	ChiakiVideoRxSnapshot snap;
	munit_assert_true(chiaki_video_rx_stats_snapshot(s, &snap, 1000000));
	munit_assert_uint64(snap.au_count, ==, 0);
	munit_assert_uint64(snap.au_bytes_callback_accepted, ==, 0);
	munit_assert_uint64(snap.fec_recovered_au, ==, 0);
	munit_assert_int(snap.profile_index_start, ==, -1);
	munit_assert_int64(snap.current_bucket_index, ==, -1);
	munit_assert_false(snap.bucket_window_valid);
	munit_assert_uint64(snap.session_epoch, >, 0);
	return MUNIT_OK;
}

static MunitResult test_buckets_and_gap(const MunitParameter params[], void *data)
{
	(void)params; (void)data;
	ChiakiVideoRxStats *s = chiaki_video_rx_stats_new();
	munit_assert_not_null(s);
	/* t0 = 10s, buckets: 0:100+50, gap 1-2, 3:200 */
	chiaki_video_rx_stats_record_au(s, 10000000, 100, true, false);
	chiaki_video_rx_stats_record_au(s, 10400000, 50, false, false);
	chiaki_video_rx_stats_record_au(s, 13300000, 200, false, true);
	ChiakiVideoRxSnapshot snap;
	munit_assert_true(chiaki_video_rx_stats_snapshot(s, &snap, 13500000));
	munit_assert_uint64(snap.au_count, ==, 3);
	munit_assert_uint64(snap.au_bytes_callback_accepted, ==, 350);
	munit_assert_uint64(snap.au_callback_accepted, ==, 3);
	munit_assert_uint64(snap.idr_count, ==, 1);
	munit_assert_uint64(snap.idr_au_bytes_max, ==, 100);
	munit_assert_uint64(snap.cra_count, ==, 1);
	munit_assert_int64(snap.current_bucket_index, ==, 3);
	munit_assert_true(snap.bucket_window_valid);
	munit_assert_int64(snap.bucket_index[0], ==, 0);
	munit_assert_uint64(snap.bucket_bytes[0], ==, 150);
	munit_assert_int64(snap.bucket_index[1], ==, -1); /* gap: no slot content */
	munit_assert_int64(snap.bucket_index[3], ==, 3);
	munit_assert_uint64(snap.bucket_bytes[3], ==, 200);
	/* bucket sum over present slots == total (history complete) */
	uint64_t sum = 0;
	for(size_t i=0; i<CHIAKI_VIDEO_RX_BUCKET_COUNT; i++)
		if(snap.bucket_index[i] >= 0)
			sum += snap.bucket_bytes[i];
	munit_assert_uint64(sum, ==, snap.au_bytes_callback_accepted);
	return MUNIT_OK;
}

static MunitResult test_fec_and_ref_repair_separate(const MunitParameter params[], void *data)
{
	(void)params; (void)data;
	ChiakiVideoRxStats *s = chiaki_video_rx_stats_new();
	munit_assert_not_null(s);
	chiaki_video_rx_stats_record_fec_success(s, 3);
	chiaki_video_rx_stats_record_ref_repair(s);
	chiaki_video_rx_stats_record_fec_failed(s, 2);
	chiaki_video_rx_stats_record_flush_failed(s);
	chiaki_video_rx_stats_record_lost(s, 1);
	chiaki_video_rx_stats_record_profile_header(s, 64, 0, false);
	chiaki_video_rx_stats_record_profile_header(s, 64, 1, true);
	ChiakiVideoRxSnapshot snap;
	munit_assert_true(chiaki_video_rx_stats_snapshot(s, &snap, 0));
	munit_assert_uint64(snap.fec_recovered_au, ==, 1);
	munit_assert_uint64(snap.fec_recovered_source_units, ==, 3);
	munit_assert_uint64(snap.au_flush_success, ==, 1);
	munit_assert_uint64(snap.ref_repair_au, ==, 1);
	munit_assert_uint64(snap.fec_failed_au, ==, 1);
	munit_assert_uint64(snap.flush_failed_au, ==, 2); /* FAILED + FEC_FAILED subset */
	munit_assert_uint64(snap.lost_au_cum, ==, 3);
	munit_assert_uint64(snap.profile_header_bytes, ==, 128);
	munit_assert_uint64(snap.profile_switch_count, ==, 1);
	munit_assert_int(snap.profile_index_start, ==, 0);
	munit_assert_int(snap.profile_index_end, ==, 1);
	/* profile switch must not reset counters */
	munit_assert_uint64(snap.fec_recovered_au, ==, 1);
	return MUNIT_OK;
}

static MunitResult test_ring_overwrite_300s(const MunitParameter params[], void *data)
{
	(void)params; (void)data;
	ChiakiVideoRxStats *s = chiaki_video_rx_stats_new();
	munit_assert_not_null(s);
	for(uint64_t sec=0; sec<300; sec++)
		chiaki_video_rx_stats_record_au(s, 10000000 + sec * 1000000, 10, false, false);
	ChiakiVideoRxSnapshot snap;
	munit_assert_true(chiaki_video_rx_stats_snapshot(s, &snap, 10000000 + 299 * 1000000));
	munit_assert_uint64(snap.au_count, ==, 300);
	munit_assert_int64(snap.current_bucket_index, ==, 299);
	munit_assert_true(snap.bucket_window_valid);
	/* window = buckets 44..299; slot for 44 must hold index 44 */
	munit_assert_int64(snap.bucket_index[44 % CHIAKI_VIDEO_RX_BUCKET_COUNT], ==, 44);
	munit_assert_int64(snap.bucket_index[299 % CHIAKI_VIDEO_RX_BUCKET_COUNT], ==, 299);
	uint64_t sum = 0;
	for(size_t i=0; i<CHIAKI_VIDEO_RX_BUCKET_COUNT; i++)
		if(snap.bucket_index[i] >= 44)
			sum += snap.bucket_bytes[i];
	munit_assert_uint64(sum, ==, 2560);
	return MUNIT_OK;
}


static MunitResult test_gap_before_ring_overflow(const MunitParameter params[], void *data)
{
	(void)params; (void)data;
	ChiakiVideoRxStats *s = chiaki_video_rx_stats_new();
	munit_assert_not_null(s);
	chiaki_video_rx_stats_record_au(s, 10000000, 100, false, false);
	chiaki_video_rx_stats_record_au(s, 10000000 + 300 * 1000000, 200, false, false);
	ChiakiVideoRxSnapshot snap;
	munit_assert_true(chiaki_video_rx_stats_snapshot(s, &snap, 10000000 + 300 * 1000000 + 500000));
	munit_assert_int64(snap.current_bucket_index, ==, 300);
	munit_assert_true(snap.bucket_window_valid);
	uint64_t sum = 0;
	for(size_t i=0; i<CHIAKI_VIDEO_RX_BUCKET_COUNT; i++)
		if(snap.bucket_index[i] >= 45 && snap.bucket_index[i] <= 300)
			sum += snap.bucket_bytes[i];
	munit_assert_uint64(sum, ==, 200);
	chiaki_video_rx_stats_free(s);
	return MUNIT_OK;
}

static MunitResult test_idle_after_last_au(const MunitParameter params[], void *data)
{
	(void)params; (void)data;
	ChiakiVideoRxStats *s = chiaki_video_rx_stats_new();
	munit_assert_not_null(s);
	/* last AU in bucket 0 and 1, then 60s silence: trailing buckets must be
	 * logical zeros and current index must come from snapshot time. */
	chiaki_video_rx_stats_record_au(s, 10000000, 100, false, false);
	chiaki_video_rx_stats_record_au(s, 11000000, 100, false, false);
	ChiakiVideoRxSnapshot snap;
	munit_assert_true(chiaki_video_rx_stats_snapshot(s, &snap, 10000000 + 62 * 1000000));
	munit_assert_int64(snap.current_bucket_index, ==, 62);
	munit_assert_true(snap.bucket_window_valid);
	munit_assert_uint64(snap.au_bytes_callback_accepted, ==, 200);
	uint64_t sum = 0;
	for(size_t i=0; i<CHIAKI_VIDEO_RX_BUCKET_COUNT; i++)
		if(snap.bucket_index[i] >= 0 && snap.bucket_index[i] <= 62)
			sum += snap.bucket_bytes[i];
	munit_assert_uint64(sum, ==, 200);
	chiaki_video_rx_stats_free(s);
	return MUNIT_OK;
}

MunitTest tests_video_rx_stats[] = {
	{ "/init_zero", test_init_zero, NULL, NULL, MUNIT_TEST_OPTION_NONE, NULL },
	{ "/buckets_and_gap", test_buckets_and_gap, NULL, NULL, MUNIT_TEST_OPTION_NONE, NULL },
	{ "/fec_and_ref_repair_separate", test_fec_and_ref_repair_separate, NULL, NULL, MUNIT_TEST_OPTION_NONE, NULL },
	{ "/gap_before_ring_overflow", test_gap_before_ring_overflow, NULL, NULL, MUNIT_TEST_OPTION_NONE, NULL },
	{ "/ring_overwrite_300s", test_ring_overwrite_300s, NULL, NULL, MUNIT_TEST_OPTION_NONE, NULL },
	{ "/idle_after_last_au", test_idle_after_last_au, NULL, NULL, MUNIT_TEST_OPTION_NONE, NULL },
	{ NULL, NULL, NULL, NULL, MUNIT_TEST_OPTION_NONE, NULL }
};
