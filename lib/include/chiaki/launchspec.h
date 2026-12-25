// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

#ifndef CHIAKI_LAUNCHSPEC_H
#define CHIAKI_LAUNCHSPEC_H

#include "common.h"

#include <stdint.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct chiaki_launch_spec_t
{
	ChiakiTarget target;
	unsigned int mtu;
	unsigned int rtt;
	uint8_t *handshake_key;
	unsigned int width;
	unsigned int height;
	unsigned int max_fps;
	ChiakiCodec codec;
	unsigned int bw_kbps_sent;
	bool disable_adaptive_resize; // 6323
} ChiakiLaunchSpec;

CHIAKI_EXPORT int chiaki_launchspec_format(char *buf, size_t buf_size, ChiakiLaunchSpec *launch_spec);

// IQ-014 Exp1: opt-in override for the LaunchSpec "videoEncoderProfile" string
// (default "hw4.1"). NULL/empty restores the default. Experiment only.
CHIAKI_EXPORT void chiaki_launchspec_set_encoder_profile_override(const char *profile);

#ifdef __cplusplus
}
#endif

#endif // CHIAKI_LAUNCHSPEC_H
