
add_library(munit "${CMAKE_CURRENT_SOURCE_DIR}/munit/munit.c")
target_include_directories(munit PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/munit")
# munit uses ATOMIC_VAR_INIT (removed in C23/glibc defaults of newer GCC):
# pin the test toolchain to C11 so it builds on current CI images.
set_target_properties(munit PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)

add_executable(chiaki-unit
		main.c
		http.c
		rpcrypt.c
		gkcrypt.c
		takion.c
		seqnum.c
		keystate.c
		reorderqueue.c
		fec.c
		test_log.c
		test_log.h
		bitstream.c
		regist.c
		cloudcatalog_merge.c
		cloudsession_kamaji.c
		video_rx_stats.c
		pschord.c)

set_target_properties(chiaki-unit PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
target_link_libraries(chiaki-unit chiaki-lib munit)
if(TARGET PkgConfig::json-c)
	target_link_libraries(chiaki-unit PkgConfig::json-c)
endif()

add_test(unit chiaki-unit)
