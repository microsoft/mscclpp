// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

#ifndef MSCCLPP_TEST_DOCA_STOCK_EXPERIMENT_CONFIG_HPP_
#define MSCCLPP_TEST_DOCA_STOCK_EXPERIMENT_CONFIG_HPP_

#if (defined(MSCCLPP_DOCA_STOCK_NATIVE4) + defined(MSCCLPP_DOCA_STOCK_PARAMETERS) +                                  \
     defined(MSCCLPP_DOCA_STOCK_OWNER_LOCAL) + defined(MSCCLPP_DOCA_STOCK_RECEIVE64) +                               \
     defined(MSCCLPP_DOCA_STOCK_SEND16) + defined(MSCCLPP_DOCA_STOCK_COLD_PATHS) +                                   \
     defined(MSCCLPP_DOCA_STOCK_WRITE4) + defined(MSCCLPP_DOCA_STOCK_PROFILE) + defined(MSCCLPP_DOCA_STOCK_CQFAST) + \
     defined(MSCCLPP_DOCA_STOCK_BF_OVERLAP) + defined(MSCCLPP_DOCA_STOCK_WQE_TEMPLATE)) > 1
#error "Stock DOCA experiments must be selected independently"
#endif

#if defined(MSCCLPP_PATH_PROFILE)
#define MSCCLPP_DOCA_PROFILE_ARGUMENT , PathProfileData *pathData, int pathLevel
#elif defined(MSCCLPP_DOCA_STOCK_PROFILE)
#define MSCCLPP_DOCA_PROFILE_ARGUMENT , bool capture
#else
#define MSCCLPP_DOCA_PROFILE_ARGUMENT
#endif

#if defined(MSCCLPP_DOCA_STOCK_WQE_TEMPLATE)
#define MSCCLPP_DOCA_TEMPLATE_ARGUMENT , bool templateReady = false
#define MSCCLPP_DOCA_TEMPLATE_CALL_ARGUMENT , templateReady
#else
#define MSCCLPP_DOCA_TEMPLATE_ARGUMENT
#define MSCCLPP_DOCA_TEMPLATE_CALL_ARGUMENT
#endif

#if defined(MSCCLPP_DOCA_STOCK_SEND16)
#define MSCCLPP_DOCA_SEND_ARGUMENT bool publish = true
#else
#define MSCCLPP_DOCA_SEND_ARGUMENT
#endif

#if defined(MSCCLPP_DOCA_STOCK_NATIVE4) || defined(MSCCLPP_DOCA_STOCK_RECEIVE64)
#define MSCCLPP_DOCA_RECEIVE_ARGUMENTS uint32_t receiveBatchLimit = 16, bool forceNative = false
#define MSCCLPP_DOCA_RECEIVE_CALL_ARGUMENTS receiveBatchLimit, forceNative
#else
#define MSCCLPP_DOCA_RECEIVE_ARGUMENTS
#define MSCCLPP_DOCA_RECEIVE_CALL_ARGUMENTS
#endif

#if defined(MSCCLPP_DOCA_STOCK_WRITE4)
#define MSCCLPP_DOCA_WRITE_ARGUMENT , bool directFourByte = false
#define MSCCLPP_DOCA_WRITE_CALL_ARGUMENT , directFourByte
#else
#define MSCCLPP_DOCA_WRITE_ARGUMENT
#define MSCCLPP_DOCA_WRITE_CALL_ARGUMENT
#endif

#if defined(MSCCLPP_DOCA_STOCK_COLD_PATHS)
#define MSCCLPP_DOCA_DUMP_INLINE __noinline__
#else
#define MSCCLPP_DOCA_DUMP_INLINE __forceinline__
#endif

namespace mscclpp::test {

inline constexpr const char* stockExperimentName =
#if defined(MSCCLPP_DOCA_STOCK_NATIVE4)
    "native4";
#elif defined(MSCCLPP_DOCA_STOCK_PARAMETERS)
    "parameters";
#elif defined(MSCCLPP_DOCA_STOCK_OWNER_LOCAL)
    "owner_local";
#elif defined(MSCCLPP_DOCA_STOCK_RECEIVE64)
    "receive64";
#elif defined(MSCCLPP_DOCA_STOCK_SEND16)
    "send16";
#elif defined(MSCCLPP_DOCA_STOCK_COLD_PATHS)
    "cold_paths";
#elif defined(MSCCLPP_DOCA_STOCK_WRITE4)
    "write4";
#elif defined(MSCCLPP_DOCA_STOCK_PROFILE)
    "profile";
#elif defined(MSCCLPP_DOCA_STOCK_CQFAST)
    "cqfast";
#elif defined(MSCCLPP_DOCA_STOCK_BF_OVERLAP)
    "bf_overlap";
#elif defined(MSCCLPP_DOCA_STOCK_WQE_TEMPLATE)
    "wqe_template";
#else
    "baseline";
#endif

}  // namespace mscclpp::test

#endif  // MSCCLPP_TEST_DOCA_STOCK_EXPERIMENT_CONFIG_HPP_
