/**
 * File              : utils_cub.cuh
 * Author            : Yibo Lin <yibolin@pku.edu.cn>
 * Date              : 06.25.2021
 * Last Modified Date: 06.25.2021
 * Last Modified By  : Yibo Lin <yibolin@pku.edu.cn>
 */

#ifndef _DREAMPLACE_UTILITY_UTILS_CUB_CUH
#define _DREAMPLACE_UTILITY_UTILS_CUB_CUH

#include "utility/src/namespace.h"

// include cub in a safe manner
// upstream wraps CUB in the DreamPlace namespace (a CUDA 10/11.0 idiom). The CUB shipped with
// CUDA >= 11.5 refuses PREFIX/POSTFIX without CUB_NS_QUALIFIER, and CUDA 12.x CUB wrapped in DreamPlace then resolves its own
// `cuda::` (libcu++) to DreamPlace::cuda from limits.h. Nothing names DreamPlace::cub explicitly, so include CUB unwrapped:
// `cub::` inside namespace DreamPlace finds ::cub. The CUB is the toolkit's own, the same one the torch cu128 wheel was built with.
#include "cub/cub.cuh"

#endif
