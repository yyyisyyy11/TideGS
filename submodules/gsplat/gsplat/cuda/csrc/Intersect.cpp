#include <ATen/TensorUtils.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAGuard.h> // for DEVICE_GUARD
#include <tuple>
#include <limits>

#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>

#include "Common.h"    // where all the macros are defined
#include "Intersect.h" // where the launch function is declared
#include "Ops.h"       // a collection of all gsplat operators

namespace gsplat {

static std::tuple<at::Tensor, at::Tensor, at::Tensor> intersect_tile_impl(
    const at::Tensor means2d,                    // [..., N, 2] or [nnz, 2]
    const at::Tensor radii,                      // [..., N, 2] or [nnz, 2]
    const at::Tensor depths,                     // [..., N] or [nnz]
    const at::optional<at::Tensor> image_ids,    // [nnz]
    const at::optional<at::Tensor> gaussian_ids, // [nnz]
    const uint32_t I,
    const uint32_t tile_size,
    const uint32_t tile_width,
    const uint32_t tile_height,
    const bool sort,
    const bool segmented,
    const bool by_row
) {
    DEVICE_GUARD(means2d);
    CHECK_INPUT(means2d);
    CHECK_INPUT(radii);
    CHECK_INPUT(depths);

    TORCH_CHECK(means2d.dim() >= 2 && means2d.size(-1) == 2,
                "means2d must have shape [..., N, 2] or [nnz, 2]");
    TORCH_CHECK(radii.sizes() == means2d.sizes(), "radii must match means2d shape");
    TORCH_CHECK(depths.sizes() == means2d.sizes().slice(0, means2d.dim() - 1),
                "depths must match means2d leading dimensions");
    TORCH_CHECK(radii.device() == means2d.device() && depths.device() == means2d.device(),
                "means2d, radii and depths must be on the same device");
    TORCH_CHECK(means2d.scalar_type() == at::kFloat && depths.scalar_type() == at::kFloat,
                "means2d and depths must have dtype float32");
    TORCH_CHECK(radii.scalar_type() == at::kInt, "radii must have dtype int32");
    auto opt = depths.options();
    const int64_t n_elements = depths.numel();
    TORCH_CHECK(n_elements <= std::numeric_limits<int32_t>::max(),
                "flatten_ids require at most INT32_MAX Gaussians");
    bool packed = means2d.dim() == 2;
    if (packed) {
        TORCH_CHECK(
            image_ids.has_value() && (by_row || gaussian_ids.has_value()),
            "When packed is set, image_ids and gaussian_ids must be provided."
        );
        CHECK_INPUT(image_ids.value());
        auto check_ids = [&](const at::Tensor &ids) {
            TORCH_CHECK(ids.device() == means2d.device(),
                        "packed IDs must be on the same device as means2d");
            TORCH_CHECK(ids.scalar_type() == at::kLong, "packed IDs must have dtype int64");
            TORCH_CHECK(ids.dim() == 1 && ids.numel() == n_elements,
                        "packed IDs must have shape [nnz]");
        };
        check_ids(image_ids.value());
        if (gaussian_ids.has_value()) {
            CHECK_INPUT(gaussian_ids.value());
            check_ids(gaussian_ids.value());
        }
    } else {
        int64_t n_images = 1;
        for (int64_t dim = 0; dim < means2d.dim() - 2; ++dim) {
            n_images *= means2d.size(dim);
        }
        TORCH_CHECK(n_images == I, "I must match the image dimensions of means2d");
    }

    const uint64_t n_tiles_wide = static_cast<uint64_t>(tile_width) * tile_height;
    TORCH_CHECK(n_tiles_wide <= std::numeric_limits<int32_t>::max(),
                "tile count must fit in int32");
    const uint32_t n_tiles = static_cast<uint32_t>(n_tiles_wide);
    at::Tensor tiles_per_gauss = at::empty_like(depths, opt.dtype(at::kInt));
    if (n_elements == 0 || I == 0 || n_tiles == 0) {
        // Preserve the per-Gaussian shape even for a nonempty, zero-tile scene.
        tiles_per_gauss.zero_();
        return std::make_tuple(
            tiles_per_gauss, at::empty({0}, opt.dtype(at::kLong)),
            at::empty({0}, opt.dtype(at::kInt))
        );
    }
    TORCH_CHECK(tile_size > 0, "tile_size must be positive");
    // the number of bits needed to encode the image id and tile id
    // Note: std::bit_width requires C++20
    // uint32_t tile_n_bits = std::bit_width(n_tiles);
    // uint32_t image_n_bits = std::bit_width(I);
    uint32_t image_n_bits = (uint32_t)floor(log2(I)) + 1;
    uint32_t tile_n_bits = (uint32_t)floor(log2(n_tiles)) + 1;
    // the first 32 bits are used for the image id and tile id altogether, so
    // check if we have enough bits for them.
    TORCH_CHECK(image_n_bits + tile_n_bits <= 32, "image and tile IDs must fit in 32 bits");

    // first pass: compute number of tiles per gaussian
    int64_t n_isects;
    at::Tensor cum_tiles_per_gauss;
    at::Tensor offsets;
    if (n_elements) {
        launch_intersect_tile_kernel(
            // inputs
            means2d,
            radii,
            depths,
            packed ? image_ids : c10::nullopt,
            packed ? gaussian_ids : c10::nullopt,
            I,
            tile_size,
            tile_width,
            tile_height,
            c10::nullopt, // cum_tiles_per_gauss
            // outputs
            at::optional<at::Tensor>(tiles_per_gauss),
            c10::nullopt, // isect_ids
            c10::nullopt  // flatten_ids
        );
        cum_tiles_per_gauss = at::empty({n_elements}, opt.dtype(at::kLong));
        inclusive_sum_int32_to_int64(tiles_per_gauss, cum_tiles_per_gauss, &n_isects);
        if (segmented && !packed) {
            // offsets in the isect_ids and flatten_ids
            offsets = at::empty({static_cast<int64_t>(I) + 1}, opt.dtype(at::kLong));
            offsets[0].zero_();
            auto offsets_tail = offsets.slice(0, 1);
            at::cumsum_out(
                offsets_tail, at::sum(tiles_per_gauss, -1).view({-1}), 0
            );
        }
    } else {
        n_isects = 0;
    }

    // second pass: compute isect_ids and flatten_ids as a packed tensor
    at::Tensor isect_ids = at::empty({n_isects}, opt.dtype(at::kLong));
    at::Tensor flatten_ids = at::empty({n_isects}, opt.dtype(at::kInt));
    if (n_isects) {
        launch_intersect_tile_kernel(
            // inputs
            means2d,
            radii,
            depths,
            packed ? image_ids : c10::nullopt,
            packed ? gaussian_ids : c10::nullopt,
            I,
            tile_size,
            tile_width,
            tile_height,
            cum_tiles_per_gauss,
            // outputs
            c10::nullopt, // tiles_per_gauss
            at::optional<at::Tensor>(isect_ids),
            at::optional<at::Tensor>(flatten_ids)
        );
    }

    // optionally sort the Gaussians by isect_ids
    if (n_isects && sort) {
        at::Tensor isect_ids_sorted = at::empty_like(isect_ids);
        at::Tensor flatten_ids_sorted = at::empty_like(flatten_ids);
        // Packed rows need not form contiguous image segments; full-key sorting
        // produces the same ordered keys without assuming dense image offsets.
        if (segmented && !packed) {
            segmented_radix_sort_double_buffer(
                n_isects,
                I,
                image_n_bits,
                tile_n_bits,
                offsets,
                isect_ids,
                flatten_ids,
                isect_ids_sorted,
                flatten_ids_sorted
            );
        } else {
            radix_sort_double_buffer(
                n_isects,
                image_n_bits,
                tile_n_bits,
                isect_ids,
                flatten_ids,
                isect_ids_sorted,
                flatten_ids_sorted
            );
        }
        return std::make_tuple(tiles_per_gauss, isect_ids_sorted, flatten_ids_sorted);
    } else {
        return std::make_tuple(tiles_per_gauss, isect_ids, flatten_ids);
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> intersect_tile(
    const at::Tensor means2d, const at::Tensor radii, const at::Tensor depths,
    const at::optional<at::Tensor> image_ids, const at::optional<at::Tensor> gaussian_ids,
    const uint32_t I, const uint32_t tile_size, const uint32_t tile_width,
    const uint32_t tile_height, const bool sort, const bool segmented
) {
    return intersect_tile_impl(means2d, radii, depths, image_ids, gaussian_ids,
                               I, tile_size, tile_width, tile_height, sort, segmented, false);
}

// Packed Micro Pipeline records are already in projection order. The kernel
// writes the record index to flatten_ids and only reads image_ids.
std::tuple<at::Tensor, at::Tensor, at::Tensor> intersect_tile_by_row(
    const at::Tensor means2d, const at::Tensor radii, const at::Tensor depths,
    const at::Tensor image_ids, const uint32_t I, const uint32_t tile_size,
    const uint32_t tile_width, const uint32_t tile_height
) {
    TORCH_CHECK(means2d.dim() == 2, "row intersections require packed means2d");
    return intersect_tile_impl(means2d, radii, depths, image_ids, c10::nullopt,
                               I, tile_size, tile_width, tile_height, true, false, true);
}

at::Tensor intersect_offset(
    const at::Tensor isect_ids, // [n_isects]
    const uint32_t I,
    const uint32_t tile_width,
    const uint32_t tile_height
) {
    DEVICE_GUARD(isect_ids);
    CHECK_INPUT(isect_ids);

    auto opt = isect_ids.options();
    at::Tensor offsets = at::empty(
        {I, tile_height, tile_width}, opt.dtype(at::kInt)
    );
    launch_intersect_offset_kernel(
        isect_ids, I, tile_width, tile_height, offsets
    );
    return offsets;
}

} // namespace gsplat
