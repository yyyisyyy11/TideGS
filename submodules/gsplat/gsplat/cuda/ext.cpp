#include <torch/extension.h>

#include "Ops.h"
#include "Cameras.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Audited Micro Pipeline entry points operate only on C++/ATen/CUDA values. Argument
    // conversion and result wrapping still run under pybind11's GIL; the guard
    // covers native GPU waits (including packed projection's count.item()).
    m.attr("MICRO_PIPELINE_NATIVE_ABI_VERSION") = 1;
    m.attr("MICRO_PIPELINE_NATIVE_BINDING") = "gsplat/cuda/ext.cpp";
    m.attr("TIDE_TILE_SCHEDULE_ABI_VERSION") = 1;
    // Packed projection/intersection buffers are still visibility-dependent.
    // Bump this only when a fixed pair-capacity graph-safe path is added.
    m.attr("TIDE_FIXED_SHAPE_GRAPH_ABI_VERSION") = 0;
    m.attr("MICRO_PIPELINE_GIL_RELEASED_OPS") = py::make_tuple(
        "projection_ewa_3dgs_packed_fwd", "projection_ewa_3dgs_packed_bwd",
        "spherical_harmonics_fwd", "spherical_harmonics_bwd",
        "intersect_tile", "intersect_tile_by_row", "intersect_offset",
        "rasterize_to_pixels_3dgs_fwd", "rasterize_to_pixels_3dgs_bwd"
    );

    py::enum_<gsplat::CameraModelType>(m, "CameraModelType")
        .value("PINHOLE", gsplat::CameraModelType::PINHOLE)
        .value("ORTHO", gsplat::CameraModelType::ORTHO)
        .value("FISHEYE", gsplat::CameraModelType::FISHEYE)
        .value("FTHETA", gsplat::CameraModelType::FTHETA)
        .export_values();

    m.def("null", &gsplat::null);

    m.def(
        "quat_scale_to_covar_preci_fwd", &gsplat::quat_scale_to_covar_preci_fwd
    );
    m.def(
        "quat_scale_to_covar_preci_bwd", &gsplat::quat_scale_to_covar_preci_bwd
    );

    m.def("spherical_harmonics_fwd", &gsplat::spherical_harmonics_fwd,
          py::call_guard<py::gil_scoped_release>());
    m.def("spherical_harmonics_bwd", &gsplat::spherical_harmonics_bwd,
          py::call_guard<py::gil_scoped_release>());

    m.def("adam", &gsplat::adam);
    m.def("relocation", &gsplat::relocation);

    m.def("intersect_tile", &gsplat::intersect_tile,
          py::call_guard<py::gil_scoped_release>());
    m.def("intersect_tile_by_row", &gsplat::intersect_tile_by_row,
          py::call_guard<py::gil_scoped_release>());
    m.def("intersect_offset", &gsplat::intersect_offset,
          py::call_guard<py::gil_scoped_release>());

    m.def("projection_ewa_simple_fwd", &gsplat::projection_ewa_simple_fwd);
    m.def("projection_ewa_simple_bwd", &gsplat::projection_ewa_simple_bwd);
    m.def(
        "projection_ewa_3dgs_fused_fwd", &gsplat::projection_ewa_3dgs_fused_fwd
    );
    m.def(
        "projection_ewa_3dgs_fused_bwd", &gsplat::projection_ewa_3dgs_fused_bwd
    );
    m.def(
        "projection_ewa_3dgs_packed_fwd",
        &gsplat::projection_ewa_3dgs_packed_fwd,
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "projection_ewa_3dgs_packed_bwd",
        &gsplat::projection_ewa_3dgs_packed_bwd,
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "rasterize_to_pixels_3dgs_fwd", &gsplat::rasterize_to_pixels_3dgs_fwd,
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "rasterize_to_pixels_3dgs_bwd", &gsplat::rasterize_to_pixels_3dgs_bwd,
        py::call_guard<py::gil_scoped_release>()
    );
    m.def("rasterize_to_indices_3dgs", &gsplat::rasterize_to_indices_3dgs);

    m.def("projection_2dgs_fused_fwd", &gsplat::projection_2dgs_fused_fwd);
    m.def("projection_2dgs_fused_bwd", &gsplat::projection_2dgs_fused_bwd);
    m.def("projection_2dgs_packed_fwd", &gsplat::projection_2dgs_packed_fwd);
    m.def("projection_2dgs_packed_bwd", &gsplat::projection_2dgs_packed_bwd);

    m.def(
        "rasterize_to_pixels_2dgs_fwd", &gsplat::rasterize_to_pixels_2dgs_fwd
    );
    m.def(
        "rasterize_to_pixels_2dgs_bwd", &gsplat::rasterize_to_pixels_2dgs_bwd
    );
    m.def("rasterize_to_indices_2dgs", &gsplat::rasterize_to_indices_2dgs);

    m.def("projection_ut_3dgs_fused", &gsplat::projection_ut_3dgs_fused);
    m.def("rasterize_to_pixels_from_world_3dgs_fwd", &gsplat::rasterize_to_pixels_from_world_3dgs_fwd);
    m.def("rasterize_to_pixels_from_world_3dgs_bwd", &gsplat::rasterize_to_pixels_from_world_3dgs_bwd);

    // Cameras from 3DGUT
    py::enum_<ShutterType>(m, "ShutterType")
        .value("ROLLING_TOP_TO_BOTTOM", ShutterType::ROLLING_TOP_TO_BOTTOM)
        .value("ROLLING_LEFT_TO_RIGHT", ShutterType::ROLLING_LEFT_TO_RIGHT)
        .value("ROLLING_BOTTOM_TO_TOP", ShutterType::ROLLING_BOTTOM_TO_TOP)
        .value("ROLLING_RIGHT_TO_LEFT", ShutterType::ROLLING_RIGHT_TO_LEFT)
        .value("GLOBAL", ShutterType::GLOBAL)
        .export_values();

    py::class_<UnscentedTransformParameters>(m, "UnscentedTransformParameters")
        .def(py::init<>())
        .def_readwrite("alpha", &UnscentedTransformParameters::alpha)
        .def_readwrite("beta", &UnscentedTransformParameters::beta)
        .def_readwrite("kappa", &UnscentedTransformParameters::kappa)
        .def_readwrite("in_image_margin_factor", &UnscentedTransformParameters::in_image_margin_factor)
        .def_readwrite("require_all_sigma_points_valid", &UnscentedTransformParameters::require_all_sigma_points_valid);

    // FTheta Camera support
    py::enum_<FThetaCameraDistortionParameters::PolynomialType>(m, "FThetaPolynomialType")
        .value("PIXELDIST_TO_ANGLE", FThetaCameraDistortionParameters::PolynomialType::PIXELDIST_TO_ANGLE)
        .value("ANGLE_TO_PIXELDIST", FThetaCameraDistortionParameters::PolynomialType::ANGLE_TO_PIXELDIST)
        .export_values();
    py::class_<FThetaCameraDistortionParameters>(m, "FThetaCameraDistortionParameters")
        .def(py::init<>())
        .def_readwrite("reference_poly", &FThetaCameraDistortionParameters::reference_poly)
        .def_readwrite("pixeldist_to_angle_poly", &FThetaCameraDistortionParameters::pixeldist_to_angle_poly)
        .def_readwrite("angle_to_pixeldist_poly", &FThetaCameraDistortionParameters::angle_to_pixeldist_poly)
        .def_readwrite("max_angle", &FThetaCameraDistortionParameters::max_angle)
        .def_readwrite("linear_cde", &FThetaCameraDistortionParameters::linear_cde);
}
