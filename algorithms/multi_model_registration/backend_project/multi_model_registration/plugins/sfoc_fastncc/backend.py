"""Backend builder for the weight-free SFOC/Fast-NCCSFOC matcher."""

from multi_model_registration.matching.backends.base import BaseMatcherBackend, BackendCapabilities


class SFOCFastNCCBackend(BaseMatcherBackend):
    name = "sfoc_fastncc"
    implementation = "multi_model_registration.plugins.sfoc_fastncc.model.SFOCFastNCCMatcher"
    capabilities = BackendCapabilities(
        supports_batch=True,
        supports_async_multi_gpu=True,
        clone_modes=("deepcopy", "rebuild"),
    )

    def build_model(self, profile, runtime_config):
        from multi_model_registration.plugins.sfoc_fastncc.model.matcher import SFOCFastNCCMatcher

        model = SFOCFastNCCMatcher(
            max_points=int(runtime_config.get("SFOC_MAX_POINTS", 200)),
            fast_threshold=float(runtime_config.get("SFOC_FAST_THRESHOLD", 0.03)),
            fast_nms_size=int(runtime_config.get("SFOC_FAST_NMS_SIZE", 3)),
            grid_rows=int(runtime_config.get("SFOC_GRID_ROWS", 10)),
            grid_cols=int(runtime_config.get("SFOC_GRID_COLS", 10)),
            points_per_cell=int(runtime_config.get("SFOC_POINTS_PER_CELL", 2)),
            template_size=int(runtime_config.get("SFOC_TEMPLATE_SIZE", 80)),
            search_radius=int(runtime_config.get("SFOC_SEARCH_RADIUS", 40)),
            point_chunk=int(runtime_config.get("SFOC_POINT_CHUNK", 16)),
            image_batch_chunk=int(runtime_config.get("SFOC_IMAGE_BATCH_CHUNK", 2)),
            detect_on=str(runtime_config.get("SFOC_DETECT_ON", "image0")).lower(),
            minimum_ncc=float(runtime_config.get("SFOC_MINIMUM_NCC", -1.0)),
            use_peak_margin=bool(runtime_config.get("SFOC_USE_PEAK_MARGIN", False)),
            peak_margin_weight=float(runtime_config.get("SFOC_PEAK_MARGIN_WEIGHT", 0.25)),
            absolute_responses=bool(runtime_config.get("SFOC_ABSOLUTE_RESPONSES", True)),
            first_smooth_sigma=float(runtime_config.get("SFOC_FIRST_SMOOTH_SIGMA", 1.0)),
            second_smooth_sigma=float(runtime_config.get("SFOC_SECOND_SMOOTH_SIGMA", 1.5)),
            eps=float(runtime_config.get("SFOC_EPS", 1e-6)),
        )
        model.eval()
        print("[SFOC] Weight-free GPU SFOC/Fast-NCCSFOC matcher initialized")
        print(
            "[SFOC] "
            f"template={model.template_size}, search={model.template_size + 2 * model.search_radius}, "
            f"max_points={model.max_points}, point_chunk={model.point_chunk}, "
            f"detect_on={model.detect_on}"
        )
        return model
