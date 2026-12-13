# -*- coding: utf-8 -*-
"""模块 4：端到端系统集成、鲁棒性校验、可视化展示与离线评测。"""

from .arm_wrapper import ArmActionResult, MockArmController, RealArmController
from .hdr import (
    ExposureStats,
    assess_exposure,
    capture_hardware_hdr_frame,
    probe_exposure_support,
    software_hdr_enhance,
    temporal_denoise,
)
from .pipeline import GraspPipeline, PipelineResult, load_integration_config
from .stereo_matcher import StereoMatchResult, match_stereo_candidates

__all__ = [
    "ArmActionResult",
    "ExposureStats",
    "GraspPipeline",
    "MockArmController",
    "PipelineResult",
    "RealArmController",
    "StereoMatchResult",
    "assess_exposure",
    "capture_hardware_hdr_frame",
    "load_integration_config",
    "match_stereo_candidates",
    "probe_exposure_support",
    "software_hdr_enhance",
    "temporal_denoise",
]
