"""
Automatic gait event detection methods for PysioViz-Gait.

Qt-free: methods read an Xsens recording and return detected IC / TC events (and stance phases),
which the gait tool stores as read-only method layers next to the manual annotations.
"""

from typing import Dict, List

from pysioviz.gait_methods.base import (
    INITIAL_CONTACT,
    TERMINAL_CONTACT,
    DetectedEvent,
    GaitMethod,
    MethodResult,
    ParamSpec,
    StancePhase,
)
from pysioviz.gait_methods.cnn import CnnEventsMethod
from pysioviz.gait_methods.gaitmap_methods import HerzerEventsMethod, RamppEventsMethod, ZuptStanceMethod
from pysioviz.gait_methods.desailly import DesaillyHpaMethod
from pysioviz.gait_methods.foot_pelvis import FootPelvisDistanceMethod
from pysioviz.gait_methods.leg_separation import LegSeparationMethod
from pysioviz.gait_methods.mpdtw import MpDtwMethod
from pysioviz.gait_methods.shank_gyro import ShankGyroMethod
from pysioviz.gait_methods.tvs_tcn import TvsTcnMethod
from pysioviz.gait_methods.xsens_data import XsensGaitData, find_mvn_file

METHODS: List[GaitMethod] = [
    FootPelvisDistanceMethod(),
    DesaillyHpaMethod(),
    ShankGyroMethod(),
    LegSeparationMethod(),
    ZuptStanceMethod(),
    HerzerEventsMethod(),
    RamppEventsMethod(),
    MpDtwMethod(),
    CnnEventsMethod(),
    TvsTcnMethod(),
]
METHODS_BY_KEY: Dict[str, GaitMethod] = {m.key: m for m in METHODS}

__all__ = [
    'INITIAL_CONTACT', 'TERMINAL_CONTACT', 'DetectedEvent', 'GaitMethod', 'MethodResult', 'ParamSpec',
    'StancePhase', 'XsensGaitData', 'find_mvn_file', 'METHODS', 'METHODS_BY_KEY',
]
