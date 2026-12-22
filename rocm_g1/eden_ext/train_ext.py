"""Run the eden CLI with the terrain extension registered.

    python rocm_g1/eden_ext/train_ext.py train --task velocity_tracking_terrain ...   (same arguments as `eden`)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import terrain_ext  # noqa: F401,E402  (registers the terms)
from eden.__main__ import main  # noqa: E402

sys.exit(main())
