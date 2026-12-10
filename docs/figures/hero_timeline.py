"""The README animation on the Splinx app's timeline, to scrub and play there.

In the app: Window > Script, open this file, Run (Cmd-Return); the Timeline strip then plays it.
From a shell, against an app started with a control port:

    open -a Splinx --args --control 7980
    SPLINX_PORT=7980 SPLINX_LIVE=1 PYTHONPATH=<splinx>/clients/python python docs/figures/hero_timeline.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figures  # noqa: E402

figures.hero_anim().preview()
