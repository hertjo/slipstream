"""The README animation on the Splinx app's timeline, to scrub and play there.

In the app: Window > Script (the Inspector's Script tab), open this file, Run (Cmd-Return). It records all
473 frames into a document named "hero" in under a minute; then press Play on the Timeline strip.

The same over the app's control port (an app started with `open -a Splinx --args --control 7980`):
engine.execute script.open {path}, then script.run, poll script.status until `state` is finished, then
script.timeline.play {on: true}.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figures  # noqa: E402

figures.hero_anim().preview()
