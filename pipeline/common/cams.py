"""Active camera configuration (4-camera HW3 Model Y or 6-camera HW4)."""
import os

CAMS_6 = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
CAMS_4 = ["front", "back", "left_repeater", "right_repeater"]
CAMS = CAMS_6 if os.environ.get("RS_CAMS") == "6" else CAMS_4
NC = len(CAMS)
