import os

# Tests are small and run on CPU by design.
os.environ.setdefault("MOTIONID_ALLOW_CPU", "1")
