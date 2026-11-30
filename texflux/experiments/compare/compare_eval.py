"""stream_eval.py (unchanged, hash-locked) with the extra transports of eptp/transports_ext.py installed, so that
scheme 'ogwm' / 'ogwmc' (DGAF-VSR's OGWM) can be used in --configs. Same arguments and output as stream_eval.py."""
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'eptp')); sys.path.insert(0, str(R / 'experiments' / 'benchmark'))
import transports_ext  # noqa: E402

transports_ext.install()
import stream_eval  # noqa: E402

if __name__ == '__main__':
    stream_eval.main()
