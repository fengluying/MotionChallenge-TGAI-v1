"""Run the frozen MotionChallenge protocol with TGAI-v1."""

from pathlib import Path

from motion_challenge.runtime.mjwarp_entrypoint import main

if __name__ == "__main__":
    main(adapter_root=Path(__file__).resolve().parent)
