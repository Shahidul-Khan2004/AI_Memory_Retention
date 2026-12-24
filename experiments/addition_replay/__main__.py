"""Allow running ``python -m experiments.addition_replay`` directly."""

from .demo import main

if __name__ == "__main__":
    raise SystemExit(main())
