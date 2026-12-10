#!/bin/sh
# Run the NeMo Agent Toolkit CLI with its usage telemetry switched off.
export NAT_TELEMETRY_ENABLED=0 NAT_TELEMETRY_ENDPOINT=""
cd "$(dirname "$0")/.." && exec .venv-nat/bin/nat "$@"
