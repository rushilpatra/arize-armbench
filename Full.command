#!/bin/zsh
# Run development and held-out policies after a verified smoke test.
set -eu
cd "${0:A:h}"
export CAP_USD=${CAP_USD:-60}
exec ./Smoke.command --full
