#!/usr/bin/env bash

# Make Bash log commands and not silently ignore errors.
set -euxo pipefail

# Use a stable container name so cleanup targets only this service.
readonly CONTAINER_NAME=ib-gateway

# Stop the gateway container without masking the wrapper's exit status.
cleanup() {
  docker container stop "$CONTAINER_NAME" || true
}

# Stop the container after termination and before starting a replacement instance.
trap cleanup EXIT
cleanup

# Run the gateway.
docker container run \
  --env "TWS_USERID=$(cat "/etc/ib-gateway/ib-username")" \
  --env 'AUTO_RESTART_TIME=06:00 PM' \
  --env ALLOW_BLIND_TRADING=yes \
  --env BYPASS_WARNING=yes \
  --env EXISTING_SESSION_DETECTED_ACTION=primary \
  --env READ_ONLY_API=no \
  --env RELOGIN_AFTER_TWOFA_TIMEOUT=yes \
  --env TIME_ZONE=America/New_York \
  --env TRADING_MODE=live \
  --env TWOFA_TIMEOUT_ACTION=exit \
  --env TWS_ACCEPT_INCOMING=accept \
  --env TWS_PASSWORD_FILE=/etc/ib-gateway/ib-password \
  --env VNC_SERVER_PASSWORD=vnc_password \
  --mount "type=bind,src=/etc/ib-gateway/ib-password,dst=/etc/ib-gateway/ib-password,ro" \
  --publish 127.0.0.1:4001:4003 \
  --publish 127.0.0.1:5900:5900 \
  --name "$CONTAINER_NAME" \
  --rm \
  ghcr.io/gnzsnz/ib-gateway@sha256:3a2fe376a1bb8c77026e41246ec5655f766d58e33404a5df28ba31964198963d # :10.53.1a
