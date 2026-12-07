#!/bin/bash
set -e

export APP_VERSION=$(git describe --tags --abbrev=0)

echo "Deploying ${APP_VERSION}"

docker compose down
docker compose up --build -d

docker compose ps