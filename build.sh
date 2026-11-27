#!/bin/bash

VERSION=$(git describe --tags --abbrev=0)

echo "Building version $VERSION"

docker build \
    --build-arg APP_VERSION=$VERSION \
    -t dermascanair:$VERSION \
    -t dermascanair:latest .