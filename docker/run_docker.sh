#!/bin/bash
COMPOSE_FILE="docker/docker-compose.yml"

# Set user environment variables
export USER_UID=$(id -u)
export USER_GID=$(id -g)
export USERNAME=$(id -un)

docker compose -f $COMPOSE_FILE up -d --remove-orphans
docker compose -f $COMPOSE_FILE exec gsplat bash
