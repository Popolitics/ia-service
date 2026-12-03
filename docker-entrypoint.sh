#!/bin/sh
set -e

echo "==> Exécution des migrations Django versionnées..."
python manage.py migrate --noinput

echo "==> Démarrage de ia-service..."
exec "$@"
