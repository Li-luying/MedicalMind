#!/usr/bin/env sh
set -eu

# Always load the checked-out application package.  The image also contains a
# wheel-installed copy in the virtualenv, and mixing the two copies would make
# their relative Milvus Lite database paths different.
export PYTHONPATH="/app${PYTHONPATH:+:${PYTHONPATH}}"

case "${KNOWLEDGE_AUTO_IMPORT:-true}" in
  1|true|TRUE|yes|YES|on|ON)
    echo "[MedicalMind] checking the bundled knowledge base..."
    python /app/scripts/ensure_knowledge_base.py
    ;;
  0|false|FALSE|no|NO|off|OFF)
    echo "[MedicalMind] knowledge auto-import disabled"
    ;;
  *)
    echo "[MedicalMind] KNOWLEDGE_AUTO_IMPORT must be a boolean" >&2
    exit 1
    ;;
esac

exec "$@"
