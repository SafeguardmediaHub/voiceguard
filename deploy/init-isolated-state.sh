#!/bin/sh
# Prepare the shared state subtree before the worker mounts only that subtree.
set -eu

if [ -L /data/state ]; then
    echo "Shared state must not be a symlink" >&2
    exit 1
fi
if [ -d /data/state ] && [ -n "$(find /data/state -type l -print -quit)" ]; then
    echo "Shared state contains a symlink" >&2
    exit 1
fi

legacy_present=0
for item in jobs.db evaluations.db jobs_input evaluations governance; do
    if [ -e "/data/$item" ]; then
        legacy_present=1
        if [ ! -e "/data/state/$item" ]; then
            echo "Legacy /data/$item requires the documented offline state migration" >&2
            exit 1
        fi
    fi
done
if [ "$legacy_present" -eq 1 ] && [ ! -f /data/state/.migration_complete ]; then
    echo "Legacy state is present but the offline migration has not completed" >&2
    exit 1
fi

mkdir -p /data/state/jobs_input /data/state/evaluations \
         /data/state/governance
chown -R 10001:10001 /data/state
chmod -R u+rwX,g+rwX,o-rwx /data/state
find /data/state -type d -exec chmod g+s {} +
