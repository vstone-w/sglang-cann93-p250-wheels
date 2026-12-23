#!/usr/bin/env bash
set -eo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# A plain docker exec shell may not have the CANN or driver paths.
if [[ -z "${ASCEND_HOME_PATH:-}" && -r /usr/local/Ascend/cann/set_env.sh ]]; then
    source /usr/local/Ascend/cann/set_env.sh
fi
driver=/usr/local/Ascend/driver/lib64
if [[ -d "$driver" ]]; then
    export LD_LIBRARY_PATH="$driver/driver:$driver/common:$driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export TORCH_USE_RTLD_GLOBAL=1
exec "${PYTHON:-python3}" "$here/install.py" "$@"
