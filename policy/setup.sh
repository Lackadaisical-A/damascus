#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
root="$HOME/.local/share/damascus"
mkdir -p "$root"
cd "$root"
if [ ! -x bin/uv ]; then
  curl -fsSL --retry 3 https://astral.sh/uv/0.10.9/install.sh | UV_UNMANAGED_INSTALL="$root/bin" sh
fi
rev=72281736672a555e9c9834eb15c225e2f1baaf93
if [ ! -d ip/.git ]; then git clone --filter=blob:none https://github.com/vv19/instant_policy.git ip; fi
git -C ip checkout --detach "$rev"
export UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5
bin/uv venv --allow-existing --python 3.10.15 env
bin/uv pip install --python env/bin/python --index https://download.pytorch.org/whl/cu118 --index-strategy unsafe-best-match --find-links https://data.pyg.org/whl/torch-2.2.0+cu118.html -r "$here/requirements.txt" -c "$here/requirements.lock"
mkdir -p ip/checkpoints
file=ip/checkpoints/model.pt
hash=119fa871091c7082b98d8a795dd80eca38295c4b7ab454e1f88549194bd4a4a5
if [ ! -f "$file" ] || ! echo "$hash  $file" | sha256sum -c -; then
  env/bin/gdown 'https://drive.google.com/uc?id=1TM_zU1pVOqPuWZL3E9knNp4w-p7EBwwt' -O "$file.part" --quiet
  echo "$hash  $file.part" | sha256sum -c -
  mv "$file.part" "$file"
fi
exec env/bin/python "$here/worker.py" --check
