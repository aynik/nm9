#!/bin/sh
# Run from a fresh install with a local substitute for the network transfer.
set -eu
dir=$(mktemp -d "${TMPDIR:-/tmp}/nm9-cache.XXXXXXXX")
trap 'rm -rf "$dir"' EXIT
mkdir -p "$dir/bin"
cp "$1" "$dir/bin/nm9"
export FIXTURE=$2
export HOME="$dir" XDG_CACHE_HOME="$dir/cache with spaces" PATH="$dir/bin:$PATH"
unset NM9_MODEL
cd "$dir"
cache="$XDG_CACHE_HOME/nm9/nm9-v1.safetensors"
cat > bin/curl <<'STUB'
#!/bin/sh
set -eu
echo curl >> "$HOME/requests"
while [ "$1" != --output ]; do shift; done
out=$2
case "$3" in
  https://huggingface.co/maybepablo/nm9/resolve/*/nm9-v1.safetensors) ;;
  *) exit 8 ;;
esac
case "$TRANSFER" in
  partial) echo incomplete > "$out"; exit 18 ;;
  corrupt) dd if=/dev/zero of="$out" bs=1 count=1 seek=101392799 2>/dev/null ;;
  valid) cp "$FIXTURE" "$out" ;;
  *) exit 1 ;;
esac
STUB
chmod +x bin/curl
ffmpeg -nostdin -v error -f lavfi -i 'sine=duration=0.32' -ar 48000 -ac 2 input.wav
encode() { nm9 --cpu -q -e input.wav "$1"; }
export TRANSFER=partial
if encode partial.mka 2>error; then exit 1; fi
grep -q 'download failed' error
test ! -e "$cache" && test ! -e partial.mka
export TRANSFER=corrupt
if encode corrupt.mka 2>error; then exit 1; fi
grep -q 'SHA-256' error
test ! -e "$cache" && test ! -e corrupt.mka
test -z "$(find "$dir" -name '.nm9-*' -print)"
rm requests

export TRANSFER=valid
encode first.mka &
pid=$!
encode second.mka
wait "$pid"
test "$(cat requests)" = curl
cmp "$cache" "$FIXTURE"
cmp first.mka second.mka
rm requests

export TRANSFER=offline
nm9 --cpu -q -d first.mka playback.wav
mv "$cache" local.safetensors
nm9 -q --info first.mka
nm9 --cpu -q --model local.safetensors -d first.mka explicit.wav
cmp playback.wav explicit.wav
if NM9_MODEL=missing nm9 --cpu -q -e input.wav missing.mka 2>error; then exit 1; fi
test ! -e requests
test ! -e "$cache"

# A damaged managed copy is replaced only after successful verification.
echo broken > "$cache"
if encode offline.mka 2>error; then exit 1; fi
test "$(cat "$cache")" = broken
export TRANSFER=valid
nm9 --cpu -q -d first.mka repaired.wav
cmp "$cache" "$FIXTURE"
cmp playback.wav repaired.wav
