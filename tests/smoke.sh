#!/bin/sh
# Exercise the installed FFmpeg tools using synthetic audio and artwork.
set -eu
bin=${1:-build/nm9}
export NM9_MODEL=${2:-models/nm9-v1.safetensors}
dir=$(mktemp -d "${TMPDIR:-/tmp}/nm9.XXXXXXXX")
trap 'rm -rf "$dir"' EXIT
src="$dir/input song.flac"
track="$dir/song.mka"
title='Printemps — 春'
ffmpeg -v error -f lavfi -i 'sine=frequency=880:sample_rate=44100:duration=1.25' \
  -f lavfi -i 'color=c=blue:s=32x32:d=0.04' -map 0:a -map 1:v \
  -metadata "title=$title" -metadata artist=Tester -metadata track=3 \
  -c:a flac -c:v png -disposition:v attached_pic "$src"
# Encoding prints one summary on stdout. All tags stay in the file for --info.
"$bin" -e "$src" "$track" > "$dir/summary"
test "$(wc -l < "$dir/summary")" -eq 1
grep -Eq ' \(44100Hz 1ch 00:01\) → .* \((Metal|CUDA|CPU-[1-9][0-9]*) NM9 6\.00kbps\)$' "$dir/summary"
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$bin" --cpu --quality low -e "$src" "$dir/cpu.mka" > "$dir/cpu-summary"
test "$(cat "$dir/cpu-summary")" = "$src (44100Hz 1ch 00:01) → $dir/cpu.mka (CPU-1 NM9 4.55kbps)"
# Decoding reports the device and the file's bitrate on the input line.
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$bin" --cpu -d "$dir/cpu.mka" "$dir/out.wav" > "$dir/decode-summary"
test "$(cat "$dir/decode-summary")" = "$dir/cpu.mka (CPU-1 NM9 4.55kbps 2ch 00:01) → $dir/out.wav (WAV 48000Hz)"
"$bin" --info "$track" > "$dir/info"
grep -q '60000 samples' "$dir/info"
grep -q '6000 bits/s target' "$dir/info"
grep -q "TITLE = $title" "$dir/info"
grep -q 'ARTIST = Tester' "$dir/info"
grep -q 'Cover .*image/png' "$dir/info"
if "$bin" -q -e "$src" "$track" 2>/dev/null; then exit 1; fi
if "$bin" --cpu --gpu -d "$track" "$dir/no.wav" 2>/dev/null; then exit 1; fi
if "$bin" -e --model "$src" "$src" "$dir/no.mka" 2>/dev/null; then exit 1; fi
test ! -f "$dir/no.mka"
if command -v mkvpropedit >/dev/null; then
  mkvpropedit "$track" --edit info --set title=Edited >/dev/null
  title=Edited
fi
"$bin" -d "$track" "$dir/out.flac" > "$dir/flac-summary"
test "$(wc -l < "$dir/flac-summary")" -eq 1
grep -Eq ' \((Metal|CUDA|CPU-[1-9][0-9]*) NM9 6\.00kbps 2ch 00:01\) → .* \(FLAC 48000Hz\)$' "$dir/flac-summary"
ffprobe -v error -show_entries stream=sample_rate,channels,duration_ts:format_tags=title \
  -of default=noprint_wrappers=1 "$dir/out.flac" > "$dir/decoded"
grep -q '^sample_rate=48000$' "$dir/decoded"
grep -q '^channels=2$' "$dir/decoded"
grep -q '^duration_ts=60000$' "$dir/decoded"
grep -iq "^TAG:title=$title$" "$dir/decoded"
cover_hash() {
  ffmpeg -v error -i "$1" -map 0:v -c copy -f hash -hash sha256 -
}
original=$(cover_hash "$src")
test -n "$original"
test "$original" = "$(cover_hash "$dir/out.flac")"
test -z "$(find "$dir" -name '.nm9-*' -print)"
