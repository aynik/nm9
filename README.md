# NM9

NM9 is a command-line audio codec for **48 kHz stereo music at 4–8 kbps**. At the default setting, four minutes of music take about 180 kB plus tags, artwork and container overhead.

## Install

Download the archive for your operating system and processor from [Releases](https://github.com/aynik/nm9/releases). Extract it and put `nm9` on your PATH, or run it directly from the extracted folder.

**FFmpeg is required.** Install [FFmpeg](https://ffmpeg.org/download.html) with both `ffmpeg` and `ffprobe` on your PATH. On macOS use `brew install ffmpeg`. On Debian or Ubuntu use `sudo apt install ffmpeg curl`. On Windows, add FFmpeg's `bin` directory to PATH.

The first encode or decode uses `curl` to download 101 MB of codec data from Hugging Face. NM9 verifies the checksum and caches the data for offline use. Your audio stays on your computer.

## Use

```sh
nm9 -e song.flac song.mka
nm9 -e --quality high song.flac high.mka
nm9 --info song.mka
nm9 -d song.mka playback.wav
nm9 -d song.mka playback.flac
```

NM9 reads the first audio stream, converts it to 48 kHz stereo and writes a Matroska audio file. The `A_NM9` track needs an NM9 decoder. Choose 32-bit float WAV for playback samples or 24-bit FLAC to carry over tags and artwork.

| Quality | Combined stereo target |
| --- | ---: |
| `low` | 4.55 kbps |
| `mid` (default) | 6.00 kbps |
| `high` | 7.50 kbps |

Use `--bps` for a custom target from 4000 to 8000 bits per second. The target covers the audio packets. Use `--info` to inspect the actual bitrate, sample count and metadata.

NM9 automatically tries GPU acceleration and falls back to CPU. macOS builds support Metal. The Linux x64 archive includes a CUDA plugin. Keep `libnm9_cuda.so` next to `nm9` and install CUDA 12 with cuBLAS to enable it. Windows builds use the CPU. The label `CPU-6` means up to six inference threads.

| Option | Effect |
| --- | --- |
| `--gpu` | Require GPU acceleration |
| `--cpu` | Force CPU inference |
| `-f` | Replace the output after successful completion |
| `-q` | Suppress normal output and progress |
| `--help` | Show all options |

## Build from source

Use CMake 3.21+ and a C++17 compiler. On macOS install the Xcode command-line tools. On Linux install the OpenSSL development headers. OpenBLAS is optional for faster CPU inference. On Windows use Visual Studio 2022 or newer with the C++ desktop tools.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

Run `./build/nm9` on macOS or Linux, or `.\\build\\Release\\nm9.exe` with the Visual Studio generator. See [format and build notes](FORMAT.md) for CUDA configuration, integration tests and file layout.

## Releases

The [Version Bump and Release](https://github.com/aynik/nm9/actions/workflows/version.yml) workflow runs from `main`. Choose `current` to release the version in `VERSION`, or `patch`, `minor` or `major` to increment it. All six builds must pass before the workflow pushes the version tag and publishes archives with SHA-256 checksums.

## License

[MIT](LICENSE). See [third-party notices](notices/).
