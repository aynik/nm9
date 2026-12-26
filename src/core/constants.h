/**
 * NM9 codec format, network, checkpoint, and container constants.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace nm {

// Audio stream and latent frame geometry.
constexpr int kSampleRate = 48000;
constexpr int kChannels = 2;
constexpr int kSamplesPerFrame = 1920; // 40 ms per latent frame at 48 kHz.
constexpr int kFramesPerDctBlock = 8;
constexpr int kLatentChannels = 64;
constexpr int kSamplesPerPair = kChannels;
constexpr int kPairsPerFrame = kSamplesPerFrame / 2; // 960 stereo pairs per frame.
constexpr int kFloatsPerFrame = kSamplesPerFrame * kChannels; // 3840 floats per frame.
constexpr int kMaxDurationSeconds = 24 * 3600;
constexpr uint64_t kMaxSamples = uint64_t(kSampleRate) * kMaxDurationSeconds;
constexpr uint64_t kMinBudgetSamples = kFramesPerDctBlock * kSamplesPerFrame; // 320 ms floor.

// Bitrate targets and packet grouping.
constexpr int kMinBitrateBps = 4000;
constexpr int kDefaultBitrateBps = 6000;
constexpr int kMaxBitrateBps = 8000;
constexpr int kLowBitrateBps = 4550;
constexpr int kMidBitrateBps = 6000;
constexpr int kHighBitrateBps = 7500;
constexpr int kFramesPerPacket = 40; // 1.6 s per BlockGroup.
constexpr int kPacketsPerCluster = 10;
constexpr int kMaxPacketsPerFile = 54000; // 24 hours at 1.6 s per packet.
constexpr int kMaxPacketBytes = 8192;
constexpr int kMinPacketBytes = 12;
constexpr size_t kMaxInputFileBytes = 256 * 1024 * 1024;
constexpr size_t kMaxCoverBytes = 32 * 1024 * 1024;

// Tiled inference windowing.
constexpr int kTileFrames = 160;
constexpr int kContextFrames = 9;
constexpr int kMaxTileFrames = 192;

// Packet quantizer and range coder parameters.
constexpr int kQuantStepScale = 10000;
constexpr int kMaxQuantSymbol = 63;
constexpr int kNumQuantSymbols = 127;
constexpr int kNumScaleIndices = 128;
constexpr uint32_t kRansProbBits = 14;
constexpr uint32_t kRansProbScale = 1u << kRansProbBits; // 16384
constexpr uint32_t kRansNormLower = 1u << 16;           // 65536
constexpr uint32_t kCrc32Poly = 0xedb88320u;
constexpr int kPacketHeaderBytes = 7; // step (2) + mode (1) + state (4), excluding CRC.
constexpr int kCrcBytes = 4;

// Encoder/decoder architecture dimensions.
constexpr int kEncoderInputWidth = 180; // 45 stereo pairs x 2 ticks x 2 channels.
constexpr int kEncoderFeatureDim = 128;
constexpr int kEncoderLookupTaps = 45;
constexpr int kEncoderLookupGridSize = 97;
constexpr int kEncoderLookupPairs = 64;
constexpr int kEncoderEdgeInputFloats = 176; // 88 outermost stereo pairs.
constexpr int kEncoderEdgeOutputFloats = 2816;
constexpr int kDecoderBaseDim = 2048;
constexpr int kDecoderFeatureDim = 128;
constexpr int kDecoderLookupHeads = 32;
constexpr int kDecoderLookupGridSize = 25;
constexpr int kDecoderBackEdgeInputFloats = 1280; // 1024 feature floats + 256 PCM floats.
constexpr int kDecoderBackEdgeOutputFloats = 192;
constexpr std::array<int, 4> kEncoderStrides = {4, 4, 6, 10};
constexpr std::array<int, 4> kDecoderStrides = {10, 6, 4, 4};
constexpr std::array<int, 4> kDecoderConvT1Taps = {20, 12, 8, 8};

// SafeTensors checkpoint metadata and pinned NM9 v2 identity.
constexpr char kModelName[] = "nm9-v2.safetensors";
constexpr char kModelUrl[] = "https://huggingface.co/maybepablo/nm9/resolve/"
                             "3105dc3ab570812689510132bb209b6f7c400381/nm9-v2.safetensors";
constexpr size_t kModelBytes = 119947022;
constexpr char kModelSha256[] =
    "247bdc982c0b14244f0c9268e8f09f89c409c3e360bc8bf7873d45d91d386b32";

// Legacy public aliases kept for tests and CMake/CLI brevity.
constexpr int Rate = kSampleRate;
constexpr int Hop = kSamplesPerFrame;
constexpr int Group = kFramesPerPacket;
constexpr int Tile = kTileFrames;
constexpr int Context = kContextFrames;

// Matroska / EBML identifiers for A_NM9_1 profile 1.
constexpr char kCodecId[] = "A_NM9_1";
constexpr uint32_t kCodecPrivateMagic = 0x4E4D3901u; // "NM9\x01"
constexpr int kCodecPrivateBytes = 20;
constexpr uint8_t kAudioTrackNumber = 1;
constexpr uint8_t kAudioTrackType = 2;
constexpr uint64_t kPacketDurationMs = 1600;
constexpr uint64_t kSeekPreRollNs = 360000000ULL;

namespace ebml {
constexpr uint32_t kHeader = 0x1A45DFA3u;
constexpr uint32_t kVersion = 0x4286u;
constexpr uint32_t kReadVersion = 0x42F7u;
constexpr uint32_t kMaxIdLength = 0x42F2u;
constexpr uint32_t kMaxSizeLength = 0x42F3u;
constexpr uint32_t kDocType = 0x4282u;
constexpr uint32_t kDocTypeVersion = 0x4287u;
constexpr uint32_t kDocTypeReadVersion = 0x4285u;

constexpr uint32_t kSegment = 0x18538067u;
constexpr uint32_t kSeekHead = 0x114D9B74u;
constexpr uint32_t kSeek = 0x4DBBu;
constexpr uint32_t kSeekId = 0x53ABu;
constexpr uint32_t kSeekPosition = 0x53ACu;

constexpr uint32_t kInfo = 0x1549A966u;
constexpr uint32_t kTimestampScale = 0x2AD7B1u;
constexpr uint32_t kDuration = 0x4489u;
constexpr uint32_t kMuxingApp = 0x4D80u;
constexpr uint32_t kWritingApp = 0x5741u;
constexpr uint32_t kTitle = 0x7BA9u;

constexpr uint32_t kTracks = 0x1654AE6Bu;
constexpr uint32_t kTrackEntry = 0xAEu;
constexpr uint32_t kTrackNumber = 0xD7u;
constexpr uint32_t kTrackUid = 0x73C5u;
constexpr uint32_t kTrackType = 0x83u;
constexpr uint32_t kFlagLacing = 0x9Cu;
constexpr uint32_t kLanguage = 0x22B59Cu;
constexpr uint32_t kCodecIdElem = 0x86u;
constexpr uint32_t kCodecPrivate = 0x63A2u;
constexpr uint32_t kSeekPreRoll = 0x56BBu;
constexpr uint32_t kAudio = 0xE1u;
constexpr uint32_t kSamplingFrequency = 0xB5u;
constexpr uint32_t kChannels = 0x9Fu;

constexpr uint32_t kTags = 0x1254C367u;
constexpr uint32_t kTag = 0x7373u;
constexpr uint32_t kTargets = 0x63C0u;
constexpr uint32_t kTargetTypeValue = 0x68CAu;
constexpr uint32_t kSimpleTag = 0x67C8u;
constexpr uint32_t kTagName = 0x45A3u;
constexpr uint32_t kTagString = 0x4487u;

constexpr uint32_t kAttachments = 0x1941A469u;
constexpr uint32_t kAttachedFile = 0x61A7u;
constexpr uint32_t kFileName = 0x466Eu;
constexpr uint32_t kFileMimeType = 0x4660u;
constexpr uint32_t kFileUid = 0x46AEu;
constexpr uint32_t kFileData = 0x465Cu;

constexpr uint32_t kCluster = 0x1F43B675u;
constexpr uint32_t kClusterTimestamp = 0xE7u;
constexpr uint32_t kBlockGroup = 0xA0u;
constexpr uint32_t kBlock = 0xA1u;
constexpr uint32_t kSimpleBlock = 0xA3u;
constexpr uint32_t kBlockDuration = 0x9Bu;

constexpr uint32_t kCues = 0x1C53BB6Bu;
constexpr uint32_t kCuePoint = 0xBBu;
constexpr uint32_t kCueTime = 0xB3u;
constexpr uint32_t kCueTrackPositions = 0xB7u;
constexpr uint32_t kCueTrack = 0xF7u;
constexpr uint32_t kCueClusterPosition = 0xF1u;
} // namespace ebml

} // namespace nm
