# vodscrub

**Find and remove copyrighted music from your stream VODs before you upload, without losing your voice.**

Streamers get Content ID claims and DMCA mutes from music they didn't even pick: in-game radio, a
song playing in the background, a cutscene. YouTube only tells you *after* you upload, and only rights
holders can check videos against Content ID. vodscrub runs on your own machine before you upload:

```
$ vodscrub clean "GTA 6 stream.mov"
  scanned 78.4 min of audio in 41s
Found 29 music segment(s), 9:25 of 1:18:25 total:

   1.    0:00 -    0:18  (0:18)  confidence 0.69  [Music, New-age music, Background music]
   2.   11:11 -   12:04  (0:53)  confidence 0.71  [Music, Rapping, Hip hop music]
   3.   31:03 -   31:44  (0:41)  confidence 0.78  [Music, Rock and roll, Pop music]
  ...
Writing GTA 6 stream.clean.mp4 (mode: mute) ...
Check pass 2: re-scanning the cleaned file ...
  nothing new; output is clean
Done: GTA 6 stream.clean.mp4
```

- **Fast.** About 100x realtime on a laptop CPU: a 1-hour VOD scans in under a minute.
- **Video untouched.** The video stream is copied bit-for-bit; only the audio is rewritten.
- **Keeps your voice.** `--mode separate` removes the music but keeps your commentary, using
  [Demucs](https://github.com/facebookresearch/demucs) source separation.
- **Labels the music** (hip hop, rock, background score...) so you can tell a licensed radio song from
  the game's own soundtrack.
- **Checks its own work.** After cleaning it re-scans the result and widens segments if a loud song
  was hiding quieter music next to it.
- **Local and private.** Nothing is uploaded anywhere.

## Install

Needs Python 3.10+ and [FFmpeg](https://ffmpeg.org/download.html) (`brew install ffmpeg`,
`sudo apt install ffmpeg`, or `winget install ffmpeg`).

```bash
pip install "vodscrub[separate] @ git+https://github.com/octonawish-akcodes/vodscrub"
```

Leave out `[separate]` if you only need mute/duck (it skips the Demucs download).
On first run vodscrub downloads the music detector (~330 MB, checksum-verified) to `~/.cache/vodscrub`.

## Usage

```bash
vodscrub scan  stream.mov                    # list music timestamps, writes stream.music.json
vodscrub clean stream.mov                    # writes stream.clean.mp4 with the music muted
vodscrub clean stream.mov --mode duck        # turn music down to 15% instead of silencing it
vodscrub clean stream.mov --mode separate    # remove the music, keep your voice
vodscrub tracks stream.mov                   # show the audio tracks in a recording
```

Want control over what gets cut? Run `scan`, edit `stream.music.json` (delete segments you want to
keep, change times), then `vodscrub clean stream.mov --segments stream.music.json`.

### Modes

| Mode | During music | Speed | Use when |
|---|---|---|---|
| `mute` (default) | silence | instant | safest; same as YouTube's "Mute song" |
| `duck` | music at 15% (`--duck-gain`) | instant | keep game atmosphere, still lowers match risk |
| `separate` | your voice only | ~15 s per minute of music on a laptop | you talk over the music a lot |

### Best results: record game and mic on separate tracks

If your recording has your mic on its own audio track, vodscrub can remove music from the game
track and leave your voice perfectly untouched:

```bash
vodscrub tracks stream.mkv
#   track 0: aac, 2 ch  "Game"
#   track 1: aac, 1 ch  "Mic"
vodscrub clean stream.mkv --track 0 --mix-tracks 1
```

In OBS: **Settings → Output → Output Mode: Advanced → Recording**, tick audio tracks 1 and 2.
Then **Edit → Advanced Audio Properties**: game/desktop audio on track 1 only, mic on track 2 only.

## How it works

1. FFmpeg streams the audio out of the video in 60-second chunks (constant memory, any length).
2. [PANNs CNN14](https://github.com/qiuqiangkong/audioset_tagging_cnn), a sound event detection model
   trained on Google's AudioSet, scores every 10 ms for 527 sound classes. vodscrub combines the music,
   singing and genre classes into one music probability. Instrument classes are left out on purpose,
   because gunshots and bells in games trigger them.
3. The probability curve is smoothed and cut with hysteresis thresholds; close segments are merged,
   short blips dropped, and edges padded.
4. FFmpeg rewrites the audio with per-segment volume envelopes (short fades, no clicks) and copies the
   video. In `separate` mode each segment goes through Demucs and only the vocal stem is kept.
5. The cleaned file is scanned again; anything newly exposed is added and the file is re-rendered.

## Limitations

- vodscrub is not affiliated with YouTube, Twitch or any rights holder and **cannot guarantee** a video
  will not be claimed. It removes music it can hear; Content ID matching is a black box.
- It detects *all* music, including a game's original score. Use the labels and `--segments` to keep
  what you know is safe.
- `separate` keeps the vocal stem, so a song's *singer or rapper* can survive it. For songs with vocals
  use `mute`, or record your mic on its own track (above).
- Quiet music under loud speech can slip below the threshold; lower `--threshold` (e.g. 0.35) to be stricter.

## Development

```bash
git clone https://github.com/octonawish-akcodes/vodscrub && cd vodscrub
python -m venv .venv && source .venv/bin/activate
pip install -e ".[separate,dev]"
pytest
```

The tests use FFmpeg-generated tones and don't need the model.

## Roadmap

- [ ] Identify songs by name (AcoustID / Chromaprint) and flag the ones known to be claimed
- [ ] Pull VODs straight from Twitch / YouTube Live
- [ ] Batch mode for a folder of recordings
- [ ] OBS plugin: warn live when music has been playing for N seconds

## Credits and license

MIT, see [LICENSE](LICENSE). Music detection uses a re-implementation of PANNs CNN14 by Qiuqiang Kong
et al. (MIT) with the authors' pretrained weights; voice separation uses Demucs by Meta AI (MIT);
AudioSet labels are CC BY 4.0. Details in [NOTICE](NOTICE).
