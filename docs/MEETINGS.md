# Using your clone in meetings

```bash
antitype-meet
```

## Every meeting

1. Join the meeting as usual.
2. Run `antitype-meet` in Terminal and wait for **Clone is ready** (about 20 seconds).
3. In the meeting's audio and video settings choose:

   | Setting | Choose |
   |---|---|
   | Microphone | **BlackHole 2ch** |
   | Speaker | **BlackHole 16ch** |
   | Camera | **OBS Virtual Camera** |

4. Unmute. You hear both sides through your Mac's normal speakers.
5. Press **Ctrl+C** to stop. Then set your microphone, speaker and camera back to normal.

The two BlackHole devices must be this way round. Swapped, nobody hears the clone.

The clone introduces itself as an AI and says the call may be transcribed. Get people's agreement before you use it, and check the rules on recording and AI where they are.

## Options

All optional, and they can be combined.

| Option | What it does |
|---|---|
| `--with Sam` | Greets Sam by name |
| `--monica` | Looks people up in Monica: name, job, company, last contact |
| `--monica-full` | Also descriptions, relationships, notes, activities and calls. The clone may say these aloud |
| `"Weekly sync"` | Part of the meeting title. Only needed if Fireflies is in several meetings at once |
| `--no-fireflies` | Does not use the live Fireflies transcript |
| `--minutes 30` | Stops after 30 minutes (default 60) |
| `--no-obs` | Does not open OBS |
| `--verbose` | Shows detailed logs |

Example: `antitype-meet --with Sam --monica --minutes 30`

## Which apps work

Any app that lets you choose a microphone, speaker and camera should work with the same settings.

| App | Status | Where the settings are |
|---|---|---|
| Teams in Chrome | Used in a real call | More > Settings > Device settings |
| Teams app | Not tested yet | More > Settings > Device settings |
| Zoom app | Not tested yet | Arrows beside the microphone and camera buttons |
| Google Meet in Chrome | Not tested yet | More options > Settings > Audio and Video |

- Use Chrome for browser meetings. Other browsers may not let you choose a speaker.
- Allow Chrome or the app to use the microphone and camera if macOS asks.
- If the voice sounds clipped, turn off the app's noise suppression.
- Fireflies only helps if its notetaker has joined the meeting. The clone works without it.

## One-time setup

1. Install OBS and the audio devices, then restart the Mac:

   ```bash
   brew install --cask obs
   brew install blackhole-2ch blackhole-16ch
   ```

2. In OBS, make a scene collection called `Antitype` with one browser source, 1920 x 1080, set to `http://127.0.0.1:8787/stage?k=<token>&fullscreen=1&hud=0`. Set the same token as `ANTITYPE_WEB_TOKEN` in `.env`. Mute the source.
3. Start the virtual camera once in OBS and allow its camera extension in System Settings.
4. In `.env`, set `ANTITYPE_OWNER_NAME`. Add the Fireflies and Monica values if you use them.
5. Install the command from the repo folder. If the repo is not in `~/Documents/GitHub.nosync/antitype`, also set `ANTITYPE_REPO` in your shell profile.

   ```bash
   install -m 755 scripts/antitype-meet ~/.local/bin/antitype-meet
   ```

## Safety

- **Approval:** the command only starts code you have approved. After any change to the code or installed libraries it shows what changed and waits for you to type `approve`. Uncommitted changes stop it completely. The installed copy does not update itself: repeat step 5 if `scripts/antitype-meet` changes.
- **No access to your Mac:** in meetings the clone cannot click, type or see your screen.
- **Watchdog:** it blocks unexpected programs and warns about unexpected internet lookups. Alerts are kept in `~/Library/Logs/Antitype/security.log`. It cannot see inside native libraries, so treat it as an alarm, not a complete barrier.

## Troubleshooting

| Problem | Try |
|---|---|
| Nobody hears the clone | Microphone must be BlackHole **2ch**, and you must be unmuted |
| The clone does not answer | Speaker must be BlackHole **16ch**. Pause for a second or two after speaking |
| Echo | Close any `127.0.0.1:8787/stage` tab in your browser |
| No camera | Open OBS, choose the `Antitype` scene collection and start the virtual camera |
| Picture freezes for a few seconds | Normal when Anam ends a session; the clone reconnects by itself |
| Avatar does not come back | Check your remaining Anam minutes |
| "Could not bind web server" | Another copy is running. Stop it with Ctrl+C in its window |
