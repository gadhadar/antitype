"""Carry sound between a clone session and a meeting app through virtual audio devices.

Meeting app speaker -> `hear` device -> clone, and clone voice -> `speak` device -> meeting app
microphone. Both sides are also played on the default speakers so the user can listen in.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import threading

from livekit import api, rtc
import numpy as np
import sounddevice as sd

from antitype.config import load_config, resolve_env

logger = logging.getLogger("antitype.audio_bridge")

_RATE = 48000
_FRAME = 480
_AVATAR = "anam-avatar-agent"


def _device(name: str, kind: str) -> int:
    for idx, dev in enumerate(sd.query_devices()):
        if name.lower() in dev["name"].lower() and dev[f"max_{kind}_channels"] > 0:
            return idx
    raise RuntimeError(f"Audio {kind} device {name!r} not found")


def loudest_channel(data: bytes, channels: int) -> bytes:
    """Mono PCM16 from the loudest channel; apps differ in which channels of a wide device they use."""
    frames = np.frombuffer(data, dtype=np.int16).reshape(-1, channels)
    return frames[:, int(np.abs(frames.astype(np.int32)).max(axis=0).argmax())].tobytes()


class _Player:
    """Mono PCM16 playback that drops old audio rather than building up delay."""

    def __init__(self, device: int | None) -> None:
        self._buf = bytearray()
        self._lock = threading.Lock()
        self._stream = sd.RawOutputStream(
            samplerate=_RATE, blocksize=_FRAME, device=device, channels=2, dtype="int16", callback=self._fill
        )
        self._stream.start()

    def write(self, pcm: bytes) -> None:
        with self._lock:
            self._buf += pcm
            if len(self._buf) > _RATE:  # half a second
                del self._buf[: len(self._buf) - _RATE // 2]

    def _fill(self, out, frames, _time, _status) -> None:
        need = frames * 2
        with self._lock:
            chunk = bytes(self._buf[:need])
            del self._buf[:need]
        mono = np.frombuffer(chunk.ljust(need, b"\0"), dtype=np.int16)
        out[:] = np.repeat(mono, 2).tobytes()

    def close(self) -> None:
        self._stream.close()


async def _run_once(
    creds: tuple[str, str, str], room_prefix: str, hear: int, speak: _Player, listen: tuple[_Player, _Player] | None
) -> None:
    url, key, secret = creds
    async with api.LiveKitAPI(url, key, secret) as lk:
        for room_info in (await lk.room.list_rooms(api.ListRoomsRequest())).rooms:
            if not room_info.name.startswith(room_prefix):
                continue
            people = await lk.room.list_participants(api.ListParticipantsRequest(room=room_info.name))
            if any(p.identity == _AVATAR for p in people.participants):
                break
        else:
            return

    loop = asyncio.get_running_loop()
    ended = asyncio.Event()
    room = rtc.Room()
    tasks: set[asyncio.Task[None]] = set()

    async def _play(track: rtc.Track) -> None:
        logger.info("Clone voice connected")
        async for ev in rtc.AudioStream(track, sample_rate=_RATE, num_channels=1):
            pcm = bytes(ev.frame.data)
            speak.write(pcm)
            if listen is not None:
                listen[0].write(pcm)

    @room.on("track_subscribed")
    def _on_track(track, _pub, participant) -> None:
        if participant.identity == _AVATAR and track.kind == rtc.TrackKind.KIND_AUDIO:
            task = asyncio.create_task(_play(track))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    @room.on("participant_disconnected")
    def _on_left(participant) -> None:
        # The avatar may drop and come back; only the clone itself leaving ends the call.
        if participant.identity.startswith("agent-"):
            ended.set()

    @room.on("disconnected")
    def _on_disconnected(*_args) -> None:
        ended.set()

    token = (
        api.AccessToken(key, secret)
        .with_identity("phone-bridge")
        .with_name("Meeting audio")
        .with_grants(api.VideoGrants(room_join=True, room=room_info.name))
        .to_jwt()
    )
    await room.connect(url, token)
    source = rtc.AudioSource(_RATE, 1)
    track = rtc.LocalAudioTrack.create_audio_track("meeting", source)
    await room.local_participant.publish_track(
        track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )
    frames: asyncio.Queue[bytes] = asyncio.Queue(maxsize=50)
    peak = 0

    def _push(pcm: bytes) -> None:
        if frames.full():
            frames.get_nowait()
        frames.put_nowait(pcm)

    channels = int(sd.query_devices(hear)["max_input_channels"])

    def _capture(data, _frames, _time, _status) -> None:
        loop.call_soon_threadsafe(_push, loudest_channel(bytes(data), channels))

    async def _send() -> None:
        nonlocal peak
        heard = False
        while True:
            pcm = await frames.get()
            peak = int(np.abs(np.frombuffer(pcm, dtype=np.int16).astype(np.int32)).max())
            if peak > 500 and not heard:
                heard = True
                logger.info("Meeting sound detected")
            if listen is not None and peak > 100:
                listen[1].write(pcm)
            await source.capture_frame(rtc.AudioFrame(pcm, _RATE, 1, len(pcm) // 2))

    logger.info("Bridge connected")
    sender = asyncio.create_task(_send())
    try:
        with sd.RawInputStream(
            samplerate=_RATE, blocksize=_FRAME, device=hear, channels=channels, dtype="int16", callback=_capture
        ):
            await ended.wait()
    finally:
        sender.cancel()
        for task in list(tasks):
            task.cancel()
        await asyncio.gather(sender, *tasks, return_exceptions=True)
        await room.disconnect()
        logger.info("Session ended; waiting for the next one")


async def _main(args: argparse.Namespace) -> None:
    load_config()
    creds = tuple(resolve_env(k) for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"))
    hear = _device(args.hear, "input")
    speak = _Player(_device(args.speak, "output"))
    listen = None if args.no_listen else (_Player(None), _Player(None))
    logger.info("Waiting for a clone session")
    while True:
        try:
            await _run_once(creds, args.room_prefix, hear, speak, listen)  # type: ignore[arg-type]
        except Exception as exc:
            logger.warning("Bridge problem (%s); retrying", type(exc).__name__)
        await asyncio.sleep(1)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hear", default="BlackHole 16ch", help="Device the meeting app uses as its speaker.")
    parser.add_argument("--speak", default="BlackHole 2ch", help="Device the meeting app uses as its microphone.")
    parser.add_argument("--room-prefix", default="", help="Only join LiveKit rooms starting with this.")
    parser.add_argument("--no-listen", action="store_true", help="Do not play the call on the default speakers.")
    try:
        asyncio.run(_main(parser.parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
