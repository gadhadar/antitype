"""One command for joining a video call as the clone: `antitype meet`."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from urllib.parse import urlsplit

from antitype.config import AntitypeConfig, load_config, resolve_env

_LOG_DIR = Path.home() / "Library" / "Logs" / "Antitype"
_MIC = "BlackHole 2ch"
_SPEAKER = "BlackHole 16ch"


def allowed_hosts(cfg: AntitypeConfig) -> set[str]:
    hosts = {"livekit.cloud", "anam.ai", "fireflies.ai"}
    urls = (
        resolve_env(cfg.livekit.url_env, required=False),
        resolve_env("ANTHROPIC_BASE_URL", required=False) or "https://api.anthropic.com",
        resolve_env("MONICA_URL", required=False),
    )
    return hosts | {urlsplit(u).hostname or "" for u in urls} - {""}


def build_intro(owner: str, guest: str) -> tuple[str, str]:
    """Greeting and instructions. The clone always says that it is an AI."""
    hello = f"Hi {guest}, " if guest else "Hi, "
    whose = f"{owner}'s AI clone" if owner else "an AI clone"
    person = owner or "the person you represent"
    greeting = f"{hello}I'm {whose}. This call may be transcribed. Can you hear me all right?"
    task = (
        f"Take part in a video meeting{' with ' + guest if guest else ''}. You are {whose}, not a human: "
        "say so whenever it is relevant. Keep replies short and conversational. Do not make "
        f"commitments, decisions or payments; say {person} will confirm. Never read out keys, "
        "passwords or private details."
    )
    return greeting, task


def _missing_devices() -> list[str]:
    import sounddevice as sd

    names = " | ".join(d["name"] for d in sd.query_devices())
    return [n for n in (_MIC, _SPEAKER) if n not in names]


async def _clear_stale_rooms(cfg: AntitypeConfig) -> None:
    """Close leftover rooms that have no clone, so OBS reconnects to the new session."""
    from livekit import api

    keys = (cfg.livekit.url_env, cfg.livekit.api_key_env, cfg.livekit.api_secret_env)
    async with api.LiveKitAPI(*(resolve_env(k) for k in keys)) as lk:
        for room in (await lk.room.list_rooms(api.ListRoomsRequest())).rooms:
            if not room.name.startswith(cfg.livekit.room_name):
                continue
            people = await lk.room.list_participants(api.ListParticipantsRequest(room=room.name))
            if not any(p.identity.startswith("agent-") for p in people.participants):
                await lk.room.delete_room(api.DeleteRoomRequest(room=room.name))


def _start_obs() -> None:
    if not Path("/Applications/OBS.app").exists():
        print("OBS is not installed, so the meeting will have sound but no camera.")
        return
    if subprocess.run(["/usr/bin/pgrep", "-x", "OBS"], capture_output=True, check=False).returncode == 0:
        print("OBS is already open: check it uses the Antitype scene collection with the virtual camera on.")
        return
    subprocess.run(
        ["/usr/bin/open", "-g", "-a", "OBS", "--args", "--collection", "Antitype",
         "--startvirtualcam", "--minimize-to-tray"],
        check=False,
    )


def run_meeting(
    title: str = "",
    *,
    guest: str = "",
    monica: str | None = None,
    no_fireflies: bool = False,
    minutes: int = 60,
    obs: bool = True,
    verbose: bool = False,
    config_path: Path | None = None,
) -> int:
    from antitype.cli import _cmd_spawn
    from antitype.guard import Guard

    # Meetings use the voice models already on this Mac; nothing is downloaded at launch.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    cfg = load_config(config_path)
    missing = _missing_devices()
    if missing:
        print(f"Missing audio device: {', '.join(missing)}. Install BlackHole, then restart the Mac.")
        return 1
    if not verbose:
        logging.getLogger().setLevel(logging.WARNING)

    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    Guard(
        allowed_hosts(cfg),
        report=lambda msg: print(f"\n⚠️  SECURITY: {msg}\n", file=sys.stderr, flush=True),
        log_path=_LOG_DIR / "security.log",
    ).install()

    try:
        asyncio.run(_clear_stale_rooms(cfg))
    except Exception as exc:
        print(f"Could not check for leftover sessions ({type(exc).__name__}); continuing.")
    if obs:
        _start_obs()
    if not no_fireflies and not resolve_env("FIREFLIES_API_KEY", required=False):
        print("No Fireflies key set, so the clone will not have the live transcript.")
        no_fireflies = True
    greeting, task = build_intro(resolve_env("ANTITYPE_OWNER_NAME", required=False), guest)

    def _ready() -> None:
        print(
            "\n✅ Clone is ready. In Teams, Zoom or Google Meet choose:\n"
            f"     Microphone  {_MIC}\n"
            f"     Speaker     {_SPEAKER}\n"
            "     Camera      OBS Virtual Camera\n"
            f"   It stops by itself after {minutes} minutes (change with --minutes). Press Ctrl+C to stop sooner.\n",
            flush=True,
        )

    limit = threading.Timer(max(1, minutes) * 60, os.kill, (os.getpid(), signal.SIGTERM))
    limit.daemon = True
    limit.start()
    print("Starting the clone (about 20 seconds)...", flush=True)
    with (_LOG_DIR / "bridge.log").open("w", encoding="utf-8") as bridge_log:
        bridge = subprocess.Popen(
            [sys.executable, "-m", "antitype.audio_bridge", "--hear", _SPEAKER, "--speak", _MIC,
             "--room-prefix", cfg.livekit.room_name],
            stdout=bridge_log,
            stderr=subprocess.STDOUT,
        )
        try:
            return _cmd_spawn(
                task,
                no_hands=True,
                max_steps=0,
                port=8787,
                no_web=False,
                greeting=greeting,
                fireflies=None if no_fireflies else title,
                monica=monica,
                keep_avatar_minutes=minutes,
                on_ready=_ready,
                config_path=config_path,
            )
        finally:
            limit.cancel()
            bridge.terminate()
            try:
                bridge.wait(timeout=5)
            except subprocess.TimeoutExpired:
                bridge.kill()
            print("Clone stopped. Set your meeting microphone, speaker and camera back to normal.")
