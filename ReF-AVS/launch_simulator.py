import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

MAPS = [
    "Town01",
    "Town02",
    "Town03",
    "Town04",
    "Town05",
    "Town06",
    "Town07",
    "Town10HD",
    "Town11",
    "Town12",
    "Town13",
    "Town15",
]

CARLA_SCRIPT_CANDIDATES = [
    PROJECT_ROOT / "CarlaUE4.sh",
]


CARLA_ARGS = [
    "-ResX=640",
    "-ResY=360",
    "-quality-level=Low",
    "-RenderOffScreen",
    "-nosound",
]


def find_script():
    for c in CARLA_SCRIPT_CANDIDATES:
        if c.exists():
            return str(c)
    return None


def get_carla_pids():
    try:
        r = subprocess.run(
            ["pgrep", "-f", "CarlaUE4-Linux-Shipping"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return [
            int(pid) for pid in r.stdout.strip().split("\n") if pid.strip().isdigit()
        ]
    except Exception:
        return []


def kill_carla():
    pids = get_carla_pids()
    if not pids:
        print("No simulator processes found.")
        return
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
            print(f"  Sent SIGTERM to simulator PID {pid}")
        except ProcessLookupError:
            pass

    time.sleep(2.0)

    remaining = get_carla_pids()
    for pid in remaining:
        try:
            os.kill(pid, signal.SIGKILL)
            print(f"  Force killed simulator PID {pid}")
        except ProcessLookupError:
            pass


def wait_for_carla(host, port, timeout=120.0):
    import carla

    print("Waiting for simulator at {}:{} ...".format(host, port))
    start = time.time()
    while time.time() - start < timeout:
        try:
            client = carla.Client(host, port)
            client.set_timeout(5.0)
            client.get_world()
            elapsed = time.time() - start
            print("Simulator ready after {:.1f}s".format(elapsed))
            return client
        except Exception:
            time.sleep(2.0)
    print("Timeout: simulator did not become ready within {}s".format(int(timeout)))
    return None


def main():
    parser = argparse.ArgumentParser(description="Simulator map launcher")
    parser.add_argument("-m", "--map", default="", help="map name (e.g. Town06)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=2000, type=int)
    parser.add_argument(
        "--kill",
        action="store_true",
        help="kill the existing simulator before launching",
    )
    parser.add_argument(
        "--no-launch",
        action="store_true",
        help="only connect and switch map",
    )
    args = parser.parse_args()

    if args.map:
        map_name = args.map
        if map_name not in MAPS:
            print("Unknown map '{}'. Available: {}".format(map_name, MAPS))
            sys.exit(1)
    else:
        print("Available maps:")
        for i, m in enumerate(MAPS):
            print("  [{}] {}".format(i + 1, m))
        try:
            idx = int(input("\nSelect map number: ").strip()) - 1
            if idx < 0 or idx >= len(MAPS):
                print("Invalid selection.")
                sys.exit(1)
            map_name = MAPS[idx]
        except (ValueError, EOFError):
            print("Invalid input.")
            sys.exit(1)

    script = find_script()
    if not script and not args.no_launch:
        print("ERROR: simulator executable not found.")
        print("Run from the project root, or use --no-launch.")
        sys.exit(1)

    if not args.no_launch:
        if args.kill:
            print("Killing existing simulator processes ...")
            kill_carla()
            time.sleep(2.0)

        existing_pids = get_carla_pids()
        if existing_pids:
            print(
                "Simulator already running (PID {}), skipping launch.".format(
                    existing_pids
                )
            )
        else:
            cmd = ["nohup", "bash", script] + CARLA_ARGS
            print("Launching: {} &".format(" ".join(cmd)))
            subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=str(PROJECT_ROOT),
                preexec_fn=os.setpgrp,
            )
            print("Simulator launched in background.")
            print("  (wait ~15s for initialization)")

    client = wait_for_carla(args.host, args.port)
    if client is None:
        sys.exit(1)

    print("Loading map: {} ...".format(map_name))
    client.set_timeout(120.0)
    try:
        client.load_world(map_name)
    except RuntimeError:
        pass

    print("Waiting for new map to be ready ...")
    time.sleep(3.0)
    for _ in range(30):
        try:
            client.set_timeout(10.0)
            world = client.get_world()
            actual_map = world.get_map().name
            print("Map loaded: {}".format(actual_map))
            break
        except RuntimeError:
            time.sleep(2.0)
    else:
        print(
            "Warning: could not verify map after load_world(), but it may still be loading."
        )


if __name__ == "__main__":
    main()
