"""Start the sandbox: python -m sandbox"""
import argparse
import os
import webbrowser

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # two searches run side by side, one core each

if __name__ == "__main__":
    from .server import Server

    ap = argparse.ArgumentParser(prog="python -m sandbox", description="Race two search strategies in a room you set up.")
    ap.add_argument("--port", type=int, default=8765, help="first port to try (0 picks any free one)")
    ap.add_argument("--no-browser", action="store_true", help="only print the address")
    args = ap.parse_args()
    for port in range(args.port, args.port + 20) if args.port else (0,):
        try:
            server = Server(port)
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"Ports {args.port} to {args.port + 19} are all busy. Try --port 0.")
    print(f"Signal Seeker sandbox: {server.url}\nPress Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.jobs.close()
