import argparse
from pathlib import Path

from canon import create_app
from canon.db import db


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Use an isolated library on port 5051")
    args = parser.parse_args()
    config = {}
    if args.demo:
        config["DATABASE"] = Path(__file__).resolve().parent / "instance" / "demo.sqlite3"
    app = create_app(config)
    # This entry point runs one local process. Its in-memory job queue starts empty.
    with app.app_context(), db() as conn:
        conn.execute("UPDATE textbooks SET state='failed' WHERE state IN ('running','queued')")
    app.run(host="127.0.0.1", port=5051 if args.demo else 5050, debug=False)
