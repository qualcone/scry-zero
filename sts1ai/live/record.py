r"""Entry point the game launches (CommunicationMod config `command=` points here, so the config never changes).

It runs the TCP relay (relay.py): with no client attached it just records the human's game to
runs/live/transcript-*.jsonl; `python -m sts1ai.live.play ...` attaches to it and lets the policy play.

command=D\:\Projects\sts1-ai\.venv\Scripts\python.exe D\:\Projects\sts1-ai\sts1ai\live\record.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import relay  # noqa: E402

relay.main()
