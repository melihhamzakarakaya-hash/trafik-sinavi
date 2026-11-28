"""Uygulamalar için ortak komut satırı argümanları."""
from __future__ import annotations

import argparse

from otonom.sim import SimConfig


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--town", default=None, help="Örn: Town03, Town05, Town10HD_Opt")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--npc", type=int, default=0, help="Trafiğe eklenecek araç sayısı")
    return p


def sim_config(args: argparse.Namespace) -> SimConfig:
    return SimConfig(host=args.host, port=args.port, town=args.town, fps=args.fps,
                     seed=args.seed, npc_vehicles=args.npc)
