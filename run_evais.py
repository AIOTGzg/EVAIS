"""CW-AVIS batch entry point. Use --inspect to enumerate tasks offline."""
import argparse
import json
import os
from pathlib import Path

from benchmark import (DIFFICULTIES, dataset, plan, evaluate, summary,
                       cumulative_success)
from config import load_config, TIME_LIMIT
from grounded_sam import GroundedSAM
from search_engine import EVAIS, Budget, BudgetEnd, Result
from simulator import simulator
from vlm import Qwen


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=os.getenv("REF_AVS_DATASET_DIR"))
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--protocol", choices=("search", "comparison", "weather"), default="search")
    p.add_argument("--town")
    p.add_argument("--target")
    p.add_argument("--reference-weather")
    p.add_argument("--search-weather")
    p.add_argument("--difficulty", choices=DIFFICULTIES)
    p.add_argument("--seed", type=int)
    p.add_argument("--start-index", type=int)
    p.add_argument("--skip-night", action="store_true")
    p.add_argument("--config", type=Path)
    p.add_argument("--results", type=Path)
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--device")
    p.add_argument("--dino-config", type=Path)
    p.add_argument("--weights", type=Path, default=os.getenv("REF_AVS_WEIGHTS_DIR"))
    args = p.parse_args()
    if not args.dataset:
        p.error("Supply --dataset")
    if args.protocol != "search" and args.search_weather:
        p.error("Execution weather is fixed by the requested protocol")
    if args.start_index is not None and args.start_index < 0:
        p.error("Expected a non-negative task index")
    return args


def select_tasks(items, args):
    jobs = plan(items, args.protocol, args.seed, args.search_weather)
    matches = [(i, d, w) for i, d, w in jobs
               if (not args.town or args.town == i.town)
               and (not args.target or args.target == i.target)
               and (not args.difficulty or args.difficulty == d)
               and (not args.reference_weather or args.reference_weather == i.weather)
               and (not args.skip_night or "night" not in i.weather.lower())]
    if args.start_index is not None:
        matches = matches[args.start_index:]
    if not matches:
        raise ValueError("No matching tasks")
    return matches


def run_one(item, difficulty, weather, args, cfg, delta, perception):
    start = item.start(difficulty, cfg)
    budget = Budget()
    try:
        vlm = Qwen(item.reference(), cfg)
        with simulator(args.host, args.port, item.town, weather, start, cfg, budget) as sim:
            result = EVAIS(cfg, sim, perception, vlm, budget).run()
    except BudgetEnd:
        result = Result("time_limit", None, TIME_LIMIT, budget.calls, (start.xyz,))
    metrics = evaluate(result, item.meta["target_final_xy"], delta)
    return dict(metrics, town=item.town, target=item.target, difficulty=difficulty,
                reference_weather=item.weather, search_weather=weather)


def main():
    args = arguments()
    items = dataset(args.dataset)
    if args.inspect:
        print(json.dumps({"towns": len({i.town for i in items}),
                          "instances": len({(i.town, i.target) for i in items}),
                          "configurations": len(items),
                          "images": sum(len(i.paths) for i in items),
                          "tasks": len(items) * len(DIFFICULTIES),
                          "reference_weather": sorted({i.weather for i in items})}))
        if args.protocol == "search" and not args.search_weather:
            return
    jobs = select_tasks(items, args)
    print("Selected tasks:", len(jobs))
    if args.inspect:
        return
    if not args.config:
        raise ValueError("Supply a private --config file")
    cfg, delta = load_config(args.config)
    for key in ("results", "host", "port", "device", "dino_config", "weights"):
        if not getattr(args, key):
            raise ValueError("Missing option --" + key.replace("_", "-"))
    if not os.getenv("DASHSCOPE_API_KEY"):
        raise ValueError("Set DASHSCOPE_API_KEY in the environment")
    args.results.mkdir(exist_ok=True, parents=True)
    output = args.results / "episodes.jsonl"
    if output.exists() or (args.results / "summary.json").exists():
        raise FileExistsError("Select a fresh results directory")
    detector = GroundedSAM(cfg, args.dino_config, args.weights, args.device)
    rows = []
    with output.open("x", encoding="utf-8") as stream:
        for item, difficulty, weather in jobs:
            row = run_one(item, difficulty, weather, args, cfg, delta, detector)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            print(len(rows), "/", len(jobs), row["reason"])
    stats = summary(rows)
    stats["F"] = list(cumulative_success(rows))
    with (args.results / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(stats, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
