import argparse
import json
from pathlib import Path
from typing import List, Optional

from run_causal_benchmark import (
    CausalBenchmarkEnhanced,
    load_config,
    parse_n_observations_filter,
    parse_gt_filter,
)
from modules.llm_interface import OllamaLLM


def _sanitize_model_name(model: str) -> str:
    """Convert model tag to a filesystem-friendly suffix."""
    return model.strip().split("/")[-1].replace(":", "_")


def _load_models(models_arg: Optional[str], config_models: Optional[dict]) -> List[str]:
    """Resolve the list of Ollama models to evaluate."""
    if models_arg:
        return [m.strip() for m in models_arg.split(",") if m.strip()]
    if config_models:
        hint = config_models.get("ollama")
        if isinstance(hint, str) and hint:
            return [hint]
    # Sensible default to keep script runnable out-of-the-box
    return ["qwen2.5:7b"]


def main():
    parser = argparse.ArgumentParser(
        description="Run causal benchmark with local Ollama models while keeping evaluation metrics identical."
    )
    parser.add_argument("--dataset", required=True, help="Path to the complete causal dataset JSON file")
    parser.add_argument("--config", default="config/config_ollama.yaml", help="Path to the configuration file")
    parser.add_argument("--models", help="Comma-separated local model list, e.g. 'qwen2.5:1.5b,qwen2.5:3b'")
    parser.add_argument("--n-samples", type=int, default=30, help="Number of observation sets to sample")
    parser.add_argument("--n-observations-filter", type=str, default=None, help="Filter datasets by number of observations")
    parser.add_argument("--gt-filter", type=str, default=None, help="Filter datasets by number of compatible graphs")
    parser.add_argument("--n-queries", type=int, default=None, help="Fixed number of queries per observation set")
    parser.add_argument("--query-multiplier", type=float, default=2.0, help="Adaptive query multiplier")
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum retries per query")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible sampling")
    parser.add_argument("--checkpoint-dir", default=None, help="Checkpoint directory (falls back to config or 'checkpoints')")
    parser.add_argument("--output-pattern", default=None, help="Output template, e.g. results/{dataset_name}_{model}.json")
    parser.add_argument("--base-url", default=None, help="Ollama server URL (default http://localhost:11434)")
    parser.add_argument("--keep-alive", default=None, help="Ollama keep-alive duration, e.g. '5m'")
    parser.add_argument("--timeout", type=int, default=None, help="Request timeout in seconds for Ollama calls")
    parser.add_argument("--temperature", type=float, default=None, help="Override sampling temperature")
    parser.add_argument("--adaptive-temperature", choices=["auto", "on", "off"], default="auto",
                        help="Control adaptive temperature scheduling (auto uses config)")
    parser.add_argument("--verbose", action="store_true", default=True, help="Enable verbose logging")
    parser.add_argument("--quiet", action="store_true", help="Disable verbose logging")
    
    args = parser.parse_args()
    
    if args.quiet:
        args.verbose = False
    
    config = load_config(args.config)
    llm_config = config.get("llm", {}) or {}
    benchmark_config = config.get("benchmark", {}) or {}
    prompt_config = config.get("prompt", {}) or {}
    prompt_template = prompt_config.get("template") or config.get("prompt_template")
    prompt_extra_instructions = prompt_config.get("extra_instructions") or config.get("prompt_extra_instructions")
    
    models = _load_models(args.models, llm_config.get("models"))
    base_url = args.base_url or llm_config.get("base_url", "http://localhost:11434")
    keep_alive = args.keep_alive or llm_config.get("keep_alive", "10m")
    timeout = args.timeout if args.timeout is not None else llm_config.get("timeout", 120)
    temperature = args.temperature if args.temperature is not None else llm_config.get("temperature", 0.7)
    raw_temperature_strategy = llm_config.get("temperature_strategy")
    temperature_strategy = None
    strategy_enabled_default = False
    if isinstance(raw_temperature_strategy, dict):
        temperature_strategy = dict(raw_temperature_strategy)
        strategy_enabled_default = temperature_strategy.pop("enabled", raw_temperature_strategy.get("enabled", True))
        if not temperature_strategy:
            temperature_strategy = None
    adaptive_mode = args.adaptive_temperature or "auto"
    if adaptive_mode == "on":
        adaptive_temperature_enabled = True
    elif adaptive_mode == "off":
        adaptive_temperature_enabled = False
    else:
        adaptive_temperature_enabled = strategy_enabled_default and temperature_strategy is not None
    adaptive_disable_reason = None
    if adaptive_temperature_enabled and temperature_strategy is None:
        print("Warning: adaptive temperature enabled but no strategy is configured; falling back to fixed temperature.")
        adaptive_temperature_enabled = False
        adaptive_disable_reason = "no strategy configured"
    elif not adaptive_temperature_enabled:
        if adaptive_mode == "off":
            adaptive_disable_reason = "CLI override"
        elif isinstance(raw_temperature_strategy, dict) and not strategy_enabled_default:
            adaptive_disable_reason = "config disabled"
        elif temperature_strategy is None:
            adaptive_disable_reason = "no strategy configured"
    options = llm_config.get("options")
    
    checkpoint_dir = args.checkpoint_dir or benchmark_config.get("checkpoint_dir") or benchmark_config.get("checkpoint") or "checkpoints"
    output_pattern = args.output_pattern or benchmark_config.get("output_pattern", "results/{dataset_name}_{model}.json")
    
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    
    # 准备筛选条件
    n_observations_filter = parse_n_observations_filter(args.n_observations_filter) if args.n_observations_filter else None
    gt_filter = parse_gt_filter(args.gt_filter) if args.gt_filter else None
    
    for model in models:
        suffix = _sanitize_model_name(model)
        model_checkpoint = Path(checkpoint_dir) / suffix
        model_checkpoint.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "=" * 60)
        print(f"Running local model: {model}")
        print(f"Dataset: {dataset_path}")
        print(f"Ollama URL: {base_url}")
        print(f"Temperature: {temperature}")
        if temperature_strategy and adaptive_temperature_enabled:
            print(f"Adaptive temperature: enabled with strategy {temperature_strategy}")
        elif temperature_strategy:
            reason = adaptive_disable_reason or "disabled"
            print(f"Adaptive temperature: disabled ({reason}); strategy {temperature_strategy}")
        else:
            print("Adaptive temperature: disabled (no strategy configured)")
        print(f"Checkpoint: {model_checkpoint}")
        print("=" * 60)
        
        benchmark = CausalBenchmarkEnhanced(
            str(dataset_path),
            n_observations_filter=n_observations_filter,
            gt_filter=gt_filter,
            prompt_template=prompt_template,
            prompt_extra_instructions=prompt_extra_instructions,
            base_temperature=temperature,
            temperature_strategy=temperature_strategy,
            adaptive_temperature_enabled=adaptive_temperature_enabled
        )
        
        llm = OllamaLLM(
            model=model,
            base_url=base_url,
            temperature=temperature,
            keep_alive=keep_alive,
            options=options,
            timeout=timeout
        )
        
        results = benchmark.run_benchmark(
            llm=llm,
            n_samples=args.n_samples,
            n_queries_per_sample=args.n_queries,
            query_multiplier=args.query_multiplier,
            seed=args.seed,
            verbose=args.verbose,
            checkpoint_dir=str(model_checkpoint),
            max_retries=args.max_retries
        )
        
        dataset_name = dataset_path.stem
        output_file = output_pattern.format(dataset_name=dataset_name, model=suffix)
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        
        print(f"Model {model} results saved to: {output_path}")


if __name__ == "__main__":
    main()
