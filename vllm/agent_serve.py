# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Agent workflow serving benchmark client."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import random
from typing import Any

import numpy as np

from vllm.benchmarks.serve import (
    _build_agent_input_requests,
    benchmark,
)
from vllm.inputs.workflow import AGENT_TYPE_TASKFLOW
from vllm.transformers_utils.tokenizer import get_tokenizer

_AGENT_TYPES = list(AGENT_TYPE_TASKFLOW.keys())


def add_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--agent-type",
        type=str,
        required=True,
        choices=_AGENT_TYPES,
        help="Agent workflow type.",
    )
    parser.add_argument(
        "--agent-data",
        type=str,
        required=True,
        help="Agent dataset path.",
    )
    parser.add_argument(
        "--agent-default-data",
        action="store_true",
        help="Use the default prompt dataset format.",
    )
    parser.add_argument(
        "--agent-cache-dir",
        type=str,
        default=None,
        help="Optional directory to cache processed agent data.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name or path (must match the running vLLM server).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--endpoint",
        type=str,
        default="/v1/completions",
        help="API endpoint path.",
    )
    parser.add_argument(
        "--num-workflows",
        type=int,
        default=10,
        help="Number of workflows.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16,
        help="Max tokens.",
    )
    parser.add_argument(
        "--request-rate",
        type=float,
        default=5.0,
        help="Request rate in RPS. Use inf to send all requests at once.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Maximum number of concurrent in-flight requests.",
    )
    parser.add_argument(
        "--slo-type",
        type=str,
        default=None,
        choices=["low", "high"],
        help="SLO type.",
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        default=True,
        help="Send ignore_eos=True in requests (default: True).",
    )
    parser.add_argument(
        "--no-ignore-eos",
        action="store_false",
        dest="ignore_eos",
        help="Do not set ignore_eos in requests.",
    )
    parser.add_argument(
        "--ready-check-timeout-sec",
        type=int,
        default=0,
        help="Seconds to wait for server readiness before benchmark. "
        "0 disables the check.",
    )
    parser.add_argument(
        "--print-itl",
        action="store_true",
        help="Print per-request inter-token latencies (excluding first token).",
    )


def main(args: argparse.Namespace) -> dict[str, Any]:
    return asyncio.run(main_async(args))


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(0)
    np.random.seed(0)

    bench_args = argparse.Namespace(
        agent_type=args.agent_type,
        agent_data=args.agent_data,
        agent_cache_dir=args.agent_cache_dir,
        agent_default_data=args.agent_default_data,
        extra_body_json=json.dumps({"agent_type": args.agent_type}),
        num_prompts=args.num_workflows,
        custom_output_len=args.max_tokens,
    )

    model_id = args.model
    model_name = None
    tokenizer_id = args.model

    api_url = f"http://{args.host}:{args.port}{args.endpoint}"
    base_url = f"http://{args.host}:{args.port}"

    tokenizer = get_tokenizer(
        tokenizer_id,
        tokenizer_mode="auto",
        trust_remote_code=False,
    )
    input_requests = _build_agent_input_requests(bench_args, tokenizer)

    sampling_params: dict[str, Any] = {
        "agent_type": args.agent_type,
        "agent_data_path": args.agent_data,
        "agent_default_data": args.agent_default_data,
        "temperature": 0.0,
    }
    if args.agent_cache_dir is not None:
        sampling_params["agent_cache_dir"] = args.agent_cache_dir
    if args.slo_type is not None:
        sampling_params["slo_type"] = args.slo_type

    gc.collect()
    gc.freeze()

    benchmark_result = await benchmark(
        endpoint_type="openai",
        api_url=api_url,
        base_url=base_url,
        model_id=model_id,
        model_name=model_name,
        tokenizer=tokenizer,
        input_requests=input_requests,
        logprobs=None,
        request_rate=args.request_rate,
        burstiness=1.0,
        disable_tqdm=True,
        profile=False,
        ignore_eos=args.ignore_eos,
        goodput_config_dict={},
        max_concurrency=args.max_concurrency,
        lora_modules=None,
        extra_headers=None,
        extra_body=sampling_params,
        ramp_up_strategy=None,
        ramp_up_start_rps=None,
        ramp_up_end_rps=None,
        ready_check_timeout_sec=args.ready_check_timeout_sec,
        print_itl=args.print_itl,
        metrics_mode="throughput_itl",
    )

    return benchmark_result
