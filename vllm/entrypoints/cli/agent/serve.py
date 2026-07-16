# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse

from vllm.agent_serve import add_cli_args, main
from vllm.entrypoints.cli.agent.base import AgentSubcommandBase


class AgentServingSubcommand(AgentSubcommandBase):
    """The `serve` subcommand for `vllm agent`."""

    name = "serve"
    help = "Run agent workflow benchmark against a vLLM server."

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        add_cli_args(parser)

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        main(args)
