# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse
import typing

from vllm.entrypoints.cli.agent.base import AgentSubcommandBase
from vllm.entrypoints.cli.agent.serve import AgentServingSubcommand  # noqa: F401
from vllm.entrypoints.cli.types import CLISubcommand
from vllm.entrypoints.utils import VLLM_SUBCMD_PARSER_EPILOG

if typing.TYPE_CHECKING:
    from vllm.utils import FlexibleArgumentParser


class AgentSubcommand(CLISubcommand):
    """The `agent` subcommand for the vLLM CLI."""

    name = "agent"
    help = "Agent workflow benchmark client."

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        args.dispatch_function(args)

    def validate(self, args: argparse.Namespace) -> None:
        pass

    def subparser_init(
            self,
            subparsers: argparse._SubParsersAction) -> FlexibleArgumentParser:
        agent_parser = subparsers.add_parser(
            self.name,
            description=self.help,
            usage="vllm agent <command> [options]",
        )
        agent_subparsers = agent_parser.add_subparsers(
            required=True,
            dest="agent_cmd",
        )

        for cmd_cls in AgentSubcommandBase.__subclasses__():
            cmd_subparser = agent_subparsers.add_parser(
                cmd_cls.name,
                help=cmd_cls.help,
                description=cmd_cls.help,
                usage=f"vllm agent {cmd_cls.name} [options]",
            )
            cmd_subparser.set_defaults(dispatch_function=cmd_cls.cmd)
            cmd_cls.add_cli_args(cmd_subparser)
            cmd_subparser.epilog = VLLM_SUBCMD_PARSER_EPILOG.format(
                subcmd=f"{self.name} {cmd_cls.name}")
        return agent_parser


def cmd_init() -> list[CLISubcommand]:
    return [AgentSubcommand()]
