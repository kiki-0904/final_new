"""Workflow DSL loader and prompt builder for agent taskflows."""

from __future__ import annotations

import os
import re
from typing import Any, TypedDict

_VAR_PATTERN = re.compile(r"\{(\w+)\}")


class SegmentRepeatRule(TypedDict, total=False):
    prefix_count: int
    repeat_task_index: int
    repeat_inputs: dict[str, str]


class Workflow:
    """Declarative workflow: variables + sequential tasks."""

    def __init__(self) -> None:
        self.variables: dict[str, str] = {}
        self.tasks: list[dict[str, Any]] = []
        self.segment_repeat: SegmentRepeatRule | None = None

    def add_variable(self, name: str, var_type: str) -> str:
        self.variables[name] = var_type
        return name

    def add_task(self, prompt: str, task_output: str) -> Workflow:
        self.tasks.append({
            "prompt": prompt,
            "task_output": task_output,
        })
        return self

    def set_segment_repeat(
        self,
        prefix_count: int,
        repeat_task_index: int | None = None,
        *,
        repeat_inputs: dict[str, str] | None = None,
    ) -> Workflow:
        """Configure segment-based task expansion for repeat workflows.

        prefix_count:
            Number of leading tasks. Task i consumes segments[i] for
            i in range(prefix_count).
        repeat_task_index:
            Task index used as the template for segments[prefix_count:].
            Defaults to prefix_count.
        repeat_inputs:
            Maps prompt variable names to source output variable names.
            Applied before each repeat step. If a source is not yet
            available, the prompt variable keeps its current binding.
        """
        if prefix_count < 0:
            raise ValueError("prefix_count must be non-negative")
        if repeat_task_index is None:
            repeat_task_index = prefix_count
        if repeat_task_index < 0 or repeat_task_index >= len(self.tasks):
            raise ValueError(
                f"repeat_task_index {repeat_task_index} out of range for "
                f"{len(self.tasks)} tasks")
        if prefix_count > len(self.tasks):
            raise ValueError(
                f"prefix_count {prefix_count} exceeds task count "
                f"{len(self.tasks)}")
        rule: SegmentRepeatRule = {
            "prefix_count": prefix_count,
            "repeat_task_index": repeat_task_index,
        }
        if repeat_inputs:
            rule["repeat_inputs"] = repeat_inputs
        self.segment_repeat = rule
        return self

    @property
    def is_repeat_workflow(self) -> bool:
        return self.segment_repeat is not None

    def _input_var_names(self) -> list[str]:
        return [
            name for name, var_type in self.variables.items()
            if var_type == "InputVar"
        ]

    def _segment_input_values(self, segment: str) -> dict[str, Any]:
        input_vars = self._input_var_names()
        if len(input_vars) != 1:
            raise ValueError(
                "Repeat workflow must define exactly one InputVar, "
                f"got {input_vars}")
        return {input_vars[0]: segment}

    def _resolve_prompt(
        self,
        template: str,
        input_values: dict[str, Any],
        var_to_task: dict[str, int],
        app_id: str,
    ) -> tuple[list[str], list[int]]:
        parts: list[str] = []
        placeholders: list[int] = []
        text_buf = ""
        last_end = 0

        for match in _VAR_PATTERN.finditer(template):
            if match.start() > last_end:
                text_buf += template[last_end : match.start()]
            var_name = match.group(1)
            var_type = self.variables.get(var_name)
            if var_type == "InputVar":
                text_buf += str(input_values.get(var_name, ""))
            elif var_type in ("IntermediateVar", "OutputVar"):
                if text_buf:
                    parts.append(text_buf)
                    text_buf = ""
                producer = var_to_task.get(var_name)
                if producer is not None:
                    parts.append(f"{app_id}-{producer}")
                    placeholders.append(len(parts) - 1)
            else:
                text_buf += match.group(0)
            last_end = match.end()

        if last_end < len(template):
            text_buf += template[last_end:]
        if text_buf:
            parts.append(text_buf)
        if not parts:
            parts = [""]
        return parts, placeholders

    def build(
        self,
        app_id: str,
        input_values: dict[str, Any],
        *,
        segments: list[str] | None = None,
    ) -> tuple[list[list[str]], list[list[int]], list[list[str]], list[int]]:
        if self.is_repeat_workflow:
            if segments is None:
                raise ValueError("segments is required for repeat workflows")
            return self._build_repeat(app_id, segments)
        return self._build_sequential(app_id, input_values)

    def build_test(
        self,
        app_id: str,
        input_values: dict[str, Any],
    ) -> tuple[list[list[str]], list[list[int]], list[list[str]], list[int]]:
        return self._build_sequential(app_id, input_values)

    def _build_sequential(
        self,
        app_id: str,
        input_values: dict[str, Any],
    ) -> tuple[list[list[str]], list[list[int]], list[list[str]], list[int]]:
        prompts: list[list[str]] = []
        placeholders: list[list[int]] = []
        successors: list[list[str]] = []
        var_to_task: dict[str, int] = {}

        for task_idx, task in enumerate(self.tasks):
            parts, ph = self._resolve_prompt(
                task["prompt"], input_values, var_to_task, app_id)
            prompts.append(parts)
            placeholders.append(ph)
            if task_idx < len(self.tasks) - 1:
                successors.append([f"{app_id}-{task_idx + 1}"])
            else:
                successors.append([])
            var_to_task[task["task_output"]] = task_idx

        priorities = list(range(len(self.tasks)))
        return prompts, placeholders, successors, priorities

    def _build_repeat(
        self,
        app_id: str,
        segments: list[str],
    ) -> tuple[list[list[str]], list[list[int]], list[list[str]], list[int]]:
        if not segments:
            raise ValueError("segments must be non-empty for repeat workflows")
        if self.segment_repeat is None:
            raise ValueError("segment_repeat rule is not configured")

        prefix_count = self.segment_repeat["prefix_count"]
        repeat_task_index = self.segment_repeat["repeat_task_index"]
        prefix_tasks = self.tasks[:prefix_count]
        repeat_template = self.tasks[repeat_task_index]

        prompts: list[list[str]] = []
        placeholders: list[list[int]] = []
        successors: list[list[str]] = []
        var_to_task: dict[str, int] = {}
        task_idx = 0

        for prefix_idx, task in enumerate(prefix_tasks):
            if prefix_idx >= len(segments):
                break
            parts, ph = self._resolve_prompt(
                task["prompt"],
                self._segment_input_values(segments[prefix_idx]),
                var_to_task,
                app_id,
            )
            prompts.append(parts)
            placeholders.append(ph)
            successors.append([f"{app_id}-{task_idx + 1}"])
            var_to_task[task["task_output"]] = task_idx
            task_idx += 1

        repeat_inputs = self.segment_repeat.get("repeat_inputs", {})

        for segment in segments[prefix_count:]:
            resolve_vars = dict(var_to_task)
            for input_var, source_var in repeat_inputs.items():
                source_idx = var_to_task.get(source_var)
                if source_idx is not None:
                    resolve_vars[input_var] = source_idx
            parts, ph = self._resolve_prompt(
                repeat_template["prompt"],
                self._segment_input_values(segment),
                resolve_vars,
                app_id,
            )
            prompts.append(parts)
            placeholders.append(ph)
            successors.append([f"{app_id}-{task_idx + 1}"])
            var_to_task[repeat_template["task_output"]] = task_idx
            task_idx += 1

        if successors:
            successors[-1] = []

        priorities = list(range(len(prompts)))
        return prompts, placeholders, successors, priorities


def load_workflow(path: str) -> Workflow:
    namespace: dict[str, Any] = {"Workflow": Workflow, "wf": None}
    with open(path, "r", encoding="utf-8") as f:
        code = f.read()
    exec(compile(code, path, "exec"), namespace)
    wf = namespace.get("wf")
    if not isinstance(wf, Workflow):
        raise ValueError(f"No Workflow instance 'wf' found in {path}")
    return wf


def default_taskflow_path(name: str) -> str:
    project_root = os.path.dirname(os.path.dirname(__file__))
    return os.path.join(project_root, name)


AGENT_TYPE_TASKFLOW: dict[str, str] = {
    "summary": "taskflow.py",
}

_workflow_cache: dict[str, Workflow] = {}


def get_workflow_for_agent(agent_type: str) -> Workflow:
    taskflow_name = AGENT_TYPE_TASKFLOW.get(agent_type)
    if taskflow_name is None:
        raise ValueError(f"Unknown agent_type: {agent_type!r}")
    if taskflow_name not in _workflow_cache:
        _workflow_cache[taskflow_name] = load_workflow(
            default_taskflow_path(taskflow_name))
    return _workflow_cache[taskflow_name]
