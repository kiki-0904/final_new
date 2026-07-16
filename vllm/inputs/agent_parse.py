from __future__ import annotations

import json
import os
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Union

from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from .workflow import AGENT_TYPE_TASKFLOW, default_taskflow_path, load_workflow

ParseResult = tuple[list[list[str]], list[list[int]], list[list[str]], list[int]]

CHUNK_SIZE = 512


def _is_repeat_agent(agent_type: str) -> bool:
    taskflow_path = default_taskflow_path(AGENT_TYPE_TASKFLOW[agent_type])
    return load_workflow(taskflow_path).is_repeat_workflow


def _list_txt_stems(data_path: str) -> list[str]:
    return sorted(
        os.path.splitext(name)[0]
        for name in os.listdir(data_path)
        if name.endswith(".txt")
    )


_JSON_RECORD_CACHE: dict[str, list[dict]] = {}


def _load_json_records(path: str) -> list[dict]:
    if path not in _JSON_RECORD_CACHE:
        with open(path, "r", encoding="utf-8") as f:
            if path.endswith(".jsonl"):
                records: list[dict] = []
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                _JSON_RECORD_CACHE[path] = records
            else:
                data = json.load(f)
                if not isinstance(data, list):
                    raise ValueError(
                        f"Dataset JSON must be a list of objects: {path}")
                _JSON_RECORD_CACHE[path] = data
    return _JSON_RECORD_CACHE[path]


def _load_default_records(path: str) -> list[dict[str, Any]]:
    if path.endswith(".txt"):
        records: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append({"prompt": line})
        return records

    records = _load_json_records(path)
    for idx, record in enumerate(records):
        if "prompt" not in record:
            raise ValueError(
                f"Default dataset record {idx} missing 'prompt' field: {path}")
    return records


def get_agent_data_count(
    agent_type: str,
    data_path: str,
    *,
    default_data: bool = False,
) -> int:
    if default_data:
        return DefaultAgentParser.get_data_count(data_path)
    return CustomAgentParser.get_data_count(agent_type, data_path)


def build_agent_indices(
    agent_type: str,
    data_path: str,
    num_prompts: int,
    *,
    default_data: bool = False,
) -> list[int]:
    total = get_agent_data_count(
        agent_type, data_path, default_data=default_data)
    if total == 0:
        raise ValueError(f"Agent data is empty: {data_path}")
    count = min(num_prompts, total)
    indices = list(range(count))
    random.seed(0)
    random.shuffle(indices)
    return indices


# Backward-compatible alias.
def build_benchmark_prompts(agent_type: str, data_path: str,
                            num_prompts: int) -> list[str]:
    return [str(i) for i in build_agent_indices(agent_type, data_path,
                                                num_prompts)]


@dataclass
class AgentDatasetConfig:
    data_path: str | None = None
    cache_dir: str | None = None
    default_data: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> AgentDatasetConfig:
        if not data:
            return cls()
        known = {
            "agent_data_path",
            "agent_cache_dir",
            "agent_dataset_path",
            "agent_source_dir",
            "agent_default_data",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        data_path = (data.get("agent_data_path")
                     or data.get("agent_dataset_path")
                     or data.get("agent_source_dir"))
        return cls(
            data_path=data_path,
            cache_dir=data.get("agent_cache_dir"),
            default_data=bool(data.get("agent_default_data", False)),
            extra=extra,
        )

    @classmethod
    def from_request(cls, request: Any) -> AgentDatasetConfig:
        data: dict[str, Any] = {}
        for key in (
                "agent_data_path",
                "agent_cache_dir",
                "agent_default_data",
        ):
            value = getattr(request, key, None)
            if value is not None:
                data[key] = value
        extra = getattr(request, "__pydantic_extra__", None)
        if extra:
            data.update(extra)
        return cls.from_mapping(data)

    def require_data_path(self) -> str:
        if not self.data_path:
            raise ValueError("agent_data_path is required")
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"agent_data_path does not exist: {self.data_path}")
        return self.data_path


class _AgentParserBase(ABC):
    _workflows: dict[str, Any] = {}

    def __init__(
        self,
        agent_type: str,
        prompt: Union[str, list[str]],
        app_id: str,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
        dataset_config: AgentDatasetConfig,
        taskflow_path: str,
        agent_idx: int | None = None,
    ) -> None:
        if agent_type not in AGENT_TYPE_TASKFLOW:
            raise ValueError(f"Unknown agent_type: {agent_type!r}")
        self.agent_type = agent_type
        self.prompt = prompt
        self.app_id = app_id
        self.tokenizer = tokenizer
        self.agent_idx = agent_idx
        self.dataset_config = dataset_config
        self.taskflow_path = taskflow_path

    @classmethod
    def _get_workflow(cls, taskflow_path: str):
        if taskflow_path not in cls._workflows:
            cls._workflows[taskflow_path] = load_workflow(taskflow_path)
        return cls._workflows[taskflow_path]

    @staticmethod
    def _get_index_from_prompt(prompt: str) -> int:
        s = prompt.strip()
        if s.startswith("idx:"):
            try:
                return int(s[4:].strip())
            except ValueError:
                pass
        try:
            return int(s)
        except ValueError:
            return 0

    def _resolve_data_index(self) -> int:
        if self.agent_idx is not None:
            return self.agent_idx
        if isinstance(self.prompt, str) and self.prompt.strip():
            return self._get_index_from_prompt(self.prompt)
        raise ValueError("agent_idx is required when prompt is empty")

    @abstractmethod
    def parse(self) -> ParseResult:
        raise NotImplementedError


class DefaultAgentParser(_AgentParserBase):
    @classmethod
    def get_data_count(cls, data_path: str) -> int:
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"agent_data_path does not exist: {data_path}")
        if not os.path.isfile(data_path):
            raise ValueError(
                f"agent_data_path must be a file for default data mode: "
                f"{data_path}")
        return len(_load_default_records(data_path))

    def _load_record(self) -> dict[str, Any]:
        data_path = self.dataset_config.require_data_path()
        if not os.path.isfile(data_path):
            raise ValueError(
                f"agent_data_path must be a file for default data mode: "
                f"{data_path}")
        records = _load_default_records(data_path)
        if not records:
            raise ValueError("Dataset is empty.")
        idx = self._resolve_data_index()
        idx = max(0, min(idx, len(records) - 1))
        return records[idx]

    def _input_values(
        self,
        record: dict[str, Any],
        input_vars: list[str],
    ) -> dict[str, Any]:
        prompt = record.get("prompt", "")
        input_values: dict[str, Any] = {}
        for var_name in input_vars:
            if var_name in record:
                input_values[var_name] = record[var_name]
            else:
                input_values[var_name] = prompt
        return input_values

    def _segments(self, record: dict[str, Any]) -> list[str]:
        segments = record.get("segments")
        if segments is not None:
            if not isinstance(segments, list) or not segments:
                raise ValueError(
                    "Default dataset 'segments' must be a non-empty list")
            return [str(segment) for segment in segments]
        prompt = record.get("prompt", "")
        if not prompt:
            raise ValueError("Default dataset record missing 'prompt'")
        return [str(prompt)]

    def parse(self) -> ParseResult:
        record = self._load_record()
        wf = self._get_workflow(self.taskflow_path)
        if wf.is_repeat_workflow:
            return wf.build(self.app_id, {}, segments=self._segments(record))
        return wf.build(
            self.app_id,
            self._input_values(record, wf._input_var_names()),
        )


class CustomAgentParser(_AgentParserBase):
    @classmethod
    def get_data_count(cls, agent_type: str, data_path: str) -> int:
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"agent_data_path does not exist: {data_path}")
        if not os.path.isdir(data_path):
            raise ValueError(
                f"agent_data_path must be a directory for agent_type="
                f"{agent_type!r}: {data_path}")
        return len(_list_txt_stems(data_path))

    @staticmethod
    def _parse_chunk_prompt(prompt: str, data_path: str,
                            agent_idx: int | None = None) -> tuple[str, int]:
        if agent_idx is not None:
            stems = _list_txt_stems(data_path)
            if not stems:
                raise ValueError(f"No .txt files found under {data_path}")
            idx = max(0, min(agent_idx, len(stems) - 1))
            return stems[idx], CHUNK_SIZE
        if "file_name:" in prompt:
            file_name = prompt.split("file_name:")[1].split(";")[0].strip()
            if file_name:
                return file_name, CHUNK_SIZE
        idx = _AgentParserBase._get_index_from_prompt(prompt)
        stems = _list_txt_stems(data_path)
        if not stems:
            raise ValueError(f"No .txt files found under {data_path}")
        idx = max(0, min(idx, len(stems) - 1))
        return stems[idx], CHUNK_SIZE

    def _get_chunks(self, file_name: str, chunk_size: int) -> list[str]:
        data_path = self.dataset_config.require_data_path()
        if not os.path.isdir(data_path):
            raise ValueError(
                f"agent_data_path must be a directory for chunk workflows: "
                f"{data_path}")

        cache_dir = self.dataset_config.cache_dir
        cache_path = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, f"{file_name}_cs{chunk_size}.json")
            if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
                try:
                    with open(cache_path, "r", encoding="utf-8") as f:
                        chunks = json.load(f)
                    if isinstance(chunks, list) and len(chunks) > 0:
                        return chunks
                except (json.JSONDecodeError, OSError):
                    pass
                try:
                    os.remove(cache_path)
                except OSError:
                    pass

        try:
            from langchain_community.document_loaders import TextLoader
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError:
            try:
                from langchain.document_loaders import TextLoader
                from langchain.text_splitters import RecursiveCharacterTextSplitter
            except ImportError as exc:
                raise ImportError(
                    "langchain is required for chunk-based agent workflows. "
                    "Please install: pip install langchain langchain_community "
                    "langchain-text-splitters") from exc

        src_path = os.path.join(data_path, f"{file_name}.txt")
        loader = TextLoader(src_path)
        docs = loader.load()

        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=self.tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=0,
        )
        split_docs = text_splitter.split_documents(docs)
        chunks = [doc.page_content for doc in split_docs]

        if cache_path is not None:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False)

        return chunks

    def _build_from_source(self) -> ParseResult:
        data_path = self.dataset_config.require_data_path()
        if isinstance(self.prompt, str):
            prompt = self.prompt
        else:
            prompt = ""
        file_name, chunk_size = self._parse_chunk_prompt(
            prompt, data_path, agent_idx=self.agent_idx)
        chunks = self._get_chunks(file_name, chunk_size)
        wf = self._get_workflow(self.taskflow_path)
        return wf.build(self.app_id, {}, segments=chunks)

    def parse(self) -> ParseResult:
        return self._build_from_source()


class AgentParser:
    """Facade that dispatches to DefaultAgentParser or CustomAgentParser."""

    def __init__(
        self,
        agent_type: str,
        prompt: Union[str, list[str]],
        app_id: str,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
        dataset_config: AgentDatasetConfig | None = None,
        taskflow_path: str | None = None,
        agent_idx: int | None = None,
    ) -> None:
        config = dataset_config or AgentDatasetConfig()
        path = taskflow_path or default_taskflow_path(
            AGENT_TYPE_TASKFLOW[agent_type])
        parser_cls = (DefaultAgentParser
                      if config.default_data else CustomAgentParser)
        self._parser = parser_cls(
            agent_type=agent_type,
            prompt=prompt,
            app_id=app_id,
            tokenizer=tokenizer,
            dataset_config=config,
            taskflow_path=path,
            agent_idx=agent_idx,
        )

    def parse(self) -> ParseResult:
        return self._parser.parse()
