from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.core.sched.interface import SchedulerInterface
from vllm.v1.request import Request
from queue import PriorityQueue
from vllm.v1.core.sched.request_queue import PriorityRequestQueue
import sys
import copy
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from typing import Optional


CONSTRAINTS_FORMULAS: dict[tuple[str, str], tuple[float, float]] = {
    ("low", "qwen"): (28088, 14044),
    ("low", "llama"): (70002, 23334),
    ("high", "qwen"): (42336, 14112),
    ("high", "llama"): (42426, 14142),
}
_DEFAULT_CONSTRAINTS_FORMULA = (162620, 32524)
BLOCK_SIZE=128


class AgentScheduler():
    def __init__(self, kv_cache_manager: KVCacheManager)->None:
        self.requests = dict[str, Request]()
        self.successors = dict[str, list[str]]()
        self.apps = dict[str, PriorityRequestQueue]()
        self.app_priorities: dict[str, int] = {}
        self.waited_update_prompts = dict[str, [list[int],str]]()
        self.scheduling_requests = list[str]()
        self.finished_req_ids: set[str] = set()
        self.all_finished_req_ids: set[str] = set()
        self.kv_cache_manager = kv_cache_manager
        self.slo = ""
        self.model = ""

    def get_num_unfinished_requests(self) -> int:
        return len(self.requests)
    
    def check_request_state(self, req_id: str, num_scheduled_tokens: int) -> str:
        req = self.requests[req_id]
        if req.get_first_placeholder_idx()[0]!=-1:
            return "prefill"
        prompt_length = 0
        for elem in req.prompt_token_ids:
            if isinstance(elem, str):
                assert "prompt error"
            prompt_length = prompt_length+len(elem)
        if prompt_length > req.num_computed_tokens- num_scheduled_tokens:
            return "prefill"
        else:
            return "running"
    
    def has_unfinished_requests(self) -> bool:
        return self.get_num_unfinished_requests() > 0
    
    def has_finished_requests(self) -> bool:
        """Returns True if there are finished requests that need to be cleared."""
        return len(self.finished_req_ids) > 0
    
    def has_requests(self) -> bool:
        """Returns True if there are unfinished requests, or finished requests
        not yet returned in SchedulerOutputs."""
        return self.has_unfinished_requests() or self.has_finished_requests()
    
    def get_critical_priority_in_app(self, app_id: str):
        p_priority = sys.maxsize
        d_priority = -1
        for request in self.apps[app_id]:
            if request.is_decode_request():
                d_priority = max(d_priority, request.priority)
            else:
                p_priority = min(p_priority, request.priority)
        if d_priority != -1:
            return d_priority
        return p_priority        
        
    def get_preempt_req(self, black_list: Optional[list[Request]] = None) -> Request:
        highest_diff = -1
        preempt_req = None
        if black_list is None:
            black_list = []
        for app_id, app in self.apps.items():
            priority = self.get_critical_priority_in_app(app_id)
            for req in reversed(app):
                if req.is_running_request() and req not in black_list:
                    if req.priority-priority > highest_diff:
                        highest_diff = req.priority-priority
                        preempt_req = req
                    break
        assert(preempt_req is not None, "error, no preemptable request found")
        return preempt_req

    def is_running(self, req: Request) -> bool:
        if req.get_first_placeholder_idx()[0]!=-1:
            return False
        prompt_length = 0
        for elem in req.prompt_token_ids:
            if isinstance(elem, str):
                assert "prompt error"
            prompt_length = prompt_length+len(elem)
        if prompt_length > req.num_computed_tokens:
            return False
        else:
            return True
    
    def get_preempt_req_fcfs(self, black_list: Optional[list[Request]] = None) -> Request:
        highest_diff = -1
        preempt_req = None
        flag = False
        counter = 0
        if black_list is None:
            black_list = []
        for app_id, app in list(self.apps.items()):
            for req in reversed(app):
                if self.is_running(req) and req not in black_list:
                    if not flag:
                        preempt_req = req
                        flag = True
                    counter = counter + 1
        if counter > 1:
            return preempt_req            
        for app_id, app in list(self.apps.items()):
            for req in reversed(app):
                if req.is_running_request() and req not in black_list:
                    return req
    def remove_preempted_req(self, req_id: str):
        if req_id in self.scheduling_requests:
            self.scheduling_requests.remove(req_id)
        return
    
    def constraints_for_batch(self, batch: int) -> float:
        numerator, offset = CONSTRAINTS_FORMULAS.get(
            (self.slo, self.model), _DEFAULT_CONSTRAINTS_FORMULA
        )
        return numerator / batch - offset
    
    def check_state(self, total_seq: int,
                    total_batch: int) -> tuple[bool, int]:
        batch = max(1, (total_batch + BLOCK_SIZE - 1) // BLOCK_SIZE)
        max_seq = self.constraints_for_batch(batch)
        if total_seq >= max_seq:
            while batch > 1 and total_seq >= self.constraints_for_batch(batch):
                batch -= 1
            return False, batch * BLOCK_SIZE
        return True, batch * BLOCK_SIZE
        
        
    def delete_request_from_scheduling(self, request: Request):
        self.scheduling_requests.remove(request.req_id)
        return
    
    def delete_requests(self, request_ids: list[str]):
        for request_id in request_ids:
            if request_id in self.requests:
                app_id = self.requests[request_id].app_id
                self.apps[app_id].remove_request(self.requests[request_id])
                del self.requests[request_id]
            if request_id in self.scheduling_requests:
                self.scheduling_requests.remove(request_id)
            if request_id not in self.finished_req_ids:
                self.finished_req_ids.add(request_id)
                self.all_finished_req_ids.add(request_id)
            
    
    def is_critical(self, req: Request):
        # partial prefill
        if req.get_first_placeholder_idx()[0]!=-1:
            return "max"
        prompt_length = 0
        for elem in req.prompt_token_ids:
            if isinstance(elem, str):
                assert "prompt error"
            prompt_length = prompt_length+len(elem)
        if prompt_length > req.num_computed_tokens:
            if not req.has_placeholder:
                if req.num_computed_tokens==0:
                    return "new_req"
                else:
                    return "max"
            else:
                return "min"
        else:
            return "min"
        
    def get_flag(self):
        flag = False
        for app_id, app in self.apps.items():
            for req in app:
                if req.is_schedulable():
                    if self.is_critical(req) == "new_req":
                        return False
                    if self.is_critical(req) == "min":
                        flag = True
                    break
        if flag:
            return True
        return False
        
    def schedule(self, budget: int):
        add_new_requests_list = []
        add_running_requests_list = []
        del_requests_list = []
        schedule_list = list[str]()
        scheduled_app_dict = dict[str, list[Request]]()
        check = self.get_flag()
        initial_budget = budget
        total_seq = 0
        total_batch = 0
        new_budget = 0
        while budget > 0:
            if total_batch!=0:
                check_state_flag, new_budget = self.check_state(total_seq, total_batch)
                if check and not check_state_flag:
                    break
            self.update_app_priorities()
            for app_id in self._sorted_app_ids():
                app = self.apps[app_id]
                if not app:
                    continue
                # Find the first schedulable request in the queue
                request = None
                for req in app:
                    if req.is_schedulable():
                        request = req
                        app.remove_request(request)
                        if scheduled_app_dict.get(app_id) is None:
                            scheduled_app_dict[app_id] = []
                        scheduled_app_dict[app_id].append(request)
                        break
                if request is None:
                    continue
                schedule_list.append(request.request_id)
                num_computed_tokens = request.num_computed_tokens
                if request.num_computed_tokens == 0:
                    add_new_requests_list.append(self.requests[request.request_id])
                    new_computed_blocks, num_new_local_computed_tokens = \
                        self.kv_cache_manager.get_computed_blocks(
                            request)
                    num_computed_tokens = num_new_local_computed_tokens
                elif request.request_id not in self.scheduling_requests:
                    add_running_requests_list.append(self.requests[request.request_id])
                num_new_tokens = (request.num_tokens_with_spec +
                            request.num_output_placeholders - num_computed_tokens)
                if num_new_tokens > budget:
                    request.set_last_flag()
                num_new_tokens = min(num_new_tokens, budget)      
                budget -= num_new_tokens
                total_seq += num_computed_tokens
                total_batch += num_new_tokens
                check_state_flag, new_budget = self.check_state(total_seq, total_batch)
                if check and not check_state_flag:
                    break
                if budget <= 0:
                    break
            if budget <= 0:
                break
            if total_batch != 0:
                check_state_flag, new_budget = self.check_state(total_seq, total_batch)
                if check and not check_state_flag:
                    break
            if not any(req.is_schedulable() for app in self.apps.values() for req in app):
                break
        for request_id in self.scheduling_requests:
            if request_id not in schedule_list:
                if request_id in self.requests:
                    request = self.requests[request_id]
                    del_requests_list.append(request)
        for app_id in scheduled_app_dict:
            if self.apps.get(app_id) is None:
                self.apps[app_id] = PriorityRequestQueue()
            for req in scheduled_app_dict[app_id]:
                self.apps[app_id].add_request(req)
        self.scheduling_requests = schedule_list
        
        self.finished_req_ids = set()
        final_budget = new_budget if check else initial_budget
        
        return add_new_requests_list, add_running_requests_list, del_requests_list, final_budget
        
    def add_request(self, request: Request)->int:
        if self.model == "" or self.slo == "":
            self.model = request.model_name
            self.slo = request.slo_type
        self.requests[request.request_id] = request
        self.successors[request.request_id] = request.successors if request.successors is not None else []
        if request.app_id not in self.apps:
            self.apps[request.app_id] = PriorityRequestQueue()
            self.app_priorities[request.app_id] = 2
        self.apps[request.app_id].add_request(request)
        return request.budget
        
    def update_requests(self, output: ModelRunnerOutput):
        if self.waited_update_prompts:
            for successor_id, (waited_update_prompt, req_id) in list(self.waited_update_prompts.items()):
                waited_update_prompt = self.requests[successor_id].update_prompts(
                    req_id, waited_update_prompt, (req_id in self.all_finished_req_ids) and (req_id not in output.req_ids))
                if len(waited_update_prompt) > 0:
                    self.waited_update_prompts[successor_id] = [waited_update_prompt, req_id]
                else:
                    self.waited_update_prompts.pop(successor_id)
        for i, req_id in enumerate(output.req_ids):
            output_token_ids = output.sampled_token_ids[i]
            successor_ids = self.successors.get(req_id, [])
            if successor_ids is None:
                continue
            for successor_id in successor_ids:
                if successor_id in self.waited_update_prompts:
                    waited_update_prompt, waited_req_id = self.waited_update_prompts[successor_id]
                    waited_update_prompt.extend(output_token_ids)
                    new_output_token_ids = waited_update_prompt
                else:
                    new_output_token_ids = list(output_token_ids)
                if successor_id in self.requests and self.requests[successor_id].is_placeholder_req(req_id):
                    waited_update_prompt = self.requests[successor_id].update_prompts(req_id, new_output_token_ids, req_id in self.all_finished_req_ids)
                    if len(waited_update_prompt) > 0:
                        self.waited_update_prompts[successor_id] = [waited_update_prompt, req_id]
                    elif successor_id in self.waited_update_prompts:
                        self.waited_update_prompts.pop(successor_id)
                elif successor_id not in self.requests:
                    self.waited_update_prompts[successor_id] = [new_output_token_ids, req_id]
                else:
                    assert "error, cannot find legal successor"
        for req in self.requests.values():
            req.unset_last_flag()

    def get_app_priority(self, req: Request, app_id: int) -> int:
        if req.get_first_placeholder_idx()[0]!=-1:
            critical_priority = self.get_critical_priority_in_app(app_id)
            diff = req.priority-critical_priority
            return diff+3
        prompt_length = 0
        for elem in req.prompt_token_ids:
            if isinstance(elem, str):
                assert "prompt error"
            prompt_length = prompt_length+len(elem)
        if prompt_length > req.num_computed_tokens:
            if not req.has_placeholder:
                return 2
            else:
                return 1
        else:
            return 0
        
    def update_app_priorities(self):
        for app_id, app in self.apps.items():
            for req in app:
                if req.is_schedulable():
                    self.app_priorities[app_id] = self.get_app_priority(req, app_id)
                    break
        return
                
    def _sorted_app_ids(self) -> list[str]:
        return sorted(
            self.apps.keys(),
            key=lambda aid: self.app_priorities.get(aid, 0),
        )
            
        
