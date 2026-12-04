# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


class AsyncScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # reusable read-only placeholder list for speculative decoding.
        self._spec_token_placeholders: list[int] = [-1] * self.num_spec_tokens
        self.pp_size = self.parallel_config.pipeline_parallel_size
        # Only XPU can disable PP decode microbatching via VLLM_XPU_PP_MICROBATCH.
        self.decode_stagger = self.pp_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            self.decode_stagger = 1
        # Cross-batch drafter microbatches: decoding requests are partitioned
        # into `num_drafter_groups` groups that take turns in the forward passes
        # (aligned to `current_step % num_drafter_groups`), so the drafts of one
        # group are computed while the other groups verify.
        spec = self.vllm_config.speculative_config
        self.num_drafter_groups = 1
        if spec is not None and spec.drafter_endpoint:
            self.num_drafter_groups = spec.drafter_microbatches
        if self.num_drafter_groups > 1 and (
            self.pp_size > 1 or not self.use_v2_model_runner
        ):
            raise NotImplementedError(
                "drafter_microbatches > 1 requires pipeline_parallel_size=1 "
                "and the V2 model runner."
            )

    def _drafter_group_sizes(self) -> list[int]:
        sizes = [0] * self.num_drafter_groups
        for req in self.running:
            if req.is_prefill_chunk:
                continue
            group = req.drafter_group
            if group is not None:
                sizes[group] += 1
        return sizes

    def _join_drafter_group(self, request: Request) -> None:
        """Assign a newly decoding request to the smallest microbatch group."""
        num_groups = self.num_drafter_groups
        sizes = self._drafter_group_sizes()
        step = self.current_step + 1
        if sum(sizes) == 0:
            # Nobody is decoding: run in the very next step, without an empty
            # bubble, as the group whose turn that step is. (As any other
            # group, the requests that join in the same step would be lined
            # up against a group that runs out of turn.)
            group = step % num_groups
        else:
            group = min(range(num_groups), key=sizes.__getitem__)
        request.drafter_group = group
        request.next_decode_eligible_step = step + (group - step) % num_groups

    def _rebalance_drafter_groups(self, scheduled_decode_reqs: list[Request]) -> None:
        """Keep microbatch sizes within 1 request of each other as requests
        finish unevenly."""
        if not scheduled_decode_reqs:
            return
        num_groups = self.num_drafter_groups
        sizes = self._drafter_group_sizes()
        if sum(sizes) < num_groups:
            for req in scheduled_decode_reqs:
                req.next_decode_eligible_step = self.current_step + 1
            return
        here = self.current_step % num_groups
        while True:
            smallest = min(range(num_groups), key=sizes.__getitem__)
            if sizes[here] - sizes[smallest] < 2 or not scheduled_decode_reqs:
                break
            req = scheduled_decode_reqs.pop()
            req.drafter_group = smallest
            base = self.current_step + num_groups
            req.next_decode_eligible_step = base + (smallest - base) % num_groups
            sizes[here] -= 1
            sizes[smallest] += 1

    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        request.drafter_group = None
        request.next_decode_eligible_step = 0
        super()._preempt_request(request, timestamp, drop_stale_output)

    def _handle_stopped_request(self, request: Request) -> bool:
        finished = super()._handle_stopped_request(request)
        if not finished:
            request.drafter_group = None
            request.next_decode_eligible_step = 0
        return finished

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        # Use the latest num of scheduled draft tokens in next step as placeholder.
        self._spec_token_placeholders = [
            -1
        ] * scheduler_output.num_spec_tokens_to_schedule
        continuing_decode_reqs: list[Request] = []
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.is_prefill_chunk:
                continue

            scheduler_output.pending_structured_output_tokens |= (
                request.use_structured_output and request.num_output_placeholders > 0
            )
            # The request will generate num_sampled_tokens_per_step new tokens
            # plus num_spec_tokens in this scheduling step. Diffusion has no AR
            # bonus token (num_sampled_tokens_per_step == 0) — only the canvas
            # (spec) tokens.
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            request.num_output_placeholders += (
                self.num_sampled_tokens_per_step + cur_num_spec_tokens
            )
            # Add placeholders for the new draft/spec tokens.
            # We will update the actual spec token ids in the worker process.
            request.spec_token_ids = self._spec_token_placeholders

            if self.use_v2_model_runner:
                if self.num_drafter_groups > 1:
                    if request.drafter_group is None:
                        self._join_drafter_group(request)
                    else:
                        request.drafter_group = (
                            self.current_step % self.num_drafter_groups
                        )
                        request.next_decode_eligible_step = (
                            self.current_step + self.num_drafter_groups
                        )
                        continuing_decode_reqs.append(request)
                else:
                    # Set the next step index in which this request is eligible to be
                    # scheduled for decode (for PP microbatching).
                    request.next_decode_eligible_step = (
                        self.current_step + self.decode_stagger
                    )
        if self.use_v2_model_runner and self.num_drafter_groups > 1:
            self._rebalance_drafter_groups(continuing_decode_reqs)

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        status_before_update = request.status
        new_token_ids, stopped = super()._update_request_with_output(
            request, new_token_ids
        )

        # Placeholders were zeroed at preemption; a stale delivery must not
        # decrement them (it would underflow).
        if not is_stale:
            request.num_output_placeholders -= len(new_token_ids)
            assert request.num_output_placeholders >= 0

        # Cache the new tokens. Preempted requests should be skipped.
        if status_before_update == RequestStatus.RUNNING:
            self.kv_cache_manager.cache_blocks(
                request, request.num_computed_tokens - request.num_output_placeholders
            )
        return new_token_ids, stopped
