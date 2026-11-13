"""GPU expert-slot cache with pluggable replacement policy (FIFO / LRU / Belady) and the replacement
MoE forward for Gemma-4 (`layer.experts`).

Access model
------------
Every MoE layer sees a sequence of *steps*.  A step is the set of experts that must be resident at the
same time:
  * decode   - one step per generated token = the router's top-8 experts for that token
  * prefill  - all prompt tokens are routed at once; the union of their experts is streamed through the
               slots one expert at a time (ascending expert id), i.e. one step of size 1 per expert.
Within a step, the step's experts are *protected* (never evicted to make room for another member of the
same step), which requires k >= top_k (= 8).  Hits are processed before misses inside a step (so LRU
refreshes hits first, then inserts the misses).  simulate.py implements exactly the same semantics, so
live and simulated miss counts must agree.
"""
from __future__ import annotations
import bisect
from collections import OrderedDict
import torch
from torch import nn
from quant import int4_mm, pick_inner_k_tiles

# policies
class Policy:
    name = "base"
    def reset(self): ...
    def on_hit(self, e: int, t: int): ...
    def on_insert(self, e: int, t: int): ...
    def on_evict(self, e: int): ...
    def victim(self, resident, protected, t: int) -> int:
        raise NotImplementedError


class FIFOPolicy(Policy):
    # Evict the expert that was *loaded* earliest (hits do not reorder the queue)
    name = "fifo"
    def __init__(self):
        self.q = OrderedDict()
    def reset(self):
        self.q.clear()
    def on_insert(self, e, t):
        self.q[e] = None
    def on_evict(self, e):
        self.q.pop(e, None)
    def victim(self, resident, protected, t):
        for e in self.q:  # oldest first
            if e not in protected:
                return e
        raise RuntimeError("no evictable expert (k < experts per step?)")

class LRUPolicy(FIFOPolicy):
    # Evict the least-recently *used* expert (a hit moves the expert to the back of the queue)
    name = "lru"
    def on_hit(self, e, t):
        self.q.move_to_end(e)

class BeladyPolicy(Policy):
    """Optimal offline policy (MIN): evict the resident expert whose next use is farthest in the future.
    Needs the future access sequence of this layer: list of steps (iterables of expert ids)."""
    name = "belady"
    def __init__(self, future_steps=None):
        self.uses: dict[int, list[int]] = {}
        if future_steps is not None:
            self.set_future(future_steps)
    def set_future(self, steps):
        self.uses = {}
        for t, s in enumerate(steps):
            for e in s:
                self.uses.setdefault(int(e), []).append(t)
    def next_use(self, e, t):
        u = self.uses.get(e)
        if not u:
            return float("inf")
        i = bisect.bisect_right(u, t)
        return u[i] if i < len(u) else float("inf")

    def victim(self, resident, protected, t):
        best, best_nu = None, -1.0
        for e in sorted(resident):  # sorted -> deterministic tie-break (lowest id)
            if e in protected:
                continue
            nu = self.next_use(e, t)
            if nu > best_nu:
                best, best_nu = e, nu
        if best is None:
            raise RuntimeError("no evictable expert")
        return best

def make_policy(name: str, future_steps=None) -> Policy:
    name = name.lower()
    if name == "fifo":
        return FIFOPolicy()
    if name == "lru":
        return LRUPolicy()
    if name == "belady":
        return BeladyPolicy(future_steps)
    raise ValueError(f"unknown policy {name}")


# recorder --
class Recorder:
    # Shared, mutable run state that every layer's cache reads/writes
    def __init__(self, n_layers: int):
        self.n_layers = n_layers
        self.reset()

    def reset(self):
        self.phase = "prefill"  # "prefill" | "decode"
        self.decode_step = -1
        self.steps = [[] for _ in range(self.n_layers)]  # per layer: full step sequence (routing trace)
        self.decode_topk = []  # per decode step: [n_layers][top_k]  (router order)
        self.decode_misses = []  # per decode step: [n_layers] miss counts
        self.prefill_misses = [0] * self.n_layers
        self.prefill_accesses = [0] * self.n_layers
        self.oracle_mismatch = 0
        self.copy_bytes = 0
        self.copy_count = 0
        self.capture_topk = None  # set to [[] for each layer] to record per-token routing (trace mode)

    def begin_decode_step(self, i):
        self.phase = "decode"
        self.decode_step = i
        self.decode_topk.append([None] * self.n_layers)
        self.decode_misses.append([0] * self.n_layers)


# layer cache -
class SlotBook:
    # Pure bookkeeping of k slots + replacement policy (shared by the live GPU cache and the simulator)
    def __init__(self, k: int, policy: Policy):
        self.k = k
        self.policy = policy
        self.reset()

    def reset(self):
        self.slot_of: dict[int, int] = {}  # expert -> slot
        self.expert_in_slot = [-1] * self.k  # slot -> expert
        self.free = list(range(self.k))[::-1]
        self.t = -1  # step counter of this layer
        self.policy.reset()

    def access_step(self, experts: list[int]):
        """Bookkeeping only.  
        Returns (slot per expert, [(expert, slot)] that must be loaded)."""
        self.t += 1
        t = self.t
        protected = set(experts)
        slots = [None] * len(experts)
        misses = []
        for i, e in enumerate(experts):  # hits first
            s = self.slot_of.get(e)
            if s is not None:
                slots[i] = s
                self.policy.on_hit(e, t)
            else:
                misses.append(i)
        loads = []
        for i in misses:
            e = experts[i]
            if self.free:
                s = self.free.pop()
            else:
                v = self.policy.victim(self.slot_of.keys(), protected, t)  # queue out
                s = self.slot_of.pop(v)
                self.policy.on_evict(v)
            self.slot_of[e] = s  # queue in
            self.expert_in_slot[s] = e
            self.policy.on_insert(e, t)
            slots[i] = s
            loads.append((e, s))
        return slots, loads

class ExpertSlotCache(SlotBook):
    # k fixed GPU slots for one MoE layer, each shaped like one expert (flat byte buffer)
    def __init__(
        self, layer_idx: int, k: int, source, policy: Policy, device, copy_stream: torch.cuda.Stream, recorder: Recorder
    ):
        self.layer_idx = layer_idx
        self.source = source  # [E, B] uint8 on CPU (pinned tensor, or pageable memmap wrapper)
        self.pinned = source.is_pinned()
        self.n_experts, self.nbytes = source.shape
        self.slots = torch.empty((k, self.nbytes), dtype=torch.uint8, device=device)
        self.copy_stream = copy_stream
        self.rec = recorder
        super().__init__(k, policy)

    def issue_loads(self, loads):
        # Copy missed experts into their slots: async on a side stream when the source is pinned
        if not loads:
            return None
        self.rec.copy_count += len(loads)
        self.rec.copy_bytes += len(loads) * self.nbytes
        self.copy_stream.wait_stream(torch.cuda.current_stream())  # never overwrite a slot still being read
        with torch.cuda.stream(self.copy_stream):
            if self.pinned:  # pinned: direct async DMA
                for e, s in loads:
                    self.slots[s].copy_(self.source[e], non_blocking=True)
            else:  # pageable: bounce through pinned buffers,
                ring = self.source.ring  # host memcpys run in parallel threads
                staged = ring.stage_many([self.source.mm[e] for e, _ in loads])
                for (e, s), (j, buf) in zip(loads, staged):
                    self.slots[s].copy_(buf, non_blocking=True)
                    bev = torch.cuda.Event()
                    bev.record(self.copy_stream)
                    ring.mark(j, bev)
            ev = torch.cuda.Event()
            ev.record(self.copy_stream)
        return ev


# compute
_WS = {}

def _scale_workspace(H, I, device, rows=8):
    """One (scale, zero) workspace shared by all layers (they run one after another on the same stream).
    Rows 0..7 hold the experts of the current step; the zero half is written once."""
    key = (H, I, str(device))
    if key not in _WS:
        sg = torch.zeros((rows, H // 32, 2 * I, 2), dtype=torch.bfloat16, device=device)
        sd = torch.zeros((rows, I // 32, H, 2), dtype=torch.bfloat16, device=device)
        _WS[key] = (sg, sd)
    return _WS[key]

class OffloadedExperts(nn.Module):
    """Drop-in replacement for Gemma4TextExperts: forward(hidden [N,H], top_k_index [N,K], top_k_weights [N,K]).
    Expert math runs straight from the slot bytes with the fused int4 (tinygemm) kernel."""
    def __init__(self, cache: ExpertSlotCache, hidden: int, inter: int, act_fn, layout):
        super().__init__()
        self.cache = cache
        self.hidden, self.inter = hidden, inter
        self.act_fn = act_fn
        self.lay = layout
        self.oracle = None  # optional full per-layer step list (replay check)
        H, I = hidden, inter
        t1, t2 = pick_inner_k_tiles(H), pick_inner_k_tiles(I)
        self.gu_shape = (2 * I // 8, H // (t1 * 16), 32, t1 // 2)
        self.dn_shape = (H // 8, I // (t2 * 16), 32, t2 // 2)
        self.gu_d_shape = (H // 32, 2 * I)
        self.dn_d_shape = (I // 32, H)
        Lay = layout
        # per-slot weight views never change -> build them once
        sl = cache.slots
        self.views = [
            (
                sl[s, Lay["gu_p"][0] : Lay["gu_p"][1]].view(torch.int32).view(self.gu_shape),
                sl[s, Lay["dn_p"][0] : Lay["dn_p"][1]].view(torch.int32).view(self.dn_shape),
            )
            for s in range(cache.k)
        ]
        self.dpart = sl[:, Lay["gu_d"][0] : Lay["dn_d"][1]]  # fp16 scales of every slot (gu_d | dn_d)
        self.ng = (Lay["gu_d"][1] - Lay["gu_d"][0]) // 2  # number of gu scales
        self.ws = _scale_workspace(H, I, sl.device)

    def _views(self, s):
        return self.views[s]

    def _scales(self, slot_ids, dev, row0=0):
        """(scale, zero) tensors for the given slots, written into rows [row0, row0+m) of a shared, persistent
        workspace whose zero half is pre-filled: [m, H/32, 2I, 2], [m, I/32, H, 2] bf16."""
        m = len(slot_ids)
        if m > 1:
            rows = self.dpart.index_select(0, torch.tensor(slot_ids, device=dev))
        else:
            rows = self.dpart[slot_ids[0] : slot_ids[0] + 1].contiguous()
        rows = rows.view(torch.float16)
        sg, sd = self.ws
        sg = sg[row0 : row0 + m]
        sd = sd[row0 : row0 + m]
        sg[..., 0].copy_(rows[:, : self.ng].view(m, *self.gu_d_shape))  # fp16 -> bf16 inside the copy kernel
        sd[..., 0].copy_(rows[:, self.ng :].view(m, *self.dn_d_shape))
        return sg, sd

    def _expert(self, x2d, s, sz_gu, sz_dn):
        gu_p, dn_p = self._views(s)
        gu = int4_mm(x2d, gu_p, sz_gu)
        gate, up = gu.chunk(2, dim=-1)
        return int4_mm((self.act_fn(gate) * up).contiguous(), dn_p, sz_dn)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        rec = self.cache.rec
        L = self.cache.layer_idx
        idx_cpu = top_k_index.to("cpu")  # sync point: routing is needed on the host
        if rec.capture_topk is not None:  # routing-trace mode: keep every token's top-k
            rec.capture_topk[L].append(idx_cpu.numpy().astype("uint8"))
        x = hidden_states.to(torch.bfloat16)
        if hidden_states.shape[0] == 1 and rec.phase == "decode":
            out = self._decode(x, idx_cpu[0].tolist(), top_k_weights, L, rec)
        else:
            out = self._prefill(x, top_k_index, top_k_weights, idx_cpu, L, rec)
        return out.to(hidden_states.dtype)

    def _check_oracle(self, step):
        if self.oracle is not None:
            t = self.cache.t + 1
            if t >= len(self.oracle) or tuple(self.oracle[t]) != tuple(step):
                self.cache.rec.oracle_mismatch += 1

    # ---- one token: one step, all top-k experts co-resident
    def _decode(self, x, experts, w, L, rec):
        c = self.cache
        # canonical access order (ascending expert id) -> identical to the recorded trace / simulator
        order = sorted(range(len(experts)), key=lambda i: experts[i])
        step = tuple(experts[i] for i in order)
        self._check_oracle(step)
        sl, loads = c.access_step(list(step))
        slots = [None] * len(experts)
        for j, i in enumerate(order):
            slots[i] = sl[j]
        rec.steps[L].append(step)
        rec.decode_topk[rec.decode_step][L] = list(experts)
        rec.decode_misses[rec.decode_step][L] = len(loads)
        ev = c.issue_loads(loads)
        loaded = {s for _, s in loads}
        hit_pos = [i for i, s in enumerate(slots) if s not in loaded]
        miss_pos = [i for i, s in enumerate(slots) if s in loaded]
        ys = [None] * len(experts)
        # hits are computed while the missed experts are still in flight on the copy stream
        for group, row0 in ((hit_pos, 0), (miss_pos, len(hit_pos))):
            if not group:
                continue
            if group is miss_pos and ev is not None:
                torch.cuda.current_stream().wait_event(ev)
            sg, sd = self._scales([slots[i] for i in group], x.device, row0)
            for j, i in enumerate(group):
                ys[i] = self._expert(x, slots[i], sg[j], sd[j])
        # combine in router order regardless of which experts hit/missed -> policy-independent numerics
        y = torch.cat(ys, dim=0).float()  # [8, H]
        return (w[0].float() @ y).unsqueeze(0)

    # ---- many tokens: stream the union of experts through the slots, one expert at a time
    def _prefill(self, x, top_k_index, top_k_weights, idx_cpu, L, rec):
        c = self.cache
        n, K = top_k_index.shape
        # every (token, k-position) pair is written exactly once -> no atomics, deterministic
        ybuf = torch.empty((n, K, self.hidden), dtype=torch.bfloat16, device=x.device)
        for e in torch.unique(idx_cpu).tolist():  # ascending expert id
            self._check_oracle((e,))
            slots, loads = c.access_step([e])
            rec.steps[L].append((e,))
            rec.prefill_accesses[L] += 1
            rec.prefill_misses[L] += len(loads)
            ev = c.issue_loads(loads)
            if ev is not None:
                torch.cuda.current_stream().wait_event(ev)
            tok, kpos = torch.where(top_k_index == e)
            sg, sd = self._scales([slots[0]], x.device)
            ybuf[tok, kpos] = self._expert(x[tok].contiguous(), slots[0], sg[0], sd[0])
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        for a in range(0, n, 512):  # chunked weighted sum over the K experts
            b = min(n, a + 512)
            out[a:b] = torch.einsum("nk,nkh->nh", top_k_weights[a:b].float(), ybuf[a:b].float())
        return out