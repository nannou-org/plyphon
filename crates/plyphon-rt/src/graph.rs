//! A live synth instance - plyphon's port of scsynth's `Graph`.
//!
//! A `Graph` is constructed on the audio thread from a shared [`GraphDef`] (see
//! [`crate::world::World`]). It owns one graph-pool allocation - its block [`Region`] - holding the
//! per-instance *mutable* state: the unit state arena, the control wires (parameters and
//! control-rate unit outputs), and the per-parameter control-bus map. Units whose memory is sized
//! from live inputs (a delay's `maxdelaytime`) allocate it separately from the World's unit pool on
//! the first block, as scsynth's constructors call `RTAlloc`; the graph holds those handles in its
//! [`AuxSlots`]. The immutable plan (vtable, wiring, layout) is shared via `Arc<GraphDef>`.
//!
//! Audio wire buffers and per-unit output scratch are *not* in the block: they are World-owned, fixed
//! at boot, and reused across graphs (matching scsynth's `mWireBufSpace`), threaded in via `Block`.
//!
//! The process loop avoids scsynth's aliasing raw `float*` wires while staying `unsafe`-free: it
//! carves the block into its disjoint state/control/param-map spans in one `get_disjoint_mut` call,
//! and each unit writes into the shared scratch (disjoint from its inputs), which the loop then
//! publishes into the wires. Allocated unit memory lives in a *separate* pool, so a unit's region is
//! borrowed from it while the block's spans stay borrowed from the graph pool.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;

use bytemuck::{cast_slice, cast_slice_mut};
use rt_alloc::{Align64, Region, RtPool};

use crate::command::{ControlRef, Reply};

use plyphon_dsp::buffer::BufferTable;
use plyphon_dsp::bus::Buses;
use plyphon_dsp::fft::FftTables;
use plyphon_dsp::math;
use plyphon_dsp::ops;
use plyphon_dsp::rate::{Rate, RateInfo};
use plyphon_dsp::rng::Rng;
use plyphon_dsp::wavetable::Wavetables;
use plyphon_unit::graphdef::{
    AudioParamState, BlockLayout, ConstructorUnit, GraphDef, LocalBufMeta, ParamSlot, Span,
};
use plyphon_unit::unit::{
    self, Aux, AuxAlloc, DemandAccess, DemandWorld, DoneAction, DoneState, InitCtx, Inputs,
    LocalBufs, LocalBus, NodeMsg, NodeMsgSink, NodeOp, NodeOpKind, NodeOpSink, Outputs, ProcessCtx,
    RgenId, Trigger, TriggerSink,
};

/// The pool type the engine uses: a heap-backed rt-pool of 64-byte-aligned blocks.
pub(crate) type Pool = RtPool<Box<[Align64]>>;

/// One pool-sized unit's allocation within a synth.
enum AuxSlot {
    /// Not allocated yet.
    Unused,
    /// The unit's region in the World's unit pool.
    Live(Region),
    /// The pool could not satisfy the unit's request; the unit is silenced for the rest of its life
    /// (scsynth's `ClearUnitOnMemFailed`).
    Failed,
}

/// A synth's table of unit-pool allocations: one slot per unit that sizes its memory from live
/// inputs when the synth starts ([`GraphDef::num_pool_slots`]).
///
/// Built control-side, so the audio thread never allocates it, and carried in the synth-creation
/// command. When the synth ends its regions return to the unit pool on the audio thread and the
/// table itself goes back to the NRT side to be dropped. Empty (and allocation-free) for synths
/// with no such unit.
pub struct AuxSlots(Box<[AuxSlot]>);

impl AuxSlots {
    /// A table of `len` unallocated slots. An empty table does not allocate.
    pub fn new(len: usize) -> Self {
        if len == 0 {
            return AuxSlots(Box::new([]));
        }
        AuxSlots((0..len).map(|_| AuxSlot::Unused).collect())
    }

    /// Number of slots.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the table has no slots (dropping it frees nothing).
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Return every live region to `pool`, leaving the slots unallocated. Called on the audio thread
    /// when the synth ends (scsynth's unit destructors calling `RTFree`).
    pub(crate) fn release(&mut self, pool: &mut Pool) {
        for slot in self.0.iter_mut() {
            if let AuxSlot::Live(region) = core::mem::replace(slot, AuxSlot::Unused) {
                pool.dealloc(region);
            }
        }
    }
}

/// A pool-sized unit's allocator for one call: its slot and the World's unit pool.
struct PoolSlot<'a> {
    pool: &'a mut Pool,
    slot: &'a mut AuxSlot,
}

impl AuxAlloc for PoolSlot<'_> {
    fn alloc(&mut self, bytes: usize, silence: bool) -> bool {
        match self.slot {
            AuxSlot::Live(_) => true,
            AuxSlot::Failed => false,
            AuxSlot::Unused => match self.pool.alloc(bytes) {
                Some(region) => {
                    *self.slot = AuxSlot::Live(region);
                    true
                }
                None => {
                    if silence {
                        *self.slot = AuxSlot::Failed;
                    }
                    false
                }
            },
        }
    }

    fn bytes(&mut self) -> &mut [u8] {
        match &*self.slot {
            AuxSlot::Live(region) => self.pool.slice_mut(region),
            AuxSlot::Unused | AuxSlot::Failed => &mut [],
        }
    }
}

/// The per-block materials the process loop draws on to assemble each unit's [`ProcessCtx`] and
/// [`InitCtx`]. Built once per control block by the [`World`](crate::world::World) and threaded
/// through the node tree. Its fields are disjoint, so a [`Graph`] can borrow the pool, the shared
/// scratch, and the buses at once.
pub(crate) struct Block<'a> {
    /// The World's audio-rate timing - in particular its block size, which the graph divides by its
    /// own (possibly smaller) block to get the reblock tick count. Each unit's own rate comes from
    /// its [`GraphDef`], not here.
    pub audio: &'a RateInfo,
    /// Shared wavetables.
    pub wavetables: &'a Wavetables,
    /// Shared FFT plans + windows (empty without the `fft` feature).
    pub fft: &'a FftTables,
    /// The World's shared buses.
    pub buses: &'a mut Buses,
    /// The World's shared buffer table.
    pub buffers: &'a mut BufferTable,
    /// The current block counter.
    pub buf_counter: u64,
    /// The rt-pool holding every graph's per-instance block.
    pub pool: &'a mut Pool,
    /// The rt-pool holding the memory units allocate at synth start, sized from live inputs. Separate
    /// from [`pool`](Self::pool) so a unit's region can be borrowed while the block's spans are.
    pub unit_pool: &'a mut Pool,
    /// World-shared audio wire scratch, reused per graph (`max_wire_bufs * block_size` f32).
    pub wire_scratch: &'a mut [f32],
    /// World-shared per-unit output scratch, reused per unit (`max_unit_outputs * block_size` f32).
    pub unit_scratch: &'a mut [f32],
    /// The World's random streams; each graph draws from the one it points at.
    pub rgens: &'a mut [Rng],
    /// World-shared sink for triggers fired this block (`SendTrig`), drained after the tree walk.
    pub triggers: &'a mut Vec<Trigger>,
    /// Cap on triggers per block; pushes past it are dropped so the audio thread never reallocates.
    pub trigger_cap: usize,
    /// World-shared sink for `SendReply` messages emitted this block, drained after the tree walk.
    pub node_msgs: &'a mut Vec<NodeMsg>,
    /// Cap on node messages per block; pushes past it are dropped so the audio thread never reallocates.
    pub node_msg_cap: usize,
    /// World-shared sink for the node ops (`Free`/`Pause` by id, and done actions) one synth emits,
    /// applied by the tree walk once the synth's block is computed.
    pub node_ops: &'a mut Vec<NodeOp>,
    /// Cap on node ops per synth block; pushes past it are dropped so the audio thread never
    /// reallocates.
    pub node_op_cap: usize,
    /// World-shared sink for `/n_trace` dump records emitted this block (empty unless a node is being
    /// traced), drained into the reply ring after the walk.
    pub trace: &'a mut Vec<Reply>,
    /// Cap on trace records per block; pushes past it are dropped so the audio thread never reallocates.
    pub trace_cap: usize,
    /// Pre-allocated records from the groups dumping their traversal this block.
    pub tree_dump: &'a mut Vec<Reply>,
    /// Live synth count when the current synth's block starts (scsynth's `mNumGraphs`), surfaced to
    /// `NumRunningSynths`.
    pub running_synths: usize,
    /// Synths under the current synth's previous sibling if it is a group, else `0`: what done
    /// actions 5 and 11 delete at once (`Group_DeleteAll`, `Group_DeepFreeGraphs`).
    pub prev_group_synths: usize,
    /// As `prev_group_synths`, for the next sibling and done actions 6 and 12.
    pub next_group_synths: usize,
}

/// A live synth instance.
pub struct Graph {
    /// The one graph-pool allocation: `[ state arena | control wires | param maps | ... ]`, grown
    /// on the first block by the storage of each `LocalBuf`.
    block: Region,
    /// Samples of local-buffer storage appended to `block` so far (the length of its `local_bufs`
    /// span, in `f32`s).
    local_samples: u32,
    /// The unit-pool allocations of units that size their memory at synth start.
    aux: AuxSlots,
    /// The shared, immutable compiled def.
    def: Arc<GraphDef>,
    /// The def-table slot the synth was created from (its def name in a tree dump).
    def_id: u32,
    /// Whether the constructor pass has run: every unit's
    /// [`Unit::init`](plyphon_unit::unit::Unit::init), in SynthDef order on the first control
    /// block, before any unit's first calc (scsynth's `Graph_FirstCalc`).
    initialized: bool,
    /// The within-block sample offset at which this synth was created (scsynth's node `mSampleOffset`).
    /// Surfaced to its units' constructors and first calc only, so `OffsetOut` onsets sample-exactly;
    /// 0 for an immediately-created synth.
    sample_offset: usize,
    /// The fractional (sub-sample) part of that creation offset (scsynth's node `mSubsampleOffset`),
    /// in `[0, 1)`; surfaced like `sample_offset`, where a `SubsampleOffset` UGen reads it. 0 for
    /// an immediately-created synth.
    subsample_offset: f32,
    /// Which of the World's random streams this synth draws from (scsynth's `mRGen`): stream 0
    /// until a `RandID` selects another.
    rgen: u32,
}

impl Graph {
    /// Wrap a freshly allocated, initialised block and its def into a live graph, created at
    /// `sample_offset` samples (plus `subsample_offset` fractional samples) into its first control
    /// block (0 unless scheduled mid-block).
    pub(crate) fn new(
        block: Region,
        aux: AuxSlots,
        def: Arc<GraphDef>,
        def_id: u32,
        sample_offset: usize,
        subsample_offset: f32,
    ) -> Self {
        Graph {
            block,
            local_samples: 0,
            aux,
            def,
            def_id,
            initialized: false,
            sample_offset,
            subsample_offset,
            rgen: 0,
        }
    }

    /// Consume the graph, returning its graph-pool block and its unit-pool allocations so the World
    /// can release both on the audio thread.
    pub(crate) fn into_parts(self) -> (Region, AuxSlots) {
        (self.block, self.aux)
    }

    /// Compute one control block for the synth with client id `node_id` (surfaced to side-effecting
    /// units like `SendTrig`): construct every unit if this is the synth's first block, then, if
    /// `calc`, run the block, dumping each unit's I/O if `tracing` (scsynth's `Graph_CalcTrace`).
    /// The node ops the units emit, each done action they request among them, land in
    /// `block.node_ops` in unit order. Returns how many of them the constructors emitted.
    #[must_use]
    pub(crate) fn process(
        &mut self,
        block: &mut Block<'_>,
        node_id: i32,
        calc: bool,
        tracing: bool,
    ) -> usize {
        let rgen = &mut self.rgen;
        let num_rgens = block.rgens.len() as u32;
        let aux_slots = &mut self.aux.0;
        let def = &*self.def;
        let bs = def.block_size();
        let layout = def.layout();

        // Carve the per-graph block into its disjoint spans (proved disjoint once, here, and again
        // only when a `LocalBuf` grows the block on the first block). The calc-unit state and the
        // demand-state arena are separate spans so a calc unit's `&mut` state slot and the `&mut`
        // demand arena (pulled re-entrantly during its `process`) never alias; the `aux` arena is
        // likewise separate so a unit holds its `&mut` state and `&mut` aux slice at once.
        let Some(Spans {
            mut state_arena,
            mut demand_state,
            mut aux_arena,
            mut ctrl,
            mut pmaps,
            mut done_flags,
            mut local_touched,
            mut local_audio,
            mut local_control,
            mut lbuf_meta,
            mut amaps,
            mut lag_state,
            mut audio_state,
            mut lbuf_samples,
        }) = carve(block.pool, &self.block, &layout, self.local_samples)
        else {
            // Unreachable: the layout's spans are contiguous and disjoint by construction.
            return block.node_ops.len();
        };
        // Audio wires and output scratch are World-shared (separate allocations), reused per graph.
        let audio = &mut *block.wire_scratch;
        let scratch = &mut *block.unit_scratch;

        // World block vs this graph's (possibly smaller) block. A reblocked def runs the whole calc
        // list `num_ticks` times per World control block, each tick a shorter `bs`-sample slice; an
        // ordinary def has `num_ticks == 1` (`bs == world_bs`), one pass. Interior wires pack at `bs`
        // and are reused each tick, so interior DSP units are unaware of reblocking; only the bus
        // boundary (`In`/`Out`/`AudioControl`) spans the full World block, sliced per tick.
        let world_bs = block.audio.block_size;
        // The oversample factor (scsynth's `Resample(n)`): the graph's sample rate over the World's,
        // an exact power of two (1 for an ordinary def). The graph ticks `factor`x more often, and the
        // boundary I/O decimates/zero-order-holds by it. `round()` is std-only (unavailable on the
        // wasm target), so route through `math::round`.
        let resample =
            math::round(def.audio_rate().sample_rate / block.audio.sample_rate).max(1.0) as usize;
        let num_ticks = (world_bs / bs).max(1) * resample;
        // The constructor pass runs on the very first tick only; tracked across ticks.
        let first_block = !self.initialized;
        self.initialized = true;
        let mut ctor_ops = block.node_ops.len();
        let mut seen = ctor_ops;

        // The parameter units (scsynth's `Control`, `TrigControl`, `LagControl` and `AudioControl`)
        // at one place in the SynthDef, over one tick: their constructors' single sample when
        // `ctor`, else their calc. Each reads its parameter through its map (`mMapControls`): its
        // value slot, a control bus, or the first sample of an audio bus (`mapin[i][0]`).
        let slope_factor = block.audio.slope_factor;
        let buf_counter = block.buf_counter;
        let params = |slot: &ParamSlot,
                      ctor: bool,
                      tick: usize,
                      buses: &Buses,
                      maps: Maps<'_>,
                      ctrl: &mut [f32],
                      audio: &mut [f32],
                      lag_state: &mut [f32],
                      audio_state: &mut [AudioParamState]| {
            // `Control`/`TrigControl`: the mapped value, or 0 from `TrigControl_Ctor`. One computed
            // only in its constructor is left out of the calc.
            let [start, end] = slot.control.map(|i| i as usize);
            for cp in def.control_params()[start..end]
                .iter()
                .filter(|cp| ctor || !cp.ctor_only)
            {
                let value = maps.read(buses, ctrl, cp.param, cp.value_slot);
                ctrl[cp.wire as usize] = if ctor && cp.trig { 0.0 } else { value };
            }
            // `LagControl`: one one-pole step toward the mapped value per World block, on its first
            // tick, flushed with `zapgremlins` so it settles to exactly 0. The constructor seeds the
            // state from the mapped value before its step.
            if tick == 0 {
                let [start, end] = slot.lag.map(|i| i as usize);
                let lags = def.lag_params()[start..end].iter();
                for (lp, y1) in lags.zip(lag_state[start..end].iter_mut()) {
                    if !ctor && lp.ctor_only {
                        continue;
                    }
                    let z = maps.read(buses, ctrl, lp.param, lp.value_slot);
                    if ctor {
                        *y1 = z;
                    }
                    *y1 = ops::zapgremlins(z + lp.b1 * (*y1 - z));
                    ctrl[lp.wire as usize] = *y1;
                }
            }
            // `AudioControl`: the param's audio wire holds its value, ramps across the block to a
            // mapped control bus, or copies this tick's slice of a mapped audio bus.
            let len = if ctor { 1 } else { bs };
            let [start, end] = slot.audio.map(|i| i as usize);
            let audios = def.audio_params()[start..end].iter();
            for (ap, st) in audios.zip(audio_state[start..end].iter_mut()) {
                let dst = &mut audio[ap.wire as usize * bs..][..len];
                let map = maps.get(ap.param);
                // A new map of the `AudioControl`'s output 0 clears the used mark of every output.
                let watched = maps.get(ap.head);
                // The constructor starts the ramp at the mapped value.
                if ctor {
                    st.prev_val = maps.read(buses, ctrl, ap.param, ap.value_slot);
                    st.used = 0;
                    st.prev_bus = watched;
                }
                if st.prev_bus != watched {
                    st.used = 0;
                    st.prev_bus = watched;
                }
                match map {
                    [u32::MAX, u32::MAX] => dst.fill(ctrl[ap.value_slot as usize]),
                    [u32::MAX, bus] => {
                        // As `InFeedback`: a bus written this block is copied and marked used, one
                        // written last block is copied unless it was used then (its writer stopped,
                        // so it reads as silence once), and an older one reads as silence. A
                        // reblocked graph judges the bus on its first tick.
                        let bus = bus as usize;
                        if tick == 0 {
                            let written = |n| unit::audio_in_touched(buses, bus, n);
                            st.age = match buf_counter {
                                n if written(n) => 0,
                                n if written(n.wrapping_sub(1)) => 1,
                                _ => 2,
                            };
                        }
                        if st.age == 0 || st.age == 1 && st.used == 0 {
                            // This tick's World-rate samples, zero-order-held up to the graph rate.
                            let chan = unit::audio_in(buses, bus);
                            let off = tick * bs / resample;
                            if resample == 1 {
                                dst.copy_from_slice(&chan[off..off + len]);
                            } else {
                                for (j, slot) in dst.iter_mut().enumerate() {
                                    *slot = chan[off + j / resample];
                                }
                            }
                            if st.age == 0 {
                                st.used = 1;
                            }
                        } else {
                            dst.fill(0.0);
                            if st.age > 1 || tick == num_ticks - 1 {
                                st.used = 0;
                            }
                        }
                    }
                    [bus, _] => {
                        let next = unit::control_in(buses, bus as usize);
                        let cur = st.prev_val;
                        if num_ticks == 1 {
                            // An accumulated ramp, whose end the next block's ramp starts from.
                            let slope = (next - cur) * slope_factor as f32;
                            let mut v = cur;
                            for slot in dst.iter_mut() {
                                *slot = v;
                                v += slope;
                            }
                            st.prev_val = v;
                        } else {
                            // Reblocked, each sample is computed from the World block's slope and
                            // the next block's ramp starts from the bus value.
                            let slope = ((next - cur) as f64 * slope_factor) as f32;
                            for (j, slot) in dst.iter_mut().enumerate() {
                                *slot = cur + slope * ((tick * bs + j) / resample) as f32;
                            }
                            if tick == num_ticks - 1 {
                                st.prev_val = next;
                            }
                        }
                    }
                }
            }
        };

        for tick in 0..num_ticks {
            // The first block's first tick constructs every unit before the block's calc (below).
            let first = first_block && tick == 0;
            // The local buses' stamp: scsynth's `bufCounter * numTicks + tickCounter`
            // (IOUGens.cpp:2232-2236) plus one, as plyphon's `buf_counter` counts from 1.
            let counter = (buf_counter - 1) * num_ticks as u64 + tick as u64 + 1;
            // The node's creation offset applies to the constructors and the first calc tick
            // (`OffsetOut` delays the onset by it); later ticks/blocks start at the boundary.
            let (sample_offset, subsample_offset) = match tick {
                0 => (self.sample_offset, self.subsample_offset),
                _ => (0, 0.0),
            };

            if tracing && tick == 0 {
                push_trace(
                    block.trace,
                    block.trace_cap,
                    Reply::TraceHeader { node: node_id },
                );
            }
            // scsynth's `Graph_FirstCalc`: on the first tick every unit is constructed, in SynthDef
            // order with calc and demand units interleaved, before any unit's first calc. A calc
            // unit's constructor (`Unit::init`) reads one sample of each input - the sample each
            // earlier constructor wrote - and writes one sample of each output; a demand unit's
            // constructor resets it (`next(unit, 0)`). Then every calc unit runs the block, except a
            // scalar-rate one: scsynth calculates it only in its constructor, leaving it out of the
            // calc list. The parameter units construct and calc where the SynthDef lists them.
            let construct_order = if first { def.constructor_units() } else { &[] };
            let calc_units = if calc { def.units().len() } else { 0 };
            let steps = construct_order.len() + calc_units;
            let slots = def.param_slots();
            let (mut next_ctor, mut next_calc) = (0, 0);
            for step in 0..=steps {
                let construct = step < construct_order.len();
                let calc_step = step.checked_sub(construct_order.len()).filter(|_| calc);
                while let Some(slot) = slots
                    .get(next_ctor)
                    .filter(|s| first && s.ctor_step as usize <= step)
                {
                    let maps = Maps {
                        control: pmaps,
                        audio: amaps,
                    };
                    params(
                        slot,
                        true,
                        tick,
                        block.buses,
                        maps,
                        ctrl,
                        audio,
                        lag_state,
                        audio_state,
                    );
                    next_ctor += 1;
                }
                while let Some(slot) = slots
                    .get(next_calc)
                    .filter(|s| calc_step.is_some_and(|c| s.calc_step as usize <= c))
                {
                    let maps = Maps {
                        control: pmaps,
                        audio: amaps,
                    };
                    params(
                        slot,
                        false,
                        tick,
                        block.buses,
                        maps,
                        ctrl,
                        audio,
                        lag_state,
                        audio_state,
                    );
                    next_calc += 1;
                }
                if step == steps {
                    break;
                }
                let i = match construct_order.get(step) {
                    None => step - construct_order.len(),
                    Some(&ConstructorUnit::Calc(index)) => index as usize,
                    Some(&ConstructorUnit::Demand(index)) => {
                        let mut local_bufs = LocalBufs::new(
                            &mut *lbuf_meta,
                            &mut *lbuf_samples,
                            def.audio_rate().sample_rate,
                        );
                        let mut node_msgs =
                            NodeMsgSink::new(&mut *block.node_msgs, block.node_msg_cap);
                        let mut world = DemandWorld {
                            buffers: &mut *block.buffers,
                            local_bufs: &mut local_bufs,
                            node_id,
                            node_msgs: &mut node_msgs,
                            buf_counter: block.buf_counter,
                            rgen: &mut block.rgens[*rgen as usize],
                            fft: block.fft,
                        };
                        DemandAccess::new(
                            def.demand_units(),
                            &mut *demand_state,
                            &*audio,
                            &*ctrl,
                            bs,
                        )
                        .init(&mut world, index as usize);
                        continue;
                    }
                };
                let v = &def.units()[i];
                if !construct && v.rate == Rate::Scalar {
                    continue;
                }
                // This unit's own rate constants (scsynth's `unit->mRate`): the graph's audio rate
                // for an `.ar` unit, its control rate for a `.kr`/`.ir` one. Both are graph-relative,
                // so reblock/resample stay exact.
                let own = match v.rate {
                    Rate::Audio => def.audio_rate(),
                    _ => def.control_rate(),
                };
                // The unit's calc length (scsynth's `inNumSamples`): a full block for an `.ar`
                // unit, one sample for a `.kr`/`.ir` one - its `Outputs` are sliced to this, so a
                // control-rate unit computes (and pays for) exactly one sample per tick.
                let calc_len = match v.rate {
                    Rate::Audio if !construct => bs,
                    _ => 1,
                };
                // scsynth's `LocalBuf_Ctor`: on the first block a `LocalBuf` reads the local buffer
                // it allocates from its live inputs and, unless an earlier `LocalBuf` holds it, its
                // storage is appended to the block, which moves the block, so every span is carved
                // again from the grown block before the unit runs.
                if construct
                    && let Some((place, request)) = v.local_buf
                    && let ins = &Inputs::new(&v.inputs, &*audio, &*ctrl, bs)
                    && let Some((bufnum, channels, frames)) = request(ins, lbuf_meta.len())
                    && lbuf_meta.get(bufnum).is_some_and(|meta| meta.owner == 0)
                {
                    let grown = grow_local_bufs(
                        block.pool,
                        &mut self.block,
                        &layout,
                        &mut self.local_samples,
                        channels,
                        frames,
                        place,
                    );
                    let Some(spans) = carve(block.pool, &self.block, &layout, self.local_samples)
                    else {
                        return block.node_ops.len();
                    };
                    Spans {
                        state_arena,
                        demand_state,
                        aux_arena,
                        ctrl,
                        pmaps,
                        done_flags,
                        local_touched,
                        local_audio,
                        local_control,
                        lbuf_meta,
                        amaps,
                        lag_state,
                        audio_state,
                        lbuf_samples,
                    } = spans;
                    // A failed allocation leaves the record without storage; the `LocalBuf` then
                    // outputs `-1` and reports done.
                    if let Some(meta) = grown {
                        lbuf_meta[bufnum] = meta;
                    }
                }
                let state = &mut state_arena[v.state_offset..v.state_offset + v.state_size];
                // A unit that sizes its memory at synth start has a slot in the unit-pool table; every
                // other unit's memory (if any) is its reserved sub-slice of the block's aux arena.
                let mut slot = v.pool_slot.and_then(|s| aux_slots.get_mut(s as usize));
                // This unit's done flag, carried in from last block; written back after `process` so
                // done-ness persists. A watcher reads earlier units' flags (already written this block).
                let mut done_flag = done_flags[i];
                let ins = Inputs::new(&v.inputs, &*audio, &*ctrl, bs);
                let ins = if construct { ins.with_len(1) } else { ins };
                // `/n_trace`: dump this unit's index and its inputs' first samples (scsynth's `ZIN0`) before
                // it runs; its outputs' first samples (`ZOUT0`) follow after `process`, below.
                if tracing && !construct {
                    push_trace(
                        block.trace,
                        block.trace_cap,
                        Reply::TraceUnit {
                            index: i as i32,
                            num_inputs: v.inputs.len() as i32,
                            num_outputs: v.outputs.len() as i32,
                        },
                    );
                    for j in 0..ins.len() {
                        push_trace(
                            block.trace,
                            block.trace_cap,
                            Reply::TraceValue {
                                value: input_first(&ins, j),
                            },
                        );
                    }
                }
                if construct {
                    let init_ctx = InitCtx {
                        audio: def.audio_rate(),
                        control: def.control_rate(),
                        own,
                        wavetables: block.wavetables,
                        fft: block.fft,
                        ins,
                        buses: &*block.buses,
                        buffers: &*block.buffers,
                        local_bufs: LocalBufs::new(
                            &mut *lbuf_meta,
                            &mut *lbuf_samples,
                            def.audio_rate().sample_rate,
                        ),
                        buf_counter: block.buf_counter,
                    };
                    // scsynth's constructor `RTAlloc`: the unit sizes its memory from the same live
                    // inputs its constructor (`init`) reads, just before it.
                    if let Some(slot) = slot.as_deref_mut() {
                        let mut alloc = PoolSlot {
                            pool: &mut *block.unit_pool,
                            slot,
                        };
                        (v.alloc)(state, &init_ctx, &mut Aux::pending(&mut alloc));
                    }
                }
                // A unit whose allocation failed outputs its cleared value (zeros, or `-1` for an FFT
                // chain unit) and reports done for the rest of its life, as scsynth's
                // `ClearUnitOnMemFailed` switches its calc func to `ClearUnitOutputs`.
                let silenced = matches!(slot.as_deref(), Some(AuxSlot::Failed));
                let mut alloc;
                let aux = match slot.as_deref_mut() {
                    _ if silenced => Aux::new(&mut []),
                    Some(AuxSlot::Live(region)) => Aux::new(block.unit_pool.slice_mut(region)),
                    Some(slot) => {
                        alloc = PoolSlot {
                            pool: &mut *block.unit_pool,
                            slot,
                        };
                        Aux::pending(&mut alloc)
                    }
                    None => Aux::new(&mut aux_arena[v.aux_offset..v.aux_offset + v.aux_size]),
                };
                // A constructor that writes nothing leaves its outputs at 0.
                if construct {
                    scratch[..v.outputs.len()].fill(0.0);
                }
                // Scoped so the context's borrows of the scratch/buses/demand arena end before we publish.
                let action = if silenced {
                    DoneAction::Nothing
                } else {
                    let mut ctx = ProcessCtx {
                        audio: def.audio_rate(),
                        control: def.control_rate(),
                        own,
                        wavetables: block.wavetables,
                        fft: block.fft,
                        ins,
                        outs: Outputs::new(&mut scratch[..], calc_len),
                        buses: &mut *block.buses,
                        buffers: &mut *block.buffers,
                        buf_counter: block.buf_counter,
                        tick,
                        resample_factor: resample,
                        sample_offset,
                        subsample_offset,
                        // A consumer pulls demand sources through this; non-demand units ignore it. The
                        // demand arena is disjoint from this unit's `state` slot above.
                        demand: DemandAccess::new(
                            def.demand_units(),
                            &mut *demand_state,
                            &*audio,
                            &*ctrl,
                            bs,
                        ),
                        node_id,
                        triggers: TriggerSink::new(&mut *block.triggers, block.trigger_cap),
                        node_msgs: NodeMsgSink::new(&mut *block.node_msgs, block.node_msg_cap),
                        running_synths: block.running_synths,
                        done: DoneState::new(&*done_flags, &mut done_flag),
                        node_ops: NodeOpSink::new(&mut *block.node_ops, block.node_op_cap),
                        local: LocalBus::new(
                            &mut *local_audio,
                            &mut *local_control,
                            &mut *local_touched,
                            bs,
                            counter,
                        ),
                        // A local buffer's own sample rate is the graph's audio rate (scsynth's
                        // `FULLRATE`).
                        local_bufs: LocalBufs::new(
                            &mut *lbuf_meta,
                            &mut *lbuf_samples,
                            def.audio_rate().sample_rate,
                        ),
                        aux,
                        rgen: &mut block.rgens[*rgen as usize],
                        rgen_id: RgenId::new(&mut *rgen, num_rgens),
                    };
                    if construct {
                        (v.init)(state, &mut ctx)
                    } else {
                        (v.process)(state, &mut ctx)
                    }
                };
                NodeOpSink::new(&mut *block.node_ops, block.node_op_cap).done(node_id, action);
                // `Group_DeleteAll`/`Group_DeepFreeGraphs` of a neighbouring group delete its synths
                // at once, so a later unit's `NumRunningSynths` reads the lower `mNumGraphs`.
                for op in &block.node_ops[seen..] {
                    block.running_synths -= match op.kind {
                        NodeOpKind::Done(
                            DoneAction::FreeSelfAndFreeAllPrev
                            | DoneAction::FreeSelfAndDeepFreePrev,
                        ) => core::mem::take(&mut block.prev_group_synths),
                        NodeOpKind::Done(
                            DoneAction::FreeSelfAndFreeAllNext
                            | DoneAction::FreeSelfAndDeepFreeNext,
                        ) => core::mem::take(&mut block.next_group_synths),
                        _ => 0,
                    };
                }
                seen = block.node_ops.len();
                if construct {
                    ctor_ops = block.node_ops.len();
                }
                if silenced || matches!(slot.as_deref(), Some(AuxSlot::Failed)) {
                    scratch[..v.outputs.len() * calc_len].fill(v.cleared_output);
                    done_flag = 1;
                }
                // Persist this unit's done flag for next block / for later units to read this block.
                done_flags[i] = done_flag;
                // `/n_trace`: dump this unit's outputs' first samples (scsynth's `ZOUT0`), read from the
                // scratch the unit just wrote, before it is published into the wires below.
                if tracing && !construct {
                    for k in 0..v.outputs.len() {
                        push_trace(
                            block.trace,
                            block.trace_cap,
                            Reply::TraceValue {
                                value: scratch[k * calc_len],
                            },
                        );
                    }
                }
                // Publish this unit's scratch outputs into the wires. Scratch is packed at the
                // unit's calc length: full blocks for an audio unit, single samples for a
                // control-rate one (whose outputs are all control wires).
                for (k, ow) in v.outputs.iter().enumerate() {
                    let src = k * calc_len;
                    match ow.rate {
                        Rate::Audio => {
                            let dst = ow.wire as usize * bs;
                            audio[dst..dst + calc_len]
                                .copy_from_slice(&scratch[src..src + calc_len]);
                        }
                        Rate::Control | Rate::Scalar => {
                            ctrl[ow.wire as usize] = scratch[src];
                        }
                        // Calc units never publish a demand-rate output (demand units are not in this loop).
                        Rate::Demand => {}
                    }
                }
            }
            if tracing && tick == 0 {
                push_trace(block.trace, block.trace_cap, Reply::TraceEnd);
            }
            // scsynth's `Graph_NullFirstCalc`: the constructors only. `TrigControl_Ctor` leaves its
            // control as it is.
            if !calc {
                break;
            }
            // `TrigControl`: now that the units have read them, zero each trigger param's value slot,
            // so a `/n_set` is seen for exactly the control tick it lands in and reads `0` after
            // (scsynth's "output then zero the control").
            for &slot in def.trig_params() {
                ctrl[slot as usize] = 0.0;
            }
        }
        if calc {
            self.sample_offset = 0;
            self.subsample_offset = 0.0;
        }
        ctor_ops
    }

    /// The param `control` names in this synth's def, if any.
    pub(crate) fn control_param(&self, control: &ControlRef) -> Option<usize> {
        match *control {
            ControlRef::Index(param) => Some(param),
            ControlRef::Name(ref name, channel) => self.def.named_param(name, channel),
        }
    }

    /// Set control parameter `param` to `value` and unmap it (scsynth's `Graph_SetControl`). No-op if
    /// out of range. Allocation-free (RT-safe).
    pub(crate) fn set_control(&mut self, pool: &mut Pool, param: usize, value: f32) {
        if let Some(&wire) = self.def.param_wires().get(param) {
            let bytes = &mut pool.slice_mut(&self.block)[self.def.layout().control.range()];
            cast_slice_mut::<u8, f32>(bytes)[wire as usize] = value;
            self.map_control(pool, param, None, false, 0);
        }
    }

    /// The current value of control parameter `param` (the symmetric read of
    /// [`set_control`](Self::set_control), for `/s_get`/`/g_queryTree`). `None` if out of range.
    pub(crate) fn control_value(&self, pool: &Pool, param: usize) -> Option<f32> {
        let &wire = self.def.param_wires().get(param)?;
        let bytes = &pool.slice(&self.block)[self.def.layout().control.range()];
        cast_slice::<u8, f32>(bytes).get(wire as usize).copied()
    }

    /// The def-table slot the synth was created from.
    pub(crate) fn def_id(&self) -> u32 {
        self.def_id
    }

    /// The bus control `param` is mapped to, if any, and whether it is an audio bus (`/n_mapa`), as
    /// scsynth reports it: an audio bus is its sample offset over `buf_len` divided in float
    /// (SC_Group.cpp:345-347).
    pub(crate) fn control_map(
        &self,
        pool: &Pool,
        param: usize,
        buf_len: usize,
    ) -> Option<(i32, bool)> {
        let block = pool.slice(&self.block);
        let layout = self.def.layout();
        let bus = |span: Span| {
            let maps = cast_slice::<u8, u32>(&block[span.range()]);
            maps.get(param).copied().filter(|&bus| bus != u32::MAX)
        };
        let offset = |bus: u32| (bus as usize * buf_len) as i32;
        let audio = bus(layout.amaps).map(|b| ((offset(b) as f32 / buf_len as f32) as i32, true));
        audio.or_else(|| bus(layout.pmaps).map(|bus| (bus as i32, false)))
    }

    /// Number of control parameters this synth exposes (scsynth's "controls").
    pub(crate) fn num_params(&self) -> usize {
        self.def.num_params()
    }

    /// Number of unit generators in this synth's def (for `/status`'s ugen count).
    pub(crate) fn num_units(&self) -> usize {
        self.def.units().len()
    }

    /// Map control parameter `param` to control `bus`, or to audio `bus` if `audio`, or unmap it with
    /// `None` (scsynth's `Graph_MapControl`/`Graph_MapAudioControl`). A parameter reads through one
    /// map at a time, and a `bus` past the `num_buses` channels leaves it as it was. No-op if out of
    /// range.
    pub(crate) fn map_control(
        &mut self,
        pool: &mut Pool,
        param: usize,
        bus: Option<u32>,
        audio: bool,
        num_buses: usize,
    ) {
        if param >= self.def.num_params() || bus.is_some_and(|b| b as usize >= num_buses) {
            return;
        }
        let layout = self.def.layout();
        let block = pool.slice_mut(&self.block);
        let bus = bus.unwrap_or(u32::MAX);
        let maps = if audio {
            [u32::MAX, bus]
        } else {
            [bus, u32::MAX]
        };
        for (span, bus) in [layout.pmaps, layout.amaps].into_iter().zip(maps) {
            cast_slice_mut::<u8, u32>(&mut block[span.range()])[param] = bus;
        }
    }
}

/// A synth block carved into its disjoint, typed spans (see [`BlockLayout`]).
struct Spans<'p> {
    state_arena: &'p mut [u8],
    demand_state: &'p mut [u8],
    aux_arena: &'p mut [u8],
    ctrl: &'p mut [f32],
    pmaps: &'p [u32],
    done_flags: &'p mut [u32],
    local_touched: &'p mut [u64],
    local_audio: &'p mut [f32],
    local_control: &'p mut [f32],
    lbuf_meta: &'p mut [LocalBufMeta],
    amaps: &'p [u32],
    lag_state: &'p mut [f32],
    audio_state: &'p mut [AudioParamState],
    lbuf_samples: &'p mut [f32],
}

/// A synth's bus maps (scsynth's `mMapControls`): a control bus and an audio bus per parameter,
/// `u32::MAX` when unset, at most one of them set.
struct Maps<'a> {
    control: &'a [u32],
    audio: &'a [u32],
}

impl Maps<'_> {
    /// Parameter `p`'s `[control, audio]` bus maps.
    fn get(&self, p: u32) -> [u32; 2] {
        [self.control[p as usize], self.audio[p as usize]]
    }

    /// What parameter `p` reads through its map (scsynth's `mapin[i][0]`): its value slot `slot`, a
    /// control bus, or the first sample of an audio bus's World block.
    fn read(&self, buses: &Buses, ctrl: &[f32], p: u32, slot: u32) -> f32 {
        match self.get(p) {
            [u32::MAX, u32::MAX] => ctrl[slot as usize],
            [u32::MAX, bus] => unit::audio_in(buses, bus as usize)[0],
            [bus, _] => unit::control_in(buses, bus as usize),
        }
    }
}

/// Carve `block` into its spans, with `local_samples` samples of local-buffer storage appended.
/// `None` only for a malformed layout (the spans are contiguous and disjoint by construction).
fn carve<'p>(
    pool: &'p mut Pool,
    block: &Region,
    layout: &BlockLayout,
    local_samples: u32,
) -> Option<Spans<'p>> {
    let local_bufs = layout.local_bufs.off..layout.local_bufs.off + local_samples as usize * 4;
    let [
        state_arena,
        demand_state,
        aux_arena,
        ctrl,
        pmaps,
        done_flags,
        local_touched,
        local_audio,
        local_control,
        lbuf_meta,
        amaps,
        lag_state,
        audio_state,
        lbuf_samples,
    ] = pool
        .slice_mut(block)
        .get_disjoint_mut([
            layout.state.range(),
            layout.demand_state.range(),
            layout.aux.range(),
            layout.control.range(),
            layout.pmaps.range(),
            layout.done_flags.range(),
            layout.local_touched.range(),
            layout.local_audio.range(),
            layout.local_control.range(),
            layout.local_buf_meta.range(),
            layout.amaps.range(),
            layout.lag_state.range(),
            layout.audio_state.range(),
            local_bufs,
        ])
        .ok()?;
    Some(Spans {
        state_arena,
        demand_state,
        aux_arena,
        ctrl: cast_slice_mut(ctrl),
        pmaps: cast_slice(pmaps),
        done_flags: cast_slice_mut(done_flags),
        local_touched: cast_slice_mut(local_touched),
        local_audio: cast_slice_mut(local_audio),
        local_control: cast_slice_mut(local_control),
        lbuf_meta: cast_slice_mut(lbuf_meta),
        amaps: cast_slice(amaps),
        lag_state: cast_slice_mut(lag_state),
        audio_state: cast_slice_mut(audio_state),
        lbuf_samples: cast_slice_mut(lbuf_samples),
    })
}

/// Append a `channels x frames` local buffer allocated by the `LocalBuf` at `place` to `block` -
/// scsynth's `LocalBuf_allocBuffer` `RTAlloc` (DelayUGens.cpp:582-612). The block is reallocated
/// with room for the new storage (allocate, copy, free). Returns the buffer's record, or `None` -
/// leaving `block` untouched - when the pool cannot hold the grown block.
fn grow_local_bufs(
    pool: &mut Pool,
    block: &mut Region,
    layout: &BlockLayout,
    local_samples: &mut u32,
    channels: u32,
    frames: u32,
    place: u32,
) -> Option<LocalBufMeta> {
    let offset = *local_samples;
    // Offsets stay representable in the `u32` records; scsynth's `int` product overflowing is
    // undefined, and the pool cannot hold it here.
    let grown_samples = offset.checked_add(channels.checked_mul(frames)?)?;
    let bytes = (grown_samples as usize)
        .checked_mul(4)?
        .checked_add(layout.total)?;
    let grown = pool.alloc(bytes)?;
    let Some([old, new]) = pool.slices_mut([&*block, &grown]) else {
        pool.dealloc(grown);
        return None;
    };
    let (kept, fresh) = new.split_at_mut(old.len());
    kept.copy_from_slice(old);
    // scsynth reads `RTAlloc`'d samples uninitialised; plyphon zeroes them.
    fresh.fill(0);
    pool.dealloc(core::mem::replace(block, grown));
    *local_samples = grown_samples;
    Some(LocalBufMeta {
        coord: 0,
        channels,
        frames,
        offset,
        owner: place + 1,
    })
}

/// Push a `/n_trace` record, dropping it if the per-block trace sink is full (so the audio thread
/// never reallocates - a truncated dump is harmless, reset by the next node's `TraceHeader`).
fn push_trace(trace: &mut Vec<Reply>, cap: usize, record: Reply) {
    if trace.len() < cap {
        trace.push(record);
    }
}

/// The first sample of input port `i` (scsynth's `ZIN0`), read at the port's rate. A demand input has
/// no wire value, so it reads as `0.0`.
fn input_first(ins: &Inputs, i: usize) -> f32 {
    match ins.rate(i) {
        Rate::Audio => ins.audio(i).first().copied().unwrap_or(0.0),
        Rate::Control | Rate::Scalar => ins.control(i),
        Rate::Demand => 0.0,
    }
}
