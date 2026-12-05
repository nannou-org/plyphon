//! The compiled synth definition - plyphon's port of scsynth's `GraphDef`.
//!
//! A [`GraphDef`] is the immutable, shareable template a `SynthDef` compiles to (off the audio
//! thread, once). Like scsynth's `GraphDef` it is system-allocated and long-lived - *not* in the
//! rt-pool - and many live `Graph`s reference one via `Arc` (the `Arc` count is plyphon's
//! `mRefCount`). It holds the per-unit calc/seed vtable, the
//! wiring, the layout of the per-graph pool block, and the images needed to construct an instance on
//! the audio thread with a single allocation and a few `memcpy`s.

use alloc::boxed::Box;
use alloc::vec::Vec;

use bytemuck::{Pod, Zeroable};

use crate::unit::demand::DemandVtbl;
use crate::unit::{AllocFn, InitFn, InputSource, LocalBufRequestFn, ProcessFn};
use plyphon_dsp::rate::{Rate, RateInfo};

/// Where a unit output is published: an audio wire (a full block in the World's shared wire scratch)
/// or a control wire (one value in the per-graph control wires).
#[derive(Copy, Clone, Debug)]
pub struct OutputWire {
    /// The output's calculation rate.
    pub rate: Rate,
    /// Index into the synth's audio wires (audio rate) or control wires (control/scalar rate).
    pub wire: u32,
}

/// A control-rate parameter (`Control`/`TrigControl`). Its stored value lives in a control wire
/// (`value_slot`, the `/n_set` target); every control tick its output `wire` (what consumers read)
/// takes that value, or the bus the parameter is mapped to.
#[derive(Copy, Clone, Debug)]
pub struct ControlParam {
    /// The parameter index (indexes the `pmaps`/`amaps` bus maps).
    pub param: u32,
    /// Control-wire index holding the parameter's stored value.
    pub value_slot: u32,
    /// Control-wire index of the output (what consumers of the param read).
    pub wire: u32,
    /// Whether this is a `TrigControl`, whose constructor outputs 0.
    pub trig: bool,
    /// Whether its control UGen runs at scalar or demand rate, which scsynth leaves out of the calc
    /// list, so only its constructor computes it.
    pub ctor_only: bool,
}

/// An audio-rate parameter (`AudioControl`). Its stored value lives in a control wire (`value_slot`,
/// the `/n_set` target) and is lifted to an audio wire (`wire`) every block, so it can feed audio-rate
/// inputs; mapped, the wire ramps to a control bus or copies an audio bus.
#[derive(Copy, Clone, Debug)]
pub struct AudioParam {
    /// The parameter index (indexes the `pmaps`/`amaps` bus maps).
    pub param: u32,
    /// The parameter index of output 0 of its `AudioControl`, whose map it watches.
    pub head: u32,
    /// Control-wire index holding the parameter's value.
    pub value_slot: u32,
    /// Audio-wire index the value is lifted to each block (what consumers of the param read).
    pub wire: u32,
}

/// A lagged parameter (`LagControl`). Its stored value lives in a control wire (`value_slot`, the
/// `/n_set`/`/n_map` target); each block a one-pole with coefficient `b1` smooths it into a separate
/// `wire` (what consumers read), with the per-instance state kept in the `lag_state` span.
#[derive(Copy, Clone, Debug)]
pub struct LagParam {
    /// The parameter index (indexes the `pmaps`/`amaps` bus maps).
    pub param: u32,
    /// Control-wire index holding the parameter's (un-lagged) value.
    pub value_slot: u32,
    /// Control-wire index of the lagged output (what consumers of the param read).
    pub wire: u32,
    /// One-pole coefficient (`exp(ln(0.001) / (lagTime * controlRate))`), precomputed at compile.
    pub b1: f32,
    /// Whether its `LagControl` runs at scalar or demand rate, so only its constructor computes it.
    pub ctor_only: bool,
}

/// A named control (scsynth's `ParamSpec`): its name, its first param, and its channel count, the gap
/// to the next named control's first param or to the def's last param.
#[derive(Clone, Debug)]
pub struct ParamSpec {
    /// The control's name.
    pub name: Box<str>,
    /// Its first param.
    pub index: u32,
    /// Its param count.
    pub num_channels: u32,
}

/// The control UGens at one place in a SynthDef's unit order (scsynth's `mUnits`): their params, as
/// `[start, end)` ranges of the param lists, construct before constructor step `ctor_step` and calc
/// before calc unit `calc_step`.
#[derive(Copy, Clone, Debug)]
pub struct ParamSlot {
    /// The constructor step (SynthDef unit) the params construct before.
    pub ctor_step: u32,
    /// The calc unit the params calc before.
    pub calc_step: u32,
    /// The range of [`GraphDef::control_params`].
    pub control: [u32; 2],
    /// The range of [`GraphDef::lag_params`] (and of the `lag_state` span).
    pub lag: [u32; 2],
    /// The range of [`GraphDef::audio_params`] (and of the `audio_state` span).
    pub audio: [u32; 2],
}

/// One unit's compiled record: its calc/seed vtable, resolved wiring, and state slot in the arena -
/// plyphon's per-unit `UnitSpec` plus `mCalcFunc`.
pub struct UnitVtbl {
    /// The unit's own calculation rate (scsynth's `unit->mCalcRate`): `Audio` units compute a full
    /// block per tick, `Control`/`Scalar` units one sample. Selects the unit's [`Outputs`] length
    /// and its own-rate constants ([`ProcessCtx::own`]) in the process loop.
    ///
    /// [`Outputs`]: crate::unit::Outputs
    /// [`ProcessCtx::own`]: crate::unit::ProcessCtx::own
    pub rate: Rate,
    /// Per-block calc function over the state slot.
    pub process: ProcessFn,
    /// Constructor over the state slot, run once in SynthDef order on the synth's first block.
    pub init: InitFn,
    /// One-time allocation function for input-sized memory, run in the constructor pass just
    /// before `init`.
    pub alloc: AllocFn,
    /// This unit's index into the per-synth table of pool allocations, when it allocates its memory
    /// from the engine's pool at synth start ([`unit_spec_pool`](crate::unit::unit_spec_pool)).
    /// `None` for every other unit.
    pub pool_slot: Option<u32>,
    /// The value written to every output once this unit's allocation fails (see
    /// [`BuiltUnit::cleared_output`](crate::unit::BuiltUnit::cleared_output)).
    pub cleared_output: f32,
    /// For a `LocalBuf`: its place among the def's `LocalBuf`s and the function reading the buffer
    /// it allocates from its inputs, so the synth can append the storage on the first block. `None`
    /// for every other unit.
    pub local_buf: Option<(u32, LocalBufRequestFn)>,
    /// Resolved input sources, in order.
    pub inputs: Box<[InputSource]>,
    /// Where each output is published.
    pub outputs: Box<[OutputWire]>,
    /// Byte offset of this unit's state within the state arena.
    pub state_offset: usize,
    /// Exactly `size_of::<T>()` - the bytes this unit's state occupies.
    pub state_size: usize,
    /// Byte offset of this unit's auxiliary memory (a delay line) within the `aux` arena. Unused when
    /// `aux_size == 0`.
    pub aux_offset: usize,
    /// Bytes this unit's aux region occupies in the `aux` arena (`0` for units with no aux memory).
    pub aux_size: usize,
}

/// One `AudioControl` channel's running state in a synth's block: scsynth's `m_prevVal`,
/// `m_busUsedInPrevCycle`, `m_prevBus` and `m_busTouchedCache`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct AudioParamState {
    /// The value a control-bus ramp starts from.
    pub prev_val: f32,
    /// `1` once the mapped audio bus was read in the block it was written.
    pub used: u32,
    /// The `(control, audio)` bus maps of its `AudioControl`'s output 0 last seen; a change clears
    /// `used`.
    pub prev_bus: [u32; 2],
    /// Blocks since the mapped audio bus was written (`2` for two or more), read on the first tick.
    pub age: u32,
}

/// One local buffer's record in a synth's block, indexed by local buffer number - scsynth's
/// `SndBuf` in `parent->mLocalSndBufs`. Filled on the synth's first block, when the `LocalBuf`
/// naming it reads its shape from its inputs and its storage is appended to the block's
/// `local_bufs` span. A local buffer's number as seen by consumers is `buffer-table capacity +
/// index` (scsynth's `world->mNumSndBufs + i`), and its sample rate is the graph's audio rate.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct LocalBufMeta {
    /// The buffer's coordinate tag (see `SpectrumCoord::to_tag`) - a local buffer's stand-in for
    /// `Buffer`'s coord field, so the FFT chain can run over local buffers.
    pub coord: u32,
    /// Number of interleaved channels.
    pub channels: u32,
    /// Number of frames (samples per channel).
    pub frames: u32,
    /// Offset in `f32` samples within the block's `local_bufs` span.
    pub offset: u32,
    /// `0` while the buffer has no storage, else one more than the place of the `LocalBuf` that
    /// allocated it.
    pub owner: u32,
}

/// A byte sub-range within the per-graph pool block.
#[derive(Copy, Clone, Debug)]
pub struct Span {
    /// Byte offset from the start of the block's payload.
    pub off: usize,
    /// Length in bytes.
    pub len: usize,
}

impl Span {
    /// The span as a `Range`, for slicing the block (`buf[span.range()]`).
    pub fn range(self) -> core::ops::Range<usize> {
        self.off..self.off + self.len
    }
}

/// How a per-graph pool block is carved. The block holds only the per-instance mutable state; audio
/// wire buffers and per-unit output scratch are World-shared and live outside the block (matching
/// scsynth, which keeps those in `mWireBufSpace`, not the per-graph allocation).
///
/// Laid out so every span is correctly aligned given a 64-byte-aligned block base: the two state
/// arenas (alignment up to 8, for `f64` state) come first, then the 8-byte-aligned `aux` arena, then
/// the 4-byte-aligned `f32` control wires, `u32` param maps, `u32` done flags, the 8-byte-aligned
/// `u64` local bus stamps, the `f32` local buses, the local-buffer records, the `u32` audio-bus
/// maps, the `f32` lag state, and last the `f32` local-buffer samples (which grow at synth start).
/// The spans are contiguous but for that alignment, hence disjoint - so `get_disjoint_mut` over
/// them never fails, and the `bytemuck` casts never hit an alignment error. The calc-unit and
/// demand-unit state are *separate* spans so the audio thread can hold a calc unit's `&mut` state
/// slot and the `&mut` demand arena at once (the latter is pulled re-entrantly while the former runs).
#[derive(Copy, Clone, Debug)]
pub struct BlockLayout {
    /// Heterogeneous calc-unit state (each calc unit's `Pod` bytes at its `state_offset`).
    pub state: Span,
    /// Heterogeneous demand-unit state (each demand unit's `Pod` bytes at its `state_offset`), followed
    /// by the demand units' aux regions (at their `aux_offset`s). Empty when the def has no demand
    /// units.
    pub demand_state: Span,
    /// Heterogeneous per-unit auxiliary memory whose size is fixed at compile time (a reverb's fixed
    /// lines, a filter bank's state): each unit's bytes at its `aux_offset`. Empty when no unit
    /// reserved any. Unlike the state arenas it is **not** initialized on instantiation - a unit
    /// guards its own cold start. Memory sized from inputs is allocated separately when the synth
    /// starts (see [`UnitVtbl::pool_slot`]).
    pub aux: Span,
    /// Control wires (`f32`): the parameters first, then control-rate unit outputs.
    pub control: Span,
    /// Per-parameter control-bus map (`u32`; `u32::MAX` = unmapped).
    pub pmaps: Span,
    /// Per-calc-unit "done" flag (`u32`; non-zero = the unit has finished) - plyphon's port of
    /// scsynth's per-`Unit` `mDone`, written by producers (`EnvGen`/`Line`/`PlayBuf`) and read by the
    /// done-watching units (`Done`/`FreeSelfWhenDone`/`PauseSelfWhenDone`). One slot per calc unit,
    /// indexed by calc-unit position in [`GraphDef::units`].
    pub done_flags: Span,
    /// The synth's local bus stamps (`u64`): when a `LocalOut` last wrote each audio channel, then
    /// each control channel - scsynth's `mLocalAudioBusTouched` and `mLocalControlBusTouched`, plus
    /// one, so a zeroed stamp is their initial `-1`.
    pub local_touched: Span,
    /// The synth's local audio bus (`f32`, channel-major: `channels * block_size`) - scsynth's
    /// `mLocalAudioBus`.
    pub local_audio: Span,
    /// The synth's local control bus (`f32`) - scsynth's `mLocalControlBus`.
    pub local_control: Span,
    /// One [`LocalBufMeta`] per local buffer, indexed by local buffer number. Empty when the def
    /// declares none.
    pub local_buf_meta: Span,
    /// Per-parameter audio-bus map (`u32`; `u32::MAX` = unmapped) for `/n_mapa`. At most one of a
    /// parameter's two maps is set.
    pub amaps: Span,
    /// One-pole state (`f32`) for each `LagControl` parameter, indexed by lag-param position. Empty
    /// when the def has no lagged params.
    pub lag_state: Span,
    /// One [`AudioParamState`] per `AudioControl` parameter, indexed by audio-param position. Empty
    /// when the def has no audio params.
    pub audio_state: Span,
    /// Graph-local buffer samples (`f32`, interleaved frame-major): each `LocalBuf`'s storage at
    /// the offset its [`LocalBufMeta`] records. The last span, and empty (`len == 0`) as compiled:
    /// the block grows by each `LocalBuf`'s storage on the synth's first block, when its shape is
    /// read from its inputs. Persists across blocks.
    pub local_bufs: Span,
    /// Block size in bytes as compiled, before any local-buffer storage is appended.
    pub total: usize,
}

/// One entry of a def's constructor order: the calc or demand unit to construct next.
///
/// scsynth constructs a synth's units in SynthDef order with calc and demand units interleaved,
/// so the order is kept here rather than derived from the two separate plans.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ConstructorUnit {
    /// Index into [`GraphDef::units`].
    Calc(u32),
    /// Index into [`GraphDef::demand_units`].
    Demand(u32),
}

/// The compiled, immutable, shareable synth definition (scsynth's `GraphDef`). Built once by
/// `SynthDef` compilation off the audio thread and shared via `Arc` so it can ride in a command to
/// the real-time engine; its parts are read back through the accessors below.
pub struct GraphDef {
    /// Every unit in SynthDef order, for the constructor pass on the synth's first block.
    constructor_units: Box<[ConstructorUnit]>,
    /// Per-unit vtable + wiring, in topological calc order.
    units: Box<[UnitVtbl]>,
    /// The demand plan: per-demand-unit pull/reset/seed vtable + wiring. Not in the per-block calc
    /// list - each is driven on demand by a consuming unit. Empty when the def has no demand units.
    demand_units: Box<[DemandVtbl]>,
    /// How a per-graph pool block is carved.
    layout: BlockLayout,
    /// The initial state-arena image: each unit's initial state bytes packed at its offset. Copied
    /// into a fresh block when a synth is built on the audio thread.
    state_image: Box<[u8]>,
    /// The initial demand-state image: each demand unit's initial state bytes packed at its offset.
    /// Copied into the block's `demand_state` span when a synth is built. Empty without demand units.
    demand_state_image: Box<[u8]>,
    /// Initial control-wire values: parameter defaults in the first `num_params` slots, then zeros.
    control_defaults: Box<[f32]>,
    /// Control-parameter index -> its value-slot control wire index (the `/n_set`/`/n_map` target,
    /// for every parameter regardless of rate).
    param_wires: Box<[u32]>,
    /// Control-rate parameters (`Control`/`TrigControl`): each one's `(value_slot, wire)`. The process
    /// loop writes each output wire from its value slot or mapped bus every tick.
    control_params: Box<[ControlParam]>,
    /// Audio-rate parameters (`AudioControl`): each one's `(value_slot, audio_wire)`. Empty when the
    /// def has none. The process loop lifts each value slot to its audio wire every block.
    audio_params: Box<[AudioParam]>,
    /// Value-slot (control wire) indices of `TrigControl` parameters. The process loop zeros each one
    /// after the unit walk, so a `/n_set` is seen for exactly one block (scsynth's output-then-zero).
    trig_params: Box<[u32]>,
    /// Lagged parameters (`LagControl`): each one's `(value_slot, lagged_wire, b1)`. Indexed by
    /// position into the `lag_state` span (one `f32` of one-pole state per lag param).
    lag_params: Box<[LagParam]>,
    /// The control UGens' places in the SynthDef's unit order.
    param_slots: Box<[ParamSlot]>,
    /// The named controls, by first param.
    param_specs: Box<[ParamSpec]>,
    /// Number of local buffers the def declares.
    num_local_bufs: usize,
    /// Number of units that allocate from the engine's pool at synth start (the length of each
    /// instance's allocation table).
    num_pool_slots: usize,
    /// Number of control parameters.
    num_params: usize,
    /// The graph's audio-rate timing. The World's rate for an ordinary def; for a reblocked/resampled
    /// def, a smaller block (and/or higher sample rate). The units were built with this rate and
    /// process at it - the engine hands it to each `ProcessCtx` (scsynth's per-`Graph` `mFullRate`).
    audio: RateInfo,
    /// The graph's control-rate timing (block size 1; its sample rate is the graph's audio rate over
    /// the graph block size - smaller for a reblocked def, the finer control granularity).
    control: RateInfo,
    /// The most node ops one synth of this def emits in one World block.
    max_node_ops: usize,
}

impl GraphDef {
    /// Assemble a compiled def from its parts - the output of `SynthDef` compilation. The parts must
    /// be mutually consistent (`layout` describes how `state_image` and each per-instance block are
    /// carved), so compilation is the only place that builds one.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        units: Box<[UnitVtbl]>,
        demand_units: Box<[DemandVtbl]>,
        constructor_units: Box<[ConstructorUnit]>,
        layout: BlockLayout,
        state_image: Box<[u8]>,
        demand_state_image: Box<[u8]>,
        control_defaults: Box<[f32]>,
        param_wires: Box<[u32]>,
        control_params: Box<[ControlParam]>,
        audio_params: Box<[AudioParam]>,
        trig_params: Box<[u32]>,
        lag_params: Box<[LagParam]>,
        param_slots: Box<[ParamSlot]>,
        param_specs: Box<[ParamSpec]>,
        num_local_bufs: usize,
        num_pool_slots: usize,
        num_params: usize,
        audio: RateInfo,
        control: RateInfo,
        max_node_ops: usize,
    ) -> Self {
        GraphDef {
            units,
            demand_units,
            constructor_units,
            layout,
            state_image,
            demand_state_image,
            control_defaults,
            param_wires,
            control_params,
            audio_params,
            trig_params,
            lag_params,
            param_slots,
            param_specs,
            num_local_bufs,
            num_pool_slots,
            num_params,
            audio,
            control,
            max_node_ops,
        }
    }

    /// The per-unit vtables and wiring, in topological calc order.
    pub fn units(&self) -> &[UnitVtbl] {
        &self.units
    }

    /// The demand plan: per-demand-unit vtables and wiring, indexed by demand-plan index.
    pub fn demand_units(&self) -> &[DemandVtbl] {
        &self.demand_units
    }

    /// Every unit in SynthDef order: the constructor pass on the synth's first block runs them in
    /// this order.
    pub fn constructor_units(&self) -> &[ConstructorUnit] {
        &self.constructor_units
    }

    /// How a per-graph pool block is carved.
    pub fn layout(&self) -> BlockLayout {
        self.layout
    }

    /// The initial state-arena image, copied into a fresh block when a synth is instantiated.
    pub fn state_image(&self) -> &[u8] {
        &self.state_image
    }

    /// The initial demand-state image, copied into the block's `demand_state` span on instantiation.
    pub fn demand_state_image(&self) -> &[u8] {
        &self.demand_state_image
    }

    /// Initial control-wire values: parameter defaults first, then zeros.
    pub fn control_defaults(&self) -> &[f32] {
        &self.control_defaults
    }

    /// Control-parameter index -> its value-slot control wire index.
    pub fn param_wires(&self) -> &[u32] {
        &self.param_wires
    }

    /// The control-rate parameters (`Control`/`TrigControl`), each as `(value_slot, wire)`.
    pub fn control_params(&self) -> &[ControlParam] {
        &self.control_params
    }

    /// The audio-rate parameters (`AudioControl`), each as `(value_slot, audio_wire)`.
    pub fn audio_params(&self) -> &[AudioParam] {
        &self.audio_params
    }

    /// Value-slot control-wire indices of `TrigControl` parameters (zeroed after each block).
    pub fn trig_params(&self) -> &[u32] {
        &self.trig_params
    }

    /// The lagged parameters (`LagControl`), each as `(value_slot, lagged_wire, b1)`. Indexed by
    /// position into the `lag_state` span, sorted by their place in the SynthDef.
    pub fn lag_params(&self) -> &[LagParam] {
        &self.lag_params
    }

    /// The control UGens' places in the SynthDef's unit order, in that order.
    pub fn param_slots(&self) -> &[ParamSlot] {
        &self.param_slots
    }

    /// The param of channel `channel` of the control named `name`, as scsynth's `Graph_SetControl`
    /// by name resolves it (SC_Graph.cpp:829-837): `None` without such a control or channel.
    pub fn named_param(&self, name: &str, channel: usize) -> Option<usize> {
        let spec = self.param_specs.iter().find(|spec| &*spec.name == name)?;
        (channel < spec.num_channels as usize).then(|| spec.index as usize + channel)
    }

    /// Number of local buffers the def declares.
    pub fn num_local_bufs(&self) -> usize {
        self.num_local_bufs
    }

    /// Number of units that allocate from the engine's pool at synth start - the length of the
    /// allocation table each instance of this def needs.
    pub fn num_pool_slots(&self) -> usize {
        self.num_pool_slots
    }

    /// The most node ops (done actions, `Free`/`Pause`) one synth of this def emits in one World
    /// block, constructors included.
    pub fn max_node_ops(&self) -> usize {
        self.max_node_ops
    }

    /// Number of control parameters.
    pub fn num_params(&self) -> usize {
        self.num_params
    }

    /// Samples per control block (the graph's audio block size).
    pub fn block_size(&self) -> usize {
        self.audio.block_size
    }

    /// The graph's audio-rate timing (the rate its units were built with and process at).
    pub fn audio_rate(&self) -> &RateInfo {
        &self.audio
    }

    /// The graph's control-rate timing.
    pub fn control_rate(&self) -> &RateInfo {
        &self.control
    }
}

/// Round `x` up to a multiple of `align` (a power of two).
const fn align_up(x: usize, align: usize) -> usize {
    (x + align - 1) & !(align - 1)
}

/// Compute the per-graph [`BlockLayout`], each calc unit's state offset, each demand unit's state
/// offset (relative to the `demand_state` span), and each calc unit's aux offset (relative to the
/// `aux` span) from the units' `(size, align)` slots, the control-wire count, and the parameter count.
///
/// The two state arenas pack their slots in order (each bumped to its own alignment), then the `aux`
/// arena, then the control wires and param maps on 4-byte boundaries. Each arena is padded to 8 so
/// the next one starts 8-aligned (state and aux may hold `f64`/`f32` data). Because the block base is
/// 64-byte aligned, every resulting span is aligned for its element type.
#[allow(clippy::too_many_arguments)]
pub fn build_layout(
    state_slots: &[(usize, usize)],
    demand_state_slots: &[(usize, usize)],
    aux_slots: &[(usize, usize)],
    num_control_wires: usize,
    num_params: usize,
    num_local_audio_channels: usize,
    num_local_control_channels: usize,
    num_local_bufs: usize,
    num_lag_params: usize,
    num_audio_params: usize,
    block_size: usize,
) -> (BlockLayout, Vec<usize>, Vec<usize>, Vec<usize>) {
    let pack = |slots: &[(usize, usize)]| -> (Vec<usize>, usize) {
        let mut offsets = Vec::with_capacity(slots.len());
        let mut cursor = 0usize;
        for &(size, align) in slots {
            let align = align.max(1);
            cursor = align_up(cursor, align);
            offsets.push(cursor);
            cursor += size;
        }
        (offsets, cursor)
    };
    let (offsets, state_end) = pack(state_slots);
    let (demand_offsets, demand_end) = pack(demand_state_slots);
    let (aux_offsets, aux_end) = pack(aux_slots);
    // Pad the calc-state arena to 8 so the demand-state arena starts aligned for `f64` state.
    let state = Span {
        off: 0,
        len: align_up(state_end, 8),
    };
    // Pad the demand-state arena to 8 so the `aux` arena that follows starts 8-aligned.
    let demand_state = Span {
        off: state.off + state.len,
        len: align_up(demand_end, 8),
    };
    // The per-unit aux arena (delay lines), padded to 8 so the `f32` control wires that follow stay
    // aligned. Empty (`len == 0`) when no unit declared aux memory.
    let aux = Span {
        off: demand_state.off + demand_state.len,
        len: align_up(aux_end, 8),
    };
    let control = Span {
        off: aux.off + aux.len,
        len: num_control_wires * 4,
    };
    let pmaps = Span {
        off: control.off + control.len,
        len: num_params * 4,
    };
    // One `u32` done flag per calc unit (`state_slots.len()`), `u32`-aligned after the param maps.
    let done_flags = Span {
        off: pmaps.off + pmaps.len,
        len: state_slots.len() * 4,
    };
    // The local bus stamps, 8-aligned after the done flags, then the audio and control buses.
    let local_touched = Span {
        off: align_up(done_flags.off + done_flags.len, 8),
        len: (num_local_audio_channels + num_local_control_channels) * 8,
    };
    let local_audio = Span {
        off: local_touched.off + local_touched.len,
        len: num_local_audio_channels * block_size * 4,
    };
    let local_control = Span {
        off: local_audio.off + local_audio.len,
        len: num_local_control_channels * 4,
    };
    // One `LocalBufMeta` per local buffer, `u32`-aligned after the local buses.
    let local_buf_meta = Span {
        off: local_control.off + local_control.len,
        len: num_local_bufs * core::mem::size_of::<LocalBufMeta>(),
    };
    // One `u32` audio-bus map per parameter (`/n_mapa`), `u32`-aligned after the local buffers.
    let amaps = Span {
        off: local_buf_meta.off + local_buf_meta.len,
        len: num_params * 4,
    };
    // One `f32` one-pole state per lagged param (`LagControl`), 4-byte-aligned after the audio maps.
    let lag_state = Span {
        off: amaps.off + amaps.len,
        len: num_lag_params * 4,
    };
    // One `AudioParamState` per audio param (`AudioControl`), 4-byte-aligned after the lag state.
    let audio_state = Span {
        off: lag_state.off + lag_state.len,
        len: num_audio_params * core::mem::size_of::<AudioParamState>(),
    };
    // The graph-local buffer samples go last, 4-byte-aligned, so the block can grow by each
    // `LocalBuf`'s storage at synth start without moving any other span.
    let local_bufs = Span {
        off: audio_state.off + audio_state.len,
        len: 0,
    };
    let total = local_bufs.off;
    (
        BlockLayout {
            state,
            demand_state,
            aux,
            control,
            pmaps,
            done_flags,
            local_touched,
            local_audio,
            local_control,
            local_buf_meta,
            amaps,
            lag_state,
            audio_state,
            local_bufs,
            total,
        },
        offsets,
        demand_offsets,
        aux_offsets,
    )
}

#[cfg(test)]
mod tests {
    use super::{align_up, build_layout};

    /// Lay out a block with a single 8-byte state slot and the given aux slots, returning the layout
    /// and the per-unit aux offsets. Everything but `aux_slots` is held fixed.
    fn layout(aux_slots: &[(usize, usize)]) -> (super::BlockLayout, alloc::vec::Vec<usize>) {
        let (l, _state, _demand, aux) =
            build_layout(&[(8, 4)], &[], aux_slots, 4, 1, 0, 0, 0, 0, 0, 64);
        (l, aux)
    }

    #[test]
    fn aux_empty_when_no_unit_declares_it() {
        let (l, aux) = layout(&[]);
        assert_eq!(l.aux.len, 0);
        assert!(aux.is_empty());
        // The empty aux span sits exactly where control begins; no downstream span is displaced.
        assert_eq!(l.aux.off, l.control.off);
        assert_eq!(l.aux.off, l.demand_state.off + l.demand_state.len);
    }

    #[test]
    fn aux_single_slot_is_packed_and_8_aligned() {
        let (l, aux) = layout(&[(100, 4)]);
        assert_eq!(aux, alloc::vec![0]);
        assert_eq!(l.aux.off % 8, 0);
        assert_eq!(l.aux.len, align_up(100, 8));
        assert_eq!(l.control.off, l.aux.off + l.aux.len);
    }

    #[test]
    fn aux_two_slots_pack_contiguously() {
        let (l, aux) = layout(&[(100, 4), (40, 4)]);
        assert_eq!(aux, alloc::vec![0, align_up(100, 4)]);
        assert_eq!(l.aux.len, align_up(100 + 40, 8));
    }

    #[test]
    fn aux_respects_slot_alignment() {
        let (_l, aux) = layout(&[(4, 4), (8, 8)]);
        assert_eq!(aux, alloc::vec![0, align_up(4, 8)]);
    }

    #[test]
    fn aux_grows_total_by_its_arena() {
        let base = layout(&[]).0;
        let with = layout(&[(256, 4)]).0;
        assert_eq!(with.total, base.total + align_up(256, 8));
    }
}
