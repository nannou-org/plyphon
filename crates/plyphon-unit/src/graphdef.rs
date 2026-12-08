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
use crate::unit::{AllocFn, InitFn, InputSource, LocalBufShapeFn, ProcessFn};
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

/// One output of a control UGen, in SynthDef order.
#[derive(Copy, Clone, Debug)]
pub struct ControlOutput {
    /// Index of the parameter's private value and bus maps.
    pub param: usize,
    /// The wire that receives the UGen's output.
    pub output: OutputWire,
    /// Whether this output consumes a trigger.
    pub trigger: bool,
    /// LagControl's coefficient, where applicable.
    pub lag: Option<f32>,
    /// Parameter index of the first output of this AudioControl.
    pub first: usize,
}

/// AudioControl state, indexed by audio parameter wire.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AudioControlState {
    /// Previous value of a mapped control bus.
    pub previous: f32,
    /// Age of a mapped audio bus at tick zero.
    pub age: u32,
    /// Whether this output already read the bus in its writer's block.
    pub used: u32,
    /// Bus maps of the first output at the previous calc.
    pub first_map: [u32; 2],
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
    /// For a `LocalBuf`: its declaration index and the function reading its shape from its inputs,
    /// so the synth can append its storage on the first block. `None` for every other unit.
    pub local_buf: Option<(u32, LocalBufShapeFn)>,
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

/// One graph-local buffer's (a `LocalBuf`'s) record in a synth's block, indexed by declaration
/// order. Filled on the synth's first block, when the `LocalBuf` reads its shape from its inputs
/// and its storage is appended to the block's `local_bufs` span - scsynth's `SndBuf` in
/// `parent->mLocalSndBufs`. A local buffer's number as seen by consumers is `buffer-table capacity
/// + index` (scsynth's `world->mNumSndBufs + i`), and its sample rate is the graph's audio rate.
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
    /// `1` once the storage exists; `0` before the `LocalBuf` has started, or if its allocation
    /// failed.
    pub live: u32,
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
/// the 4-byte-aligned `f32` control
/// wires, `u32` param maps, `u32` done flags, the `f32` local feedback bus, the local-buffer
/// records, the `u32` audio-bus maps, the `f32` lag state, and last the `f32` local-buffer samples
/// (which grow at synth start).
/// The spans are contiguous, hence disjoint - so `get_disjoint_mut` over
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
    /// Per-synth local feedback bus (`f32`, channel-major: `num_local_channels * block_size`) -
    /// scsynth's `LocalIn`/`LocalOut` private buffer. Persists across blocks (never cleared), so a
    /// `LocalIn` reads the value the `LocalOut` wrote last block (a one-block feedback delay). Empty
    /// when the def has no `LocalIn`/`LocalOut`.
    pub local: Span,
    /// Last-write stamp of each declared audio and control local bus channel.
    pub local_stamps: Span,
    /// One [`LocalBufMeta`] per graph-local buffer (`LocalBuf`), indexed by declaration order.
    /// Empty when the def has no `LocalBuf`.
    pub local_buf_meta: Span,
    /// Per-parameter audio-bus map (`u32`; `u32::MAX` = unmapped) for `/n_mapa`. Only audio-rate
    /// parameters read their slot; control params' slots are unused.
    pub amaps: Span,
    /// Per-output AudioControl state.
    pub audio_control: Span,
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
    /// Index into [`GraphDef::control_outputs`].
    Control(u32),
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
    control_outputs: Box<[ControlOutput]>,
    local_audio_buses: Option<usize>,
    /// Number of graph-local buffers (`LocalBuf`) the def declares.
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
        control_outputs: Box<[ControlOutput]>,
        num_local_bufs: usize,
        local_audio_buses: Option<usize>,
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
            control_outputs,
            num_local_bufs,
            local_audio_buses,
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

    /// The outputs of the def's control UGens.
    pub fn control_outputs(&self) -> &[ControlOutput] {
        &self.control_outputs
    }

    /// Audio bus width when the SCgf header declares the local buses.
    pub fn local_audio_buses(&self) -> Option<usize> {
        self.local_audio_buses
    }

    /// Number of graph-local buffers (`LocalBuf`) the def declares.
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
    local_samples: usize,
    local_channels: usize,
    num_local_bufs: usize,
    num_audio_params: usize,
    num_demand_units: usize,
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
        len: (state_slots.len() + num_demand_units) * 4,
    };
    // The per-synth local feedback bus: `num_local_channels * block_size` `f32`s, channel-major,
    // 4-byte-aligned after the done flags.
    let local = Span {
        off: done_flags.off + done_flags.len,
        len: local_samples * 4,
    };
    let local_stamps = Span {
        off: align_up(local.off + local.len, 8),
        len: local_channels * 8,
    };
    // One `LocalBufMeta` per graph-local buffer (`LocalBuf`), `u32`-aligned after the local bus.
    let local_buf_meta = Span {
        off: local_stamps.off + local_stamps.len,
        len: num_local_bufs * core::mem::size_of::<LocalBufMeta>(),
    };
    // One `u32` audio-bus map per parameter (`/n_mapa`), `u32`-aligned after the local buffers.
    let amaps = Span {
        off: local_buf_meta.off + local_buf_meta.len,
        len: num_params * 4,
    };
    let audio_control = Span {
        off: amaps.off + amaps.len,
        len: num_audio_params * core::mem::size_of::<AudioControlState>(),
    };
    // The graph-local buffer samples go last, 4-byte-aligned, so the block can grow by each
    // `LocalBuf`'s storage at synth start without moving any other span.
    let local_bufs = Span {
        off: audio_control.off + audio_control.len,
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
            local,
            local_stamps,
            local_buf_meta,
            amaps,
            audio_control,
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
            build_layout(&[(8, 4)], &[], aux_slots, 4, 1, 0, 0, 0, 0, 0);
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
