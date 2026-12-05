//! The control side of the engine - plyphon's port of the non-real-time half of scsynth's
//! command handling.
//!
//! The `Controller` owns the [`SynthDefLibrary`] and the [`UnitRegistry`]; the audio thread never
//! touches them. It *compiles* each def into an immutable [`GraphDef`] (all unit construction happens
//! here), installs it in the `World`'s resident def table once via [`Command::DefineGraphDef`], and
//! thereafter `s_new` ships only a `def_id` - the synth itself is built on the audio thread. Reactive
//! NRT work - dropping freed buffers/streams and surfacing notifications - lives in the
//! [`Nrt`](plyphon_rt::nrt::Nrt) instead.
//!
//! The controller is the sole owner of every compiled `GraphDef` (current ones in `compiled`,
//! retired ones in `retiring`). An `Arc<GraphDef>` dropped on the audio thread (a freed graph's
//! clone, or a def-table slot cleared or replaced) is therefore never the final reference, so the
//! heavy drop never lands on the audio thread.
//! [`reap_retired_defs`](Controller::reap_retired_defs) drops each retired def on the control thread
//! once `Arc::strong_count` shows the audio thread is done with it, keeping `retiring` bounded by
//! live def state rather than leaking for the engine's lifetime.

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use hashbrown::HashMap;

use rtrb::Producer;
use thiserror::Error;

use crate::synthdef::{SynthDef, SynthDefHeader, SynthDefLibrary};
use plyphon_dsp::buffer::Buffer;
use plyphon_dsp::rate::RateInfo;
use plyphon_dsp::stream::{StreamConsumer, StreamProducer, cue, cue_recording};
use plyphon_rt::command::{Command, CommandTime, ControlRef, TimedCommand};
use plyphon_rt::tree::AddAction;
use plyphon_rt::{AuxSlots, Options};
use plyphon_unit::error::BuildError;
use plyphon_unit::graphdef::GraphDef;
use plyphon_unit::unit::registry::UnitRegistry;

/// The command ring was full; the command was dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("command queue full")]
pub struct QueueFull;

/// A control command eligible for all-or-none batch submission via
/// [`Controller::try_send_batch`].
///
/// The batch surface is deliberately restricted to the commands a node-activation transition
/// needs - freeing superseded nodes, creating replacement synths, and writing control values - so
/// a batch cannot smuggle arbitrary real-time state changes across the ring. Each variant maps
/// one-to-one to the corresponding single-command method ([`Controller::free`],
/// [`Controller::synth_new_with_id`], [`Controller::set_control`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ControllerBatchCommand {
    /// Free node `node` (deeply for a group), as [`Controller::free`].
    FreeNode {
        /// The node id to free.
        node: i32,
    },
    /// Create a synth from the compiled def `def_id` with a caller-chosen client id, as
    /// [`Controller::synth_new_with_id`]. Obtain `def_id` up front from
    /// [`Controller::ensure_compiled`], which also installs the def in the `World`'s table ahead
    /// of the batch.
    AddSynth {
        /// The caller-chosen client id for the new synth.
        id: i32,
        /// The compiled def's id, from [`Controller::ensure_compiled`].
        def_id: u32,
        /// The node the add action is relative to.
        target: i32,
        /// Where to place the new synth relative to `target`.
        action: AddAction,
    },
    /// Set control parameter `param` of node `node` to `value`, as
    /// [`Controller::set_control`].
    SetControl {
        /// The target node id.
        node: i32,
        /// The control parameter index on `node`.
        param: usize,
        /// The value to write.
        value: f32,
    },
}

/// Failure to create a new synth.
#[derive(Debug, Error)]
pub enum SynthNewError {
    /// No SynthDef registered under the given name.
    #[error("unknown synthdef: {0}")]
    UnknownDef(String),
    /// The SynthDef failed to compile.
    #[error(transparent)]
    Build(#[from] BuildError),
    /// More distinct synthdefs were used than the engine's `max_synthdefs` allows.
    #[error("too many synthdefs (limit reached)")]
    TooManyDefs,
    /// The command ring was full.
    #[error("command queue full")]
    QueueFull,
    /// The automatic client node id space is exhausted (ids are engine-lifetime and never
    /// reclaimed). A host needing id reuse manages its own ids via
    /// [`Controller::synth_new_with_id`].
    #[error("automatic node id space exhausted")]
    NodeIdExhausted,
}

/// Failure to create a group with an automatically assigned node id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum GroupNewError {
    /// The command ring was full. Nothing was published and the id was not consumed, so the call
    /// can be retried.
    #[error("command queue full")]
    QueueFull,
    /// The automatic client node id space is exhausted (ids are engine-lifetime and never
    /// reclaimed). A host needing id reuse manages its own ids via
    /// [`Controller::new_group_with_id`].
    #[error("automatic node id space exhausted")]
    NodeIdExhausted,
}

/// The control side of the engine.
pub struct Controller {
    registry: UnitRegistry,
    defs: SynthDefLibrary,
    /// Per-def headers keyed by def name, absent for a default one: scsynth's `Reblock(n)` /
    /// `Resample(n)` and local buffer and bus counts. The authored `SynthDef` carries no such field
    /// (it is constructed by literal in many places), so the header rides alongside here and is
    /// threaded into `compile`.
    headers: HashMap<String, SynthDefHeader>,
    /// Current compiled def per name (also the controller's retained `Arc` for it).
    compiled: HashMap<String, Arc<GraphDef>>,
    /// Stable name -> `def_id`, assigned on first compile and reused across recompiles.
    def_ids: HashMap<String, u32>,
    /// `def_id` -> the compiled def's [`num_pool_slots`](GraphDef::num_pool_slots), so a batched
    /// synth creation (which names only the `def_id`) sizes its allocation table in `O(1)`.
    pool_slots: Vec<usize>,
    /// Retired compiled defs (superseded by a redefinition, or freed) awaiting their last
    /// audio-thread reference to drop; drained by [`reap_retired_defs`](Self::reap_retired_defs).
    /// A freed def carries its `def_id`, which returns to `free_def_ids` once the def is reaped.
    retiring: Vec<(Arc<GraphDef>, Option<u32>)>,
    /// `def_id`s of freed defs, reused before minting a new one.
    free_def_ids: Vec<u32>,
    next_def_id: u32,
    audio: RateInfo,
    control: RateInfo,
    max_synthdefs: usize,
    max_wire_bufs: usize,
    max_unit_outputs: usize,
    /// Capacity of the World's node-op buffer, grown by a def that can emit more in one block.
    node_op_capacity: usize,
    tx: Producer<TimedCommand>,
    /// The time tag applied to commands while a scheduling window is open (see
    /// [`Controller::begin_scheduled`]); [`CommandTime::Immediate`] otherwise.
    schedule: CommandTime,
    next_id: i32,
}

impl Controller {
    pub(crate) fn new(
        options: &Options,
        audio: RateInfo,
        control: RateInfo,
        tx: Producer<TimedCommand>,
    ) -> Self {
        Controller {
            registry: UnitRegistry::with_builtins(),
            defs: SynthDefLibrary::new(),
            headers: HashMap::new(),
            compiled: HashMap::new(),
            def_ids: HashMap::new(),
            pool_slots: vec![0; options.max_synthdefs],
            retiring: Vec::new(),
            free_def_ids: Vec::new(),
            next_def_id: 0,
            audio,
            control,
            max_synthdefs: options.max_synthdefs,
            max_wire_bufs: options.max_wire_bufs,
            max_unit_outputs: options.max_unit_outputs,
            node_op_capacity: options.max_nodes.max(1),
            tx,
            schedule: CommandTime::Immediate,
            // Client node ids start above the root group (id 0).
            next_id: 1000,
        }
    }

    /// Open a scheduling window: commands issued until [`end_scheduled`](Self::end_scheduled) take
    /// effect at `time` (an absolute OSC/NTP time) instead of immediately, letting the OSC
    /// front-end honour a bundle's time tag. Def installs are always immediate regardless, so a
    /// scheduled `synth_new`'s def is resident before it fires.
    ///
    /// Returns the previous schedule time, so a caller applying a nested time-tagged bundle can
    /// restore the enclosing window with `begin_scheduled(prev)`.
    pub fn begin_scheduled(&mut self, time: CommandTime) -> CommandTime {
        core::mem::replace(&mut self.schedule, time)
    }

    /// Close the scheduling window opened by [`begin_scheduled`](Self::begin_scheduled); subsequent
    /// commands are immediate again.
    pub fn end_scheduled(&mut self) {
        self.schedule = CommandTime::Immediate;
    }

    /// Push `command` to the RT ring with the controller's current schedule time.
    fn send(&mut self, command: Command) -> Result<(), QueueFull> {
        self.push(self.schedule, command)
    }

    /// Push `command` to the RT ring to take effect immediately, ignoring any open scheduling
    /// window (for control-side bookkeeping that must be resident before later commands fire).
    fn send_now(&mut self, command: Command) -> Result<(), QueueFull> {
        self.push(CommandTime::Immediate, command)
    }

    /// The single point at which a command crosses to the RT side, wrapped with its time tag.
    fn push(&mut self, time: CommandTime, command: Command) -> Result<(), QueueFull> {
        self.tx
            .push(TimedCommand { time, command })
            .map_err(|_| QueueFull)
    }

    /// Mutable access to the unit registry, for registering custom units.
    pub fn registry_mut(&mut self) -> &mut UnitRegistry {
        &mut self.registry
    }

    /// Shared access to the unit registry, e.g. to enumerate or look up
    /// registered units without taking `&mut self`.
    pub fn registry(&self) -> &UnitRegistry {
        &self.registry
    }

    /// The engine's audio sample rate in Hz (e.g. to stamp a freshly allocated buffer).
    pub fn sample_rate(&self) -> f64 {
        self.audio.sample_rate
    }

    /// Add (or replace) a synth definition. Compilation is deferred to the first `synth_new` that
    /// uses it (so it can surface a [`BuildError`]); redefining a name retires any current compiled
    /// form (see [`reap_retired_defs`](Self::reap_retired_defs)) and forces a recompile on next use.
    pub fn add_synthdef(&mut self, def: SynthDef) {
        self.add_synthdef_header(def, SynthDefHeader::default());
    }

    /// Add (or replace) a synth definition that runs *reblocked* - its graph at a smaller control
    /// block `block_size` (scsynth's `Reblock(n)`): finer envelope/trigger timing and lower-latency
    /// `LocalIn`/`LocalOut` feedback. `block_size` must be a power of two no larger than the World
    /// block, else the deferred compile fails with [`BuildError::InvalidReblock`]. The plyphon analogue
    /// of a SynthDef carrying a `Reblock`, for callers that author defs in memory rather than parsing
    /// scsynth's binary v3 format.
    pub fn add_synthdef_reblocked(&mut self, def: SynthDef, block_size: usize) {
        let header = SynthDefHeader {
            reblock: Some(block_size),
            ..Default::default()
        };
        self.add_synthdef_header(def, header);
    }

    /// Add (or replace) a synth definition that runs *oversampled* by `factor` (scsynth's
    /// `Resample(n)`): its graph runs at `factor`x the World sample rate, reducing aliasing in
    /// nonlinear units. `factor` must be a power of two, else the deferred compile fails with
    /// [`BuildError::InvalidResample`].
    pub fn add_synthdef_resampled(&mut self, def: SynthDef, factor: usize) {
        let header = SynthDefHeader {
            resample: factor,
            ..Default::default()
        };
        self.add_synthdef_header(def, header);
    }

    /// Add (or replace) a synth definition with its header: its `Reblock`/`Resample` and the local
    /// buffers and local bus channels its synths have - the canonical entry the binary-def parser
    /// uses (a v3 `.scsyndef`'s header). The `add_synthdef*` helpers delegate here. A def that uses
    /// `LocalBuf`, `LocalIn` or `LocalOut` declares their counts here, as sclang writes them; a
    /// default header has none, as a version 1 or 2 def.
    pub fn add_synthdef_header(&mut self, def: SynthDef, header: SynthDefHeader) {
        if header == SynthDefHeader::default() {
            self.headers.remove(&def.name);
        } else {
            self.headers.insert(def.name.clone(), header);
        }
        self.insert_def(def);
    }

    /// Shared body of the `add_synthdef*` methods: retire any compiled form and store.
    fn insert_def(&mut self, def: SynthDef) {
        // A redefinition keeps the name's `def_id`, so there is no id to reclaim.
        if let Some(old) = self.compiled.remove(&def.name) {
            self.retiring.push((old, None));
        }
        self.defs.insert(def);
        self.reap_retired_defs();
    }

    /// The name of the def compiled into def-table slot `def_id`, if it is still there.
    pub fn def_name(&self, def_id: u32) -> Option<&str> {
        let mut names = self.def_ids.iter();
        names
            .find(|&(_, &id)| id == def_id)
            .map(|(name, _)| name.as_str())
    }

    /// Look up a registered synth definition (e.g. to resolve a parameter index by name).
    pub fn synthdef(&self, name: &str) -> Option<&SynthDef> {
        self.defs.get(name)
    }

    /// Free the synth definition named `name` (scsynth's `/d_free`): empty its resident `World`
    /// def-table slot and forget its authored and compiled forms, so a later [`synth_new`](Self::synth_new)
    /// with this name fails until the def is added again. Returns whether a def by that name existed.
    ///
    /// The compiled `Arc` is retired (see [`reap_retired_defs`](Self::reap_retired_defs)), so the
    /// def-table slot's drop on the audio thread is never the final reference. The `def_id` is
    /// reused by another def once the retired def is reaped, so the id space is bounded by live
    /// defs, as scsynth's def table is.
    pub fn free_def(&mut self, name: &str) -> Result<bool, QueueFull> {
        let known = self.defs.get(name).is_some() || self.compiled.contains_key(name);
        if !known {
            return Ok(false);
        }
        // Clear the resident slot first: the slot is itself a strong ref, so reaping relies on it
        // dropping for a retired def's count to fall to 1 (see `reap_retired_defs`).
        if let Some(&def_id) = self.def_ids.get(name) {
            self.send_now(Command::FreeGraphDef { def_id })?;
        }
        let freed_id = self.def_ids.remove(name);
        if let Some(old) = self.compiled.remove(name) {
            self.retiring.push((old, freed_id));
        } else if let Some(def_id) = freed_id {
            self.free_def_ids.push(def_id);
        }
        self.defs.remove(name);
        self.headers.remove(name);
        self.reap_retired_defs();
        Ok(true)
    }

    /// Free every registered synth definition (scsynth's `/d_freeAll`).
    pub fn free_all_defs(&mut self) -> Result<(), QueueFull> {
        // Collect names first: `free_def` mutates the library, so it can't borrow it for iteration.
        let names: Vec<String> = self.defs.names().map(ToString::to_string).collect();
        for name in names {
            self.free_def(&name)?;
        }
        Ok(())
    }

    /// Drop every retired `GraphDef` the audio thread has finished with, reclaiming its memory
    /// (and any freed `def_id`) on the control thread. Cheap; [`add_synthdef`](Self::add_synthdef)
    /// and [`free_def`](Self::free_def) call it opportunistically, but a long-running host should
    /// also call it periodically (e.g. once per control tick) so a def pinned only by a since-freed synth
    /// is reclaimed promptly rather than waiting for the next def change.
    ///
    /// A retired def's `Arc::strong_count` reaching 1 means this `Vec` holds the only remaining
    /// strong reference: the `World` has cleared or replaced its def-table slot *and* every synth
    /// that used it has been freed. Acting on that is sound because the audio thread can only mint a
    /// new `Arc<GraphDef>` clone via a def-table slot that still points at the def, and that slot is
    /// itself a strong reference - so while any new clone is possible the count is already >= 2.
    /// `strong_count == 1` is therefore a stable terminal state (no later clone can occur), and the
    /// relaxed snapshot can only ever read stale-high (reaping one cycle late), never stale-low.
    pub fn reap_retired_defs(&mut self) {
        let free_def_ids = &mut self.free_def_ids;
        self.retiring.retain(|(def, def_id)| {
            let live = Arc::strong_count(def) > 1;
            if !live {
                free_def_ids.extend(*def_id);
            }
            live
        });
    }

    /// The number of retired `GraphDef`s still awaiting reclamation (not yet dropped by
    /// [`reap_retired_defs`](Self::reap_retired_defs) because the audio thread still references
    /// them). A diagnostic counterpart to [`World::rt_memory_used`](plyphon_rt::world::World::rt_memory_used);
    /// it should stay bounded by live def state, never growing without bound.
    pub fn retired_defs_len(&self) -> usize {
        self.retiring.len()
    }

    /// Create a synth from definition `def_name` and link it under group `target`.
    ///
    /// The def is compiled (and installed in the `World`'s def table) on first use; the synth itself
    /// is constructed on the audio thread. Returns the new synth's client id. On any error nothing
    /// is published and the automatic id is not consumed, so the call can be retried.
    ///
    /// To apply initial control values before the synth's first block (scsynth's `/s_new` trailing
    /// `[control, value]` pairs), pick an id and submit the create together with its control
    /// writes via [`Controller::try_send_batch`], or issue the create and
    /// [`set_control`](Controller::set_control)s inside one scheduled window
    /// ([`Controller::begin_scheduled`]): commands drained in the same block apply before the
    /// synth's first tick, and unit `init` runs on that first tick reading the live values.
    pub fn synth_new(
        &mut self,
        def_name: &str,
        target: i32,
        action: AddAction,
    ) -> Result<i32, SynthNewError> {
        let id = self.auto_id().ok_or(SynthNewError::NodeIdExhausted)?;
        self.synth_new_with_id(id, def_name, target, action)?;
        self.next_id += 1;
        Ok(id)
    }

    /// Create a synth with a caller-chosen client id (e.g. an id from an OSC `/s_new`).
    pub fn synth_new_with_id(
        &mut self,
        id: i32,
        def_name: &str,
        target: i32,
        action: AddAction,
    ) -> Result<(), SynthNewError> {
        let (def_id, pool_slots) = self.compiled_def(def_name)?;
        let aux = AuxSlots::new(pool_slots);
        self.send(Command::AddSynth {
            id,
            def_id,
            target,
            action,
            aux,
        })
        .map_err(|_| SynthNewError::QueueFull)?;
        Ok(())
    }

    /// Ensure `def_name` is compiled and resident in the `World`'s def table,
    /// returning its stable `def_id`. Idempotent: an already-compiled def
    /// returns immediately.
    ///
    /// [`add_synthdef`](Self::add_synthdef) defers compilation to the first
    /// [`synth_new`](Self::synth_new) that uses the def; a host with a
    /// real-time deadline (e.g. launching synths on a musical beat) should
    /// call this ahead of time - at load/prepare, or right after a
    /// redefinition - so `synth_new` is a pure pool-alloc instantiation and
    /// never compiles on the deadline path. The `DefineGraphDef` install is
    /// sent immediately (ignoring any open scheduling window), so a
    /// subsequently scheduled `synth_new` finds the def resident.
    pub fn ensure_compiled(&mut self, def_name: &str) -> Result<u32, SynthNewError> {
        self.compiled_def(def_name).map(|(def_id, _)| def_id)
    }

    /// [`ensure_compiled`](Self::ensure_compiled), also returning the compiled def's
    /// [`num_pool_slots`](GraphDef::num_pool_slots), so creating a synth looks the def up once.
    fn compiled_def(&mut self, def_name: &str) -> Result<(u32, usize), SynthNewError> {
        if let Some(def) = self.compiled.get(def_name) {
            return Ok((self.def_ids[def_name], def.num_pool_slots()));
        }
        // Compile the authored def (the only place unit construction / allocation happens).
        let header = self.headers.get(def_name).copied().unwrap_or_default();
        let graphdef = {
            let authored = self
                .defs
                .get(def_name)
                .ok_or_else(|| SynthNewError::UnknownDef(def_name.to_string()))?;
            authored.compile(
                &self.registry,
                &self.audio,
                &self.control,
                self.max_wire_bufs,
                self.max_unit_outputs,
                &header,
            )?
        };
        // Assign a stable def_id (reused if this name was compiled before, else a freed id).
        let def_id = match self.def_ids.get(def_name).copied() {
            Some(id) => id,
            None => {
                let id = match self.free_def_ids.pop() {
                    Some(id) => id,
                    None => {
                        let id = self.next_def_id;
                        if id as usize >= self.max_synthdefs {
                            return Err(SynthNewError::TooManyDefs);
                        }
                        self.next_def_id += 1;
                        id
                    }
                };
                self.def_ids.insert(def_name.to_string(), id);
                id
            }
        };
        let def = Arc::new(graphdef);
        let max_node_ops = def.max_node_ops();
        let node_ops =
            (max_node_ops > self.node_op_capacity).then(|| Vec::with_capacity(max_node_ops));
        self.send_now(Command::DefineGraphDef {
            def_id,
            def: Arc::clone(&def),
            node_ops,
        })
        .map_err(|_| SynthNewError::QueueFull)?;
        self.node_op_capacity = self.node_op_capacity.max(max_node_ops);
        let pool_slots = def.num_pool_slots();
        self.pool_slots[def_id as usize] = pool_slots;
        self.compiled.insert(def_name.to_string(), def);
        Ok((def_id, pool_slots))
    }

    /// Create an empty group under group `target`. Returns the new group's client id. On any error
    /// nothing is published and the automatic id is not consumed, so the call can be retried.
    pub fn new_group(&mut self, target: i32, action: AddAction) -> Result<i32, GroupNewError> {
        let id = self.auto_id().ok_or(GroupNewError::NodeIdExhausted)?;
        self.new_group_with_id(id, target, action)
            .map_err(|QueueFull| GroupNewError::QueueFull)?;
        self.next_id += 1;
        Ok(id)
    }

    /// The next automatic client node id, or `None` once the positive id space is exhausted.
    /// `i32::MAX` itself is never allocated, so a successful use can always advance without
    /// overflow.
    fn auto_id(&self) -> Option<i32> {
        (self.next_id != i32::MAX).then_some(self.next_id)
    }

    /// Create an empty group with a caller-chosen client id (e.g. an id from an OSC `/g_new`).
    pub fn new_group_with_id(
        &mut self,
        id: i32,
        target: i32,
        action: AddAction,
    ) -> Result<(), QueueFull> {
        self.send(Command::AddGroup { id, target, action })
    }

    /// Set control parameter `param` of node `node` to `value`, unmapping it from any bus (scsynth's
    /// `/n_set`).
    pub fn set_control(&mut self, node: i32, param: usize, value: f32) -> Result<(), QueueFull> {
        let control = ControlRef::Index(param);
        self.send(Command::SetControl {
            node,
            control,
            value,
        })
    }

    /// Set channel `channel` of the control named `name` of node `node` (of each synth below it, for
    /// a group) to `value`, unmapping it, in each synth whose def has that control and channel
    /// (scsynth's `/n_set` by name).
    pub fn set_named_control(
        &mut self,
        node: i32,
        name: &str,
        channel: usize,
        value: f32,
    ) -> Result<(), QueueFull> {
        let control = ControlRef::Name(name.into(), channel);
        self.send(Command::SetControl {
            node,
            control,
            value,
        })
    }

    /// Set control bus channel `bus` to `value` (scsynth's `/c_set`).
    pub fn set_control_bus(&mut self, bus: u32, value: f32) -> Result<(), QueueFull> {
        self.send(Command::SetControlBus { bus, value })
    }

    /// Set consecutive control bus channels from `start` to `values` (scsynth's `/c_setn`).
    pub fn set_control_bus_n(&mut self, start: u32, values: &[f32]) -> Result<(), QueueFull> {
        for (i, &value) in values.iter().enumerate() {
            self.set_control_bus(start + i as u32, value)?;
        }
        Ok(())
    }

    /// Map control parameter `param` of node `node` to control `bus`, or unmap it with `None`
    /// (scsynth's `/n_map`). While mapped, the parameter reads the bus each block.
    pub fn map_control(
        &mut self,
        node: i32,
        param: usize,
        bus: Option<u32>,
    ) -> Result<(), QueueFull> {
        let control = ControlRef::Index(param);
        self.send(Command::MapControl { node, control, bus })
    }

    /// Map channel `channel` of the control named `name` of node `node`, as
    /// [`set_named_control`](Self::set_named_control) resolves it, to control `bus`, or unmap it
    /// with `None` (scsynth's `/n_map` by name).
    pub fn map_named_control(
        &mut self,
        node: i32,
        name: &str,
        channel: usize,
        bus: Option<u32>,
    ) -> Result<(), QueueFull> {
        let control = ControlRef::Name(name.into(), channel);
        self.send(Command::MapControl { node, control, bus })
    }

    /// Map `count` consecutive control parameters of `node` (from `param`) to consecutive control
    /// buses (from `bus`), or unmap them all with `None` (scsynth's `/n_mapn`).
    pub fn map_control_n(
        &mut self,
        node: i32,
        param: usize,
        bus: Option<u32>,
        count: usize,
    ) -> Result<(), QueueFull> {
        for i in 0..count {
            let mapped = bus.map(|b| b + i as u32);
            self.map_control(node, param + i, mapped)?;
        }
        Ok(())
    }

    /// Map control parameter `param` of node `node` to audio `bus`, or unmap it with `None`
    /// (scsynth's `/n_mapa`). While mapped, an `AudioControl` parameter reads the bus's block and any
    /// other parameter its first sample, each block.
    pub fn map_control_audio(
        &mut self,
        node: i32,
        param: usize,
        bus: Option<u32>,
    ) -> Result<(), QueueFull> {
        let control = ControlRef::Index(param);
        self.send(Command::MapControlAudio { node, control, bus })
    }

    /// Map channel `channel` of the control named `name` of node `node`, as
    /// [`set_named_control`](Self::set_named_control) resolves it, to audio `bus`, or unmap it with
    /// `None` (scsynth's `/n_mapa` by name).
    pub fn map_named_control_audio(
        &mut self,
        node: i32,
        name: &str,
        channel: usize,
        bus: Option<u32>,
    ) -> Result<(), QueueFull> {
        let control = ControlRef::Name(name.into(), channel);
        self.send(Command::MapControlAudio { node, control, bus })
    }

    /// Map `count` consecutive control parameters of `node` (from `param`) to consecutive audio
    /// buses (from `bus`), or unmap them all with `None` (scsynth's `/n_mapan`).
    pub fn map_control_audio_n(
        &mut self,
        node: i32,
        param: usize,
        bus: Option<u32>,
        count: usize,
    ) -> Result<(), QueueFull> {
        for i in 0..count {
            let mapped = bus.map(|b| b + i as u32);
            self.map_control_audio(node, param + i, mapped)?;
        }
        Ok(())
    }

    /// Free node `node` (deeply for a group: the group and its whole subtree).
    pub fn free(&mut self, node: i32) -> Result<(), QueueFull> {
        self.send(Command::FreeNode { node })
    }

    /// Enqueue `commands` all-or-none.
    ///
    /// If the command ring has room for the whole slice, every command is enqueued in order (at
    /// the controller's current schedule time) and `Ok(())` is returned; otherwise nothing is
    /// enqueued and [`QueueFull`] is returned. The whole batch is published with a single
    /// write-index commit, so the RT side can never drain a prefix of it: the batch lands in one
    /// block's command drain, with no partial application under backpressure.
    ///
    /// This is also the `/s_new`-with-controls recipe. scsynth applies `/s_new`'s trailing
    /// `[control, value]` pairs through the same path as `/n_set`, on creation, before the node's
    /// first calc - so batching an [`AddSynth`](ControllerBatchCommand::AddSynth) with its
    /// [`SetControl`](ControllerBatchCommand::SetControl)s puts the values in place before the
    /// synth's first `init`/`process` tick, exactly as `/s_new <def> <id> ... [<control> <value>]...`
    /// does. It equally covers an activation transition - old-node frees followed by new-node
    /// control writes - as one atomic unit. On [`QueueFull`] the caller can retry the whole batch
    /// on a later block.
    pub fn try_send_batch(&mut self, commands: &[ControllerBatchCommand]) -> Result<(), QueueFull> {
        let time = self.schedule;
        let pool_slots = &self.pool_slots;
        let chunk = self
            .tx
            .write_chunk_uninit(commands.len())
            .map_err(|_| QueueFull)?;
        chunk.fill_from_iter(commands.iter().map(|command| {
            let command = match *command {
                ControllerBatchCommand::FreeNode { node } => Command::FreeNode { node },
                ControllerBatchCommand::AddSynth {
                    id,
                    def_id,
                    target,
                    action,
                } => Command::AddSynth {
                    id,
                    def_id,
                    target,
                    action,
                    // An unknown `def_id` gets an empty table; the World then fails the create if
                    // the def resident there needs slots.
                    aux: AuxSlots::new(pool_slots.get(def_id as usize).copied().unwrap_or(0)),
                },
                ControllerBatchCommand::SetControl { node, param, value } => Command::SetControl {
                    node,
                    control: ControlRef::Index(param),
                    value,
                },
            };
            TimedCommand { time, command }
        }));
        Ok(())
    }

    /// Move node `node` to `target`/`action` (scsynth's `/g_head`, `/g_tail`, `/n_before`,
    /// `/n_after`).
    pub fn move_node(
        &mut self,
        node: i32,
        target: i32,
        action: AddAction,
    ) -> Result<(), QueueFull> {
        self.send(Command::MoveNode {
            node,
            target,
            action,
        })
    }

    /// Free every node in group `group`, leaving it empty (scsynth's `/g_freeAll`).
    pub fn free_all(&mut self, group: i32) -> Result<(), QueueFull> {
        self.send(Command::FreeAll { group })
    }

    /// Free every synth in group `group` and its subgroups, keeping the groups (`/g_deepFree`).
    pub fn deep_free(&mut self, group: i32) -> Result<(), QueueFull> {
        self.send(Command::DeepFree { group })
    }

    /// Pause or resume node `node` (scsynth's `/n_run`).
    pub fn node_run(&mut self, node: i32, run: bool) -> Result<(), QueueFull> {
        self.send(Command::NodeRun { node, run })
    }

    /// Clear every command still pending in the `World`'s scheduler (scsynth's `/clearSched`). Sent
    /// immediately, ignoring any open scheduling window.
    pub fn clear_sched(&mut self) -> Result<(), QueueFull> {
        self.send_now(Command::ClearSched)
    }

    /// Install (or replace) the buffer at `index` with an already-built buffer.
    ///
    /// The buffer is built off the audio thread (this is where any allocation or sample loading
    /// happens); the `World` only does an O(1) swap and routes any previous buffer to the trash ring.
    pub fn buffer_set(&mut self, index: usize, buffer: Box<Buffer>) -> Result<(), QueueFull> {
        self.send(Command::SetBuffer { index, buffer })
    }

    /// Allocate a zeroed buffer of `num_frames` x `num_channels` at `index` (scsynth's `/b_alloc`).
    pub fn buffer_alloc(
        &mut self,
        index: usize,
        num_frames: usize,
        num_channels: usize,
        sample_rate: f64,
    ) -> Result<(), QueueFull> {
        let buffer = Box::new(Buffer::zeroed(num_frames, num_channels, sample_rate));
        self.buffer_set(index, buffer)
    }

    /// Free the buffer at `index` (scsynth's `/b_free`).
    pub fn buffer_free(&mut self, index: usize) -> Result<(), QueueFull> {
        self.send(Command::FreeBuffer { index })
    }

    /// Overwrite one sample of the buffer at `index`, in place (scsynth's `/b_set`/`/b_setn`).
    /// `sample` is a flat interleaved index (`frame * num_channels + channel`).
    pub fn buffer_set_sample(
        &mut self,
        index: usize,
        sample: usize,
        value: f32,
    ) -> Result<(), QueueFull> {
        self.send(Command::SetBufferSample {
            index,
            sample,
            value,
        })
    }

    /// Fill `count` consecutive samples of the buffer at `index` with `value`, from flat index
    /// `start` (scsynth's `/b_fill`).
    pub fn buffer_fill(
        &mut self,
        index: usize,
        start: usize,
        count: usize,
        value: f32,
    ) -> Result<(), QueueFull> {
        self.send(Command::FillBuffer {
            index,
            start,
            count,
            value,
        })
    }

    /// Overwrite the sample-rate metadata of the buffer at `index` (scsynth's `/b_setSampleRate`).
    pub fn buffer_set_sample_rate(
        &mut self,
        index: usize,
        sample_rate: f64,
    ) -> Result<(), QueueFull> {
        self.send(Command::SetBufferSampleRate { index, sample_rate })
    }

    /// Copy `count` interleaved samples from buffer `src` (flat `src_start`) into buffer `dst` (flat
    /// `dst_start`), on the audio thread (`/b_gen "copy"`). Overlap-safe; clamped to both buffers.
    pub fn buffer_copy_region(
        &mut self,
        dst: usize,
        dst_start: usize,
        src: usize,
        src_start: usize,
        count: usize,
    ) -> Result<(), QueueFull> {
        self.send(Command::CopyBufferRegion {
            dst,
            dst_start,
            src,
            src_start,
            count,
        })
    }

    /// Copy live frames as scsynth's `/b_gen "copy"` does.
    pub fn buffer_generate_copy(
        &mut self,
        dst: usize,
        dst_start: i32,
        src: usize,
        src_start: i32,
        count: i32,
    ) -> Result<(), QueueFull> {
        self.send(Command::GenerateBufferCopy {
            dst,
            dst_start,
            src,
            src_start,
            count,
        })
    }

    /// Apply a harmonic generator to the live buffer, after any earlier queued writes.
    pub fn buffer_generate(
        &mut self,
        index: usize,
        generator: plyphon_dsp::bgen::BufferGenerator,
        flags: i32,
        args: Box<[f32]>,
    ) -> Result<(), QueueFull> {
        self.send(Command::GenerateBuffer {
            index,
            generator,
            flags,
            args,
        })
    }

    /// Prepare a partitioned convolution IR from live buffer samples (scsynth's
    /// `/b_gen "PreparePartConv"`).
    #[cfg(feature = "fft")]
    pub fn buffer_prepare_part_conv(
        &mut self,
        dst: usize,
        src: usize,
        fft_size: usize,
    ) -> Result<(), QueueFull> {
        // scfft_create refuses sizes outside its range. Non-power-of-two sizes can overrun the
        // frame in scsynth's FFT, and sizes below two also make its partition divisor zero.
        if !plyphon_dsp::fft::is_supported_size(fft_size) {
            return Ok(());
        }
        // One FFT input frame, then one spectrum.
        let workspace = Box::new(Buffer::zeroed(fft_size * 2, 1, 0.0));
        self.send(Command::PreparePartConv {
            dst,
            src,
            workspace,
        })
    }

    /// Splice `src` into the live buffer at `index`, starting at flat (interleaved) index `dst_start`,
    /// leaving the buffer's dimensions unchanged (scsynth's `/b_read` into an already-allocated
    /// buffer). The buffer stays in place; `src` is copied in (clamped to both buffers) then trashed
    /// off the audio thread. Build `src` off the audio thread (the file region, already decoded).
    pub fn buffer_write_region(
        &mut self,
        index: usize,
        dst_start: usize,
        src: Box<Buffer>,
    ) -> Result<(), QueueFull> {
        self.send(Command::WriteBufferRegion {
            index,
            dst_start,
            src,
        })
    }

    /// Cue a disk-streaming buffer at `index` (scsynth's `Buffer.cueSoundFile`).
    ///
    /// Allocates a queue of `num_chunks` chunks of `chunk_frames` frames each (off the audio thread)
    /// and installs the RT-side playback endpoint. Returns the [`StreamProducer`] for a feeder to
    /// fill from a sound source; `DiskIn.ar(channels, index)` plays it.
    pub fn buffer_cue(
        &mut self,
        index: usize,
        channels: usize,
        sample_rate: f64,
        chunk_frames: usize,
        num_chunks: usize,
    ) -> Result<StreamProducer, QueueFull> {
        let (playback, producer) = cue(channels, sample_rate, chunk_frames, num_chunks);
        self.send(Command::CueStream { index, playback })?;
        Ok(producer)
    }

    /// Cue a recording stream at `index`: allocate a queue of `num_chunks` chunks of `chunk_frames`
    /// frames each (off the audio thread) and install the RT-side recording endpoint, returning the
    /// [`StreamConsumer`] the caller drains. Shared by [`buffer_cue_write`](Self::buffer_cue_write)
    /// (disk) and [`cue_scope`](Self::cue_scope) (live monitoring) - they differ only in what the
    /// caller does with the consumer.
    fn cue_recording_into(
        &mut self,
        index: usize,
        channels: usize,
        sample_rate: f64,
        chunk_frames: usize,
        num_chunks: usize,
    ) -> Result<StreamConsumer, QueueFull> {
        let (recording, consumer) = cue_recording(channels, sample_rate, chunk_frames, num_chunks);
        self.send(Command::CueRecording { index, recording })?;
        Ok(consumer)
    }

    /// Cue a disk-streaming *recording* buffer at `index`, for `DiskOut`.
    ///
    /// Allocates a queue of `num_chunks` chunks of `chunk_frames` frames each (off the audio thread)
    /// and installs the RT-side recording endpoint. Returns the [`StreamConsumer`] for a drainer to
    /// write to a sink; `DiskOut.ar(index, channels)` fills it.
    pub fn buffer_cue_write(
        &mut self,
        index: usize,
        channels: usize,
        sample_rate: f64,
        chunk_frames: usize,
        num_chunks: usize,
    ) -> Result<StreamConsumer, QueueFull> {
        self.cue_recording_into(index, channels, sample_rate, chunk_frames, num_chunks)
    }

    /// Cue a live *scope* stream at `index`, for `ScopeOut`.
    ///
    /// The same chunked recording transport as [`buffer_cue_write`](Self::buffer_cue_write), but for
    /// monitoring rather than disk: `ScopeOut.ar(index, channels)` streams every sample of its input
    /// into the returned [`StreamConsumer`], which the app drains off the audio thread
    /// (`pop_filled`/`recycle`) to display or analyse - plyphon's shared-memory-free equivalent of
    /// scsynth's `ScopeOut2`. Several `ScopeOut` units on distinct `index`es tap several points at
    /// once, each a separate cued stream. Free the slot with
    /// [`close_recording`](Self::close_recording) (or by dropping the consumer) when done.
    pub fn cue_scope(
        &mut self,
        index: usize,
        channels: usize,
        sample_rate: f64,
        chunk_frames: usize,
        num_chunks: usize,
    ) -> Result<StreamConsumer, QueueFull> {
        self.cue_recording_into(index, channels, sample_rate, chunk_frames, num_chunks)
    }

    /// Close a left-open `DiskOut` recording at `index` (`/b_close`): flush its final partial chunk to
    /// the consumer (mirroring scsynth's `DiskOut_Dtor`), then free the slot. The dropped recording
    /// abandons the consumer, so a drainer reaches [`StreamConsumer::is_finished`](plyphon_dsp::stream::StreamConsumer::is_finished)
    /// once the flushed tail is drained. Immediate (`send_now`): a host action, never time-tagged.
    pub fn close_recording(&mut self, index: usize) -> Result<(), QueueFull> {
        self.send_now(Command::CloseRecording { index })
    }

    /// Snapshot the in-memory buffer at `index` to a host sink (scsynth's `/b_write`, `leaveOpen=0`).
    ///
    /// Unlike [`buffer_cue_write`](Self::buffer_cue_write) - which installs a *recording* slot for
    /// `DiskOut` to fill with live audio - this leaves the buffer in place and has the engine copy its
    /// existing samples into a fresh recording stream over the following blocks (back-pressured by the
    /// returned [`StreamConsumer`]'s recycle ring), so RT readers are undisturbed. Allocates the chunk
    /// pool off the audio thread; drain the returned consumer to a sink and poll
    /// [`StreamConsumer::is_finished`](plyphon_dsp::stream::StreamConsumer::is_finished) (or
    /// `StreamDrainer::is_done` in `plyphon-buffers`) for when the copy is complete.
    /// `channels`/`sample_rate` should match the buffer (they head the written file).
    /// Immediate (`send_now`): the copy-out is a host action the dispatcher drives after queueing, so
    /// it never rides a bundle time tag.
    pub fn buffer_write_out(
        &mut self,
        index: usize,
        channels: usize,
        sample_rate: f64,
        chunk_frames: usize,
        num_chunks: usize,
    ) -> Result<StreamConsumer, QueueFull> {
        let (recording, consumer) = cue_recording(channels, sample_rate, chunk_frames, num_chunks);
        self.send_now(Command::WriteBuffer { index, recording })?;
        Ok(consumer)
    }

    // --- Queries (getters). Each pushes a query the World answers over the reply ring, drained on the
    // NRT side. They take effect immediately (`send_now`) except `/sync`, which honors a bundle time
    // tag (`send`) so a scheduled barrier fires in its block. ---

    /// `/sync`: a command-stream barrier answered with `/synced <id>` once every earlier command has
    /// been applied.
    pub fn query_sync(&mut self, id: i32) -> Result<(), QueueFull> {
        self.send(Command::QuerySync { id })
    }

    /// `/status`: query engine counts and sample rate.
    pub fn query_status(&mut self) -> Result<(), QueueFull> {
        self.send_now(Command::QueryStatus)
    }

    /// `/rtMemoryStatus`: query rt-pool free/largest-chunk bytes.
    pub fn query_rt_memory(&mut self) -> Result<(), QueueFull> {
        self.send_now(Command::QueryRtMemory)
    }

    /// `/n_query`: query node `node`'s tree position.
    pub fn query_node(&mut self, node: i32) -> Result<(), QueueFull> {
        self.send_now(Command::QueryNode { node })
    }

    /// `/c_get`: query control bus channel `bus`.
    pub fn query_control_bus(&mut self, bus: u32) -> Result<(), QueueFull> {
        self.send_now(Command::QueryControlBus { bus })
    }

    /// `/c_getn`: query a run of `count` control buses from `start`.
    pub fn query_control_bus_range(&mut self, start: u32, count: u32) -> Result<(), QueueFull> {
        self.send_now(Command::QueryControlBusRange { start, count })
    }

    /// `/s_get`: query control `control` of synth `node`.
    pub fn query_synth_control(&mut self, node: i32, control: usize) -> Result<(), QueueFull> {
        self.send_now(Command::QuerySynthControl { node, control })
    }

    /// `/s_getn`: query a run of `count` controls of synth `node` from `control`.
    pub fn query_synth_control_range(
        &mut self,
        node: i32,
        control: usize,
        count: usize,
    ) -> Result<(), QueueFull> {
        self.send_now(Command::QuerySynthControlRange {
            node,
            control,
            count,
        })
    }

    /// `/b_get`: query flat sample `index` of buffer `buf`.
    pub fn query_buffer(&mut self, buf: usize, index: usize) -> Result<(), QueueFull> {
        self.send_now(Command::QueryBuffer { buf, index })
    }

    /// `/b_getn`: query a run of `count` samples of buffer `buf` from `index`.
    pub fn query_buffer_range(
        &mut self,
        buf: usize,
        index: usize,
        count: usize,
    ) -> Result<(), QueueFull> {
        self.send_now(Command::QueryBufferRange { buf, index, count })
    }

    /// `/g_queryTree`: stream the subtree under `group` (with control values if `flag`).
    pub fn query_tree(&mut self, group: i32, flag: bool) -> Result<(), QueueFull> {
        self.send_now(Command::QueryTree { group, flag })
    }

    /// `/g_dumpTree`: like [`query_tree`](Self::query_tree) but routed to a text sink, not an OSC reply.
    pub fn dump_tree(&mut self, group: i32, flag: bool) -> Result<(), QueueFull> {
        self.send_now(Command::DumpTree { group, flag })
    }

    /// `/n_trace`: dump the synth at `node`'s per-unit inputs/outputs for one block (scsynth's
    /// `Graph_CalcTrace`). The dump streams back over the reply ring as a node-tagged `Trace*` sequence
    /// the dispatcher routes to a host text sink; a group or unknown id is a no-op.
    pub fn trace_node(&mut self, node: i32) -> Result<(), QueueFull> {
        self.send_now(Command::TraceNode { node })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rtrb::{Consumer, RingBuffer};

    /// Build a controller wired to a ring of the given capacity, returning the
    /// consumer end so a test can observe exactly what crossed to the RT side.
    fn test_controller(capacity: usize) -> (Controller, Consumer<TimedCommand>) {
        let options = Options::default();
        let audio = RateInfo::new(options.sample_rate, options.block_size);
        let control = RateInfo::new(options.sample_rate / options.block_size as f64, 1);
        let (tx, rx) = RingBuffer::<TimedCommand>::new(capacity);
        (Controller::new(&options, audio, control, tx), rx)
    }

    #[test]
    fn try_send_batch_enqueues_all_or_none() {
        let (mut controller, mut rx) = test_controller(2);

        // A batch larger than the ring capacity: nothing is enqueued.
        let too_big = [
            ControllerBatchCommand::FreeNode { node: 1000 },
            ControllerBatchCommand::SetControl {
                node: 1001,
                param: 0,
                value: 1.0,
            },
            ControllerBatchCommand::SetControl {
                node: 1001,
                param: 1,
                value: 2.0,
            },
        ];
        assert_eq!(controller.try_send_batch(&too_big), Err(QueueFull));
        assert!(
            rx.pop().is_err(),
            "no command should have been enqueued on QueueFull"
        );

        // A batch that fits: every command is enqueued, in order.
        let batch = [
            ControllerBatchCommand::FreeNode { node: 1000 },
            ControllerBatchCommand::SetControl {
                node: 1001,
                param: 3,
                value: 0.5,
            },
        ];
        assert_eq!(controller.try_send_batch(&batch), Ok(()));
        match rx.pop().expect("first command present").command {
            Command::FreeNode { node } => assert_eq!(node, 1000),
            _ => panic!("expected FreeNode first"),
        }
        match rx.pop().expect("second command present").command {
            Command::SetControl {
                node,
                control: ControlRef::Index(param),
                value,
            } => {
                assert_eq!((node, param, value), (1001, 3, 0.5));
            }
            _ => panic!("expected SetControl second"),
        }
        assert!(
            rx.pop().is_err(),
            "ring should be empty after draining the batch"
        );
    }

    #[test]
    fn try_send_batch_partial_fit_enqueues_nothing() {
        let (mut controller, mut rx) = test_controller(3);

        // Consume two of the three slots with an accepted batch.
        let seed = [
            ControllerBatchCommand::FreeNode { node: 1000 },
            ControllerBatchCommand::FreeNode { node: 1001 },
        ];
        assert_eq!(controller.try_send_batch(&seed), Ok(()));

        // Only one slot remains; a two-command batch must not partially apply.
        let overflow = [
            ControllerBatchCommand::SetControl {
                node: 1002,
                param: 0,
                value: 1.0,
            },
            ControllerBatchCommand::SetControl {
                node: 1002,
                param: 1,
                value: 2.0,
            },
        ];
        assert_eq!(controller.try_send_batch(&overflow), Err(QueueFull));

        // Exactly the two seed commands are present; the overflow batch left no trace.
        assert!(matches!(
            rx.pop().unwrap().command,
            Command::FreeNode { node: 1000 }
        ));
        assert!(matches!(
            rx.pop().unwrap().command,
            Command::FreeNode { node: 1001 }
        ));
        assert!(
            rx.pop().is_err(),
            "no partial overflow command should be enqueued"
        );
    }

    #[test]
    fn try_send_batch_empty_is_ok_noop() {
        let (mut controller, mut rx) = test_controller(2);
        assert_eq!(controller.try_send_batch(&[]), Ok(()));
        assert!(rx.pop().is_err(), "an empty batch enqueues nothing");
    }

    #[test]
    fn try_send_batch_add_synth_maps_to_the_add_command() {
        let (mut controller, mut rx) = test_controller(2);
        let batch = [
            ControllerBatchCommand::AddSynth {
                id: 7,
                def_id: 3,
                target: crate::ROOT_GROUP_ID,
                action: AddAction::Tail,
            },
            ControllerBatchCommand::SetControl {
                node: 7,
                param: 0,
                value: 1.5,
            },
        ];
        controller.try_send_batch(&batch).unwrap();
        match rx.pop().expect("first command present").command {
            Command::AddSynth {
                id,
                def_id,
                target,
                action,
                ..
            } => assert_eq!(
                (id, def_id, target, action),
                (7, 3, crate::ROOT_GROUP_ID, AddAction::Tail)
            ),
            _ => panic!("expected AddSynth first"),
        }
        assert!(matches!(
            rx.pop().expect("second command present").command,
            Command::SetControl { node: 7, .. }
        ));
    }

    #[test]
    fn auto_id_exhaustion_errors_without_publishing() {
        let (mut controller, mut rx) = test_controller(4);
        controller.next_id = i32::MAX;
        assert!(matches!(
            controller.new_group(crate::ROOT_GROUP_ID, AddAction::Tail),
            Err(GroupNewError::NodeIdExhausted)
        ));
        // The exhaustion guard precedes def resolution, so even an unknown def reports it.
        assert!(matches!(
            controller.synth_new("missing", crate::ROOT_GROUP_ID, AddAction::Tail),
            Err(SynthNewError::NodeIdExhausted)
        ));
        assert!(rx.pop().is_err(), "nothing crossed the ring");
    }

    #[test]
    fn new_group_queue_full_does_not_consume_the_auto_id() {
        let (mut controller, mut rx) = test_controller(1);
        controller.free(1).unwrap(); // Occupy the single command slot.
        assert_eq!(
            controller.new_group(crate::ROOT_GROUP_ID, AddAction::Tail),
            Err(GroupNewError::QueueFull)
        );
        let _ = rx.pop().expect("release the occupied slot");
        assert_eq!(
            controller
                .new_group(crate::ROOT_GROUP_ID, AddAction::Tail)
                .unwrap(),
            1000,
            "the failed attempt must not consume the id"
        );
    }
}
