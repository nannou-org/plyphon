//! The real-time side of the engine - plyphon's port of scsynth's `World`/`World_Run`.
//!
//! `World` owns the rt-pools, the resident def table, the buses, the node tree, and the World-shared
//! wire/output scratch. The host's audio callback drives it via [`World::fill`], which reblocks the
//! engine's fixed control-block size to the host's arbitrary buffer size. Every per-block step is
//! O(1) link manipulation or a bounded loop over pre-allocated buffers; the only audio-thread
//! allocators are the rt-pools: the graph pool for each synth's per-instance state block, and the
//! unit pool for the memory units size from their inputs when the synth starts.
//!
//! Synths are constructed *here*, on the audio thread, from a resident [`GraphDef`] (scsynth's
//! `Graph_New`): one graph-pool allocation, a few `memcpy`s, then linked into the tree; on its first
//! block, each unit that sizes its memory from inputs allocates it from the unit pool (scsynth's
//! constructor `RTAlloc`). Freeing a synth returns its block and its units' memory to the pools
//! (cheap free-list ops), and its allocation table, if any, to the trash ring. Buffers and streams
//! also flow to the trash ring (drained by the [`Nrt`](crate::nrt::Nrt)) to drop off the audio
//! thread, and node notifications go to the events ring. Done actions are applied here after the
//! tree runs.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;

use bytemuck::cast_slice_mut;
use rtrb::{Consumer, Producer, PushError};

use crate::command::{Command, CommandTime, ControlRef, Event, Reply, TimedCommand, Trash};
use crate::graph::{AuxSlots, Block, Graph, Pool};
use crate::options::Options;
use crate::sched::{Clock, Scheduler};
use crate::tree::{AddAction, NodeChange, NodeTree};
use plyphon_dsp::buffer::{BufferSlot, BufferTable};
use plyphon_dsp::bus::Buses;
use plyphon_dsp::fft::FftTables;
use plyphon_dsp::rate::RateInfo;
use plyphon_dsp::rng::Rng;
use plyphon_dsp::stream::StreamRecording;
use plyphon_dsp::wavetable::Wavetables;
use plyphon_unit::graphdef::GraphDef;
use plyphon_unit::unit::{NodeMsg, NodeOp, Trigger};

/// The most values a single range getter (`/c_getn`/`/s_getn`/`/b_getn`) answers, so one oversized
/// request cannot overflow the reply ring. scsynth similarly bounds its reply sizes.
pub const MAX_QUERY_RANGE: usize = 256;

/// An in-flight `/b_write` copy-out: the engine copies the in-memory buffer at `src` into `recording`
/// a poolful of chunks at a time across blocks (back-pressured by the recording's recycle ring),
/// never touching the buffer slot, so RT readers keep working. When `cursor` reaches the buffer's
/// frame count the recording is trashed - its drop abandons the host's consumer, signalling
/// completion.
struct BufferWriteOut {
    /// Buffer table index being copied from (held by index so a freed or replaced slot is detected).
    src: usize,
    /// The recording stream the samples are copied into.
    recording: Box<StreamRecording>,
    /// Frames already copied.
    cursor: usize,
}

/// The real-time engine half.
pub struct World {
    audio: RateInfo,
    wavetables: Wavetables,
    fft: FftTables,
    buses: Buses,
    buffers: BufferTable,
    tree: NodeTree,
    /// The rt-pool backing every synth's per-instance state block (scsynth's `mAllocPool`).
    pool: Pool,
    /// The rt-pool units allocate from when a synth starts (see [`Options::unit_pool_bytes`]).
    unit_pool: Pool,
    /// Resident compiled defs, indexed by `def_id` (scsynth's `gGraphDefLib`).
    def_table: Vec<Option<Arc<GraphDef>>>,
    /// World-shared audio wire scratch, reused per graph (`max_wire_bufs * block_size` f32).
    wire_scratch: Box<[f32]>,
    /// World-shared per-unit output scratch, reused per unit (`max_unit_outputs * block_size` f32).
    unit_scratch: Box<[f32]>,
    /// The World's random streams (scsynth's `mRGen`, `mNumRGens` of them). Every synth draws
    /// from one of them - stream 0 unless `RandID` selects another - so synths share them.
    rgens: Box<[Rng]>,
    rx: Consumer<TimedCommand>,
    trash_tx: Producer<Trash>,
    events_tx: Producer<Event>,
    replies_tx: Producer<Reply>,
    triggers_tx: Producer<Trigger>,
    node_msgs_tx: Producer<NodeMsg>,
    /// In-flight `/b_write` buffer copy-outs, advanced each block. Pre-allocated to the
    /// buffer-table size, and `apply` refuses (trashes) a `/b_write` beyond that, so it never
    /// reallocates at runtime. Empty in the common case, so the per-block drive is a no-op.
    pending_writes: Vec<BufferWriteOut>,
    /// Freed items awaiting space in the trash ring. Pre-allocated to the provable worst case
    /// while command intake is gated on an empty backlog (see `drain_commands`): one command's
    /// largest burst (a `/clearSched` trashing every scheduled command) plus every box the
    /// scheduler, the buffer-table slots, the in-flight `/b_write` copies, and the live synths'
    /// unit-allocation tables can hold - so it never reallocates at runtime. Trash is never dropped here (that would free the `Box` on
    /// the audio thread), so this backlog is retained, not capped.
    pending_trash: Vec<Trash>,
    /// Events awaiting space in the events ring (pre-allocated). Node notifications are
    /// best-effort under a stalled NRT drain: beyond capacity the newest are dropped rather than
    /// grown (scsynth's notification FIFO likewise drops when full), since events are generated
    /// autonomously (self-freeing synths) even when no commands flow.
    pending_events: Vec<Event>,
    /// Query answers awaiting space in the reply ring (pre-allocated; never reallocates at
    /// runtime, since command intake is gated on this being empty and it is sized for the largest
    /// single-block burst - a full `/g_queryTree` dump plus a full `/n_trace` dump). A `VecDeque`
    /// so the FIFO order getters rely on survives a ring-full backlog.
    pending_replies: VecDeque<Reply>,
    /// Scratch the `/g_queryTree` walk fills before draining into the reply ring (pre-allocated).
    tree_scratch: Vec<Reply>,
    /// Scratch the per-block tree walk fills with `/n_trace` dump records (empty unless a node is being
    /// traced), drained into the reply ring after the walk (pre-allocated; capped at `trace_cap`).
    trace_scratch: Vec<Reply>,
    /// Cap on `/n_trace` records per block (the `trace_scratch`'s capacity), so the walk never grows it.
    trace_cap: usize,
    /// Scratch sink for nodes removed by a free, and for nodes the walk pauses or resumes, so freeing
    /// a whole group allocates nothing. Twice the tree's capacity: the walk frees each node at most
    /// once and queues run-state changes only while the sink holds fewer than the tree's capacity.
    freed_nodes: Vec<NodeChange>,
    /// Per-block sink for `SendTrig` triggers (pre-allocated to `trigger_cap`; never reallocates),
    /// drained into the trigger ring after the tree walk.
    trigger_buf: Vec<Trigger>,
    /// Cap on triggers per block; the sink and the trigger ring share it. Excess is dropped.
    trigger_cap: usize,
    /// Per-block sink for `SendReply` messages (pre-allocated to `node_msg_cap`; never reallocates),
    /// drained into the node-message ring after the tree walk.
    node_msg_buf: Vec<NodeMsg>,
    /// Cap on node messages per block; the sink and the ring share it. Excess is dropped.
    node_msg_cap: usize,
    /// Per-synth sink for node ops - `Free`/`Pause` by id and done actions (pre-allocated; never
    /// reallocates), applied by the walk once each synth's block is computed.
    node_op_buf: Vec<NodeOp>,
    /// Cap on node ops per synth block. Excess is dropped.
    node_op_cap: usize,
    /// The drift-correcting OSC/NTP clock (scsynth's `mOSCbuftime` + DLL).
    clock: Clock,
    /// Pending time-tagged commands awaiting their block (scsynth's `mScheduler`).
    scheduler: Scheduler,
    /// The within-block sample offset of the scheduled command currently being applied (scsynth's
    /// `mSampleOffset`); 0 for immediate commands. Recorded onto a synth created mid-block so its
    /// `OffsetOut` onsets sample-exactly.
    current_sample_offset: usize,
    /// The fractional (sub-sample) part of the current command's offset (scsynth's
    /// `mSubsampleOffset`), in `[0, 1)`; 0 for immediate commands. Recorded onto a synth created
    /// mid-block so its `SubsampleOffset` UGen can report it.
    current_subsample_offset: f32,
    buf_counter: u64,
    block_size: usize,
    /// How many frames of the current control block have already been emitted to the host.
    block_frames_emitted: usize,
}

impl World {
    // The command consumer plus the five RT->NRT producer rings the World writes to, wired once by
    // the engine builder.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        options: &Options,
        audio: RateInfo,
        rx: Consumer<TimedCommand>,
        trash_tx: Producer<Trash>,
        events_tx: Producer<Event>,
        replies_tx: Producer<Reply>,
        triggers_tx: Producer<Trigger>,
        node_msgs_tx: Producer<NodeMsg>,
    ) -> Self {
        let capacity = options.max_nodes.max(1);
        let trigger_cap = options.max_triggers;
        let node_msg_cap = options.max_node_msgs;
        let node_op_cap = capacity;
        let bs = options.block_size;
        // A `/g_queryTree` dump can emit several records per node (the node row, a synth row, and one
        // per control); size the scratch and reply backlog generously so the audio thread never grows
        // them (a truly huge dump is capped instead - see `query_tree`).
        let tree_capacity = capacity.saturating_mul(4).max(MAX_QUERY_RANGE + 2);
        World {
            audio,
            wavetables: Wavetables::new(),
            fft: FftTables::new(),
            buses: Buses::new(
                options.output_channels,
                options.input_channels,
                options.audio_bus_channels,
                options.control_bus_channels,
                bs,
            ),
            buffers: BufferTable::new(options.max_buffers),
            tree: NodeTree::new(options.max_nodes, crate::options::ROOT_GROUP_ID),
            pool: Pool::with_capacity_bytes(options.pool_bytes),
            unit_pool: Pool::with_capacity_bytes(options.unit_pool_bytes),
            def_table: vec![None; options.max_synthdefs],
            wire_scratch: vec![0.0f32; options.max_wire_bufs * bs].into_boxed_slice(),
            unit_scratch: vec![0.0f32; options.max_unit_outputs * bs].into_boxed_slice(),
            // scsynth seeds each stream from the clock (`server_timeseed`); stream `i` is seeded with
            // `RGen::init(i)` here, so a render is the same every run.
            rgens: (0..options.num_rgens.max(1) as u32).map(Rng::new).collect(),
            rx,
            trash_tx,
            events_tx,
            replies_tx,
            triggers_tx,
            node_msgs_tx,
            pending_writes: Vec::with_capacity(options.max_buffers),
            // The provable bound on boxed items that can back up while intake is gated: one
            // `/clearSched` burst (every scheduled command's box) + the scheduler refilling and
            // draining once more + every buffer-table slot displaced + every in-flight `/b_write`
            // recording completing.
            pending_trash: Vec::with_capacity(
                2 * options.max_scheduled + 2 * options.max_buffers + options.max_nodes,
            ),
            pending_events: Vec::with_capacity(capacity),
            // The largest single-block reply burst: a full `/g_queryTree` dump plus a full
            // `/n_trace` dump can both land in the block that closes the intake gate.
            pending_replies: VecDeque::with_capacity(2 * tree_capacity),
            tree_scratch: Vec::with_capacity(tree_capacity),
            trace_scratch: Vec::with_capacity(tree_capacity),
            trace_cap: tree_capacity,
            freed_nodes: Vec::with_capacity(2 * capacity),
            trigger_buf: Vec::with_capacity(trigger_cap),
            trigger_cap,
            node_msg_buf: Vec::with_capacity(node_msg_cap),
            node_msg_cap,
            node_op_buf: Vec::with_capacity(node_op_cap),
            node_op_cap,
            clock: Clock::new(options.sample_rate, bs),
            scheduler: Scheduler::new(options.max_scheduled),
            current_sample_offset: 0,
            current_subsample_offset: 0.0,
            buf_counter: 0,
            block_size: bs,
            // Force a fresh control block on the first fill.
            block_frames_emitted: bs,
        }
    }

    /// Fill `output` (interleaved, `out_channels` wide) with synthesized audio.
    ///
    /// Reblocks the fixed control-block size to `output`'s arbitrary length. RT-safe.
    pub fn fill(&mut self, output: &mut [f32], out_channels: usize) {
        self.fill_duplex(output, out_channels, &[], 0);
    }

    /// Like [`World::fill`], but drift-corrects the engine clock to `buffer_time` - the OSC/NTP time
    /// (the 32.32 fixed-point value since 1900 that OSC bundles carry) at which `output`'s first
    /// frame is heard - so time-tagged commands land sample-accurately even as the audio device
    /// clock drifts against the host clock.
    ///
    /// Call this once per audio callback, on whole-block-multiple buffers, passing the buffer's host
    /// time mapped to OSC/NTP (e.g. from a `cpal` output timestamp). Hosts that do not schedule
    /// commands can keep using plain [`World::fill`], whose clock free-runs at the nominal rate.
    /// RT-safe.
    pub fn fill_at(&mut self, output: &mut [f32], out_channels: usize, buffer_time: u64) {
        self.fill_duplex_at(output, out_channels, &[], 0, buffer_time);
    }

    /// [`World::fill_duplex`] with the clock resync of [`World::fill_at`].
    pub fn fill_duplex_at(
        &mut self,
        output: &mut [f32],
        out_channels: usize,
        input: &[f32],
        in_channels: usize,
        buffer_time: u64,
    ) {
        let emitted = self.buf_counter.wrapping_mul(self.block_size as u64);
        self.clock.resync(buffer_time, emitted);
        self.fill_duplex(output, out_channels, input, in_channels);
    }

    /// Bytes of real-time memory currently allocated to live synths - their state blocks plus the
    /// memory their units allocated at start (scsynth's `/status` RT-memory figure, which covers
    /// both from one pool). With no live synths this is `0`. Walks both pools, so it is `O(chunks)` -
    /// diagnostics, not the hot path.
    pub fn rt_memory_used(&self) -> usize {
        self.pool.used_bytes() + self.unit_pool.used_bytes()
    }

    /// Like [`World::fill`], but also feeds interleaved host `input` (`in_channels` wide) into the
    /// input bus region for `In.ar` to read.
    ///
    /// Input is deinterleaved one control block at a time, so for exact input/output alignment call
    /// this with `output`/`input` lengths that are whole multiples of the block size (and do not
    /// interleave it with plain [`World::fill`] on the same `World`); otherwise the tail of a block
    /// that straddles a buffer boundary reads as zero. RT-safe.
    pub fn fill_duplex(
        &mut self,
        output: &mut [f32],
        out_channels: usize,
        input: &[f32],
        in_channels: usize,
    ) {
        if out_channels == 0 {
            return;
        }
        let frames = output.len() / out_channels;
        let out_bus_channels = self.buses.output_channels();
        let mut frame = 0;
        while frame < frames {
            if self.block_frames_emitted >= self.block_size {
                if in_channels > 0 {
                    let avail = (frames - frame).min(self.block_size);
                    // Clamp to the input actually supplied: a host passing fewer input frames than
                    // output frames deposits the short (possibly empty) tail - which `write_input`
                    // zero-extends - rather than slicing out of bounds and panicking on the audio
                    // thread.
                    let in_frames = input.len().checked_div(in_channels).unwrap_or(0);
                    let take = avail.min(in_frames.saturating_sub(frame));
                    let offset = (frame * in_channels).min(input.len());
                    let block_in = &input[offset..offset + take * in_channels];
                    self.buses.write_input(block_in, in_channels);
                }
                self.run_one_block();
                self.block_frames_emitted = 0;
            }
            let avail = self.block_size - self.block_frames_emitted;
            let n = avail.min(frames - frame);
            let offset = self.block_frames_emitted;
            for c in 0..out_channels {
                if c < out_bus_channels {
                    let chan = self.buses.audio().channel(c);
                    for i in 0..n {
                        output[(frame + i) * out_channels + c] = chan[offset + i];
                    }
                } else {
                    for i in 0..n {
                        output[(frame + i) * out_channels + c] = 0.0;
                    }
                }
            }
            self.block_frames_emitted += n;
            frame += n;
        }
    }

    /// Compute one control block: drain commands, run the tree (which applies done actions as it
    /// goes), silence untouched output channels.
    fn run_one_block(&mut self) {
        self.drain_commands();
        self.apply_due_scheduled();
        self.buf_counter += 1;
        // Stamp the hardware input channels live for this block (whether or not the host supplied
        // input - silence is a valid read), so `In.ar`'s touched check passes on them.
        self.buses.touch_inputs(self.buf_counter);
        self.trigger_buf.clear();
        self.node_msg_buf.clear();
        self.node_op_buf.clear();
        self.trace_scratch.clear();
        let running_synths = self.tree.running_synths();
        // Borrow the World's fields disjointly to assemble the per-block bundle: the pool, the shared
        // wire/output scratch, the buses/buffers, and the constants - all distinct fields, threaded
        // through the tree to each graph.
        let mut block = Block {
            audio: &self.audio,
            wavetables: &self.wavetables,
            fft: &self.fft,
            buses: &mut self.buses,
            buffers: &mut self.buffers,
            buf_counter: self.buf_counter,
            pool: &mut self.pool,
            unit_pool: &mut self.unit_pool,
            wire_scratch: &mut self.wire_scratch[..],
            unit_scratch: &mut self.unit_scratch[..],
            rgens: &mut self.rgens[..],
            triggers: &mut self.trigger_buf,
            trigger_cap: self.trigger_cap,
            node_msgs: &mut self.node_msg_buf,
            node_msg_cap: self.node_msg_cap,
            node_ops: &mut self.node_op_buf,
            node_op_cap: self.node_op_cap,
            trace: &mut self.trace_scratch,
            trace_cap: self.trace_cap,
            tree_dump: &mut self.tree_scratch,
            running_synths,
            prev_group_synths: 0,
            next_group_synths: 0,
        };
        let mut changes = core::mem::take(&mut self.freed_nodes);
        changes.clear();
        self.tree.process(&mut block, &mut changes);
        self.buses.silence_untouched_outputs(self.buf_counter);
        self.drain_freed(&mut changes);
        self.freed_nodes = changes;
        self.drain_triggers();
        self.drain_node_msgs();
        self.drain_trace();
        let mut scratch = core::mem::take(&mut self.tree_scratch);
        for reply in scratch.drain(..) {
            self.reply(reply);
        }
        self.tree_scratch = scratch;
        // After the tree walk, so a buffer just written this block (RecordBuf/BufWr) is snapshotted
        // with its latest samples.
        self.drive_writes();
        self.clock.advance();
    }

    /// Drain this block's `/n_trace` dump records into the reply ring (FIFO, with the `pending_replies`
    /// backlog), if any node was traced. The records are node-tagged and self-delimited, so the
    /// dispatcher reassembles them to a text sink outside the FIFO getter queue.
    fn drain_trace(&mut self) {
        if self.trace_scratch.is_empty() {
            return;
        }
        // Take the buffer out so `self.reply` can borrow `self` (restored after - capacity preserved,
        // exactly as `query_tree` drains `tree_scratch`).
        let scratch = core::mem::take(&mut self.trace_scratch);
        for &r in &scratch {
            self.reply(r);
        }
        self.trace_scratch = scratch;
    }

    /// Push this block's `SendTrig` triggers onto the trigger ring; drop any that do not fit (a `/tr`
    /// is best-effort, so there is no backlog - this keeps the lifecycle event ring untouched).
    fn drain_triggers(&mut self) {
        for trigger in self.trigger_buf.drain(..) {
            if self.triggers_tx.push(trigger).is_err() {
                break;
            }
        }
    }

    /// Push this block's `SendReply` messages onto the node-message ring; drop any that do not fit
    /// (best-effort, like `/tr` - one ring slot is one whole message, so a drop is never partial).
    fn drain_node_msgs(&mut self) {
        for msg in self.node_msg_buf.drain(..) {
            if self.node_msgs_tx.push(msg).is_err() {
                break;
            }
        }
    }

    /// Advance each in-flight `/b_write` copy-out (scsynth's `BufWriteCmd`, but race-free). For each,
    /// re-read the live buffer at `src` *fresh* - a freed slot, a replaced slot, or one turned into a
    /// stream all return `None` and end the copy - and copy as many frames as the recording's recycle
    /// ring allows this block (back-pressure: `write` self-limits to the available chunks, advancing
    /// `cursor` only by the frames actually recorded). A completed or abandoned copy routes its
    /// recording to the trash ring, whose drop abandons the host's consumer - the completion signal.
    ///
    /// The slot is never replaced, so RT readers are undisturbed (scsynth instead reads the shared
    /// `SndBuf::data` from its NRT thread, a race that is only benign while nothing frees the buffer).
    /// RT-safe: `buffers` and the `pending_writes` entry are disjoint borrows, `write` fills only
    /// pre-allocated chunks, and no `Box` is freed here (the recording goes to the trash ring).
    fn drive_writes(&mut self) {
        let mut i = 0;
        while i < self.pending_writes.len() {
            let done = {
                let World {
                    buffers,
                    pending_writes,
                    ..
                } = &mut *self;
                let write = &mut pending_writes[i];
                if write.recording.is_abandoned() {
                    // The host dropped the consumer (e.g. its sink failed to open); no one will ever
                    // drain this, so finish at once rather than spin on a recycle ring that never
                    // refills.
                    true
                } else {
                    match buffers.get(write.src) {
                        Some(buffer) => {
                            let total = buffer.num_frames();
                            let channels = buffer.num_channels();
                            let cursor = write.cursor;
                            let remaining = total.saturating_sub(cursor);
                            let recorded = write
                                .recording
                                .write(remaining, channels, |f, ch| buffer.sample(cursor + f, ch));
                            write.cursor += recorded;
                            // Finish only once the final (partial) chunk is flushed; if the ring is
                            // momentarily full the flush fails, so retry it next block.
                            write.cursor >= total && write.recording.flush()
                        }
                        // The buffer was freed, replaced, or turned into a stream: flush what was
                        // copied so far and finish (retry the flush next block if the ring is full).
                        None => write.recording.flush(),
                    }
                }
            };
            if done {
                let write = self.pending_writes.swap_remove(i);
                self.trash(Trash::Recording(write.recording));
            } else {
                i += 1;
            }
        }
    }

    /// Apply every scheduled command due by the end of this control block, in time order, stamping
    /// each with its within-block sample offset and sub-sample offset (scsynth's per-event
    /// `mSampleOffset` / `mSubsampleOffset`). A late command (its time already past) applies at
    /// offset 0.
    fn apply_due_scheduled(&mut self) {
        let deadline = self.clock.block_end();
        // Gated like `drain_commands`: while a backlog is stalled, due commands wait in the
        // scheduler (bounded, already-owned) and apply late once the NRT drain recovers -
        // degraded timing under a pathological stall, never a reallocation or a lost command.
        while self.backlogs_flushed()
            && self
                .scheduler
                .next_time()
                .is_some_and(|time| time <= deadline)
        {
            let Some((time, command)) = self.scheduler.pop() else {
                break;
            };
            let (sample, subsample) = self.clock.block_offset(time, self.block_size);
            self.current_sample_offset = sample;
            self.current_subsample_offset = subsample;
            self.apply(command);
        }
        self.current_sample_offset = 0;
        self.current_subsample_offset = 0.0;
    }

    fn drain_commands(&mut self) {
        self.flush_pending_trash();
        self.flush_pending_events();
        self.flush_pending_replies();
        // Back-pressure: a trash or reply backlog that survived the flush means the NRT side is
        // not draining its rings. Checked before *each* pop, so at most one command's burst can
        // land in a backlog before intake stops; further commands stay in the (bounded) command
        // ring, and once that fills the Controller sees `QueueFull` off the audio thread. This
        // keeps the backlogs within their pre-allocated bounds - no reallocation here - at the
        // cost of command latency while the NRT drain is stalled.
        while self.backlogs_flushed() {
            let Ok(timed) = self.rx.pop() else {
                break;
            };
            match timed.time {
                CommandTime::Immediate => self.apply(timed.command),
                // Hold a future command in the scheduler until its block. If the scheduler is full,
                // apply it now rather than drop it on the audio thread - `apply` routes any owned
                // `Box` to the trash ring, so this never frees here; degraded timing, no lost
                // command, still RT-safe.
                CommandTime::At(time) => {
                    if let Err(command) = self.scheduler.push(time, timed.command) {
                        self.apply(command);
                    }
                }
            }
        }
    }

    /// Whether the trash and reply backlogs are empty, i.e. everything the NRT side must
    /// eventually receive fits in its rings. While false, command intake pauses (see
    /// `drain_commands`) so the backlogs stay within their pre-allocated bounds.
    fn backlogs_flushed(&self) -> bool {
        self.pending_trash.is_empty() && self.pending_replies.is_empty()
    }

    fn apply(&mut self, cmd: Command) {
        match cmd {
            Command::DefineGraphDef {
                def_id,
                def,
                node_ops,
            } => {
                if let Some(buf) = node_ops {
                    let old = core::mem::replace(&mut self.node_op_buf, buf);
                    self.node_op_cap = self.node_op_buf.capacity();
                    self.trash(Trash::NodeOps(old));
                }
                if let Some(slot) = self.def_table.get_mut(def_id as usize) {
                    *slot = Some(def);
                }
            }
            Command::FreeGraphDef { def_id } => {
                if let Some(slot) = self.def_table.get_mut(def_id as usize) {
                    *slot = None;
                }
            }
            Command::AddSynth {
                id,
                def_id,
                target,
                action,
                aux,
            } => self.add_synth(id, def_id, target, action, aux),
            Command::AddGroup { id, target, action } => {
                if action == AddAction::Replace {
                    let mut sink = core::mem::take(&mut self.freed_nodes);
                    sink.clear();
                    if self.tree.replace_with_group(id, target, &mut sink) {
                        // scsynth order: the replaced node's `/n_end` before the new group's `/n_go`.
                        self.drain_freed(&mut sink);
                        self.emit_started(id);
                    }
                    self.freed_nodes = sink;
                } else if self.tree.add_group(id, target, action) {
                    self.emit_started(id);
                }
            }
            Command::SetControl {
                node,
                control,
                value,
            } => {
                let World { tree, pool, .. } = self;
                tree.each_synth_mut(node, &mut |graph| {
                    if let Some(param) = graph.control_param(&control) {
                        graph.set_control(pool, param, value);
                    }
                });
                self.trash_control(control);
            }
            Command::SetControlBus { bus, value } => {
                // Commands apply before the block they precede, whose counter is one on; scsynth
                // stamps a `/c_set` with that block's `mBufCounter` too, so an `Out.kr` in it sums
                // onto the value and `InTrig` reads it.
                let next_block = self.buf_counter + 1;
                self.buses
                    .control_mut()
                    .set(bus as usize, next_block, value);
            }
            Command::MapControl { node, control, bus } => {
                let World {
                    tree, pool, buses, ..
                } = self;
                let num_buses = buses.control().num_channels();
                tree.each_synth_mut(node, &mut |graph| {
                    if let Some(param) = graph.control_param(&control) {
                        graph.map_control(pool, param, bus, false, num_buses);
                    }
                });
                self.trash_control(control);
            }
            Command::MapControlAudio { node, control, bus } => {
                let World {
                    tree, pool, buses, ..
                } = self;
                let num_buses = buses.audio().num_channels();
                tree.each_synth_mut(node, &mut |graph| {
                    if let Some(param) = graph.control_param(&control) {
                        graph.map_control(pool, param, bus, true, num_buses);
                    }
                });
                self.trash_control(control);
            }
            Command::SetBuffer { index, buffer } => {
                let old = self.buffers.set(index, buffer);
                self.trash_slot(old);
            }
            Command::CueStream { index, playback } => {
                let old = self.buffers.cue(index, playback);
                self.trash_slot(old);
            }
            Command::CueRecording { index, recording } => {
                let old = self.buffers.cue_recording(index, recording);
                self.trash_slot(old);
            }
            Command::FreeBuffer { index } => {
                let old = self.buffers.free(index);
                self.trash_slot(old);
            }
            Command::CloseRecording { index } => {
                // Flush the final partial chunk to the consumer (scsynth's `DiskOut_Dtor`), then free
                // the slot - the trashed recording's drop abandons the consumer, so the host's drain
                // sees the flushed tail and then completion. Best-effort flush, like the scsynth Dtor.
                if let Some(recording) = self.buffers.recording_mut(index) {
                    recording.flush();
                }
                let old = self.buffers.free(index);
                self.trash_slot(old);
            }
            Command::WriteBuffer { index, recording } => {
                // Begin a copy-out without disturbing the slot: `drive_writes` copies the buffer's
                // samples into `recording` over the following blocks (the buffer keeps serving RT
                // readers); never replaces the buffer. `pending_writes` is pre-sized to the buffer
                // table's slot count; at that many copies already in flight a further `/b_write` is
                // refused - its recording trashed, which abandons the host's consumer so its drain
                // terminates - rather than growing the Vec on the audio thread.
                if self.pending_writes.len() < self.buffers.capacity() {
                    self.pending_writes.push(BufferWriteOut {
                        src: index,
                        recording,
                        cursor: 0,
                    });
                } else {
                    self.trash(Trash::Recording(recording));
                }
            }
            Command::SetBufferSample {
                index,
                sample,
                value,
            } => {
                if let Some(buffer) = self.buffers.get_mut(index) {
                    buffer.set_flat(sample, value);
                }
            }
            Command::FillBuffer {
                index,
                start,
                count,
                value,
            } => {
                if let Some(buffer) = self.buffers.get_mut(index) {
                    // Clamp to the buffer so a huge `count` cannot spin the audio thread; per-sample
                    // `set_flat` already ignores any stray out-of-range index.
                    let len = buffer.data().len();
                    let end = start.saturating_add(count).min(len);
                    for sample in start.min(len)..end {
                        buffer.set_flat(sample, value);
                    }
                }
            }
            Command::SetBufferSampleRate { index, sample_rate } => {
                if let Some(buffer) = self.buffers.get_mut(index) {
                    buffer.set_sample_rate(sample_rate);
                }
            }
            Command::CopyBufferRegion {
                dst,
                dst_start,
                src,
                src_start,
                count,
            } => self
                .buffers
                .copy_region(dst, dst_start, src, src_start, count),
            Command::GenerateBufferCopy {
                dst,
                dst_start,
                src,
                src_start,
                count,
            } => {
                self.generate_buffer_copy(dst, dst_start, src, src_start, count);
            }
            Command::GenerateBuffer {
                index,
                generator,
                flags,
                args,
            } => {
                // World_GetNRTBuf (SC_World.h) resolves out-of-range indices to zero.
                let index = if index < self.buffers.capacity() {
                    index
                } else {
                    0
                };
                if let Some(buffer) = self.buffers.get_mut(index)
                    && buffer.num_channels() == 1
                {
                    plyphon_dsp::bgen::fill(generator, flags, buffer.data_mut(), &args);
                }
                self.trash(Trash::BufferGenArgs(args));
            }
            #[cfg(feature = "fft")]
            Command::PreparePartConv {
                dst,
                src,
                mut workspace,
            } => {
                self.prepare_part_conv(dst, src, workspace.data_mut());
                self.trash(Trash::Buffer(workspace));
            }
            Command::WriteBufferRegion {
                index,
                dst_start,
                src,
            } => {
                // Splice `src` into the live buffer (clamped to both), leaving its dimensions intact.
                if let Some(dst) = self.buffers.get_mut(index) {
                    dst.copy_from(&src, dst_start, 0, src.data().len());
                }
                // Copy-then-trash: never drop the source `Box` on the audio thread, even when the slot
                // was empty/a stream (no copy) or the copy clamped to nothing.
                self.trash(Trash::Buffer(src));
            }
            Command::FreeNode { node } => {
                let mut sink = core::mem::take(&mut self.freed_nodes);
                sink.clear();
                self.tree.free_node(node, &mut sink);
                self.drain_freed(&mut sink);
                self.freed_nodes = sink;
            }
            Command::MoveNode {
                node,
                target,
                action,
            } => {
                // scsynth broadcasts `/n_move` for a node it actually relinks; `move_node` returns
                // false for an invalid move (unknown/self/ancestor target), which emits nothing.
                if self.tree.move_node(node, target, action)
                    && let Some(info) = self.tree.node_info(node)
                {
                    self.emit(Event::NodeMoved(info));
                }
            }
            Command::FreeAll { group } => {
                let mut sink = core::mem::take(&mut self.freed_nodes);
                sink.clear();
                self.tree.free_all(group, &mut sink);
                self.drain_freed(&mut sink);
                self.freed_nodes = sink;
            }
            Command::DeepFree { group } => {
                let mut sink = core::mem::take(&mut self.freed_nodes);
                sink.clear();
                self.tree.deep_free(group, &mut sink);
                self.drain_freed(&mut sink);
                self.freed_nodes = sink;
            }
            Command::NodeRun { node, run } => {
                if let Some(id) = self.tree.set_run(node, run) {
                    self.emit_run(id, run);
                }
            }
            Command::ClearSched => {
                while let Some((_, command)) = self.scheduler.pop() {
                    self.trash_command(command);
                }
            }

            // --- Queries. Each reads live state and answers over the reply ring (FIFO). ---
            Command::QuerySync { id } => self.reply(Reply::Synced { id }),
            Command::QueryStatus => {
                let (num_synths, num_groups, num_ugens) = self.tree.counts();
                let num_synthdefs = self.def_table.iter().filter(|s| s.is_some()).count();
                let sr = self.audio.sample_rate;
                self.reply(Reply::Status {
                    num_ugens: num_ugens as i32,
                    num_synths: num_synths as i32,
                    num_groups: num_groups as i32,
                    num_synthdefs: num_synthdefs as i32,
                    avg_cpu: 0.0,
                    peak_cpu: 0.0,
                    nominal_sr: sr,
                    actual_sr: sr,
                });
            }
            Command::QueryRtMemory => {
                // scsynth has one real-time pool; plyphon's is split into the graph and unit pools,
                // so report their combined free bytes and the larger of their largest free blocks.
                let total_free = (self.pool.free_bytes() + self.unit_pool.free_bytes()) as i32;
                let largest_free =
                    self.pool
                        .largest_free_block()
                        .max(self.unit_pool.largest_free_block()) as i32;
                self.reply(Reply::RtMemoryStatus {
                    total_free,
                    largest_free,
                });
            }
            Command::QueryNode { node } => match self.tree.node_info(node) {
                Some(info) => self.reply(Reply::NodeInfo {
                    node: info.node,
                    parent: info.parent,
                    prev: info.prev,
                    next: info.next,
                    is_group: info.is_group,
                    head: info.head,
                    tail: info.tail,
                }),
                None => self.reply(Reply::NodeNotFound { node }),
            },
            Command::QueryControlBus { bus } => {
                let value = self.buses.control().read(bus as usize);
                self.reply(Reply::ControlValue {
                    bus: bus as i32,
                    value,
                });
            }
            Command::QueryControlBusRange { start, count } => {
                let count = count.min(MAX_QUERY_RANGE as u32);
                self.reply(Reply::ControlRangeHeader {
                    start: start as i32,
                    count: count as i32,
                });
                for i in 0..count {
                    let value = self.buses.control().read((start + i) as usize);
                    self.reply(Reply::RangeValue { value });
                }
            }
            Command::QuerySynthControl { node, control } => {
                let value = {
                    let World { tree, pool, .. } = self;
                    tree.synth(node)
                        .map(|g| g.control_value(pool, control).unwrap_or(0.0))
                };
                match value {
                    Some(value) => self.reply(Reply::SGetValue {
                        node,
                        control: control as i32,
                        value,
                    }),
                    None => self.reply(Reply::SGetMissing { node }),
                }
            }
            Command::QuerySynthControlRange {
                node,
                control,
                count,
            } => {
                let count = count.min(MAX_QUERY_RANGE);
                let exists = {
                    let World { tree, .. } = self;
                    tree.synth(node).is_some()
                };
                if !exists {
                    self.reply(Reply::SGetMissing { node });
                } else {
                    self.reply(Reply::SGetRangeHeader {
                        node,
                        control: control as i32,
                        count: count as i32,
                    });
                    for i in 0..count {
                        let value = {
                            let World { tree, pool, .. } = self;
                            tree.synth(node)
                                .and_then(|g| g.control_value(pool, control + i))
                                .unwrap_or(0.0)
                        };
                        self.reply(Reply::RangeValue { value });
                    }
                }
            }
            Command::QueryBuffer { buf, index } => {
                let value = self
                    .buffers
                    .get(buf)
                    .and_then(|b| b.data().get(index).copied())
                    .unwrap_or(0.0);
                self.reply(Reply::BufferValue {
                    buf: buf as i32,
                    index: index as i32,
                    value,
                });
            }
            Command::QueryBufferRange { buf, index, count } => {
                let count = count.min(MAX_QUERY_RANGE);
                self.reply(Reply::BufferRangeHeader {
                    buf: buf as i32,
                    index: index as i32,
                    count: count as i32,
                });
                for i in 0..count {
                    let value = self
                        .buffers
                        .get(buf)
                        .and_then(|b| b.data().get(index + i).copied())
                        .unwrap_or(0.0);
                    self.reply(Reply::RangeValue { value });
                }
            }
            Command::QueryTree { group, flag } => self.query_tree(group, flag),
            Command::DumpTree { group, flag } => self.tree.dump_tree(group, flag),
            // A one-block dump on the next walk, of a running synth only (a group is a no-op).
            Command::TraceNode { node } => self.tree.trace(node),
        }
    }

    /// Stream a `/g_queryTree` snapshot before any later queued command is applied.
    fn query_tree(&mut self, group: i32, flag: bool) {
        let mut scratch = core::mem::take(&mut self.tree_scratch);
        scratch.clear();
        scratch.push(Reply::QueryTreeHeader {
            flag: i32::from(flag),
        });
        {
            let World {
                tree,
                pool,
                block_size,
                ..
            } = self;
            tree.query_tree(group, flag, pool, *block_size, &mut scratch);
        }
        // Always terminate the stream, even if the walk filled the scratch to capacity (overwrite the
        // last record rather than reallocate on the audio thread).
        if scratch.len() < scratch.capacity() {
            scratch.push(Reply::QueryTreeEnd);
        } else if let Some(last) = scratch.last_mut() {
            *last = Reply::QueryTreeEnd;
        }
        for r in scratch.drain(..) {
            self.reply(r);
        }
        self.tree_scratch = scratch;
    }

    /// Construct a synth from the resident def at `def_id` and link it into the tree. Every
    /// failure (a missing def, pool exhaustion, a duplicate node id, an unresolvable target, or a
    /// full tree) emits [`Event::SynthFailed`] and creates no node (scsynth's `/fail` reply
    /// paths), so each accepted create reaches exactly one terminal: `NodeStarted` or
    /// `SynthFailed`.
    ///
    /// `aux` must match the def's [`num_pool_slots`](GraphDef::num_pool_slots); a table built for a
    /// different def (the slot was redefined after the command was sent) fails the create.
    fn add_synth(&mut self, id: i32, def_id: u32, target: i32, action: AddAction, aux: AuxSlots) {
        let Some(def) = self.def_table.get(def_id as usize).cloned().flatten() else {
            self.retire_aux(aux);
            self.emit(Event::SynthFailed { id });
            return;
        };
        if aux.len() != def.num_pool_slots() {
            self.retire_aux(aux);
            self.emit(Event::SynthFailed { id });
            return;
        }
        let graph = match self.build_graph(&def, def_id, aux) {
            Ok(graph) => graph,
            Err(aux) => {
                self.retire_aux(aux);
                self.emit(Event::SynthFailed { id });
                return;
            }
        };
        if action == AddAction::Replace {
            let mut sink = core::mem::take(&mut self.freed_nodes);
            sink.clear();
            match self.tree.replace_with_synth(id, graph, target, &mut sink) {
                // scsynth order: the replaced node's `/n_end` before the new node's `/n_go`.
                Ok(()) => {
                    self.drain_freed(&mut sink);
                    self.emit_started(id);
                }
                Err(returned) => {
                    self.release_graph(returned);
                    self.emit(Event::SynthFailed { id });
                }
            }
            self.freed_nodes = sink;
            return;
        }
        match self.tree.add_synth(id, graph, target, action) {
            Ok(()) => self.emit_started(id),
            Err(returned) => {
                self.release_graph(returned);
                self.emit(Event::SynthFailed { id });
            }
        }
    }

    /// Emit a `/n_go` for the freshly linked node `id`, capturing its tree position (it is linked, so
    /// `node_info` is `Some`). A no-op id-miss can't happen on a successful add, but guarded anyway.
    fn emit_started(&mut self, id: i32) {
        if let Some(info) = self.tree.node_info(id) {
            self.emit(Event::NodeStarted(info));
        }
    }

    /// Emit `/n_on` (resumed) or `/n_off` (paused) for the still-linked node `id`, with its position.
    fn emit_run(&mut self, id: i32, run: bool) {
        if let Some(info) = self.tree.node_info(id) {
            self.emit(if run {
                Event::NodeResumed(info)
            } else {
                Event::NodePaused(info)
            });
        }
    }

    /// Allocate and initialise a synth's per-instance block from `def`: one pool allocation, then copy
    /// the state-arena image, seed the control wires from the defaults, set the param maps unmapped,
    /// and re-seed each unit's randomness for this instance. Units that size their memory from
    /// inputs allocate it later, on the first block, into `aux`. Returns `aux` back if the pool is
    /// exhausted.
    fn build_graph(
        &mut self,
        def: &Arc<GraphDef>,
        def_id: u32,
        aux: AuxSlots,
    ) -> Result<Graph, AuxSlots> {
        let layout = def.layout();
        let Some(region) = self.pool.alloc(layout.total) else {
            return Err(aux);
        };

        let buf = self.pool.slice_mut(&region);
        // Carve the block into its disjoint spans. The layout guarantees they are in-bounds and
        // non-overlapping, so this never fails. The `aux` arena (delay lines) is carved out so the
        // other spans land at their layout offsets, but deliberately left *uninitialised*: a delay
        // line can be megabytes, so zeroing it here would be an unbounded memset on the audio thread
        // at `/s_new`. Like scsynth's `RTAlloc`'d delay buffers, each unit guards its own cold start
        // (a written-sample counter), so it never reads the stale bytes a recycled block carries.
        let [
            state_arena,
            demand_state,
            _aux_bytes,
            ctrl_bytes,
            pmap_bytes,
            done_bytes,
            local_bytes,
            lbuf_meta_bytes,
            amap_bytes,
            _lag_bytes,
        ] = match buf.get_disjoint_mut([
            layout.state.range(),
            layout.demand_state.range(),
            layout.aux.range(),
            layout.control.range(),
            layout.pmaps.range(),
            layout.done_flags.range(),
            layout.local.range(),
            layout.local_buf_meta.range(),
            layout.amaps.range(),
            layout.lag_state.range(),
        ]) {
            Ok(spans) => spans,
            // Impossible for a compiler-produced layout, but fail this one `/s_new` (the caller
            // emits `SynthFailed`) rather than panic on the audio thread - mirroring how
            // `Graph::process` degrades on the same by-construction invariant.
            Err(_) => {
                self.pool.dealloc(region);
                return Err(aux);
            }
        };
        state_arena.copy_from_slice(def.state_image());
        demand_state.copy_from_slice(def.demand_state_image());
        cast_slice_mut::<u8, f32>(ctrl_bytes).copy_from_slice(def.control_defaults());
        for m in cast_slice_mut::<u8, u32>(pmap_bytes) {
            *m = u32::MAX;
        }
        // Every unit starts not-done (scsynth's `mDone = false`).
        done_bytes.fill(0);
        // The feedback bus starts silent. Zeroed *once* here, never per block - it persists so a
        // `LocalIn` reads what a `LocalOut` wrote last block (the one-block feedback delay).
        local_bytes.fill(0);
        // Every graph-local buffer (`LocalBuf`) starts without storage; each one's storage is
        // appended to the block when it starts, on the first block.
        lbuf_meta_bytes.fill(0);
        // Every audio param starts unmapped (`/n_mapa`).
        for m in cast_slice_mut::<u8, u32>(amap_bytes) {
            *m = u32::MAX;
        }
        // Lag one-pole state (`_lag_bytes`) and `AudioControl` state are deliberately not seeded
        // here: the graph's first tick seeds them from the mapped value (scsynth's constructors run
        // at first calc), so a control set between creation and the first block starts there.

        Ok(Graph::new(
            region,
            aux,
            Arc::clone(def),
            def_id,
            self.current_sample_offset,
            self.current_subsample_offset,
        ))
    }

    /// Route a freed `Box` back to the NRT side, retaining it for retry if the ring is full (never
    /// dropped here on the audio thread). The backlog is pre-sized to the provable worst case
    /// under the `drain_commands` intake gate, so this push never reallocates; were the bound ever
    /// exceeded, reallocating is still preferred over dropping (freeing) the `Box` here.
    fn trash(&mut self, item: Trash) {
        if let Err(PushError::Full(item)) = self.trash_tx.push(item) {
            self.pending_trash.push(item);
        }
    }

    /// Hand a control's name, if it has one, back to be dropped off the audio thread.
    fn trash_control(&mut self, control: ControlRef) {
        if let ControlRef::Name(name, _) = control {
            self.trash(Trash::ControlName(name));
        }
    }

    /// OscUGens.cpp's CopyBuf uses frame offsets and only copies between matching channel counts.
    fn generate_buffer_copy(
        &mut self,
        dst: usize,
        dst_start: i32,
        src: usize,
        src_start: i32,
        count: i32,
    ) {
        let capacity = self.buffers.capacity();
        let dst = if dst < capacity { dst } else { 0 };
        let src = if src < capacity { src } else { 0 };
        let (Some(to), Some(from)) = (self.buffers.get(dst), self.buffers.get(src)) else {
            return;
        };
        let channels = to.num_channels();
        let (to_frames, from_frames) = (to.num_frames(), from.num_frames());
        if channels != from.num_channels() || to_frames == 0 || from_frames == 0 {
            return;
        }
        let dst_start = (dst_start.max(0) as usize).min(to_frames - 1);
        let src_start = (src_start.max(0) as usize).min(from_frames - 1);
        let available = (to_frames - dst_start).min(from_frames - src_start);
        let frames = usize::try_from(count).unwrap_or(available).min(available);
        self.buffers.copy_region(
            dst,
            dst_start * channels,
            src,
            src_start * channels,
            frames * channels,
        );
    }

    /// PartitionedConvolution.cpp's PreparePartConv. It uses the source's frame count but reads
    /// flat samples, and falls back to buffer zero for a source index outside the table.
    #[cfg(feature = "fft")]
    fn prepare_part_conv(&mut self, dst: usize, src: usize, workspace: &mut [f32]) {
        let (frame, spectrum) = workspace.split_at_mut(workspace.len() / 2);
        let capacity = self.buffers.capacity();
        let src = if src < capacity { src } else { 0 };
        let dst = if dst < capacity { dst } else { 0 };
        let Some(source) = self.buffers.get(src) else {
            return;
        };
        let source_frames = source.num_frames();
        let fft_size = frame.len();
        let hop = fft_size / 2;
        for (partition, start) in (0..source_frames).step_by(hop).enumerate() {
            let end = (start + hop).min(source_frames);
            // Read before each write, including when the source and destination are the same.
            let Some(samples) = self
                .buffers
                .get(src)
                .and_then(|buffer| buffer.data().get(start..end))
            else {
                // An invalid source layout would read past its sample storage in scsynth.
                break;
            };
            frame[..samples.len()].copy_from_slice(samples);
            frame[end - start..].fill(0.0);

            let out = partition * fft_size;
            let Some(target) = self
                .buffers
                .get_mut(dst)
                .and_then(|buffer| buffer.data_mut().get_mut(out..))
            else {
                break;
            };
            self.fft.forward(fft_size, frame, spectrum);
            // scsynth writes the rest of a spectrum past an undersized destination.
            let len = target.len().min(fft_size);
            target[..len].copy_from_slice(&spectrum[..len]);
            if len < fft_size {
                break;
            }
        }
    }

    /// Route any heap a discarded scheduled command owns to the trash ring before the command is
    /// dropped, so clearing the scheduler (`/clearSched`) never frees a `Box` on the audio thread.
    /// Buffer commands, synth creation and named controls can carry heap allocations. Other commands are flat or
    /// hold a non-final `Arc` (the Controller retains its own).
    fn trash_command(&mut self, command: Command) {
        match command {
            Command::SetBuffer { buffer, .. } => self.trash(Trash::Buffer(buffer)),
            Command::CueStream { playback, .. } => self.trash(Trash::Stream(playback)),
            Command::CueRecording { recording, .. } => self.trash(Trash::Recording(recording)),
            Command::WriteBuffer { recording, .. } => self.trash(Trash::Recording(recording)),
            Command::WriteBufferRegion { src, .. } => self.trash(Trash::Buffer(src)),
            #[cfg(feature = "fft")]
            Command::PreparePartConv { workspace, .. } => self.trash(Trash::Buffer(workspace)),
            Command::GenerateBuffer { args, .. } => self.trash(Trash::BufferGenArgs(args)),
            Command::SetControl { control, .. }
            | Command::MapControl { control, .. }
            | Command::MapControlAudio { control, .. } => self.trash_control(control),
            Command::AddSynth { aux, .. } => self.retire_aux(aux),
            Command::DefineGraphDef {
                node_ops: Some(buf),
                ..
            } => self.trash(Trash::NodeOps(buf)),
            _ => {}
        }
    }

    /// Release an ended (or never-linked) graph on the audio thread: its block back to the graph
    /// pool, its unit allocations back to the unit pool, and its allocation table to the NRT side.
    fn release_graph(&mut self, graph: Graph) {
        let (block, aux) = graph.into_parts();
        self.pool.dealloc(block);
        self.retire_aux(aux);
    }

    /// Return a synth's unit allocations to the unit pool and route its allocation table to the NRT
    /// side (an empty table owns no heap, so it simply drops).
    fn retire_aux(&mut self, mut aux: AuxSlots) {
        aux.release(&mut self.unit_pool);
        if !aux.is_empty() {
            self.trash(Trash::AuxSlots(aux));
        }
    }

    /// Route a displaced buffer-table slot to the trash ring (an empty slot needs no dropping).
    fn trash_slot(&mut self, slot: Option<BufferSlot>) {
        match slot {
            Some(BufferSlot::Loaded(buffer)) => self.trash(Trash::Buffer(buffer)),
            Some(BufferSlot::Stream(stream)) => self.trash(Trash::Stream(stream)),
            Some(BufferSlot::Recording(recording)) => self.trash(Trash::Recording(recording)),
            Some(BufferSlot::Empty) | None => {}
        }
    }

    /// Reclaim each freed graph's memory (on the audio thread) and notify each change in order:
    /// `NodeEnded` for a freed node, `NodeResumed`/`NodePaused` for a run-state change.
    fn drain_freed(&mut self, sink: &mut Vec<NodeChange>) {
        for change in sink.drain(..) {
            match change {
                NodeChange::End(info, graph) => {
                    if let Some(graph) = graph {
                        self.release_graph(graph);
                    }
                    self.emit(Event::NodeEnded(info));
                }
                NodeChange::Run(true, info) => self.emit(Event::NodeResumed(info)),
                NodeChange::Run(false, info) => self.emit(Event::NodePaused(info)),
            }
        }
    }

    /// Send a notification to the NRT side, retaining it for retry if the ring is full. Beyond
    /// the backlog's pre-allocated capacity the event is dropped: notifications are generated
    /// autonomously (a self-freeing synth emits `/n_end` with no command flowing), so no intake
    /// gate can bound them - under a stalled NRT drain they are best-effort, as in scsynth.
    fn emit(&mut self, event: Event) {
        if let Err(PushError::Full(event)) = self.events_tx.push(event)
            && self.pending_events.len() < self.pending_events.capacity()
        {
            self.pending_events.push(event);
        }
    }

    /// Send a query answer to the NRT side, preserving FIFO order (the dispatcher reassembles
    /// strictly in query order). Once a backlog exists, later answers queue behind it rather than
    /// jumping ahead into the ring; never dropped here on the audio thread.
    fn reply(&mut self, r: Reply) {
        if self.pending_replies.is_empty() {
            if let Err(PushError::Full(r)) = self.replies_tx.push(r) {
                self.pending_replies.push_back(r);
            }
        } else {
            self.pending_replies.push_back(r);
        }
    }

    fn flush_pending_trash(&mut self) {
        while let Some(item) = self.pending_trash.pop() {
            if let Err(PushError::Full(item)) = self.trash_tx.push(item) {
                self.pending_trash.push(item);
                break;
            }
        }
    }

    fn flush_pending_events(&mut self) {
        while let Some(event) = self.pending_events.pop() {
            if let Err(PushError::Full(event)) = self.events_tx.push(event) {
                self.pending_events.push(event);
                break;
            }
        }
    }

    fn flush_pending_replies(&mut self) {
        // Drain front-to-back so order is preserved; stop at the first that does not fit.
        while let Some(&r) = self.pending_replies.front() {
            if self.replies_tx.push(r).is_err() {
                break;
            }
            self.pending_replies.pop_front();
        }
    }
}
